from typing import Optional, Tuple
import numpy as np
import copy
import math
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

class WindowedDataset(Dataset):
    """Sliding windows with optional known-future exogenous inputs.

    No scaling or decomposition is performed. Column 0 of ``data`` is the
    load target; every column of ``data`` is included in historical inputs.

    Without future_exog, each sample is (x_past, y):
        x_past: (context_length, input_features)
        y:      (forecast_length,) -- column 0, including horizon=1
    With future_exog, each sample is (x_past, x_future, y):
        x_future: (forecast_length, future_features)

    Parameters
    ----------
    data : array-like, (T,) or (T, input_features)
        Already-preprocessed history and target data, with load first.
    context_length, forecast_length : positive integers
        Number of historical and forecast steps per sample.
    stride : positive integer, default 1
        Step between consecutive forecast windows.
    timestamps : optional array-like, (T,)
        Row-aligned timestamps, retaining the existing metadata behavior.
    return_timestamps : bool, default False
        If timestamps are supplied, append (start_ts, end_ts) to the result.
        They denote the first context and last target timestamps. These extra
        metadata items require a custom collate/consumer; leave this False for
        the ordinary train_model interface.
    future_exog : optional array-like, (T, future_features) or (T,)
        Known-future features aligned row-for-row with data over the SAME split.
        A 1D input becomes one feature. Only the FORECAST slice is returned.
        Supply calendar features or forecasts available at issue time, not
        realized future load or observed-only weather. Arrays containing
        forecasts that vary by issue time need a separate origin-aware dataset.

    ``future_exog`` does NOT get appended to historical inputs automatically.
    To use TSMixer-Ext, include its historical values as the LAST columns of
    ``data``, in the same feature order as future_exog. Example data layout:
        [scaled_load, scaled_temperature, calendar_features]
    and future_exog=calendar_features. Other historical-only models can reuse
    this dataset: the models.py trainer ignores future inputs for those models.

    Passing None preserves the original two-item interface. The new argument
    is appended after the old positional arguments for backward compatibility.
    """
    def __init__(
        self,
        data: np.ndarray,
        context_length: int = 168,
        forecast_length: int = 24,
        stride: int = 1,
        timestamps: Optional[np.ndarray] = None,
        return_timestamps: bool = False,
        future_exog: Optional[np.ndarray] = None,
    ):
        for name, value in (("context_length", context_length),
                            ("forecast_length", forecast_length), ("stride", stride)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        # Pandas inputs permit an additional alignment check before conversion.
        data_index = getattr(data, "index", None)
        exog_index = getattr(future_exog, "index", None)
        if (hasattr(data_index, "equals") and hasattr(exog_index, "equals")
                and not data_index.equals(exog_index)):
            raise ValueError("data and future_exog pandas indexes must match in order")
        data = np.asarray(data.values if hasattr(data, "values") else data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        if data.ndim != 2 or data.shape[1] < 1:
            raise ValueError("data must have shape (T,) or (T, input_features>=1)")
        T = len(data)
        total = int(context_length) + int(forecast_length)
        if T < total:
            raise ValueError(f"Time series too short: need >= {total} timesteps, got {T}")
        if timestamps is not None:
            timestamps = np.asarray(timestamps)
            if timestamps.ndim != 1 or len(timestamps) != T:
                raise ValueError("timestamps must have shape (T,) matching data")

        self.future_exog = None
        if future_exog is not None:
            future_exog = np.asarray(future_exog.values if hasattr(future_exog, "values") else future_exog)
            if future_exog.ndim == 1:
                future_exog = future_exog[:, None]
            if future_exog.ndim != 2 or len(future_exog) != T or future_exog.shape[1] < 1:
                raise ValueError("future_exog must have shape (T, F>=1), aligned with data")
            self.future_exog = future_exog.astype(np.float32)

        self.data = data.astype(np.float32)
        self.context_length = int(context_length)
        self.forecast_length = int(forecast_length)
        self.stride = int(stride)
        self.timestamps = timestamps
        self.return_timestamps = bool(return_timestamps)
        self.n_windows = 1 + (T - total) // self.stride

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int):
        if not isinstance(idx, (int, np.integer)):
            raise TypeError("WindowedDataset indexes must be integers")
        idx = int(idx)
        if idx < 0:
            idx += self.n_windows
        if idx < 0 or idx >= self.n_windows:
            raise IndexError("Index out of range")

        start = idx * self.stride
        end_ctx = start + self.context_length
        end_all = end_ctx + self.forecast_length
        x_past = torch.from_numpy(self.data[start:end_ctx])
        y = torch.from_numpy(self.data[end_ctx:end_all, 0])
        if self.future_exog is None:
            result = (x_past, y)
        else:
            x_future = torch.from_numpy(self.future_exog[end_ctx:end_all])
            result = (x_past, x_future, y)

        if self.return_timestamps and self.timestamps is not None:
            result += (self.timestamps[start], self.timestamps[end_all - 1])
        return result


"""
rolling_vmd_dataset.py
========================
Causal, walk-forward VMD as a PyTorch Dataset + collate_fn pair, instead
of running VMD inside `Dataset.__getitem__()`.

Why this split exists
----------------------
The original design ran VMD once per __getitem__ call:

    Dataset.__getitem__() -> VMD -> return one sample

VMD's ADMM solver is far more expensive than array slicing, so this is
slow -- and worse, it defeats batching entirely: even with `vmd_stride`
caching (below), each cache-miss anchor is decomposed as its own,
unbatched vmdpy call.

This version instead does:

    Dataset -> raw windows only -> DataLoader batch -> batched VMD

`RollingVMDDataset.__getitem__` returns the RAW (undecomposed) window a
sample needs -- pure array slicing, no VMD. `BatchedVMDCollate`, passed
to the DataLoader as `collate_fn`, receives the whole collated batch and
decomposes it in ONE call to rolling_vmd.py's `_batched_vmd` /
`_batched_vmd_torch` (the same vectorized ADMM solver built for
walk_forward_vmd_batched/_torch), instead of one independent VMD call
per sample.

The caching subtlety this had to preserve
-------------------------------------------
`vmd_stride` means many different sample indices share the same
decomposition anchor -- e.g. vmd_stride=24, stride=1: 64 consecutive
samples span as few as 3 unique anchors. The original cached each
anchor's decomposition on the Dataset instance, so once an anchor was
computed it was never recomputed for the life of that instance (which
means: after epoch 1, ZERO further VMD calls for the rest of training).

Naively batch-decomposing every window in every collated batch would
throw this away -- worse, it'd often do MORE redundant VMD work than the
original per-sample cache, not less, since the same anchor can appear in
many different batches across an epoch. `BatchedVMDCollate` instead:
  1. Collects the SET of unique anchors needed by this batch.
  2. Batch-decomposes only the ones not already in ITS OWN persistent
     cache (one `_batched_vmd`/`_batched_vmd_torch` call for however many
     are newly needed -- usually far fewer than the batch size).
  3. Assembles the batch from the (now-cached) anchor decompositions.

The cache lives on the collate_fn callable, which the DataLoader reuses
across every batch and every epoch, so this reproduces the exact same
"compute once per anchor, ever" behavior as the original -- just batched.
Use num_workers=0 to keep the collate cache centralized and persistent.
With num_workers>0, PyTorch executes collate_fn in worker processes, each
with a separate cache; non-persistent workers can rebuild it each epoch.

Why one-time (non-causal) decomposition leaks, and why naive per-window
VMD can still leak, and how target_mode='raw'/'decomposed' and mode
correspondence are handled: unchanged from the original design -- see
RollingVMDDataset's docstring below for the full reasoning, none of
which changed, only WHERE the VMD call happens.

Exogenous features and future covariates
-------------------------------------------
The original `ConcatFeatureDataset` combined a fully-decomposed VMD
sample from `ds_vmd[idx]` with a non-VMD dataset's sample at the SAME
idx -- that assumption breaks once VMD only happens at collate time
(there's no longer any single dataset's `__getitem__` that returns a
decomposed sample to concatenate onto). Rather than re-adding a second
wrapper dataset (and the alignment risk of keeping two independently
constructed datasets' context_length/forecast_length/stride in sync),
`RollingVMDDataset` now accepts exogenous features directly:

  - `past_exog`: observed-only features (e.g. temperature) -- you don't
    know tomorrow's actual reading, so these only ever appear in the
    context window.
  - `future_exog`: deterministic/known-future features (e.g. calendar:
    sin/cos hour, sin/cos day-of-week, is_weekend) -- known for certain
    at every timestamp, past AND future, so these appear in the context
    window (as ordinary context) AND separately as the forecast
    horizon's `future_covariates`, matching models.py's `future_size`
    mechanism (used by TiDE, TSMixer, and the RNN/CNN/iTransformer
    models via their own injection points -- see models.py).

Both are non-VMD: sliced fresh at each sample's own true window (no
`vmd_stride` staleness -- that trick exists purely to avoid expensive
re-decomposition; slicing raw exogenous arrays is nearly free, so there's
no reason to accept stale values there). `BatchedVMDCollate` concatenates
them onto the (batched, VMD-decomposed) context modes and assembles the
future-covariates tensor, returning (x_past, x_future, y) when
`future_exog` is given, or (x_past, y) otherwise -- both shapes
train.py's `_run_batch` already auto-detects.
"""

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from rolling_vmd import _batched_vmd, _batched_vmd_torch


def _match_joint_to_context(x_modes: np.ndarray, modes_joint_ctx_region: np.ndarray) -> np.ndarray:
    """
    Hungarian matching to align the JOINT decomposition's modes to the
    (already-fixed, canonical) CONTEXT decomposition's modes.

    Sorting both decompositions by ascending center frequency is only a
    heuristic -- VMD's mode center frequencies are independently,
    adaptively determined for each window, so two SEPARATE decompositions
    (context-only vs. joint context+forecast) can produce close or
    reordered frequencies where naive rank-sort no longer guarantees
    "mode k" means the same frequency band in both. This is resolved
    properly here using the genuine overlap between the two
    decompositions: both cover the same context period, so mode
    correspondence can be measured directly rather than assumed from sort
    order.

    Cost is 1 - Pearson correlation between each (context mode i,
    joint-decomposition mode j) pair, computed over that shared context
    region -- truly corresponding modes (same underlying frequency band)
    should track each other closely there; mismatched pairs should not.
    linear_sum_assignment then finds the globally optimal one-to-one
    assignment minimizing total mismatch, rather than a greedy or
    frequency-rank-based guess.

    This is unrelated to (and unaffected by) the cross-window mode
    ordering used elsewhere in this project (plain ascending-frequency
    sort, no chaining) -- this match is entirely LOCAL to one window's
    context/joint pairing, re-derived fresh every time, never chained
    across samples, so it doesn't have the cascading-corruption failure
    mode that chained cross-window matching did.

    Parameters
    ----------
    x_modes : (n_modes, context_length) -- canonical context decomposition
    modes_joint_ctx_region : (n_modes, context_length) -- the JOINT
        decomposition's own context-region portion (same time span)

    Returns
    -------
    permutation : (n_modes,) int array such that
        modes_joint[permutation[k]] corresponds to x_modes[k]
    """
    from scipy.optimize import linear_sum_assignment

    n = x_modes.shape[0]
    cost = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            a, b = x_modes[i, :], modes_joint_ctx_region[j, :]
            a_c, b_c = a - a.mean(), b - b.mean()
            denom = np.sqrt((a_c**2).sum() * (b_c**2).sum())
            corr = (a_c @ b_c) / denom if denom > 1e-12 else 0.0
            cost[i, j] = 1.0 - corr

    row_ind, col_ind = linear_sum_assignment(cost)
    permutation = np.empty(n, dtype=int)
    permutation[row_ind] = col_ind
    return permutation


class RollingVMDDataset(Dataset):
    """
    Sliding-window dataset returning RAW (undecomposed) context/target
    windows -- VMD is applied later, batched, by `BatchedVMDCollate`. See
    the module docstring for why this split exists.

    Causality and mode-correspondence reasoning are unchanged from the
    original per-sample design: context-only decomposition (never joint
    context+forecast) is used as model input; target_mode controls label
    construction; `vmd_stride` controls how often decomposition anchors
    advance, independent of the dataset's own `stride`.

    Parameters
    ----------
    data : np.ndarray
        Univariate time series, shape (T,). Must already be preprocessed/
        scaled.
    context_length, forecast_length, stride : int
        Standard sliding-window sizing: sample idx covers
        data[idx*stride : idx*stride+context_length] as context and the
        following forecast_length points as the forecast horizon.
    n_modes : int, default 5
        Number of VMD modes (K).
    alpha : float, default 2000
        VMD bandwidth-constraint balancing parameter.
    tau : float, default 0.0
        VMD dual ascent time step (0 = noise-slack).
    dc : bool, default False
        Whether to keep the first mode at DC (0 frequency). Must be False
        -- `_batched_vmd`/`_batched_vmd_torch` only support DC=False,
        init=1 (the combination the original per-sample code defaulted
        to). Raises at construction if set otherwise.
    init : int, default 1
        VMD center-frequency initialization. Must be 1, same reason as `dc`.
    tol : float, default 1e-7
        VMD convergence tolerance.
    vmd_stride : int, default None
        Decomposition anchors advance every this many samples; defaults
        to `stride` (i.e. a fresh anchor for every returned window) if
        not given. Anchors are reused VERBATIM (not time-shifted) for
        every `start` that maps to them -- see BatchedVMDCollate's
        docstring for why, and the module docstring for the caching this
        enables.
    target_mode : {'raw', 'decomposed'}, default 'raw'
        'raw': supervise on RAW (undecomposed) future values -- the
            recommended default; sidesteps target-decomposition ambiguity
            entirely, and needs no extra VMD call for the target at all.
        'decomposed': jointly decomposes (context + forecast), using that
            ONLY to construct per-mode forecast-period labels via
            `_match_joint_to_context` (never as model input -- input is
            always the context-only decomposition). Experimental, not a
            default -- see module docstring's original reasoning.
    timestamps, return_timestamps :
        Optional per-sample start/end timestamp passthrough.
    past_exog : np.ndarray, shape (T,) or (T, n_past_exog), default None
        Observed-only exogenous features (e.g. temperature) -- never
        available for the forecast horizon, only ever included in the
        context window.
    future_exog : np.ndarray, shape (T,) or (T, n_future_exog), default None
        Deterministic/known-future exogenous features (e.g. calendar:
        sin/cos hour, sin/cos day-of-week, is_weekend) -- known for
        certain at every timestamp. Included in BOTH the context window
        (as ordinary context) and separately as the forecast horizon's
        future_covariates (see models.py's `future_size` mechanism).

    What BatchedVMDCollate assembles from __getitem__'s raw samples
    ----------------------------------------------------------------
    x_past : (batch, context_length, n_modes [+ n_past_exog] [+ n_future_exog])
        Causally-decomposed context (sorted by ascending center
        frequency), concatenated with past_exog and/or future_exog's
        context-window values, whichever are given.
    x_future : (batch, forecast_length, n_future_exog) -- ONLY present
        (collate returns a 3-tuple) if `future_exog` was given; omitted
        entirely (collate returns a 2-tuple) otherwise.
    y : (batch, forecast_length) if target_mode='raw', or
        (batch, n_modes, forecast_length) if target_mode='decomposed'.
    """

    def __init__(
        self,
        data: np.ndarray,
        context_length: int = 168,
        forecast_length: int = 24,
        stride: int = 1,
        n_modes: int = 5,
        alpha: float = 2000.0,
        tau: float = 0.0,
        dc: bool = False,
        init: int = 1,
        tol: float = 1e-7,
        vmd_stride: Optional[int] = None,
        target_mode: str = "raw",
        timestamps: Optional[np.ndarray] = None,
        return_timestamps: bool = False,
        past_exog: Optional[np.ndarray] = None,
        future_exog: Optional[np.ndarray] = None,
    ):
        data = data.values if hasattr(data, "values") else data
        data = np.asarray(data).reshape(-1)
        assert data.ndim == 1, "RollingVMDDataset expects a univariate series (T,)"

        T = data.shape[0]
        total = context_length + forecast_length
        if T < total:
            raise ValueError(f"Time series too short: need >= {total} timesteps, got {T}")

        if target_mode not in ("raw", "decomposed"):
            raise ValueError("target_mode must be 'raw' or 'decomposed'")

        if dc or init != 1:
            raise NotImplementedError(
                "BatchedVMDCollate's batched solver (_batched_vmd/_batched_vmd_torch in "
                "rolling_vmd.py) only supports dc=False, init=1 -- extend those functions "
                "first if you need dc=True or a different init."
            )

        if timestamps is not None:
            assert len(timestamps) == T, "timestamps length must equal data length"

        def _prep_exog(arr, name):
            if arr is None:
                return None
            arr = arr.values if hasattr(arr, "values") else arr
            arr = np.asarray(arr)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.shape[0] != T:
                raise ValueError(f"{name} length ({arr.shape[0]}) must equal data length ({T})")
            return arr.astype(np.float32)

        self.data = data.astype(np.float64)   # VMD is numerically sensitive; keep float64 internally
        self.context_length = int(context_length)
        self.forecast_length = int(forecast_length)
        self.stride = int(stride)
        self.n_modes = int(n_modes)
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.tol = float(tol)
        self.vmd_stride = int(vmd_stride) if vmd_stride is not None else self.stride
        self.target_mode = target_mode
        self.timestamps = timestamps
        self.return_timestamps = bool(return_timestamps)
        self.past_exog = _prep_exog(past_exog, "past_exog")
        self.future_exog = _prep_exog(future_exog, "future_exog")

        self.n_windows = 1 + (T - total) // self.stride

    def __len__(self) -> int:
        return self.n_windows

    def _resolve_anchor(self, start: int, span: int) -> int:
        """Latest vmd_stride multiple <= start whose `span`-length window
        still fits inside the series; falls back to `start` itself
        otherwise. Pure arithmetic + a length check, no VMD -- identical
        anchor logic to the original per-sample design, just factored out
        so both the context and joint branches share it."""
        anchor = (start // self.vmd_stride) * self.vmd_stride
        if anchor + span > len(self.data):
            anchor = start
        return anchor

    def __getitem__(self, idx: int) -> dict:
        if idx < 0:
            idx = self.n_windows + idx
        if idx < 0 or idx >= self.n_windows:
            raise IndexError("Index out of range")

        start = idx * self.stride
        end_ctx = start + self.context_length
        end_all = end_ctx + self.forecast_length

        ctx_anchor = self._resolve_anchor(start, self.context_length)
        sample = {
            "ctx_anchor": ctx_anchor,
            "ctx_raw": self.data[ctx_anchor: ctx_anchor + self.context_length],
        }

        if self.target_mode == "raw":
            sample["y_raw"] = self.data[end_ctx:end_all]                    # (forecast_length,)
        else:
            total = self.context_length + self.forecast_length
            joint_anchor = self._resolve_anchor(start, total)
            sample["joint_anchor"] = joint_anchor
            sample["joint_raw"] = self.data[joint_anchor: joint_anchor + total]

        if self.return_timestamps and self.timestamps is not None:
            ts = np.asarray(self.timestamps)
            sample["start_ts"] = ts[start]
            sample["end_ts"] = ts[end_all - 1]

        # Exogenous features: sliced at the sample's own TRUE window, not
        # the (possibly stale) VMD anchor -- these are cheap regardless of
        # vmd_stride, so there's no reason to accept staleness here.
        if self.past_exog is not None:
            sample["past_exog"] = self.past_exog[start:end_ctx]              # (context_length, n_past_exog)
        if self.future_exog is not None:
            sample["future_exog_ctx"] = self.future_exog[start:end_ctx]      # (context_length, n_future_exog)
            sample["future_exog_fcst"] = self.future_exog[end_ctx:end_all]   # (forecast_length, n_future_exog)

        return sample


class BatchedVMDCollate:
    """
    collate_fn for RollingVMDDataset: performs VMD on the WHOLE batch of
    raw windows in one call to rolling_vmd.py's batched solver, instead of
    one independent VMD call per sample. See the module docstring for the
    anchor-deduplication/caching design this implements.

    Usage
    -----
    collate = BatchedVMDCollate(alpha=2000.0, tau=0.0, K=6, tol=1e-7,
                                 target_mode=dataset.target_mode)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, collate_fn=collate)

    Pass the SAME `collate` instance to every DataLoader you want sharing
    a cache (e.g. train/val loaders over the same underlying series) --
    each instance carries its own independent cache, so two separate
    BatchedVMDCollate objects over the same data would each decompose
    their own anchors from scratch.

    Parameters
    ----------
    alpha, tau, K, tol : VMD parameters -- must match the RollingVMDConfig
        the dataset's windows are conceptually decomposed under.
    target_mode : {'raw', 'decomposed'} -- must match the dataset's own
        target_mode (which raw fields __getitem__ provides depends on it).
    backend : {'numpy', 'torch'}, default 'numpy'. 'torch' uses
        `_batched_vmd_torch` (GPU-capable if `device='cuda'`/available);
        'numpy' uses `_batched_vmd` (CPU only, no torch dependency beyond
        the tensors this collate_fn returns).
    device, dtype : passed through to `_batched_vmd_torch` when
        backend='torch'; see that function's docstring for the
        precision/GPU-memory tradeoffs (dtype defaults to complex128 for
        numpy-parity; complex64 is faster on GPU but drifts further from
        the numpy/vmdpy reference).

    return_center_frequencies : bool, default False
        True returns a dictionary for train_frequency_model: x, y,
        center_frequencies (B,K), and optional future_covariates. Actual solver
        frequencies are sorted with the modes and cached, never estimated from
        the output signal. False preserves the original tuple interface.

    Output shape depends on what the dataset provides
    ----------------------------------------------------
    - No past_exog, no future_exog: (x_past, y) -- a plain 2-tuple, same
      as before this feature existed. Feed to models.py with future_size=0.
    - past_exog and/or future_exog given, but no future_exog: still
      (x_past, y) -- x_past just has extra channels concatenated on.
    - future_exog given (regardless of past_exog): (x_past, x_future, y)
      -- a 3-tuple. train.py's `_run_batch` already auto-detects this and
      calls model(x_past, future_covariates=x_future); construct the
      model with get_model(..., future_size=future_exog.shape[-1]).
    """

    def __init__(
        self,
        alpha: float,
        tau: float,
        K: int,
        tol: float = 1e-7,
        target_mode: str = "raw",
        backend: str = "numpy",
        device: Optional[str] = None,
        dtype=None,
        return_center_frequencies: bool = False,
    ):
        if backend not in ("numpy", "torch"):
            raise ValueError("backend must be 'numpy' or 'torch'")
        self.alpha, self.tau, self.K, self.tol = alpha, tau, K, tol
        self.target_mode = target_mode
        self.backend = backend
        self.device = device
        self.dtype = dtype
        self.return_center_frequencies = bool(return_center_frequencies)
        self.include_future_covariates = True
        if self.return_center_frequencies and target_mode != "raw":
            raise ValueError("VMDNet batches require target_mode=raw")
        self._ctx_frequency_cache: dict = {}
        self._ctx_cache: dict = {}
        self._joint_cache: dict = {}

    def with_center_frequencies(self, *, include_future=True):
        """Return a dictionary-output view sharing this SAME dataset's caches.

        Use only for the same underlying dataset/split with num_workers=0.
        Original tuple behavior stays unchanged. Rebuild collates created with
        an older utils.py: their discarded omega values cannot be recovered.
        """
        if self.target_mode != "raw":
            raise ValueError("VMDNet requires raw aggregate targets")
        if not hasattr(self, "_ctx_frequency_cache"):
            raise RuntimeError("Recreate this collate with the updated utils.py")
        result = copy.copy(self)
        result.return_center_frequencies = True
        result.include_future_covariates = bool(include_future)
        return result

    def _decompose_missing(self, raw_by_anchor: dict, cache: dict) -> None:
        """Batch-decompose only the anchors not already cached, in ONE
        call, and write results into `cache` in place. No-ops if every
        anchor this batch needs is already cached (the steady-state case
        after the first epoch)."""
        missing = [a for a in raw_by_anchor if a not in cache]
        if not missing:
            return
        X = np.stack([raw_by_anchor[a] for a in missing], axis=0)
        if self.backend == "torch":
            modes, omega = _batched_vmd_torch(
                X, self.alpha, self.tau, self.K, self.tol, device=self.device, dtype=self.dtype
            )
        else:
            modes, omega = _batched_vmd(X, self.alpha, self.tau, self.K, self.tol)
        order = np.argsort(omega, axis=1)                              # ascending center frequency
        modes = np.take_along_axis(modes, order[:, :, None], axis=1)
        omega = np.take_along_axis(omega, order, axis=1)
        for a, m, frequency in zip(missing, modes, omega):
            cache[a] = m
            if cache is self._ctx_cache:
                # Same solver call and same permutation as the cached modes.
                self._ctx_frequency_cache[a] = frequency.copy()

    def __call__(self, batch: list):
        ctx_raw = {s["ctx_anchor"]: s["ctx_raw"] for s in batch}
        self._decompose_missing(ctx_raw, self._ctx_cache)

        x_modes = np.stack([self._ctx_cache[s["ctx_anchor"]] for s in batch], axis=0)  # (B, K, context_length)
        x_modes = np.transpose(x_modes, (0, 2, 1))                                      # (B, context_length, K)

        # concatenate exogenous context features onto the decomposed modes, in the
        # order: modes, past_exog (if any), future_exog's context-window values (if any)
        x_parts = [x_modes]
        if "past_exog" in batch[0]:
            x_parts.append(np.stack([s["past_exog"] for s in batch], axis=0))
        if "future_exog_ctx" in batch[0]:
            x_parts.append(np.stack([s["future_exog_ctx"] for s in batch], axis=0))
        x_past = x_parts[0] if len(x_parts) == 1 else np.concatenate(x_parts, axis=-1)
        x_past_t = torch.from_numpy(x_past.astype(np.float32))

        if self.target_mode == "raw":
            y = np.stack([s["y_raw"] for s in batch], axis=0)
            y_t = torch.from_numpy(y.astype(np.float32))
        else:
            joint_raw = {s["joint_anchor"]: s["joint_raw"] for s in batch}
            self._decompose_missing(joint_raw, self._joint_cache)

            ctx_len = batch[0]["ctx_raw"].shape[0]
            ys = []
            for s in batch:
                modes_ctx = self._ctx_cache[s["ctx_anchor"]]
                modes_joint = self._joint_cache[s["joint_anchor"]]
                perm = _match_joint_to_context(modes_ctx, modes_joint[:, :ctx_len])
                ys.append(modes_joint[:, ctx_len:][perm, :])
            y_t = torch.from_numpy(np.stack(ys, axis=0).astype(np.float32))

        # future_covariates: ONLY the deterministic/known-future features -- never
        # past_exog, which by definition isn't known in advance. Triggers the
        # 3-tuple output train.py's _run_batch auto-detects and routes to
        # model(x_past, future_covariates=x_future).
        has_future = "future_exog_fcst" in batch[0]
        if has_future:
            x_future = np.stack([s["future_exog_fcst"] for s in batch], axis=0)
            x_future_t = torch.from_numpy(x_future.astype(np.float32))
            out = (x_past_t, x_future_t, y_t)
        else:
            out = (x_past_t, y_t)

        if self.return_center_frequencies:
            if self.target_mode != "raw":
                raise ValueError("VMDNet requires raw aggregate targets")
            try:
                omega = np.stack([self._ctx_frequency_cache[s["ctx_anchor"]] for s in batch])
            except KeyError as exc:
                raise RuntimeError("Cached modes have no matching center frequencies; "
                                   "recreate the collate with the updated utils.py") from exc
            if omega.shape != (len(batch), self.K) or not np.isfinite(omega).all():
                raise ValueError("Invalid VMD center frequencies")
            result = {"x": x_past_t, "y": y_t,
                      "center_frequencies": torch.from_numpy(omega.astype(np.float32))}
            if has_future and self.include_future_covariates:
                result["future_covariates"] = x_future_t
            if "start_ts" in batch[0]:
                result["start_ts"] = [s["start_ts"] for s in batch]
                result["end_ts"] = [s["end_ts"] for s in batch]
            return result

        # Timestamps extend the tuple further (3- or 4-tuple on top of the above),
        # which train.py's _run_batch does NOT auto-detect -- it only distinguishes
        # plain (x, y) from (x_past, x_future, y). return_timestamps is meant for a
        # separate diagnostic/eval loader, not the loader passed to train_model().
        if "start_ts" in batch[0]:
            return out + ([s["start_ts"] for s in batch], [s["end_ts"] for s in batch])
        return out


class ConcatFeatureDataset(Dataset):
    """
    Wraps two ALIGNED windowed datasets (matching context_length,
    forecast_length, and stride, built from data covering the same time
    range) and concatenates their per-window INPUT features along the
    feature axis, producing one combined (context_length, D_total) tensor.

    Typical use: combine RollingVMDDataset's causally-decomposed VMD modes
    with WindowedDataset's non-VMD exogenous features (e.g. calendar
    features, temperature) into a single model input, without needing to
    re-run VMD-and-feature-engineering as one monolithic pipeline.

    IMPORTANT -- alignment is the caller's responsibility to set up
    correctly, though this class checks what it can:
      - Both datasets MUST be constructed with the same context_length,
        forecast_length, and stride, over data spanning the SAME time
        period starting at the SAME index -- otherwise window idx from
        each dataset refers to a DIFFERENT time span, silently misaligning
        inputs and targets. __init__ asserts equal length and (where both
        datasets expose the attributes) matching context_length/
        forecast_length/stride; it cannot verify the underlying data
        arrays actually start at the same timestamp, so that must be
        ensured by the caller.
      - No normalization is applied here. RollingVMDDataset works
        internally in the raw signal's own scale; WindowedDataset assumes
        pre-scaled input (per its docstring). Concatenating a raw-scale
        VMD decomposition with independently-normalized exogenous features
        feeds a neural net input layer with mismatched feature scales --
        scale each feature group appropriately (e.g. per-mode and per
        exogenous-feature standardization) before or after concatenation,
        as appropriate for your model.

    Parameters
    ----------
    ds_vmd : Dataset
        The VMD-based dataset (e.g. RollingVMDDataset), returning
        x of shape (context_length, n_modes).
    ds_other : Dataset
        The non-VMD dataset (e.g. WindowedDataset), returning
        x of shape (context_length, D_other).
    target_source : {'other', 'vmd'}, default 'other'
        Which dataset's y to return as the combined target. 'other' is the
        typical choice (e.g. the raw, undecomposed load target from
        WindowedDataset); use 'vmd' if you specifically want
        RollingVMDDataset's target (raw or per-mode-decomposed, depending
        on its own target_mode setting).
    check_timestamps : bool, default True
        If both datasets were built with return_timestamps=True, assert
        their returned timestamps agree on each access -- a useful runtime
        alignment sanity check; disable if either dataset doesn't provide
        timestamps.

    Returns from __getitem__
    -----------------------------
    x : (context_length, n_modes + D_other) -- concatenated along the last axis
    y : whichever target_source selects
    """

    def __init__(
        self,
        ds_vmd: Dataset,
        ds_other: Dataset,
        target_source: str = "other",
        check_timestamps: bool = True,
    ):
        if len(ds_vmd) != len(ds_other):
            raise ValueError(
                f"Datasets have different numbers of windows "
                f"({len(ds_vmd)} vs {len(ds_other)}) -- they are not aligned. "
                f"Both must be built with the same context_length, "
                f"forecast_length, and stride, over the same time range."
            )
        for attr in ("context_length", "forecast_length", "stride"):
            v_a = getattr(ds_vmd, attr, None)
            v_b = getattr(ds_other, attr, None)
            if v_a is not None and v_b is not None and v_a != v_b:
                raise ValueError(f"Mismatched `{attr}`: {v_a} (vmd) vs {v_b} (other)")

        if target_source not in ("vmd", "other"):
            raise ValueError("target_source must be 'vmd' or 'other'")

        self.ds_vmd = ds_vmd
        self.ds_other = ds_other
        self.target_source = target_source
        self.check_timestamps = check_timestamps

        # Proxy the shared attributes that are validated equal above, so
        # code written against a single dataset (e.g. `ds.context_length`)
        # keeps working on the combined wrapper. NOT proxying `.data` --
        # there are two distinct underlying arrays (ds_vmd.data,
        # ds_other.data), and picking one silently would be misleading.
        # Access those explicitly: combined.ds_vmd.data / combined.ds_other.data
        self.context_length = getattr(ds_vmd, "context_length", getattr(ds_other, "context_length", None))
        self.forecast_length = getattr(ds_vmd, "forecast_length", getattr(ds_other, "forecast_length", None))
        self.stride = getattr(ds_vmd, "stride", getattr(ds_other, "stride", None))

        self._input_size = None   # lazily computed and cached -- see input_size property

    @property
    def input_size(self) -> int:
        """
        Total feature width of what __getitem__ returns, i.e. x.shape[-1]
        for a single sample -- the number to pass as a model's `input_size`
        (e.g. get_model(..., input_size=combined.input_size)).

        There is no single coherent `.data` array to read this from
        directly (VMD decomposition is lazy/per-window, not precomputed
        for the whole series, so concatenating ds_vmd.data with
        ds_other.data would give the wrong number -- ds_vmd.data is the
        RAW undecomposed signal, width 1, not n_modes). This is computed
        robustly instead by inspecting one actual sample's shape, which is
        the single source of truth for what the combined dataset produces.
        Computed once and cached -- accessing it repeatedly does not
        re-trigger VMD.
        """
        if self._input_size is None:
            x, _ = self[0]
            self._input_size = int(x.shape[-1])
        return self._input_size

    def __len__(self) -> int:
        return len(self.ds_vmd)

    def __getitem__(self, idx: int):
        out_vmd = self.ds_vmd[idx]
        out_other = self.ds_other[idx]

        x_vmd, y_vmd = out_vmd[0], out_vmd[1]
        x_other, y_other = out_other[0], out_other[1]

        if x_vmd.ndim == 1:
            x_vmd = x_vmd.unsqueeze(-1)
        if x_other.ndim == 1:
            x_other = x_other.unsqueeze(-1)

        if x_vmd.shape[0] != x_other.shape[0]:
            raise ValueError(
                f"Context length mismatch at idx={idx}: "
                f"{x_vmd.shape[0]} (vmd) vs {x_other.shape[0]} (other)"
            )

        x = torch.cat([x_vmd, x_other], dim=-1)   # (context_length, n_modes + D_other)
        y = y_vmd if self.target_source == "vmd" else y_other

        if self.check_timestamps and len(out_vmd) == 4 and len(out_other) == 4:
            if out_vmd[2] != out_other[2] or out_vmd[3] != out_other[3]:
                raise ValueError(
                    f"Timestamp mismatch at idx={idx}: "
                    f"vmd=({out_vmd[2]}, {out_vmd[3]}) vs other=({out_other[2]}, {out_other[3]})"
                )
            return x, y, out_vmd[2], out_vmd[3]

        return x, y



import torch
import torch.nn as nn
from typing import List, Tuple



# ══════════════════════════════════════════════════════════════════════════════
#  Combined QL + WIS loss
# ══════════════════════════════════════════════════════════════════════════════

class QuantileLoss(nn.Module):
    def __init__(self, quantiles: List[float]):
        super().__init__()
        self.register_buffer("q", torch.tensor(quantiles, dtype=torch.float32))
 
    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """
        y_true : (...,)    ground truth
        y_pred : (..., Q)  quantile predictions, Q along the last axis, in the
                  same order as `quantiles`.
        """
        err = y_true.unsqueeze(-1) - y_pred
        q = self.q.to(dtype=y_pred.dtype, device=y_pred.device)
        return torch.maximum(q * err, (q - 1) * err).mean()


def inverse_transform_predictions(predictions, scaler):
    """
    Apply scaler.inverse_transform on predictions while retaining shape.

    predictions: (n_samples, pred_len, n_quantiles)
    scaler: fitted sklearn scaler (StandardScaler, MinMaxScaler, etc.)

    Returns:
        predictions_scaled: (n_samples, pred_len, n_quantiles)
    """
    n_samples, pred_len, n_quantiles = predictions.shape

    # Reshape to 2D for inverse_transform
    # (n_samples, pred_len, n_quantiles) -> (n_samples * pred_len * n_quantiles, 1)
    preds_flat = predictions.reshape(-1, 1)

    # Apply inverse_transform (scaler was fit on original data)
    preds_rescaled = scaler.inverse_transform(preds_flat)

    # Reshape back to original shape
    preds_rescaled = preds_rescaled.reshape(n_samples, pred_len, n_quantiles)

    return preds_rescaled
