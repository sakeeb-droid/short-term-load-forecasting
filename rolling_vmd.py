"""
rolling_vmd.py
===============
Walk-forward (causal) VMD, as an alternative to decomposing the full
series once before splitting into train/val/test.

Why this exists
----------------
Standard "decompose-then-split" VMD lets every mode's value at time t
depend on the ENTIRE input signal, including everything after t -- a
well-documented leakage problem in the decomposition-forecasting
literature (see e.g. VMDNet, arXiv 2509.15394, Sept 2025, which works
on electricity demand data specifically). At each `refresh_every` step,
this module decomposes only [t-window, t) -- data you'd actually have
in a live deployment -- and keeps only the newest `order` points of
that decomposition as the "final" output for those timestamps.

The second problem this handles: VMD's mode ordering isn't guaranteed to
mean the same thing across two separate decomposition runs -- which
matters for a pipeline (like this project's) that trains a SEPARATE
model per mode index assuming stable mode identity. This is handled here
by sorting each window's modes by ascending center frequency (omega):
mode 0 is always the lowest-frequency mode in that window, mode K-1 the
highest. This is a purely local, memoryless operation -- no history, no
matching against a previous window's assignment, so a near-tied pair of
frequencies affects only the one window it happens in and never cascades
into later windows the way a chained Hungarian-matching approach would.
The tradeoff: if two modes' relative frequency RANK genuinely crosses
between windows (not just estimation noise, but the underlying content's
actual frequency ordering changing), sorting will reflect that -- mode
index tracks "current lowest/highest frequency," not "the same physical
component wherever its frequency goes."

Caveats worth knowing before you rely on this
-----------------------------------------------
- The first `window` points have no history to decompose causally --
  they're seeded with a single one-time decomposition of just that
  initial segment. If you report test metrics, don't include this
  warmup segment in val/test; treat it as train-only, same convention
  used in walk-forward evaluation more generally (e.g. an initial
  training period before rolling evaluation begins).
- This is meaningfully slower than one-shot VMD: VMD's ADMM solver
  reruns every `refresh_every` steps rather than once. Refreshing daily
  (refresh_every=24 on hourly data) rather than every single hour is
  the standard practical compromise in the literature (a "moving
  window" / periodic-refresh strategy) -- tune this against your
  compute budget.
- This will very likely produce measurably different (typically worse,
  per the critique literature) downstream forecast metrics than your
  current global-VMD pipeline. That's the point -- run both pipelines
  through to final QL/PICP/MPIW/CWC and compare directly rather than
  assuming the gap is small.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from vmdpy import VMD as _vmdpy_vmd
except ImportError:
    _vmdpy_vmd = None

try:
    import torch
except ImportError:
    torch = None


@dataclass
class RollingVMDConfig:
    K: int = 6                 # number of modes -- match what you already use
    alpha: float = 2000.0      # bandwidth-constraint penalty (vmdpy default-ish)
    window: int = 24 * 14      # history length decomposed at each refresh (e.g. 14 days hourly)
    order: int = 24            # newest points trusted/kept per refresh (e.g. 1 day hourly)
    refresh_every: Optional[int] = None  # defaults to `order` if None -- clean, non-overlapping tiling
    tau: float = 0.0
    tol: float = 1e-7


def _validate_series(series: np.ndarray) -> np.ndarray:
    """Ensure `series` is a 1D (T,) array, converting a stray singleton
    trailing/leading axis and raising a clear error otherwise.

    The most common way this breaks: an sklearn scaler's .transform()/
    .fit_transform() returns a 2D column vector (T, 1), and it's easy to
    forget the .ravel()/.flatten()/.squeeze() afterward. Left uncaught,
    a (T, 1) series silently turns into a 3D (n_windows, window, 1) array
    a few calls deeper (when windows get stacked into a batch), which then
    fails with a confusing "too many values to unpack" deep inside the
    VMD solver instead of a clear message here at the actual source.
    """
    series = np.asarray(series)
    if series.ndim == 2 and 1 in series.shape:
        series = series.reshape(-1)
    if series.ndim != 1:
        raise ValueError(
            f"series must be 1D (T,), got shape {series.shape}. "
            "If this came from an sklearn scaler's .transform()/.fit_transform(), "
            "add .ravel() (or .flatten()/.squeeze()) afterward."
        )
    return series


def _decompose_window(x: np.ndarray, cfg: RollingVMDConfig):
    """Run VMD on a single window, return modes (K, len(x)) and final center frequencies (K,).
    Swap this out if you're using a different VMD implementation than vmdpy --
    everything else in this file only depends on `modes` and `omega`."""
    if _vmdpy_vmd is None:
        raise ImportError("pip install vmdpy, or replace _decompose_window with your existing VMD call.")
    u, u_hat, omega = _vmdpy_vmd(x, cfg.alpha, cfg.tau, cfg.K, 0, 1, cfg.tol)
    omega_final = omega[-1, :]  # last ADMM iteration's center-frequency estimates
    return u, omega_final


def _align_modes(modes: np.ndarray, omega: np.ndarray):
    """Order this window's modes by ascending center frequency: mode 0 =
    lowest frequency (trend-like), mode K-1 = highest (matching the
    convention in the Mode 1..6 plots). Purely local to this window -- no
    history, no matching against a previous window's assignment.

    This replaces an earlier Hungarian-matching-against-previous-window
    approach. That approach chains every window's assignment to the one
    before it, so a single bad match (e.g. two modes with near-tied
    center frequencies) doesn't just mislabel one window -- it corrupts
    the reference every subsequent window matches against, entrenching
    the error. Sorting is memoryless: each window's mode order depends
    only on that window's own omega estimates, so a rank-crossing between
    two close frequencies affects only that one window, never cascades,
    and needs no chained state across the walk-forward loop at all.
    """
    order = np.argsort(omega)
    return modes[order], omega[order]


def _batched_vmd(X: np.ndarray, alpha: float, tau: float, K: int, tol: float, max_iter: int = 500):
    """Batched VMD ADMM solver -- decomposes B independent equal-length
    windows in ONE vectorized pass instead of looping vmdpy.VMD B times.

    Mathematically identical to calling vmdpy.VMD(f, alpha, tau, K, DC=0,
    init=1, tol) once per row of X -- the batch axis only vectorizes B
    independent windows through the same elementwise/FFT ops; it never
    mixes information across windows. Each window gets its own per-window
    convergence check and is frozen (stops updating) the moment its own
    uDiff <= tol, exactly mirroring vmdpy's per-call early exit -- windows
    that need more iterations simply keep going while already-converged
    ones are held fixed, so the result matches what you'd get calling
    vmdpy.VMD on each window individually.

    Only supports DC=0, init=1 (uniformly-spaced omega seed) -- the only
    combination `_decompose_window` above actually uses. Extend if needed.

    Parameters
    ----------
    X : ndarray, shape (B, L)
        B independent windows of equal length L (odd L is trimmed by one
        sample, same convention as vmdpy).

    Returns
    -------
    u     : ndarray, shape (B, K, L)  -- decomposed modes per window
    omega : ndarray, shape (B, K)     -- final center frequencies per window
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 3 and X.shape[-1] == 1:
        X = X[..., 0]
    if X.ndim != 2:
        raise ValueError(f"_batched_vmd expects X of shape (B, L), got {X.shape}")
    B, L = X.shape
    if L % 2:
        X = X[:, :-1]
        L -= 1

    ltemp = L // 2
    fMirr = np.concatenate(
        [np.flip(X[:, :ltemp], axis=1), X, np.flip(X[:, -ltemp:], axis=1)], axis=1
    )
    T = fMirr.shape[1]                                   # = 2*L
    t = np.arange(1, T + 1) / T
    freqs = t - 0.5 - (1.0 / T)                           # (T,) -- shared across the batch
    half = T // 2
    Alpha = alpha * np.ones(K)

    f_hat = np.fft.fftshift(np.fft.fft(fMirr, axis=1), axes=1)   # (B, T)
    f_hat_plus = f_hat.copy()
    f_hat_plus[:, :half] = 0.0

    # Mode-major (K, B, T) layout throughout: selecting a mode (u_hat_plus[k])
    # is then a fully contiguous (B, T) block instead of a strided slice --
    # this is the single biggest speed lever for the per-mode inner loop below.
    omega = np.tile((0.5 / K) * np.arange(K), (B, 1)).T.copy()   # (K, B), init=1
    lambda_hat = np.zeros((B, T), dtype=complex)
    u_hat_plus = np.zeros((K, B, T), dtype=complex)       # "current" iterate, rolling buffer
    sum_uk = np.zeros((B, T), dtype=complex)
    active = np.ones(B, dtype=bool)                       # monotonic: converged windows stay frozen

    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(max_iter - 1):
            if not active.any():
                break

            u_hat_next = u_hat_plus.copy()
            omega_next = omega.copy()
            acc = sum_uk.copy()

            for k in range(K):
                prev_mode = u_hat_next[k - 1] if k > 0 else u_hat_plus[K - 1]
                acc = prev_mode + acc - u_hat_plus[k]
                denom = 1.0 + Alpha[k] * (freqs[None, :] - omega[k][:, None]) ** 2
                cand = (f_hat_plus - acc - lambda_hat / 2.0) / denom
                u_hat_next[k] = np.where(active[:, None], cand, u_hat_plus[k])

                power = np.abs(u_hat_next[k][:, half:]) ** 2
                cand_omega = (freqs[None, half:] * power).sum(axis=1) / power.sum(axis=1)
                omega_next[k] = np.where(active, cand_omega, omega[k])

            cand_lambda = lambda_hat + tau * (u_hat_next.sum(axis=0) - f_hat_plus)
            lambda_next = np.where(active[:, None], cand_lambda, lambda_hat)

            diff = u_hat_next - u_hat_plus                             # (K, B, T)
            uDiff = np.spacing(1) + (1.0 / T) * np.sum((diff * np.conj(diff)).real, axis=(0, 2))
            uDiff = np.abs(uDiff)

            u_hat_plus, omega, lambda_hat, sum_uk = u_hat_next, omega_next, lambda_next, acc
            active = active & (uDiff > tol)

    # --- reconstruct time-domain modes from the (frozen) final spectra, per window
    idxs = np.flip(np.arange(1, half + 1))
    u_hat = np.zeros((K, B, T), dtype=complex)
    u_hat[:, :, half:] = u_hat_plus[:, :, half:]
    u_hat[:, :, idxs] = np.conj(u_hat_plus[:, :, half:])
    u_hat[:, :, 0] = np.conj(u_hat[:, :, -1])

    u = np.real(np.fft.ifft(np.fft.ifftshift(u_hat, axes=2), axis=2))   # (K, B, T)
    u = u[:, :, T // 4: 3 * T // 4]                                     # remove mirror -> (K, B, L)
    u = np.transpose(u, (1, 0, 2))                                      # (B, K, L)

    return u, omega.T   # omega back to (B, K) for the caller


def _batched_vmd_torch(
    X,
    alpha: float,
    tau: float,
    K: int,
    tol: float,
    max_iter: int = 500,
    device: Optional[str] = None,
    dtype=None,
    chunk_size: Optional[int] = None,
):
    """GPU-capable batched VMD ADMM solver -- same algorithm as `_batched_vmd`,
    ported line-for-line to torch so the whole batch of windows runs on GPU.

    Precision note: defaults to complex128 (== numpy's default, and what
    vmdpy uses) so results track the numpy/vmdpy reference closely. Most
    consumer/prosumer GPUs have crippled float64 throughput (often
    1/32-1/64 of float32) -- pass dtype=torch.complex64 for a large speedup
    on that hardware, but be aware it will diverge from the numpy reference
    *more* than the numpy-vs-torch-cpu-complex128 gap does (see the module
    docstring / conversation notes on Hungarian-alignment sensitivity to
    tiny floating point differences -- lower precision means more frequent
    mode-relabeling flips on near-tied windows, not just noisier omega
    estimates). Try complex64 first only if you've confirmed your pipeline
    tolerates occasional mode-label flips, or validate against complex128
    on a held-out slice before trusting it at scale.

    chunk_size splits B windows into sub-batches processed sequentially on
    GPU -- use this if B * T * K complex values won't fit in GPU memory at
    once (a rough budget: complex128 costs 16 bytes/element, complex64
    costs 8; B*T*K*bytes_per_element * ~4 for the working buffers is a
    reasonable estimate to size against your GPU's free memory).

    Parameters / Returns: identical to `_batched_vmd`, except this accepts
    (and returns) numpy arrays regardless of dtype/device -- conversion to
    /from torch happens internally so callers don't need to know torch is
    involved.
    """
    if torch is None:
        raise ImportError("pip install torch to use the torch backend.")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cdtype = dtype or torch.complex128
    rdtype = torch.float32 if cdtype == torch.complex64 else torch.float64

    X_np = np.asarray(X, dtype=np.float64)
    if X_np.ndim == 3 and X_np.shape[-1] == 1:
        X_np = X_np[..., 0]
    if X_np.ndim != 2:
        raise ValueError(f"_batched_vmd_torch expects X of shape (B, L), got {X_np.shape}")
    B_total, L = X_np.shape
    if chunk_size is None:
        chunk_size = B_total

    u_out = np.empty((B_total, K, L if L % 2 == 0 else L - 1), dtype=np.float64)
    omega_out = np.empty((B_total, K), dtype=np.float64)

    for c0 in range(0, B_total, chunk_size):
        c1 = min(c0 + chunk_size, B_total)
        X = torch.as_tensor(X_np[c0:c1], dtype=rdtype, device=device)
        B, L = X.shape
        if L % 2:
            X = X[:, :-1]
            L -= 1

        ltemp = L // 2
        fMirr = torch.cat([X[:, :ltemp].flip(1), X, X[:, -ltemp:].flip(1)], dim=1)
        T = fMirr.shape[1]                                    # = 2*L
        t = torch.arange(1, T + 1, device=device, dtype=rdtype) / T
        freqs = t - 0.5 - (1.0 / T)                            # (T,) -- shared across the batch
        half = T // 2
        Alpha = alpha * torch.ones(K, device=device, dtype=rdtype)

        f_hat = torch.fft.fftshift(torch.fft.fft(fMirr.to(cdtype), dim=1), dim=1)   # (B, T)
        f_hat_plus = f_hat.clone()
        f_hat_plus[:, :half] = 0.0

        # Mode-major (K, B, T) layout -- same reasoning as the numpy version:
        # selecting a mode is then a contiguous (B, T) block, not a strided slice.
        omega = ((0.5 / K) * torch.arange(K, device=device, dtype=rdtype)).unsqueeze(1).repeat(1, B).clone()
        lambda_hat = torch.zeros(B, T, dtype=cdtype, device=device)
        u_hat_plus = torch.zeros(K, B, T, dtype=cdtype, device=device)
        sum_uk = torch.zeros(B, T, dtype=cdtype, device=device)
        active = torch.ones(B, dtype=torch.bool, device=device)

        with torch.no_grad():
            for _ in range(max_iter - 1):
                if not bool(active.any()):
                    break

                u_hat_next = u_hat_plus.clone()
                omega_next = omega.clone()
                acc = sum_uk.clone()

                for k in range(K):
                    prev_mode = u_hat_next[k - 1] if k > 0 else u_hat_plus[K - 1]
                    acc = prev_mode + acc - u_hat_plus[k]
                    denom = 1.0 + Alpha[k] * (freqs.unsqueeze(0) - omega[k].unsqueeze(1)) ** 2
                    cand = (f_hat_plus - acc - lambda_hat / 2.0) / denom
                    u_hat_next[k] = torch.where(active.unsqueeze(1), cand, u_hat_plus[k])

                    power = u_hat_next[k][:, half:].abs() ** 2
                    cand_omega = (freqs[half:].unsqueeze(0) * power).sum(dim=1) / power.sum(dim=1)
                    omega_next[k] = torch.where(active, cand_omega, omega[k])

                cand_lambda = lambda_hat + tau * (u_hat_next.sum(dim=0) - f_hat_plus)
                lambda_next = torch.where(active.unsqueeze(1), cand_lambda, lambda_hat)

                diff = u_hat_next - u_hat_plus
                uDiff = torch.finfo(rdtype).eps + (1.0 / T) * (diff * diff.conj()).real.sum(dim=(0, 2))
                uDiff = uDiff.abs()

                u_hat_plus, omega, lambda_hat, sum_uk = u_hat_next, omega_next, lambda_next, acc
                active = active & (uDiff > tol)

            # --- reconstruct time-domain modes from the (frozen) final spectra
            idxs = torch.arange(1, half + 1, device=device).flip(0)
            u_hat = torch.zeros(K, B, T, dtype=cdtype, device=device)
            u_hat[:, :, half:] = u_hat_plus[:, :, half:]
            u_hat[:, :, idxs] = u_hat_plus[:, :, half:].conj()
            u_hat[:, :, 0] = u_hat[:, :, -1].conj()

            u = torch.fft.ifft(torch.fft.ifftshift(u_hat, dim=2), dim=2).real   # (K, B, T)
            u = u[:, :, T // 4: 3 * T // 4]                                     # remove mirror -> (K, B, L)
            u = u.permute(1, 0, 2)                                              # (B, K, L)

        u_out[c0:c1] = u.to(torch.float64).cpu().numpy()
        omega_out[c0:c1] = omega.T.to(torch.float64).cpu().numpy()

    return u_out, omega_out


def walk_forward_vmd_torch(
    series: np.ndarray,
    cfg: RollingVMDConfig = RollingVMDConfig(),
    device: Optional[str] = None,
    dtype=None,
    chunk_size: Optional[int] = None,
):
    """GPU-capable equivalent of `walk_forward_vmd_batched` -- identical
    inputs/outputs, but the ADMM solve runs via `_batched_vmd_torch`
    (torch, GPU-capable) instead of `_batched_vmd` (numpy, CPU-only). See
    `_batched_vmd_torch`'s docstring for the dtype/chunk_size tradeoffs --
    device defaults to CUDA if available.
    """
    series = _validate_series(series)
    refresh_every = cfg.refresh_every or cfg.order
    assert cfg.order <= cfg.window, "order must not exceed window"
    assert refresh_every <= cfg.order, (
        "refresh_every > order would leave gaps between refreshes; "
        "set refresh_every <= order (default: refresh_every == order)."
    )

    T = len(series)
    starts, ends, keeps, refresh_points = [0], [cfg.window], [cfg.window], [0]
    t = cfg.window
    while t < T:
        window_start = max(0, t - cfg.window)
        keep = min(refresh_every, T - t)
        starts.append(window_start)
        ends.append(t)
        keeps.append(keep)
        refresh_points.append(t)
        t += keep

    X = np.stack([series[s:e] for s, e in zip(starts, ends)], axis=0)
    modes_batch, omega_batch = _batched_vmd_torch(
        X, cfg.alpha, cfg.tau, cfg.K, cfg.tol, device=device, dtype=dtype, chunk_size=chunk_size
    )

    # --- align modes: sort each window by ascending frequency, all at once.
    # No per-window loop and no chained state needed -- each window's sort
    # is independent of every other window's (see _align_modes docstring).
    order = np.argsort(omega_batch, axis=1)                          # (n_windows, K)
    modes_batch = np.take_along_axis(modes_batch, order[:, :, None], axis=1)

    decomposed = np.zeros((cfg.K, T), dtype=np.float64)
    for i in range(len(starts)):
        if i == 0:
            decomposed[:, : cfg.window] = modes_batch[i]
        else:
            keep = keeps[i]
            decomposed[:, ends[i]: ends[i] + keep] = modes_batch[i][:, -keep:]

    return decomposed, refresh_points


def walk_forward_vmd_batched(series: np.ndarray, cfg: RollingVMDConfig = RollingVMDConfig()):
    """Vectorized/batched equivalent of `walk_forward_vmd`: identical
    inputs/outputs, but every window's VMD solve runs as ONE batched numpy
    computation via `_batched_vmd` instead of a Python loop calling
    vmdpy.VMD once per refresh step. Mode alignment (sorting by ascending
    frequency) is now also fully vectorized across the batch in one shot,
    since it no longer depends on any previous window's result.
    """
    series = _validate_series(series)
    refresh_every = cfg.refresh_every or cfg.order
    assert cfg.order <= cfg.window, "order must not exceed window"
    assert refresh_every <= cfg.order, (
        "refresh_every > order would leave gaps between refreshes; "
        "set refresh_every <= order (default: refresh_every == order)."
    )

    T = len(series)

    # --- lay out every window's [start, end) span up front: warmup seed + all refreshes
    starts, ends, keeps, refresh_points = [0], [cfg.window], [cfg.window], [0]
    t = cfg.window
    while t < T:
        window_start = max(0, t - cfg.window)
        keep = min(refresh_every, T - t)
        starts.append(window_start)
        ends.append(t)
        keeps.append(keep)
        refresh_points.append(t)
        t += keep

    X = np.stack([series[s:e] for s, e in zip(starts, ends)], axis=0)   # (n_windows, cfg.window)
    modes_batch, omega_batch = _batched_vmd(X, cfg.alpha, cfg.tau, cfg.K, cfg.tol)

    # --- align modes: sort each window by ascending frequency, all at once
    order = np.argsort(omega_batch, axis=1)                          # (n_windows, K)
    modes_batch = np.take_along_axis(modes_batch, order[:, :, None], axis=1)

    decomposed = np.zeros((cfg.K, T), dtype=np.float64)
    for i in range(len(starts)):
        if i == 0:
            decomposed[:, : cfg.window] = modes_batch[i]
        else:
            keep = keeps[i]
            decomposed[:, ends[i]: ends[i] + keep] = modes_batch[i][:, -keep:]

    return decomposed, refresh_points


def walk_forward_vmd(series: np.ndarray, cfg: RollingVMDConfig = RollingVMDConfig()):
    """
    Returns
    -------
    decomposed : ndarray, shape (K, len(series))
        Causal, mode-aligned decomposition. decomposed[:, :cfg.window] is the
        one-time warmup seed (see caveats above) -- exclude it from val/test
        metrics if you want a strictly leakage-free evaluation.
    refresh_points : list[int]
        Indices where a re-decomposition happened, useful for sanity-checking
        seam locations if you see artifacts at refresh boundaries.
    """
    series = _validate_series(series)
    refresh_every = cfg.refresh_every or cfg.order
    assert cfg.order <= cfg.window, "order must not exceed window"
    assert refresh_every <= cfg.order, (
        "refresh_every > order would leave gaps between refreshes; "
        "set refresh_every <= order (default: refresh_every == order)."
    )

    T = len(series)
    decomposed = np.zeros((cfg.K, T), dtype=np.float64)
    refresh_points = []

    # --- warmup: one-time seed decomposition of the first `window` points.
    # Unavoidable -- there is no earlier history to decompose causally here.
    seed_modes, seed_omega = _decompose_window(series[: cfg.window], cfg)
    seed_modes, seed_omega = _align_modes(seed_modes, seed_omega)
    decomposed[:, : cfg.window] = seed_modes
    refresh_points.append(0)

    # --- walk forward, refreshing every `refresh_every` steps
    t = cfg.window
    while t < T:
        window_start = max(0, t - cfg.window)
        window_slice = series[window_start:t]

        modes, omega = _decompose_window(window_slice, cfg)
        modes, omega = _align_modes(modes, omega)

        keep = min(refresh_every, T - t)
        decomposed[:, t : t + keep] = modes[:, -keep:]
        refresh_points.append(t)
        t += keep

    return decomposed, refresh_points


if __name__ == "__main__":
    import time

    # Smoke test on synthetic data -- replace with your actual ISO-NE series.
    rng = np.random.default_rng(0)
    t = np.arange(24 * 60)
    synthetic = (
        13000
        + 3000 * np.sin(2 * np.pi * t / 24)          # daily cycle
        + 800 * np.sin(2 * np.pi * t / (24 * 7))      # weekly cycle
        + rng.normal(0, 200, size=t.shape)            # noise
    ).astype(np.float64)

    cfg = RollingVMDConfig(K=6, window=24 * 14, order=24, refresh_every=24)

    t0 = time.perf_counter()
    decomposed, refresh_points = walk_forward_vmd(synthetic, cfg)
    t1 = time.perf_counter()
    decomposed_batched, refresh_points_batched = walk_forward_vmd_batched(synthetic, cfg)
    t2 = time.perf_counter()

    print("decomposed shape:", decomposed.shape)
    print("num refreshes:", len(refresh_points))
    print("reconstruction error (sum of modes vs original, post-warmup):",
          np.abs(decomposed[:, cfg.window:].sum(axis=0) - synthetic[cfg.window:]).mean())

    print(f"\nsequential : {t1 - t0:.2f}s")
    print(f"batched    : {t2 - t1:.2f}s   ({(t1 - t0) / (t2 - t1):.2f}x speedup)")
    print("refresh_points identical:", refresh_points == refresh_points_batched)
    diff = np.abs(decomposed[:, cfg.window:] - decomposed_batched[:, cfg.window:])
    print("median abs diff vs sequential:", np.median(diff))
    print("max abs diff vs sequential   :", diff.max(),
          "(sorting is memoryless now -- even a rank-crossing tie-break flip\n"
          " affects only the one window it happens in, never cascades into later\n"
          " windows the way the old Hungarian-chain approach could)")
