"""Timestamp-aware adaptive conformalized quantile regression (NumPy only).

For frozen forecasts [N,H,Q], such as AdditiveQuantileNet [N,24,7].
This is original implementation code; it does not modify models or training.

Suggested experiment
--------------------
2019-2023: model/scaler training; 2024: checkpoint selection;
2025-01 through 2025-06: calibration/development;
2025-07 through available 2026-07 observations: sequential evaluation.
Choose gamma/window on chronological development data, never the test metrics.
To tune within calibration, initialize on Jan-Mar and replay Apr-Jun. Refit on
Jan-Jun for final evaluation; fit resets alpha to its nominal value. Alternatively
replay a combined Apr-2025 onward batch and score only July onward, preserving
the alpha trajectory from the development warm-up. State this choice in a paper.

Methods
-------
Symmetric CQR scores: max(q_lower-y, y-q_upper).
Asymmetric scores: q_lower-y and y-q_upper, targeting alpha/2 per tail.
Each horizon has its own rolling score buffer and adaptive miscoverage level.
Upon feedback, alpha_next = clip(alpha_now + gamma*(target_alpha - miss)).
Misses are computed against the STORED calibrated interval actually issued,
not a retrospectively recomputed interval. Only the matching horizon updates.

The correction uses the ceil((n+1)*(1-alpha)) order statistic, without linear
interpolation. To keep forecasts finite, ranks above n are capped at n and
reported in Result.rank_capped. Alpha is projected to user-specified bounds.
Expansion-only corrections are the default to preserve the raw inner quantiles.
These safeguards, rolling buffers, and delayed multi-horizon feedback make this
a practical ACI-style extension, not an exact replication of the ACI theorem.
No finite-sample or conditional coverage guarantee is asserted for dependent
overlapping time series. Coverage is per forecast/horizon, NOT simultaneous
coverage of the entire H-hour path. Plain rolling CQR is gamma=0; fixed CQR
also requires update_scores=False.

Timing contract
---------------
Origin = the forecast issue time (typically last observed context timestamp).
Targets must be strictly after origin, with the same horizon offsets per row.
At origin t, feedback with target_time + observation_delay <= t is processed
BEFORE issuing the new interval. Use actual timestamps in a common UTC time
basis, not positional guesses or local wall times across DST transitions.
Calendar boundaries use [start,end); windows straddling a boundary are dropped.
Historical contexts may overlap earlier periods. Validation/checkpoint-selected
observations should not be described as an untouched calibration set.

replay() is an offline chronological simulation. It receives evaluation targets
but reads each value for UPDATES only when its availability time is reached.
Array validation can inspect values in advance to reject malformed inputs; it
does not fit on them. The last still-pending outcomes are not flushed after the
last forecast. Each replay starts from the fitted calibration state, allowing
repeatable comparisons; to retain adaptive history, replay one continuous batch.

Bounds and quantiles
--------------------
Results contain separate lower/upper arrays. Raw quantile predictions are never
modified. Correcting one interval does not recalibrate all seven quantiles.
If reporting QL, distinguish raw model QL from any explicitly modified outputs.
Use a common scale for calibration/test predictions and targets, preferably MW.
No division by PICP or arbitrary multiplier is used to enlarge the intervals.

References (method descriptions, not copied implementation)
https://arxiv.org/abs/1905.03222  Romano, Patterson & Candes (2019), CQR
https://arxiv.org/abs/2106.00170  Gibbs & Candes (2021), ACI
"""

from collections import deque
from dataclasses import dataclass
import heapq
import numpy as np

DEFAULT_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _times(values, name):
    try:
        raw = np.asarray(values)
        if raw.dtype.kind in 'iuf':
            raise ValueError('Numeric timestamp arrays are ambiguous')
        out = raw.astype('datetime64[ns]')
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{name} must contain explicit datetime timestamps') from exc
    if np.isnat(out).any():
        raise ValueError(f'{name} contains NaT')
    return out


def hourly_timestamps(first_target_times, horizon=24):
    """Return (origins, target_times) from the TRUE first target time per window.

    Assumes hourly targets and issue time exactly one hour before first target.
    first_target_times must be metadata aligned with the prediction rows. Do not
    infer it from row count if the loader was shuffled or windows were filtered.
    """
    first = _times(first_target_times, 'first_target_times')
    if first.ndim != 1 or int(horizon) != horizon or horizon < 1:
        raise ValueError('Expected first_target_times=(N,), positive integer horizon')
    targets = first[:, None] + np.arange(int(horizon)) * np.timedelta64(1, 'h')
    return first - np.timedelta64(1, 'h'), targets


@dataclass
class ForecastBatch:
    """Aligned frozen model outputs, truths and timestamps; no sorting is hidden.

    predictions: (N,H,Q), targets: (N,H) or (N,H,1), origins: (N,),
    target_times: (N,H). All numerical inputs must be finite and same scale.
    Quantiles must already be nondecreasing. Repeated timestamps in overlapping
    windows must have the same target value (checked during construction).
    """
    predictions: np.ndarray
    targets: np.ndarray
    origins: np.ndarray
    target_times: np.ndarray

    def __post_init__(self):
        self.predictions = np.asarray(self.predictions, dtype=np.float64)
        self.targets = np.asarray(self.targets, dtype=np.float64)
        if self.targets.ndim == 3 and self.targets.shape[-1] == 1:
            self.targets = self.targets[..., 0]
        self.origins = _times(self.origins, 'origins')
        self.target_times = _times(self.target_times, 'target_times')
        p = self.predictions
        if p.ndim != 3 or min(p.shape) < 1:
            raise ValueError('predictions must have nonempty shape (N,H,Q)')
        if self.targets.shape != p.shape[:2] or self.target_times.shape != p.shape[:2]:
            raise ValueError('targets and target_times must match (N,H)')
        if self.origins.shape != (len(p),):
            raise ValueError('origins must have shape (N,)')
        if not np.isfinite(p).all() or not np.isfinite(self.targets).all():
            raise ValueError('Predictions and targets must be finite')
        if np.any(np.diff(p, axis=-1) < 0):
            raise ValueError('Crossed input quantiles: resolve upstream, do not silently sort')
        if np.any(np.diff(self.origins) <= np.timedelta64(0, 'ns')):
            raise ValueError('Origins must be strictly increasing; disable loader shuffle')
        offsets = self.target_times - self.origins[:, None]
        if np.any(offsets <= np.timedelta64(0, 'ns')):
            raise ValueError('Every target must occur strictly after its forecast origin')
        if np.any(np.diff(offsets, axis=1) <= np.timedelta64(0, 'ns')):
            raise ValueError('Target times must increase within each window')
        if np.any(offsets != offsets[0]):
            raise ValueError('Horizon offsets vary between rows; check timestamps/DST')
        _, first, inverse = np.unique(self.target_times, return_index=True, return_inverse=True)
        y = self.targets.ravel()
        if not np.allclose(y, y[first][inverse.ravel()], rtol=1e-6, atol=1e-8):
            raise ValueError('Overlapping windows disagree on truth at the same timestamp')

    def between(self, start, end):
        """Select windows with ALL target times inside [start,end)."""
        start, end = _times([start, end], 'split boundaries')
        if end <= start:
            raise ValueError('end must be after start')
        keep = (self.target_times[:, 0] >= start) & (self.target_times[:, -1] < end)
        if not keep.any():
            raise ValueError('No complete target windows inside requested period')
        return ForecastBatch(self.predictions[keep], self.targets[keep],
                             self.origins[keep], self.target_times[keep])


def _order_statistic(scores, alpha):
    """Finite rank convention; cap is explicit rather than an implicit infinity."""
    values = np.asarray(scores, dtype=float)
    n = len(values)
    # nextafter avoids 19.000000000000004 being rounded to rank 20.
    k = int(np.ceil(np.nextafter((n + 1) * (1.0 - alpha), -np.inf)))
    capped = k > n
    k = min(n, max(1, k))
    return float(np.partition(values, k - 1)[k - 1]), capped


def interval_metrics(y, lower, upper, coverage=0.90):
    """Coverage, tail misses, width and SINGLE-interval score (not multi-PI AIS).

    Returns aggregate and horizon-wise metrics. Every origin/horizon pair is
    counted, as in stride-1 evaluation; it is not a unique-timestamp average.
    Targets and intervals must have shape (N,H). Does not calculate QL or CWC.
    """
    y, lower, upper = [np.asarray(a, dtype=float) for a in (y, lower, upper)]
    if y.ndim != 2 or lower.shape != y.shape or upper.shape != y.shape or y.size == 0:
        raise ValueError('Expected identical nonempty (N,H) shapes')
    if not 0 < coverage < 1 or not all(np.isfinite(a).all() for a in (y, lower, upper)):
        raise ValueError('Invalid coverage or non-finite values')
    if np.any(lower > upper):
        raise ValueError('Lower bound exceeds upper bound')
    below, above = y < lower, y > upper
    width = upper - lower
    score = width + 2.0 / (1 - coverage) * (np.maximum(lower-y, 0) + np.maximum(y-upper, 0))
    terms = {'PICP': ~(below | above), 'below_lower': below, 'above_upper': above,
             'MPIW': width, 'interval_score': score}
    return {**{name: float(value.mean()) for name, value in terms.items()},
            'by_horizon': {name: value.mean(axis=0) for name, value in terms.items()}}


@dataclass
class CQRResult:
    lower: np.ndarray                    # (N,H)
    upper: np.ndarray                    # (N,H)
    corrections: np.ndarray              # (N,H,T), T=2 asymmetric or 1 symmetric
    alpha_used: np.ndarray               # (N,H,T), state BEFORE issuing each forecast
    rank_capped: np.ndarray              # (N,H,T), finite quantile rank was capped
    feedback_count: np.ndarray           # (N,H), matured test feedback before issuance
    alpha_clips: np.ndarray              # (H,T), projected update count
    pending_count: int                   # targets unavailable at the last origin
    coverage: float

    def metrics(self, targets):
        return interval_metrics(targets, self.lower, self.upper, self.coverage)


class AdaptiveCQR:
    """Rolling CQR with bounded, horizon-specific ACI updates and delayed feedback.

    mode='asymmetric': two tail corrections (default); 'symmetric': standard
    max-residual score with one correction for both ends.
    window_size is NUMBER OF SCORES PER HORIZON, not number of hours by itself.
    For hourly stride-1 origins, 720 scores span ~30 days; for daily origins,
    720 scores span ~720 days. min_samples must fit within the initialization set.
    gamma is a step per matured forecast/horizon, not per batch or day. Its default
    is only a starting configuration, not a tuned value for the user's data.
    observation_delay is additional reporting latency AFTER target time.

    expand_only=True keeps corrections >=0. False permits interval contraction;
    replay raises if contraction creates reversed bounds. Alpha projection and
    finite rank caps are reported, and are NOT a theoretical coverage guarantee.
    """
    def __init__(self, quantiles=DEFAULT_QUANTILES, coverage=0.90,
                 mode='asymmetric', window_size=720, min_samples=100,
                 gamma=0.001, alpha_bounds=(0.001, 0.50), expand_only=True,
                 update_scores=True, observation_delay=np.timedelta64(0, 'h')):
        self.quantiles = np.asarray(quantiles, dtype=float)
        if self.quantiles.ndim != 1 or not np.isfinite(self.quantiles).all() or (
                np.any(np.diff(self.quantiles) <= 0) or np.any(self.quantiles <= 0)
                or np.any(self.quantiles >= 1)):
            raise ValueError('quantiles must be finite, strictly increasing, inside (0,1)')
        if not np.isfinite(coverage) or not 0 < coverage < 1:
            raise ValueError('coverage must be inside (0,1)')
        self.coverage = float(coverage)
        a = 1 - coverage
        lo, hi = np.flatnonzero(np.isclose(self.quantiles, a/2)), np.flatnonzero(np.isclose(self.quantiles, 1-a/2))
        if len(lo) != 1 or len(hi) != 1:
            raise ValueError('quantiles must contain the two nominal interval endpoints')
        self.lower_index, self.upper_index = int(lo[0]), int(hi[0])
        if mode not in ('symmetric', 'asymmetric'):
            raise ValueError('mode must be symmetric or asymmetric')
        if int(window_size) != window_size or int(min_samples) != min_samples or not 1 <= min_samples <= window_size:
            raise ValueError('Require integer 1 <= min_samples <= window_size')
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError('gamma must be finite and nonnegative')
        bounds = np.asarray(alpha_bounds, dtype=float)
        if bounds.shape != (2,) or not 0 < bounds[0] < bounds[1] < 1:
            raise ValueError('Require 0 < alpha_bounds[0] < alpha_bounds[1] < 1')
        self.mode, self.window_size, self.min_samples = mode, int(window_size), int(min_samples)
        self.gamma, self.alpha_bounds = float(gamma), bounds
        self.expand_only, self.update_scores = bool(expand_only), bool(update_scores)
        self.target_alpha = np.array([a/2, a/2] if mode == 'asymmetric' else [a])
        if np.any(self.target_alpha < bounds[0]) or np.any(self.target_alpha > bounds[1]):
            raise ValueError('alpha_bounds must include the nominal tail/interval alpha')
        if not isinstance(observation_delay, np.timedelta64):
            raise TypeError('observation_delay must be a numpy.timedelta64')
        self.observation_delay = observation_delay.astype('timedelta64[ns]')
        if np.isnat(self.observation_delay) or self.observation_delay < np.timedelta64(0, 'ns'):
            raise ValueError('observation_delay must be finite and nonnegative')
        self._initial_scores = None

    def _scores(self, lower, upper, y):
        if self.mode == 'asymmetric':
            return np.stack([lower-y, y-upper], axis=-1)
        return np.maximum(lower-y, y-upper)[..., None]

    def fit(self, calibration, *, as_of):
        """Initialize from scores whose outcomes are ALL available by as_of.

        Does not use training residuals, optimize settings, or adapt alpha.
        Stores the most recent window_size scores per horizon. as_of is the
        intended first evaluation origin, or an earlier legitimate cutoff.
        """
        if not isinstance(calibration, ForecastBatch):
            raise TypeError('calibration must be a ForecastBatch')
        if calibration.predictions.shape[-1] != len(self.quantiles):
            raise ValueError('Prediction quantile count differs from configured levels')
        as_of = _times(as_of, 'as_of')
        if as_of.ndim != 0:
            raise ValueError('as_of must be a scalar timestamp')
        if np.any(calibration.target_times + self.observation_delay > as_of):
            raise ValueError('Calibration contains outcomes not yet available at as_of')
        if len(calibration.predictions) < self.min_samples:
            raise ValueError('Insufficient calibration samples per horizon')
        p = calibration.predictions
        self._initial_scores = self._scores(p[..., self.lower_index], p[..., self.upper_index],
                                            calibration.targets)[-self.window_size:].copy()
        self._offsets = (calibration.target_times[0] - calibration.origins[0]).copy()
        self._fit_as_of = as_of.copy()
        self._last_calibration_target = calibration.target_times.max()
        return self

    def replay(self, evaluation):
        """Calibrate sequentially; each call starts afresh from fitted scores.

        Missing origins are allowed. All feedback matured since the last origin
        is applied in chronological availability order before issuing the next.
        Only outcomes associated with issued evaluation forecasts enter updates;
        feedback from boundary-crossing windows excluded by between() is omitted.
        This is an offline simulator, not an API for ingesting live measurements.
        """
        if self._initial_scores is None:
            raise RuntimeError('Call fit(calibration, as_of=...) first')
        if not isinstance(evaluation, ForecastBatch):
            raise TypeError('evaluation must be a ForecastBatch')
        p = evaluation.predictions
        n, horizon, q = p.shape
        if q != len(self.quantiles) or horizon != len(self._offsets):
            raise ValueError('Calibration and evaluation shapes differ')
        if not np.array_equal(evaluation.target_times[0]-evaluation.origins[0], self._offsets):
            raise ValueError('Calibration and evaluation horizon offsets differ')
        if evaluation.origins[0] < self._fit_as_of:
            raise ValueError('Evaluation starts before calibration as_of')
        if evaluation.target_times.min() <= self._last_calibration_target:
            raise ValueError('Calibration and evaluation target periods must not overlap')
        tails = len(self.target_alpha)
        buffers = [[deque(self._initial_scores[:, h, j], maxlen=self.window_size)
                    for j in range(tails)] for h in range(horizon)]
        alpha = np.broadcast_to(self.target_alpha, (horizon, tails)).copy()
        clips = np.zeros((horizon, tails), dtype=int)
        counts = np.zeros(horizon, dtype=int)
        lower, upper = np.empty((n, horizon)), np.empty((n, horizon))
        corrections = np.empty((n, horizon, tails))
        alpha_used = np.empty_like(corrections)
        capped = np.zeros(corrections.shape, dtype=bool)
        feedback = np.zeros((n, horizon), dtype=int)
        # Heap holds availability times and indices, never future target values.
        pending = []
        availability = (evaluation.target_times + self.observation_delay).astype(np.int64)
        origins = evaluation.origins.astype(np.int64)
        raw_l, raw_u = p[..., self.lower_index], p[..., self.upper_index]
        for i, now in enumerate(origins):
            while pending and pending[0][0] <= now:
                _, old_i, h = heapq.heappop(pending)
                y = evaluation.targets[old_i, h]  # Read for update only AFTER maturity.
                if self.mode == 'asymmetric':
                    miss = np.array([y < lower[old_i, h], y > upper[old_i, h]], dtype=float)
                else:
                    miss = np.array([y < lower[old_i, h] or y > upper[old_i, h]], dtype=float)
                proposed = alpha[h] + self.gamma * (self.target_alpha - miss)
                clips[h] += (proposed < self.alpha_bounds[0]) | (proposed > self.alpha_bounds[1])
                alpha[h] = np.clip(proposed, *self.alpha_bounds)
                if self.update_scores:
                    scores = self._scores(raw_l[old_i, h], raw_u[old_i, h], y)
                    for j in range(tails):
                        buffers[h][j].append(float(scores[j]))
                counts[h] += 1
            alpha_used[i], feedback[i] = alpha, counts
            for h in range(horizon):
                for j in range(tails):
                    c, cap = _order_statistic(buffers[h][j], alpha[h, j])
                    corrections[i, h, j] = max(0.0, c) if self.expand_only else c
                    capped[i, h, j] = cap
            lower[i] = raw_l[i] - corrections[i, :, 0]
            upper[i] = raw_u[i] + corrections[i, :, -1]
            if np.any(lower[i] > upper[i]):
                raise ValueError('Contracted interval is empty; use expand_only=True')
            for h in range(horizon):
                heapq.heappush(pending, (int(availability[i, h]), i, h))
        return CQRResult(lower, upper, corrections, alpha_used, capped, feedback,
                         clips, len(pending), self.coverage)


__all__ = ['DEFAULT_QUANTILES', 'ForecastBatch', 'AdaptiveCQR', 'CQRResult',
           'hourly_timestamps', 'interval_metrics']
