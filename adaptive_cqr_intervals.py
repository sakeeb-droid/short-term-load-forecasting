"""Adaptive CQR for configurable quantile endpoints and multiple intervals.

Standalone NumPy-only module; does not import adaptive_cqr.py. Model forecasts
have shape (N,H,Q), truths (N,H), and true timestamps identify each origin and
future target. Values must use a common scale, preferably MW.

Single pair:
    calibrator = AdaptiveCQR(lower_quantile=0.10, upper_quantile=0.90)
    result = calibrator.fit(calibration, as_of=evaluation.origins[0]).replay(evaluation)

All usual intervals:
    results = calibrate_intervals(calibration, evaluation,
        intervals=[(0.05,0.95), (0.10,0.90), (0.25,0.75)])
    # pandas.DataFrame(comparison_rows(results, evaluation))

Use THIS module's ForecastBatch for both calibration and evaluation. Existing
batch objects can be converted as:
    calibration = ForecastBatch(old.predictions, old.targets, old.origins, old.target_times)

Endpoint levels must exist in the input quantiles. Nominal coverage is q_hi-q_lo.
Asymmetric mode targets lower miss probability q_lo and upper miss probability
1-q_hi, including noncentral intervals such as (0.10,0.75). Symmetric max-score
mode is restricted to central intervals and targets total miscoverage.
Each pair/horizon/tail has independent state. Multiple intervals may cross;
nesting_diagnostics reports this without changing predictions or feedback.
Results are separate interval bounds, NOT a jointly calibrated Q-channel tensor.
The raw quantiles (including the median) are never overwritten. For central
intervals the metric is the standard interval score; for noncentral intervals
quantile_interval_score uses the appropriate unequal tail penalties.

Only outcomes available at target_time + observation_delay <= current origin
update the score buffers and alpha. Misses use the interval actually issued.
Use chronological, unshuffled data in UTC or another uniform hourly time basis.
replay starts from the fitted state every call; do not call it separately per
minibatch. Missing origins are allowed. Unmatured last forecasts stay pending.
Calibration outcomes must all be available before evaluation, with disjoint
calibration/evaluation target periods. A validation set reused after checkpoint
selection is not an independent calibration set; disclose this in an experiment.
Choose settings on development data, then keep them fixed during evaluation.

window_size counts observations per horizon (720 is ~30 days at stride 1).
min_samples is per horizon. gamma=0 gives rolling CQR; also set
update_scores=False for fixed corrections. fit resets alpha to nominal values.
expand_only=True prevents contraction and empty individual intervals; it does
not ensure nesting across independently calibrated intervals. Alpha bounds and
finite-rank caps are explicit safeguards recorded in result diagnostics.
This is a bounded, delayed ACI-style implementation, not an exact replication
of a coverage theorem. No finite-sample, conditional, or simultaneous-path
coverage guarantee is claimed for overlapping dependent forecasts.

References (methods; implementation is original):
https://arxiv.org/abs/1905.03222 (CQR)
https://arxiv.org/abs/2106.00170 (ACI)
"""

from collections import deque
from dataclasses import dataclass
import heapq
import numpy as np

DEFAULT_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _endpoints(coverage, lower_quantile, upper_quantile):
    """Resolve explicit endpoints or the backwards-compatible central coverage."""
    if (lower_quantile is None) != (upper_quantile is None):
        raise ValueError('Provide both lower_quantile and upper_quantile')
    if lower_quantile is None:
        coverage = 0.90 if coverage is None else float(coverage)
        if not np.isfinite(coverage) or not 0 < coverage < 1:
            raise ValueError('coverage must be finite and inside (0,1)')
        lower_quantile, upper_quantile = (1-coverage)/2, (1+coverage)/2
    lo, hi = float(lower_quantile), float(upper_quantile)
    if not np.isfinite([lo, hi]).all() or not 0 < lo < hi < 1:
        raise ValueError('Require 0 < lower_quantile < upper_quantile < 1')
    width = hi-lo
    if coverage is not None and not np.isclose(float(coverage), width, rtol=0, atol=1e-10):
        raise ValueError('coverage must equal upper_quantile - lower_quantile')
    return lo, hi, width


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


def interval_metrics(y, lower, upper, coverage=None, *, lower_quantile=None, upper_quantile=None):
    """Coverage, tail misses, width and SINGLE-interval score (not multi-PI AIS).

    For central intervals, interval_score is the usual Winkler score. For
    unequal tails, quantile_interval_score uses penalties 1/q_lo and 1/(1-q_hi);
    it targets the selected endpoints and is not the central Winkler score.
    Returns aggregate and horizon-wise metrics. Every origin/horizon pair is
    counted, as in stride-1 evaluation; it is not a unique-timestamp average.
    Targets and intervals must have shape (N,H). Does not calculate QL or CWC.
    """
    q_lo, q_hi, coverage = _endpoints(coverage, lower_quantile, upper_quantile)
    y, lower, upper = [np.asarray(a, dtype=float) for a in (y, lower, upper)]
    if y.ndim != 2 or lower.shape != y.shape or upper.shape != y.shape or y.size == 0:
        raise ValueError('Expected identical nonempty (N,H) shapes')
    if not 0 < coverage < 1 or not all(np.isfinite(a).all() for a in (y, lower, upper)):
        raise ValueError('Invalid coverage or non-finite values')
    if np.any(lower > upper):
        raise ValueError('Lower bound exceeds upper bound')
    below, above = y < lower, y > upper
    width = upper - lower
    score = width + np.maximum(lower-y, 0) / q_lo + np.maximum(y-upper, 0) / (1-q_hi)
    score_name = 'interval_score' if np.isclose(q_lo, 1-q_hi, rtol=0, atol=1e-10) else 'quantile_interval_score'
    terms = {'PICP': ~(below | above), 'below_lower': below, 'above_upper': above,
             'MPIW': width, score_name: score}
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
    lower_quantile: float
    upper_quantile: float

    def metrics(self, targets):
        return interval_metrics(targets, self.lower, self.upper,
                                lower_quantile=self.lower_quantile, upper_quantile=self.upper_quantile)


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
    def __init__(self, quantiles=DEFAULT_QUANTILES, coverage=None,
                 mode='asymmetric', window_size=720, min_samples=100,
                 gamma=0.001, alpha_bounds=(0.001, 0.999), expand_only=True,
                 update_scores=True, observation_delay=np.timedelta64(0, 'h'), *,
                 lower_quantile=None, upper_quantile=None):
        self.quantiles = np.asarray(quantiles, dtype=float)
        if self.quantiles.ndim != 1 or len(self.quantiles) < 2 or not np.isfinite(self.quantiles).all() or (
                np.any(np.diff(self.quantiles) <= 0) or np.any(self.quantiles <= 0)
                or np.any(self.quantiles >= 1)):
            raise ValueError('quantiles must be finite, strictly increasing, inside (0,1)')
        q_lo, q_hi, coverage = _endpoints(coverage, lower_quantile, upper_quantile)
        self.lower_quantile, self.upper_quantile = q_lo, q_hi
        self.coverage = coverage
        a = 1 - coverage
        lo = np.flatnonzero(np.isclose(self.quantiles, q_lo, rtol=0, atol=1e-10))
        hi = np.flatnonzero(np.isclose(self.quantiles, q_hi, rtol=0, atol=1e-10))
        if len(lo) != 1 or len(hi) != 1:
            raise ValueError('Both endpoint quantiles must occur in quantiles; no interpolation is performed')
        self.lower_index, self.upper_index = int(lo[0]), int(hi[0])
        if mode not in ('symmetric', 'asymmetric'):
            raise ValueError('mode must be symmetric or asymmetric')
        if mode == 'symmetric' and not np.isclose(q_lo, 1-q_hi, rtol=0, atol=1e-10):
            raise ValueError('Use asymmetric mode for unequal nominal tail probabilities')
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
        self.target_alpha = np.array([q_lo, 1-q_hi] if mode == 'asymmetric' else [a])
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

        Does not optimize settings or adapt alpha. The caller is responsible
        for the provenance of calibration residuals (including validation reuse).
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
                         clips, len(pending), self.coverage, self.lower_quantile, self.upper_quantile)


DEFAULT_INTERVALS = ((0.05, 0.95), (0.10, 0.90), (0.25, 0.75))


def calibrate_intervals(calibration, evaluation, *, intervals=DEFAULT_INTERVALS,
                        quantiles=DEFAULT_QUANTILES, as_of=None, **cqr_options):
    """Fit/replay each selected pair with independent horizon/tail states.

    Returns {(lower_quantile, upper_quantile): CQRResult}. Defaults to the
    90%, 80%, and 50% central intervals. Supply any list of existing endpoint
    pairs, including unequal-tail intervals in asymmetric mode. Repeated pairs
    and conflicting coverage/endpoint options are rejected. Each replay resets
    to calibration; concatenate evaluation periods before calling to keep history.
    This does not enforce nesting or jointly calibrate a quantile function.
    """
    forbidden = {'coverage', 'lower_quantile', 'upper_quantile'} & cqr_options.keys()
    if forbidden:
        raise ValueError('Specify endpoints through intervals, not cqr_options')
    pairs = []
    for pair in intervals:
        if len(pair) != 2:
            raise ValueError('Each interval must contain exactly two quantile levels')
        lo, hi, _ = _endpoints(None, *pair)
        if (lo, hi) in pairs:
            raise ValueError('Duplicate interval pair')
        pairs.append((lo, hi))
    if not pairs:
        raise ValueError('At least one interval is required')
    if as_of is None:
        as_of = evaluation.origins[0]
    # Validate all configurations before beginning any simulations.
    models = [AdaptiveCQR(quantiles=quantiles, lower_quantile=lo,
                          upper_quantile=hi, **cqr_options) for lo, hi in pairs]
    return {pair: model.fit(calibration, as_of=as_of).replay(evaluation)
            for pair, model in zip(pairs, models)}


def comparison_rows(results, evaluation, quantiles=DEFAULT_QUANTILES):
    """Flat raw/calibrated metrics, suitable for pandas.DataFrame(rows).

    Does not compute QL, CWC, or multi-interval AIS. Independent interval bounds
    should not silently replace channels of the original quantile predictions.
    """
    q = np.asarray(quantiles, dtype=float)
    if q.ndim != 1 or len(q) != evaluation.predictions.shape[-1] or not np.isfinite(q).all() or np.any(np.diff(q) <= 0):
        raise ValueError('quantiles must match the prediction channel order')
    rows = []
    for (lo, hi), result in results.items():
        il = np.flatnonzero(np.isclose(q, lo, rtol=0, atol=1e-10))
        iu = np.flatnonzero(np.isclose(q, hi, rtol=0, atol=1e-10))
        if len(il) != 1 or len(iu) != 1:
            raise ValueError('Interval endpoints absent from quantiles')
        raw = interval_metrics(evaluation.targets, evaluation.predictions[..., il[0]],
                               evaluation.predictions[..., iu[0]],
                               lower_quantile=lo, upper_quantile=hi)
        for method, metrics in [('Raw', raw), ('Adaptive CQR', result.metrics(evaluation.targets))]:
            rows.append(dict(lower_quantile=lo, upper_quantile=hi, nominal_coverage=hi-lo,
                             method=method, **{k: v for k, v in metrics.items() if k != 'by_horizon'}))
    return rows


def nesting_diagnostics(results):
    """Report violations for every nominally nested pair; never modify bounds.

    A violation occurs if an outer lower bound is above an inner lower bound,
    or its upper bound is below the inner upper bound. Rates average over (N,H).
    Calibration is separate for each pair, so nesting is not guaranteed.
    """
    rows = []
    for outer, a in results.items():
        for inner, b in results.items():
            if outer == inner or not (outer[0] <= inner[0] and outer[1] >= inner[1]):
                continue
            if a.lower.shape != b.lower.shape:
                raise ValueError('Results must refer to the same evaluation shape')
            bad = (a.lower > b.lower) | (a.upper < b.upper)
            rows.append(dict(outer=outer, inner=inner, violation_rate=float(bad.mean())))
    return rows


__all__ = ['DEFAULT_QUANTILES', 'DEFAULT_INTERVALS', 'ForecastBatch', 'AdaptiveCQR',
           'CQRResult', 'hourly_timestamps', 'interval_metrics', 'calibrate_intervals',
           'comparison_rows', 'nesting_diagnostics']
