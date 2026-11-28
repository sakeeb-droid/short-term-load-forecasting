"""
metrics.py
==========
Probabilistic forecasting evaluation metrics for prediction interval (PI)
and quantile forecast assessment.

All functions accept NumPy arrays and are designed to work with the output
shape convention used in the VMD ensemble pipeline:

    y_true : (N, T)        — ground-truth observations
    y_pred : (N, T, Q)     — quantile predictions
    quantiles : list[float] — quantile levels matching last axis of y_pred

Notation
--------
N   : number of forecast instances (sliding windows)
T   : forecast horizon (time steps)
Q   : number of quantile levels
PI  : prediction interval  [y_pred[..., pi_lo], y_pred[..., pi_hi]]
α   : 1 – nominal coverage  (e.g. 0.04 for a 96 % PI)

Functions
---------
quantile_loss   – mean pinball loss across all quantiles
ais             – average interval score (Winkler score)
mpiw            – mean prediction interval width
pinaw           – PI normalised average width
picp            – PI coverage probability
cwc             – coverage width-based criterion (combined metric)
evaluate_all    – convenience wrapper returning all metrics as a dict
"""

import numpy as np
from typing import List, Optional


# ══════════════════════════════════════════════════════════════════════════════
#  QUANTILE LOSS  (Pinball Loss)
# ══════════════════════════════════════════════════════════════════════════════

def quantile_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: List[float],
) -> float:
    """
    Mean quantile (pinball) loss across all quantile levels.

    For each quantile τ and residual u = y_true − y_pred_τ:
        QL_τ = mean( max(τ·u,  (τ−1)·u) )
    Final score is the mean over all Q quantile levels.

    Parameters
    ----------
    y_true    : ndarray (N, T)
    y_pred    : ndarray (N, T, Q)
    quantiles : list[float], length Q — quantile levels in (0, 1)

    Returns
    -------
    float — mean pinball loss (lower is better)

    Example
    -------
    >>> ql = quantile_loss(y_true, y_pred, [0.02, 0.25, 0.5, 0.75, 0.98])
    """
    q_arr = np.asarray(quantiles, dtype=np.float32)          # (Q,)
    err   = y_true[..., np.newaxis] - y_pred                 # (N, T, Q)
    # err = np.unsqueeze(y_true, axis=-1) - y_pred
    loss  = np.maximum(q_arr * err, (q_arr - 1) * err)       # (N, T, Q)
    return float(loss.mean())


# ══════════════════════════════════════════════════════════════════════════════
#  AVERAGE INTERVAL SCORE  (Winkler Score)
# ══════════════════════════════════════════════════════════════════════════════

def ais(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pi_lo: int,
    pi_hi: int,
    alpha: float,
) -> float:
    """
    Average Interval Score (Winkler, 1972).

    IS_α(y) = (U − L)
              + (2/α) · max(L − y, 0)      ← penalty for y below L
              + (2/α) · max(y − U, 0)      ← penalty for y above U

    AIS = mean over all N·T observations.

    A proper scoring rule that jointly rewards narrow intervals and
    penalises coverage failures with severity 2/α.

    Parameters
    ----------
    y_true : ndarray (N, T)
    y_pred : ndarray (N, T, Q)
    pi_lo  : int — index into last axis for the lower PI bound
    pi_hi  : int — index into last axis for the upper PI bound
    alpha  : float — 1 – nominal coverage (e.g. 0.04 for a 96 % PI)

    Returns
    -------
    float — average interval score (lower is better)

    Example
    -------
    >>> score = ais(y_true, y_pred, pi_lo=0, pi_hi=4, alpha=0.04)
    """
    L, U   = y_pred[..., pi_lo], y_pred[..., pi_hi]
    width  = U - L
    pen_lo = (2.0 / alpha) * np.maximum(L - y_true, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y_true - U, 0.0)
    return float(np.mean(width + pen_lo + pen_hi))


# ══════════════════════════════════════════════════════════════════════════════
#  MEAN PREDICTION INTERVAL WIDTH
# ══════════════════════════════════════════════════════════════════════════════

def mpiw(
    y_pred: np.ndarray,
    pi_lo: int,
    pi_hi: int,
) -> float:
    """
    Mean Prediction Interval Width.

    MPIW = mean( U − L )  over all N·T forecast points.

    Measures sharpness only — must be interpreted alongside PICP.
    A lower MPIW is better provided PICP ≥ nominal coverage.

    Parameters
    ----------
    y_pred : ndarray (N, T, Q)
    pi_lo  : int — index of lower PI bound in last axis
    pi_hi  : int — index of upper PI bound in last axis

    Returns
    -------
    float — mean interval width in the original target units (lower is better)

    Example
    -------
    >>> width = mpiw(y_pred, pi_lo=0, pi_hi=4)
    """
    return float(np.mean(y_pred[..., pi_hi] - y_pred[..., pi_lo]))


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION INTERVAL NORMALISED AVERAGE WIDTH
# ══════════════════════════════════════════════════════════════════════════════

def pinaw(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pi_lo: int,
    pi_hi: int,
) -> float:
    """
    Prediction Interval Normalised Average Width.

    PINAW = MPIW / R

    where R = max(y_true) − min(y_true) is the observed target range.
    Dimensionless — enables comparison across datasets and target scales.

    Parameters
    ----------
    y_true : ndarray (N, T)
    y_pred : ndarray (N, T, Q)
    pi_lo  : int — index of lower PI bound in last axis
    pi_hi  : int — index of upper PI bound in last axis

    Returns
    -------
    float — normalised interval width in [0, 1] (lower is better)

    Example
    -------
    >>> nw = pinaw(y_true, y_pred, pi_lo=0, pi_hi=4)
    """
    R = float(y_true.max() - y_true.min()) + 1e-12
    return mpiw(y_pred, pi_lo, pi_hi) / R


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION INTERVAL COVERAGE PROBABILITY
# ══════════════════════════════════════════════════════════════════════════════

def picp(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pi_lo: int,
    pi_hi: int,
) -> float:
    """
    Prediction Interval Coverage Probability.

    PICP = mean( 1[ L ≤ y ≤ U ] )  over all N·T observations.

    Ideal value equals the nominal coverage (1 − α).
    PICP < nominal → intervals too narrow (overconfident).
    PICP > nominal → intervals too wide (conservative / uninformative).

    Parameters
    ----------
    y_true : ndarray (N, T)
    y_pred : ndarray (N, T, Q)
    pi_lo  : int — index of lower PI bound in last axis
    pi_hi  : int — index of upper PI bound in last axis

    Returns
    -------
    float — empirical coverage in [0, 1] (target: ≥ 1 − α)

    Example
    -------
    >>> cov = picp(y_true, y_pred, pi_lo=0, pi_hi=4)
    """
    L, U = y_pred[..., pi_lo], y_pred[..., pi_hi]
    return float(np.mean((y_true >= L) & (y_true <= U)))


# ══════════════════════════════════════════════════════════════════════════════
#  COVERAGE WIDTH-BASED CRITERION
# ══════════════════════════════════════════════════════════════════════════════

def cwc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pi_lo: int,
    pi_hi: int,
    alpha: float,
    eta: float = 50.0,
) -> float:
    """
    Coverage Width-based Criterion (Khosravi et al., 2011).

    CWC = PINAW · ( 1 + γ(PICP) · exp(−η · (PICP − μ)) )

    where
        μ = 1 − α          nominal coverage level
        γ(PICP) = 1        if PICP < μ  (coverage not met → heavy penalty)
                 = 0        if PICP ≥ μ  (coverage met   → penalty vanishes)

    When PICP < μ the exponential term inflates CWC sharply, forcing the
    optimiser to prioritise coverage before sharpness.  Once PICP ≥ μ the
    objective collapses to PINAW, driving interval tightening.

    Parameters
    ----------
    y_true : ndarray (N, T)
    y_pred : ndarray (N, T, Q)
    pi_lo  : int   — index of lower PI bound in last axis
    pi_hi  : int   — index of upper PI bound in last axis
    alpha  : float — 1 – nominal coverage (e.g. 0.04 for a 96 % PI)
    eta    : float — penalty sharpness; larger values penalise undercoverage
                     more aggressively. Default 50 (standard in literature).

    Returns
    -------
    float — CWC score (lower is better; penalises undercoverage heavily)

    Example
    -------
    >>> score = cwc(y_true, y_pred, pi_lo=0, pi_hi=4, alpha=0.04, eta=50)
    """
    nominal = 1.0 - alpha
    cov     = picp(y_true, y_pred, pi_lo, pi_hi)
    nw      = pinaw(y_true, y_pred, pi_lo, pi_hi)
    gamma   = 1.0 if cov < nominal else 0.0
    penalty = gamma * np.exp(-eta * (cov - nominal))
    return float(nw * (1.0 + penalty))


# ══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: List[float],
    pi_lo: int,
    pi_hi: int,
    alpha: float,
    eta: float = 50.0,
) -> dict:
    """
    Compute all six metrics and return them as a dictionary.

    Parameters
    ----------
    y_true    : ndarray (N, T)
    y_pred    : ndarray (N, T, Q)
    quantiles : list[float], length Q
    pi_lo     : int   — index of lower PI bound
    pi_hi     : int   — index of upper PI bound
    alpha     : float — 1 – nominal coverage
    eta       : float — CWC penalty sharpness (default 50)

    Returns
    -------
    dict with keys: QL, AIS, MPIW, PINAW, PICP, CWC

    Example
    -------
    >>> metrics = evaluate_all(
    ...     y_true, y_pred,
    ...     quantiles = [0.02, 0.25, 0.5, 0.75, 0.98],
    ...     pi_lo=0, pi_hi=4, alpha=0.04
    ... )
    >>> print(metrics)
    """
    return {
        "QL"   : quantile_loss(y_true, y_pred, quantiles),
        "AIS"  : ais(y_true, y_pred, pi_lo, pi_hi, alpha),
        "MPIW" : mpiw(y_pred, pi_lo, pi_hi),
        "PINAW": pinaw(y_true, y_pred, pi_lo, pi_hi),
        "PICP" : picp(y_true, y_pred, pi_lo, pi_hi),
        "CWC"  : cwc(y_true, y_pred, pi_lo, pi_hi, alpha, eta),
    }