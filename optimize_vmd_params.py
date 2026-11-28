"""Optimize VMD alpha/tau using pyMetaheuristic's installed algorithms.

Installation (tested backend):
    python -m pip install "pymetaheuristic==7.4.4" sktime

The previous notebook call remains valid and defaults to optimizer="agsk".
No code from the former local metaheuristics.py is used. Other supported
backends are "woa" (plain WOA, NOT IWOA-GM) and "pso". All search updates
and AGSK parameter/population adaptation are delegated to pyMetaheuristic.
This is a library adapter, not a claim of independently verified paper fidelity.
Library: https://github.com/Valdecy/pyMetaheuristic

The objective is unchanged: average recency-weighted reconstruction MSE on
historical windows, using weights linspace(0.1,1,T)**recency_power. K remains
fixed (default 6). VMD uses DC=0, init=1 and the specified tolerance. Match these
settings, scaling, and window length to the forecasting pipeline. Odd-length
windows are rejected because VMD may truncate them. No future targets are used.

Validation windows are evaluated ONCE at the final chosen parameters. Their
score does not influence optimization. If that score guides subsequent tuning,
those windows are development data. Lower reconstruction error does not prove
better forecast QL/coverage or superior frequency separation. Near-zero errors
can make this objective weakly discriminative; no forecasting claim is made.

Return value: (alpha, tau, train_error, val_error, history).
History is a list of best-so-far training errors after initialization and each
recorded backend step; a final partial-budget step is included if necessary.
Pass return_details=True for a sixth value with evaluation counts, version,
termination reason, and evaluation-indexed traces. Plot comparisons against
objective evaluations, not just generations when population sizes differ.

max_iter maps to backend max_steps. Optional max_evaluations is a hard search
objective-call cap, INCLUDING initialization; validation is outside that cap.
With both limits supplied, the first reached stops the run. Use max_iter=None
with max_evaluations set for comparisons controlled by evaluation count.
Each valid objective call invokes VMD once per training window (no caching).

Invalid user input fails before the search. Numeric decomposition failures get
an explicit finite penalty, are counted, and produce a warning; if every trial
fails, the wrapper raises rather than returning a spurious optimum. The default
penalty is 1e100; finite valid errors must be below it. Unexpected programming
errors propagate. Python/NumPy global RNG state is restored after the backend
call, but do not run this wrapper concurrently in threads sharing those RNGs.
Use separate processes and record the backend version and seed for experiments.
"""

from importlib.metadata import version
import random
import warnings
import numpy as np

__all__ = ["recency_weighted_reconstruction_error", "make_vmd_objective",
           "optimize_vmd_params"]


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _settings(K, recency_power, tol):
    K = _integer(K, "K", 1)
    if not np.isfinite(recency_power) or recency_power < 0:
        raise ValueError("recency_power must be finite and nonnegative")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    return K, float(recency_power), float(tol)


def _prepare_windows(windows, name, recency_power):
    if windows is None:
        raise ValueError(f"{name} must contain at least one window")
    prepared = []
    for i, values in enumerate(windows):
        window = np.asarray(values, dtype=np.float64)
        if window.ndim == 2 and window.shape[1] == 1:
            window = window[:, 0]
        if window.ndim != 1 or len(window) < 4 or len(window) % 2:
            raise ValueError(f"{name}[{i}] must be a 1D even-length window of at least 4 samples")
        if not np.isfinite(window).all():
            raise ValueError(f"{name}[{i}] contains NaN or infinity")
        weights = np.linspace(0.1, 1.0, len(window)) ** recency_power
        weights /= weights.sum()
        prepared.append((window.copy(), weights))
    if not prepared:
        raise ValueError(f"{name} must contain at least one window")
    return prepared


def _vmd_function():
    try:
        from sktime.libs.vmdpy import VMD
    except ImportError as exc:
        raise ImportError("Install sktime to provide sktime.libs.vmdpy.VMD") from exc
    return VMD


def _mean_error(prepared, alpha, tau, K, tol, vmd):
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(tau) or tau < 0:
        raise ValueError("Require finite alpha > 0 and tau >= 0")
    errors = []
    for window, weights in prepared:
        # Some VMD spectral divisions warn even on simple signals. Check the
        # actual returned modes and reconstruction explicitly below.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            modes, _, _ = vmd(window.copy(), float(alpha), float(tau), K, 0, 1, tol)
        modes = np.asarray(modes)
        if modes.shape != (K, len(window)):
            raise RuntimeError(f"Unexpected VMD mode shape {modes.shape}; expected {(K, len(window))}")
        if not np.isfinite(modes).all():
            raise FloatingPointError("VMD returned non-finite modes")
        with np.errstate(over="raise", invalid="raise"):
            error = float(np.dot(weights, (modes.sum(axis=0) - window) ** 2))
        if not np.isfinite(error):
            raise FloatingPointError("Non-finite reconstruction error")
        errors.append(error)
    # Divide before summation to avoid overflowing an otherwise finite mean.
    result = float(np.sum(np.asarray(errors) / len(errors)))
    if not np.isfinite(result):
        raise FloatingPointError("Non-finite mean reconstruction error")
    return result


def recency_weighted_reconstruction_error(
    windows, alpha, tau, K=6, recency_power=2.0, tol=1e-7,
):
    """Mean recency-weighted reconstruction MSE; no scaling is fitted here."""
    K, recency_power, tol = _settings(K, recency_power, tol)
    prepared = _prepare_windows(windows, "windows", recency_power)
    return _mean_error(prepared, alpha, tau, K, tol, _vmd_function())


def make_vmd_objective(train_windows, K=6, recency_power=2.0, tol=1e-7):
    """Return a scalar minimization objective over [alpha,tau].

    Validates/copies windows and precomputes weights once. Numeric failures
    raise here; optimize_vmd_params adds search-specific failure accounting.
    """
    K, recency_power, tol = _settings(K, recency_power, tol)
    prepared = _prepare_windows(train_windows, "train_windows", recency_power)
    vmd = _vmd_function()

    def objective(params):
        params = np.asarray(params, dtype=float)
        if params.shape != (2,):
            raise ValueError("Expected exactly [alpha,tau]")
        return _mean_error(prepared, params[0], params[1], K, tol, vmd)

    return objective


def optimize_vmd_params(
    train_windows,
    val_windows=None,
    K=6,
    alpha_bounds=(100.0, 5000.0),
    tau_bounds=(0.0, 0.5),
    recency_power=2.0,
    pop_size=20,
    max_iter=30,
    seed=42,
    optimizer="agsk",
    *,
    max_evaluations=None,
    tol=1e-7,
    verbose=False,
    failure_penalty=1e100,
    return_details=False,
    optimizer_cls=None,
):
    """Search alpha/tau with pyMetaheuristic; keep K fixed.

    optimizer is 'agsk', 'woa', or 'pso' (case-insensitive). The old local
    optimizer_cls argument is intentionally rejected, rather than silently
    invoking/relabeling the implementation being replaced.
    Seed is forwarded to the library. AGSK starts at pop_size and reduces toward
    min(12,pop_size), honoring small smoke-test populations without silently
    increasing them. Defaults preserve the library's minimum of 12 for pop>=12.
    """
    if optimizer_cls is not None:
        raise TypeError("Replace optimizer_cls=... with optimizer='agsk', 'woa', or 'pso'.")
    if not isinstance(optimizer, str) or optimizer.lower() not in ("agsk", "woa", "pso"):
        raise ValueError("optimizer must be 'agsk', 'woa', or 'pso'; IWOA-GM is not plain WOA")
    optimizer = optimizer.lower()
    K, recency_power, tol = _settings(K, recency_power, tol)
    pop_size = _integer(pop_size, "pop_size", 4)
    if max_iter is not None:
        max_iter = _integer(max_iter, "max_iter", 0)
    if max_evaluations is not None:
        max_evaluations = _integer(max_evaluations, "max_evaluations", pop_size)
    if max_iter is None and max_evaluations is None:
        raise ValueError("Specify max_iter or max_evaluations")
    if seed is not None:
        seed = _integer(seed, "seed", 0)
        if seed >= 2**32:
            raise ValueError("seed must be below 2**32 for backend RNG compatibility")
    bounds = np.asarray([alpha_bounds, tau_bounds], dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Provide two finite strictly increasing bounds")
    if bounds[0, 0] <= 0 or bounds[1, 0] < 0:
        raise ValueError("alpha bounds must be positive; tau bounds nonnegative")
    if not np.isfinite(failure_penalty) or failure_penalty <= 0:
        raise ValueError("failure_penalty must be finite and positive")

    train = _prepare_windows(train_windows, "train_windows", recency_power)
    validation = None if val_windows is None else _prepare_windows(val_windows, "val_windows", recency_power)
    vmd = _vmd_function()
    try:
        import pymetaheuristic as pm
    except ImportError as exc:
        raise ImportError('Install dependencies with: pip install "pymetaheuristic==7.4.4" sktime') from exc
    if not hasattr(pm, "optimize"):
        raise ImportError("This adapter requires the modern pymetaheuristic API, tested with 7.4.4; legacy 1.9.5 is unsupported")

    best_params, best_error = None, np.inf
    evaluation_history, failures = [], []

    def objective(params):
        nonlocal best_params, best_error
        params = np.asarray(params, dtype=float)
        if params.shape != (2,) or not np.isfinite(params).all():
            raise RuntimeError("Optimizer supplied an invalid parameter vector")
        if np.any(params < bounds[:, 0]) or np.any(params > bounds[:, 1]):
            raise RuntimeError("Optimizer supplied an out-of-bounds candidate")
        try:
            value = _mean_error(train, params[0], params[1], K, tol, vmd)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            failures.append({"evaluation": len(evaluation_history)+1,
                             "params": params.tolist(), "reason": str(exc)})
            value = float(failure_penalty)
        else:
            if value >= failure_penalty:
                raise ValueError("Valid objective >= failure_penalty; rescale inputs or increase penalty")
            if value < best_error:
                best_error, best_params = float(value), params.copy()
        evaluation_history.append(float(best_error))
        return value

    pop_key = {"agsk": "population_size", "woa": "hunting_party", "pso": "swarm_size"}[optimizer]
    config = {pop_key: pop_size}
    if optimizer == "agsk":
        config["min_population_size"] = min(12, pop_size)

    # The library can seed/use process-global RNGs. Restore the caller's state.
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        result = pm.optimize(
            algorithm=optimizer,
            target_function=objective,
            min_values=bounds[:, 0].tolist(),
            max_values=bounds[:, 1].tolist(),
            objective="min",
            config=config,
            max_steps=max_iter,
            max_evaluations=max_evaluations,
            seed=seed,
            verbose=verbose,
            store_history=True,
            store_population_snapshots=False,
        )
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)

    if best_params is None:
        raise RuntimeError(f"All {len(evaluation_history)} VMD trials failed numerically; first failure: {failures[0] if failures else 'no evaluations'}")
    if max_evaluations is not None and len(evaluation_history) > max_evaluations:
        raise RuntimeError("Backend exceeded the requested evaluation budget")
    if failures:
        warnings.warn(f"{len(failures)} of {len(evaluation_history)} VMD candidates failed numerically; inspect return_details=True", RuntimeWarning)

    # Return the best ACTUALLY evaluated candidate, including partial final steps.
    # History keeps the original initialization-plus-steps list interface.
    checkpoints = [min(pop_size, len(evaluation_history))]
    for record in result.history:
        count = int(record["evaluations"])
        if count > checkpoints[-1]:
            checkpoints.append(min(count, len(evaluation_history)))
    if checkpoints[-1] != len(evaluation_history):
        checkpoints.append(len(evaluation_history))
    history = [evaluation_history[count-1] for count in checkpoints]
    val_error = None if validation is None else _mean_error(
        validation, best_params[0], best_params[1], K, tol, vmd,
    )
    output = (float(best_params[0]), float(best_params[1]), best_error, val_error, history)
    if return_details:
        details = {
            "optimizer": optimizer,
            "pymetaheuristic_version": version("pymetaheuristic"),
            "sktime_version": version("sktime"),
            "seed": seed, "K": K, "tol": tol, "recency_power": recency_power,
            "bounds": bounds.tolist(), "optimizer_config": config,
            "max_iter": max_iter, "max_evaluations": max_evaluations,
            "evaluations": len(evaluation_history),
            "backend_evaluations": int(result.evaluations),
            "steps": int(result.steps), "termination_reason": result.termination_reason,
            "history_evaluations": checkpoints,
            "best_error_by_evaluation": evaluation_history,
            "failed_evaluations": failures,
            "train_windows": len(train),
            "validation_windows": 0 if validation is None else len(validation),
        }
        return (*output, details)
    return output


if __name__ == "__main__":
    # Small real-VMD integration example, not a claim of a global optimum or
    # validation improvement. Run: python optimize_vmd_params.py
    def signal(seed):
        rng = np.random.default_rng(seed)
        t = np.arange(168)
        y = np.sin(2*np.pi*t/24) + .3*np.sin(2*np.pi*t/12) + rng.normal(0, .02, len(t))
        return (y-y.mean())/y.std()

    a, t, train_err, val_err, history, info = optimize_vmd_params(
        [signal(0), signal(1)], [signal(2)], pop_size=8,
        max_iter=3, seed=42, return_details=True,
    )
    print(f"pyMetaheuristic AGSK: alpha={a:.6g}, tau={t:.6g}")
    print(f"Train reconstruction MSE={train_err:.6g}; validation={val_err:.6g}")
    print(f"Search evaluations={info['evaluations']}; history={history}")
