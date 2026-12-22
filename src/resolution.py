"""Finite-lag slope certificates from supplied covariance-path error bounds.

The certificate is deterministic, conditional on the supplied simultaneous
bounds being valid for an SPD latent path. This module does not estimate those
bounds, their probability, or the latent covariance. If they hold on an event
of probability at least 1-delta, every issued interval is valid on that event;
this is not a claim of 1-delta coverage conditional on issuing an interval.

No diagonal jitter, eigenvalue clipping, or positive profile floor is used.
Invalid inputs raise ValueError. Valid inputs that do not resolve the spectrum
or profile return status='uncertified'. Computations use ordinary floating-point
arithmetic, not outward-rounded interval arithmetic. See resolution_api.txt.
"""
from __future__ import annotations

import numpy as np

try:
    from .core import matrix_logs, squared_distances
except ImportError:  # Also support PYTHONPATH=src and direct script imports.
    from core import matrix_logs, squared_distances

__all__ = ["certify_covariance_path", "lag_coefficients"]


def _real_array(value, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real array") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _integer_lags(lags):
    values = _real_array(lags, "lags")
    if (values.ndim != 1 or len(values) < 2 or np.any(values <= 0)
            or np.any(values != np.floor(values))
            or len(np.unique(values)) != len(values)
            or np.any(values >= np.iinfo(np.int64).max)):
        raise ValueError("lags must contain at least two distinct positive integers")
    return values.astype(np.int64)


def lag_coefficients(lags):
    """Return intercept-inclusive OLS weights c_j for log(integer lag).

    Input order is preserved. The finite-lag slope is sum(c_j * log(A_j)).
    Common rescaling of every physical lag leaves these weights unchanged.
    """
    x = np.log(_integer_lags(lags).astype(float))
    centered = x - x.mean()
    denominator = float(centered @ centered)
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("log lags are not numerically separated")
    return centered / denominator


def _error_vector(value, count, name):
    bound = _real_array(value, name)
    if bound.ndim == 0:
        bound = np.full(count, float(bound))
    if bound.shape != (count,) or np.any(bound < 0):
        raise ValueError(f"{name} must be nonnegative and scalar or length {count}")
    return bound


def _rms(values):
    """RMS without unnecessary overflow when squaring a finite vector."""
    scale = float(np.max(values))
    return 0.0 if scale == 0 else scale * float(np.sqrt(np.mean((values / scale) ** 2)))


def certify_covariance_path(
    observed, lags, *, frobenius_error=None, geometric_error=None, metric="ai"
):
    """Enclose the latent finite-lag slope of an observed SPD matrix path.

    Parameters
    ----------
    observed : real array, shape (M, n, n)
        Exactly symmetric SPD matrices. No input repair is performed.
    lags : sequence of at least two distinct integers in [1, M-1]
        At lag ell every pair (i, i+ell), i=0,...,M-ell-1, is used.
    frobenius_error : nonnegative scalar or length-M array, optional
        Supplied bounds ||observed[i] - latent[i]||_F <= epsilon_i.
        A pointwise metric radius is -log(1-epsilon_i/a_i), where a_i is
        the observed smallest eigenvalue. If any epsilon_i >= a_i, the
        result is conservatively uncertified at the spectral stage.
    geometric_error : nonnegative scalar or length-M array, optional
        Supplied bounds d_metric(observed[i], latent[i]) <= eta_i. This
        bypasses the Frobenius-to-metric conversion. Specify exactly one
        of frobenius_error and geometric_error.
    metric : {'ai', 'le'}
        Affine-invariant or log-Euclidean SPD distance. Applied to correlation
        matrices these are ambient SPD distances; bounds must concern the
        actual normalized matrices, not pre-normalization covariances.

    Returns
    -------
    dict
        JSON-compatible diagnostics. status is 'certified' or 'uncertified'.
        slope_interval is [lower, upper] only when certified; otherwise None.
        root_profile_lower/upper enclose the latent root-MSD whenever the
        supplied bounds hold. A zero lower bound produces no log-floor fix.
        See resolution_api.txt for all fields and interpretation.
    """
    if metric not in {"ai", "le"}:
        raise ValueError("metric must be 'ai' or 'le'")
    if (frobenius_error is None) == (geometric_error is None):
        raise ValueError("supply exactly one of frobenius_error and geometric_error")
    path = _real_array(observed, "observed")
    if path.ndim != 3 or path.shape[0] < 3 or path.shape[1] < 1 or path.shape[1] != path.shape[2]:
        raise ValueError("observed must have shape (M,n,n), with M>=3 and n>=1")
    if not np.array_equal(path, path.swapaxes(1, 2)):
        raise ValueError("observed must be exactly symmetric; no implicit symmetrization is applied")
    try:
        eigenvalues = np.linalg.eigvalsh(path)
        np.linalg.cholesky(path)
    except np.linalg.LinAlgError as exc:
        raise ValueError("observed matrices failed the SPD check; no repair is applied") from exc
    floors = eigenvalues[:, 0]
    if np.any(floors <= 0) or not np.isfinite(eigenvalues).all():
        raise ValueError("observed matrices must have finite strictly positive eigenvalues")
    steps = _integer_lags(lags)
    if np.any(steps >= len(path)):
        raise ValueError("every lag must be smaller than the number of matrices")
    coefficients = lag_coefficients(steps)
    bound_type = "frobenius" if frobenius_error is not None else "geometric"
    supplied = _error_vector(
        frobenius_error if bound_type == "frobenius" else geometric_error,
        len(path), f"{bound_type}_error"
    )
    result = {
        "status": "uncertified", "reason": None, "metric": metric,
        "bound_type": bound_type, "supplied_error": supplied.tolist(),
        "lags": steps.tolist(), "coefficients": coefficients.tolist(),
        "observed_min_eigenvalues": floors.tolist(),
        "observed_profile": None, "observed_root_profile": None,
        "observed_slope": None, "point_error_bound": None,
        "root_profile_error_bound": None, "root_profile_lower": None,
        "root_profile_upper": None, "slope_interval": None,
        "unresolved_lags": [], "failed_matrix_indices": [],
        "numerical_error": None,
    }
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            logs = matrix_logs(path) if metric == "le" else None
            profile = []
            for step in steps:
                if metric == "le":
                    distance2 = np.sum((logs[step:] - logs[:-step]) ** 2, axis=(1, 2))
                else:
                    # Mathematically identical matrices have distance exactly zero.
                    # Avoid roundoff-generated positive distances for those pairs.
                    different = np.any(path[step:] != path[:-step], axis=(1, 2))
                    distance2 = np.zeros(len(path) - step)
                    if different.any():
                        distance2[different] = squared_distances(
                            path[:-step][different], path[step:][different], "ai"
                        )
                if not np.isfinite(distance2).all() or np.any(distance2 < 0):
                    raise FloatingPointError("nonfinite or negative squared distance")
                profile.append(float(np.mean(distance2)))
            profile = np.asarray(profile)
            roots = np.sqrt(profile)
            result["observed_profile"] = profile.tolist()
            result["observed_root_profile"] = roots.tolist()
            if np.all(roots > 0):
                log_profile = 2 * np.log(roots)
                result["observed_slope"] = float(coefficients @ (log_profile - log_profile.mean()))
            if bound_type == "frobenius":
                failed = np.flatnonzero(supplied >= floors)
                if len(failed):
                    result["reason"] = "insufficient_spectral_margin"
                    result["failed_matrix_indices"] = failed.tolist()
                    return result
                point_error = -np.log1p(-supplied / floors)
            else:
                point_error = supplied
            root_error = np.asarray([
                _rms(point_error[:-step] + point_error[step:]) for step in steps
            ])
            lower = np.maximum(roots - root_error, 0.0)
            upper = roots + root_error
            result.update(
                point_error_bound=point_error.tolist(),
                root_profile_error_bound=root_error.tolist(),
                root_profile_lower=lower.tolist(), root_profile_upper=upper.tolist(),
            )
            unresolved = lower <= 0
            if unresolved.any():
                result["reason"] = "unresolved_profile"
                result["unresolved_lags"] = steps[unresolved].tolist()
                return result
            # Evaluate the signed logarithmic box as changes from the observed
            # slope. log1p retains small relative uncertainties and a zero
            # supplied error returns the observed slope exactly in arithmetic.
            relative_error = root_error / roots
            log_lower_change = 2 * np.log1p(-relative_error)
            log_upper_change = 2 * np.log1p(relative_error)
            nonnegative = coefficients >= 0
            alpha_lower = result["observed_slope"] + float(np.sum(coefficients * np.where(
                nonnegative, log_lower_change, log_upper_change
            )))
            alpha_upper = result["observed_slope"] + float(np.sum(coefficients * np.where(
                nonnegative, log_upper_change, log_lower_change
            )))
            if not np.isfinite([alpha_lower, alpha_upper]).all() or alpha_lower > alpha_upper:
                raise FloatingPointError("nonfinite or reversed slope interval")
            result.update(status="certified", reason="positive_profile_lower_bounds",
                          slope_interval=[alpha_lower, alpha_upper])
            return result
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        result["reason"] = "numerical_failure"
        result["numerical_error"] = str(exc)
        return result
