#!/usr/bin/env python3
"""Deterministic verification of the reusable resolution-certificate API.

No empirical observations, held-out data or experiment outputs are used.
SciPy generalized eigensolvers/logm provide an independent distance reference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigvalsh, expm, logm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from resolution import certify_covariance_path, lag_coefficients


def distance(a, b, metric):
    if metric == "ai":
        return float(np.linalg.norm(np.log(eigvalsh(b, a))))
    return float(np.linalg.norm(logm(b) - logm(a), "fro"))


def reference(path, lags, metric):
    profiles = np.asarray([
        np.mean([distance(path[i], path[i + ell], metric) ** 2
                 for i in range(len(path) - ell)]) for ell in lags
    ])
    slope = float(np.polyfit(np.log(lags), np.log(profiles), 1)[0])
    return profiles, slope


def check_enclosure(result, true_profile, true_slope, tolerance=3e-11):
    assert result["status"] == "certified", result
    lower, upper = result["slope_interval"]
    assert lower - tolerance <= true_slope <= upper + tolerance
    roots = np.sqrt(true_profile)
    assert np.all(np.asarray(result["root_profile_lower"]) <= roots + tolerance)
    assert np.all(np.asarray(result["root_profile_upper"]) >= roots - tolerance)


def scalar_counterexample():
    rows = []
    c, lags = 0.4, [1, 2]
    exact_observed_slope = float(np.log2(2 * (2 + c) ** 2 / (1 + (1 + c) ** 2)))
    assert abs(exact_observed_slope - 2) > 0.02
    for metric in ("ai", "le"):
        errors = []
        for h in (0.1, 0.01, 0.001):
            latent = np.exp(h * np.arange(3))[:, None, None]
            observed = latent.copy()
            observed[2, 0, 0] = np.exp((2 + c) * h)
            epsilon = np.abs(observed - latent).reshape(-1) * (1 + 1e-12)
            result = certify_covariance_path(observed, lags, frobenius_error=epsilon, metric=metric)
            true_profile = (h * np.asarray(lags)) ** 2
            check_enclosure(result, true_profile, 2.0)
            assert abs(result["observed_slope"] - exact_observed_slope) < 2e-10
            errors.append(float(epsilon.max()))
            rows.append({"metric": metric, "h": h, "maximum_matrix_error": errors[-1],
                         "true_slope": 2.0, "observed_slope": result["observed_slope"],
                         "exact_observed_slope": exact_observed_slope,
                         "slope_interval": result["slope_interval"]})
        assert errors[0] > 9 * errors[1] and errors[1] > 9 * errors[2]
    return rows


def noncommuting_path():
    h = np.array([[0.7, 0.2, -0.1], [0.2, -0.4, 0.15], [-0.1, 0.15, 0.2]])
    k = np.array([[0.1, -0.35, 0.2], [-0.35, 0.3, 0.1], [0.2, 0.1, -0.2]])
    times = np.linspace(0, 1, 24)
    latent = np.asarray([expm(t * h + 0.4 * t ** 2 * k) for t in times])
    latent = (latent + latent.swapaxes(1, 2)) / 2
    commutator = float(np.linalg.norm(latent[9] @ latent[-1] - latent[-1] @ latent[9]))
    assert commutator > 1e-3
    perturbations = []
    for index, t in enumerate(times):
        direction = np.array([[np.cos(3*t), 0.4, np.sin(2*t)],
                              [0.4, -0.3*np.sin(t+0.2), 0.2],
                              [np.sin(2*t), 0.2, 0.3*np.cos(t)]])
        perturbations.append((1 + index / len(times)) * 1e-5 * direction / np.linalg.norm(direction))
    observed = latent + np.asarray(perturbations)
    epsilon = 1.01 * np.linalg.norm(observed - latent, axis=(1, 2)) + 1e-15
    lags, rows = [1, 3, 7, 10], []
    for metric in ("ai", "le"):
        true_profile, true_slope = reference(latent, lags, metric)
        observed_profile, observed_slope = reference(observed, lags, metric)
        actual_point_errors = np.asarray([distance(a, b, metric) for a, b in zip(observed, latent)])
        per_matrix = certify_covariance_path(observed, lags, frobenius_error=epsilon, metric=metric)
        uniform = certify_covariance_path(observed, lags, frobenius_error=float(epsilon.max()), metric=metric)
        geometric = certify_covariance_path(
            observed, lags, geometric_error=1.01 * actual_point_errors + 1e-13, metric=metric
        )
        for label, result in (("pointwise_frobenius", per_matrix),
                              ("uniform_frobenius", uniform), ("pointwise_geometric", geometric)):
            check_enclosure(result, true_profile, true_slope)
            assert np.allclose(result["observed_profile"], observed_profile, rtol=3e-10, atol=1e-14)
            assert abs(result["observed_slope"] - observed_slope) < 2e-10
            assert np.all(np.asarray(result["point_error_bound"]) + 3e-12 >= actual_point_errors)
            rows.append({"metric": metric, "error_mode": label, "true_slope": true_slope,
                         "observed_slope": result["observed_slope"],
                         "slope_interval": result["slope_interval"],
                         "maximum_actual_point_error": float(actual_point_errors.max())})
        per_width = np.diff(per_matrix["slope_interval"])[0]
        uniform_width = np.diff(uniform["slope_interval"])[0]
        assert per_width <= uniform_width + 1e-12
        zero = certify_covariance_path(observed, lags, geometric_error=0.0, metric=metric)
        check_enclosure(zero, observed_profile, observed_slope)
        assert zero["slope_interval"] == [zero["observed_slope"], zero["observed_slope"]]
        rows.append({"metric": metric, "error_mode": "zero_error_observed_as_target",
                     "true_slope": observed_slope, "observed_slope": zero["observed_slope"],
                     "slope_interval": zero["slope_interval"], "maximum_actual_point_error": 0.0})
    return observed, lags, commutator, rows


def unresolved_cases(path, lags):
    cases = []
    for metric in ("ai", "le"):
        spectral = certify_covariance_path(
            path, lags, frobenius_error=1.1 * float(np.linalg.eigvalsh(path).min()), metric=metric
        )
        signal = certify_covariance_path(path, lags, geometric_error=10.0, metric=metric)
        constant = certify_covariance_path(
            np.repeat(np.eye(3)[None, :, :], len(path), axis=0), lags,
            geometric_error=0.0, metric=metric
        )
        assert spectral["reason"] == "insufficient_spectral_margin"
        assert signal["reason"] == constant["reason"] == "unresolved_profile"
        assert constant["observed_slope"] is None
        assert np.all(np.asarray(constant["observed_profile"]) == 0)
        for label, result in (("spectral_margin", spectral), ("signal_resolution", signal),
                              ("exact_constant_path", constant)):
            assert result["status"] == "uncertified" and result["slope_interval"] is None
            cases.append({"case": label, "metric": metric, "status": result["status"],
                          "reason": result["reason"], "unresolved_lags": result["unresolved_lags"]})
    return cases


def domain_checks(path, lags):
    singular = path.copy(); singular[0] = 0
    asymmetric = path.copy(); asymmetric[0, 0, 1] += 1e-12
    nonfinite = path.copy(); nonfinite[0, 0, 0] = np.nan
    calls = {
        "singular_observed_matrix": lambda: certify_covariance_path(singular, lags, geometric_error=0),
        "asymmetric_observed_matrix": lambda: certify_covariance_path(asymmetric, lags, geometric_error=0),
        "nonfinite_observed_matrix": lambda: certify_covariance_path(nonfinite, lags, geometric_error=0),
        "negative_error_bound": lambda: certify_covariance_path(path, lags, frobenius_error=-1e-5),
        "duplicate_lags": lambda: certify_covariance_path(path, [1, 1], geometric_error=0),
        "fractional_lags": lambda: lag_coefficients([1, 1.5]),
        "ambiguous_error_type": lambda: certify_covariance_path(path, lags, geometric_error=0, frobenius_error=0),
    }
    results = []
    for label, call in calls.items():
        try:
            call()
        except ValueError as exc:
            results.append({"case": label, "status": "correctly_rejected", "message": str(exc)})
        else:
            raise AssertionError(f"Expected a domain error for {label}")
    return results


def main():
    scalar = scalar_counterexample()
    path, lags, commutator, noncommuting = noncommuting_path()
    unresolved = unresolved_cases(path, lags)
    domains = domain_checks(path, lags)
    report = {
        "status": "passed", "scope": "Deterministic mathematical/API verification; no empirical data or confidence-coverage experiment.",
        "source_sha256": hashlib.sha256((ROOT / "src/resolution.py").read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scalar_counterexample": scalar, "noncommuting_commutator_norm": commutator,
        "noncommuting_certificates": noncommuting, "uncertified_cases": unresolved,
        "domain_checks": domains,
        "certified_cases": len(scalar) + len(noncommuting),
        "uncertified_cases_checked": len(unresolved), "domain_rejections_checked": len(domains),
    }
    output = ROOT / "validation/resolution_api_check.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "certified_cases": report["certified_cases"],
                      "uncertified_cases_checked": len(unresolved),
                      "domain_rejections_checked": len(domains), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
