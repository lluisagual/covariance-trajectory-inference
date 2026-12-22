#!/usr/bin/env python3
"""Paired actual-LW joint-limit validation under anisotropic Student t5.

Run from the project root:
  python src/validate_lw_transfer_v2.py

Uses exact raw prefix moments through degree four via inference_v2.py; it
does not materialize arrays of overlapping windows. Full returns are kept
only for one small batch. No data downloads are required for this synthetic
experiment. The configuration is fixed separately from all other experiments.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.special import ndtri

from inference_v2 import infer_ai, lag_constants, rolling_paths


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dct_basis(n):
    i = np.arange(n)[:, None]
    k = np.arange(n)[None, :]
    Q = np.sqrt(2/n)*np.cos(np.pi*(i+0.5)*k/n)
    Q[:, 0] = 1/np.sqrt(n)
    return Q


def scalar_inferences(C, lags):
    """Keep unresolved outcomes in the denominator if a numerical failure occurs."""
    try:
        batch = infer_ai(C, lags)
        return [
            {name: float(batch[name][i]) for name in
             ["alpha", "sigma", "effective_dimension", "z_student", "z_gaussian"]}
            | {"resolved": bool(np.isfinite(batch["z_student"][i])),
               "failure": ""}
            for i in range(C.shape[0])
        ]
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        output = []
        for path in C:
            try:
                result = infer_ai(path, lags)
                item = {name: float(result[name]) for name in
                        ["alpha", "sigma", "effective_dimension",
                         "z_student", "z_gaussian"]}
                item |= {"resolved": bool(np.isfinite(result["z_student"])),
                         "failure": ""}
            except (np.linalg.LinAlgError, FloatingPointError, ValueError) as error:
                item = {name: float("nan") for name in
                        ["alpha", "sigma", "effective_dimension",
                         "z_student", "z_gaussian"]}
                item |= {"resolved": False,
                         "failure": type(error).__name__+": "+str(error)}
            output.append(item)
        return output


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_column(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=float)
    return values[np.isfinite(values)]


def summarize(rows, critical, population_effective_dimension, population_sigma):
    first = rows[0]
    delta = finite_column(rows, "sqrt_m_slope_difference")
    result = {
        "dimension": first["dimension"], "increments": first["increments"],
        "window": first["window"], "replications": len(rows),
        "resolved_sample": sum(row["sample_resolved"] for row in rows),
        "resolved_lw": sum(row["lw_resolved"] for row in rows),
        "resolved_pairs": len(delta),
        "paired_scaled_difference_mean": float(delta.mean()) if len(delta) else np.nan,
        "paired_scaled_difference_sd": float(delta.std(ddof=1)) if len(delta)>1 else np.nan,
        "paired_scaled_difference_rmse": float(np.sqrt(np.mean(delta**2))) if len(delta) else np.nan,
        "paired_scaled_abs_difference_median": float(np.median(np.abs(delta))) if len(delta) else np.nan,
        "paired_scaled_abs_difference_q95": float(np.quantile(np.abs(delta), .95)) if len(delta) else np.nan,
        "paired_scaled_abs_difference_max": float(np.max(np.abs(delta))) if len(delta) else np.nan,
        "population_effective_dimension": population_effective_dimension,
        "population_asymptotic_sigma": population_sigma,
    }
    for estimator in ["sample", "lw"]:
        z = finite_column(rows, estimator+"_z_student")
        # Undefined statistics are retained as nonrejections in this operational
        # frequency, and the resolved count is reported separately.
        rejections = sum(
            row[estimator+"_resolved"]
            and abs(row[estimator+"_z_student"]) > critical for row in rows)
        rate = rejections/len(rows)
        result |= {
            estimator+"_alpha_mean": float(finite_column(rows, estimator+"_alpha").mean()),
            estimator+"_z_mean": float(z.mean()) if len(z) else np.nan,
            estimator+"_z_sd": float(z.std(ddof=1)) if len(z)>1 else np.nan,
            estimator+"_normal_rejection_frequency": rate,
            estimator+"_normal_rejection_mcse": float(np.sqrt(rate*(1-rate)/len(rows))),
            estimator+"_effective_dimension_mean": float(
                finite_column(rows, estimator+"_effective_dimension").mean()),
            estimator+"_effective_dimension_median": float(
                np.median(finite_column(rows, estimator+"_effective_dimension"))),
            estimator+"_sigma_mean": float(finite_column(rows, estimator+"_sigma").mean()),
        }
    result |= {
        "lw_intensity_pathmean_mean": float(np.mean([r["lw_intensity_mean"] for r in rows])),
        "lw_intensity_pathmax_mean": float(np.mean([r["lw_intensity_max"] for r in rows])),
        "lw_intensity_pathmax_q95": float(np.quantile([r["lw_intensity_max"] for r in rows], .95)),
        "paths_with_full_shrinkage": sum(r["lw_full_shrinkage_fraction"]>0 for r in rows),
        "full_shrinkage_state_fraction": float(np.mean([r["lw_full_shrinkage_fraction"] for r in rows])),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"config/lw_transfer_v2.json")
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg_bytes = cfg_path.read_bytes()
    cfg = json.loads(cfg_bytes)
    out = ROOT/"results/v2"
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    api_path = Path(__file__).with_name("inference_v2.py")
    api_bytes = api_path.read_bytes()
    (out/"lw_transfer_inference_api_snapshot.py").write_bytes(api_bytes)
    config_hash = hashlib.sha256(cfg_bytes).hexdigest()
    n = cfg["dimension"]
    Q = dct_basis(n)
    eigenvalues = np.asarray(cfg["covariance_eigenvalues"], dtype=float)
    assert np.all(eigenvalues>0)
    assert np.allclose(Q.T@Q, np.eye(n), atol=2e-15)
    transform = Q*np.sqrt(eigenvalues)[None, :]
    Sigma = transform@transform.T
    anisotropy = float(np.sum(Sigma*Sigma)-np.trace(Sigma)**2/n)
    assert anisotropy>0
    nu = cfg["degrees_of_freedom"]
    assert nu>4
    p = n*(n+1)/2
    radial_fourth = (nu-2)/(nu-4)
    trace_eigenvalue = radial_fourth + (radial_fourth-1)*n/2
    trace_K = (p-1)*radial_fourth+trace_eigenvalue
    trace_K2 = (p-1)*radial_fourth**2+trace_eigenvalue**2
    population_effective_dimension = float(trace_K**2/trace_K2)
    _, _, lag_A = lag_constants(cfg["lags"])
    population_sigma = float(np.sqrt(4*lag_A/population_effective_dimension))
    critical = float(ndtri(1-cfg["two_sided_normal_level"]/2))
    regime_seeds = np.random.SeedSequence(cfg["seed"]).spawn(len(cfg["regimes"]))
    all_rows = []
    summary = []
    for regime_index, (regime, regime_seed) in enumerate(zip(cfg["regimes"],regime_seeds)):
        m, w = regime["increments"], regime["window"]
        rep_seeds = regime_seed.spawn(cfg["replications"])
        rows = []
        for start in range(0,cfg["replications"],cfg["batch_size"]):
            batch_seeds = rep_seeds[start:start+cfg["batch_size"]]
            returns = []
            for sequence in batch_seeds:
                rng = np.random.default_rng(sequence)
                normals = rng.standard_normal((w+m,n))
                radial = np.sqrt((nu-2)/rng.chisquare(nu,size=w+m))
                returns.append((normals@transform.T)*radial[:,None])
            X = np.stack(returns)
            sample, _ = rolling_paths(X,w,estimator="sample")
            shrunk, intensities = rolling_paths(X,w,estimator="lw")
            sample_results = scalar_inferences(sample,cfg["lags"])
            lw_results = scalar_inferences(shrunk,cfg["lags"])
            for local_index, (sample_result,lw_result) in enumerate(zip(sample_results,lw_results)):
                pair_resolved = sample_result["resolved"] and lw_result["resolved"]
                row = {
                    "regime": regime_index,
                    "replication": start+local_index,
                    "dimension": n, "increments": m, "window": w,
                    "spawn_key": ".".join(map(str,batch_seeds[local_index].spawn_key)),
                    "sqrt_m_slope_difference": (
                        float(np.sqrt(m)*(lw_result["alpha"]-sample_result["alpha"]))
                        if pair_resolved else float("nan")),
                    "lw_intensity_mean": float(np.mean(intensities[local_index])),
                    "lw_intensity_max": float(np.max(intensities[local_index])),
                    "lw_intensity_min": float(np.min(intensities[local_index])),
                    "lw_full_shrinkage_fraction": float(np.mean(intensities[local_index]>=1)),
                }
                for estimator,item in [("sample",sample_result),("lw",lw_result)]:
                    row |= {estimator+"_"+key:value for key,value in item.items()}
                rows.append(row)
            if (start+len(batch_seeds)) % 80 == 0:
                print(f"regime={regime_index} m={m} w={w} completed={start+len(batch_seeds)}",flush=True)
        all_rows.extend(rows)
        summary.append(summarize(rows,critical,population_effective_dimension,population_sigma))
        # Each finished regime is checkpointed; the final manifest records
        # completeness after all predeclared regimes finish.
        write_csv(out/"lw_transfer_paths.csv",all_rows)
        write_csv(out/"lw_transfer_summary.csv",summary)
        print(json.dumps(summary[-1]),flush=True)
    manifest = {
        "experiment": cfg["experiment"],
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter()-wall_start,
        "config_path": str(cfg_path.relative_to(ROOT)),
        "config_sha256": config_hash,
        "config_unchanged": sha256(cfg_path)==config_hash,
        "script_sha256": sha256(__file__),
        "inference_api_sha256_used": hashlib.sha256(api_bytes).hexdigest(),
        "inference_api_unchanged_during_execution": hashlib.sha256(api_path.read_bytes()).hexdigest()==hashlib.sha256(api_bytes).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "replications": len(all_rows),
        "expected_replications": cfg["replications"]*len(cfg["regimes"]),
        "covariance": Sigma.tolist(), "population_anisotropy": anisotropy,
        "population_effective_dimension": population_effective_dimension,
        "population_asymptotic_sigma": population_sigma,
        "description": (
            "Same covariance-standardized elliptical t5 returns feed the exact "
            "centered sample and actual centered LW prefix-moment paths. "
            "No jitter or eigenvalue clipping. No overlapping-window return "
            "tensors are materialized. Numerical validation is not a proof."),
        "outputs": {
            name: {"bytes":(out/name).stat().st_size,"sha256":sha256(out/name)}
            for name in ["lw_transfer_paths.csv","lw_transfer_summary.csv",
                         "lw_transfer_inference_api_snapshot.py"]
        },
    }
    assert manifest["config_unchanged"]
    assert manifest["replications"]==manifest["expected_replications"]
    (out/"lw_transfer_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"completed":True,"elapsed_seconds":manifest["elapsed_seconds"],
                      "paths":manifest["replications"]}),flush=True)


if __name__=="__main__":
    main()
