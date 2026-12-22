"""Fixed-design finite-sample and selection-aware permutation experiments.

Run from the project root:
    python src/validate_calibration_v2.py --phase validate
    python src/validate_calibration_v2.py --phase all --batch-size 64

Every finite-Gaussian outer replication has its own independent reference bank.
Permutation tests retain all unresolved candidates as -infinity and rerun the
entire estimator/normalization/geometry/lag-selection pipeline. The AR scenario
is a stress experiment outside the exchangeability guarantee.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.special import ndtr
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_info, threadpool_limits

from core import estimate_correlations, wilson_interval
from inference_v2 import (infer_ai, rank_pvalue, rolling_paths, selected_score)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v2"
EIGENVALUES = np.array([0.45, 0.65, 0.90, 1.30, 1.70, 2.40])


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seeded(base_seed, *coordinates):
    """Disjoint reproducible streams, separately named from other experiments."""
    return int(np.random.SeedSequence(base_seed, spawn_key=coordinates).generate_state(
        1, dtype=np.uint64)[0])


def covariance_design(n):
    if n != len(EIGENVALUES):
        raise ValueError("The locked anisotropic design has dimension six")
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    Q = np.sqrt(2 / n) * np.cos(np.pi * (i + 0.5) * j / n)
    Q[:, 0] /= np.sqrt(2)
    Sigma = (Q * EIGENVALUES) @ Q.T
    return Q, Sigma, np.linalg.cholesky(Sigma)


def sample_returns(rng, scenario, size, n, factor, rho):
    Z = rng.standard_normal((size, n))
    if scenario == "student5":
        Z *= np.sqrt(3 / rng.chisquare(5, size=size))[:, None]
    elif scenario == "ar_gaussian":
        # A stationary start and innovation variance (1-rho^2) preserve Sigma.
        for j in range(1, size):
            Z[j] = rho * Z[j - 1] + np.sqrt(1 - rho * rho) * Z[j]
    elif scenario != "gaussian":
        raise ValueError(scenario)
    return Z @ factor.T


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty results table")
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def validation(config, batch_size):
    n = config["dimension"]
    _, Sigma, L = covariance_design(n)
    rng = np.random.default_rng(seeded(config["seed"], 720, 0))
    errors = dict(covariance_sklearn=0., shrinkage_sklearn=0.,
                  covariance_existing_core=0., correlation_existing_core=0.,
                  shrinkage_existing_core=0.)
    windows_checked = 0
    for w in (12, config["finite_window"]):
        for law in ("gaussian", "student5"):
            X = sample_returns(rng, law, w + 59, n, L, 0.)
            # A nonzero mean exercises all terms in the central fourth moment.
            X += np.linspace(-1.5, 1.5, n)
            C, sh = rolling_paths(X, w, "lw", False)
            R, shr = rolling_paths(X, w, "lw", True)
            old_R, old_C, old_sh = estimate_correlations(X, w=w, estimator="lw")
            errors["covariance_existing_core"] = max(
                errors["covariance_existing_core"], float(np.max(np.abs(C - old_C))))
            errors["correlation_existing_core"] = max(
                errors["correlation_existing_core"], float(np.max(np.abs(R - old_R))))
            errors["shrinkage_existing_core"] = max(
                errors["shrinkage_existing_core"], float(np.max(np.abs(shr - old_sh))))
            for j in range(len(C)):
                target_C, target_sh = ledoit_wolf(X[j:j+w], assume_centered=False)
                errors["covariance_sklearn"] = max(
                    errors["covariance_sklearn"], float(np.max(np.abs(C[j] - target_C))))
                errors["shrinkage_sklearn"] = max(
                    errors["shrinkage_sklearn"], abs(float(sh[j]) - target_sh))
                windows_checked += 1
    if max(errors.values()) > 1e-9:
        raise AssertionError(f"Ledoit-Wolf implementation mismatch: {errors}")

    w, m = config["finite_window"], config["finite_increments"]
    X = rng.standard_normal((10, w + m, n))
    C0, _ = rolling_paths(X, w, "sample", False)
    C1, _ = rolling_paths(X @ L.T, w, "sample", False)
    I0, I1 = infer_ai(C0, config["lags"]), infer_ai(C1, config["lags"])
    congruence = {name: float(np.max(np.abs(I0[name] - I1[name]))) for name in
                  ("alpha", "profile", "sigma", "effective_dimension", "z_student", "z_gaussian")}
    if max(congruence.values()) > 1e-9:
        raise AssertionError(f"Affine-invariance check failed: {congruence}")

    flat = np.broadcast_to(np.eye(n), (m + 1, n, n)).copy()
    score, slopes, candidates = selected_score(flat, config["lag_sets"], "le")
    if not (np.isneginf(score) and np.isnan(slopes).all() and np.isneginf(candidates).all()):
        raise AssertionError("A flat path must remain unresolved")
    if float(rank_pvalue(score, [-np.inf, -np.inf])) != 1.:
        raise AssertionError("Unresolved-score ties must be conservative")
    if not np.isclose(rank_pvalue(2., [1., 2.]), 2/3):
        raise AssertionError("The rank rule must count ties and the observation")

    # A small throughput check uses an independent stream, not final replicates.
    X = rng.standard_normal((batch_size, w + m, n))
    start = time.perf_counter()
    C, _ = rolling_paths(X, w, "sample", False)
    infer_ai(C, config["lags"])
    gaussian_per_path = (time.perf_counter() - start) / batch_size
    start = time.perf_counter()
    C, _ = rolling_paths(X @ L.T, w, "lw", True)
    selected_score(C, config["lag_sets"], "le")
    permutation_per_path = (time.perf_counter() - start) / batch_size
    result = dict(
        checked_at_utc=now(), sklearn_windows_checked=windows_checked,
        ledoit_wolf_max_absolute_errors=errors,
        affine_congruence_paired_paths=10, affine_congruence_max_absolute_errors=congruence,
        flat_path_and_rank_tie_checks="passed", anisotropic_covariance=Sigma.tolist(),
        benchmark_batch_size=batch_size,
        benchmark_seconds_per_gaussian_path=gaussian_per_path,
        benchmark_seconds_per_permuted_path=permutation_per_path,
        status="passed")
    write_json(OUT / "calibration_validation.json", result)
    print(json.dumps({"validation": result}), flush=True)
    return result


def rejection_row(method, pvalues, nominal, **metadata):
    pvalues = np.asarray(pvalues)
    count = int(np.sum(pvalues <= nominal))
    lo, hi = wilson_interval(count, len(pvalues))
    return dict(method=method, replications=len(pvalues), rejections=count,
                rejection_rate=count/len(pvalues), wilson95_low=float(lo),
                wilson95_high=float(hi), nominal_level=nominal, **metadata)


def finite_experiment(config, batch_size):
    start = time.perf_counter()
    R, B = config["finite_replications"], config["finite_reference_replicates"]
    n, w, m = config["dimension"], config["finite_window"], config["finite_increments"]
    lags, alpha0 = config["lags"], config["nominal_level"]
    names = ("alpha", "sigma", "effective_dimension", "z_student", "z_gaussian")
    bank = {name: np.empty((R, B + 1)) for name in names}
    profiles = np.empty((R, B + 1, len(lags)))
    seeds = np.array([seeded(config["seed"], 721, r) for r in range(R)], dtype=np.uint64)
    for r in range(R):
        rng = np.random.default_rng(int(seeds[r]))
        X = rng.standard_normal((B + 1, w + m, n))
        for first in range(0, B + 1, batch_size):
            stop = min(first + batch_size, B + 1)
            C, _ = rolling_paths(X[first:stop], w, "sample", False)
            values = infer_ai(C, lags)
            for name in names:
                bank[name][r, first:stop] = values[name]
            profiles[r, first:stop] = values["profile"]
        if (r + 1) % 25 == 0 or r + 1 == R:
            print(json.dumps({"phase": "finite", "completed": r+1, "total": R,
                              "elapsed_seconds": round(time.perf_counter()-start, 2)}), flush=True)
    if not all(np.isfinite(value).all() for value in bank.values()):
        raise FloatingPointError("Nonfinite finite-Gaussian statistic; no replicate was discarded")
    pvalues = dict(
        asymptotic_known_gaussian=2*ndtr(-np.abs(bank["z_gaussian"][:, 0])),
        asymptotic_tangent_studentized=2*ndtr(-np.abs(bank["z_student"][:, 0])),
        exact_mc_raw_slope=rank_pvalue(np.abs(bank["alpha"][:, 0]-1),
                                     np.abs(bank["alpha"][:, 1:]-1)),
        exact_mc_studentized=rank_pvalue(np.abs(bank["z_student"][:, 0]),
                                       np.abs(bank["z_student"][:, 1:])))
    rows = []
    for r in range(R):
        row = dict(replication=r, independent_bank_seed=int(seeds[r]),
                   dimension=n, window=w, increments=m, reference_replicates=B)
        row.update({name: float(bank[name][r, 0]) for name in names})
        for method, p in pvalues.items():
            row["p_" + method] = float(p[r])
            row["reject_" + method] = int(p[r] <= alpha0)
        rows.append(row)
    runtime = time.perf_counter() - start
    summaries = [rejection_row(method, p, alpha0, scenario="iid_gaussian",
                   null_valid=True, window=w, increments=m, dimension=n,
                   reference_replicates=B, independent_banks=True,
                   experiment_seconds=runtime) for method, p in pvalues.items()]
    write_csv(OUT / "finite_calibration_paths.csv", rows)
    write_csv(OUT / "finite_calibration_summary.csv", summaries)
    np.savez_compressed(OUT / "finite_calibration_reference_bank.npz",
        **bank, profile=profiles, independent_bank_seed=seeds,
        lags=np.array(lags), window=np.array(w), increments=np.array(m),
        dimension=np.array(n), observation_index=np.array(0),
        reference_indices=np.arange(1, B + 1), **{"p_"+k: v for k,v in pvalues.items()})
    print(json.dumps({"finite_summary": summaries}), flush=True)
    return dict(runtime_seconds=runtime, independent_outer_replications=R,
                independent_dataset_count=R*(B+1), references_per_observation=B,
                summary=summaries,
                raw_bank="results/v2/finite_calibration_reference_bank.npz",
                seed_namespace=721,
                bank_storage="All scalar statistics and profiles; raw iid Gaussian returns regenerate from each saved group seed.")


def permutation_experiment(config, batch_size):
    start = time.perf_counter()
    R, B = config["permutation_replications"], config["permutation_resamples"]
    n, w, m = config["dimension"], config["finite_window"], config["finite_increments"]
    lag_sets, nominal = config["lag_sets"], config["nominal_level"]
    scenarios = config["permutation_scenarios"]
    _, Sigma, factor = covariance_design(n)
    J, T = len(lag_sets), w + m
    all_rows, summaries, stored = [], [], {}
    for si, scenario in enumerate(scenarios):
        scenario_start = time.perf_counter()
        bank_scores = np.empty((R, B+1, J))
        bank_slopes = np.empty((R, B+1, J))
        bank_max = np.empty((R, B+1))
        full_shrinkage_states = np.empty((R, B+1), dtype=np.int16)
        raw_returns = np.empty((R, T, n))
        data_seeds = np.array([seeded(config["seed"], 722, si, r, 0)
                               for r in range(R)], dtype=np.uint64)
        permutation_seeds = np.array([seeded(config["seed"], 722, si, r, 1)
                                      for r in range(R)], dtype=np.uint64)
        for r in range(R):
            X = sample_returns(np.random.default_rng(int(data_seeds[r])), scenario,
                    T, n, factor, config["ar_coefficient_stress"])
            raw_returns[r] = X
            rng = np.random.default_rng(int(permutation_seeds[r]))
            # Every candidate lag set uses precisely the same random permutations.
            indices = np.empty((B+1, T), dtype=np.int32)
            indices[0] = np.arange(T)
            for b in range(1, B+1):
                indices[b] = rng.permutation(T)
            for first in range(0, B+1, batch_size):
                stop = min(first + batch_size, B+1)
                C, sh = rolling_paths(X[indices[first:stop]], w, "lw", True)
                mx, sl, sc = selected_score(C, lag_sets, metric="le")
                bank_max[r, first:stop] = mx
                bank_slopes[r, first:stop] = sl
                bank_scores[r, first:stop] = sc
                full_shrinkage_states[r, first:stop] = np.sum(sh == 1, axis=-1)
            if (r+1) % 25 == 0 or r+1 == R:
                print(json.dumps({"phase": "permutation", "scenario": scenario,
                                  "completed": r+1, "total": R,
                                  "elapsed_seconds": round(time.perf_counter()-scenario_start, 2)}),
                      flush=True)
        p_max = rank_pvalue(bank_max[:, 0], bank_max[:, 1:])
        p_candidates = rank_pvalue(bank_scores[:, 0, :],
                                   np.swapaxes(bank_scores[:, 1:, :], 1, 2))
        p_min = np.min(p_candidates, axis=1)
        valid = scenario != "ar_gaussian"
        runtime = time.perf_counter() - scenario_start
        unresolved_observed = np.isneginf(bank_max[:, 0])
        unresolved_reference = np.isneginf(bank_max[:, 1:])
        for r in range(R):
            row = dict(scenario=scenario, null_valid=valid, replication=r,
                       data_seed=int(data_seeds[r]), permutation_seed=int(permutation_seeds[r]),
                       dimension=n, window=w, increments=m, permutation_resamples=B,
                       selected_score=float(bank_max[r, 0]),
                       selected_candidate=(-1 if unresolved_observed[r]
                                           else int(np.argmax(bank_scores[r, 0]))),
                       p_selected_max=float(p_max[r]),
                       p_uncorrected_min_individual=float(p_min[r]),
                       reject_selected_max=int(p_max[r] <= nominal),
                       reject_uncorrected_any_individual=int(p_min[r] <= nominal),
                       all_candidates_unresolved=bool(unresolved_observed[r]),
                       unresolved_reference_datasets=int(np.sum(unresolved_reference[r])),
                       observed_full_shrinkage_states=int(full_shrinkage_states[r, 0]))
            for j in range(J):
                row[f"alpha_lagset_{j+1}"] = float(bank_slopes[r, 0, j])
                row[f"score_lagset_{j+1}"] = float(bank_scores[r, 0, j])
                row[f"p_lagset_{j+1}"] = float(p_candidates[r, j])
                row[f"unresolved_reference_lagset_{j+1}"] = int(
                    np.sum(np.isneginf(bank_scores[r, 1:, j])))
            all_rows.append(row)
        common = dict(scenario=scenario, null_valid=valid, dimension=n, window=w,
                      increments=m, permutation_resamples=B, candidate_lag_sets=J,
                      observed_all_unresolved=int(np.sum(unresolved_observed)),
                      reference_all_unresolved=int(np.sum(unresolved_reference)),
                      observed_any_full_shrinkage=int(np.sum(full_shrinkage_states[:, 0] > 0)),
                      scenario_seconds=runtime)
        summaries.append(rejection_row("selection_calibrated_max", p_max, nominal, **common))
        summaries.append(rejection_row("uncorrected_any_individual", p_min, nominal, **common))
        stored.update({f"{scenario}_candidate_scores": bank_scores,
                       f"{scenario}_candidate_slopes": bank_slopes,
                       f"{scenario}_max_scores": bank_max,
                       f"{scenario}_full_shrinkage_states": full_shrinkage_states,
                       f"{scenario}_raw_returns": raw_returns,
                       f"{scenario}_data_seeds": data_seeds,
                       f"{scenario}_permutation_seeds": permutation_seeds,
                       f"{scenario}_p_max": p_max,
                       f"{scenario}_p_candidates": p_candidates})
        # Checkpoint completed scenarios without changing any settings.
        write_csv(OUT / "permutation_paths.csv", all_rows)
        write_csv(OUT / "permutation_summary.csv", summaries)
        np.savez_compressed(OUT / "permutation_reference_bank.npz", **stored,
            lag_sets=np.array(lag_sets), covariance=Sigma, covariance_eigenvalues=EIGENVALUES,
            window=np.array(w), increments=np.array(m), dimension=np.array(n),
            observation_index=np.array(0), reference_indices=np.arange(1, B+1))
        print(json.dumps({"permutation_summary": summaries[-2:]}), flush=True)
    return dict(runtime_seconds=time.perf_counter()-start, outer_replications_per_scenario=R,
                references_per_observation=B, scenarios=scenarios, summary=summaries,
                raw_bank="results/v2/permutation_reference_bank.npz", seed_namespace=722,
                bank_storage="All original return datasets, all candidate/max statistics, and independent permutation seeds.",
                guarantee="Only row exchangeability; ar_gaussian is a stress scenario outside the guarantee.")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (OUT / "finite_calibration_summary.csv").open() as handle:
        finite = list(csv.DictReader(handle))
    with (OUT / "permutation_summary.csv").open() as handle:
        permutation = list(csv.DictReader(handle))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), constrained_layout=True)
    ax = axes[0]
    labels = ["Gaussian\nasymptotic", "Tangent\nasymptotic",
              "Monte Carlo\nraw slope", "Monte Carlo\nstudentized"]
    x = np.arange(len(finite))
    y = np.array([float(r["rejection_rate"]) for r in finite])
    lo = np.array([float(r["wilson95_low"]) for r in finite])
    hi = np.array([float(r["wilson95_high"]) for r in finite])
    colors = ["#747474", "#303030", "#2166ac", "#2166ac"]
    for j in x:
        ax.errorbar(j, y[j], yerr=[[y[j]-lo[j]], [hi[j]-y[j]]],
                    fmt="o", color=colors[j], capsize=4, markersize=6)
        ax.annotate(f"{100*y[j]:.1f}%", (j, hi[j]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(.05, color="#b2182b", linestyle="--", linewidth=1.1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Rejection probability")
    ax.set_ylim(0, max(.13, float(hi.max())+.055))
    ax.set_title("A  Finite Gaussian calibration", loc="left", fontweight="bold")
    ax.text(.02, .97, "600 independent datasets and reference banks\n"
            "w = 126, m = 59, n = 6; 199 references per test",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    ax.grid(axis="y", alpha=.15)
    ax = axes[1]
    scenario_labels = [("gaussian", "IID Gaussian"), ("student5", "IID elliptical $t_5$"),
                       ("ar_gaussian", "AR(0.35)\nstress")]
    methods = [("selection_calibrated_max", "Full selection calibrated", "#2166ac", "o", -.13),
               ("uncorrected_any_individual", "Any individual p ≤ 0.05", "#d6604d", "s", .13)]
    largest = 0.
    for method, label, color, marker, offset in methods:
        rows = [next(r for r in permutation if r["scenario"] == s and r["method"] == method)
                for s, _ in scenario_labels]
        y = np.array([float(r["rejection_rate"]) for r in rows])
        lo = np.array([float(r["wilson95_low"]) for r in rows])
        hi = np.array([float(r["wilson95_high"]) for r in rows])
        largest = max(largest, float(hi.max()))
        ax.errorbar(np.arange(3)+offset, y, yerr=np.stack([y-lo, hi-y]),
                    fmt=marker, color=color, capsize=4, markersize=6, label=label)
    ax.axvspan(1.58, 2.42, color="#eeeeee", zorder=-3)
    ax.axhline(.05, color="#b2182b", linestyle="--", linewidth=1.1)
    ax.set_xticks(np.arange(3), [label for _, label in scenario_labels])
    ax.set_ylim(0, min(1.05, max(.17, largest+.1)))
    ax.set_ylabel("Rejection probability")
    ax.set_title("B  Permutation calibration and lag selection", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.text(.02, .77, "300 datasets per law; 199 row permutations\n"
            "LW correlation + log-Euclidean geometry; 3 lag sets\n"
            "AR panel lies outside exchangeability assumptions",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    ax.grid(axis="y", alpha=.15)
    fig.get_layout_engine().set(w_pad=.04, h_pad=.03)
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / "manuscript" / f"fig_calibration_v2.{suffix}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/inference_v2.json")
    parser.add_argument("--phase", choices=("validate", "finite", "permutation", "all", "figure"),
                        default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    config_path = (ROOT / args.config).resolve()
    config = json.loads(config_path.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "figure":
        figure()
        return
    manifest_path = OUT / "calibration_run_manifest.json"
    sources = [Path(__file__).resolve(), ROOT/"src/inference_v2.py", ROOT/"src/core.py", config_path]
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    manifest = dict(started_at_utc=now(), phase=args.phase, design=config,
                    command=sys.argv, batch_size=args.batch_size,
                    source_sha256=source_hashes,
                    environment=dict(python=sys.version, numpy=np.__version__,
                                     scipy=scipy.__version__, sklearn=sklearn.__version__,
                                     platform=platform.platform()),
                    status="running")
    # Retain earlier completed phase metadata if phases are run separately.
    if manifest_path.exists() and args.phase in ("finite", "permutation"):
        previous = json.loads(manifest_path.read_text())
        for key in ("finite", "permutation", "validation"):
            if key in previous:
                manifest[key] = previous[key]
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        manifest["threadpools"] = threadpool_info()
        write_json(manifest_path, manifest)
        try:
            manifest["validation"] = validation(config, args.batch_size)
            write_json(manifest_path, manifest)
            if args.phase in ("all", "finite"):
                manifest["finite"] = finite_experiment(config, args.batch_size)
                write_json(manifest_path, manifest)
            if args.phase in ("all", "permutation"):
                manifest["permutation"] = permutation_experiment(config, args.batch_size)
                write_json(manifest_path, manifest)
            if all((OUT/f).exists() for f in ("finite_calibration_summary.csv", "permutation_summary.csv")):
                figure()
            manifest["source_sha256_at_completion"] = {
                str(p.relative_to(ROOT)): sha256(p) for p in sources}
            manifest["source_changed_during_run"] = source_hashes != manifest["source_sha256_at_completion"]
            manifest["finished_at_utc"] = now()
            manifest["elapsed_seconds"] = time.perf_counter()-start
            manifest["status"] = "completed"
            for name in ("finite_calibration_paths.csv", "finite_calibration_summary.csv",
                         "finite_calibration_reference_bank.npz", "permutation_paths.csv",
                         "permutation_summary.csv", "permutation_reference_bank.npz"):
                if (OUT/name).exists():
                    manifest.setdefault("output_sha256", {})[name] = sha256(OUT/name)
            write_json(manifest_path, manifest)
        except Exception as exc:
            manifest.update(status="failed", error=repr(exc), finished_at_utc=now(),
                            elapsed_seconds=time.perf_counter()-start)
            write_json(manifest_path, manifest)
            raise


if __name__ == "__main__":
    main()
