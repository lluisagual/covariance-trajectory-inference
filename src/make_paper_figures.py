#!/usr/bin/env python3
"""Rebuild the three manuscript figures from the supplied result CSVs.

No simulations or data downloads are run here. The script reads the recorded
paths/summaries, checks the plotted summaries against path-level data where
available, and writes PDF/PNG figures plus an auditable numeric plot manifest.

Run from any directory:
    python /path/to/project/src/make_paper_figures.py

Requires numpy, pandas, and matplotlib. Figure canvases are exactly 160 mm
wide. The vector PDFs are the publication originals; PNGs are review copies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MM = 1.0 / 25.4
COLORS = {
    "blue": "#2E6286",
    "teal": "#4E8178",
    "orange": "#AF6239",
    "gray": "#6E7378",
    "ink": "#26343D",
    "grid": "#DCE1E4",
    "pale": "#F4E9E1",
}
CASES = ["fbm_H0.25", "fbm_H0.5", "fbm_H0.75", "deterministic_geodesic"]
CASE_LABELS = [r"fBm $H=0.25$", r"fBm $H=0.50$", r"fBm $H=0.75$", "Geodesic"]
STAGES = ["latent", "window_population", "estimated_lw"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.edgecolor": "#8E989E",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.2,
            "legend.fontsize": 7.3,
            "legend.frameon": False,
            "legend.handlelength": 1.9,
            "legend.borderaxespad": 0.4,
            "legend.labelspacing": 0.5,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.5,
            "grid.alpha": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, output: Path, stem: str, title: str) -> list[str]:
    paths = []
    fig.savefig(
        output / f"{stem}.pdf",
        metadata={"Title": title, "Creator": "make_paper_figures.py", "CreationDate": None, "ModDate": None},
    )
    fig.savefig(output / f"{stem}.png", dpi=300, metadata={"Title": title})
    for extension in ("pdf", "png"):
        paths.append(str((output / f"{stem}.{extension}").relative_to(ROOT)))
    plt.close(fig)
    return paths


def numeric_close(actual: float, recorded: float, label: str) -> None:
    if not np.isclose(actual, recorded, rtol=2e-10, atol=2e-12):
        raise ValueError(f"Recorded and recomputed summary differ for {label}: {actual} vs {recorded}")


def noise_limit(output: Path, manifest: dict) -> None:
    summary = pd.read_csv(ROOT / "results/new_limit_summary.csv")
    paths = pd.read_csv(ROOT / "results/new_limit_paths.csv")
    finite = summary[summary["case"] != "limit"].sort_values("window").copy()
    limit = summary[summary["case"] == "limit"].iloc[0]
    for row in summary.itertuples():
        g = paths.loc[paths["case"] == row.case]
        if len(g) != row.replications:
            raise ValueError(f"Replication count mismatch: {row.case}")
        numeric_close(g["alpha"].std(ddof=1), row.sd_alpha, f"{row.case}: slope SD")
        numeric_close(np.sqrt(np.mean(g["alpha_difference"] ** 2)), row.paired_alpha_rmse_to_limit,
                      f"{row.case}: paired RMSE")
        if row.case != "limit":
            numeric_close(g["raw_ai_msd5"].mean(), row.mean_raw_ai_msd5, f"{row.case}: raw MSD5")

    w = finite["window"].to_numpy()
    mean = finite["mean_raw_ai_msd5"].to_numpy()
    mcse = finite["sd_raw_ai_msd5"].to_numpy() / np.sqrt(finite["replications"].to_numpy())
    coefficient = float(limit["limit_expected_msd5"])
    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 73 * MM), constrained_layout=True)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlim(w[0] / 1.3, w[-1] * 1.3)
        ax.xaxis.set_major_locator(FixedLocator(w))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.grid(axis="y", which="major")
        ax.set_xlabel(r"Window length $w$")

    ax = axes[0]
    ax.set_title("(a) Vanishing displacements", pad=9)
    ax.set_yscale("log")
    ref_w = np.geomspace(w[0] / 1.15, w[-1] * 1.15, 150)
    reference, = ax.plot(ref_w, coefficient / ref_w ** 2, "--", color=COLORS["gray"], lw=1.1,
                        label=fr"${coefficient:g}w^{{-2}}$ (limit scaling)")
    measured = ax.errorbar(w, mean, yerr=2 * mcse, fmt="o-", color=COLORS["blue"],
                           capsize=2, elinewidth=0.8, label="Finite-window mean")
    ax.set_ylabel(r"Mean $P_5$ (affine-invariant)")
    ax.legend([measured, reference], ["Finite-window mean", fr"${coefficient:g}w^{{-2}}$ (limit scaling)"],
              loc="upper right")
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax = axes[1]
    ax.set_title("(b) Persistent slope spread", pad=9)
    ax.plot(w, finite["sd_alpha"], "o-", color=COLORS["blue"], label=r"$\mathrm{SD}(\widehat\alpha_w)$")
    ax.plot(w, finite["paired_alpha_rmse_to_limit"], "s-", color=COLORS["orange"],
            label=r"Paired RMSE to $\alpha_\infty$")
    ax.axhline(float(limit["sd_alpha"]), color=COLORS["gray"], ls="--", lw=1.0,
               label=r"$\mathrm{SD}(\alpha_\infty)$")
    ax.set_ylim(0, 0.070)
    ax.set_yticks([0, 0.02, 0.04, 0.06])
    ax.set_ylabel("Slope SD and paired RMSE")
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.54))

    outputs = save(fig, output, "fig_noise_limit", "Vanishing covariance displacements and persistent slope fluctuations")
    manifest["fig_noise_limit"] = {
        "inputs": ["results/new_limit_summary.csv", "results/new_limit_paths.csv"],
        "outputs": outputs,
        "plotted_rows": finite[["case", "window", "replications", "mean_raw_ai_msd5", "sd_alpha",
                                 "paired_alpha_rmse_to_limit"]].to_dict(orient="records"),
        "limit_sd_alpha": float(limit["sd_alpha"]),
        "reference_coefficient": coefficient,
        "uncertainty": "Panel a error bars are plus/minus two Monte Carlo standard errors of the mean. Panel b SD is across independent paths; paired RMSE measures coupling to the random limit.",
        "caption": "Constant population covariance, centered ML sample covariance, n=6 and M=60. (a) Mean affine-invariant profile P_5 and its asymptotic mean scaling 420/w^2. Error bars denote two Monte Carlo standard errors across 1,000 replications. (b) Across-path slope standard deviation stays positive while paired RMSE to the same-boundary random limit decreases. The constant latent path has an undefined log-profile slope; the figure does not assign it a true exponent of one.",
    }


def log_epsilon_axis(ax: plt.Axes, epsilon: np.ndarray) -> None:
    ax.set_xscale("log")
    ax.set_xlim(epsilon.min() / 1.6, epsilon.max() * 1.55)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=8))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 5), numticks=24))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Supplied Frobenius radius $\varepsilon$")
    ax.grid(axis="y", which="major")


def resolution(output: Path, manifest: dict) -> None:
    paths = pd.read_csv(ROOT / "results/certificate_paths.csv")
    summary = pd.read_csv(ROOT / "results/certificate_summary.csv").sort_values("epsilon")
    records = []
    for row in summary.itertuples():
        g = paths[np.isclose(paths["epsilon"], row.epsilon, rtol=1e-12, atol=0)]
        good = g[g["certified"]]
        if len(g) != row.n:
            raise ValueError("Certificate replication count mismatch")
        numeric_close(g["observed_alpha"].mean(), row.mean_alpha, "certificate mean alpha")
        numeric_close(g["observed_alpha"].std(ddof=1), row.sd_alpha, "certificate SD alpha")
        numeric_close(g["certified"].mean(), row.certified_fraction, "certified fraction")
        records.append(
            {
                "epsilon": float(row.epsilon),
                "paths": len(g),
                "certified": len(good),
                "mean_observed_alpha": float(g["observed_alpha"].mean()),
                "sd_observed_alpha": float(g["observed_alpha"].std(ddof=1)),
                "median_certificate_width": float(good["width"].median()) if len(good) else None,
                "q05_certificate_width": float(good["width"].quantile(0.05)) if len(good) else None,
                "q95_certificate_width": float(good["width"].quantile(0.95)) if len(good) else None,
                "median_lower": float(good["lower"].median()) if len(good) else None,
                "median_upper": float(good["upper"].median()) if len(good) else None,
            }
        )
    derived = pd.DataFrame(records)
    epsilon = derived["epsilon"].to_numpy()
    true_values = paths["true_alpha"].unique()
    if len(true_values) != 1 or not np.isclose(true_values[0], 2.0):
        raise ValueError("The controlled geodesic example must have true slope two")
    certified = derived["certified"] == derived["paths"]
    uncertified = derived["certified"] == 0
    if not np.all(certified | uncertified):
        raise ValueError("Update plot annotations if partially certified levels are introduced")
    first_uncertified = float(derived.loc[uncertified, "epsilon"].min())
    last_certified = float(derived.loc[certified, "epsilon"].max())
    boundary = np.sqrt(first_uncertified * last_certified)

    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 73 * MM), constrained_layout=True)
    for ax in axes:
        log_epsilon_axis(ax, epsilon)
        ax.axvspan(boundary, epsilon.max() * 1.55, color=COLORS["pale"], zorder=0)
    ax = axes[0]
    ax.set_title("(a) Perturbed finite-lag slope", pad=9)
    ax.axhline(2.0, ls="--", lw=1.0, color=COLORS["gray"], label=r"Latent slope $\alpha=2$")
    ax.plot(epsilon, derived["mean_observed_alpha"], color=COLORS["blue"], lw=1.1, zorder=2)
    ax.errorbar(derived.loc[certified, "epsilon"], derived.loc[certified, "mean_observed_alpha"],
                yerr=derived.loc[certified, "sd_observed_alpha"], fmt="o", color=COLORS["blue"],
                capsize=2, lw=0.9, label="Certified levels", zorder=3)
    ax.errorbar(derived.loc[uncertified, "epsilon"], derived.loc[uncertified, "mean_observed_alpha"],
                yerr=derived.loc[uncertified, "sd_observed_alpha"], fmt="x", color=COLORS["orange"],
                ms=5, mew=1.2, capsize=2, lw=0.9, label="Uncertified levels", zorder=3)
    ax.set_ylim(1.23, 2.08)
    ax.set_yticks([1.25, 1.50, 1.75, 2.00])
    ax.set_ylabel(r"Mean observed slope $\widehat\alpha$")
    ax.legend(loc="lower left", fontsize=7.1)

    ax = axes[1]
    ax.set_title("(b) Certificate resolution", pad=9)
    values = derived.loc[certified, "median_certificate_width"].to_numpy(dtype=float)
    lower = derived.loc[certified, "q05_certificate_width"].to_numpy(dtype=float)
    upper = derived.loc[certified, "q95_certificate_width"].to_numpy(dtype=float)
    ax.errorbar(derived.loc[certified, "epsilon"], values, yerr=np.vstack([values - lower, upper - values]),
                fmt="o-", color=COLORS["teal"], capsize=2, elinewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.0015, 2.0)
    ax.set_ylabel("Median certified interval width")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.text(np.sqrt(first_uncertified * epsilon.max()), 0.55, "All 100 paths\nuncertified",
            transform=ax.get_xaxis_transform(), ha="center", va="center", color=COLORS["orange"],
            fontsize=7.2, rotation=90)

    outputs = save(fig, output, "fig_resolution", "Finite-lag slope resolution under bounded matrix perturbations")
    manifest["fig_resolution"] = {
        "inputs": ["results/certificate_paths.csv", "results/certificate_summary.csv"],
        "outputs": outputs,
        "plotted_rows": records,
        "uncertainty": "Panel a error bars are one across-path SD. Panel b bars span the empirical 5th–95th percentiles of interval width among certified paths, not a confidence interval. Uncertified widths are absent, never set to zero.",
        "caption": "Controlled geodesic covariance path with latent finite-lag slope two, perturbed by matrices of prescribed Frobenius norm epsilon. Each level contains 100 perturbed paths. (a) Mean observed slope with one across-path standard deviation; symbols distinguish levels where all paths are certified from levels where no path is certified. (b) Median issued interval width with empirical 5th–95th percentile bars. The final two levels, epsilon=0.01 and 0.03, issue no interval and are shaded. This is deterministic error-bound validation, not a market confidence procedure.",
    }


def roughness(output: Path, manifest: dict) -> None:
    summary = pd.read_csv(ROOT / "source_results/analytic_dynamics_summary.csv")
    cov = summary[(summary["representation"] == "covariance") & (summary["metric"] == "ai")
                  & summary["case"].isin(CASES)]
    if len(cov) != len(CASES) * len(STAGES) or not np.all(cov["valid_slopes"] == cov["paths"]):
        raise ValueError("Unexpected covariance roughness subset or unresolved slopes")
    fig, ax = plt.subplots(figsize=(160 * MM, 74 * MM), constrained_layout=True)
    group = np.arange(len(CASES), dtype=float)
    width = 0.235
    stage_labels = ["Latent covariance", "Population window mean", "Ledoit–Wolf estimate"]
    stage_colors = [COLORS["blue"], COLORS["teal"], COLORS["orange"]]
    rows = []
    for offset, stage, label, color in zip((-1, 0, 1), STAGES, stage_labels, stage_colors):
        data = cov[cov["stage"] == stage].set_index("case").loc[CASES]
        mean = data["mean_alpha"].to_numpy()
        sd = data["sd_alpha"].to_numpy()
        positions = group + offset * width
        ax.bar(positions, mean, width=width * 0.9, color=color, label=label, zorder=2)
        ax.errorbar(positions, mean, yerr=sd, fmt="none", ecolor=COLORS["ink"],
                    elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=3)
        for xpos, value, spread in zip(positions, mean, sd):
            ax.text(xpos, value - spread - 0.065, f"{value:.2f}", ha="center", va="top", fontsize=7.2,
                    color="white", zorder=4)
        rows.extend(data.reset_index()[["case", "stage", "paths", "valid_slopes", "mean_alpha", "sd_alpha"]]
                    .to_dict(orient="records"))
    ax.set_xticks(group, CASE_LABELS)
    ax.set_ylim(0, 2.28)
    ax.set_xlim(-0.58, 3.58)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_ylabel(r"Mean finite-lag slope $\widehat\alpha$ (AI)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), columnspacing=1.1,
              handlelength=1.3, fontsize=7.5)
    outputs = save(fig, output, "fig_roughness", "Latent, window-averaged, and estimated covariance scaling")

    corr = summary[(summary["representation"] == "correlation") & (summary["metric"] == "ai")
                   & (summary["stage"] == "estimated_lw")].set_index("case").loc[CASES]
    corr = corr.reset_index()[["case", "paths", "valid_slopes", "undefined_fraction", "mean_alpha", "sd_alpha"]]
    corr.to_csv(output / "roughness_correlation_table.csv", index=False)
    table_lines = [
        "% Generated by src/make_paper_figures.py from analytic_dynamics_summary.csv.",
        "% Mean and SD refer only to resolved correlation-path slopes.",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Case & Resolved / 1000 & Unresolved (\%) & Mean $\widehat\alpha$ & SD \\",
        r"\midrule",
    ]
    tex_labels = [r"fBm $H=0.25$", r"fBm $H=0.50$", r"fBm $H=0.75$", "Geodesic"]
    for label, row in zip(tex_labels, corr.itertuples()):
        table_lines.append(f"{label} & {row.valid_slopes:d} & {100 * row.undefined_fraction:.1f} & "
                           f"{row.mean_alpha:.3f} & {row.sd_alpha:.3f} " + r"\\")
    table_lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (output / "table_roughness_correlation.tex").write_text("\n".join(table_lines))
    manifest["fig_roughness"] = {
        "inputs": ["source_results/analytic_dynamics_summary.csv"],
        "outputs": outputs,
        "plotted_rows": rows,
        "correlation_rows": corr.to_dict(orient="records"),
        "table_outputs": ["manuscript/table_roughness_correlation.tex", "manuscript/roughness_correlation_table.csv"],
        "uncertainty": "Bars are recorded means and error bars are one across-path SD, not standard errors or confidence intervals. All plotted covariance slopes are resolved.",
        "caption": "Affine-invariant finite-lag slopes for covariance paths under three fractional Brownian coordinates and a deterministic geodesic. Bars show means and error bars one across-path standard deviation, using 1,000 paths per case. The three stages are the latent covariance, arithmetic population window average, and Ledoit–Wolf estimate. All covariance slopes shown are resolved. Correlation-path resolution fractions and conditional slope summaries are reported separately in the generated table.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "manuscript")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    manifest = {
        "status": "generated_and_numerically_checked",
        "script": "src/make_paper_figures.py",
        "canvas_width_mm": 160,
        "png_dpi": 300,
        "runtime": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "source_hashes": {},
    }
    noise_limit(args.output, manifest)
    resolution(args.output, manifest)
    roughness(args.output, manifest)
    sources = sorted({item for key in ("fig_noise_limit", "fig_resolution", "fig_roughness")
                      for item in manifest[key]["inputs"]})
    manifest["source_hashes"] = {source: sha256(ROOT / source) for source in sources}
    manifest["script_sha256"] = sha256(Path(__file__))
    manifest["interpretive_guards"] = [
        "No reference alpha=1 is presented as the true exponent of a constant latent path.",
        "Paired RMSE is to the random same-boundary limit, not to an unknown latent exponent.",
        "Undefined or uncertified entries are never plotted as zeros or silently dropped without disclosure.",
        "Algebraic certificate validation is not described as empirical financial confidence coverage.",
        "No reruns, new observations, or holdout data were used to make the figures.",
    ]
    destination = ROOT / "validation/figure_audit.json"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Created three PDF/PNG figures in {args.output}")
    print(f"Created numeric and interpretation audit: {destination}")


if __name__ == "__main__":
    main()
