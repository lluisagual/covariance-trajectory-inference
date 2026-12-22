#!/usr/bin/env python3
"""Regenerate the figures/tables of the article or reproduce its experiments.

Default/--reuse-results: verify saved numerical inputs, redraw all figures and
tables in manuscript/. No experiments are rerun. PDFs are compiled only if the
TeX sources and src/compile_manuscript.py are present (not in this repository).
--new-experiments: rerun all three V2 validators with their fixed configurations.
--full --offline: also rerun the original benchmark and supporting V1 validations.
--fetch-data: run only the original public-data acquisition/verification stage.

Numerical reruns overwrite their derived outputs in this project. Extract a
second copy of the archive to retain the delivered outputs for comparison.
"""
from __future__ import annotations

import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
V2 = ROOT / "results/v2"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def check_hash(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required reproducibility input is missing: {path}")
    if sha(path) != expected:
        raise RuntimeError(f"Saved-input SHA-256 mismatch: {path}")


def verify_inputs(*, numerical_results: bool) -> dict:
    """Check locked designs and inputs without rewriting experiment manifests.

    Figure files are excluded: plot regeneration can change PDF creation-time
    metadata without changing a numerical result. Source hashes and historical
    source snapshots remain available in the original execution manifests.
    """
    for name in ("certificate", "new_noise_limit", "inference_v2"):
        lock = read_json(ROOT / f"config/{name}_lock.json")
        check_hash(ROOT / f"config/{name}.json", lock["sha256"])
    lw_manifest = read_json(V2 / "lw_transfer_manifest.json")
    check_hash(ROOT / "config/lw_transfer_v2.json", lw_manifest["config_sha256"])
    inherited = read_json(ROOT / "validation/inherited_results_manifest.json")
    for name, metadata in inherited.items():
        check_hash(ROOT / "source_results" / name, metadata["sha256"])
    if not numerical_results:
        return inherited
    for filename in ("joint_execution_manifest.json", "calibration_run_manifest.json"):
        manifest = read_json(V2 / filename)
        if manifest.get("status") != "completed":
            raise RuntimeError(f"Incomplete experiment: {filename}")
        for name, digest in manifest["output_sha256"].items():
            if Path(name).suffix in {".csv", ".npz"}:
                check_hash(V2 / name, digest)
    if lw_manifest["replications"] != lw_manifest["expected_replications"]:
        raise RuntimeError("The saved LW experiment is incomplete.")
    for name, metadata in lw_manifest["outputs"].items():
        check_hash(V2 / name, metadata["sha256"])
    return inherited


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-results", action="store_true",
                      help="Rebuild from saved results (the default)")
    mode.add_argument("--new-experiments", action="store_true",
                      help="Rerun the fixed V2 joint, calibration, and LW experiments")
    mode.add_argument("--full", action="store_true",
                      help="Rerun the original benchmark, V1 validations and V2 experiments")
    mode.add_argument("--fetch-data", action="store_true",
                      help="Run only the original benchmark's public-data stage")
    parser.add_argument("--offline", action="store_true",
                        help="Require the archived financial data; do not request new data")
    parser.add_argument("--refresh-data", action="store_true",
                        help="Download a new public-data vintage (not exact replay)")
    parser.add_argument("--skip-pdf", action="store_true",
                        help="Generate figures/tables without compiling either PDF")
    parser.add_argument("--tex-engine", default="auto",
                        choices=("auto", "latexmk", "pdflatex", "tectonic", "local"),
                        help="Compiler used for both article and supplement")
    parser.add_argument("--workers", type=int, default=3,
                        help="Worker processes for the original monitoring benchmark")
    parser.add_argument("--benchmark-root", type=Path,
                        default=ROOT.parent / "covariance_benchmarks",
                        help="Sibling original benchmark directory")
    args = parser.parse_args()
    (ROOT / "manuscript").mkdir(exist_ok=True)
    if not ((ROOT / "manuscript/main.tex").is_file()
            and (ROOT / "src/compile_manuscript.py").is_file()):
        args.skip_pdf = True
    if args.offline and args.refresh_data:
        parser.error("Choose --offline or --refresh-data, not both.")
    if args.refresh_data and not (args.full or args.fetch_data):
        parser.error("--refresh-data requires --full or --fetch-data.")
    if args.workers < 1:
        parser.error("--workers must be positive.")

    logdir = ROOT / "validation/paper_runlogs"
    logdir.mkdir(parents=True, exist_ok=True)
    audit_path = ROOT / "validation/paper_pipeline_v2.json"
    audit = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": {**vars(args), "benchmark_root": str(args.benchmark_root)},
        "effective_mode": ("fetch-data" if args.fetch_data else "full" if args.full
                           else "new-experiments" if args.new_experiments
                           else "reuse-results"),
        "runner_sha256": sha(Path(__file__)),
        "stages": [], "status": "running",
    }

    def save_audit() -> None:
        audit_path.write_text(json.dumps(audit, indent=2) + "\n")

    def run(label: str, command: list[str], cwd: Path = ROOT) -> None:
        start = time.perf_counter()
        logfile = logdir / f"{label}.log"
        print(f"[{label}] running", flush=True)
        with logfile.open("w") as stream:
            process = subprocess.run(command, cwd=cwd, stdout=stream,
                                     stderr=subprocess.STDOUT, text=True)
        audit["stages"].append({
            "stage": label, "command": command, "cwd": str(cwd),
            "seconds": time.perf_counter() - start,
            "exit_code": process.returncode,
            "log": str(logfile.relative_to(ROOT)),
        })
        save_audit()
        if process.returncode:
            print(logfile.read_text()[-8000:], file=sys.stderr)
            raise RuntimeError(f"Stage {label} failed; see {logfile}")
        print(f"[{label}] completed in {audit['stages'][-1]['seconds']:.1f}s", flush=True)

    py = sys.executable
    benchmark = args.benchmark_root.resolve()
    save_audit()
    try:
        # A data-only request does not require the numerical article outputs.
        inherited = None
        if not args.fetch_data:
            inherited = verify_inputs(numerical_results=not (args.full or args.new_experiments))
            audit["input_hash_verification"] = "passed"
        if args.full or args.fetch_data:
            if not (benchmark / "run_all.py").is_file():
                raise FileNotFoundError(
                    "Extract covariance_benchmarks beside jcam_covariance_v2, "
                    "or supply --benchmark-root /absolute/path/to/covariance_benchmarks.")
            command = [py, "run_all.py", "--workers", str(args.workers)]
            if args.offline:
                command.append("--offline")
            if args.refresh_data:
                command.append("--refresh-data")
            if args.fetch_data:
                command += ["--stages", "data"]
            else:
                command.append("--skip-pdf")
            run("benchmark_data" if args.fetch_data else "full_benchmark", command, benchmark)
            if args.fetch_data:
                audit["data_only"] = True
                print("Data access stage complete; numerical results were not refitted.", flush=True)
            else:
                # Preserve the frozen supplement's provenance. Timing CSVs and
                # last-bit calculations can differ on a new machine; report all
                # byte differences instead of silently adopting new results.
                comparison = {}
                for name, metadata in inherited.items():
                    actual = sha(benchmark / "results" / name)
                    comparison[name] = {
                        "delivered_sha256": metadata["sha256"],
                        "recomputed_sha256": actual,
                        "byte_identical": actual == metadata["sha256"],
                    }
                audit["benchmark_comparison"] = comparison
                audit["benchmark_adoption"] = (
                    "Original benchmark recomputed in its own directory. Frozen source_results "
                    "and inherited_results_manifest.json retained for the delivered supplement.")
                differences = sum(not record["byte_identical"] for record in comparison.values())
                print(f"[benchmark comparison] {differences}/{len(comparison)} files differ in "
                      "bytes; full comparison recorded. Frozen supplement inputs retained.", flush=True)

        if not args.fetch_data:
            if args.full:
                run("supporting_null_limit", [py, "src/validate_noise_limit.py", "--force"])
                run("supporting_enclosure", [py, "src/validate_certificate.py"])
            if args.full or args.new_experiments:
                run("joint_inference_v2", [py, "src/validate_joint_v2.py", "--force"])
                run("finite_and_permutation_v2", [py, "src/validate_calibration_v2.py",
                                                  "--config", "config/inference_v2.json",
                                                  "--phase", "all", "--batch-size", "64"])
                run("lw_transfer_v2", [py, "src/validate_lw_transfer_v2.py",
                                       "--config", "config/lw_transfer_v2.json"])
                verify_inputs(numerical_results=True)
                audit["rerun_hash_verification"] = "passed"
            run("certificate_api", [py, "validation/check_resolution.py"])
            run("supplement_figures", [py, "src/make_paper_figures.py"])
            run("supplement_tables", [py, "src/make_paper_tables.py"])
            run("joint_figures_v2", [py, "src/validate_joint_v2.py", "--figures-only"])
            run("calibration_figure_v2", [py, "src/validate_calibration_v2.py", "--phase", "figure"])
            run("inference_tables_v2", [py, "src/make_inference_tables_v2.py"])
            if not args.skip_pdf:
                for source, target in (
                    ("main", "JCAM_Covariance_Inference_V2.pdf"),
                    ("supplement", "JCAM_Covariance_Inference_V2_Supplement.pdf"),
                ):
                    run(f"pdf_{source}", [py, "src/compile_manuscript.py", "--source",
                                          f"manuscript/{source}.tex", "--engine", args.tex_engine])
                    shutil.copy2(ROOT / f"manuscript/{source}.pdf", ROOT / target)
        audit["status"] = "completed"
        print("Selected V2 paper workflow completed.", flush=True)
    except Exception as exc:
        audit.update(status="failed", error=repr(exc))
        raise
    finally:
        audit["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save_audit()


if __name__ == "__main__":
    main()
