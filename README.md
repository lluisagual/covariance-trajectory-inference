# Statistical inference for geometric covariance trajectories under overlapping estimation

Code, configurations and numerical results for the article by

- **J. Alberto Conejero** (corresponding author, aconejero@upv.es), Instituto Universitario de Matemática Pura y Aplicada, Universitat Politècnica de València, Spain
- **Lluïsa Gual-Vayà** (lgual@uji.es), Instituto Universitario de Matemática Pura y Aplicada, Universitat Politècnica de València, and Department of Mathematics, Universitat Jaume I, Castelló, Spain

## Installation

Python 3.12 is recommended; `requirements.txt` pins the versions used.

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Usage

Run all commands from the root of the repository.

```bash
# Check the saved results and regenerate all figures and tables (in manuscript/)
python run_paper.py

# Rerun all the inference experiments, then regenerate figures and tables.
# This overwrites the files in results/v2/.
python run_paper.py --new-experiments
```

Individual experiments:

```bash
python src/validate_joint_v2.py --force
python src/validate_calibration_v2.py --config config/inference_v2.json --phase all --batch-size 64
python src/validate_lw_transfer_v2.py --config config/lw_transfer_v2.json
```

## Contents

| Location | Contents |
|---|---|
| `src/inference_v2.py` | Rolling covariance paths, AI/LE profiles, slope, studentizer, permutation test |
| `src/validate_joint_v2.py` | Joint null limit and local power (Table 1, Figures 1 and 2) |
| `src/validate_calibration_v2.py` | Gaussian Monte Carlo and permutation calibration (Tables 2 and 3, Figure 3) |
| `src/validate_lw_transfer_v2.py` | Sample versus Ledoit–Wolf comparison (Section 8.1) |
| `src/validate_noise_limit.py`, `src/validate_certificate.py` | Supporting experiments of the supplement |
| `src/resolution.py` | Deterministic error-bound routine; see `src/resolution_api.txt` |
| `src/make_*.py` | Figures and tables from the saved results |
| `config/` | Fixed settings and seeds |
| `results/v2/` | Results of the article's inference experiments, with execution manifests |
| `results/*.csv`, `results/*.npz` | Results of the supporting experiments |
| `source_results/` | Saved summary results of the earlier benchmark and the financial illustration |
| `validation/` | Check of the error-bound routine and hashes of `source_results/` |

The benchmark and financial illustration of Section 9 are represented here only
by their saved summary results. The code that generated them is not in this
repository, so the options `--full` and `--fetch-data` need a separate
`covariance_benchmarks/` directory.

## Example

```python
import numpy as np
from src.inference_v2 import rolling_paths, infer_ai, permutation_test

w, m = 126, 59
Sigma = 0.6 * np.eye(6) + 0.4                          # correlated returns
X = np.random.default_rng(1).multivariate_normal(np.zeros(6), Sigma, w + m)  # T x n

C, _ = rolling_paths(X, w, estimator="sample")
answer = infer_ai(C, lags=(1, 2, 5, 10, 20))
print(float(answer["alpha"]), float(answer["p_asymptotic_two_sided"]))

test = permutation_test(X, w=w, lag_sets=((1, 2, 5, 10, 20), (1, 2, 3, 5, 8)),
                        resamples=199, seed=1)
print(test["pvalue"])
```

The asymptotic p-value assumes iid returns with finite fourth moments, fixed
dimension and lags, and small `m/w`; for short trajectories use resampling. The
permutation test requires exchangeable return rows, so a rejection may reflect
serial dependence. Neither gives a confidence interval for a latent Hurst exponent.

## Data

The inference experiments are synthetic. The financial illustration uses the
[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
and the Cboe VIX history; raw data are not redistributed here.
