# Institutional Persistence in High School: Interpretable ML Analysis

Reproducible Python code for the paper *"Academic, Sociodemographic, and Health Determinants of Institutional Persistence in High School: An Interpretable Machine Learning Pilot Analysis"*.

All experiments use a fixed random seed (`42`) and run imputation, standardization, univariate feature selection (`SelectKBest`, `k = 5`), and class balancing strictly inside each cross-validation training fold.

## Repository structure

```text
.
├── analysis.py          # Feature engineering, statistical tests, 5x10 CV, SHAP, Figures 4-5
├── extra_tests.py       # Baselines, 28 pairwise Nadeau-Bengio t-tests, 1,000-permutation test
├── make_figs1_2.py      # 2D enrollment and dropout plots from INEGI (2024a, 2024b)
├── make_fig3.py         # Conceptual persistence diagram adapted from Orozco-Rodríguez (2022)
├── requirements.txt     # Pinned Python dependencies
└── .gitignore           # Excludes local survey data, .venv, and generated outputs
```

## Setup

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data availability

The anonymized student survey dataset (`data.csv`) is not included in this repository because participants were minors and consent did not cover public data release. It is available from the corresponding author upon reasonable request.

Once obtained, place `data.csv` in the repository root or pass its path with `--data`.

## Reproducing the results

Generate the INEGI context figures and the conceptual diagram (no survey data required):

```bash
python make_figs1_2.py --out-dir outputs
python make_fig3.py --out-dir outputs
```

Run the descriptive statistics, bivariate tests, 5x10 repeated stratified cross-validation, out-of-fold SHAP attributions, and Figures 4 and 5:

```bash
python analysis.py --data data.csv --out-dir outputs --seed 42
```

Run the majority-class and GPA-only baselines, all 28 pairwise Nadeau-Bengio corrected resampled t-tests, and the 1,000-permutation ROC-AUC test:

```bash
python extra_tests.py --data data.csv --out-dir outputs --n-permutations 1000 --seed 42
```

All numerical outputs are written to `outputs/results_summary.json` and `outputs/extra_tests.json`, and all figures are saved as 300 DPI PNG files in `outputs/`.
