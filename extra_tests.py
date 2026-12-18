"""Baseline comparisons, Nadeau-Bengio corrected t-tests, and ROC-AUC permutation test."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analysis import (
    DEFAULT_DATA,
    DEFAULT_OUT,
    SEED,
    build_model_configs,
    load_and_engineer_features,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def corrected_resampled_ttest(
    scores_a: list[float], scores_b: list[float], n_train: float, n_test: float
) -> dict[str, float | int]:
    """Compute Nadeau & Bengio (2003) corrected resampled t-test."""
    diff = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(diff)
    mean_diff = float(np.mean(diff))
    var_diff = float(np.var(diff, ddof=1))
    corr_var = (1.0 / k + n_test / n_train) * var_diff
    if corr_var <= 0:
        return {"mean_diff": mean_diff, "t_stat": 0.0, "p_value": 1.0, "df": k - 1}
    t_stat = mean_diff / np.sqrt(corr_var)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
    return {"mean_diff": mean_diff, "t_stat": float(t_stat), "p_value": p_val, "df": k - 1}


def eval_pipe_5x10(
    pipe: Any, X: pd.DataFrame, y: pd.Series, rskf: RepeatedStratifiedKFold
) -> dict[str, list[float]]:
    """Evaluate a pipeline across all Repeated Stratified CV splits."""
    res: dict[str, list[float]] = {
        k: [] for k in ["recall", "precision", "f1", "accuracy", "roc_auc", "pr_auc"]
    }
    for tr, te in rskf.split(X, y):
        pipe.fit(X.iloc[tr], y.iloc[tr])
        yp = pipe.predict(X.iloc[te])
        ys = pipe.predict_proba(X.iloc[te])[:, 1]
        res["recall"].append(recall_score(y.iloc[te], yp, pos_label=1, zero_division=0))
        res["precision"].append(precision_score(y.iloc[te], yp, pos_label=1, zero_division=0))
        res["f1"].append(f1_score(y.iloc[te], yp, pos_label=1, zero_division=0))
        res["accuracy"].append(accuracy_score(y.iloc[te], yp))
        res["roc_auc"].append(roc_auc_score(y.iloc[te], ys))
        res["pr_auc"].append(average_precision_score(y.iloc[te], ys))
    return res


def bh_fdr(pvals: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR q-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    for rank, idx in enumerate(order, start=1):
        q[idx] = min(1.0, pvals[idx] * m / rank)
    for r in range(m - 2, -1, -1):
        q[order[r]] = min(q[order[r]], q[order[r + 1]])
    return [float(v) for v in q]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baselines, pairwise t-tests, and permutation tests.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to survey CSV file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Directory for outputs.")
    parser.add_argument("--n-permutations", type=int, default=1000, help="Permutations per seed.")
    parser.add_argument("--perm-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="Seeds for 5-fold permutation tests.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for 5x10 CV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    X, y_risk, _, _, _ = load_and_engineer_features(args.data)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=args.seed)

    # Baselines
    maj_scores = eval_pipe_5x10(DummyClassifier(strategy="most_frequent"), X, y_risk, rskf)
    gpa_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=args.seed)),
    ])
    gpa_scores = eval_pipe_5x10(gpa_pipe, X[["Middle School GPA", "High School GPA"]], y_risk, rskf)

    # All 8 model and balancing configurations
    configs = build_model_configs(k_features=5, seed=args.seed)
    flat_models = {
        f"{strat}_{name}": pipe
        for strat, models in configs.items()
        for name, pipe in models.items()
    }
    model_scores = {k: eval_pipe_5x10(p, X, y_risk, rskf) for k, p in flat_models.items()}

    n_train = len(X) * 0.8
    n_test = len(X) * 0.2
    lr_key = "ClassWeightBalanced_Logistic Regression"

    # All 28 pairwise tests among the 8 configurations with BH-FDR per metric
    pairwise: dict[str, dict[str, Any]] = {"roc_auc": {}, "recall": {}}
    names = list(flat_models.keys())
    for metric in ("roc_auc", "recall"):
        keys, pvals = [], []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                key = f"{a}__vs__{b}"
                res = corrected_resampled_ttest(
                    model_scores[a][metric], model_scores[b][metric], n_train, n_test
                )
                pairwise[metric][key] = res
                keys.append(key)
                pvals.append(float(res["p_value"]))
        for key, qv in zip(keys, bh_fdr(pvals)):
            pairwise[metric][key]["fdr_q"] = qv

    vs_gpa = {
        "LR_vs_GPA_ROC_AUC": corrected_resampled_ttest(
            model_scores[lr_key]["roc_auc"], gpa_scores["roc_auc"], n_train, n_test
        ),
        "LR_vs_GPA_Recall": corrected_resampled_ttest(
            model_scores[lr_key]["recall"], gpa_scores["recall"], n_train, n_test
        ),
    }

    # Multi-seed permutation tests of mean 5-fold ROC-AUC (labels permuted before full pipeline)
    lr_pipe = flat_models[lr_key]
    y_np = y_risk.to_numpy()
    perm_by_seed: list[dict[str, Any]] = []
    for pseed in args.perm_seeds:
        rng = np.random.RandomState(pseed)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=pseed)

        def mean_cv_auc(y_arr: np.ndarray) -> float:
            aucs = []
            for tr, te in skf.split(X, y_arr):
                lr_pipe.fit(X.iloc[tr], y_arr[tr])
                ys = lr_pipe.predict_proba(X.iloc[te])[:, 1]
                aucs.append(roc_auc_score(y_arr[te], ys))
            return float(np.mean(aucs))

        obs_auc = mean_cv_auc(y_np)
        perm_aucs = np.array([mean_cv_auc(rng.permutation(y_np)) for _ in range(args.n_permutations)])
        perm_p = float((np.sum(perm_aucs >= obs_auc) + 1) / (args.n_permutations + 1))
        perm_by_seed.append({
            "seed": pseed,
            "n_permutations": args.n_permutations,
            "observed_mean_5fold_auc": obs_auc,
            "perm_mean_auc": float(np.mean(perm_aucs)),
            "perm_std_auc": float(np.std(perm_aucs, ddof=1)),
            "p_value": perm_p,
        })

    out = {
        "majority_baseline": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
            for k, v in maj_scores.items()
        },
        "gpa_only_baseline": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
            for k, v in gpa_scores.items()
        },
        "vs_gpa_corrected_ttests": vs_gpa,
        "all_28_pairwise_corrected_ttests": pairwise,
        "permutation_tests_roc_auc": perm_by_seed,
    }

    out_path = args.out_dir / "extra_tests.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved validation tests to {out_path}")


if __name__ == "__main__":
    main()
