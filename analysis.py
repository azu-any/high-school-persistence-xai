"""Statistical, machine learning, and SHAP analysis for institutional persistence.

Evaluates four classifiers under Repeated Stratified 5x10 Cross-Validation with
all preprocessing, feature selection, and class balancing inside training folds.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
DEFAULT_DATA = Path(__file__).resolve().parent / "data.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs"

COMPOSITE_GROUPS: dict[str, list[str]] = {
    "Reading Habits": [
        "LecturaBibliografiaPrograma", "BibliografiaBuscoPorMiCuenta",
        "Antologias", "RevistasEspecializadas", "Enciclopedias",
        "Diccionarios", "LibrosDeTexto", "PaginasWeb",
    ],
    "Material Access": [
        "ObtienesMaterialBiblioteca", "LoCompro", "LosFotocopio",
        "PidoPrestados", "ViaInternet",
    ],
    "Reviewed Assignment Elements": [
        "RevPresentacion", "RevUsoDeBibliografia", "RevOrtografia",
        "RevRedaccion", "RevExtension", "RevDominioDeLaMateria",
        "RevIdeasOriginales", "RevCapacidadDeAnalisis",
        "RevCapacidadDeCritica", "RevCapacidadDeSintesis",
        "RevOrdenCoherencia",
    ],
    "Parental Schooling": ["EscolaridadPadre", "EscolaridadMadre"],
    "Student Work": ["CuantasHorasTrabajas", "Trabajas", "Tiempo Otra Actividad Laboral"],
    "Indigenous Heritage": ["HablasLenguaIndigena", "FamiliaHablaIndigena", "FamiliaIndigenas"],
}

RENAME_MAP: dict[str, str] = {
    "Sexo": "Sex",
    "Edad": "Age",
    "Exigencia Academica": "Academic Rigor",
    "Ambiente Socialcultural": "Sociocultural Environment",
    "Relacion Familia": "Family Relationship",
    "Relacion Amistades": "Peer Relationships",
    "Relacion Maestros": "Teacher-Student Relationship",
    "Nivel Expectativa MS": "High School Expectations",
    "Horas Preparacion": "Study Preparation Hours",
    "Estudio Solo": "Individual Study",
    "Estudio En Grupo": "Group Study",
    "Tiempo Cubrir Temario": "Time to Cover Syllabus",
    "Tiempo Realizar Lecturas": "Time for Readings",
    "Tiempo Otra Actividad Academica": "Time for Extracurricular Academics",
    "Profesores Revisan Trabajos": "Teachers Review Assignments",
    "Profesores Regresan Trabajos": "Teachers Return Assignments",
    "Profesores Feedback Trabajos": "Teacher Feedback on Assignments",
    "Creatividad": "Promoted Creativity",
    "Cooperacion": "Encouraged Collaboration",
    "Importancia Estudios": "Family Value of Education",
    "TiempoTrasladoEsc": "Commuting Time",
    "Condiciones De Salud": "Health Conditions",
    "TienesRecursosEconomicos": "Economic Resources",
    "MedioTransporte": "Mode of Transportation",
    "TipoEscuelaSec": "Middle School Type",
    "PromedioEscuelaSec": "Middle School GPA",
    "Promedio Actual Preparatoria": "High School GPA",
    "Hermanos En Licenciatura": "Siblings in University",
}

CATEGORICAL_COLS = {
    "Sex", "Mode of Transportation", "Middle School Type", "Siblings in University"
}


def load_and_engineer_features(
    csv_path: Path | str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Load survey CSV, aggregate composite indices, and separate target."""
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)

    target_col = "Estudiarias En La Misma Prepa"
    leak_col = "Recomiendas Tu Institucion"
    univ_col = "EstudiarLicenciatura"

    leak_corr, leak_p = stats.spearmanr(df[target_col], df[leak_col])

    for new_name, cols in COMPOSITE_GROUPS.items():
        df[new_name] = df[cols].mean(axis=1)
        df = df.drop(columns=cols)

    df = df.rename(columns=RENAME_MAP)

    y_persist = df[target_col].astype(int)
    y_risk = (1 - y_persist).astype(int)  # 1 = non-persisting, 0 = persisting
    univ_counts = df[univ_col].value_counts().to_dict()
    X = df.drop(columns=[target_col, leak_col, univ_col])

    meta: dict[str, Any] = {
        "n_samples": int(len(df)),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "target_persist_counts": {int(k): int(v) for k, v in y_persist.value_counts().items()},
        "target_risk_counts": {int(k): int(v) for k, v in y_risk.value_counts().items()},
        "univ_aspiration_counts": {int(k): int(v) for k, v in univ_counts.items()},
        "sex_counts": {int(k): int(v) for k, v in df["Sex"].value_counts().items()},
        "age_mean": float(df["Age"].mean()),
        "age_std": float(df["Age"].std(ddof=1)),
        "excluded_recommend_spearman_r": float(leak_corr),
        "excluded_recommend_p": float(leak_p),
    }
    return X, y_risk, y_persist, df, meta


def run_statistical_tests(
    X: pd.DataFrame, y_risk: pd.Series
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute GPA descriptive statistics, Wilcoxon test, and bivariate tests."""
    ms_gpa = X["Middle School GPA"]
    hs_gpa = X["High School GPA"]
    shapiro_ms = stats.shapiro(ms_gpa)
    shapiro_hs = stats.shapiro(hs_gpa)
    wilcoxon_res = stats.wilcoxon(ms_gpa, hs_gpa, method="approx")

    def summarize_gpa(s: pd.Series, sw: Any) -> dict[str, float | int]:
        return {
            "n": int(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "q1": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q3": float(s.quantile(0.75)),
            "max": float(s.max()),
            "shapiro_W": float(sw.statistic),
            "shapiro_p": float(sw.pvalue),
        }

    gpa_stats = {
        "middle_school": summarize_gpa(ms_gpa, shapiro_ms),
        "high_school": summarize_gpa(hs_gpa, shapiro_hs),
        "wilcoxon_W": float(wilcoxon_res.statistic),
        "wilcoxon_z": float(wilcoxon_res.zstatistic),
        "wilcoxon_p": float(wilcoxon_res.pvalue),
    }

    bivariate_results: list[dict[str, Any]] = []
    for col in X.columns:
        if col in CATEGORICAL_COLS:
            ct = pd.crosstab(X[col], y_risk)
            chi2, p, _, _ = stats.chi2_contingency(ct)
            n = ct.sum().sum()
            min_dim = min(ct.shape) - 1
            effect = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0
            bivariate_results.append({
                "feature": col,
                "test": "Chi-square",
                "statistic": float(chi2),
                "p_value": float(p),
                "effect_size": effect,
                "effect_metric": "Cramer_V",
            })
        else:
            g0 = X.loc[y_risk == 0, col].dropna()
            g1 = X.loc[y_risk == 1, col].dropna()
            u_stat, p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
            r_rb = float(1.0 - (2.0 * u_stat) / (len(g1) * len(g0)))
            bivariate_results.append({
                "feature": col,
                "test": "Mann-Whitney U",
                "statistic": float(u_stat),
                "p_value": float(p),
                "effect_size": abs(r_rb),
                "effect_metric": "rank_biserial_r",
                "mean_persist": float(g0.mean()),
                "mean_at_risk": float(g1.mean()),
            })

    bivariate_results.sort(key=lambda d: d["p_value"])
    m = len(bivariate_results)
    for i, item in enumerate(bivariate_results, start=1):
        item["fdr_q"] = min(1.0, item["p_value"] * m / i)
    for i in range(m - 2, -1, -1):
        bivariate_results[i]["fdr_q"] = min(
            bivariate_results[i]["fdr_q"], bivariate_results[i + 1]["fdr_q"]
        )

    return gpa_stats, bivariate_results


def build_model_configs(k_features: int = 5, seed: int = SEED) -> dict[str, dict[str, Any]]:
    """Build the eight classifier and balancing pipelines."""
    return {
        "ClassWeightBalanced": {
            "Logistic Regression": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=seed)),
            ]),
            "Linear SVM": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("clf", CalibratedClassifierCV(
                    SVC(kernel="linear", C=0.05, class_weight="balanced", random_state=seed),
                    cv=3, ensemble=False,
                )),
            ]),
            "Random Forest": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("clf", RandomForestClassifier(
                    n_estimators=200, max_depth=4, min_samples_leaf=3,
                    class_weight="balanced", random_state=seed,
                )),
            ]),
            "Decision Tree": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("clf", DecisionTreeClassifier(
                    max_depth=3, min_samples_leaf=3,
                    class_weight="balanced", random_state=seed,
                )),
            ]),
        },
        "SMOTE": {
            "Logistic Regression": ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("smote", SMOTE(k_neighbors=3, random_state=seed)),
                ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=seed)),
            ]),
            "Linear SVM": ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("smote", SMOTE(k_neighbors=3, random_state=seed)),
                ("clf", CalibratedClassifierCV(
                    SVC(kernel="linear", C=0.05, random_state=seed),
                    cv=3, ensemble=False,
                )),
            ]),
            "Random Forest": ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("smote", SMOTE(k_neighbors=3, random_state=seed)),
                ("clf", RandomForestClassifier(
                    n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=seed,
                )),
            ]),
            "Decision Tree": ImbPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_features)),
                ("smote", SMOTE(k_neighbors=3, random_state=seed)),
                ("clf", DecisionTreeClassifier(
                    max_depth=3, min_samples_leaf=3, random_state=seed,
                )),
            ]),
        },
    }


def evaluate_models(
    X: pd.DataFrame, y_risk: pd.Series, k_features: int = 5, seed: int = SEED
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Repeated Stratified 5x10 Cross-Validation for all eight configurations."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=seed)
    configs = build_model_configs(k_features=k_features, seed=seed)

    all_results: dict[str, Any] = {}
    selected_feature_freq = {col: 0 for col in X.columns}

    for strategy_name, models in configs.items():
        all_results[strategy_name] = {}
        for model_name, pipe in models.items():
            metrics: dict[str, list[float]] = {
                k: [] for k in ["recall", "precision", "f1", "accuracy", "roc_auc", "pr_auc"]
            }
            cm_total = np.zeros((2, 2), dtype=int)
            for train_idx, test_idx in rskf.split(X, y_risk):
                X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr, y_te = y_risk.iloc[train_idx], y_risk.iloc[test_idx]
                pipe.fit(X_tr, y_tr)
                if strategy_name == "ClassWeightBalanced" and model_name == "Logistic Regression":
                    mask = pipe.named_steps["select"].get_support()
                    for col, m in zip(X.columns, mask):
                        if m:
                            selected_feature_freq[col] += 1

                y_pred = pipe.predict(X_te)
                y_score = pipe.predict_proba(X_te)[:, 1]

                metrics["recall"].append(recall_score(y_te, y_pred, pos_label=1, zero_division=0))
                metrics["precision"].append(precision_score(y_te, y_pred, pos_label=1, zero_division=0))
                metrics["f1"].append(f1_score(y_te, y_pred, pos_label=1, zero_division=0))
                metrics["accuracy"].append(accuracy_score(y_te, y_pred))
                metrics["roc_auc"].append(roc_auc_score(y_te, y_score))
                metrics["pr_auc"].append(average_precision_score(y_te, y_score))
                cm_total += confusion_matrix(y_te, y_pred, labels=[0, 1])

            all_results[strategy_name][model_name] = {
                k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
                for k, v in metrics.items()
            }
            all_results[strategy_name][model_name]["avg_confusion_matrix_per_repeat"] = (
                cm_total / 10.0
            ).tolist()

    selection_stability = sorted(
        [
            {"feature": col, "selected_folds": cnt, "selection_pct": round(100.0 * cnt / 50.0, 1)}
            for col, cnt in selected_feature_freq.items()
            if cnt > 0
        ],
        key=lambda d: d["selected_folds"],
        reverse=True,
    )
    return all_results, selection_stability


def generate_gpa_figure(X: pd.DataFrame, out_dir: Path) -> Path:
    """Save Okabe-Ito colorblind-safe GPA distribution figure."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)

    sns.histplot(
        X["Middle School GPA"], bins=8, kde=True, color="#56B4E9",
        edgecolor="#0072B2", alpha=0.7, ax=axes[0],
    )
    axes[0].set_title(f"Middle School GPA Distribution ($n = {len(X)}$)", fontweight="bold")
    axes[0].set_xlabel("Grade Point Average (GPA)")
    axes[0].set_ylabel("Frequency (Students)")
    axes[0].set_xlim(6.8, 10.1)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    sns.histplot(
        X["High School GPA"], bins=8, kde=True, color="#E69F00",
        edgecolor="#A66A00", alpha=0.7, ax=axes[1],
    )
    axes[1].set_title(f"High School GPA Distribution ($n = {len(X)}$)", fontweight="bold")
    axes[1].set_xlabel("Grade Point Average (GPA)")
    axes[1].set_xlim(6.8, 10.1)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    dest = out_dir / "Figura4.png"
    fig.savefig(dest, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dest


def generate_oof_shap(
    X: pd.DataFrame, y_risk: pd.Series, out_dir: Path, k_features: int = 5, seed: int = SEED
) -> list[dict[str, Any]]:
    """Compute strictly out-of-fold SHAP values on balanced Logistic Regression."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_shap = np.zeros(X.shape, dtype=float)
    oof_X_scaled = np.zeros(X.shape, dtype=float)

    for train_idx, test_idx in skf.split(X, y_risk):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr = y_risk.iloc[train_idx]

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(imp.fit_transform(X_tr))
        X_te_sc = sc.transform(imp.transform(X_te))
        oof_X_scaled[test_idx] = X_te_sc

        sel = SelectKBest(f_classif, k=k_features)
        X_tr_sel = sel.fit_transform(X_tr_sc, y_tr)
        X_te_sel = sel.transform(X_te_sc)
        mask = sel.get_support()

        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(X_tr_sel, y_tr)

        explainer = shap.LinearExplainer(clf, X_tr_sel, feature_perturbation="interventional")
        sv = explainer.shap_values(X_te_sel)
        if isinstance(sv, list):
            sv = sv[1]

        oof_shap[np.ix_(test_idx, mask)] = sv

    mean_abs_shap = np.abs(oof_shap).mean(axis=0)
    ranking: list[dict[str, Any]] = []
    for idx in np.argsort(mean_abs_shap)[::-1]:
        if mean_abs_shap[idx] <= 0:
            continue
        fname = X.columns[idx]
        nz = oof_shap[:, idx] != 0
        corr, _ = stats.spearmanr(oof_X_scaled[nz, idx], oof_shap[nz, idx])
        ranking.append({
            "rank": len(ranking) + 1,
            "feature": fname,
            "mean_abs_shap": float(mean_abs_shap[idx]),
            "direction_on_risk": "positive" if corr > 0 else "negative",
            "spearman_val_vs_shap": float(corr),
        })

    n_display = min(10, len(ranking))
    plt.figure(figsize=(7.2, 4.8))
    shap.summary_plot(
        oof_shap,
        oof_X_scaled,
        feature_names=list(X.columns),
        max_display=n_display,
        show=False,
        plot_type="dot",
        cmap=plt.get_cmap("cividis"),
    )
    plt.xlabel("SHAP value (impact on institutional non-persistence risk)", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_dir / "Figura5.png", dpi=300, bbox_inches="tight")
    plt.close()

    return ranking


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run institutional persistence ML and SHAP analysis.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to survey CSV file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Directory for outputs.")
    parser.add_argument("--k-features", type=int, default=5, help="Features selected per fold.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    X, y_risk, _, _, meta = load_and_engineer_features(args.data)
    gpa_stats, bivariate_results = run_statistical_tests(X, y_risk)
    ml_results, selection_stability = evaluate_models(
        X, y_risk, k_features=args.k_features, seed=args.seed
    )
    generate_gpa_figure(X, args.out_dir)
    shap_ranking = generate_oof_shap(
        X, y_risk, args.out_dir, k_features=args.k_features, seed=args.seed
    )

    summary = {
        "meta": meta,
        "gpa_stats": gpa_stats,
        "bivariate_top10": bivariate_results[:10],
        "ml_results": ml_results,
        "selection_stability_top10": selection_stability[:10],
        "shap_ranking": shap_ranking,
    }
    out_json = args.out_dir / "results_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary and figures to {args.out_dir}")


if __name__ == "__main__":
    main()
