"""Reproducible Q1 acoustic feature analysis and classifier pipeline.

The solver reads the raw Problem C CSV files through the repository data
contracts, writes all Q1 artifacts under ``outputs/q1``, and never modifies
``data/raw``.  It uses only numpy, scipy, scikit-learn and matplotlib.
"""
from __future__ import annotations

import csv
import math
import shutil
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from .io_utils import (
    propagation_matrix_to_long,
    raw_data_paths,
    read_acoustics,
    read_playbacks,
    read_csv_table,
)

SEED = 2026
CALL_TYPES = ("flat", "mod", "tv")
FEATURES = (
    "Duration",
    "F01",
    "F02",
    "Fpeak",
    "Q25",
    "Q50",
    "Q75",
    "PulseRate",
)


def _float(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "") else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float | int | str | None, digits: int = 4) -> str:
    if value is None or value == "":
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def _safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def _safe_std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if values.size > 1 else float("nan")


def _safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q)) if values.size else float("nan")


def _read_acoustics(root: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    table = read_acoustics(raw_data_paths(root).acoustics)
    y = np.array([str(row["CallType"]) for row in table.rows], dtype=str)
    X = np.array(
        [[_float(row[feature]) for feature in FEATURES] for row in table.rows],
        dtype=float,
    )
    raw_rows = [dict(row) for row in table.rows]
    return X, y, raw_rows


def descriptive_statistics(X: np.ndarray, y: np.ndarray, tables_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for label in CALL_TYPES:
        mask = y == label
        for index, feature in enumerate(FEATURES):
            values = X[mask, index]
            valid = values[np.isfinite(values)]
            rows.append(
                {
                    "call_type": label,
                    "feature": feature,
                    "n": int(valid.size),
                    "mean": _safe_mean(valid),
                    "std": _safe_std(valid),
                    "median": _safe_quantile(valid, 0.5),
                    "q25": _safe_quantile(valid, 0.25),
                    "q75": _safe_quantile(valid, 0.75),
                    "iqr": _safe_quantile(valid, 0.75) - _safe_quantile(valid, 0.25)
                    if valid.size
                    else float("nan"),
                    "missing_n": int(values.size - valid.size),
                    "missing_fraction": float((values.size - valid.size) / values.size),
                    "structural_missing": "yes" if valid.size == 0 else "no",
                }
            )
    _write_csv(
        tables_dir / "descriptive_statistics.csv",
        [
            "call_type",
            "feature",
            "n",
            "mean",
            "std",
            "median",
            "q25",
            "q75",
            "iqr",
            "missing_n",
            "missing_fraction",
            "structural_missing",
        ],
        rows,
    )
    return rows


def shapiro_tests(X: np.ndarray, y: np.ndarray, tables_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for label in CALL_TYPES:
        for index, feature in enumerate(FEATURES):
            values = X[y == label, index]
            values = values[np.isfinite(values)]
            if values.size >= 3:
                try:
                    result = stats.shapiro(values)
                    statistic, pvalue, reason = float(result.statistic), float(result.pvalue), ""
                except Exception as exc:  # scipy can reject constant/extreme samples
                    statistic, pvalue, reason = float("nan"), float("nan"), str(exc)
            else:
                statistic, pvalue, reason = float("nan"), float("nan"), "n<3"
            rows.append(
                {
                    "call_type": label,
                    "feature": feature,
                    "n": int(values.size),
                    "W": statistic,
                    "p_value": pvalue,
                    "reason": reason,
                    "reject_alpha_0_05": "yes" if math.isfinite(pvalue) and pvalue < 0.05 else "no",
                }
            )
    _write_csv(
        tables_dir / "shapiro_wilk.csv",
        ["call_type", "feature", "n", "W", "p_value", "reason", "reject_alpha_0_05"],
        rows,
    )
    return rows


def _dunn_pvalue(groups: list[np.ndarray]) -> float:
    """Dunn's pairwise normal approximation with tie correction."""
    values = np.concatenate(groups)
    ranks = rankdata(values, method="average")
    n_total = values.size
    tie_counts = Counter(values.tolist())
    tie_term = sum(count**3 - count for count in tie_counts.values())
    tie_correction = 1.0 - tie_term / (n_total**3 - n_total) if n_total > 1 else 1.0
    offsets = np.cumsum([0] + [group.size for group in groups])
    means = [float(np.mean(ranks[offsets[i] : offsets[i + 1]])) for i in range(len(groups))]
    i, j = 0, 1
    variance = (n_total * (n_total + 1) / 12.0) * tie_correction
    se = math.sqrt(variance * (1.0 / groups[i].size + 1.0 / groups[j].size))
    z = (means[i] - means[j]) / se if se > 0 else 0.0
    return float(2.0 * stats.norm.sf(abs(z)))


def nonparametric_tests(X: np.ndarray, y: np.ndarray, tables_dir: Path) -> tuple[list[dict], list[dict]]:
    kw_rows: list[dict] = []
    dunn_rows: list[dict] = []
    mw_rows: list[dict] = []
    for index, feature in enumerate(FEATURES):
        groups = [X[y == label, index] for label in CALL_TYPES]
        groups = [group[np.isfinite(group)] for group in groups]
        if all(group.size for group in groups):
            kw = stats.kruskal(*groups)
            h_value, p_value, reason = float(kw.statistic), float(kw.pvalue), ""
        else:
            h_value, p_value, reason = float("nan"), float("nan"), "empty_group"
        kw_rows.append({"feature": feature, "H": h_value, "p_value": p_value, "reason": reason})
        for a, b in combinations(range(len(CALL_TYPES)), 2):
            x, z = groups[a], groups[b]
            if x.size and z.size:
                p_raw = _dunn_pvalue([x, z])
                u = float(stats.mannwhitneyu(x, z, alternative="two-sided").statistic)
                mw_p = float(stats.mannwhitneyu(x, z, alternative="two-sided").pvalue)
                rbc = float(2.0 * u / (x.size * z.size) - 1.0)
                dunn_reason = mw_reason = ""
            else:
                p_raw = mw_p = rbc = float("nan")
                dunn_reason = mw_reason = "empty_group"
            dunn_rows.append(
                {
                    "feature": feature,
                    "group1": CALL_TYPES[a],
                    "group2": CALL_TYPES[b],
                    "p_raw": p_raw,
                    "p_bonferroni": min(p_raw * 3.0, 1.0) if math.isfinite(p_raw) else float("nan"),
                    "reason": dunn_reason,
                }
            )
            mw_rows.append(
                {
                    "feature": feature,
                    "group1": CALL_TYPES[a],
                    "group2": CALL_TYPES[b],
                    "U": u if math.isfinite(rbc) else float("nan"),
                    "p_raw": mw_p,
                    "p_bonferroni": min(mw_p * (len(FEATURES) * 3), 1.0) if math.isfinite(mw_p) else float("nan"),
                    "rank_biserial": rbc,
                    "reason": mw_reason,
                }
            )
    _write_csv(tables_dir / "kruskal_wallis.csv", ["feature", "H", "p_value", "reason"], kw_rows)
    _write_csv(
        tables_dir / "dunn_posthoc_bonferroni.csv",
        ["feature", "group1", "group2", "p_raw", "p_bonferroni", "reason"],
        dunn_rows,
    )
    _write_csv(
        tables_dir / "mann_whitney_rank_biserial.csv",
        ["feature", "group1", "group2", "U", "p_raw", "p_bonferroni", "rank_biserial", "reason"],
        mw_rows,
    )
    return kw_rows, mw_rows


def make_distribution_plot(X: np.ndarray, y: np.ndarray, out_dir: Path) -> None:
    plot_rows = [
        {"call_type": label, "feature": feature, "value": float(value)}
        for label in CALL_TYPES
        for index, feature in enumerate(FEATURES)
        for value in X[y == label, index]
        if math.isfinite(value)
    ]
    plot_data = out_dir / "plot_data"
    _write_csv(plot_data / "acoustic_distributions.csv", ["call_type", "feature", "value"], plot_rows)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for index, feature in enumerate(FEATURES):
        ax = axes.flat[index]
        vals = [X[y == label, index][np.isfinite(X[y == label, index])] for label in CALL_TYPES]
        ax.boxplot(vals, tick_labels=CALL_TYPES, showmeans=True)
        ax.set_title(feature)
        ax.grid(alpha=0.2)
    fig.suptitle("Q1 acoustic feature distributions")
    fig.savefig(out_dir / "figures" / "acoustic_distributions.png", dpi=180)
    plt.close(fig)


def pca_analysis(X: np.ndarray, y: np.ndarray, out_dir: Path) -> None:
    imputed = SimpleImputer(strategy="median").fit_transform(X)
    scaled = StandardScaler().fit_transform(imputed)
    model = PCA(n_components=2, random_state=SEED)
    coords = model.fit_transform(scaled)
    rows = [
        {"sample_id": i + 1, "call_type": str(y[i]), "PC1": float(coords[i, 0]), "PC2": float(coords[i, 1])}
        for i in range(coords.shape[0])
    ]
    _write_csv(out_dir / "tables" / "pca_scores.csv", ["sample_id", "call_type", "PC1", "PC2"], rows)
    _write_csv(out_dir / "plot_data" / "pca_scatter.csv", ["sample_id", "call_type", "PC1", "PC2"], rows)
    loadings = np.asarray(model.components_, dtype=float)
    _write_csv(
        out_dir / "tables" / "pca_loadings.csv",
        ["component", "feature", "loading"],
        [
            {"component": f"PC{axis}", "feature": feature, "loading": float(loadings[axis - 1, feature_index])}
            for axis in (1, 2)
            for feature_index, feature in enumerate(FEATURES)
        ],
    )
    explained = np.asarray(model.explained_variance_ratio_, dtype=float)
    cumulative = np.cumsum(explained)
    _write_csv(
        out_dir / "tables" / "pca_explained_variance.csv",
        ["component", "explained_variance_ratio", "cumulative_variance_ratio"],
        [
            {"component": f"PC{axis}", "explained_variance_ratio": float(explained[axis - 1]), "cumulative_variance_ratio": float(cumulative[axis - 1])}
            for axis in (1, 2)
        ],
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    for label in CALL_TYPES:
        group = coords[y == label]
        ax.scatter(group[:, 0], group[:, 1], label=label, alpha=0.8, edgecolor="white", linewidth=0.3)
    ax.set(xlabel="PC1", ylabel="PC2", title="PCA of acoustic features")
    ax.legend(title="Call type")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "pca_scatter.png", dpi=180)
    plt.close(fig)


def _model_pipeline(name: str):
    if name == "random_forest":
        model = RandomForestClassifier(n_estimators=400, random_state=SEED, class_weight="balanced", n_jobs=1)
        scale = "passthrough"
    elif name == "svm":
        # A linear SVM exposes coefficients for the requested feature ranking.
        # Probability calibration is retained for fold-level multiclass ROC-AUC.
        model = SVC(kernel="linear", C=1.0, probability=True, random_state=SEED, class_weight="balanced")
        scale = StandardScaler()
    else:
        model = LinearDiscriminantAnalysis()
        scale = StandardScaler()
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scale), ("model", model)])


def classifier_analysis(X: np.ndarray, y: np.ndarray, out_dir: Path) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model_names = ("random_forest", "svm", "lda")
    metric_rows: list[dict] = []
    ranking_rows: list[dict] = []
    matrices: dict[str, np.ndarray] = {}
    classes = np.array(CALL_TYPES)
    for model_name in model_names:
        matrix_total = np.zeros((len(classes), len(classes)), dtype=int)
        importances: list[np.ndarray] = []
        for fold, (train, test) in enumerate(splitter.split(X, y), start=1):
            pipeline = _model_pipeline(model_name)
            pipeline.fit(X[train], y[train])
            pred = pipeline.predict(X[test])
            matrix_total += confusion_matrix(y[test], pred, labels=CALL_TYPES)
            f1 = float(f1_score(y[test], pred, labels=CALL_TYPES, average="macro"))
            bal = float(balanced_accuracy_score(y[test], pred))
            auc_reason = ""
            try:
                score = pipeline.predict_proba(X[test])
                auc = float(roc_auc_score(y[test], score, labels=CALL_TYPES, multi_class="ovr"))
            except Exception as exc:
                auc = float("nan")
                auc_reason = f"multiclass ROC-AUC unavailable: {exc}"
            metric_rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "macro_f1": f1,
                    "balanced_accuracy": bal,
                    "multiclass_roc_auc_ovr": auc,
                    "roc_auc_reason": auc_reason,
                }
            )
            fitted = pipeline.named_steps["model"]
            if model_name == "random_forest":
                importances.append(np.asarray(fitted.feature_importances_, dtype=float))
            else:
                importances.append(np.mean(np.abs(np.asarray(fitted.coef_, dtype=float)), axis=0))
        matrices[model_name] = matrix_total
        importance_arr = np.vstack(importances)
        means = np.mean(importance_arr, axis=0)
        stds = np.std(importance_arr, axis=0, ddof=1)
        order = np.argsort(-means)
        for rank, index in enumerate(order, start=1):
            ranking_rows.append(
                {
                    "model": model_name,
                    "feature": FEATURES[index],
                    "mean_abs_importance_or_coef": float(means[index]),
                    "std_across_folds": float(stds[index]),
                    "rank": rank,
                }
            )
    _write_csv(
        out_dir / "tables" / "classifier_fold_metrics.csv",
        ["model", "fold", "macro_f1", "balanced_accuracy", "multiclass_roc_auc_ovr", "roc_auc_reason"],
        metric_rows,
    )
    summary_rows: list[dict] = []
    for model_name in model_names:
        subset = [row for row in metric_rows if row["model"] == model_name]
        for metric in ("macro_f1", "balanced_accuracy", "multiclass_roc_auc_ovr"):
            values = np.array([float(row[metric]) for row in subset if math.isfinite(float(row[metric]))], dtype=float)
            summary_rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": _safe_mean(values),
                    "std": _safe_std(values),
                    "n_folds": int(values.size),
                }
            )
    _write_csv(out_dir / "tables" / "classifier_summary.csv", ["model", "metric", "mean", "std", "n_folds"], summary_rows)
    _write_csv(
        out_dir / "tables" / "feature_ranking.csv",
        ["model", "feature", "mean_abs_importance_or_coef", "std_across_folds", "rank"],
        ranking_rows,
    )
    matrix_rows = []
    for model_name, matrix in matrices.items():
        for i, actual in enumerate(CALL_TYPES):
            for j, predicted in enumerate(CALL_TYPES):
                matrix_rows.append({"model": model_name, "actual": actual, "predicted": predicted, "count": int(matrix[i, j])})
    _write_csv(out_dir / "tables" / "confusion_matrix.csv", ["model", "actual", "predicted", "count"], matrix_rows)
    _write_csv(out_dir / "plot_data" / "model_metrics.csv", ["model", "metric", "mean", "std", "n_folds"], summary_rows)
    _write_csv(out_dir / "plot_data" / "feature_ranking.csv", ["model", "feature", "mean_abs_importance_or_coef", "std_across_folds", "rank"], ranking_rows)
    _write_csv(out_dir / "plot_data" / "confusion_matrix.csv", ["model", "actual", "predicted", "count"], matrix_rows)

    fig, ax = plt.subplots(figsize=(9, 6))
    metric_labels = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy", "multiclass_roc_auc_ovr": "ROC-AUC (OvR)"}
    for model_name in model_names:
        subset = [row for row in summary_rows if row["model"] == model_name]
        xs = np.arange(len(subset))
        ax.errorbar(xs, [row["mean"] for row in subset], yerr=[row["std"] for row in subset], marker="o", capsize=3, label=model_name)
    ax.set_xticks(np.arange(3), [metric_labels[metric] for metric in ("macro_f1", "balanced_accuracy", "multiclass_roc_auc_ovr")], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("5-fold stratified classifier comparison")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "model_metrics.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, model_name in zip(axes, model_names):
        matrix = matrices[model_name]
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xticks(range(3), CALL_TYPES)
        ax.set_yticks(range(3), CALL_TYPES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=axes, shrink=0.8, label="count")
    fig.savefig(out_dir / "figures" / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    for ax, model_name in zip(axes, model_names):
        rows = [row for row in ranking_rows if row["model"] == model_name]
        rows = sorted(rows, key=lambda row: int(row["rank"]))
        ax.barh([row["feature"] for row in rows[::-1]], [row["mean_abs_importance_or_coef"] for row in rows[::-1]], color="#4776a8")
        ax.set_title(model_name)
        ax.set_xlabel("Mean absolute importance/coefficient")
    fig.suptitle("Feature ranking across folds")
    fig.savefig(out_dir / "figures" / "feature_ranking.png", dpi=180)
    plt.close(fig)
    return metric_rows, ranking_rows, matrices


def ablation_analysis(X: np.ndarray, y: np.ndarray, out_dir: Path) -> tuple[list[dict], list[dict]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y))
    drop_features = ("F02", "PulseRate")
    feature_sets = {
        "all_8_features": FEATURES,
        "no_F02_PulseRate": tuple(feature for feature in FEATURES if feature not in drop_features),
    }
    fold_assignment: dict[int, int] = {}
    for fold, (_, test) in enumerate(splits, start=1):
        for sample_index in test:
            fold_assignment[int(sample_index)] = fold
    _write_csv(
        out_dir / "tables" / "sample_fold_assignment.csv",
        ["sample_id", "call_type", "fold"],
        [
            {"sample_id": i + 1, "call_type": str(y[i]), "fold": fold_assignment[int(i)]}
            for i in range(X.shape[0])
        ],
    )
    fold_rows: list[dict] = []
    for set_name, features in feature_sets.items():
        columns = [FEATURES.index(feature) for feature in features]
        X_sub = X[:, columns]
        for fold, (train, test) in enumerate(splits, start=1):
            pipeline = _model_pipeline("random_forest")
            pipeline.fit(X_sub[train], y[train])
            pred = pipeline.predict(X_sub[test])
            f1 = float(f1_score(y[test], pred, labels=CALL_TYPES, average="macro"))
            bal = float(balanced_accuracy_score(y[test], pred))
            auc_reason = ""
            try:
                proba = pipeline.predict_proba(X_sub[test])
                auc = float(roc_auc_score(y[test], proba, labels=CALL_TYPES, multi_class="ovr"))
            except Exception as exc:
                auc = float("nan")
                auc_reason = f"multiclass ROC-AUC unavailable: {exc}"
            fold_rows.append(
                {
                    "feature_set": set_name,
                    "n_features": int(X_sub.shape[1]),
                    "fold": fold,
                    "macro_f1": f1,
                    "balanced_accuracy": bal,
                    "multiclass_roc_auc_ovr": auc,
                    "roc_auc_reason": auc_reason,
                }
            )
    _write_csv(
        out_dir / "tables" / "ablation_fold_metrics.csv",
        ["feature_set", "n_features", "fold", "macro_f1", "balanced_accuracy", "multiclass_roc_auc_ovr", "roc_auc_reason"],
        fold_rows,
    )
    summary_rows: list[dict] = []
    for set_name in feature_sets:
        subset = [row for row in fold_rows if row["feature_set"] == set_name]
        for metric in ("macro_f1", "balanced_accuracy", "multiclass_roc_auc_ovr"):
            values = np.array([float(row[metric]) for row in subset if math.isfinite(float(row[metric]))], dtype=float)
            summary_rows.append(
                {
                    "feature_set": set_name,
                    "metric": metric,
                    "mean": _safe_mean(values),
                    "std": _safe_std(values),
                    "n_folds": int(values.size),
                }
            )
    _write_csv(
        out_dir / "tables" / "ablation_summary.csv",
        ["feature_set", "metric", "mean", "std", "n_folds"],
        summary_rows,
    )
    _write_csv(
        out_dir / "plot_data" / "ablation_metrics.csv",
        ["feature_set", "metric", "mean", "std", "n_folds"],
        summary_rows,
    )
    return fold_rows, summary_rows


def propagation_summary(root: Path, out_dir: Path) -> tuple[list[dict], list[dict]]:
    paths = raw_data_paths(root)
    all_rows: list[dict] = []
    for (call_type, metric), path in paths.propagation_files.items():
        table = read_csv_table(path)
        records = propagation_matrix_to_long(table, call_type=call_type, metric=metric)
        for record in records:
            if record.correlation is not None:
                all_rows.append({"call_type": call_type, "metric": metric, "distance_m": record.distance_m, "replicate": record.replicate, "correlation": record.correlation})
    summary_rows = []
    for call_type in CALL_TYPES:
        for metric in ("spectrogram", "amplitude_spectrum", "amplitude_envelope"):
            subset = [row for row in all_rows if row["call_type"] == call_type and row["metric"] == metric]
            distances = sorted({row["distance_m"] for row in subset})
            by_distance = {distance: np.array([row["correlation"] for row in subset if row["distance_m"] == distance], dtype=float) for distance in distances}
            nearest = by_distance[distances[0]]
            farthest = by_distance[distances[-1]]
            all_values = np.array([row["correlation"] for row in subset], dtype=float)
            summary_rows.append({"call_type": call_type, "metric": metric, "n": int(all_values.size), "distance_min_m": distances[0], "distance_max_m": distances[-1], "mean_corr_min_distance": _safe_mean(nearest), "mean_corr_max_distance": _safe_mean(farthest), "mean_corr_all": _safe_mean(all_values), "sd_corr_all": _safe_std(all_values), "delta_max_minus_min": _safe_mean(farthest) - _safe_mean(nearest)})
    _write_csv(out_dir / "tables" / "propagation_summary.csv", list(summary_rows[0]), summary_rows)
    _write_csv(out_dir / "plot_data" / "propagation_correlations.csv", ["call_type", "metric", "distance_m", "replicate", "correlation"], all_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, constrained_layout=True)
    for ax, call_type in zip(axes, CALL_TYPES):
        for metric in ("spectrogram", "amplitude_spectrum", "amplitude_envelope"):
            subset = [row for row in all_rows if row["call_type"] == call_type and row["metric"] == metric]
            distances = sorted({row["distance_m"] for row in subset})
            means = [_safe_mean(np.array([row["correlation"] for row in subset if row["distance_m"] == d])) for d in distances]
            ax.plot(distances, means, marker="o", label=metric)
        ax.set_xscale("log", base=2)
        ax.set_title(call_type)
        ax.set_xlabel("Distance (m)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Mean correlation")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Propagation-correlation summary from Data03–11")
    fig.savefig(out_dir / "figures" / "propagation_correlations.png", dpi=180)
    plt.close(fig)
    return summary_rows, all_rows


def playback_summary(root: Path, out_dir: Path) -> list[dict]:
    table = read_playbacks(raw_data_paths(root).playbacks)
    rows = []
    for row in table.rows:
        entry = {field: row[field] for field in ("Type", "CallType", "Context", "Distance", "Npenguins", "ResponseYesNo", "HeadsUpYesNo", "ApproachYesNo", "VocalYesNo", "HeadsUpLatency", "ApproachLatency", "VocalLatency")}
        rows.append(entry)
    summary_rows = []
    for playback_type in ("call", "control"):
        subset = [row for row in rows if row["Type"] == playback_type]
        calls = sorted({row["CallType"] for row in subset})
        for call_type in calls:
            group = [row for row in subset if row["CallType"] == call_type]
            def rate(field: str) -> float:
                values = np.array([_float(row[field]) for row in group], dtype=float)
                return _safe_mean(values)
            def median_latency(field: str) -> float:
                values = np.array([_float(row[field]) for row in group], dtype=float)
                values = values[np.isfinite(values) & (values > 0)]
                return _safe_quantile(values, 0.5)
            summary_rows.append({"type": playback_type, "call_type": call_type, "n": len(group), "response_rate": rate("ResponseYesNo"), "heads_up_rate": rate("HeadsUpYesNo"), "approach_rate": rate("ApproachYesNo"), "vocal_rate": rate("VocalYesNo"), "median_heads_up_latency": median_latency("HeadsUpLatency"), "median_approach_latency": median_latency("ApproachLatency"), "median_vocal_latency": median_latency("VocalLatency")})
    fields = list(summary_rows[0])
    _write_csv(out_dir / "tables" / "playback_response_summary.csv", fields, summary_rows)
    _write_csv(out_dir / "plot_data" / "playback_response_rates.csv", ["type", "call_type", "n", "response_rate", "heads_up_rate", "approach_rate", "vocal_rate"], [{k: row[k] for k in ("type", "call_type", "n", "response_rate", "heads_up_rate", "approach_rate", "vocal_rate")} for row in summary_rows])
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{row['type']}:{row['call_type']}" for row in summary_rows]
    x = np.arange(len(labels))
    width = 0.2
    for offset, metric in enumerate(("response_rate", "heads_up_rate", "approach_rate", "vocal_rate")):
        ax.bar(x + (offset - 1.5) * width, [row[metric] for row in summary_rows], width, label=metric.replace("_", " "))
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Natural-call and control playback response rates")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "playback_response_rates.png", dpi=180)
    plt.close(fig)
    return summary_rows


def write_inventory(root: Path, X: np.ndarray, y: np.ndarray, out_dir: Path, propagation_rows: list[dict], playback_rows: list[dict]) -> None:
    class_counts = {str(key): int(value) for key, value in Counter(y).items()}
    rows = [
        {"dataset": "Data01 acoustic calls", "n_rows": int(X.shape[0]), "n_columns": int(X.shape[1] + 3), "detail": f"classes={class_counts}"},
        {"dataset": "Data02 playback", "n_rows": int(sum(int(row["n"]) for row in playback_rows)), "n_columns": 38, "detail": f"summary_rows={len(playback_rows)}"},
        {"dataset": "Data03-11 propagation", "n_rows": len(propagation_rows), "n_columns": 5, "detail": "9 call-type/metric matrices in long form"},
    ]
    _write_csv(out_dir / "tables" / "data_inventory.csv", ["dataset", "n_rows", "n_columns", "detail"], rows)


def write_delivery(out_dir: Path, X: np.ndarray, y: np.ndarray, stats_rows: list[dict], kw_rows: list[dict], metric_rows: list[dict], ranking_rows: list[dict], propagation_rows: list[dict], playback_rows: list[dict], ablation_summary_rows: list[dict]) -> None:
    summary = defaultdict(dict)
    for row in metric_rows:
        summary[row["model"]].setdefault("macro_f1", []).append(row["macro_f1"])
        summary[row["model"]].setdefault("balanced_accuracy", []).append(row["balanced_accuracy"])
        if math.isfinite(float(row["multiclass_roc_auc_ovr"])):
            summary[row["model"]].setdefault("roc_auc", []).append(row["multiclass_roc_auc_ovr"])
    model_scores = {model: float(np.mean(values["macro_f1"])) for model, values in summary.items()}
    best_model = max(model_scores, key=model_scores.get)
    best_f1 = model_scores[best_model]
    ablation_f1 = {row["feature_set"]: float(row["mean"]) for row in ablation_summary_rows if row["metric"] == "macro_f1"}
    ablation_f1_all = ablation_f1.get("all_8_features", float("nan"))
    ablation_f1_drop = ablation_f1.get("no_F02_PulseRate", float("nan"))
    ablation_delta = ablation_f1_drop - ablation_f1_all
    class_counts = Counter(y)
    top_features = [row["feature"] for row in ranking_rows if row["model"] == best_model and int(row["rank"]) <= 3]
    p_values = [float(row["p_value"]) for row in kw_rows if math.isfinite(float(row["p_value"]))]
    flat_f02 = next(row for row in stats_rows if row["call_type"] == "flat" and row["feature"] == "F02")
    natural = [row for row in playback_rows if row["type"] == "call"]
    control = [row for row in playback_rows if row["type"] == "control"]
    natural_n = sum(int(row["n"]) for row in natural)
    control_n = sum(int(row["n"]) for row in control)
    natural_response = sum(float(row["response_rate"]) * int(row["n"]) for row in natural) / natural_n if natural_n else float("nan")
    control_response = sum(float(row["response_rate"]) * int(row["n"]) for row in control) / control_n if control_n else float("nan")
    lines = [
        "# Q1 交付单：声学特征剖析与分类器构建",
        "",
        "## 核心数值结论",
        "",
        f"- **声学样本**：Data01 共 {X.shape[0]} 条，类别计数为 `{ {str(key): int(value) for key, value in class_counts.items()} }`，纳入 {X.shape[1]} 个指标。",
        f"- **结构性缺失**：F02 在 flat（缺失 n=44）与 mod（缺失 n=40）两组全缺，tv 有效 n=24；PulseRate 在 flat 全缺（n=44），mod/tv 分别缺失 6/4 条。脚本在每个训练折内用中位数填补，未将缺失值写回 raw。",
        f"- **非参数证据**：Kruskal–Wallis 对 8 个指标逐项检验，最小 p 值为 {_fmt(min(p_values), 6)}；Dunn 采用三组内 Bonferroni 校正，Mann–Whitney 采用全局 24 次比较 Bonferroni 校正并报告 rank-biserial。",
        f"- **分类器**：5-fold Stratified K-Fold 中 {best_model} 的平均 Macro-F1={best_f1:.3f}，其前三个特征为 {', '.join(top_features)}。",
        f"- **公平消融（相同折）**：RF 全 8 特征平均 Macro-F1={ablation_f1_all:.3f}，同时去除 F02 与 PulseRate 后为 {ablation_f1_drop:.3f}，变化 {ablation_delta:+.3f}；两方案共用同一 `StratifiedKFold(5, shuffle, seed=2026)` 划分，逐样本折号见 `tables/sample_fold_assignment.csv`，逐折指标见 `tables/ablation_fold_metrics.csv`。",
        f"- **回放承上启下**：自然 call 的总体 ResponseYesNo 率为 {natural_response:.3f}（n={natural_n}），control 为 {control_response:.3f}（n={control_n}），仅作 Q1 证据摘要。",
        "",
        "## 最终模型与统计口径",
        "",
        "分类器比较的输入为 8 个声学特征，标签为 CallType。每个训练折先由 `SimpleImputer(strategy='median')` 估计中位数，再拟合模型。随机森林使用 400 棵树，SVM 使用线性核并报告系数排序，LDA 使用标准线性判别函数。",
        "",
        r"PCA 使用全体样本的中位数填补和标准化作描述性投影，​\(z_{ij}=(x_{ij}-\bar{x}_j)/s_j\)，再取前两个主成分。",
        "",
        "Kruskal–Wallis 使用秩和统计量，Dunn 两两比较使用秩均值的正态近似并做 Bonferroni 校正。Mann–Whitney 的效应量定义为 `rank_biserial = 2U/(n1*n2)-1`，正值表示 group1 的秩整体较高。",
        "",
        "## 文件索引与作图指南",
        "",
        "| 文件 | 字段含义 | 推荐图表 |",
        "| --- | --- | --- |",
        "| `tables/descriptive_statistics.csv` | 类别×特征的 n、均值、标准差、中位数、四分位数、IQR 和缺失计数 | 统计表/箱线图 |",
        "| `tables/shapiro_wilk.csv` | Shapiro–Wilk W 与 p 值 | 正态性汇总 |",
        "| `tables/kruskal_wallis.csv` | 特征的 H 与 p 值 | 多组检验表 |",
        "| `tables/dunn_posthoc_bonferroni.csv` | 类别对、原始和校正 p 值 | 两两比较表 |",
        "| `tables/mann_whitney_rank_biserial.csv` | U、校正 p 值、rank-biserial | 效应量表 |",
        "| `tables/classifier_summary.csv` | 模型×指标的 5 折均值和标准差 | 分组误差棒 |",
        "| `tables/ablation_fold_metrics.csv` | RF 全8特征 vs 去除F02/PulseRate 的逐折 Macro-F1/balanced-accuracy/ROC-AUC | 分组误差棒 |",
        "| `tables/ablation_summary.csv` | 两特征集的 5 折均值与标准差 | 对比表 |",
        "| `tables/sample_fold_assignment.csv` | 逐样本验证折号(1–5)与类别 | 折号分布 |",
        "| `tables/confusion_matrix.csv` | 实际类别×预测类别计数 | 混淆矩阵热图 |",
        "| `tables/feature_ranking.csv` | 各模型跨折特征重要性/系数排序 | 横向条形图 |",
        "| `tables/pca_scores.csv` | 样本 PC1、PC2 坐标 | PCA 二维散点 |",
        "| `tables/pca_loadings.csv` | PC1、PC2 各特征载荷（主成分系数） | 载荷条形图/双标图 |",
        "| `tables/pca_explained_variance.csv` | PC1、PC2 解释方差比例与累计比例 | 方差比例表 |",
        "| `tables/propagation_summary.csv` | Data03–11 各类型/指标传播相关性摘要 | 距离-相关性折线 |",
        "| `tables/playback_response_summary.csv` | Data02 自然 call/control 的反应率和延迟中位数 | 分组柱图 |",
        "| `plot_data/*.csv` | 每张图的完整坐标数据 | Origin/Python 重绘 |",
        "",
        "## 局部异常与敏感性规律",
        "",
        "- F02 与 PulseRate 在部分类别存在结构性缺失，描述统计中的 `missing_n` 与 `structural_missing` 记录了这一点。",
        "- 传播相关性数据在距离列上保留全部原始重复，图中使用每个距离的均值，便于观察三种指标的远距离下降。",
        "- 分类器指标来自 5 个折次，`std` 可直接用于误差棒。ROC-AUC 若某折无法稳定估计，`classifier_fold_metrics.csv` 的 `roc_auc_reason` 保存原因。",
        "",
        "## 缺失模式混淆风险",
        "",
        "- **F02 与类别完全混淆**：F02 在 flat（n=44，缺失 100%）与 mod（n=40，缺失 100%）整组缺失，仅 tv（n=24）有观测。因此“F02 是否有值”与 CallType 完全共线：有 F02 ⟺ tv，无 F02 ⟺ flat/mod。",
        "- **PulseRate 近似混淆**：PulseRate 在 flat（n=44，缺失 100%）整组缺失，mod/tv 分别缺失 6/4 条，缺失模式与类别强相关。",
        "- **折内中位数填补的后果**：训练折内 F02 仅 tv 样本携带数值，flat/mod 被填补为该折 tv 的 F02 中位数这一常数，使 F02 退化为“tv vs 常数”的二值信号，可轻易分离 tv 与 {flat, mod}。该分离反映测量协议（flat/mod 未测 F02）而非真实声学差异。",
        "- **消融边界**：全 8 特征模型里 F02/PulseRate 的贡献被类别条件缺失污染，不能据此断言二者具有物理可分性；同时去除 F02 与 PulseRate 是联合消融，只给出“无这两个特征”的下界，无法区分二者各自贡献。特征重要性排序中 F02/PulseRate 的高排名须按此混淆风险解读。",
        "",
        "### 边界条件与局限性",
        "",
        "本交付不把传播衰减曲线或回放响应模型升级为问题 2/3 的正式模型。PCA 的全样本填补只用于可视化，分类器评估严格在训练折内估计填补参数。传播和回放摘要未控制实验情境、距离或群体规模，不能替代后续因果或延迟模型。",
    ]
    (out_dir / "DELIVERY_q1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = raw_data_paths().project_root
    out_dir = root / "outputs" / "q1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for dirname in ("tables", "plot_data", "figures"):
        directory = out_dir / dirname
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
    X, y, _ = _read_acoustics(root)
    tables_dir = out_dir / "tables"
    stats_rows = descriptive_statistics(X, y, tables_dir)
    shapiro_tests(X, y, tables_dir)
    kw_rows, _ = nonparametric_tests(X, y, tables_dir)
    make_distribution_plot(X, y, out_dir)
    pca_analysis(X, y, out_dir)
    metric_rows, ranking_rows, _ = classifier_analysis(X, y, out_dir)
    _, ablation_summary_rows = ablation_analysis(X, y, out_dir)
    propagation_rows, propagation_long = propagation_summary(root, out_dir)
    playback_rows = playback_summary(root, out_dir)
    write_inventory(root, X, y, out_dir, propagation_long, playback_rows)
    write_delivery(out_dir, X, y, stats_rows, kw_rows, metric_rows, ranking_rows, propagation_rows, playback_rows, ablation_summary_rows)
    print(f"Q1 complete: n_acoustics={X.shape[0]}, n_features={X.shape[1]}, outputs={out_dir}")


if __name__ == "__main__":
    main()
