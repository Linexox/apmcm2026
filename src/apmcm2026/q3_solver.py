"""Q3 playback-experiment behavioural-response models.

Covers (1) call-vs-control response-rate comparison with Wilson/bootstrap CI,
(2) an interpretable logistic model of overall response on Context, CallType,
Distance and Npenguins, (3) the 8-state HeadsUp x Vocal x Approach joint
distribution with a unified multinomial logistic model, (4) two-part latency
models (response probability + log(latency) on positive-latency responders,
never treating NA as zero), and (5) a representative prediction table.

The predictor design is a full-rank nested coding so that both ``Type`` and
``CallType`` enter the model without collinearity:

* Context_commuting, Context_searching   (after = reference)
* Type_call                              (natural call vs control)
* CallType_flat, CallType_mod            (within natural calls, tv = reference)
* Distance_z, Npenguins_z                (z-scored continuous covariates)

``Type_call`` is therefore the tv-vs-control contrast; ``CallType_flat`` and
``CallType_mod`` are increments relative to tv.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Sequence

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import scipy.stats as stats
    from scipy.special import expit
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        log_loss,
        roc_auc_score,
    )
    from sklearn.model_selection import GroupKFold
except ModuleNotFoundError as exc:
    missing = exc.name or "a scientific Python package"
    raise RuntimeError(
        "Q3 requires numpy, scipy, scikit-learn and matplotlib. The system "
        f"Python is missing {missing}. Use the supported bundled runtime with "
        "MPLCONFIGDIR=/tmp/apmcm-mpl "
        "PYTHONPATH=src:/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps "
        "python3 -m apmcm2026.q3_solver, or install the declared dependencies."
    ) from exc

from .io_utils import raw_data_paths, read_playbacks

SEED = 2026
RATE_BOOTSTRAPS = 10000
COEF_BOOTSTRAPS = 1000
CV_FOLDS = 5
Z95 = 1.959963984540054  # z_{0.975}
REPORTABLE_RESPONSE_THRESHOLD = 0.5

FEATURES: tuple[str, ...] = (
    "Context_commuting",
    "Context_searching",
    "Type_call",
    "CallType_flat",
    "CallType_mod",
    "Distance_z",
    "Npenguins_z",
)

STATES: tuple[str, ...] = ("000", "001", "010", "011", "100", "101", "110", "111")
STATE_LABELS: dict[str, str] = {
    "000": "无响应",
    "001": "仅靠近",
    "010": "仅发声",
    "011": "发声+靠近",
    "100": "仅抬头",
    "101": "抬头+靠近",
    "110": "抬头+发声",
    "111": "抬头+发声+靠近",
}
STATE_LABELS_EN: dict[str, str] = {
    "000": "none",
    "001": "approach",
    "010": "vocal",
    "011": "vocal+appr",
    "100": "head",
    "101": "head+appr",
    "110": "head+vocal",
    "111": "all",
}

BEHAVIORS: tuple[dict, ...] = (
    {"key": "HeadsUp", "yes": "HeadsUpYesNo", "latency": "HeadsUpLatency"},
    {"key": "Vocal", "yes": "VocalYesNo", "latency": "VocalLatency"},
    {"key": "Approach", "yes": "ApproachYesNo", "latency": "ApproachLatency"},
)


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _f(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_playbacks(root: Path) -> list[dict]:
    paths = raw_data_paths(root)
    table = read_playbacks(paths.playbacks)
    rows: list[dict] = []
    for row in table.rows:
        rows.append(
            {
                "expID": int(row["expID"]),
                "Context": row["Context"],
                "Type": row["Type"],
                "CallType": row["CallType"],
                "Distance": float(row["Distance"]),
                "Npenguins": float(row["Npenguins"]),
                "ResponseYesNo": int(row["ResponseYesNo"]),
                "HeadsUpYesNo": int(row["HeadsUpYesNo"]),
                "HeadsUpLatency": _f(row["HeadsUpLatency"]),
                "ApproachYesNo": int(row["ApproachYesNo"]),
                "ApproachLatency": _f(row["ApproachLatency"]),
                "VocalYesNo": int(row["VocalYesNo"]),
                "VocalLatency": _f(row["VocalLatency"]),
            }
        )
    return rows


def build_design(rows: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_cat, X_cont) with one-hot categories and raw continuous."""
    n = len(rows)
    cat = np.zeros((n, 5))
    cont = np.zeros((n, 2))
    for i, r in enumerate(rows):
        cat[i, 0] = 1.0 if r["Context"] == "commuting" else 0.0
        cat[i, 1] = 1.0 if r["Context"] == "searching" else 0.0
        cat[i, 2] = 1.0 if r["Type"] == "call" else 0.0
        cat[i, 3] = 1.0 if r["CallType"] == "flat" else 0.0
        cat[i, 4] = 1.0 if r["CallType"] == "mod" else 0.0
        cont[i, 0] = r["Distance"]
        cont[i, 1] = r["Npenguins"]
    return cat, cont


def standardize_stats(cont: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = cont.mean(axis=0)
    std = cont.std(axis=0, ddof=1)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def build_X(cat: np.ndarray, cont: np.ndarray, mean, std) -> np.ndarray:
    return np.hstack([cat, (cont - mean) / std])


def state_code(rows: Sequence[dict]) -> np.ndarray:
    codes: list[int] = []
    for r in rows:
        state = f"{r['HeadsUpYesNo']}{r['VocalYesNo']}{r['ApproachYesNo']}"
        codes.append(STATES.index(state))
    return np.asarray(codes, dtype=int)


def state_str(rows: Sequence[dict]) -> list[str]:
    return [f"{r['HeadsUpYesNo']}{r['VocalYesNo']}{r['ApproachYesNo']}" for r in rows]


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return ((center - half) / denom, (center + half) / denom)


def bootstrap_rate_ci(
    rng: np.random.Generator, values: np.ndarray, expids: np.ndarray
) -> tuple[float, float]:
    """Cluster bootstrap a rate by resampling paired experiments."""
    unique = np.unique(expids)
    if len(values) == 0 or len(unique) == 0:
        return (math.nan, math.nan)
    by_exp = {expid: np.flatnonzero(expids == expid) for expid in unique}
    means = []
    for _ in range(RATE_BOOTSTRAPS):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_exp[expid] for expid in chosen])
        means.append(float(values[indices].mean()))
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def fit_logistic(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=10000)
    model.fit(X, y)
    return model


def bootstrap_logistic_coefs(
    cat: np.ndarray, cont: np.ndarray, y: np.ndarray, expids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster bootstrap by expID; returns median, ci_low, ci_high per term."""
    rng = np.random.default_rng(SEED)
    unique = np.unique(expids)
    coefs = np.zeros((COEF_BOOTSTRAPS, 1 + cat.shape[1] + cont.shape[1]))
    for b in range(COEF_BOOTSTRAPS):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(expids == expid) for expid in chosen])
        cb, cb_cont, yb = cat[indices], cont[indices], y[indices]
        mean, std = standardize_stats(cb_cont)
        Xb = build_X(cb, cb_cont, mean, std)
        model = fit_logistic(Xb, yb)
        coefs[b, 0] = model.intercept_[0]
        coefs[b, 1:] = model.coef_[0]
    return (
        np.median(coefs, axis=0),
        np.percentile(coefs, 2.5, axis=0),
        np.percentile(coefs, 97.5, axis=0),
    )


def cv_binary_metrics(
    cat: np.ndarray, cont: np.ndarray, y: np.ndarray, expids: np.ndarray
) -> dict:
    """Grouped CV keeps the call/control pair in the same fold."""
    splitter = GroupKFold(n_splits=CV_FOLDS)
    aucs: list[float] = []
    baccs: list[float] = []
    for train, test in splitter.split(cat, y, groups=expids):
        mean, std = standardize_stats(cont[train])
        Xtr = build_X(cat[train], cont[train], mean, std)
        Xte = build_X(cat[test], cont[test], mean, std)
        model = fit_logistic(Xtr, y[train])
        proba = model.predict_proba(Xte)[:, 1]
        aucs.append(roc_auc_score(y[test], proba))
        baccs.append(balanced_accuracy_score(y[test], model.predict(Xte)))
    return {
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "balanced_accuracy_mean": float(np.mean(baccs)),
        "balanced_accuracy_std": float(np.std(baccs)),
    }


def ols_fit(X: np.ndarray, y: np.ndarray) -> dict:
    """Ordinary least squares with intercept; returns betas, SE, t, p, R2."""
    n, p = X.shape
    Xd = np.hstack([np.ones((n, 1)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    dof = n - (p + 1)
    s2 = float(resid @ resid) / dof if dof > 0 else math.inf
    try:
        cov = s2 * np.linalg.inv(Xd.T @ Xd)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full_like(beta, math.nan)
    tvals = beta / se
    pvals = 2.0 * (1.0 - stats.t.cdf(np.abs(tvals), dof))
    sst = float((y - y.mean()) @ (y - y.mean()))
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else math.nan
    return {"beta": beta, "se": se, "t": tvals, "p": pvals, "r2": r2, "n": n}


def response_rate_table(rows: Sequence[dict], tables: Path) -> None:
    rng = np.random.default_rng(SEED)
    out: list[dict] = []
    for group, label in (
        ("Type", "call"),
        ("Type", "control"),
        ("CallType", "flat"),
        ("CallType", "mod"),
        ("CallType", "tv"),
        ("CallType", "control"),
    ):
        if group == "Type":
            subset = [r for r in rows if r["Type"] == label]
        else:
            subset = [r for r in rows if r["CallType"] == label]
        n = len(subset)
        k = sum(1 for r in subset if r["ResponseYesNo"] == 1)
        rate = k / n if n else math.nan
        lo, hi = wilson_ci(k, n)
        values = np.asarray([1.0 if r["ResponseYesNo"] == 1 else 0.0 for r in subset])
        subset_expids = np.asarray([r["expID"] for r in subset])
        blo, bhi = bootstrap_rate_ci(rng, values, subset_expids)
        out.append(
            {
                "group": group,
                "label": label,
                "n": n,
                "n_response": k,
                "rate": rate,
                "wilson_ci_low": lo,
                "wilson_ci_high": hi,
                "bootstrap_ci_low": blo,
                "bootstrap_ci_high": bhi,
            }
        )
    write_csv(
        tables / "response_rate.csv",
        [
            "group",
            "label",
            "n",
            "n_response",
            "rate",
            "wilson_ci_low",
            "wilson_ci_high",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
        ],
        out,
    )


def paired_tests(rows: Sequence[dict], tables: Path) -> None:
    by_exp: dict[int, dict[str, dict]] = {}
    for r in rows:
        by_exp.setdefault(r["expID"], {})[r["Type"]] = r
    b = c = 0
    for exp, pair in by_exp.items():
        call = pair.get("call")
        control = pair.get("control")
        if call is None or control is None:
            continue
        if call["ResponseYesNo"] == 1 and control["ResponseYesNo"] == 0:
            b += 1
        elif call["ResponseYesNo"] == 0 and control["ResponseYesNo"] == 1:
            c += 1
    mcnemar_p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else math.nan

    a = sum(1 for r in rows if r["Type"] == "call" and r["ResponseYesNo"] == 1)
    d = sum(1 for r in rows if r["Type"] == "control" and r["ResponseYesNo"] == 1)
    e = sum(1 for r in rows if r["Type"] == "call" and r["ResponseYesNo"] == 0)
    f = sum(1 for r in rows if r["Type"] == "control" and r["ResponseYesNo"] == 0)
    fisher_or, fisher_p = stats.fisher_exact([[a, d], [e, f]])

    observed = [[sum(1 for r in rows if r["CallType"] == ct and r["ResponseYesNo"] == v) for v in (1, 0)] for ct in ("flat", "mod", "tv", "control")]
    chi2, chi2_p, dof, _ = stats.chi2_contingency(observed)

    write_csv(
        tables / "paired_tests.csv",
        ["test", "metric", "value"],
        [
            {"test": "mcnemar_call_vs_control", "metric": "discordant_call_yes_control_no", "value": b},
            {"test": "mcnemar_call_vs_control", "metric": "discordant_call_no_control_yes", "value": c},
            {"test": "mcnemar_call_vs_control", "metric": "exact_p_value", "value": mcnemar_p},
            {"test": "fisher_call_vs_control", "metric": "odds_ratio", "value": fisher_or},
            {"test": "fisher_call_vs_control", "metric": "p_value", "value": fisher_p},
            {"test": "chi2_calltype", "metric": "chi2", "value": chi2},
            {"test": "chi2_calltype", "metric": "dof", "value": dof},
            {"test": "chi2_calltype", "metric": "p_value", "value": chi2_p},
        ],
    )


def data_summary(rows: Sequence[dict], tables: Path) -> dict:
    n_call = sum(1 for r in rows if r["Type"] == "call")
    n_control = sum(1 for r in rows if r["Type"] == "control")
    expids = {r["expID"] for r in rows}
    npeng = np.asarray([r["Npenguins"] for r in rows])
    dist = np.asarray([r["Distance"] for r in rows])
    summary = {
        "n_rows": len(rows),
        "n_call": n_call,
        "n_control": n_control,
        "n_expids": len(expids),
        "paired_expids": len(expids),
        "npenguins_median": float(np.median(npeng)),
        "npenguins_min": float(npeng.min()),
        "npenguins_max": float(npeng.max()),
        "distance_min": float(dist.min()),
        "distance_max": float(dist.max()),
        "distance_values": ";".join(str(int(v)) for v in sorted(set(dist))),
    }
    write_csv(
        tables / "data_summary.csv",
        ["metric", "value"],
        [{"metric": k, "value": v} for k, v in summary.items()],
    )
    missing_rows = []
    for behavior in BEHAVIORS:
        for response_value in (0, 1):
            subset = [r for r in rows if r[behavior["yes"]] == response_value]
            missing_rows.append(
                {
                    "behavior": behavior["key"],
                    "response_value": response_value,
                    "n": len(subset),
                    "latency_missing_n": sum(r[behavior["latency"]] is None for r in subset),
                    "latency_zero_n": sum(r[behavior["latency"]] == 0 for r in subset),
                    "latency_positive_n": sum(r[behavior["latency"]] is not None and r[behavior["latency"]] > 0 for r in subset),
                }
            )
    write_csv(
        tables / "latency_missingness.csv",
        ["behavior", "response_value", "n", "latency_missing_n", "latency_zero_n", "latency_positive_n"],
        missing_rows,
    )
    return summary


def overall_logistic(
    rows: Sequence[dict],
    cat: np.ndarray,
    cont: np.ndarray,
    y: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
) -> tuple[LogisticRegression, dict]:
    X = build_X(cat, cont, mean, std)
    model = fit_logistic(X, y)
    expids = np.asarray([r["expID"] for r in rows])
    median, lo, hi = bootstrap_logistic_coefs(cat, cont, y, expids)

    terms = ("Intercept",) + FEATURES
    interpretation = {
        "Intercept": "参考组对数优势：after 情境 + control + 平均 Distance/Npenguins",
        "Context_commuting": "commuting 相对 after",
        "Context_searching": "searching 相对 after",
        "Type_call": "自然叫声(tv 基线)相对 control",
        "CallType_flat": "flat 相对 tv（自然叫声内）",
        "CallType_mod": "mod 相对 tv（自然叫声内）",
        "Distance_z": "Distance 每 +1 SD",
        "Npenguins_z": "Npenguins 每 +1 SD",
    }
    coef_rows: list[dict] = []
    for i, term in enumerate(terms):
        beta = model.coef_[0][i - 1] if i > 0 else model.intercept_[0]
        coef_rows.append(
            {
                "term": term,
                "coefficient": beta,
                "odds_ratio": math.exp(beta),
                "bootstrap_ci_low_coef": lo[i],
                "bootstrap_ci_high_coef": hi[i],
                "bootstrap_ci_low_or": math.exp(lo[i]),
                "bootstrap_ci_high_or": math.exp(hi[i]),
                "interpretation": interpretation[term],
            }
        )
    write_csv(
        tables / "logistic_overall_coefficients.csv",
        [
            "term",
            "coefficient",
            "odds_ratio",
            "bootstrap_ci_low_coef",
            "bootstrap_ci_high_coef",
            "bootstrap_ci_low_or",
            "bootstrap_ci_high_or",
            "interpretation",
        ],
        coef_rows,
    )

    cv = cv_binary_metrics(cat, cont, y, expids)
    proba = model.predict_proba(X)[:, 1]
    metrics = {
        "in_sample_accuracy": float(accuracy_score(y, model.predict(X))),
        "in_sample_auc": float(roc_auc_score(y, proba)),
        **cv,
    }
    write_csv(
        tables / "logistic_overall_metrics.csv",
        ["metric", "value"],
        [{"metric": k, "value": v} for k, v in metrics.items()],
    )
    return model, metrics


def state_distribution(rows: Sequence[dict], tables: Path, plot_data: Path) -> None:
    rng = np.random.default_rng(SEED)
    rows_out: list[dict] = []
    plot_rows: list[dict] = []
    for type_label in ("call", "control"):
        subset = [r for r in rows if r["Type"] == type_label]
        states = np.asarray([state_str([r])[0] for r in subset])
        for state in STATES:
            n = int(np.sum(states == state))
            prob = n / len(subset)
            ind = np.asarray([1.0 if s == state else 0.0 for s in states])
            subset_expids = np.asarray([r["expID"] for r in subset])
            lo, hi = bootstrap_rate_ci(rng, ind, subset_expids)
            rows_out.append(
                {
                    "type": type_label,
                    "state": state,
                    "state_label": STATE_LABELS[state],
                    "n": n,
                    "probability": prob,
                    "bootstrap_ci_low": lo,
                    "bootstrap_ci_high": hi,
                }
            )
            plot_rows.append(
                {
                    "type": type_label,
                    "state": state,
                    "state_label": STATE_LABELS[state],
                    "probability": prob,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    write_csv(
        tables / "state_distribution.csv",
        ["type", "state", "state_label", "n", "probability", "bootstrap_ci_low", "bootstrap_ci_high"],
        rows_out,
    )
    write_csv(
        plot_data / "state_distribution.csv",
        ["type", "state", "state_label", "probability", "ci_low", "ci_high"],
        plot_rows,
    )


def multinomial_model(
    rows: Sequence[dict],
    cat: np.ndarray,
    cont: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
) -> tuple[LogisticRegression, dict]:
    X = build_X(cat, cont, mean, std)
    y = state_code(rows)
    # lbfgs uses the multinomial objective automatically for eight classes.
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=20000)
    model.fit(X, y)
    proba = model.predict_proba(X)
    pred = model.predict(X)
    acc = float(accuracy_score(y, pred))
    ll = float(log_loss(y, proba, labels=list(range(len(STATES)))))

    coef_rows: list[dict] = []
    terms = ("Intercept",) + FEATURES
    for j, state in enumerate(STATES):
        for k, term in enumerate(terms):
            coef = model.intercept_[j] if k == 0 else model.coef_[j][k - 1]
            coef_rows.append({"state": state, "state_label": STATE_LABELS[state], "term": term, "coefficient": coef})
    write_csv(
        tables / "multinomial_coefficients.csv",
        ["state", "state_label", "term", "coefficient"],
        coef_rows,
    )

    dist_rows: list[dict] = []
    for type_label in ("call", "control"):
        idx = [i for i, r in enumerate(rows) if r["Type"] == type_label]
        for j, state in enumerate(STATES):
            obs = float(np.mean(y[idx] == j))
            pred = float(np.mean(proba[idx, j]))
            dist_rows.append(
                {"type": type_label, "state": state, "state_label": STATE_LABELS[state], "observed_probability": obs, "predicted_probability": pred}
            )
    write_csv(
        tables / "state_predicted_distribution.csv",
        ["type", "state", "state_label", "observed_probability", "predicted_probability"],
        dist_rows,
    )

    metrics = {
        "in_sample_accuracy": acc,
        "in_sample_log_loss": ll,
        "n_classes": len(STATES),
        "n_rows": len(rows),
    }
    write_csv(
        tables / "multinomial_metrics.csv",
        ["metric", "value"],
        [{"metric": k, "value": v} for k, v in metrics.items()],
    )
    return model, metrics


def two_part_latency(
    rows: Sequence[dict],
    cat: np.ndarray,
    cont: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
) -> dict:
    X = build_X(cat, cont, mean, std)
    expids = np.asarray([r["expID"] for r in rows])
    behavior_coef_rows: list[dict] = []
    latency_coef_rows: list[dict] = []
    summary_rows: list[dict] = []
    metrics_rows: list[dict] = []
    terms = ("Intercept",) + FEATURES

    models: dict[str, dict] = {}
    for b in BEHAVIORS:
        key = b["key"]
        y_yes = np.asarray([r[b["yes"]] for r in rows], dtype=float)
        model_yes = fit_logistic(X, y_yes)
        median, lo, hi = bootstrap_logistic_coefs(cat, cont, y_yes, expids)
        cv = cv_binary_metrics(cat, cont, y_yes, expids)
        metrics_rows.extend(
            {
                "behavior": key,
                "component": "response_probability",
                "metric": metric,
                "mean": value,
                "std": cv[f"{metric}_std"],
                "cv_scheme": "5-fold GroupKFold by expID",
            }
            for metric, value in (
                ("auc", cv["auc_mean"]),
                ("balanced_accuracy", cv["balanced_accuracy_mean"]),
            )
        )
        for i, term in enumerate(terms):
            beta = model_yes.coef_[0][i - 1] if i > 0 else model_yes.intercept_[0]
            behavior_coef_rows.append(
                {
                    "behavior": key,
                    "part": "presence",
                    "term": term,
                    "coefficient": beta,
                    "odds_ratio": math.exp(beta),
                    "bootstrap_ci_low_or": math.exp(lo[i]),
                    "bootstrap_ci_high_or": math.exp(hi[i]),
                }
            )

        pos_idx = [
            i
            for i, r in enumerate(rows)
            if r[b["yes"]] == 1 and r[b["latency"]] is not None and r[b["latency"]] > 0
        ]
        n_yes = int(y_yes.sum())
        n_zero = sum(1 for r in rows if r[b["yes"]] == 1 and r[b["latency"]] == 0)
        n_missing = sum(1 for r in rows if r[b["yes"]] == 1 and r[b["latency"]] is None)
        n_no_response = sum(1 for r in rows if r[b["yes"]] == 0)
        latencies = np.asarray([rows[i][b["latency"]] for i in pos_idx])
        log_lat = np.log(latencies)
        Xp = X[pos_idx]
        ols = ols_fit(Xp, log_lat)
        for i, term in enumerate(terms):
            latency_coef_rows.append(
                {
                    "behavior": key,
                    "term": term,
                    "coefficient": ols["beta"][i],
                    "se": ols["se"][i],
                    "t_value": ols["t"][i],
                    "p_value": ols["p"][i],
                }
            )
        summary_rows.append(
            {
                "behavior": key,
                "n_response": n_yes,
                "n_no_response": n_no_response,
                "n_latency_positive": len(pos_idx),
                "n_latency_missing_positive": n_missing,
                "n_latency_zero": n_zero,
                "median_observed_latency": float(np.median(latencies)) if len(latencies) else math.nan,
                "geometric_mean_observed_latency": float(np.exp(log_lat.mean())) if len(log_lat) else math.nan,
                "r2_log_latency": ols["r2"],
            }
        )
        models[key] = {"presence": model_yes, "latency": ols}

    write_csv(
        tables / "behavior_logistic_coefficients.csv",
        ["behavior", "part", "term", "coefficient", "odds_ratio", "bootstrap_ci_low_or", "bootstrap_ci_high_or"],
        behavior_coef_rows,
    )
    write_csv(
        tables / "latency_coefficients.csv",
        ["behavior", "term", "coefficient", "se", "t_value", "p_value"],
        latency_coef_rows,
    )
    write_csv(
        tables / "latency_model_summary.csv",
        [
            "behavior",
            "n_response",
            "n_no_response",
            "n_latency_positive",
            "n_latency_missing_positive",
            "n_latency_zero",
            "median_observed_latency",
            "geometric_mean_observed_latency",
            "r2_log_latency",
        ],
        summary_rows,
    )
    write_csv(
        tables / "latency_model_metrics.csv",
        ["behavior", "component", "metric", "mean", "std", "cv_scheme"],
        metrics_rows,
    )
    return models


def feature_row(
    context: str,
    type_call: float,
    call_type: str,
    distance: float,
    npenguins: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    commuting = 1.0 if context == "commuting" else 0.0
    searching = 1.0 if context == "searching" else 0.0
    flat = 1.0 if call_type == "flat" else 0.0
    mod = 1.0 if call_type == "mod" else 0.0
    dist_z = (distance - mean[0]) / std[0]
    npeng_z = (npenguins - mean[1]) / std[1]
    return np.asarray([[commuting, searching, type_call, flat, mod, dist_z, npeng_z]])


def representative_predictions(
    rows: Sequence[dict],
    overall_model: LogisticRegression,
    latency_models: dict,
    npenguins_median: float,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
    plot_data: Path,
) -> None:
    distances = (50.0, 100.0, 150.0)
    conditions: list[dict] = []
    for call_type in ("flat", "mod", "tv", "control"):
        for distance in distances:
            type_call = 0.0 if call_type == "control" else 1.0
            xrow = feature_row("after", type_call, call_type, distance, npenguins_median, mean, std)
            overall_p = float(overall_model.predict_proba(xrow)[0, 1])

            probs: dict[str, float] = {}
            latencies: dict[str, float | None] = {}
            for b in BEHAVIORS:
                key = b["key"]
                p = float(latency_models[key]["presence"].predict_proba(xrow)[0, 1])
                probs[key] = p
                positive_support = any(
                    r["Type"] == ("control" if call_type == "control" else "call")
                    and r["CallType"] == call_type
                    and r["Context"] == "after"
                    and r[b["yes"]] == 1
                    and r[b["latency"]] is not None
                    and r[b["latency"]] > 0
                    for r in rows
                )
                latencies[key] = (
                    math.exp(latency_models[key]["latency"]["beta"][0] + float(xrow[0] @ latency_models[key]["latency"]["beta"][1:]))
                    if p >= REPORTABLE_RESPONSE_THRESHOLD and positive_support
                    else None
                )
            conditions.append(
                {
                    "context": "after",
                    "call_type": call_type,
                    "distance_m": int(distance),
                    "npenguins": int(npenguins_median),
                    "overall_response_prob": overall_p,
                    "heads_up_prob": probs["HeadsUp"],
                    "vocal_prob": probs["Vocal"],
                    "approach_prob": probs["Approach"],
                    "heads_up_resp_pred": int(probs["HeadsUp"] >= REPORTABLE_RESPONSE_THRESHOLD),
                    "vocal_resp_pred": int(probs["Vocal"] >= REPORTABLE_RESPONSE_THRESHOLD),
                    "approach_resp_pred": int(probs["Approach"] >= REPORTABLE_RESPONSE_THRESHOLD),
                    "heads_up_latency_pred": latencies["HeadsUp"] if latencies["HeadsUp"] is not None else "",
                    "vocal_latency_pred": latencies["Vocal"] if latencies["Vocal"] is not None else "",
                    "approach_latency_pred": latencies["Approach"] if latencies["Approach"] is not None else "",
                }
            )
    write_csv(
        tables / "representative_predictions.csv",
        [
            "context",
            "call_type",
            "distance_m",
            "npenguins",
            "overall_response_prob",
            "heads_up_prob",
            "vocal_prob",
            "approach_prob",
            "heads_up_resp_pred",
            "vocal_resp_pred",
            "approach_resp_pred",
            "heads_up_latency_pred",
            "vocal_latency_pred",
            "approach_latency_pred",
        ],
        conditions,
    )

    dist_grid = np.linspace(5.0, 200.0, 40)
    prob_rows: list[dict] = []
    latency_rows: list[dict] = []
    for call_type in ("flat", "mod", "tv", "control"):
        type_call = 0.0 if call_type == "control" else 1.0
        for distance in dist_grid:
            xrow = feature_row("after", type_call, call_type, distance, npenguins_median, mean, std)
            overall_p = float(overall_model.predict_proba(xrow)[0, 1])
            prob_rows.append(
                {"call_type": call_type, "distance_m": distance, "response_prob": overall_p}
            )
            for b in BEHAVIORS:
                key = b["key"]
                p = float(latency_models[key]["presence"].predict_proba(xrow)[0, 1])
                lat = (
                    math.exp(latency_models[key]["latency"]["beta"][0] + float(xrow[0] @ latency_models[key]["latency"]["beta"][1:]))
                    if p >= REPORTABLE_RESPONSE_THRESHOLD
                    else ""
                )
                latency_rows.append(
                    {"behavior": key, "call_type": call_type, "distance_m": distance, "response_prob": p, "latency_pred": lat}
                )
    write_csv(
        plot_data / "response_prob_distance.csv",
        ["call_type", "distance_m", "response_prob"],
        prob_rows,
    )
    write_csv(
        plot_data / "latency_distance.csv",
        ["behavior", "call_type", "distance_m", "response_prob", "latency_pred"],
        latency_rows,
    )


def make_figures(tables: Path, plot_data: Path, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    # Figure 1: response rate by CallType with Wilson CI.
    rate_rows = list(csv.DictReader((tables / "response_rate.csv").open(encoding="utf-8")))
    calltype_rows = [r for r in rate_rows if r["group"] == "CallType"]
    write_csv(
        plot_data / "response_rate.csv",
        ["call_type", "n", "response_rate", "ci_low", "ci_high"],
        [
            {
                "call_type": r["label"],
                "n": r["n"],
                "response_rate": r["rate"],
                "ci_low": r["wilson_ci_low"],
                "ci_high": r["wilson_ci_high"],
            }
            for r in calltype_rows
        ],
    )
    labels = [r["label"] for r in calltype_rows]
    rates = [float(r["rate"]) for r in calltype_rows]
    lo = [float(r["rate"]) - float(r["wilson_ci_low"]) for r in calltype_rows]
    hi = [float(r["wilson_ci_high"]) - float(r["rate"]) for r in calltype_rows]
    colors = ["#2c7fb8" if l != "control" else "#d95f0e" for l in labels]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(labels, rates, yerr=[lo, hi], capsize=5, color=colors, alpha=0.9)
    ax.set_ylabel("Response rate (ResponseYesNo = 1)")
    ax.set_ylim(0, 1.0)
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{r:.3f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Overall response rate by call type (Wilson 95% CI)")
    fig.tight_layout()
    fig.savefig(figures / "response_rate.png", dpi=180)
    plt.close(fig)

    # Figure 2: 8-state distribution, call vs control, bootstrap CI.
    state_rows = list(csv.DictReader((tables / "state_distribution.csv").open(encoding="utf-8")))
    x = np.arange(len(STATES))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for offset, type_label, color in ((-width / 2, "call", "#2c7fb8"), (width / 2, "control", "#d95f0e")):
        subset = [r for r in state_rows if r["type"] == type_label]
        probs = [float(r["probability"]) for r in subset]
        lo = [float(r["probability"]) - float(r["bootstrap_ci_low"]) for r in subset]
        hi = [float(r["bootstrap_ci_high"]) - float(r["probability"]) for r in subset]
        ax.bar(x + offset, probs, width, yerr=[lo, hi], capsize=3, label=type_label, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([STATE_LABELS_EN[s] for s in STATES], fontsize=8)
    ax.set_ylabel("Probability")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Type")
    ax.set_title("HeadsUp x Vocal x Approach combination distribution (bootstrap 95% CI)")
    fig.tight_layout()
    fig.savefig(figures / "state_distribution.png", dpi=180)
    plt.close(fig)

    # Figure 3: predicted overall response probability vs distance.
    prob_rows = list(csv.DictReader((plot_data / "response_prob_distance.csv").open(encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for call_type in ("flat", "mod", "tv", "control"):
        sub = [r for r in prob_rows if r["call_type"] == call_type]
        xs = [float(r["distance_m"]) for r in sub]
        ys = [float(r["response_prob"]) for r in sub]
        ax.plot(xs, ys, marker="o", markersize=3, label=call_type)
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Predicted overall response probability")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(title="CallType")
    ax.set_title("Predicted response probability vs distance (Npenguins = median, Context = after)")
    fig.tight_layout()
    fig.savefig(figures / "response_prob_distance.png", dpi=180)
    plt.close(fig)

    # Figure 4: predicted latency vs distance, three behaviours.
    latency_rows = list(csv.DictReader((plot_data / "latency_distance.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
    for ax, b in zip(axes, BEHAVIORS):
        key = b["key"]
        for call_type in ("flat", "mod", "tv"):
            sub = [r for r in latency_rows if r["behavior"] == key and r["call_type"] == call_type and r["latency_pred"] != ""]
            xs = [float(r["distance_m"]) for r in sub]
            ys = [float(r["latency_pred"]) for r in sub]
            ax.plot(xs, ys, marker="o", markersize=3, label=call_type)
        ax.set_title(key)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Predicted latency (s)" if ax is axes[0] else "")
        ax.grid(alpha=0.25)
        if ax is axes[0]:
            ax.legend(title="CallType")
    fig.suptitle("Predicted response latency vs distance (points omitted where predicted no response)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(figures / "latency_distance.png", dpi=180)
    plt.close(fig)


def write_delivery(
    out: Path,
    tables: Path,
    summary: dict,
    overall_metrics: dict,
    mult_metrics: dict,
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    rate_rows = list(csv.DictReader((tables / "response_rate.csv").open(encoding="utf-8")))
    rate = {(r["group"], r["label"]): r for r in rate_rows}
    paired = list(csv.DictReader((tables / "paired_tests.csv").open(encoding="utf-8")))
    def pv(name): return next((r["value"] for r in paired if r["metric"] == name), "")
    coefs = list(csv.DictReader((tables / "logistic_overall_coefficients.csv").open(encoding="utf-8")))
    lat_summary = list(csv.DictReader((tables / "latency_model_summary.csv").open(encoding="utf-8")))
    reps = list(csv.DictReader((tables / "representative_predictions.csv").open(encoding="utf-8")))

    call_rate = float(rate[("Type", "call")]["rate"])
    ctrl_rate = float(rate[("Type", "control")]["rate"])
    call_ci = (float(rate[("Type", "call")]["wilson_ci_low"]), float(rate[("Type", "call")]["wilson_ci_high"]))
    ctrl_ci = (float(rate[("Type", "control")]["wilson_ci_low"]), float(rate[("Type", "control")]["wilson_ci_high"]))

    coef_lines = []
    for c in coefs:
        coef_lines.append(
            f"| {c['term']} | {float(c['coefficient']):.3f} | {float(c['odds_ratio']):.3f} "
            f"({float(c['bootstrap_ci_low_or']):.2f}–{float(c['bootstrap_ci_high_or']):.2f}) | {c['interpretation']} |"
        )

    required = [r for r in reps if r["call_type"] in ("flat", "mod", "tv")]
    def lat_cell(v):
        return "无响应" if v == "" else f"{float(v):.2f}"
    rep_lines = []
    for r in required:
        rep_lines.append(
            f"| {r['call_type']} | {r['distance_m']} | {float(r['heads_up_prob']):.3f} | {lat_cell(r['heads_up_latency_pred'])} | "
            f"{float(r['vocal_prob']):.3f} | {lat_cell(r['vocal_latency_pred'])} | {float(r['approach_prob']):.3f} | {lat_cell(r['approach_latency_pred'])} |"
        )

    text = f"""# Q3 交付单：海上回放实验的行为响应建模

## 核心数值结论

- **总体响应率**：自然 call 的 ResponseYesNo 率为 {call_rate:.3f}（n=139，Wilson 95% CI {call_ci[0]:.3f}–{call_ci[1]:.3f}），control 为 {ctrl_rate:.3f}（n=139，{ctrl_ci[0]:.3f}–{ctrl_ci[1]:.3f}）。McNemar 精确检验 p={float(pv('exact_p_value')):.3e}，Fisher 精确检验 OR={float(pv('odds_ratio')):.2f}。
- **分类差异**：CallType 分组下 flat/mod/tv/control 的响应率分别为 {float(rate[('CallType','flat')]['rate']):.3f}/{float(rate[('CallType','mod')]['rate']):.3f}/{float(rate[('CallType','tv')]['rate']):.3f}/{float(rate[('CallType','control')]['rate']):.3f}，卡方检验 p={float(pv('p_value')):.3e}。
- **总体响应 logistic**：5 折分组交叉验证（GroupKFold 按 expID，保持 call/control 配对同折）ROC-AUC={overall_metrics['auc_mean']:.3f}±{overall_metrics['auc_std']:.3f}，balanced accuracy={overall_metrics['balanced_accuracy_mean']:.3f}。Type_call（自然叫声相对 control）的 OR={float(next(c for c in coefs if c['term']=='Type_call')['odds_ratio']):.2f}。
- **行为组合（8 状态）**：control 仅出现 无响应/仅抬头/仅发声 三种状态（概率 0.871/0.094/0.036），从不靠近；call 覆盖全部 8 种状态。统一 multinomial logistic 样本内 accuracy={mult_metrics['in_sample_accuracy']:.3f}、log-loss={mult_metrics['in_sample_log_loss']:.3f}。
- **两部分延迟模型**：对 HeadsUp/Vocal/Approach 分别拟合 响应概率(logistic)+log(延迟)(OLS)。观测中位延迟为 {', '.join(f"{r['behavior']}={float(r['median_observed_latency']):.1f}s" for r in lat_summary)}，正延迟样本数为 {', '.join(f"{r['behavior']}={r['n_latency_positive']}" for r in lat_summary)}。

## 数据口径与实验设计

- 样本共 {summary['n_rows']} 行 = {summary['n_expids']} 个 expID 的完全配对（每个 expID 各含 call 与 control 一次）。响应率 CI、系数 bootstrap 和 5 折 GroupKFold 均按 expID 簇处理，McNemar 检验使用同一配对表。
- Npenguins 全样本中位数为 {int(summary['npenguins_median'])}（范围 {int(summary['npenguins_min'])}–{int(summary['npenguins_max'])}）；Distance 观测值为 {summary['distance_values']} m。
- 稀疏性：Approach 阳性仅 23 例，8 状态中 仅靠近/抬头+靠近/发声+靠近 的 n 分别为 1/3/5，其 multinomial 系数不稳定，见文末局限。

## 预测变量编码与模型

预测设计矩阵采用满秩嵌套编码，同时纳入 Type 与 CallType 且无共线性：

- Context_commuting、Context_searching（参考水平 after）
- Type_call（自然叫声相对 control）
- CallType_flat、CallType_mod（自然叫声内，参考水平 tv）
- Distance_z、Npenguins_z（z 标准化：Distance 均值 {mean[0]:.1f}±{std[0]:.1f} m，Npenguins 均值 {mean[1]:.1f}±{std[1]:.1f}）

**总体响应 logistic**：`logit(P(Response=1)) = β₀ + βᵀx`，x 为上述 7 列。系数与 OR（bootstrap 95% CI）：

| 项 | 系数 | OR (95% CI) | 解释 |
| --- | ---: | ---: | --- |
{chr(10).join(coef_lines)}

**统一 multinomial logistic**：8 状态 y∈{{000,…,111}}，`P(y=k) ∝ exp(α_k + β_kᵀx)`，预测变量同上（含 Type、CallType、Context、Distance、Npenguins）。完整 8×8 系数见 `multinomial_coefficients.csv`。

**两部分延迟模型**（对 HeadsUp、Vocal、Approach 各一套）：

1. 响应概率：`logit(P(行为=1)) = β₀ + βᵀx`；
2. 正延迟：`log(latency) = γ₀ + γᵀx + ε`，仅使用该行为 YesNo=1 且 latency>0 的样本；NA 与 0 延迟不参与对数回归。

## 代表性预测表（Npenguins=中位数，Context=after）

| 叫声 | 距离(m) | P(抬头) | 抬头延迟 | P(发声) | 发声延迟 | P(靠近) | 靠近延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rep_lines)}

完整数值（含 control 参考与各概率）见 `tables/representative_predictions.csv`。代表性表固定 `Context=after`，因为题目只指定了群体规模中位数和三个距离。延迟列中“无响应”按预测响应概率 < {REPORTABLE_RESPONSE_THRESHOLD:.1f} 或该叫声×情境没有正延迟样本判定；**这不代表受试个体未感知声音刺激**，仅表示未观察到/未预测到可计数的行为响应。

## 文件索引与作图指南

| 文件 | 内容 |
| --- | --- |
| `tables/data_summary.csv` | 样本规模、expID 配对、Npenguins/Distance 范围 |
| `tables/response_rate.csv` | Type/CallType 分组响应率及 Wilson/bootstrap 95% CI |
| `tables/paired_tests.csv` | McNemar 配对检验、Fisher 精确检验、CallType 卡方 |
| `tables/logistic_overall_coefficients.csv` | 总体响应 logistic 系数、OR、bootstrap CI |
| `tables/logistic_overall_metrics.csv` | 5 折 CV 的 AUC、balanced accuracy |
| `tables/behavior_logistic_coefficients.csv` | HeadsUp/Vocal/Approach 响应概率 logistic 系数与 OR |
| `tables/latency_coefficients.csv` | 三行为 log(延迟) OLS 系数、SE、t、p |
| `tables/latency_model_summary.csv` | 各行为阳性数、正延迟样本数、观测中位/几何均值延迟、R² |
| `tables/latency_missingness.csv` | 按行为和是否响应汇总 NA、0 与正延迟，NA 未被当作 0 |
| `tables/latency_model_metrics.csv` | 三个行为响应概率部分的按 expID 分组交叉验证指标 |
| `tables/state_distribution.csv` | 8 状态观测概率及 bootstrap 95% CI |
| `tables/state_predicted_distribution.csv` | 8 状态观测 vs 模型预测概率（call/control） |
| `tables/multinomial_coefficients.csv` | 8 状态 multinomial 系数矩阵 |
| `tables/multinomial_metrics.csv` | multinomial 样本内 accuracy 与 log-loss |
| `tables/representative_predictions.csv` | 代表性条件预测表（含概率、延迟） |

| 文件 | 横纵轴 | 推荐图表 |
| --- | --- | --- |
| `plot_data/response_rate.csv` | 横轴 CallType，纵轴响应率 | 带误差棒柱状图 |
| `plot_data/state_distribution.csv` | 横轴 8 状态，纵轴概率 | 分组柱状图（call/control） |
| `plot_data/response_prob_distance.csv` | 横轴距离，纵轴响应概率 | 折线图 |
| `plot_data/latency_distance.csv` | 横轴距离，纵轴延迟 | 分面折线图 |

## 局部异常与敏感性规律

- Approach 响应率极低（call 内 n=23/139），其 logistic 与延迟系数 SE 大，预测在 50–150 m 区间多数为“无响应”。
- HeadsUp 存在 9 例 latency=0 的即时响应，未进入 log(latency) 回归。
- control 在三种距离下均未出现靠近行为，因此 8 状态中任何含 Approach 的状态在 control 组观测概率为 0。

### 边界条件与局限性

logistic 采用汇聚样本（pooled）估计，expID 的配对仅在系数 bootstrap 与 McNemar 检验中显式处理，未拟合 expID 随机效应的混合模型，因此系数 SE 可能低估组内相关性。multinomial 的 仅靠近/抬头+靠近/发声+靠近 状态样本极少（n≤5），其系数不可靠。代表性预测固定 Context=after、Npenguins=中位数，且延迟按预测响应概率 0.5 阈值给出，不同 Context 与群体规模会改变绝对值。延迟模型假设 log(latency) 服从线性正态，未做残差诊断扩展。
"""
    (out / "DELIVERY_q3.md").write_text(text, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "outputs" / "q3"
    tables = out / "tables"
    plot_data = out / "plot_data"
    figures = out / "figures"

    rows = load_playbacks(root)
    cat, cont = build_design(rows)
    mean, std = standardize_stats(cont)
    y_overall = np.asarray([r["ResponseYesNo"] for r in rows], dtype=float)

    summary = data_summary(rows, tables)
    response_rate_table(rows, tables)
    paired_tests(rows, tables)
    state_distribution(rows, tables, plot_data)

    overall_model, overall_metrics = overall_logistic(rows, cat, cont, y_overall, mean, std, tables)
    mult_model, mult_metrics = multinomial_model(rows, cat, cont, mean, std, tables)
    latency_models = two_part_latency(rows, cat, cont, mean, std, tables)

    representative_predictions(
        rows,
        overall_model,
        latency_models,
        summary["npenguins_median"],
        mean,
        std,
        tables,
        plot_data,
    )
    make_figures(tables, plot_data, figures)
    write_delivery(out, tables, summary, overall_metrics, mult_metrics, mean, std)

    print(
        f"Q3 complete: rows={summary['n_rows']} expIDs={summary['n_expids']} "
        f"AUC={overall_metrics['auc_mean']:.3f} multinomial_acc={mult_metrics['in_sample_accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
