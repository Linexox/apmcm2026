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
    from sklearn.linear_model import LogisticRegression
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

INTENSITIES: tuple[dict, ...] = (
    {"behavior": "HeadsUp", "field": "HeadsUpDuration", "unit": "s"},
    {"behavior": "Vocal", "field": "VocalNcalls", "unit": "calls"},
    {"behavior": "Approach", "field": "ApproachDuration", "unit": "s"},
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
                "HeadsUpDuration": _f(row["HeadsUpDuration"]),
                "ApproachYesNo": int(row["ApproachYesNo"]),
                "ApproachLatency": _f(row["ApproachLatency"]),
                "ApproachDuration": _f(row["ApproachDuration"]),
                "VocalYesNo": int(row["VocalYesNo"]),
                "VocalLatency": _f(row["VocalLatency"]),
                "VocalNcalls": _f(row["VocalNcalls"]),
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


def bootstrap_paired_difference_ci(
    differences: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    if len(differences) == 0:
        return (math.nan, math.nan)
    samples = rng.choice(differences, size=(RATE_BOOTSTRAPS, len(differences)), replace=True)
    means = samples.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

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
    """Ordinary least squares with intercept and prediction diagnostics."""
    n, p = X.shape
    Xd = np.hstack([np.ones((n, 1)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    dof = n - np.linalg.matrix_rank(Xd)
    s2 = float(resid @ resid) / dof if dof > 0 else math.inf
    rank = int(np.linalg.matrix_rank(Xd))
    try:
        cov = s2 * np.linalg.inv(Xd.T @ Xd)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full_like(beta, math.nan)
    tvals = beta / se
    pvals = 2.0 * (1.0 - stats.t.cdf(np.abs(tvals), dof)) if dof > 0 else np.full_like(beta, math.nan)
    sst = float((y - y.mean()) @ (y - y.mean()))
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else math.nan
    return {
        "beta": beta,
        "se": se,
        "t": tvals,
        "p": pvals,
        "r2": r2,
        "rank": rank,
        "dof": dof,
        "residuals": resid,
        "residual_sd": math.sqrt(float(resid @ resid) / dof) if dof > 0 else math.nan,
        "xtx_pinv": np.linalg.pinv(Xd.T @ Xd),
        "design": Xd,
    }


def positive_prediction_interval(ols: dict, xrow: np.ndarray) -> tuple[float, float, float]:
    """Return point and 95% prediction interval for a positive log response."""
    xd = np.concatenate(([1.0], xrow[0]))
    projection = ols["design"].T @ np.linalg.pinv(ols["design"].T)
    if not np.allclose(xd, projection @ xd, rtol=1e-7, atol=1e-8):
        return (math.nan, math.nan, math.nan)
    eta = float(xd @ ols["beta"])
    leverage = float(xd @ ols["xtx_pinv"] @ xd)
    if ols["dof"] <= 0 or not math.isfinite(ols["residual_sd"]):
        return (math.exp(eta), math.nan, math.nan)
    margin = float(stats.t.ppf(0.975, ols["dof"]) * ols["residual_sd"] * math.sqrt(1.0 + leverage))
    return math.exp(eta), math.exp(eta - margin), math.exp(eta + margin)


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

def paired_difference_ci(rows: Sequence[dict], tables: Path) -> None:
    by_exp: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_exp.setdefault(row["expID"], {})[row["Type"]] = row
    metrics = [("overall_response", "ResponseYesNo")] + [
        (b["key"], b["yes"]) for b in BEHAVIORS
    ]
    rng = np.random.default_rng(SEED + 17)
    output: list[dict] = []
    for metric, field in metrics:
        differences = np.asarray(
            [
                pair["call"][field] - pair["control"][field]
                for pair in by_exp.values()
                if "call" in pair and "control" in pair
            ],
            dtype=float,
        )
        lo, hi = bootstrap_paired_difference_ci(differences, rng)
        output.append(
            {
                "metric": metric,
                "n_pairs": len(differences),
                "estimate_call_minus_control": float(differences.mean()),
                "bootstrap_ci_low": lo,
                "bootstrap_ci_high": hi,
                "method": "paired expID bootstrap percentile 95% CI",
            }
        )
    write_csv(
        tables / "paired_difference_ci.csv",
        [
            "metric",
            "n_pairs",
            "estimate_call_minus_control",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "method",
        ],
        output,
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

def cv_positive_log_model(
    cat: np.ndarray,
    cont: np.ndarray,
    values: np.ndarray,
    positive_mask: np.ndarray,
    expids: np.ndarray,
) -> dict[str, tuple[float, float]]:
    splitter = GroupKFold(n_splits=CV_FOLDS)
    scores: dict[str, list[float]] = {
        "log_rmse": [],
        "log_mae": [],
        "backtransformed_rmse": [],
        "backtransformed_mae": [],
    }
    for train, test in splitter.split(cat, groups=expids):
        train_pos = train[positive_mask[train]]
        test_pos = test[positive_mask[test]]
        if len(train_pos) <= np.linalg.matrix_rank(np.hstack([np.ones((len(train_pos), 1)), cat[train_pos], cont[train_pos]])):
            continue
        mean, std = standardize_stats(cont[train])
        x_train = build_X(cat[train_pos], cont[train_pos], mean, std)
        x_test = build_X(cat[test_pos], cont[test_pos], mean, std)
        if len(test_pos) == 0:
            continue
        fit = ols_fit(x_train, np.log(values[train_pos]))
        pred_log = np.concatenate([np.ones((len(x_test), 1)), x_test], axis=1) @ fit["beta"]
        observed_log = np.log(values[test_pos])
        scores["log_rmse"].append(float(np.sqrt(np.mean((pred_log - observed_log) ** 2))))
        scores["log_mae"].append(float(np.mean(np.abs(pred_log - observed_log))))
        pred = np.exp(pred_log)
        observed = values[test_pos]
        scores["backtransformed_rmse"].append(float(np.sqrt(np.mean((pred - observed) ** 2))))
        scores["backtransformed_mae"].append(float(np.mean(np.abs(pred - observed))))
    return {
        metric: (float(np.mean(values_)), float(np.std(values_)))
        for metric, values_ in scores.items()
        if values_
    }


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
    diagnostics_rows: list[dict] = []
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
        positive_mask = np.asarray(
            [
                r[b["yes"]] == 1 and r[b["latency"]] is not None and r[b["latency"]] > 0
                for r in rows
            ],
            dtype=bool,
        )
        latency_values = np.asarray(
            [r[b["latency"]] if r[b["latency"]] is not None else math.nan for r in rows],
            dtype=float,
        )
        cv_positive = cv_positive_log_model(cat, cont, latency_values, positive_mask, expids)
        metrics_rows.extend(
            {
                "behavior": key,
                "component": "positive_latency",
                "metric": metric,
                "mean": values[0],
                "std": values[1],
                "cv_scheme": "5-fold GroupKFold by expID; positive latency only",
            }
            for metric, values in cv_positive.items()
        )
        residuals = ols["residuals"]
        diagnostics_rows.append(
            {
                "behavior": key,
                "component": "positive_latency",
                "n": len(residuals),
                "rank": ols["rank"],
                "dof": ols["dof"],
                "residual_mean_log": float(np.mean(residuals)),
                "residual_sd_log": ols["residual_sd"],
                "residual_mae_log": float(np.mean(np.abs(residuals))),
                "residual_rmse_log": float(np.sqrt(np.mean(residuals**2))),
                "residual_q025_log": float(np.percentile(residuals, 2.5)),
                "residual_q975_log": float(np.percentile(residuals, 97.5)),
                "residual_skew_log": float(stats.skew(residuals)) if len(residuals) >= 3 else math.nan,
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
    write_csv(
        tables / "latency_residual_diagnostics.csv",
        [
            "behavior",
            "component",
            "n",
            "rank",
            "dof",
            "residual_mean_log",
            "residual_sd_log",
            "residual_mae_log",
            "residual_rmse_log",
            "residual_q025_log",
            "residual_q975_log",
            "residual_skew_log",
        ],
        diagnostics_rows,
    )
    return models


def conditional_intensity_models(
    rows: Sequence[dict],
    cat: np.ndarray,
    cont: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
) -> dict:
    X = build_X(cat, cont, mean, std)
    expids = np.asarray([r["expID"] for r in rows])
    terms = ("Intercept",) + FEATURES
    coefficient_rows: list[dict] = []
    summary_rows: list[dict] = []
    metric_rows: list[dict] = []
    models: dict[str, dict] = {}
    behavior_by_key = {b["key"]: b for b in BEHAVIORS}

    for intensity in INTENSITIES:
        key = intensity["behavior"]
        behavior = behavior_by_key[key]
        response_mask = np.asarray([r[behavior["yes"]] == 1 for r in rows], dtype=bool)
        positive_mask = np.asarray(
            [
                response_mask[i] and r[intensity["field"]] is not None and r[intensity["field"]] > 0
                for i, r in enumerate(rows)
            ],
            dtype=bool,
        )
        values = np.asarray(
            [r[intensity["field"]] if r[intensity["field"]] is not None else math.nan for r in rows],
            dtype=float,
        )
        positive_idx = np.flatnonzero(positive_mask)
        positive_values = values[positive_idx]
        ols = ols_fit(X[positive_idx], np.log(positive_values))
        for i, term in enumerate(terms):
            coefficient_rows.append(
                {
                    "behavior": key,
                    "unit": intensity["unit"],
                    "term": term,
                    "coefficient": ols["beta"][i],
                    "se": ols["se"][i],
                    "t_value": ols["t"][i],
                    "p_value": ols["p"][i],
                    "rank": ols["rank"],
                    "estimable": int(ols["rank"] == len(ols["beta"])),
                }
            )
        cv = cv_positive_log_model(cat, cont, values, positive_mask, expids)
        metric_rows.extend(
            {
                "behavior": key,
                "component": "positive_intensity",
                "metric": metric,
                "mean": values_[0],
                "std": values_[1],
                "cv_scheme": "5-fold GroupKFold by expID; positive intensity among responders only",
            }
            for metric, values_ in cv.items()
        )

        relation_idx = [
            i
            for i in positive_idx
            if rows[i][behavior["latency"]] is not None
        ]
        relation_intensity = values[relation_idx]
        relation_latency = np.asarray([rows[i][behavior["latency"]] for i in relation_idx], dtype=float)
        if len(relation_idx) >= 2:
            relation = stats.spearmanr(relation_intensity, relation_latency)
            rho, rho_p = float(relation.statistic), float(relation.pvalue)
        else:
            rho = rho_p = math.nan
        summary_rows.append(
            {
                "behavior": key,
                "unit": intensity["unit"],
                "n_response": int(response_mask.sum()),
                "n_positive_intensity": len(positive_idx),
                "n_intensity_missing_response": int(
                    sum(response_mask[i] and rows[i][intensity["field"]] is None for i in range(len(rows)))
                ),
                "n_intensity_zero_response": int(
                    sum(response_mask[i] and rows[i][intensity["field"]] == 0 for i in range(len(rows)))
                ),
                "median_positive_intensity": float(np.median(positive_values)),
                "geometric_mean_positive_intensity": float(np.exp(np.mean(np.log(positive_values)))),
                "q025_positive_intensity": float(np.percentile(positive_values, 2.5)),
                "q975_positive_intensity": float(np.percentile(positive_values, 97.5)),
                "onset_relation_n": len(relation_idx),
                "spearman_rho_intensity_vs_onset_latency": rho,
                "spearman_p_value": rho_p,
                "relation_definition": "positive intensity and non-NA onset latency among responders",
                "conditioning": "behavior YesNo=1 and intensity>0",
            }
        )
        models[key] = {"intensity": ols, "unit": intensity["unit"]}

    write_csv(
        tables / "intensity_coefficients.csv",
        [
            "behavior",
            "unit",
            "term",
            "coefficient",
            "se",
            "t_value",
            "p_value",
            "rank",
            "estimable",
        ],
        coefficient_rows,
    )
    write_csv(
        tables / "intensity_summary.csv",
        [
            "behavior",
            "unit",
            "n_response",
            "n_positive_intensity",
            "n_intensity_missing_response",
            "n_intensity_zero_response",
            "median_positive_intensity",
            "geometric_mean_positive_intensity",
            "q025_positive_intensity",
            "q975_positive_intensity",
            "onset_relation_n",
            "spearman_rho_intensity_vs_onset_latency",
            "spearman_p_value",
            "relation_definition",
            "conditioning",
        ],
        summary_rows,
    )
    write_csv(
        tables / "intensity_model_metrics.csv",
        ["behavior", "component", "metric", "mean", "std", "cv_scheme"],
        metric_rows,
    )
    return models

def state_anchor_predictions(
    model: LogisticRegression,
    npenguins_median: float,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
) -> None:
    anchor_rows: list[dict] = []
    for call_type in ("flat", "mod", "tv", "control"):
        type_call = 0.0 if call_type == "control" else 1.0
        for distance in (50.0, 100.0, 150.0):
            xrow = feature_row("after", type_call, call_type, distance, npenguins_median, mean, std)
            probabilities = model.predict_proba(xrow)[0]
            for j, state in enumerate(STATES):
                anchor_rows.append(
                    {
                        "call_type": call_type,
                        "distance_m": int(distance),
                        "state": state,
                        "probability": float(probabilities[j]),
                    }
                )
    write_csv(
        tables / "state_anchors.csv",
        ["call_type", "distance_m", "state", "probability"],
        anchor_rows,
    )
    control = {
        (int(row["distance_m"]), row["state"]): float(row["probability"])
        for row in anchor_rows
        if row["call_type"] == "control"
    }
    contrast_rows = []
    for row in anchor_rows:
        if row["call_type"] == "control":
            continue
        contrast_rows.append(
            {
                "call_type": row["call_type"],
                "distance_m": row["distance_m"],
                "state": row["state"],
                "call_probability": row["probability"],
                "control_probability": control[(row["distance_m"], row["state"])],
                "call_minus_control": row["probability"] - control[(row["distance_m"], row["state"])],
            }
        )
    write_csv(
        tables / "state_anchor_contrasts.csv",
        [
            "call_type",
            "distance_m",
            "state",
            "call_probability",
            "control_probability",
            "call_minus_control",
        ],
        contrast_rows,
    )


def representative_condition_extensions(
    rows: Sequence[dict],
    latency_models: dict,
    intensity_models: dict,
    npenguins_median: float,
    mean: np.ndarray,
    std: np.ndarray,
    tables: Path,
) -> None:
    latency_rows: list[dict] = []
    intensity_rows: dict[tuple[str, float], dict] = {}
    distances = (50.0, 100.0, 150.0)
    for call_type in ("flat", "mod", "tv", "control"):
        type_call = 0.0 if call_type == "control" else 1.0
        for distance in distances:
            xrow = feature_row("after", type_call, call_type, distance, npenguins_median, mean, std)
            wide = {
                "context": "after",
                "call_type": call_type,
                "distance_m": int(distance),
                "npenguins": int(npenguins_median),
            }
            def finite_or_blank(value: float) -> float | str:
                return value if math.isfinite(value) else ""

            for behavior in BEHAVIORS:
                key = behavior["key"]
                p = float(latency_models[key]["presence"].predict_proba(xrow)[0, 1])
                point, low, high = positive_prediction_interval(latency_models[key]["latency"], xrow)
                report = point if p >= REPORTABLE_RESPONSE_THRESHOLD and math.isfinite(point) else "无响应"
                latency_rows.append(
                    {
                        "context": "after",
                        "call_type": call_type,
                        "distance_m": int(distance),
                        "npenguins": int(npenguins_median),
                        "behavior": key,
                        "response_probability": p,
                        "positive_latency_pred_s": finite_or_blank(point),
                        "positive_latency_pi_low_s": finite_or_blank(low),
                        "positive_latency_pi_high_s": finite_or_blank(high),
                        "reported_latency": report,
                        "conditioning": "positive latency among behavior responders",
                    }
                )
                wide[f"{key}_response_probability"] = p
                intensity = intensity_models[key]
                intensity_point, intensity_low, intensity_high = positive_prediction_interval(
                    intensity["intensity"], xrow
                )
                intensity_field = next(
                    item["field"] for item in INTENSITIES if item["behavior"] == key
                )
                wide[f"{intensity_field}_conditional_pred"] = finite_or_blank(intensity_point)
                wide[f"{intensity_field}_pi_low"] = finite_or_blank(intensity_low)
                wide[f"{intensity_field}_pi_high"] = finite_or_blank(intensity_high)
                wide[f"{intensity_field}_reported"] = (
                    intensity_point
                    if p >= REPORTABLE_RESPONSE_THRESHOLD and math.isfinite(intensity_point)
                    else "无响应"
                )
                wide[f"{intensity_field}_unit"] = intensity["unit"]
            intensity_rows[(call_type, distance)] = wide

    write_csv(
        tables / "latency_prediction_intervals.csv",
        [
            "context",
            "call_type",
            "distance_m",
            "npenguins",
            "behavior",
            "response_probability",
            "positive_latency_pred_s",
            "positive_latency_pi_low_s",
            "positive_latency_pi_high_s",
            "reported_latency",
            "conditioning",
        ],
        latency_rows,
    )
    intensity_fields = [
        "context",
        "call_type",
        "distance_m",
        "npenguins",
        "HeadsUp_response_probability",
        "HeadsUpDuration_conditional_pred",
        "HeadsUpDuration_pi_low",
        "HeadsUpDuration_pi_high",
        "HeadsUpDuration_reported",
        "HeadsUpDuration_unit",
        "Vocal_response_probability",
        "VocalNcalls_conditional_pred",
        "VocalNcalls_pi_low",
        "VocalNcalls_pi_high",
        "VocalNcalls_reported",
        "VocalNcalls_unit",
        "Approach_response_probability",
        "ApproachDuration_conditional_pred",
        "ApproachDuration_pi_low",
        "ApproachDuration_pi_high",
        "ApproachDuration_reported",
        "ApproachDuration_unit",
    ]
    write_csv(
        tables / "representative_intensity_predictions.csv",
        intensity_fields,
        intensity_rows.values(),
    )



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
                    "heads_up_latency_pred": latencies["HeadsUp"] if latencies["HeadsUp"] is not None else "无响应",
                    "vocal_latency_pred": latencies["Vocal"] if latencies["Vocal"] is not None else "无响应",
                    "approach_latency_pred": latencies["Approach"] if latencies["Approach"] is not None else "无响应",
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
    def read_rows(name: str) -> list[dict]:
        with (tables / name).open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def fnum(value: str) -> float:
        return float(value)

    rate_rows = read_rows("response_rate.csv")
    rate = {(r["group"], r["label"]): r for r in rate_rows}
    paired = read_rows("paired_tests.csv")
    coefs = read_rows("logistic_overall_coefficients.csv")
    lat_summary = read_rows("latency_model_summary.csv")
    intensity_metrics = read_rows("intensity_model_metrics.csv")
    reps = read_rows("representative_predictions.csv")
    anchors = read_rows("state_anchors.csv")
    contrasts = read_rows("state_anchor_contrasts.csv")
    pair_diffs = read_rows("paired_difference_ci.csv")
    intensity_summary = read_rows("intensity_summary.csv")
    latency_metrics = read_rows("latency_model_metrics.csv")
    latency_diag = read_rows("latency_residual_diagnostics.csv")

    def paired_value(test: str, metric: str) -> str:
        return next(r["value"] for r in paired if r["test"] == test and r["metric"] == metric)

    call_rate = fnum(rate[("Type", "call")]["rate"])
    ctrl_rate = fnum(rate[("Type", "control")]["rate"])
    call_ci = (
        fnum(rate[("Type", "call")]["wilson_ci_low"]),
        fnum(rate[("Type", "call")]["wilson_ci_high"]),
    )
    ctrl_ci = (
        fnum(rate[("Type", "control")]["wilson_ci_low"]),
        fnum(rate[("Type", "control")]["wilson_ci_high"]),
    )
    type_coef = next(c for c in coefs if c["term"] == "Type_call")
    coef_lines = "\n".join(
        f"| {c['term']} | {fnum(c['coefficient']):.3f} | {fnum(c['odds_ratio']):.3f} "
        f"({fnum(c['bootstrap_ci_low_or']):.2f}–{fnum(c['bootstrap_ci_high_or']):.2f}) | {c['interpretation']} |"
        for c in coefs
    )

    def lat_cell(value: str) -> str:
        return "无响应" if value in ("", "无响应") else f"{fnum(value):.2f}"

    rep_lines = "\n".join(
        f"| {r['call_type']} | {r['distance_m']} | {fnum(r['heads_up_prob']):.3f} | "
        f"{lat_cell(r['heads_up_latency_pred'])} | {fnum(r['vocal_prob']):.3f} | "
        f"{lat_cell(r['vocal_latency_pred'])} | {fnum(r['approach_prob']):.3f} | "
        f"{lat_cell(r['approach_latency_pred'])} |"
        for r in reps
        if r["call_type"] in ("flat", "mod", "tv")
    )

    anchor_map = {
        (r["call_type"], int(r["distance_m"]), r["state"]): fnum(r["probability"])
        for r in anchors
    }
    state_lines = "\n".join(
        "| "
        + " | ".join(
            [call_type, str(distance)]
            + [f"{anchor_map[(call_type, distance, state)]:.3f}" for state in STATES]
        )
        + " |"
        for call_type in ("flat", "mod", "tv", "control")
        for distance in (50, 100, 150)
    )
    contrast_max = max(contrasts, key=lambda r: abs(fnum(r["call_minus_control"])))
    intensity_lines = "\n".join(
        f"| {r['behavior']} | {r['unit']} | {r['n_positive_intensity']} | "
        f"{fnum(r['median_positive_intensity']):.2f} | "
        f"{fnum(r['q025_positive_intensity']):.2f}–{fnum(r['q975_positive_intensity']):.2f} | "
        f"{fnum(r['spearman_rho_intensity_vs_onset_latency']):.3f} | {r['onset_relation_n']} |"
        for r in intensity_summary
    )
    intensity_cv_lines = "\n".join(
        f"| {r['behavior']} | {r['metric']} | {fnum(r['mean']):.3f} | {fnum(r['std']):.3f} |"
        for r in intensity_metrics
    )
    cv_lines = "\n".join(
        f"| {r['behavior']} | {r['metric']} | {fnum(r['mean']):.3f} | {fnum(r['std']):.3f} |"
        for r in latency_metrics
        if r["component"] == "positive_latency"
    )
    diagnostic_lines = "\n".join(
        f"| {r['behavior']} | {r['n']} | {r['rank']} | {r['dof']} | "
        f"{fnum(r['residual_rmse_log']):.3f} | {fnum(r['residual_skew_log']):.3f} |"
        for r in latency_diag
    )
    pair_lines = "\n".join(
        f"| {r['metric']} | {fnum(r['estimate_call_minus_control']):.3f} | "
        f"{fnum(r['bootstrap_ci_low']):.3f}–{fnum(r['bootstrap_ci_high']):.3f} |"
        for r in pair_diffs
    )

    text = f"""# Q3 交付单：海上回放实验的行为响应建模

## 核心数值结论

- **总体响应率**：自然 call 为 {call_rate:.3f}（n={rate[("Type", "call")]["n"]}，Wilson 95% CI {call_ci[0]:.3f}–{call_ci[1]:.3f}），control 为 {ctrl_rate:.3f}（n={rate[("Type", "control")]["n"]}，{ctrl_ci[0]:.3f}–{ctrl_ci[1]:.3f}）；139 个配对 expID 的 McNemar 精确 p={fnum(paired_value("mcnemar_call_vs_control", "exact_p_value")):.3e}。
- **总体模型**：5 折 `GroupKFold(expID)` ROC-AUC={overall_metrics["auc_mean"]:.3f}±{overall_metrics["auc_std"]:.3f}，balanced accuracy={overall_metrics["balanced_accuracy_mean"]:.3f}；`Type_call` OR={fnum(type_coef["odds_ratio"]):.2f}，bootstrap 95% CI {fnum(type_coef["bootstrap_ci_low_or"]):.2f}–{fnum(type_coef["bootstrap_ci_high_or"]):.2f}。
- **8 状态联合模型**：g=8，状态字符串顺序为 HeadsUp–Vocal–Approach；样本内 accuracy={mult_metrics["in_sample_accuracy"]:.3f}，log-loss={mult_metrics["in_sample_log_loss"]:.3f}。`state_anchors.csv` 给出 Context=after、Npenguins=8、50/100/150 m、flat/mod/tv/control 的 96 个模型概率。
- **配对差**：总体 ResponseYesNo 的 call−control 差为 {fnum(next(r for r in pair_diffs if r["metric"] == "overall_response")["estimate_call_minus_control"]):.3f}，bootstrap 95% CI 为 {fnum(next(r for r in pair_diffs if r["metric"] == "overall_response")["bootstrap_ci_low"]):.3f}–{fnum(next(r for r in pair_diffs if r["metric"] == "overall_response")["bootstrap_ci_high"]):.3f}；HeadsUp/Vocal/Approach 的可估计配对差见 `paired_difference_ci.csv`。
| 配对指标 | call−control | bootstrap 95% CI |
| --- | ---: | ---: |
{pair_lines}

## 数据口径、编码与证据边界

- 数据为 {summary["n_rows"]} 行、{summary["n_expids"]} 个 expID，call/control 完全配对；Npenguins 中位数为 {summary["npenguins_median"]:.0f}，Distance 单位为 m，latency 与 duration 单位为 s，VocalNcalls 单位为次。
- 总体 logistic 和三项行为概率使用 pooled 设计：Context 参考 after，CallType 参考 tv（control 由 `Type_call=0` 表示），Distance/Npenguins 使用全样本 z 分数。系数 bootstrap、响应率 bootstrap、配对差 bootstrap 都按 expID 重抽样；验证折按 expID 分组。
- `Approach` 阳性仅 {next(r for r in lat_summary if r["behavior"] == "Approach")["n_response"]} 例；观测 8 状态计数为 000/001/010/011/100/101/110/111 = 170/1/34/5/23/3/28/14。含 Approach 的稀疏状态和 control 下未观测的靠近状态不支持稳定的单项系数显著性结论。
- 联合模型的类型间比较是条件预测对比，不是随机化处理效应；50–150 m 的 anchor 是模型外推/插值结果，不能替代该距离每个叫声类型的完整观测配对。

## 统一 8 状态 anchor 概率

下表为 `state_anchors.csv` 的宽表摘录；完整长表仍保留三位状态字符串和单一 `probability` 字段。

| CallType | Distance (m) | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{state_lines}

以自然叫声相对 control 的最大绝对 anchor 差为例，{contrast_max["call_type"]} 在 {contrast_max["distance_m"]} m 的状态 {contrast_max["state"]} 差值为 {fnum(contrast_max["call_minus_control"]):.3f}；各状态、各距离的差值见 `state_anchor_contrasts.csv`。这些概率由同一个 g=8 multinomial logistic 产生，稀疏状态的数值应作为方向性/情景化证据。

## 总体 logistic 系数

`logit(P(Response=1)) = β₀ + βᵀx`，完整系数、OR 和 expID bootstrap 区间：

| 项 | 系数 | OR (95% CI) | 解释 |
| --- | ---: | ---: | --- |
{coef_lines}

## 两部分延迟模型与正延迟预测区间

对每个行为先拟合响应概率，再在 `YesNo=1` 且 `latency>0` 的样本上拟合 `log(latency)`；NA 和 0 不进入正延迟回归。正延迟观测中位数：{", ".join(f"{r['behavior']}={fnum(r['median_observed_latency']):.1f}s" for r in lat_summary)}。`latency_prediction_intervals.csv` 给出每个代表条件的正延迟点预测及 log-scale OLS 95% prediction interval 回变换后的秒数；`reported_latency` 仍按响应概率 0.5 门槛写“无响应”。

| 条件 | 预测误差 | 均值 | SD |
| --- | --- | ---: | ---: |
{cv_lines}

| 行为 | n | rank | dof | log 残差 RMSE | log 残差偏度 |
| --- | ---: | ---: | ---: | ---: | ---: |
{diagnostic_lines}

Approach 的正延迟设计秩受 call-only 阳性样本限制；不可识别的单项参数不报告显著性。残差诊断仅描述全样本正延迟 OLS，不宣称替代混合模型或后验诊断。

## 强度统计、起始延迟关系与代表性条件

强度模型不把事后强度作为事前输入。每项强度只在对应行为已发生且强度>0 的记录上拟合 `log(intensity)`；NA 与 0 分开计数。起始延迟关系为同一响应记录中完整 onset latency 与正强度的 Spearman 关联，不是因果效应。

| 行为 | 单位 | 正强度 n | 条件中位数 | 经验 95% 区间 | Spearman rho | 关系 n |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{intensity_lines}

| 行为 | 条件强度验证误差 | 均值 | SD |
| --- | --- | ---: | ---: |
{intensity_cv_lines}

`representative_intensity_predictions.csv` 提供 after、Npenguins=8、Distance=50/100/150 m、flat/mod/tv/control 的条件强度预测、正强度预测区间、响应概率和“无响应”标签。强度数值均是“给定该行为响应”的条件预测；“无响应”不等于未感知声音刺激。

## 原有与新增口径

- 原有 `representative_predictions.csv` 字段保持兼容，继续报告三项行为概率与起始延迟；其延迟展示规则不改。
- 新增 `state_anchors.csv`：统一 g=8 模型在固定代表条件下的八状态概率，字段固定为 `call_type,distance_m,state,probability`。
- 新增 `state_anchor_contrasts.csv`、`paired_difference_ci.csv`：分别用于类型间组合概率差与配对 call−control 差区间。
- 新增 `latency_prediction_intervals.csv`、`latency_residual_diagnostics.csv`：补充正延迟预测区间、按 expID 留出误差和残差诊断。
- 新增 `intensity_summary.csv`、`intensity_coefficients.csv`、`intensity_model_metrics.csv`、`representative_intensity_predictions.csv`：补充三项强度的条件统计、可复现预测和分组验证。

## 文件索引

| 文件 | 用途 |
| --- | --- |
| `tables/state_anchors.csv` | Q4/Q3 共同使用的 g=8 条件状态概率接口 |
| `tables/state_anchor_contrasts.csv` | flat/mod/tv 相对 control 的逐状态概率差 |
| `tables/paired_difference_ci.csv` | expID 配对 call−control bootstrap 95% CI |
| `tables/latency_prediction_intervals.csv` | 正延迟点预测与 95% prediction interval |
| `tables/latency_residual_diagnostics.csv` | 正延迟 log OLS 残差诊断 |
| `tables/intensity_summary.csv` | 三项强度的条件分布与 onset 关联 |
| `tables/intensity_coefficients.csv` | 条件强度 log OLS 系数；不可识别项保留 NA |
| `tables/intensity_model_metrics.csv` | 条件强度按 expID 分组留出误差 |
| `tables/representative_intensity_predictions.csv` | 代表条件强度点预测、区间及“无响应”标签 |
| `tables/representative_predictions.csv` | 原有兼容的响应概率/起始延迟表 |
| `tables/multinomial_coefficients.csv` | g=8 统一 multinomial 系数 |
| `tables/multinomial_metrics.csv` | g=8 accuracy/log-loss |
| `figures/*.png` 与 `plot_data/*.csv` | 已有 Q3 图件及逐点坐标 |

### 边界条件与局限性

总体和行为 logistic 是 pooled 模型，未估计 expID 随机截距；multinomial 稀疏状态的系数与 anchor 概率不适合当作稳定显著性证据。正延迟区间是 log-OLS 的条件 prediction interval，不含“是否响应”的不确定性，也没有把回变换偏差校正成总体均值。强度与 onset 的相关性受响应筛选、样本量和观测机制影响；不可识别的参数不作显著性推断。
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
    paired_difference_ci(rows, tables)
    state_distribution(rows, tables, plot_data)

    overall_model, overall_metrics = overall_logistic(rows, cat, cont, y_overall, mean, std, tables)
    mult_model, mult_metrics = multinomial_model(rows, cat, cont, mean, std, tables)
    latency_models = two_part_latency(rows, cat, cont, mean, std, tables)
    intensity_models = conditional_intensity_models(rows, cat, cont, mean, std, tables)
    state_anchor_predictions(mult_model, summary["npenguins_median"], mean, std, tables)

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
    representative_condition_extensions(
        rows,
        latency_models,
        intensity_models,
        summary["npenguins_median"],
        mean,
        std,
        tables,
    )
    make_figures(tables, plot_data, figures)
    write_delivery(out, tables, summary, overall_metrics, mult_metrics, mean, std)

    print(
        f"Q3 complete: rows={summary['n_rows']} expIDs={summary['n_expids']} "
        f"AUC={overall_metrics['auc_mean']:.3f} multinomial_acc={mult_metrics['in_sample_accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
