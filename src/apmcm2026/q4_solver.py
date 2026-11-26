"""Q4 integrated acoustic-communication effectiveness assessment.

The solver consumes only derived Q2/Q3 CSV deliveries. It does not read or
write data/raw. Q2 supplies the selected log-linear fidelity curves; Q3
supplies the representative response predictions and the fitted context/group
response effects.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ModuleNotFoundError as exc:
    missing = exc.name or "a scientific Python package"
    raise RuntimeError(
        "Q4 requires numpy and matplotlib. Use the repository .venv runtime "
        "with `MPLCONFIGDIR=/tmp/apmcm-mpl PYTHONPATH=src "
        ".venv/bin/python -m apmcm2026.q4_solver`."
    ) from exc


CALL_TYPES = ("flat", "mod", "tv")
CONTEXTS = ("after", "commuting", "searching")
DISTANCE_MIN_M = 4.0
DISTANCE_MAX_M = 256.0
INDEX_THRESHOLD = 0.5
DEFAULT_WEIGHTS = (0.45, 0.40, 0.15)  # fidelity, behavior, context
RESPONSE_RATIO_LEVELS = (0.25, 0.50, 0.75, 1.00)
FIDELITY_THRESHOLDS = (0.50, 0.60, 0.70)
NOISE_DECLINES = (0.00, 0.05, 0.10, 0.20)
GROUP_ANCHOR = 8.0
GROUP_SD_FROM_Q3_DELIVERY = 9.6
GROUP_LOGIT_COEFFICIENT = -0.5352340009540661

# These are the selected Q2 log-linear fits: F(d) = a - b log(d / 4).
DEFAULT_FIDELITY_PARAMS = {
    "flat": (0.8962632692648418, 0.15139381087744533),
    "mod": (0.8999230292129508, 0.11765913078112811),
    "tv": (0.8129643193991041, 0.08771243466821532),
}

# Fallback anchors are the exact values in Q3's delivered representative table.
# The pipeline replaces them with the CSV values before producing outputs.
DEFAULT_RESPONSE_ANCHORS = {
    "flat": ((50.0, 0.6603198915796833), (100.0, 0.6270368517685444), (150.0, 0.5925051594979448)),
    "mod": ((50.0, 0.6912242434894871), (100.0, 0.6594074193744438), (150.0, 0.6260856003071384)),
    "tv": ((50.0, 0.6946766541954512), (100.0, 0.6630421554440277), (150.0, 0.6298763406963883)),
}
DEFAULT_CONTEXT_COEFFICIENTS = {
    "after": 0.0,
    "commuting": -0.17274419924787632,
    "searching": 0.4898460978145342,
}

WEIGHT_SCENARIOS = {
    "default": DEFAULT_WEIGHTS,
    "equal": (1 / 3, 1 / 3, 1 / 3),
    "fidelity_heavy": (0.60, 0.30, 0.10),
    "behavior_heavy": (0.30, 0.60, 0.10),
    "context_heavy": (0.35, 0.35, 0.30),
}


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _logit(probability: float) -> float:
    p = float(np.clip(probability, 1e-9, 1.0 - 1e-9))
    return math.log(p / (1.0 - p))


def _expit(value: float) -> float:
    if value >= 0.0:
        e = math.exp(-value)
        return 1.0 / (1.0 + e)
    e = math.exp(value)
    return e / (1.0 + e)


def geometric_index(
    fidelity: float,
    response_probability: float,
    context_reliability: float,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
) -> float:
    """Return the weighted geometric communication-effectiveness index."""
    w = np.asarray(weights, dtype=float)
    terms = np.asarray(
        [_clip01(fidelity), _clip01(response_probability), _clip01(context_reliability)],
        dtype=float,
    )
    return float(np.exp(np.dot(w, np.log(np.maximum(terms, 1e-12)))))


def _fit_logit_line(anchors: Sequence[tuple[float, float]]) -> tuple[float, float]:
    distances = np.asarray([row[0] for row in anchors], dtype=float)
    logits = np.asarray([_logit(row[1]) for row in anchors], dtype=float)
    slope, intercept = np.polyfit(distances, logits, 1)
    return float(intercept), float(slope)


def _context_factors(context_coefficients: Mapping[str, float]) -> dict[str, float]:
    odds = {context: math.exp(float(context_coefficients[context])) for context in CONTEXTS}
    maximum = max(odds.values())
    return {context: odds[context] / maximum for context in CONTEXTS}


def _default_response_models() -> dict[str, tuple[float, float]]:
    return {call_type: _fit_logit_line(anchors) for call_type, anchors in DEFAULT_RESPONSE_ANCHORS.items()}


def fidelity_value(
    call_type: str,
    distance_m: float,
    fidelity_params: Mapping[str, Sequence[float]] = DEFAULT_FIDELITY_PARAMS,
    fidelity_decline: float = 0.0,
) -> float:
    """Evaluate the selected Q2 log-linear curve with an optional global decline."""
    a, b = fidelity_params[call_type]
    baseline = float(a) - float(b) * math.log(float(distance_m) / DISTANCE_MIN_M)
    return _clip01((1.0 - fidelity_decline) * baseline)


def response_probability(
    call_type: str,
    group_size: float,
    distance_m: float,
    context: str,
    response_ratio: float = 1.0,
    response_models: Mapping[str, Sequence[float]] | None = None,
    context_coefficients: Mapping[str, float] = DEFAULT_CONTEXT_COEFFICIENTS,
) -> float:
    """Evaluate the Q3 response model anchored to delivered predictions.

    The three Q3 representative predictions at 50/100/150 m are fitted in
    logit-distance space. Group size and context effects then use the delivered
    Q3 logistic coefficients. This is model interpolation/extrapolation, not
    a claim of continuous observations.
    """
    models = response_models or _default_response_models()
    intercept, slope = models[call_type]
    log_odds = (
        float(intercept)
        + float(slope) * float(distance_m)
        + GROUP_LOGIT_COEFFICIENT * (float(group_size) - GROUP_ANCHOR) / GROUP_SD_FROM_Q3_DELIVERY
        + float(context_coefficients[context])
    )
    return _clip01(float(response_ratio) * _expit(log_odds))


def _radius_score(
    call_type: str,
    distance_m: float,
    group_size: float,
    context: str,
    fidelity_threshold: float,
    fidelity_decline: float,
    response_ratio: float,
    index_threshold: float,
    weights: Sequence[float],
    fidelity_params: Mapping[str, Sequence[float]],
    response_models: Mapping[str, Sequence[float]],
    context_coefficients: Mapping[str, float],
    context_reliability: Mapping[str, float],
) -> tuple[float, float, float, float]:
    fidelity = fidelity_value(call_type, distance_m, fidelity_params, fidelity_decline)
    response = response_probability(
        call_type,
        group_size,
        distance_m,
        context,
        response_ratio,
        response_models,
        context_coefficients,
    )
    context_value = float(context_reliability[context])
    index = geometric_index(fidelity, response, context_value, weights)
    gate_margin = min(fidelity - fidelity_threshold, index - index_threshold)
    return fidelity, response, index, gate_margin


def _largest_passing_radius(score_function) -> float:
    low = DISTANCE_MIN_M
    high = DISTANCE_MAX_M
    low_score = float(score_function(low))
    high_score = float(score_function(high))
    if low_score < 0.0:
        return 0.0
    if high_score >= 0.0:
        return high
    for _ in range(80):
        middle = (low + high) / 2.0
        if float(score_function(middle)) >= 0.0:
            low = middle
        else:
            high = middle
    return low


def effective_radius(
    call_type: str,
    npenguins: float,
    context: str,
    fidelity_threshold: float,
    fidelity_decline: float,
    response_ratio: float,
    index_threshold: float = INDEX_THRESHOLD,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    fidelity_params: Mapping[str, Sequence[float]] = DEFAULT_FIDELITY_PARAMS,
    response_models: Mapping[str, Sequence[float]] | None = None,
    context_coefficients: Mapping[str, float] = DEFAULT_CONTEXT_COEFFICIENTS,
) -> dict[str, float | str]:
    """Find the largest radius satisfying both independent Q2/Q4 gates."""
    models = response_models or _default_response_models()
    reliability = _context_factors(context_coefficients)

    def score_at(distance_m: float) -> tuple[float, float, float]:
        fidelity, response, index, _ = _radius_score(
            call_type,
            distance_m,
            npenguins,
            context,
            fidelity_threshold,
            fidelity_decline,
            response_ratio,
            index_threshold,
            weights,
            fidelity_params,
            models,
            context_coefficients,
            reliability,
        )
        return fidelity, response, index

    fidelity_radius = _largest_passing_radius(
        lambda distance_m: score_at(distance_m)[0] - fidelity_threshold
    )
    index_radius = _largest_passing_radius(
        lambda distance_m: score_at(distance_m)[2] - index_threshold
    )
    radius = min(fidelity_radius, index_radius)
    if radius == 0.0:
        evaluation_distance = DISTANCE_MIN_M
        status = "below_index_or_fidelity_gate_at_4m"
    elif radius >= DISTANCE_MAX_M:
        evaluation_distance = DISTANCE_MAX_M
        status = "right_censored_at_256m"
    else:
        evaluation_distance = radius
        status = "interior_root"
    fidelity, response, index = score_at(evaluation_distance)
    return {
        "radius_m": float(radius),
        "fidelity_only_radius_m": float(fidelity_radius),
        "index_only_radius_m": float(index_radius),
        "evaluation_distance_m": float(evaluation_distance),
        "fidelity_at_evaluation": float(fidelity),
        "response_probability_at_evaluation": float(response),
        "index_at_evaluation": float(index),
        "expected_response_n": float(npenguins * response),
        "radius_status": status,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _load_inputs(root: Path) -> dict[str, object]:
    q2_tables = root / "outputs" / "q2" / "tables"
    q3_tables = root / "outputs" / "q3" / "tables"

    fit_rows = _read_csv(q2_tables / "model_fit_metrics.csv")
    fidelity_params: dict[str, tuple[float, float]] = {}
    for call_type in CALL_TYPES:
        selected = [
            row
            for row in fit_rows
            if row["call_type"] == call_type
            and row["model"] == "log_linear"
            and row["selected"] == "yes"
        ]
        fidelity_params[call_type] = (
            float(next(row["value"] for row in selected if row["parameter"] == "p1")),
            float(next(row["value"] for row in selected if row["parameter"] == "p2")),
        )

    weight_rows = _read_csv(q2_tables / "weights.csv")
    critic_weights = tuple(
        float(row["weight"])
        for row in weight_rows
        if row["scenario"] == "critic"
    )
    if len(critic_weights) != 3:
        critic_weights = DEFAULT_WEIGHTS

    coefficient_rows = _read_csv(q3_tables / "logistic_overall_coefficients.csv")
    coefficients = {row["term"]: float(row["coefficient"]) for row in coefficient_rows}
    context_coefficients = {
        "after": 0.0,
        "commuting": coefficients["Context_commuting"],
        "searching": coefficients["Context_searching"],
    }

    representative_rows = _read_csv(q3_tables / "representative_predictions.csv")
    response_anchors: dict[str, tuple[tuple[float, float], ...]] = {}
    for call_type in CALL_TYPES:
        response_anchors[call_type] = tuple(
            (
                float(row["distance_m"]),
                float(row["overall_response_prob"]),
            )
            for row in representative_rows
            if row["call_type"] == call_type
        )
    response_models = {
        call_type: _fit_logit_line(response_anchors[call_type])
        for call_type in CALL_TYPES
    }

    summary_rows = _read_csv(q3_tables / "data_summary.csv")
    summary = {row["metric"]: row["value"] for row in summary_rows}
    return {
        "fidelity_params": fidelity_params,
        "critic_weights": critic_weights,
        "context_coefficients": context_coefficients,
        "context_reliability": _context_factors(context_coefficients),
        "response_anchors": response_anchors,
        "response_models": response_models,
        "npenguins_median": float(summary["npenguins_median"]),
        "q3_distance_min": float(summary["distance_min"]),
        "q3_distance_max": float(summary["distance_max"]),
    }


def _scenario_row(
    call_type: str,
    scenario: str,
    threshold: float,
    decline: float,
    ratio: float,
    group_size: float,
    context: str,
    weights: Sequence[float],
    inputs: Mapping[str, object],
) -> dict[str, object]:
    result = effective_radius(
        call_type=call_type,
        npenguins=group_size,
        context=context,
        fidelity_threshold=threshold,
        fidelity_decline=decline,
        response_ratio=ratio,
        index_threshold=INDEX_THRESHOLD,
        weights=weights,
        fidelity_params=inputs["fidelity_params"],
        response_models=inputs["response_models"],
        context_coefficients=inputs["context_coefficients"],
    )
    return {
        "scenario": scenario,
        "call_type": call_type,
        "npenguins": group_size,
        "context": context,
        "fidelity_threshold": threshold,
        "fidelity_decline": decline,
        "response_ratio": ratio,
        "index_threshold": INDEX_THRESHOLD,
        "w_fidelity": weights[0],
        "w_behavior": weights[1],
        "w_context": weights[2],
        **result,
    }


def _rank_rows(rows: Sequence[Mapping[str, object]], analysis: str, factor: str) -> list[dict[str, object]]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["scenario"]), []).append(row)
    output: list[dict[str, object]] = []
    for scenario, scenario_rows in grouped.items():
        ordered = sorted(scenario_rows, key=lambda row: (-float(row["radius_m"]), str(row["call_type"])))
        for rank, row in enumerate(ordered, 1):
            output.append(
                {
                    "analysis": analysis,
                    "factor": factor,
                    "scenario": scenario,
                    "call_type": row["call_type"],
                    "rank": rank,
                    "radius_m": row["radius_m"],
                }
            )
    return output


def _build_tables(root: Path, inputs: Mapping[str, object]) -> dict[str, list[dict[str, object]]]:
    tables = root / "outputs" / "q4" / "tables"
    group_size = float(inputs["npenguins_median"])
    context = "after"
    critic_weights = tuple(inputs["critic_weights"])

    typical_rows = [
        _scenario_row(
            call_type,
            "baseline",
            0.5,
            0.0,
            1.0,
            group_size,
            context,
            DEFAULT_WEIGHTS,
            inputs,
        )
        for call_type in CALL_TYPES
    ]
    _write_csv(tables / "typical_radii.csv", list(typical_rows[0]), typical_rows)

    ratio_rows = [
        _scenario_row(
            call_type,
            f"r={ratio:.2f}",
            0.5,
            0.0,
            ratio,
            group_size,
            context,
            DEFAULT_WEIGHTS,
            inputs,
        )
        for ratio in RESPONSE_RATIO_LEVELS
        for call_type in CALL_TYPES
    ]
    _write_csv(tables / "response_ratio_sensitivity.csv", list(ratio_rows[0]), ratio_rows)

    threshold_rows = [
        _scenario_row(
            call_type,
            f"theta_F={threshold:.1f}",
            threshold,
            0.0,
            1.0,
            group_size,
            context,
            DEFAULT_WEIGHTS,
            inputs,
        )
        for threshold in FIDELITY_THRESHOLDS
        for call_type in CALL_TYPES
    ]
    _write_csv(tables / "threshold_sensitivity.csv", list(threshold_rows[0]), threshold_rows)

    noise_rows = [
        _scenario_row(
            call_type,
            f"decline={decline:.0%}",
            0.5,
            decline,
            1.0,
            group_size,
            context,
            DEFAULT_WEIGHTS,
            inputs,
        )
        for decline in NOISE_DECLINES
        for call_type in CALL_TYPES
    ]
    _write_csv(tables / "noise_sensitivity.csv", list(noise_rows[0]), noise_rows)

    weight_rows: list[dict[str, object]] = []
    for scenario, weights in WEIGHT_SCENARIOS.items():
        weight_rows.extend(
            _scenario_row(
                call_type,
                f"weights={scenario}",
                0.5,
                0.0,
                1.0,
                group_size,
                context,
                weights,
                inputs,
            )
            for call_type in CALL_TYPES
        )
    _write_csv(tables / "weight_sensitivity.csv", list(weight_rows[0]), weight_rows)

    ranking_rows = (
        _rank_rows(threshold_rows, "fidelity_threshold", "theta_F")
        + _rank_rows(noise_rows, "noise_decline", "decline")
        + _rank_rows(weight_rows, "index_weights", "weights")
    )
    _write_csv(
        tables / "ranking_stability.csv",
        ["analysis", "factor", "scenario", "call_type", "rank", "radius_m"],
        ranking_rows,
    )

    model_rows: list[dict[str, object]] = []
    for call_type in CALL_TYPES:
        a, b = inputs["fidelity_params"][call_type]
        intercept, slope = inputs["response_models"][call_type]
        model_rows.append(
            {
                "call_type": call_type,
                "fidelity_model": "log_linear",
                "fidelity_a_at_4m": a,
                "fidelity_b": b,
                "response_model": "logit-linear fit to Q3 representative predictions",
                "response_logit_intercept": intercept,
                "response_logit_distance_slope": slope,
                "q3_anchor_distances_m": "50;100;150",
                "q3_distance_domain_m": f"{inputs['q3_distance_min']:.1f};{inputs['q3_distance_max']:.1f}",
                "q2_distance_domain_m": "4;256",
            }
        )
    _write_csv(
        tables / "model_inputs.csv",
        list(model_rows[0]),
        model_rows,
    )

    context_rows = [
        {
            "context": context,
            "q3_context_logit_effect": inputs["context_coefficients"][context],
            "normalized_context_reliability": inputs["context_reliability"][context],
            "interpretation": "Q3 context effect normalized by maximum observed context odds",
        }
        for context in CONTEXTS
    ]
    _write_csv(tables / "context_factors.csv", list(context_rows[0]), context_rows)

    anchor_rows: list[dict[str, object]] = []
    for call_type in CALL_TYPES:
        intercept, slope = inputs["response_models"][call_type]
        for distance, probability in inputs["response_anchors"][call_type]:
            anchor_rows.append(
                {
                    "call_type": call_type,
                    "distance_m": distance,
                    "q3_overall_response_probability": probability,
                    "fitted_logit_intercept": intercept,
                    "fitted_logit_distance_slope": slope,
                    "role": "delivered model prediction anchor, not continuous observation",
                }
            )
    _write_csv(tables / "q3_response_anchors.csv", list(anchor_rows[0]), anchor_rows)

    return {
        "typical": typical_rows,
        "ratio": ratio_rows,
        "threshold": threshold_rows,
        "noise": noise_rows,
        "weight": weight_rows,
        "ranking": ranking_rows,
    }


def _build_plot_data(root: Path, inputs: Mapping[str, object], table_rows: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    plot_data = root / "outputs" / "q4" / "plot_data"
    group_size = float(inputs["npenguins_median"])
    context = "after"
    profile_rows: list[dict[str, object]] = []
    for call_type in CALL_TYPES:
        for distance in np.geomspace(DISTANCE_MIN_M, DISTANCE_MAX_M, 120):
            fidelity, response, index, _ = _radius_score(
                call_type,
                float(distance),
                group_size,
                context,
                0.5,
                0.0,
                1.0,
                INDEX_THRESHOLD,
                DEFAULT_WEIGHTS,
                inputs["fidelity_params"],
                inputs["response_models"],
                inputs["context_coefficients"],
                inputs["context_reliability"],
            )
            profile_rows.append(
                {
                    "call_type": call_type,
                    "distance_m": distance,
                    "fidelity_F": fidelity,
                    "response_B": response,
                    "context_C": inputs["context_reliability"][context],
                    "index_I": index,
                    "expected_response_n": group_size * response,
                    "fidelity_threshold": 0.5,
                    "index_threshold": INDEX_THRESHOLD,
                }
            )
    _write_csv(
        plot_data / "index_profiles.csv",
        list(profile_rows[0]),
        profile_rows,
    )

    sensitivity_rows: list[dict[str, object]] = []
    for analysis, key in (
        ("response_ratio", "ratio"),
        ("fidelity_threshold", "threshold"),
        ("noise_decline", "noise"),
    ):
        for row in table_rows[key]:
            sensitivity_rows.append(
                {
                    "analysis": analysis,
                    "scenario": row["scenario"],
                    "call_type": row["call_type"],
                    "radius_m": row["radius_m"],
                    "expected_response_n": row["expected_response_n"],
                    "fidelity_threshold": row["fidelity_threshold"],
                    "fidelity_decline": row["fidelity_decline"],
                    "response_ratio": row["response_ratio"],
                }
            )
    _write_csv(
        plot_data / "sensitivity_profiles.csv",
        list(sensitivity_rows[0]),
        sensitivity_rows,
    )

    _write_csv(
        plot_data / "ranking_profiles.csv",
        list(table_rows["ranking"][0]),
        table_rows["ranking"],
    )


def _make_figures(root: Path) -> None:
    plot_data = root / "outputs" / "q4" / "plot_data"
    figures = root / "outputs" / "q4" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    profiles = _read_csv(plot_data / "index_profiles.csv")
    sensitivity = _read_csv(plot_data / "sensitivity_profiles.csv")
    rankings = _read_csv(plot_data / "ranking_profiles.csv")

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for call_type in CALL_TYPES:
        subset = [row for row in profiles if row["call_type"] == call_type]
        ax.plot(
            [float(row["distance_m"]) for row in subset],
            [float(row["index_I"]) for row in subset],
            label=call_type,
        )
    ax.axhline(INDEX_THRESHOLD, color="black", linestyle="--", linewidth=1, label="index threshold")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Distance (m; Q2 model domain 4–256 m)")
    ax.set_ylabel("Communication effectiveness index I")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_title("Integrated acoustic communication index")
    fig.tight_layout()
    fig.savefig(figures / "index_profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4))
    for ax, analysis, title in zip(
        axes,
        ("response_ratio", "fidelity_threshold", "noise_decline"),
        ("Response proportion r", "Fidelity threshold", "Global fidelity decline"),
    ):
        subset = [row for row in sensitivity if row["analysis"] == analysis]
        scenarios = []
        for row in subset:
            if row["scenario"] not in scenarios:
                scenarios.append(row["scenario"])
        x = np.arange(len(scenarios))
        for call_type in CALL_TYPES:
            values = []
            for scenario in scenarios:
                row = next(row for row in subset if row["scenario"] == scenario and row["call_type"] == call_type)
                values.append(float(row["radius_m"]))
            ax.plot(x, values, marker="o", label=call_type)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Radius (m)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figures / "sensitivity_radii.png", dpi=180)
    plt.close(fig)

    default_rankings = [row for row in rankings if row["analysis"] == "fidelity_threshold"]
    scenarios = []
    for row in default_rankings:
        if row["scenario"] not in scenarios:
            scenarios.append(row["scenario"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    offsets = {"flat": -0.2, "mod": 0.0, "tv": 0.2}
    colors = {"flat": "C0", "mod": "C1", "tv": "C2"}
    for call_type in CALL_TYPES:
        subset = [row for row in default_rankings if row["call_type"] == call_type]
        ax.scatter(
            [i + offsets[call_type] for i, _ in enumerate(scenarios)],
            [float(row["rank"]) for row in subset],
            label=call_type,
            color=colors[call_type],
            s=55,
        )
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels(scenarios)
    ax.set_yticks((1, 2, 3))
    ax.set_ylabel("Rank (1 = longest effective radius)")
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.set_title("Ranking under fidelity-threshold scenarios")
    fig.tight_layout()
    fig.savefig(figures / "ranking_stability.png", dpi=180)
    plt.close(fig)


def _fmt(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _write_delivery(root: Path, inputs: Mapping[str, object], table_rows: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    out = root / "outputs" / "q4"
    tables = out / "tables"
    plot_data = out / "plot_data"
    typical = table_rows["typical"]
    threshold = table_rows["threshold"]
    noise = table_rows["noise"]
    ratio = table_rows["ratio"]
    weight = table_rows["weight"]

    typical_by_call = {row["call_type"]: row for row in typical}
    default_threshold_rows = [row for row in threshold if row["fidelity_threshold"] == 0.5]
    threshold_by_scenario = {}
    for row in threshold:
        threshold_by_scenario.setdefault(str(row["scenario"]), []).append(row)
    noise_by_scenario = {}
    for row in noise:
        noise_by_scenario.setdefault(str(row["scenario"]), []).append(row)

    threshold_order = []
    for scenario, rows in threshold_by_scenario.items():
        ordered = sorted(rows, key=lambda row: -float(row["radius_m"]))
        threshold_order.append((scenario, ">".join(str(row["call_type"]) for row in ordered)))
    noise_order = []
    for scenario, rows in noise_by_scenario.items():
        ordered = sorted(rows, key=lambda row: -float(row["radius_m"]))
        noise_order.append((scenario, ">".join(str(row["call_type"]) for row in ordered)))

    model_lines = []
    for call_type in CALL_TYPES:
        a, b = inputs["fidelity_params"][call_type]
        intercept, slope = inputs["response_models"][call_type]
        model_lines.append(
            f"| {call_type} | {a:.6f} | {b:.6f} | {intercept:.6f} | {slope:.6f} |"
        )

    typical_lines = []
    for call_type in CALL_TYPES:
        row = typical_by_call[call_type]
        typical_lines.append(
            f"| {call_type} | {_fmt(row['radius_m'], 1)} | {_fmt(row['fidelity_only_radius_m'], 1)} | "
            f"{_fmt(row['index_only_radius_m'], 1)} | {_fmt(row['expected_response_n'], 2)} | "
            f"{_fmt(row['fidelity_at_evaluation'], 3)} | {_fmt(row['response_probability_at_evaluation'], 3)} | "
            f"{_fmt(row['index_at_evaluation'], 3)} | {row['radius_status']} |"
        )

    threshold_lines = []
    for scenario, _ in threshold_order:
        rows = threshold_by_scenario[scenario]
        threshold_lines.extend(
            f"| {scenario} | {row['call_type']} | {_fmt(row['radius_m'], 1)} | {_fmt(row['expected_response_n'], 2)} |"
            for row in sorted(rows, key=lambda row: CALL_TYPES.index(str(row["call_type"])))
        )

    noise_lines = []
    for scenario, _ in noise_order:
        rows = noise_by_scenario[scenario]
        noise_lines.extend(
            f"| {scenario} | {row['call_type']} | {_fmt(row['radius_m'], 1)} | {_fmt(row['expected_response_n'], 2)} |"
            for row in sorted(rows, key=lambda row: CALL_TYPES.index(str(row["call_type"])))
        )

    ratio_lines = []
    for ratio_value in RESPONSE_RATIO_LEVELS:
        rows = [row for row in ratio if float(row["response_ratio"]) == ratio_value]
        ratio_lines.extend(
            f"| {ratio_value:.2f} | {row['call_type']} | {_fmt(row['radius_m'], 1)} | {_fmt(row['expected_response_n'], 2)} |"
            for row in rows
        )

    weight_lines = []
    for scenario in WEIGHT_SCENARIOS:
        rows = [row for row in weight if row["scenario"] == f"weights={scenario}"]
        ordered = sorted(rows, key=lambda row: -float(row["radius_m"]))
        radius_values = ",".join(f"{float(row['radius_m']):.1f}" for row in ordered)
        weight_lines.append(
            f"| {scenario} | {','.join(str(row['call_type']) for row in ordered)} | "
            f"{_fmt(ordered[0]['radius_m'], 1)} | {radius_values} |"
        )

    table_descriptions = {
        "context_factors.csv": "Context 的 Q3 logit 效应与按最大观察情境赔率归一化后的 C(s)",
        "model_inputs.csv": "Q2 对数线性保真度参数与 Q3 代表性预测的 logit-距离拟合参数",
        "noise_sensitivity.csv": "全距离保真度下降 0/5/10/20% 时的半径与预期响应个体数",
        "q3_response_anchors.csv": "Q3 交付代表性预测作为 logit-距离模型锚点；不是连续观测",
        "ranking_stability.csv": "阈值、噪声和权重情景下三类叫声的半径名次",
        "response_ratio_sensitivity.csv": "响应个体比例 r=0.25/0.5/0.75/1.0 的半径与预期响应数",
        "threshold_sensitivity.csv": "识别保真度阈值 theta_F=0.5/0.6/0.7 的半径与预期响应数",
        "typical_radii.csv": "g=8、Context=after、r=1、theta_F=0.5、I*=0.5 的典型结果",
        "weight_sensitivity.csv": "五组 I_c 权重情景下的半径与排名",
    }
    table_index = "\n".join(
        f"| `tables/{path.name}` | {table_descriptions.get(path.name, 'Q4 汇总表')} |"
        for path in sorted(tables.glob("*.csv"))
    )
    plot_descriptions = {
        "index_profiles.csv": "距离横轴；F(d)、B(d)、C(s)、I(d) 与预期响应数",
        "ranking_profiles.csv": "情景横轴；三类叫声有效半径名次",
        "sensitivity_profiles.csv": "阈值、噪声和响应比例情景的半径及预期响应数",
    }
    plot_index = "\n".join(
        f"| `plot_data/{path.name}` | {plot_descriptions.get(path.name, 'Q4 作图坐标')} |"
        for path in sorted(plot_data.glob("*.csv"))
    )

    critic = inputs["critic_weights"]
    context_factors = inputs["context_reliability"]
    text = fr"""# Q4 交付单：海上声学通信效能评估与保护情景分析

## 核心数值结论

- **典型条件**：在 `Npenguins=8`、`Context=after`、`r=1`、识别保真度阈值 `theta_F=0.5`、指数阈值 `I*=0.5` 下，三类叫声有效半径为 flat={_fmt(typical_by_call['flat']['radius_m'], 1)} m、mod={_fmt(typical_by_call['mod']['radius_m'], 1)} m、tv={_fmt(typical_by_call['tv']['radius_m'], 1)} m，排名为 `{'>'.join(sorted(CALL_TYPES, key=lambda c: -float(typical_by_call[c]['radius_m'])) )}`。
- **典型响应规模**：对应半径处单次刺激预期响应个体数为 flat={_fmt(typical_by_call['flat']['expected_response_n'], 2)}、mod={_fmt(typical_by_call['mod']['expected_response_n'], 2)}、tv={_fmt(typical_by_call['tv']['expected_response_n'], 2)}；这是 `8×B` 的模型期望，不是观测计数。
- **阈值效应**：`theta_F` 从 0.5 提高到 0.6/0.7 后，半径由 Q2 保真度门槛主导；排名分别为 `{threshold_order[0][1]}`、`{threshold_order[1][1]}`、`{threshold_order[2][1]}`（见 `tables/threshold_sensitivity.csv`）。
- **噪声效应**：在 `theta_F=0.5` 下，全距离保真度下降 5%/10%/20% 会压缩半径；对应三类排名分别为 `{noise_order[1][1]}`、`{noise_order[2][1]}`、`{noise_order[3][1]}`。
- **响应比例效应**：外部响应比例 `r=0.25` 时三类叫声在 4 m 处即未达到 `I*=0.5`；`r=0.50/0.75/1.00` 的半径和预期响应数见 `tables/response_ratio_sensitivity.csv`，用于区分“群体可响应比例”与声音传播本身。

## 综合指数、归一化与权重

将 Q2 保真度、Q3 行为响应和情境可靠性写成三个 `[0,1]` 分量：

\[
F_c(d;\delta)=\operatorname{{clip}}\left((1-\delta)[a_c-b_c\ln(d/4)],0,1\right),
\]
\[
B_c(g,d,s;r)=\operatorname{{clip}}\left(r\,\operatorname{{logit}}^{{-1}}\left[\alpha_c+\beta_cd+\beta_g\frac{{g-8}}{{9.6}}+\eta_s\right],0,1\right),
\]
\[
C(s)=\frac{{\exp(\eta_s)}}{{\max_{{s'\in\{{after,commuting,searching\}}}}\exp(\eta_{{s'}})}},
\]
\[
I_c(d,g,s)=F_c(d;\delta)^{{w_F}}B_c(g,d,s;r)^{{w_B}}C(s)^{{w_C}},
\qquad w_F+w_B+w_C=1.
\]

默认使用 `w_F=0.45`、`w_B=0.40`、`w_C=0.15`，和为 1。Q2 的 `F_c` 已先以 CRITIC 权重 `({critic[0]:.4f}, {critic[1]:.4f}, {critic[2]:.4f})` 合并三类相关性指标；Q4 权重只作用于 `F/B/C` 三个生态分量。几何平均避免某一分量接近 0 时被其他分量完全补偿：`F` 表示信号仍可被识别的保真度，`B` 表示至少出现一种可观察行为组合（Q3 的总体 ResponseYesNo/组合概率代理），`C` 表示情境对通信可靠性的相对支持程度。高 `w_F` 反映海上远距离通信首先受信号退化限制；`w_B` 保留生态上可观察的行为证据；`w_C` 较低，因为 Q3 情境效应不确定性高于传播曲线。

`C(after)={context_factors['after']:.3f}`、`C(commuting)={context_factors['commuting']:.3f}`、`C(searching)={context_factors['searching']:.3f}`，按三种已观察情境的相对赔率归一化。`I* = 0.5` 是综合效能门槛；`theta_F` 是独立的识别保真度硬门槛。有效半径定义为：

\[
R_c=\sup\{{d\in[4,256]:F_c(d;\delta)\ge\theta_F\ \text{{且}}\ I_c(d,g,s)\ge I^*\}}.
\]

## Q2/Q3 模型衔接与距离口径

Q2 三类叫声均采用 AICc 选出的对数线性模型；参数和 Q3 response anchors 在 `tables/model_inputs.csv`、`tables/q3_response_anchors.csv`。Q3 `representative_predictions.csv` 的 50/100/150 m 预测先在 logit(probability)-distance 空间拟合直线，再作为模型函数插值或外推；没有把三个离散预测点宣称为连续观测。Q2 的共同保真度模型域为 4–256 m，Q3 观测距离域为 5–200 m，Q3 50–150 m 代表性预测用于响应曲线锚定。因此 4–50 m 和 150–256 m 属于模型插值/外推，超过 256 m 不纳入有效半径搜索；`right_censored_at_256m` 会在表中标出。

Q3 群体规模效应使用交付 logistic 系数 `beta_g=-0.535234`，以 `g=8` 为锚点、标准差 9.6；情境效应用交付系数 `eta_commuting=-0.172744`、`eta_searching=0.489846`。典型条件固定 `g=8` 与 `after`，不是对所有海况的平均预测。

| 叫声 | Q2 `a_c` | Q2 `b_c` | Q3 `alpha_c` | Q3 `beta_c` (每 m) |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(model_lines)}


### 典型半径与响应数

| 叫声 | 综合有效半径 (m) | F-only 半径 (m) | I-only 半径 (m) | 预期响应个体数 | 半径处 F | 半径处 B | 半径处 I | 求根状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(typical_lines)}

## 响应比例敏感性

`r` 是外部可响应个体比例乘子，定义为 `B_{{Q3}}=r×B_{{Q3,base}}`；它不重新拟合 Q3 logistic。预期响应数为 `g×B_{{Q3}}`。

| r | 叫声 | 有效半径 (m) | 预期响应个体数 |
| ---: | --- | ---: | ---: |
{chr(10).join(ratio_lines)}

## 识别阈值敏感性

| theta_F 情景 | 叫声 | 有效半径 (m) | 预期响应个体数 |
| --- | --- | ---: | ---: |
{chr(10).join(threshold_lines)}

## 噪声/恶劣海况敏感性

`delta` 使所有距离的 Q2 综合保真度乘以 `1-delta`；它是全距离比例衰减假设，不等同于重新采样环境噪声。

| 情景 | 叫声 | 有效半径 (m) | 预期响应个体数 |
| --- | --- | ---: | ---: |
{chr(10).join(noise_lines)}

## 权重与排名稳定性

| 权重情景 | 半径排名 | 排名顺序对应半径 (m) |
| --- | --- | ---: |
{chr(10).join(weight_lines)}

阈值、噪声和权重情景的逐叫声名次在 `tables/ranking_stability.csv`。对 `theta_F` 0.5/0.6/0.7，排名依次为 `{'; '.join(f'{s}: {o}' for s,o in threshold_order)}`；对 0/5/10/20% 保真度下降，排名依次为 `{'; '.join(f'{s}: {o}' for s,o in noise_order)}`。

权重敏感性中的 `fidelity_only_radius_m` 是硬门槛半径，`index_only_radius_m` 是只施加 `I*` 的半径；典型默认条件下前者分别为 54.8/119.7/141.8 m，后者为 115.0/237.8/256.0 m（tv 达到搜索上限）。因此默认交付的综合有效半径由两道门槛的较小者决定；权重变化主要改变 `I-only` 半径，未改变典型条件下由保真度门槛控制的最终半径。

## 文件索引与作图指南

### 表格

| 文件 | 内容 |
| --- | --- |
{table_index}

### 作图坐标

| 文件 | 横纵轴与推荐图表 |
| --- | --- |
{plot_index}

### 图像

- `figures/index_profiles.png`：距离-综合指数曲线，带 `I*=0.5`。
- `figures/sensitivity_radii.png`：响应比例、识别阈值和噪声衰减的半径曲线。
- `figures/ranking_stability.png`：识别阈值情景下的排名散点。

## 结果解释、未来实验与保护建议

Q4 指数把“信号仍像不像”“是否出现可观察响应”“情境是否支持通信”放在同一尺度，但不把响应当作感知的充分条件。Q3 已显示 Approach 阳性仅 23 例，代表性表中靠近概率在多数条件下低于 0.5；因此半径附近的预期响应主要由总体响应概率而非靠近行为决定。

未来回放实验建议：

1. 在每个叫声类型×距离×Context×群体规模单元增加重复，并把船噪声、风浪、海况和播放声压级同步记录；适用条件是仍能保持播放设备校准和个体身份/重复实验可追踪。
2. 采用按 `expID` 配对的层级 logistic 或混合效应模型，报告个体/群体随机效应；这能处理当前 pooled logistic 可能低估相关性的风险，但需要更多独立实验单元。
3. 对 8 状态组合预先注册最小样本门槛，并分别报告“至少一种行为”“发声”“靠近”三类终点，避免稀有靠近状态主导综合结论。
4. 在 4–256 m 内增加距离层级和重复录音，尤其补足 Q3 的 200–256 m 与 Q2/Q3 交叠边界；用独立海况留出集检验外推。

海上觅食地声学保护建议：

- 在高密度觅食区设置季节性船舶低速/绕行窗口，优先覆盖模型给出的典型有效半径内活动水域；适用条件是能取得船舶 AIS、企鹅群体位置和时段化声学监测数据。
- 对工程船、观光船和拖网作业实施低噪声设备、维护和航线管理，并以水下声压级和频带暴露量作为执法指标；单凭“响应率下降”不能反推出单一船型的因果损害。
- 建立保护区内的噪声基线与事件触发机制：当观测到持续宽带噪声使相关性代理下降时，临时调整船速/航线，再用独立回放或被动声学监测评估恢复。
- 保护建议针对“声学通信可能受干扰”的风险管理，不等同于已证明噪声导致种群下降；种群趋势还需要觅食成功率、能量预算和长期生存数据验证。

### 边界条件与局限性

Q2 只有 4/8/16/32/64/128/256 m 七个传播距离，Q3 代表性预测只有 50/100/150 m；Q4 的连续曲线是已拟合模型的插值/外推，不是连续观测。Q3 pooled logistic 未拟合 expID 随机效应，Approach 事件稀少，情境系数和远距离响应存在不确定性。`r`、`theta_F`、`delta` 和 `I*` 都是情景参数，不是实验直接估计量。指数反映综合评估排序和管理情景比较，不能单独证明叫声类型、噪声或情境对个体适合度的因果影响。
"""
    (out / "DELIVERY_q4.md").write_text(text, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "outputs" / "q4"
    for name in ("tables", "plot_data", "figures"):
        (out / name).mkdir(parents=True, exist_ok=True)
    inputs = _load_inputs(root)
    table_rows = _build_tables(root, inputs)
    _build_plot_data(root, inputs, table_rows)
    _make_figures(root)
    _write_delivery(root, inputs, table_rows)
    typical = {row["call_type"]: row for row in table_rows["typical"]}
    rank = ">".join(sorted(CALL_TYPES, key=lambda call_type: -float(typical[call_type]["radius_m"])))
    radius_text = ",".join(
        f"{call_type}:{float(typical[call_type]['radius_m']):.1f}"
        for call_type in CALL_TYPES
    )
    print(
        "Q4 complete: "
        f"g={inputs['npenguins_median']:.0f} context=after "
        f"radii_m={radius_text} "
        f"ranking={rank}"
    )


if __name__ == "__main__":
    main()
