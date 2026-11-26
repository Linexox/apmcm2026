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

from .io_utils import raw_data_paths, read_playbacks

STATES = ("000", "001", "010", "011", "100", "101", "110", "111")
MULTINOMIAL_FEATURES = (
    "Context_commuting",
    "Context_searching",
    "Type_call",
    "CallType_flat",
    "CallType_mod",
    "Distance_z",
    "Npenguins_z",
)
BEHAVIOR_MODELS = ("joint_softmax", "overall_proxy")
STATE_ANCHOR_DISTANCES = (50.0, 100.0, 150.0)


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


def _q3_feature_vector(
    call_type: str,
    distance_m: float,
    group_size: float,
    context: str,
    q3_standardization: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    mean, std = q3_standardization
    return np.asarray(
        [
            1.0,
            1.0 if context == "commuting" else 0.0,
            1.0 if context == "searching" else 0.0,
            1.0,
            1.0 if call_type == "flat" else 0.0,
            1.0 if call_type == "mod" else 0.0,
            (float(distance_m) - mean[0]) / std[0],
            (float(group_size) - mean[1]) / std[1],
        ],
        dtype=float,
    )


def joint_state_probabilities(
    call_type: str,
    distance_m: float,
    group_size: float,
    context: str,
    state_coefficients: Mapping[str, Sequence[float]],
    q3_standardization: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Reproduce Q3's eight-state multinomial softmax at a new condition."""
    x = _q3_feature_vector(call_type, distance_m, group_size, context, q3_standardization)
    logits = np.asarray(
        [np.dot(np.asarray(state_coefficients[state], dtype=float), x) for state in STATES],
        dtype=float,
    )
    logits -= float(np.max(logits))
    probabilities = np.exp(logits)
    probabilities /= float(np.sum(probabilities))
    return {state: float(probabilities[i]) for i, state in enumerate(STATES)}


def joint_response_probability(
    call_type: str,
    group_size: float,
    distance_m: float,
    context: str,
    response_ratio: float,
    state_coefficients: Mapping[str, Sequence[float]],
    q3_standardization: tuple[np.ndarray, np.ndarray],
) -> float:
    """Return B_joint = r * (1 - P(state=000)) from Q3's softmax."""
    state_probabilities = joint_state_probabilities(
        call_type,
        distance_m,
        group_size,
        context,
        state_coefficients,
        q3_standardization,
    )
    return _clip01(float(response_ratio) * (1.0 - state_probabilities["000"]))


def _behavior_probability(
    behavior_model: str,
    call_type: str,
    group_size: float,
    distance_m: float,
    context: str,
    response_ratio: float,
    response_models: Mapping[str, Sequence[float]],
    context_coefficients: Mapping[str, float],
    state_coefficients: Mapping[str, Sequence[float]] | None,
    q3_standardization: tuple[np.ndarray, np.ndarray] | None,
) -> float:
    if behavior_model == "joint_softmax":
        return joint_response_probability(
            call_type,
            group_size,
            distance_m,
            context,
            response_ratio,
            state_coefficients or {},
            q3_standardization or (np.zeros(2), np.ones(2)),
        )
    return response_probability(
        call_type,
        group_size,
        distance_m,
        context,
        response_ratio,
        response_models,
        context_coefficients,
    )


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
    behavior_model: str,
    state_coefficients: Mapping[str, Sequence[float]] | None,
    q3_standardization: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[float, float, float, float]:
    fidelity = fidelity_value(call_type, distance_m, fidelity_params, fidelity_decline)
    response = _behavior_probability(
        behavior_model,
        call_type,
        group_size,
        distance_m,
        context,
        response_ratio,
        response_models,
        context_coefficients,
        state_coefficients,
        q3_standardization,
    )
    context_value = float(context_reliability[context])
    index = geometric_index(fidelity, response, context_value, weights)
    gate_margin = min(fidelity - fidelity_threshold, index - index_threshold)
    return fidelity, response, index, gate_margin


def _largest_passing_radius(score_function) -> float:
    grid = np.geomspace(DISTANCE_MIN_M, DISTANCE_MAX_M, 4097)
    scores = np.asarray([float(score_function(distance_m)) for distance_m in grid])
    passing = np.flatnonzero(scores >= 0.0)
    if len(passing) == 0:
        return 0.0
    last = int(passing[-1])
    if last == len(grid) - 1:
        return float(grid[-1])
    low = float(grid[last])
    high = float(grid[last + 1])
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
    behavior_model: str = "joint_softmax",
    state_coefficients: Mapping[str, Sequence[float]] | None = None,
    q3_standardization: tuple[np.ndarray, np.ndarray] | None = None,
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
            behavior_model,
            state_coefficients,
            q3_standardization,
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


def _load_q3_standardization(root: Path) -> tuple[np.ndarray, np.ndarray]:
    table = read_playbacks(raw_data_paths(root).playbacks)
    continuous = np.asarray(
        [
            [float(row["Distance"]), float(row["Npenguins"])]
            for row in table.rows
        ],
        dtype=float,
    )
    mean = continuous.mean(axis=0)
    std = continuous.std(axis=0, ddof=1)
    std = np.where(std == 0.0, 1.0, std)
    return mean, std


def _load_multinomial_coefficients(q3_tables: Path) -> dict[str, np.ndarray]:
    rows = _read_csv(q3_tables / "multinomial_coefficients.csv")
    terms = ("Intercept", *MULTINOMIAL_FEATURES)
    return {
        state: np.asarray(
            [
                float(next(row["coefficient"] for row in rows if row["state"] == state and row["term"] == term))
                for term in terms
            ],
            dtype=float,
        )
        for state in STATES
    }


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

    q3_standardization = _load_q3_standardization(root)
    state_coefficients = _load_multinomial_coefficients(q3_tables)
    summary_rows = _read_csv(q3_tables / "data_summary.csv")
    summary = {row["metric"]: row["value"] for row in summary_rows}
    return {
        "fidelity_params": fidelity_params,
        "critic_weights": critic_weights,
        "context_coefficients": context_coefficients,
        "context_reliability": _context_factors(context_coefficients),
        "response_anchors": response_anchors,
        "response_models": response_models,
        "state_coefficients": state_coefficients,
        "q3_standardization": q3_standardization,
        "npenguins_median": float(summary["npenguins_median"]),
        "q3_distance_min": float(summary["distance_min"]),
        "q3_distance_max": float(summary["distance_max"]),
    }


def _scenario_row(
    behavior_model: str,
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
        behavior_model=behavior_model,
        state_coefficients=inputs["state_coefficients"],
        q3_standardization=inputs["q3_standardization"],
    )
    return {
        "model": behavior_model,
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
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["model"]), str(row["scenario"])), []).append(row)
    output: list[dict[str, object]] = []
    for (model, scenario), scenario_rows in grouped.items():
        ordered = sorted(scenario_rows, key=lambda row: (-float(row["radius_m"]), str(row["call_type"])))
        for rank, row in enumerate(ordered, 1):
            output.append(
                {
                    "model": model,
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

    def scenario_rows(
        scenario: str,
        threshold: float,
        decline: float,
        ratio: float,
        weights: Sequence[float],
    ) -> list[dict[str, object]]:
        return [
            _scenario_row(
                behavior_model,
                call_type,
                scenario,
                threshold,
                decline,
                ratio,
                group_size,
                context,
                weights,
                inputs,
            )
            for behavior_model in BEHAVIOR_MODELS
            for call_type in CALL_TYPES
        ]

    typical_rows = scenario_rows("baseline", 0.5, 0.0, 1.0, DEFAULT_WEIGHTS)
    _write_csv(tables / "typical_radii.csv", list(typical_rows[0]), typical_rows)

    ratio_rows = [
        row
        for ratio in RESPONSE_RATIO_LEVELS
        for row in scenario_rows(f"r={ratio:.2f}", 0.5, 0.0, ratio, DEFAULT_WEIGHTS)
    ]
    _write_csv(tables / "response_ratio_sensitivity.csv", list(ratio_rows[0]), ratio_rows)

    threshold_rows = [
        row
        for threshold in FIDELITY_THRESHOLDS
        for row in scenario_rows(f"theta_F={threshold:.1f}", threshold, 0.0, 1.0, DEFAULT_WEIGHTS)
    ]
    _write_csv(tables / "threshold_sensitivity.csv", list(threshold_rows[0]), threshold_rows)

    noise_rows = [
        row
        for decline in NOISE_DECLINES
        for row in scenario_rows(f"decline={decline:.0%}", 0.5, decline, 1.0, DEFAULT_WEIGHTS)
    ]
    _write_csv(tables / "noise_sensitivity.csv", list(noise_rows[0]), noise_rows)

    weight_rows = [
        row
        for scenario, weights in WEIGHT_SCENARIOS.items()
        for row in scenario_rows(f"weights={scenario}", 0.5, 0.0, 1.0, weights)
    ]
    _write_csv(tables / "weight_sensitivity.csv", list(weight_rows[0]), weight_rows)

    ranking_rows = (
        _rank_rows(threshold_rows, "fidelity_threshold", "theta_F")
        + _rank_rows(noise_rows, "noise_decline", "decline")
        + _rank_rows(weight_rows, "index_weights", "weights")
    )
    _write_csv(
        tables / "ranking_stability.csv",
        ["model", "analysis", "factor", "scenario", "call_type", "rank", "radius_m"],
        ranking_rows,
    )

    mean, std = inputs["q3_standardization"]
    model_rows = []
    for call_type in CALL_TYPES:
        a, b = inputs["fidelity_params"][call_type]
        intercept, slope = inputs["response_models"][call_type]
        model_rows.append(
            {
                "call_type": call_type,
                "fidelity_model": "log_linear",
                "fidelity_a_at_4m": a,
                "fidelity_b": b,
                "proxy_response_model": "logit-linear fit to Q3 representative overall predictions",
                "proxy_logit_intercept": intercept,
                "proxy_logit_distance_slope": slope,
                "joint_response_model": "Q3 eight-state softmax; B_joint=r*(1-P000)",
                "q3_standardization_distance_mean": mean[0],
                "q3_standardization_distance_sd": std[0],
                "q3_standardization_group_mean": mean[1],
                "q3_standardization_group_sd": std[1],
                "q3_feature_order": "Context_commuting;Context_searching;Type_call;CallType_flat;CallType_mod;Distance_z;Npenguins_z",
                "q3_anchor_distances_m": "50;100;150",
                "q3_distance_domain_m": f"{inputs['q3_distance_min']:.1f};{inputs['q3_distance_max']:.1f}",
                "q2_distance_domain_m": "4;256",
            }
        )
    _write_csv(tables / "model_inputs.csv", list(model_rows[0]), model_rows)

    coefficient_rows = []
    for state in STATES:
        coefficients = inputs["state_coefficients"][state]
        for term, coefficient in zip(("Intercept", *MULTINOMIAL_FEATURES), coefficients):
            coefficient_rows.append({"state": state, "term": term, "coefficient": coefficient})
    _write_csv(tables / "state_coefficients_used.csv", ["state", "term", "coefficient"], coefficient_rows)

    context_rows = [
        {
            "context": context_name,
            "q3_context_logit_effect": inputs["context_coefficients"][context_name],
            "normalized_context_reliability": inputs["context_reliability"][context_name],
            "interpretation": "Q3 overall-response context effect normalized by maximum observed context odds",
        }
        for context_name in CONTEXTS
    ]
    _write_csv(tables / "context_factors.csv", list(context_rows[0]), context_rows)

    state_anchor_rows = []
    comparison_rows = []
    for call_type in CALL_TYPES:
        for distance in STATE_ANCHOR_DISTANCES:
            state_probabilities = joint_state_probabilities(
                call_type,
                distance,
                group_size,
                context,
                inputs["state_coefficients"],
                inputs["q3_standardization"],
            )
            for state in STATES:
                state_anchor_rows.append(
                    {
                        "call_type": call_type,
                        "distance_m": int(distance),
                        "state": state,
                        "probability": state_probabilities[state],
                    }
                )
            for ratio in RESPONSE_RATIO_LEVELS:
                comparison_rows.extend(
                    (
                        {
                            "model": "joint_softmax",
                            "call_type": call_type,
                            "distance_m": int(distance),
                            "context": context,
                            "npenguins": group_size,
                            "response_ratio": ratio,
                            "response_probability": ratio * (1.0 - state_probabilities["000"]),
                            "p000": state_probabilities["000"],
                            "source": "Q3 multinomial_coefficients.csv + exact raw-data standardization",
                        },
                        {
                            "model": "overall_proxy",
                            "call_type": call_type,
                            "distance_m": int(distance),
                            "context": context,
                            "npenguins": group_size,
                            "response_ratio": ratio,
                            "response_probability": response_probability(
                                call_type,
                                group_size,
                                distance,
                                context,
                                ratio,
                                inputs["response_models"],
                                inputs["context_coefficients"],
                            ),
                            "p000": "",
                            "source": "Q3 representative_predictions.csv overall response proxy",
                        },
                    )
                )
    _write_csv(tables / "state_anchors.csv", ["call_type", "distance_m", "state", "probability"], state_anchor_rows)
    _write_csv(
        tables / "behavior_probability_comparison.csv",
        ["model", "call_type", "distance_m", "context", "npenguins", "response_ratio", "response_probability", "p000", "source"],
        comparison_rows,
    )

    anchor_rows = []
    for call_type in CALL_TYPES:
        intercept, slope = inputs["response_models"][call_type]
        for distance, probability in inputs["response_anchors"][call_type]:
            anchor_rows.append(
                {
                    "call_type": call_type,
                    "distance_m": distance,
                    "q3_overall_response_probability": probability,
                    "fitted_logit_intercept": intercept,
                    "fitted_logit_slope": slope,
                    "role": "delivered overall-model prediction anchor, not continuous observation",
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
        "state_anchors": state_anchor_rows,
        "behavior_comparison": comparison_rows,
    }


def _build_plot_data(root: Path, inputs: Mapping[str, object], table_rows: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    plot_data = root / "outputs" / "q4" / "plot_data"
    group_size = float(inputs["npenguins_median"])
    context = "after"
    profile_rows: list[dict[str, object]] = []
    for call_type in CALL_TYPES:
        for distance in np.geomspace(DISTANCE_MIN_M, DISTANCE_MAX_M, 120):
            values = {}
            for behavior_model in BEHAVIOR_MODELS:
                values[behavior_model] = _radius_score(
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
                    behavior_model,
                    inputs["state_coefficients"],
                    inputs["q3_standardization"],
                )
            fidelity, joint_response, joint_index, _ = values["joint_softmax"]
            _, proxy_response, proxy_index, _ = values["overall_proxy"]
            profile_rows.append(
                {
                    "call_type": call_type,
                    "distance_m": distance,
                    "fidelity_F": fidelity,
                    "context_C": inputs["context_reliability"][context],
                    "response_B_joint": joint_response,
                    "response_B_proxy": proxy_response,
                    "index_I_joint": joint_index,
                    "index_I_proxy": proxy_index,
                    "expected_response_n_joint": group_size * joint_response,
                    "expected_response_n_proxy": group_size * proxy_response,
                    "fidelity_threshold": 0.5,
                    "index_threshold": INDEX_THRESHOLD,
                }
            )
    _write_csv(plot_data / "index_profiles.csv", list(profile_rows[0]), profile_rows)

    sensitivity_rows: list[dict[str, object]] = []
    for analysis, key in (
        ("response_ratio", "ratio"),
        ("fidelity_threshold", "threshold"),
        ("noise_decline", "noise"),
    ):
        for row in table_rows[key]:
            sensitivity_rows.append(
                {
                    "model": row["model"],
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
    _write_csv(plot_data / "sensitivity_profiles.csv", list(sensitivity_rows[0]), sensitivity_rows)
    _write_csv(plot_data / "ranking_profiles.csv", list(table_rows["ranking"][0]), table_rows["ranking"])

    state_plot_rows = [
        {
            "call_type": row["call_type"],
            "distance_m": row["distance_m"],
            "state": row["state"],
            "probability": row["probability"],
            "context": context,
            "npenguins": group_size,
            "response_ratio": 1.0,
            "model": "joint_softmax",
        }
        for row in table_rows["state_anchors"]
    ]
    _write_csv(plot_data / "state_probability_profiles.csv", list(state_plot_rows[0]), state_plot_rows)


def _make_figures(root: Path) -> None:
    plot_data = root / "outputs" / "q4" / "plot_data"
    figures = root / "outputs" / "q4" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    profiles = _read_csv(plot_data / "index_profiles.csv")
    sensitivity = _read_csv(plot_data / "sensitivity_profiles.csv")
    rankings = _read_csv(plot_data / "ranking_profiles.csv")
    state_profiles = _read_csv(plot_data / "state_probability_profiles.csv")
    model_labels = {"joint_softmax": "joint softmax", "overall_proxy": "overall proxy"}
    model_styles = {"joint_softmax": "-", "overall_proxy": "--"}
    call_colors = {"flat": "C0", "mod": "C1", "tv": "C2"}

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for call_type in CALL_TYPES:
        subset = [row for row in profiles if row["call_type"] == call_type]
        for model, field in (("joint_softmax", "index_I_joint"), ("overall_proxy", "index_I_proxy")):
            ax.plot(
                [float(row["distance_m"]) for row in subset],
                [float(row[field]) for row in subset],
                color=call_colors[call_type],
                linestyle=model_styles[model],
                label=f"{call_type} ({model_labels[model]})",
            )
    ax.axhline(INDEX_THRESHOLD, color="black", linestyle=":", linewidth=1, label="I* = 0.5")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Distance (m; Q2 model window 4–256 m)")
    ax.set_ylabel("Communication effectiveness index I")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Joint eight-state softmax versus overall-response proxy")
    fig.tight_layout()
    fig.savefig(figures / "index_profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    for ax, analysis, title in zip(
        axes,
        ("response_ratio", "fidelity_threshold", "noise_decline"),
        ("Response proportion r", "Fidelity threshold", "Fidelity-decline scenario"),
    ):
        subset = [row for row in sensitivity if row["analysis"] == analysis]
        scenarios = []
        for row in subset:
            if row["scenario"] not in scenarios:
                scenarios.append(row["scenario"])
        x = np.arange(len(scenarios))
        for model in BEHAVIOR_MODELS:
            for call_type in CALL_TYPES:
                rows = [
                    row
                    for row in subset
                    if row["model"] == model and row["call_type"] == call_type
                ]
                values = [
                    float(next(row for row in rows if row["scenario"] == scenario)["radius_m"])
                    for scenario in scenarios
                ]
                ax.plot(
                    x,
                    values,
                    marker="o",
                    color=call_colors[call_type],
                    linestyle=model_styles[model],
                    label=f"{call_type} {model_labels[model]}",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Effective radius (m)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "sensitivity_radii.png", dpi=180)
    plt.close(fig)

    default_rankings = [row for row in rankings if row["analysis"] == "fidelity_threshold"]
    scenarios = []
    for row in default_rankings:
        if row["scenario"] not in scenarios:
            scenarios.append(row["scenario"])
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    offsets = {"flat": -0.24, "mod": 0.0, "tv": 0.24}
    model_offsets = {"joint_softmax": -0.06, "overall_proxy": 0.06}
    for model in BEHAVIOR_MODELS:
        for call_type in CALL_TYPES:
            subset = [
                row
                for row in default_rankings
                if row["model"] == model and row["call_type"] == call_type
            ]
            ax.scatter(
                [
                    i + offsets[call_type] + model_offsets[model]
                    for i, _ in enumerate(scenarios)
                ],
                [float(row["rank"]) for row in subset],
                label=f"{call_type} {model_labels[model]}",
                color=call_colors[call_type],
                marker="o" if model == "joint_softmax" else "x",
                s=55,
            )
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels(scenarios)
    ax.set_yticks((1, 2, 3))
    ax.set_ylabel("Rank (1 = longest effective radius)")
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Joint/proxy ranking under fidelity thresholds")
    fig.tight_layout()
    fig.savefig(figures / "ranking_stability.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), sharey=True)
    state_labels = {state: state for state in STATES}
    for ax, call_type in zip(axes, CALL_TYPES):
        subset = [row for row in state_profiles if row["call_type"] == call_type]
        for distance in STATE_ANCHOR_DISTANCES:
            rows = [row for row in subset if float(row["distance_m"]) == distance]
            ax.plot(
                [state_labels[row["state"]] for row in rows],
                [float(row["probability"]) for row in rows],
                marker="o",
                label=f"{int(distance)} m",
            )
        ax.set_title(call_type)
        ax.set_xlabel("Q3 behavior state")
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("Joint softmax state probability")
    axes[-1].legend(title="Distance")
    fig.suptitle("Fixed-distance eight-state behavior probabilities (g=8, after)")
    fig.tight_layout()
    fig.savefig(figures / "state_probability_profiles.png", dpi=180)
    plt.close(fig)


def _fmt(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _write_delivery(root: Path, inputs: Mapping[str, object], table_rows: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    out = root / "outputs" / "q4"
    tables = out / "tables"
    plot_data = out / "plot_data"
    typical = table_rows["typical"]
    ratio = table_rows["ratio"]
    threshold = table_rows["threshold"]
    noise = table_rows["noise"]
    weight = table_rows["weight"]
    joint_typical = [row for row in typical if row["model"] == "joint_softmax"]
    proxy_typical = [row for row in typical if row["model"] == "overall_proxy"]
    joint_by_call = {row["call_type"]: row for row in joint_typical}
    proxy_by_call = {row["call_type"]: row for row in proxy_typical}
    critic = inputs["critic_weights"]
    context_factors = inputs["context_reliability"]
    mean, std = inputs["q3_standardization"]

    def model_name(model: str) -> str:
        return "联合八状态 softmax" if model == "joint_softmax" else "总体响应代理（参照）"

    def scenario_lines(rows: Sequence[Mapping[str, object]]) -> str:
        return "\n".join(
            f"| {model_name(str(row['model']))} | {row['scenario']} | {row['call_type']} | "
            f"{_fmt(row['radius_m'], 1)} | {_fmt(row['expected_response_n'], 2)} |"
            for row in rows
        )

    typical_lines = "\n".join(
        f"| {model_name(str(row['model']))} | {row['call_type']} | {_fmt(row['radius_m'], 1)} | "
        f"{_fmt(row['fidelity_only_radius_m'], 1)} | {_fmt(row['index_only_radius_m'], 1)} | "
        f"{_fmt(row['response_probability_at_evaluation'], 3)} | {_fmt(row['expected_response_n'], 2)} | "
        f"{_fmt(row['index_at_evaluation'], 3)} |"
        for row in typical
    )

    state_summary_lines = []
    for call_type in CALL_TYPES:
        for distance in STATE_ANCHOR_DISTANCES:
            rows = [
                row
                for row in table_rows["state_anchors"]
                if row["call_type"] == call_type and float(row["distance_m"]) == distance
            ]
            p000 = next(float(row["probability"]) for row in rows if row["state"] == "000")
            state_summary_lines.append(
                f"| {call_type} | {int(distance)} | {_fmt(p000, 4)} | {_fmt(1.0 - p000, 4)} |"
            )

    def orders(rows: Sequence[Mapping[str, object]], scenarios: Sequence[str]) -> str:
        values = []
        for model in BEHAVIOR_MODELS:
            for scenario in scenarios:
                subset = [
                    row for row in rows
                    if row["model"] == model and row["scenario"] == scenario
                ]
                ordered = sorted(subset, key=lambda row: -float(row["radius_m"]))
                values.append(
                    f"{model_name(model)} {scenario}: "
                    f"{'>'.join(str(row['call_type']) for row in ordered)}"
                )
        return "；".join(values)

    weight_summary_lines = []
    for model in BEHAVIOR_MODELS:
        for scenario in WEIGHT_SCENARIOS:
            rows = [
                row
                for row in weight
                if row["model"] == model and row["scenario"] == f"weights={scenario}"
            ]
            ordered = sorted(rows, key=lambda row: -float(row["radius_m"]))
            weight_summary_lines.append(
                f"| {model_name(model)} | {scenario} | "
                f"{'>'.join(str(row['call_type']) for row in ordered)} | "
                f"{','.join(f'{float(row['radius_m']):.1f}' for row in ordered)} |"
            )

    model_lines = []
    for call_type in CALL_TYPES:
        a, b = inputs["fidelity_params"][call_type]
        intercept, slope = inputs["response_models"][call_type]
        model_lines.append(
            f"| {call_type} | {a:.6f} | {b:.6f} | {intercept:.6f} | {slope:.6f} |"
        )

    table_descriptions = {
        "behavior_probability_comparison.csv": "固定距离联合 softmax/总体代理 B，含 r、g、Context、P000",
        "context_factors.csv": "Q3 Context 效应与 C(s)",
        "model_inputs.csv": "Q2 曲线、旧代理、Q3 标准化和特征顺序",
        "noise_sensitivity.csv": "联合/代理 F 下降情景；不是实测噪声",
        "q3_response_anchors.csv": "旧总体响应代理锚点",
        "ranking_stability.csv": "联合/代理阈值、噪声、权重排名",
        "response_ratio_sensitivity.csv": "联合/代理 r 情景半径与期望响应数",
        "state_anchors.csv": "八状态 softmax 的 call_type×距离×state 概率",
        "state_coefficients_used.csv": "Q3 multinomial 系数展开",
        "threshold_sensitivity.csv": "联合/代理 theta_F 情景",
        "typical_radii.csv": "g=8、after、r=1 的主结果与代理参照",
        "weight_sensitivity.csv": "联合/代理权重情景",
    }
    table_index = "\n".join(
        f"| `tables/{path.name}` | {table_descriptions.get(path.name, 'Q4 汇总表')} |"
        for path in sorted(tables.glob("*.csv"))
    )
    plot_descriptions = {
        "index_profiles.csv": "距离- F、联合/代理 B、联合/代理 I",
        "ranking_profiles.csv": "联合/代理情景排名",
        "sensitivity_profiles.csv": "联合/代理半径与期望响应数",
        "state_probability_profiles.csv": "固定距离八状态概率",
    }
    plot_index = "\n".join(
        f"| `plot_data/{path.name}` | {plot_descriptions.get(path.name, 'Q4 作图坐标')} |"
        for path in sorted(plot_data.glob("*.csv"))
    )

    text = fr"""# Q4 交付单：联合八状态海上声学通信效能评估

## 核心数值结论

- **主结论采用联合模型**：由既有 Q3 `multinomial_coefficients.csv`、完整标准化和同一编码重建八状态 softmax，使用 `B_joint=r(1-P000)`；旧总体响应代理仅作参照。
- **典型条件**：`g=8`、`Context=after`、`r=1`、`theta_F=0.5`、`I*=0.5`。联合模型半径为 flat={_fmt(joint_by_call['flat']['radius_m'], 1)} m、mod={_fmt(joint_by_call['mod']['radius_m'], 1)} m、tv={_fmt(joint_by_call['tv']['radius_m'], 1)} m。
- **典型期望响应数**：联合模型对应半径处为 flat={_fmt(joint_by_call['flat']['expected_response_n'], 2)}、mod={_fmt(joint_by_call['mod']['expected_response_n'], 2)}、tv={_fmt(joint_by_call['tv']['expected_response_n'], 2)}，定义为 `g×B_joint`，不是个体观测计数。
- **旧代理参照**：对应半径为 flat={_fmt(proxy_by_call['flat']['radius_m'], 1)}、mod={_fmt(proxy_by_call['mod']['radius_m'], 1)}、tv={_fmt(proxy_by_call['tv']['radius_m'], 1)} m；逐情景差异见 `tables/typical_radii.csv` 和各敏感性 CSV。
- **噪声口径**：`decline=5/10/20%` 只把 Q2 保真度乘以 `1-delta`；没有噪声实测，没有人为降低响应概率，没有伪造个体计数。

## 指数与联合行为模型

\[
I_c(d,g,s)=F_c(d;\delta)^{{w_F}}B_c(d,g,s;r)^{{w_B}}C(s)^{{w_C}},
\qquad (w_F,w_B,w_C)=(0.45,0.40,0.15).
\]

\[
F_c(d;\delta)=\operatorname{{clip}}\left((1-\delta)[a_c-b_c\ln(d/4)],0,1\right).
\]

\[
\eta_k=\alpha_k+\boldsymbol{{\beta}}_k^\top x,\quad
P_k=\frac{{e^{{\eta_k}}}}{{\sum_j e^{{\eta_j}}}},\quad
B_{{joint}}(g,d,s;r)=r(1-P_{{000}}).
\]

其中
`x=(Context_commuting, Context_searching, Type_call, CallType_flat, CallType_mod, Distance_z, Npenguins_z)`。
`000` 是无抬头、无发声、无靠近；其余七个状态均计入至少一种行为响应。旧参照为 `B_proxy=rP_overall`，不能替代状态组合概率。

`F` 表示信号保真度，`B_joint` 表示行为组合响应，`C` 表示情境支持。`C(after)={context_factors['after']:.3f}`、`C(commuting)={context_factors['commuting']:.3f}`、`C(searching)={context_factors['searching']:.3f}`。Q2 内部 CRITIC 权重为 `({critic[0]:.4f}, {critic[1]:.4f}, {critic[2]:.4f})`。

## Q3 标准化、编码和窗口

- Q3 完整标准化：Distance mean={mean[0]:.12f} m、SD={std[0]:.12f} m；Npenguins mean={mean[1]:.12f}、SD={std[1]:.12f}。
- Q3 特征顺序和八状态系数见 `tables/model_inputs.csv`、`tables/state_coefficients_used.csv`；既有 Q3 系数未改动。
- Q4 独立生成 `tables/state_anchors.csv`，固定距离为 50/100/150 m，条件为 `g=8, Context=after, r=1`。
- Q2 搜索窗口为 4–256 m，Q3 原始距离为 5–200 m，50/100/150 m 是状态锚点；其余连续区间属于模型插值/外推，不是连续观测。

| 叫声 | Q2 a | Q2 b | 旧代理 logit 截距 | 旧代理距离斜率 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(model_lines)}

## 典型半径：联合主模型与旧代理

| 行为模型 | 叫声 | 综合半径(m) | F-only(m) | I-only(m) | 半径处 B | 预期响应数 | 半径处 I |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{typical_lines}

## 固定距离八状态概率

| 叫声 | 距离(m) | P000 | 1-P000=B_joint(r=1) |
| --- | ---: | ---: | ---: |
{chr(10).join(state_summary_lines)}

完整八状态概率见 `tables/state_anchors.csv` 和 `plot_data/state_probability_profiles.csv`。

## 响应比例情景

| 行为模型 | 情景 | 叫声 | 半径(m) | 预期响应数 |
| --- | --- | --- | ---: | ---: |
{scenario_lines(ratio)}

`E[N_response]=g×B_joint` 是把软概率解释为群体期望比例，不进行二项抽样或个体级计数推断。

## 识别阈值情景

| 行为模型 | 情景 | 叫声 | 半径(m) | 预期响应数 |
| --- | --- | --- | ---: | ---: |
{scenario_lines(threshold)}

排名：{orders(threshold, tuple(f"theta_F={theta:.1f}" for theta in FIDELITY_THRESHOLDS))}。

## 保真度下降情景

| 行为模型 | 情景 | 叫声 | 半径(m) | 预期响应数 |
| --- | --- | --- | ---: | ---: |
{scenario_lines(noise)}

排名：{orders(noise, tuple(f"decline={decline:.0%}" for decline in NOISE_DECLINES))}。该情景不是噪声实测效应，联合 `B_joint` 保持 Q3 模型值不变。

## 权重敏感性与排名稳定性

| 行为模型 | 权重情景 | 半径排名 | 排名顺序半径(m) |
| --- | --- | --- | --- |
{chr(10).join(weight_summary_lines)}

逐行半径和期望响应数见 `tables/weight_sensitivity.csv`；逐行名次见 `tables/ranking_stability.csv`。

## 复现假设与边界

Q3 没有把单次回放的 `Npenguins` 与个体级响应标签一一对应。Q4 采用 `E[N_response]=g×B_joint`，它是群体期望，不是实测个体数。`Context`、群体规模、距离和叫声类型进入 softmax；`C(s)` 另使用 Q3 Context 效应归一化。`theta_F`、`I*`、`r`、`delta` 和权重均为模型情景参数。

Q3 pooled multinomial 未加入随机效应，Approach 组合稀疏；`B_joint` 是可观察行为组合概率，不是感知概率。Q4 未新增实验，不能把 `delta` 解释为已测得的响应噪声效应。

## 文件索引与图像

### 表格

| 文件 | 内容 |
| --- | --- |
{table_index}

### 作图坐标

| 文件 | 内容 |
| --- | --- |
{plot_index}

### 图像

- `figures/index_profiles.png`：联合 softmax 与旧代理的距离-指数曲线。
- `figures/sensitivity_radii.png`：联合/代理 r、theta_F、F 下降情景。
- `figures/ranking_stability.png`：联合/代理排名对照。
- `figures/state_probability_profiles.png`：固定距离八状态联合概率。

## 未来回放与保护建议

- 增加叫声类型×距离×Context×群体规模的独立重复，同时记录船噪声、风浪、声压级和个体可识别性，用层级/配对模型校准 `g×B_joint` 的试次到个体映射。
- 觅食地可采用低速/绕行窗口、低噪声设备和被动声学基线；当前结果只支持通信干扰风险排序，不支持噪声导致种群下降的因果结论。

### 边界条件与局限性

有效半径依赖 Q2 4–256 m 拟合窗口和 Q3 50/100/150 m 状态锚点；连续曲线包含插值/外推。联合 softmax 继承 Q3 pooled 模型、稀有 Approach 状态和有限情境覆盖的不确定性。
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
    joint_typical = {
        row["call_type"]: row
        for row in table_rows["typical"]
        if row["model"] == "joint_softmax"
    }
    rank = ">".join(sorted(CALL_TYPES, key=lambda call_type: -float(joint_typical[call_type]["radius_m"])))
    radius_text = ",".join(
        f"{call_type}:{float(joint_typical[call_type]['radius_m']):.1f}"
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
