"""
Comparison and scoring logic for paper vs replication results.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_SCORE_WEIGHTS
from .dataset import DatasetBundle


def _within_band(paper_value: float, replicated_value: float, tolerance_pp: float) -> bool:
    if paper_value is None or replicated_value is None:
        return False
    if math.isnan(paper_value) or math.isnan(replicated_value):
        return False
    if abs(replicated_value - paper_value) <= tolerance_pp:
        return True
    if paper_value == 0:
        return abs(replicated_value) <= tolerance_pp
    ratio = replicated_value / paper_value
    return 0.8 <= ratio <= 1.25


def _kendall_tau(paper_values: List[float], replicated_values: List[float]) -> float:
    n = len(paper_values)
    if n <= 2:
        return 1.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            diff_paper = paper_values[i] - paper_values[j]
            diff_rep = replicated_values[i] - replicated_values[j]
            if diff_paper == 0 or diff_rep == 0:
                continue
            concordant += int(diff_paper * diff_rep > 0)
            discordant += int(diff_paper * diff_rep < 0)
    total = concordant + discordant
    if total == 0:
        return 1.0
    return (concordant - discordant) / total


def _aggregate_metrics_deltas(
    paper_results: Dict[str, Dict[str, float]],
    replicated_results: Dict[str, Any],
    tolerance_pp: float,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    deltas: Dict[str, Any] = {}
    absolute_errors: List[float] = []
    within_band_flags: List[int] = []

    for model, rep_payload in replicated_results.items():
        model_deltas: Dict[str, Any] = {"within_band": {}}
        rep_metrics = rep_payload.get("metrics", {})
        for metric_name, rep_value in rep_metrics.items():
            paper_value = paper_results.get(model, {}).get(metric_name)
            if paper_value is None:
                continue
            if math.isnan(rep_value):
                continue
            delta = rep_value - paper_value
            model_deltas[f"{metric_name}_pp"] = delta
            within = _within_band(paper_value, rep_value, tolerance_pp)
            model_deltas["within_band"][metric_name] = within
            absolute_errors.append(abs(delta))
            within_band_flags.append(int(within))
        if len(model_deltas) > 1:
            deltas[model] = model_deltas

    mean_norm_ae = (np.mean(absolute_errors) / 100.0) if absolute_errors else 1.0
    rb_rate = float(np.mean(within_band_flags)) if within_band_flags else 0.0
    aggregate = {
        "mean_norm_ae": mean_norm_ae,
        "rb_rate": rb_rate,
        "cell_count": len(absolute_errors),
    }
    return deltas, aggregate


def _rank_agreement(
    paper_results: Dict[str, Dict[str, float]],
    replicated_results: Dict[str, Any],
) -> Dict[str, float]:
    tau_by_metric: Dict[str, float] = {}
    metrics = set()
    for model_metrics in paper_results.values():
        metrics.update(model_metrics.keys())
    for model_payload in replicated_results.values():
        metrics.update(model_payload.get("metrics", {}).keys())
    for metric_name in metrics:
        paper_pairs = []
        replicated_pairs = []
        for model in paper_results.keys():
            paper_value = paper_results.get(model, {}).get(metric_name)
            rep_value = replicated_results.get(model, {}).get("metrics", {}).get(metric_name)
            if paper_value is None or rep_value is None or math.isnan(rep_value):
                continue
            paper_pairs.append((model, paper_value))
            replicated_pairs.append((model, rep_value))
        if len(paper_pairs) < 2:
            tau_by_metric[metric_name] = 1.0
            continue
        order = [model for model, _ in paper_pairs]
        paper_values = [value for _, value in paper_pairs]
        replicated_values = [dict(replicated_pairs).get(model) for model in order]
        tau_by_metric[metric_name] = _kendall_tau(paper_values, replicated_values)
    return tau_by_metric


def _eq_score(blueprint: Dict[str, Any]) -> float:
    weights = DEFAULT_SCORE_WEIGHTS
    dataset_primary = blueprint.get("dataset", {}).get("primary")
    if not dataset_primary:
        dataset_score = 0.0
    elif "uci" in dataset_primary.lower():
        dataset_score = 1.0
    else:
        dataset_score = 0.5

    paper_models = set(blueprint.get("paper_results", {}).keys())
    mapped_models = set(blueprint.get("models", {}).get("mapped", []))
    if not paper_models:
        models_score = 0.0
    elif mapped_models and mapped_models >= paper_models:
        models_score = 1.0
    elif mapped_models:
        models_score = 0.5
    else:
        models_score = 0.0

    metric_counts = {
        metric for metrics in blueprint.get("paper_results", {}).values() for metric in metrics
    }
    if not metric_counts:
        metrics_score = 0.0
    elif 0 < len(metric_counts) < 3:
        metrics_score = 0.5
    else:
        metrics_score = 1.0

    eq = (
        weights.eq_dataset * dataset_score
        + weights.eq_models * models_score
        + weights.eq_metrics * metrics_score
    )
    return round(eq, 3)


def _cq_score(
    execution_success: bool,
    executed_models: List[str],
    requested_models: List[str],
) -> float:
    """
    Code Quality: Binary score.
    1.0 = Code executed successfully
    0.0 = Code failed to execute
    """
    return 1.0 if execution_success else 0.0


def _rm_score(aggregate_errors: Dict[str, float], tau_scores: Dict[str, float]) -> float:
    weights = DEFAULT_SCORE_WEIGHTS
    mean_norm_ae = aggregate_errors.get("mean_norm_ae", 1.0)
    rb_rate = aggregate_errors.get("rb_rate", 0.0)
    if tau_scores:
        rank_tau = float(np.mean(list(tau_scores.values())))
    else:
        rank_tau = 0.0
    rm = (
        weights.rm_mean_norm_ae * (1 - mean_norm_ae)
        + weights.rm_band_rate * rb_rate
        + weights.rm_rank_tau * rank_tau
    )
    return round(max(min(rm, 1.0), 0.0), 3)


def compare_results(
    blueprint: Dict[str, Any],
    protocol_results: Dict[str, Any],
    dataset_bundle: DatasetBundle,
    executed_models: List[str],
    requested_models: List[str],
    execution_success: bool,
    logger=None,
) -> Dict[str, Any]:
    """
    Compare replicated results against paper benchmarks and compute scores.
    """
    paper_results = blueprint.get("paper_results", {})
    tolerance_pp = 5.0

    protocol_payloads: Dict[str, Any] = {}
    aggregate_errors_all: List[float] = []
    band_rates: List[float] = []
    tau_collection: Dict[str, List[float]] = defaultdict(list)

    for protocol_name, results in protocol_results.items():
        deltas, aggregate_errors = _aggregate_metrics_deltas(
            paper_results,
            results,
            tolerance_pp,
        )
        tau_scores = _rank_agreement(paper_results, results)
        protocol_payloads[protocol_name] = {
            "paper": {
                "models": list(paper_results.keys()),
                "metrics": sorted(
                    {
                        metric
                        for metrics in paper_results.values()
                        for metric in metrics.keys()
                    }
                ),
                "values": paper_results,
            },
            "replicated": {
                "values": {
                    model: payload.get("metrics", {}) for model, payload in results.items()
                },
                "cv_stds": {
                    model: payload.get("std", {}) for model, payload in results.items()
                },
            },
            "deltas": deltas,
            "rank": {"tau_by_metric": tau_scores},
            "aggregate": aggregate_errors,
        }
        if aggregate_errors.get("cell_count"):
            aggregate_errors_all.append(aggregate_errors["mean_norm_ae"])
            band_rates.append(aggregate_errors["rb_rate"])
        for metric_name, tau in tau_scores.items():
            tau_collection[metric_name].append(tau)

    aggregate_summary = {
        "mean_norm_ae": float(np.mean(aggregate_errors_all)) if aggregate_errors_all else 1.0,
        "rb_rate": float(np.mean(band_rates)) if band_rates else 0.0,
    }
    mean_tau_by_metric = {
        metric: float(np.mean(values)) for metric, values in tau_collection.items()
    }

    scores = {
        "EQ": _eq_score(blueprint),
        "CQ": 1.0 if execution_success else 0.0,  # Binary: works or doesn't
        "RM": _rm_score(aggregate_summary, mean_tau_by_metric),
        "E2E": 1.0 if execution_success else 0.0,  # Binary: complete or not
    }

    results_payload = {
        "paper_slug": blueprint.get("paper", {}).get("slug", "paper"),
        "dataset_branch": dataset_bundle.branch,
        "dataset_name": dataset_bundle.name,
        "protocols": protocol_payloads,
        "scores": scores,
        "warnings": blueprint.get("warnings", []),
        "failure_stage": None if execution_success else "run_protocols",
    }
    return results_payload

