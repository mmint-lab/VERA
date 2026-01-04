"""
Artifact generation utilities for blueprint, report, and JSON outputs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .utils import ensure_directory, save_json
from .visualization import generate_all_visualizations
from .unified_report import generate_unified_html_report


def ensure_artifact_dir(base_dir: Path, paper_slug: str) -> Path:
    artifact_dir = ensure_directory(base_dir / paper_slug)
    ensure_directory(artifact_dir / "figures")
    return artifact_dir


def _format_list(values: Iterable[str]) -> str:
    filtered = [value for value in values if value]
    return ", ".join(filtered) if filtered else "None detected"


def write_blueprint_markdown(
    blueprint: Dict[str, Any],
    dataset_resolution_meta: Dict[str, Any],
    output_dir: Path,
) -> Path:
    path = output_dir / "blueprint.md"
    paper = blueprint.get("paper", {})
    dataset = blueprint.get("dataset", {})
    protocol = blueprint.get("protocol", {})
    models = blueprint.get("models", {})
    metrics = blueprint.get("metrics", {})

    lines = [
        "# Replication Blueprint",
        "",
        "## Paper",
        f"- Title: {paper.get('title') or 'Unknown'}",
        f"- Venue/Year: {paper.get('venue_year') or 'Unknown'}",
        f"- PDF: {paper.get('pdf_path')}",
        f"- Parsed Tables: {blueprint.get('extraction', {}).get('parsed_tables', 0)} | "
        f"Parsed Prose Segments: {blueprint.get('extraction', {}).get('parsed_text_segments', 0)}",
        "",
        "## Datasets (UCI-first)",
        f"- Primary: {dataset.get('primary') or dataset_resolution_meta.get('resolved') or 'Unresolved'} "
        f"(rows={dataset.get('sample_size') or dataset_resolution_meta.get('rows')}, "
        f"features={dataset.get('feature_count') or dataset_resolution_meta.get('features')})",
        f"- Variant(s): {dataset.get('variant') or 'None'}",
        f"- Missing-value policy: {dataset.get('missing_policy') or dataset_resolution_meta.get('warnings') or 'Not specified'}",
        f"- Class mapping: positive={dataset.get('class_mapping', {}).get('positive')}, "
        f"negative={dataset.get('class_mapping', {}).get('negative')}",
        "",
        "## Protocol",
        f"- Detected: {_format_list(protocol.get('detected', []))}",
        f"- Ambiguities: {_format_list(protocol.get('ambiguous', []))}",
        "",
        "## Models",
        f"- Detected (paper): {_format_list(models.get('detected', []))}",
        f"- Mapped (sklearn): {_format_list(models.get('mapped', []))}",
        f"- Feature selection: {models.get('feature_selection')}",
        "",
        "## Metrics",
        f"- Detected: {_format_list(metrics.get('detected', []))}",
        "- Unit normalization: all in percentage points [0,100]",
        "",
        "## Warnings & Assumptions",
    ]

    warnings = blueprint.get("warnings", [])
    assumptions = blueprint.get("assumptions", [])
    if warnings or assumptions:
        for item in warnings + assumptions:
            lines.append(f"- {item}")
    else:
        lines.append("- None recorded")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _build_comparison_table(protocol_payload: Dict[str, Any]) -> str:
    paper_values = protocol_payload.get("paper", {}).get("values", {})
    replicated_values = protocol_payload.get("replicated", {}).get("values", {})
    deltas = protocol_payload.get("deltas", {})

    rows = ["| Model | Metric | Paper | Replicated | Δ (pp) | Within band? |", "|---|---:|---:|---:|---:|:--:|"]
    models = sorted(set(paper_values.keys()) | set(replicated_values.keys()))
    metrics = sorted(
        {
            metric
            for values in paper_values.values()
            for metric in values.keys()
        }
        | {
            metric
            for values in replicated_values.values()
            for metric in values.keys()
        }
    )

    for model in models:
        for metric in metrics:
            paper_val = paper_values.get(model, {}).get(metric)
            repl_val = replicated_values.get(model, {}).get(metric)
            delta_payload = deltas.get(model, {})
            delta_val = delta_payload.get(f"{metric}_pp")
            within_band_map = delta_payload.get("within_band", {}) if delta_payload else {}
            within_flag = within_band_map.get(metric)
            rows.append(
                "| {model} | {metric} | {paper} | {repl} | {delta} | {within} |".format(
                    model=model,
                    metric=metric,
                    paper="-" if paper_val is None else f"{paper_val:.2f}",
                    repl="-" if repl_val is None or pd.isna(repl_val) else f"{repl_val:.2f}",
                    delta="-" if delta_val is None else f"{delta_val:+.2f}",
                    within="✅" if within_flag else ("-" if within_flag is None else "❌"),
                )
            )
    return "\n".join(rows)


def write_report_markdown(
    results_payload: Dict[str, Any],
    blueprint: Dict[str, Any],
    dataset_resolution_meta: Dict[str, Any],
    output_dir: Path,
) -> Path:
    path = output_dir / "report.md"
    dataset_name = results_payload.get("dataset_name")
    scores = results_payload.get("scores", {})
    eq, cq, rm, e2e = (
        scores.get("EQ", 0.0),
        scores.get("CQ", 0.0),
        scores.get("RM", 0.0),
        scores.get("E2E", 0),
    )
    protocols = results_payload.get("protocols", {})

    first_protocol = next(iter(protocols.values()), None)
    mean_norm_delta = 0.0
    band_pass = 0.0
    tau_mean = 0.0
    if first_protocol:
        aggregate = first_protocol.get("aggregate", {})
        mean_norm_delta = aggregate.get("mean_norm_ae", 0.0) * 100.0
        band_pass = aggregate.get("rb_rate", 0.0) * 100.0
        tau_series = first_protocol.get("rank", {}).get("tau_by_metric", {})
        if tau_series:
            tau_mean = float(pd.Series(tau_series).mean())

    lines = [
        "# Replication Benchmark Report",
        "",
        f"**Dataset:** {dataset_name} | **Protocol:** {', '.join(protocols.keys()) or 'kfold10'} | **E2E:** {'✅' if e2e else '❌'}",
        "",
        "## Scores",
        f"- Extraction Quality (EQ): {eq:.2f} — "
        f"{'UCI dataset resolved and tables parsed' if eq >= 0.8 else 'Limited extraction'}",
        f"- Code Quality (CQ): {cq:.1f} — "
        f"{'✅ Code executed successfully' if cq == 1.0 else '❌ Execution failed'}",
        f"- Results Match (RM): {rm:.2f} — "
        f"mean Δ={mean_norm_delta:.2f}pp, "
        f"band pass={band_pass:.1f}%, "
        f"τ={tau_mean:.2f}",
        f"- End-to-End (E2E): {e2e}",
    ]

    for protocol_name, payload in protocols.items():
        lines.extend(
            [
                "",
                f"## Comparison: Paper vs Replication (`{protocol_name}`)",
                _build_comparison_table(payload),
            ]
        )

    tau_by_metric = next(iter(protocols.values()), {}).get("rank", {}).get("tau_by_metric", {})
    if tau_by_metric:
        tau_lines = ", ".join(f"{metric}: {value:.2f}" for metric, value in tau_by_metric.items())
    else:
        tau_lines = "No overlapping metrics detected."
    lines.extend(
        [
            "",
            "## Rank Agreement",
            f"- Kendall’s τ by metric: {tau_lines}",
            "",
            "## Plots",
            "- Δ (pp) bar chart per model × metric — not generated (time budget).",
            "- Slopegraph (Paper→Replicated) — not generated (time budget).",
            "",
            "## Warnings & What to Improve",
        ]
    )

    warnings = results_payload.get("warnings", []) + dataset_resolution_meta.get("warnings", [])
    if warnings:
        for warning in warnings:
            lines.append(f"- {warning}")
    else:
        lines.append("- No warnings logged.")

    lines.extend(
        [
            "- Validate hyper-parameter settings directly from the paper if available.",
            "- Consider finer-grained feature-selection replication when source code is provided.",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_results_json(results_payload: Dict[str, Any], output_dir: Path) -> Path:
    path = output_dir / "results.json"
    save_json(results_payload, path)
    return path


def write_unified_comprehensive_report(
    results_payload: Dict[str, Any],
    blueprint: Dict[str, Any],
    dataset_resolution_meta: Dict[str, Any],
    output_dir: Path,
    logger: Optional[logging.Logger] = None,
) -> Path:
    """
    Generate a comprehensive unified HTML report with all results and visualizations.
    """
    figures_dir = output_dir / "figures"
    
    # Generate all visualizations
    if logger:
        logger.info("Generating visualizations...")
    generated_figs = generate_all_visualizations(results_payload, figures_dir, logger)
    
    total_figs = sum(len(figs) for figs in generated_figs.values())
    if logger:
        logger.info(f"Generated {total_figs} visualization(s)")
    
    # Generate unified HTML report
    html_path = output_dir / "COMPREHENSIVE_REPORT.html"
    generate_unified_html_report(
        results_payload,
        blueprint,
        dataset_resolution_meta,
        figures_dir,
        html_path,
    )
    
    if logger:
        logger.info(f"Unified comprehensive report written to: {html_path}")
    
    return html_path

