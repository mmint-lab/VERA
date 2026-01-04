"""
Visualization utilities for generating plots and figures for the replication report.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_delta_bar_chart(
    protocol_payload: Dict[str, Any],
    output_path: Path,
    logger: Optional[logging.Logger] = None,
) -> Optional[Path]:
    """
    Generate a bar chart showing deltas (percentage points) per model and metric.
    """
    try:
        paper_values = protocol_payload.get("paper", {}).get("values", {})
        replicated_values = protocol_payload.get("replicated", {}).get("values", {})
        deltas = protocol_payload.get("deltas", {})
        
        if not deltas:
            if logger:
                logger.info("No deltas to plot (no paper values available).")
            return None
        
        # Prepare data for plotting
        models = []
        metrics = []
        delta_values = []
        
        for model in sorted(deltas.keys()):
            model_deltas = deltas[model]
            for key, value in model_deltas.items():
                if key.endswith("_pp") and isinstance(value, (int, float)):
                    metric = key.replace("_pp", "")
                    models.append(model)
                    metrics.append(metric)
                    delta_values.append(value)
        
        if not delta_values:
            if logger:
                logger.info("No numeric deltas found to plot.")
            return None
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Group by metric
        df = pd.DataFrame({"model": models, "metric": metrics, "delta": delta_values})
        unique_metrics = sorted(df["metric"].unique())
        unique_models = sorted(df["model"].unique())
        
        x = np.arange(len(unique_models))
        width = 0.8 / len(unique_metrics)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_metrics)))
        
        for i, metric in enumerate(unique_metrics):
            metric_data = df[df["metric"] == metric]
            values = [
                metric_data[metric_data["model"] == model]["delta"].values[0]
                if model in metric_data["model"].values else 0
                for model in unique_models
            ]
            offset = (i - len(unique_metrics) / 2) * width + width / 2
            bars = ax.bar(x + offset, values, width, label=metric, color=colors[i])
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                if abs(height) > 0.1:  # Only label significant bars
                    ax.annotate(
                        f'{height:+.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height > 0 else -15),
                        textcoords="offset points",
                        ha='center',
                        va='bottom' if height > 0 else 'top',
                        fontsize=7,
                    )
        
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel('Δ (percentage points)', fontsize=12, fontweight='bold')
        ax.set_title('Replicated - Paper: Delta by Model and Metric', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(unique_models, rotation=45, ha='right')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if logger:
            logger.info("Generated delta bar chart: %s", output_path)
        return output_path
        
    except Exception as e:
        if logger:
            logger.error("Failed to generate delta bar chart: %s", e)
        return None


def generate_slopegraph(
    protocol_payload: Dict[str, Any],
    metric: str,
    output_path: Path,
    logger: Optional[logging.Logger] = None,
) -> Optional[Path]:
    """
    Generate a slopegraph showing Paper → Replicated for a specific metric.
    """
    try:
        paper_values = protocol_payload.get("paper", {}).get("values", {})
        replicated_values = protocol_payload.get("replicated", {}).get("values", {})
        
        if not paper_values:
            if logger:
                logger.info("No paper values to plot slopegraph.")
            return None
        
        # Collect data for the metric
        models = []
        paper_vals = []
        replicated_vals = []
        
        for model in sorted(paper_values.keys()):
            if metric in paper_values[model] and model in replicated_values:
                if metric in replicated_values[model]:
                    models.append(model)
                    paper_vals.append(paper_values[model][metric])
                    replicated_vals.append(replicated_values[model][metric])
        
        if not models:
            if logger:
                logger.info(f"No data for metric '{metric}' to plot slopegraph.")
            return None
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, max(6, len(models) * 0.5)))
        
        # Plot lines
        for i, model in enumerate(models):
            paper_val = paper_vals[i]
            rep_val = replicated_vals[i]
            
            # Determine color based on improvement
            if rep_val > paper_val:
                color = 'green'
            elif rep_val < paper_val:
                color = 'red'
            else:
                color = 'gray'
            
            ax.plot([0, 1], [paper_val, rep_val], marker='o', color=color, linewidth=2, markersize=8)
            
            # Labels
            ax.text(-0.05, paper_val, f'{paper_val:.1f}', ha='right', va='center', fontsize=9)
            ax.text(1.05, rep_val, f'{rep_val:.1f}', ha='left', va='center', fontsize=9)
            ax.text(0.5, (paper_val + rep_val) / 2, model, ha='center', va='bottom', 
                   fontsize=8, style='italic', color=color)
        
        # Formatting
        ax.set_xlim(-0.2, 1.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Paper', 'Replicated'], fontsize=12, fontweight='bold')
        ax.set_ylabel(f'{metric.capitalize()} (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Paper vs Replicated: {metric.capitalize()}', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if logger:
            logger.info("Generated slopegraph for %s: %s", metric, output_path)
        return output_path
        
    except Exception as e:
        if logger:
            logger.error("Failed to generate slopegraph for %s: %s", metric, e)
        return None


def generate_performance_heatmap(
    protocol_payload: Dict[str, Any],
    output_path: Path,
    logger: Optional[logging.Logger] = None,
) -> Optional[Path]:
    """
    Generate a heatmap showing replicated performance across models and metrics.
    """
    try:
        replicated_values = protocol_payload.get("replicated", {}).get("values", {})
        
        if not replicated_values:
            if logger:
                logger.info("No replicated values to plot heatmap.")
            return None
        
        # Build matrix
        models = sorted(replicated_values.keys())
        all_metrics = sorted(
            {metric for model_metrics in replicated_values.values() for metric in model_metrics.keys()}
        )
        
        data = []
        for model in models:
            row = [replicated_values[model].get(metric, np.nan) for metric in all_metrics]
            data.append(row)
        
        df = pd.DataFrame(data, index=models, columns=all_metrics)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(max(10, len(all_metrics) * 1.2), max(6, len(models) * 0.6)))
        
        im = ax.imshow(df.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
        
        # Set ticks
        ax.set_xticks(np.arange(len(all_metrics)))
        ax.set_yticks(np.arange(len(models)))
        ax.set_xticklabels(all_metrics, rotation=45, ha='right')
        ax.set_yticklabels(models)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Performance (%)', rotation=270, labelpad=20, fontsize=11)
        
        # Add text annotations
        for i in range(len(models)):
            for j in range(len(all_metrics)):
                value = df.values[i, j]
                if not np.isnan(value):
                    text_color = 'white' if value < 50 else 'black'
                    ax.text(j, i, f'{value:.1f}', ha='center', va='center', 
                           color=text_color, fontsize=8, fontweight='bold')
        
        ax.set_title('Replicated Performance Heatmap (All Models × Metrics)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if logger:
            logger.info("Generated performance heatmap: %s", output_path)
        return output_path
        
    except Exception as e:
        if logger:
            logger.error("Failed to generate performance heatmap: %s", e)
        return None


def generate_all_visualizations(
    results_payload: Dict[str, Any],
    output_dir: Path,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, List[Path]]:
    """
    Generate all visualizations for the replication report.
    Returns a dictionary mapping visualization type to generated file paths.
    """
    generated = {
        "delta_charts": [],
        "slopegraphs": [],
        "heatmaps": [],
    }
    
    protocols = results_payload.get("protocols", {})
    
    for protocol_name, payload in protocols.items():
        # Delta bar chart
        delta_path = output_dir / f"fig_delta_{protocol_name}.png"
        result = generate_delta_bar_chart(payload, delta_path, logger)
        if result:
            generated["delta_charts"].append(result)
        
        # Performance heatmap
        heatmap_path = output_dir / f"fig_heatmap_{protocol_name}.png"
        result = generate_performance_heatmap(payload, heatmap_path, logger)
        if result:
            generated["heatmaps"].append(result)
        
        # Slopegraphs for key metrics (only if paper values exist)
        paper_values = payload.get("paper", {}).get("values", {})
        if paper_values:
            key_metrics = ["accuracy", "auc", "f1"]
            for metric in key_metrics:
                # Check if metric exists in data
                has_metric = any(
                    metric in model_data for model_data in paper_values.values()
                )
                if has_metric:
                    slope_path = output_dir / f"fig_slope_{metric}_{protocol_name}.png"
                    result = generate_slopegraph(payload, metric, slope_path, logger)
                    if result:
                        generated["slopegraphs"].append(result)
    
    return generated

