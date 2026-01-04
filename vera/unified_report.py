"""
Unified comprehensive report generator combining all outputs into a single document.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def _image_to_base64(image_path: Path) -> str:
    """Convert image file to base64 for embedding in HTML."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _format_comparison_table_html(protocol_payload: Dict[str, Any]) -> str:
    """Generate HTML table for paper vs replicated comparison."""
    paper_values = protocol_payload.get("paper", {}).get("values", {})
    replicated_values = protocol_payload.get("replicated", {}).get("values", {})
    cv_stds = protocol_payload.get("replicated", {}).get("cv_stds", {})
    deltas = protocol_payload.get("deltas", {})
    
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
    
    html = ['<table class="comparison-table">']
    html.append('<thead><tr>')
    html.append('<th>Model</th><th>Metric</th><th>Paper</th>')
    html.append('<th>Replicated (±std)</th><th>Δ (pp)</th><th>Status</th>')
    html.append('</tr></thead>')
    html.append('<tbody>')
    
    for model in models:
        for metric in metrics:
            paper_val = paper_values.get(model, {}).get(metric)
            repl_val = replicated_values.get(model, {}).get(metric)
            std_val = cv_stds.get(model, {}).get(metric)
            delta_payload = deltas.get(model, {})
            delta_val = delta_payload.get(f"{metric}_pp")
            within_band = delta_payload.get("within_band", {}).get(metric) if delta_payload else None
            
            paper_str = f"{paper_val:.2f}" if paper_val is not None else "-"
            
            if repl_val is not None and not pd.isna(repl_val):
                if std_val and not pd.isna(std_val):
                    repl_str = f"{repl_val:.2f} ± {std_val:.2f}"
                else:
                    repl_str = f"{repl_val:.2f}"
            else:
                repl_str = "-"
            
            delta_str = f"{delta_val:+.2f}" if delta_val is not None else "-"
            
            if within_band is True:
                status = '<span class="status-pass">✓ Within Band</span>'
                row_class = 'row-pass'
            elif within_band is False:
                status = '<span class="status-fail">✗ Outside Band</span>'
                row_class = 'row-fail'
            else:
                status = '<span class="status-na">- N/A</span>'
                row_class = ''
            
            html.append(f'<tr class="{row_class}">')
            html.append(f'<td><strong>{model}</strong></td>')
            html.append(f'<td>{metric}</td>')
            html.append(f'<td>{paper_str}</td>')
            html.append(f'<td>{repl_str}</td>')
            html.append(f'<td>{delta_str}</td>')
            html.append(f'<td>{status}</td>')
            html.append('</tr>')
    
    html.append('</tbody></table>')
    return '\n'.join(html)


def generate_unified_html_report(
    results_payload: Dict[str, Any],
    blueprint: Dict[str, Any],
    dataset_meta: Dict[str, Any],
    figures_dir: Path,
    output_path: Path,
) -> Path:
    """
    Generate a comprehensive unified HTML report with all information and visualizations.
    """
    paper_info = blueprint.get("paper", {})
    dataset_info = blueprint.get("dataset", {})
    protocol_info = blueprint.get("protocol", {})
    models_info = blueprint.get("models", {})
    metrics_info = blueprint.get("metrics", {})
    extraction_info = blueprint.get("extraction", {})
    
    scores = results_payload.get("scores", {})
    protocols = results_payload.get("protocols", {})
    warnings = results_payload.get("warnings", []) + dataset_meta.get("warnings", [])
    
    # Collect figure paths
    figure_files = sorted(figures_dir.glob("*.png")) if figures_dir.exists() else []
    
    html = [
        '<!DOCTYPE html>',
        '<html lang="en">',
        '<head>',
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        f'<title>Replication Report: {paper_info.get("title", "Unknown")}</title>',
        '<style>',
        '''
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            line-height: 1.6; 
            color: #333; 
            background: #f5f5f5;
            padding: 20px;
        }
        .container { 
            max-width: 1400px; 
            margin: 0 auto; 
            background: white; 
            padding: 40px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            border-radius: 8px;
        }
        h1 { 
            color: #2c3e50; 
            border-bottom: 4px solid #3498db; 
            padding-bottom: 15px; 
            margin-bottom: 30px;
            font-size: 2.5em;
        }
        h2 { 
            color: #34495e; 
            margin-top: 40px; 
            margin-bottom: 20px; 
            padding-bottom: 10px;
            border-bottom: 2px solid #ecf0f1;
            font-size: 1.8em;
        }
        h3 { 
            color: #7f8c8d; 
            margin-top: 25px; 
            margin-bottom: 15px;
            font-size: 1.3em;
        }
        .header-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .header-card h1 {
            color: white;
            border-bottom: 2px solid rgba(255,255,255,0.3);
            margin-bottom: 20px;
        }
        .header-meta {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .header-meta-item {
            background: rgba(255,255,255,0.1);
            padding: 12px;
            border-radius: 5px;
        }
        .header-meta-item strong {
            display: block;
            font-size: 0.9em;
            opacity: 0.9;
            margin-bottom: 5px;
        }
        .scores-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }
        .score-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            transition: transform 0.2s;
        }
        .score-card:hover {
            transform: translateY(-5px);
        }
        .score-card.eq { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
        .score-card.cq { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
        .score-card.rm { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
        .score-card.e2e { background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); }
        .score-value {
            font-size: 3em;
            font-weight: bold;
            display: block;
            margin: 10px 0;
        }
        .score-label {
            font-size: 1.1em;
            opacity: 0.95;
            display: block;
            margin-bottom: 5px;
        }
        .score-desc {
            font-size: 0.85em;
            opacity: 0.85;
        }
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .info-card {
            background: #f8f9fa;
            border-left: 4px solid #3498db;
            padding: 20px;
            border-radius: 5px;
        }
        .info-card h3 {
            margin-top: 0;
            color: #3498db;
        }
        .info-card ul {
            list-style: none;
            margin-top: 10px;
        }
        .info-card li {
            padding: 8px 0;
            border-bottom: 1px solid #e0e0e0;
        }
        .info-card li:last-child {
            border-bottom: none;
        }
        .info-card li strong {
            display: inline-block;
            min-width: 120px;
            color: #555;
        }
        table.comparison-table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.95em;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
        table.comparison-table thead tr {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            text-align: left;
        }
        table.comparison-table th,
        table.comparison-table td {
            padding: 12px 15px;
        }
        table.comparison-table tbody tr {
            border-bottom: 1px solid #ddd;
        }
        table.comparison-table tbody tr:nth-of-type(even) {
            background: #f8f9fa;
        }
        table.comparison-table tbody tr:hover {
            background: #e3f2fd;
        }
        table.comparison-table tbody tr.row-pass {
            background: #e8f5e9;
        }
        table.comparison-table tbody tr.row-fail {
            background: #ffebee;
        }
        .status-pass { color: #27ae60; font-weight: bold; }
        .status-fail { color: #e74c3c; font-weight: bold; }
        .status-na { color: #95a5a6; }
        .warning-box {
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            margin: 20px 0;
            border-radius: 5px;
        }
        .warning-box ul {
            margin-left: 20px;
            margin-top: 10px;
        }
        .warning-box li {
            margin: 5px 0;
        }
        .figure {
            margin: 30px 0;
            text-align: center;
        }
        .figure img {
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .figure-caption {
            margin-top: 10px;
            font-style: italic;
            color: #666;
        }
        .metrics-summary {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            margin: 20px 0;
        }
        .metric-badge {
            background: #3498db;
            color: white;
            padding: 8px 15px;
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: 500;
        }
        .success-badge {
            background: #27ae60;
            color: white;
            padding: 5px 12px;
            border-radius: 15px;
            font-size: 0.85em;
            display: inline-block;
            margin-left: 10px;
        }
        .section-separator {
            margin: 50px 0;
            border: none;
            border-top: 2px dashed #ddd;
        }
        @media print {
            body { background: white; padding: 0; }
            .container { box-shadow: none; }
        }
        ''',
        '</style>',
        '</head>',
        '<body>',
        '<div class="container">',
    ]
    
    # Header Card
    html.append('<div class="header-card">')
    html.append(f'<h1>📊 Replication Benchmark Report</h1>')
    html.append('<div class="header-meta">')
    html.append(f'<div class="header-meta-item"><strong>Paper:</strong> {paper_info.get("title", "Unknown")}</div>')
    html.append(f'<div class="header-meta-item"><strong>Dataset:</strong> {results_payload.get("dataset_name", "Unknown")}</div>')
    html.append(f'<div class="header-meta-item"><strong>Protocol:</strong> {", ".join(protocols.keys())}</div>')
    
    e2e_icon = "✅" if scores.get("E2E") == 1 else "❌"
    html.append(f'<div class="header-meta-item"><strong>E2E Status:</strong> {e2e_icon} {"Success" if scores.get("E2E") == 1 else "Failed"}</div>')
    html.append('</div>')
    html.append('</div>')
    
    # Scores Section
    html.append('<h2>📈 Evaluation Scores</h2>')
    html.append('<div class="scores-grid">')
    
    eq = scores.get("EQ", 0.0)
    cq = scores.get("CQ", 0.0)
    rm = scores.get("RM", 0.0)
    e2e = scores.get("E2E", 0)
    
    html.append('<div class="score-card eq">')
    html.append('<span class="score-label">Extraction Quality</span>')
    html.append(f'<span class="score-value">{eq:.2f}</span>')
    html.append('<span class="score-desc">Dataset, models, metrics detection</span>')
    html.append('</div>')
    
    html.append('<div class="score-card cq">')
    html.append('<span class="score-label">Code Quality</span>')
    html.append(f'<span class="score-value">{cq:.1f}</span>')
    html.append(f'<span class="score-desc">{"✅ Executed successfully" if cq == 1.0 else "❌ Execution failed"}</span>')
    html.append('</div>')
    
    html.append('<div class="score-card rm">')
    html.append('<span class="score-label">Results Match</span>')
    html.append(f'<span class="score-value">{rm:.2f}</span>')
    html.append('<span class="score-desc">Delta, band pass, rank agreement</span>')
    html.append('</div>')
    
    html.append('<div class="score-card e2e">')
    html.append('<span class="score-label">End-to-End</span>')
    html.append(f'<span class="score-value">{e2e:.1f}</span>')
    html.append(f'<span class="score-desc">{"✅ Complete pipeline" if e2e == 1.0 else "❌ Pipeline failed"}</span>')
    html.append('</div>')
    
    html.append('</div>')
    
    # Extraction Summary
    html.append('<h2>📝 Extraction Summary</h2>')
    html.append('<div class="info-grid">')
    
    html.append('<div class="info-card">')
    html.append('<h3>📄 Paper Information</h3>')
    html.append('<ul>')
    html.append(f'<li><strong>Title:</strong> {paper_info.get("title", "Unknown")}</li>')
    html.append(f'<li><strong>Venue/Year:</strong> {paper_info.get("venue_year", "Unknown")}</li>')
    html.append(f'<li><strong>PDF Path:</strong> {paper_info.get("pdf_path", "Unknown")}</li>')
    html.append(f'<li><strong>Tables Parsed:</strong> {extraction_info.get("parsed_tables", 0)}</li>')
    html.append(f'<li><strong>Text Segments:</strong> {extraction_info.get("parsed_text_segments", 0)}</li>')
    html.append('</ul>')
    html.append('</div>')
    
    html.append('<div class="info-card">')
    html.append('<h3>🗂️ Dataset Information</h3>')
    html.append('<ul>')
    html.append(f'<li><strong>Name:</strong> {dataset_info.get("primary", "Unknown")}</li>')
    html.append(f'<li><strong>Rows:</strong> {dataset_info.get("sample_size", "Unknown")}</li>')
    html.append(f'<li><strong>Features:</strong> {dataset_info.get("feature_count", "Unknown")}</li>')
    html.append(f'<li><strong>Missing Policy:</strong> {dataset_info.get("missing_policy", "Not specified")}</li>')
    html.append(f'<li><strong>Positive Class:</strong> {dataset_info.get("class_mapping", {}).get("positive", "Unknown")}</li>')
    html.append('</ul>')
    html.append('</div>')
    
    html.append('<div class="info-card">')
    html.append('<h3>⚙️ Protocol & Models</h3>')
    html.append('<ul>')
    html.append(f'<li><strong>Protocol:</strong> {", ".join(protocol_info.get("detected", ["Unknown"]))}</li>')
    html.append(f'<li><strong>Models Detected:</strong> {len(models_info.get("detected", []))}</li>')
    html.append(f'<li><strong>Feature Selection:</strong> {models_info.get("feature_selection", "none")}</li>')
    html.append('</ul>')
    html.append('<div class="metrics-summary">')
    for model in models_info.get("detected", []):
        html.append(f'<span class="metric-badge">{model}</span>')
    html.append('</div>')
    html.append('</div>')
    
    html.append('<div class="info-card">')
    html.append('<h3>📊 Metrics</h3>')
    html.append('<div class="metrics-summary">')
    for metric in metrics_info.get("detected", []):
        html.append(f'<span class="metric-badge">{metric}</span>')
    html.append('</div>')
    html.append('</div>')
    
    html.append('</div>')
    
    # Results for each protocol
    for protocol_name, protocol_payload in protocols.items():
        html.append('<hr class="section-separator">')
        html.append(f'<h2>🔬 Results: {protocol_name}</h2>')
        
        # Aggregates
        aggregate = protocol_payload.get("aggregate", {})
        rank_tau = protocol_payload.get("rank", {}).get("tau_by_metric", {})
        
        html.append('<div class="info-grid">')
        html.append('<div class="info-card">')
        html.append('<h3>Summary Statistics</h3>')
        html.append('<ul>')
        html.append(f'<li><strong>Mean |Δ|:</strong> {aggregate.get("mean_norm_ae", 1.0) * 100:.2f} pp</li>')
        html.append(f'<li><strong>Band Pass Rate:</strong> {aggregate.get("rb_rate", 0.0) * 100:.1f}%</li>')
        html.append(f'<li><strong>Cells Compared:</strong> {aggregate.get("cell_count", 0)}</li>')
        html.append('</ul>')
        html.append('</div>')
        
        if rank_tau:
            html.append('<div class="info-card">')
            html.append('<h3>Rank Agreement (Kendall τ)</h3>')
            html.append('<ul>')
            for metric, tau in rank_tau.items():
                html.append(f'<li><strong>{metric}:</strong> {tau:.3f}</li>')
            html.append('</ul>')
            html.append('</div>')
        
        html.append('</div>')
        
        # Comparison Table
        html.append('<h3>📋 Detailed Comparison</h3>')
        html.append(_format_comparison_table_html(protocol_payload))
        
        # Visualizations for this protocol
        protocol_figures = [f for f in figure_files if protocol_name in f.name]
        if protocol_figures:
            html.append('<h3>📊 Visualizations</h3>')
            for fig_path in sorted(protocol_figures):
                html.append('<div class="figure">')
                img_data = _image_to_base64(fig_path)
                html.append(f'<img src="data:image/png;base64,{img_data}" alt="{fig_path.stem}">')
                html.append(f'<div class="figure-caption">Figure: {fig_path.stem.replace("_", " ").title()}</div>')
                html.append('</div>')
    
    # Warnings
    if warnings:
        html.append('<hr class="section-separator">')
        html.append('<h2>⚠️ Warnings & Assumptions</h2>')
        html.append('<div class="warning-box">')
        html.append('<strong>Please review the following:</strong>')
        html.append('<ul>')
        for warning in warnings:
            html.append(f'<li>{warning}</li>')
        html.append('</ul>')
        html.append('</div>')
    
    # Footer
    html.append('<hr class="section-separator">')
    html.append('<p style="text-align: center; color: #888; margin-top: 40px;">')
    html.append('Generated by UCI-First PDF→Replication Benchmark Bot')
    html.append('</p>')
    
    html.append('</div>')
    html.append('</body>')
    html.append('</html>')
    
    output_path.write_text('\n'.join(html), encoding='utf-8')
    return output_path

