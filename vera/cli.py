#!/usr/bin/env python
"""
VERA CLI: Command-line interface for paper replication.

Usage:
    python -m vera --pdf path/to/paper.pdf --output_dir demo/output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from . import (
    compare_results,
    configure_logging,
    ensure_artifact_dir,
    extract_blueprint,
    resolve_dataset,
    run_protocols,
    set_global_seed,
    slugify,
    gather_environment_info,
    write_blueprint_markdown,
    write_report_markdown,
    write_results_json,
    write_unified_comprehensive_report,
    generate_replication_script,
)


DATASET_CHOICES = {
    "auto": None,
    "cleveland_uci": "Cleveland Heart Disease (UCI)",
    "wbc_uci": "Wisconsin Breast Cancer (Diagnostic, UCI)",
    "wbc_sklearn_proxy": "Wisconsin Breast Cancer (Diagnostic, UCI)",
    "statlog_uci": "Statlog Heart (UCI)",
    "pima_uci": "Pima Indians Diabetes (UCI)",
    "iris_uci": "Iris (UCI)",
    "wine_uci": "Wine (UCI)",
    "parkinsons_uci": "Parkinsons (UCI)",
    "variant": "variant",
}


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="vera",
        description="VERA: Verification Engine for Reproducible Analysis"
    )
    parser.add_argument(
        "--pdf", "--pdf_path",
        dest="pdf_path",
        required=True,
        help="Path to the research paper PDF."
    )
    parser.add_argument(
        "--dataset",
        default="auto",
        choices=list(DATASET_CHOICES.keys()),
        help="Dataset override. Default: auto (detected from paper).",
    )
    parser.add_argument(
        "--split",
        default="kfold10",
        help="Comma-separated protocol specifiers (e.g. kfold10,holdout70_30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--models",
        default="auto",
        help="Models to run: 'auto' (paper models only), 'all', or comma-separated list.",
    )
    parser.add_argument(
        "--feature_selection",
        default="none",
        help="Feature selection method (none, chi2, mi, rfe, l1, approximate_metaheuristic).",
    )
    parser.add_argument(
        "--output_dir",
        default="./artifacts",
        help="Directory for output artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    """Run the VERA replication pipeline."""
    args = parse_args(argv)
    pdf_path = Path(args.pdf_path).expanduser()

    blueprint = extract_blueprint(pdf_path)
    paper_slug = blueprint.get("paper", {}).get("slug") or slugify(pdf_path.stem)

    output_root = Path(args.output_dir).expanduser()
    artifact_dir = ensure_artifact_dir(output_root, paper_slug)
    log_path = artifact_dir / "log.txt"
    logger = configure_logging(log_path)
    logger.info("VERA: Verification Engine for Reproducible Analysis")
    logger.info("Artifacts will be written to %s", artifact_dir)

    logger.info("Gathering environment info.")
    env_info = gather_environment_info()
    for key, value in env_info.items():
        logger.info("ENV %s: %s", key, value)

    if args.dataset != "auto":
        override = DATASET_CHOICES[args.dataset]
        if override and override != "variant":
            blueprint.setdefault("dataset", {})["primary"] = override
            logger.info("Dataset override applied: %s", override)

    protocols = [split.strip() for split in args.split.split(",") if split.strip()]
    if not protocols:
        protocols = ["kfold10"]
    requested_models = [model.strip() for model in args.models.split(",") if model.strip()]

    feature_selection = args.feature_selection.lower()
    blueprint.setdefault("models", {})["feature_selection"] = feature_selection

    execution_success = False
    protocol_results = {}
    dataset_meta = {}
    dataset_bundle = None

    try:
        set_global_seed(args.seed)
        logger.info("Random seed set to %s", args.seed)

        dataset_bundle, dataset_meta = resolve_dataset(blueprint, prefer="uci", logger=logger)
        logger.info(
            "Dataset resolved: %s (%s rows, %s features)",
            dataset_bundle.name,
            len(dataset_bundle.X),
            len(dataset_bundle.X.columns),
        )

        write_blueprint_markdown(blueprint, dataset_meta, artifact_dir)

        logger.info("Executing protocols: %s", protocols)
        protocol_results = run_protocols(
            dataset_bundle,
            protocol_requests=protocols,
            model_request=requested_models,
            feature_selection=feature_selection,
            seed=args.seed,
            logger=logger,
            blueprint=blueprint,
        )
        execution_success = True

        executed_models = sorted(
            {model for payload in protocol_results.values() for model in payload.keys()}
        )
        results_payload = compare_results(
            blueprint=blueprint,
            protocol_results=protocol_results,
            dataset_bundle=dataset_bundle,
            executed_models=executed_models,
            requested_models=requested_models,
            execution_success=execution_success,
            logger=logger,
        )

        write_results_json(results_payload, artifact_dir)
        write_report_markdown(results_payload, blueprint, dataset_meta, artifact_dir)
        write_unified_comprehensive_report(results_payload, blueprint, dataset_meta, artifact_dir, logger)
        
        script_path = artifact_dir / "replication_standalone.py"
        generate_replication_script(blueprint, dataset_meta, script_path)
        logger.info("Generated standalone replication script: %s", script_path)
        
        logger.info("Replication pipeline complete.")
        logger.info("View comprehensive report: %s/COMPREHENSIVE_REPORT.html", artifact_dir)
        return_code = 0
    except Exception as exc:
        logger.exception("Replication pipeline failed: %s", exc)
        if dataset_bundle is None:
            try:
                dataset_bundle, dataset_meta = resolve_dataset(blueprint, prefer="uci", logger=logger)
            except Exception:
                class DummyBundle:
                    branch = "uci"
                    name = "Unknown dataset"
                dataset_bundle = DummyBundle()
        executed_models = sorted(
            {model for payload in protocol_results.values() for model in payload.keys()}
        )
        results_payload = compare_results(
            blueprint=blueprint,
            protocol_results=protocol_results,
            dataset_bundle=dataset_bundle,
            executed_models=executed_models,
            requested_models=requested_models,
            execution_success=False,
            logger=logger,
        )
        write_results_json(results_payload, artifact_dir)
        write_report_markdown(results_payload, blueprint, dataset_meta, artifact_dir)
        write_unified_comprehensive_report(results_payload, blueprint, dataset_meta, artifact_dir, logger)
        
        try:
            script_path = artifact_dir / "replication_standalone.py"
            generate_replication_script(blueprint, dataset_meta, script_path)
            logger.info("Generated standalone replication script: %s", script_path)
        except Exception as script_error:
            logger.warning("Could not generate standalone script: %s", script_error)
        
        return_code = 1

    return return_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

