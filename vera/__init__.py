"""
VERA: Verification Engine for Reproducible Analysis

An autonomous tool that extracts machine learning experiments from research
paper PDFs, replicates benchmarks using UCI canonical datasets, and generates
comprehensive comparison reports.

Usage:
    python -m vera --pdf path/to/paper.pdf
    python -m vera web
"""

from .extraction import extract_blueprint  # noqa: F401
from .dataset import resolve_dataset  # noqa: F401
from .protocols import run_protocols  # noqa: F401
from .comparison import compare_results  # noqa: F401
from .reporting import (
    write_blueprint_markdown,
    write_report_markdown,
    write_results_json,
    write_unified_comprehensive_report,
    ensure_artifact_dir,
)
from .code_generation import generate_replication_script  # noqa: F401
from .utils import (
    configure_logging,
    slugify,
    set_global_seed,
    gather_environment_info,
)  # noqa: F401

__version__ = "0.1.0"
__all__ = [
    "extract_blueprint",
    "resolve_dataset",
    "run_protocols",
    "compare_results",
    "write_blueprint_markdown",
    "write_report_markdown",
    "write_results_json",
    "write_unified_comprehensive_report",
    "ensure_artifact_dir",
    "generate_replication_script",
    "configure_logging",
    "slugify",
    "set_global_seed",
    "gather_environment_info",
]
