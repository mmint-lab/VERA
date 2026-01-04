"""
API endpoints for serving demo results.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from backend.models import DemoSummary, DemoDetail, ThreeWayComparison

logger = logging.getLogger(__name__)

router = APIRouter()

# Base directory for demos
BASE_DIR = Path(__file__).parent.parent.parent
DEMO_DIR = BASE_DIR / "demo"

# Demo configurations
DEMO_CONFIGS = [
    {
        "id": "heart_disease",
        "path": "heart_disease/article",
        "title": "Heart Disease Classification",
        "paper_title": "Article",
        "type": "standard"
    },
    {
        "id": "breast_cancer",
        "path": "breastcancerdetectionand",
        "title": "Breast Cancer Detection",
        "paper_title": "Breast Cancer Detection and Classification",
        "type": "standard"
    },
    {
        "id": "cardiovascular",
        "path": "cardiovasc/article",
        "title": "Cardiovascular Disease Classification",
        "paper_title": "Article",
        "type": "standard"
    },
    {
        "id": "diabetes",
        "path": "diabetes",
        "title": "Diabetes Classification",
        "paper_title": "Article",
        "type": "standard"
    },
    {
        "id": "article1_three_way",
        "path": "article1_kumari/classification-of-diabetes-disease-using-support-vector-machine",
        "title": "Diabetes SVM (Three-Way Validation)",
        "paper_title": "Classification of Diabetes Disease Using Support Vector Machine",
        "type": "three_way"
    }
]


def load_demo_results(demo_path: str) -> Optional[dict]:
    """Load results.json for a demo."""
    results_file = DEMO_DIR / demo_path / "results.json"
    if not results_file.exists():
        logger.warning(f"Results file not found: {results_file}")
        return None
    
    try:
        with open(results_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading {results_file}: {e}")
        return None


def get_demo_figures(demo_path: str) -> List[str]:
    """Get list of figure files for a demo."""
    figures_dir = DEMO_DIR / demo_path / "figures"
    if not figures_dir.exists():
        return []
    
    figures = []
    for fig_file in figures_dir.glob("*.png"):
        # Return relative URL path
        figures.append(f"/api/demos/{demo_path.replace('/', '__')}/figures/{fig_file.name}")
    
    return sorted(figures)


@router.get("/demos", response_model=List[DemoSummary])
async def get_all_demos():
    """Get summary information for all demos."""
    summaries = []
    
    for config in DEMO_CONFIGS:
        results = load_demo_results(config["path"])
        if not results:
            continue
        
        # Extract summary data
        scores = results.get("scores", {})
        protocols = results.get("protocols", {})
        
        # Count models from first protocol
        protocol_name = list(protocols.keys())[0] if protocols else "kfold10"
        paper_values = protocols.get(protocol_name, {}).get("paper", {}).get("values", {})
        models_count = len(paper_values)
        
        summaries.append(DemoSummary(
            id=config["id"],
            title=config["title"],
            dataset=results.get("dataset_name", "Unknown"),
            paper_title=config["paper_title"],
            models_count=models_count,
            rm_score=scores.get("RM", 0.0),
            eq_score=scores.get("EQ", 0.0),
            e2e_score=scores.get("E2E", 0.0),
            demo_type=config["type"],
            path=config["path"]
        ))
    
    return summaries


@router.get("/demos/{demo_id}", response_model=DemoDetail)
async def get_demo_detail(demo_id: str):
    """Get detailed information for a specific demo."""
    # Find demo config
    config = next((c for c in DEMO_CONFIGS if c["id"] == demo_id), None)
    if not config:
        raise HTTPException(status_code=404, detail="Demo not found")
    
    # Load results
    results = load_demo_results(config["path"])
    if not results:
        raise HTTPException(status_code=404, detail="Demo results not found")
    
    # Special handling for Article 1 three-way: remap "Diabetes" to "SVM" in paper values
    if demo_id == "article1_three_way":
        protocols = results.get("protocols", {})
        for protocol_name in protocols:
            paper_vals = protocols[protocol_name].get("paper", {}).get("values", {})
            if "Diabetes" in paper_vals and "SVM" not in paper_vals:
                # Remap Diabetes -> SVM
                paper_vals["SVM"] = paper_vals.pop("Diabetes")
    
    # Get figures
    figures = get_demo_figures(config["path"])
    
    # Check for blueprint, report, code
    demo_path = DEMO_DIR / config["path"]
    has_blueprint = (demo_path / "blueprint.md").exists()
    has_report = (demo_path / "COMPREHENSIVE_REPORT.html").exists()
    has_code = (demo_path / "replication_standalone.py").exists()
    
    return DemoDetail(
        id=demo_id,
        dataset_name=results.get("dataset_name", "Unknown"),
        paper_title=config["paper_title"],
        scores=results.get("scores", {}),
        protocols=results.get("protocols", {}),
        figures=figures,
        has_blueprint=has_blueprint,
        has_report=has_report,
        has_code=has_code
    )


@router.get("/demos/{demo_id}/three-way", response_model=ThreeWayComparison)
async def get_three_way_comparison(demo_id: str):
    """Get three-way comparison data (only for article1_three_way)."""
    if demo_id != "article1_three_way":
        raise HTTPException(status_code=400, detail="Three-way comparison only available for article1_three_way")
    
    # Find demo config
    config = next((c for c in DEMO_CONFIGS if c["id"] == demo_id), None)
    if not config:
        raise HTTPException(status_code=404, detail="Demo not found")
    
    # Load results
    results = load_demo_results(config["path"])
    if not results:
        raise HTTPException(status_code=404, detail="Demo results not found")
    
    # Extract agent accuracy for SVM
    protocols = results.get("protocols", {})
    protocol_name = list(protocols.keys())[0] if protocols else "kfold10"
    agent_values = protocols.get(protocol_name, {}).get("replicated", {}).get("values", {})
    agent_accuracy = agent_values.get("SVM", {}).get("accuracy", 0.0)
    
    # Extract paper accuracy (may be under "Diabetes" or "SVM" key)
    paper_values = protocols.get(protocol_name, {}).get("paper", {}).get("values", {})
    paper_accuracy = paper_values.get("SVM", {}).get("accuracy", 0.0)
    if paper_accuracy == 0.0:
        # Try "Diabetes" key (extraction bug workaround)
        paper_accuracy = paper_values.get("Diabetes", {}).get("accuracy", 78.0)
    
    # Hardcoded thesis value
    thesis_accuracy = 74.0
    
    return ThreeWayComparison(
        original_paper_year=2013,
        original_paper_accuracy=paper_accuracy,
        human_thesis_year=2024,
        human_thesis_accuracy=thesis_accuracy,
        agent_year=2025,
        agent_accuracy=agent_accuracy,
        agent_vs_thesis_delta=agent_accuracy - thesis_accuracy,
        agent_vs_paper_delta=agent_accuracy - paper_accuracy
    )


@router.get("/demos/{demo_id}/figures/{filename}")
async def get_demo_figure(demo_id: str, filename: str):
    """Serve a figure file for a demo."""
    # Find demo config
    config = next((c for c in DEMO_CONFIGS if c["id"] == demo_id), None)
    if not config:
        raise HTTPException(status_code=404, detail="Demo not found")
    
    # Construct file path
    fig_path = DEMO_DIR / config["path"] / "figures" / filename
    
    if not fig_path.exists() or not fig_path.is_file():
        raise HTTPException(status_code=404, detail="Figure not found")
    
    return FileResponse(fig_path)


@router.get("/demos/{demo_id}/blueprint")
async def get_demo_blueprint(demo_id: str):
    """Get the blueprint markdown for a demo."""
    # Find demo config
    config = next((c for c in DEMO_CONFIGS if c["id"] == demo_id), None)
    if not config:
        raise HTTPException(status_code=404, detail="Demo not found")
    
    # Construct file path
    blueprint_path = DEMO_DIR / config["path"] / "blueprint.md"
    
    if not blueprint_path.exists():
        raise HTTPException(status_code=404, detail="Blueprint not found")
    
    with open(blueprint_path, 'r') as f:
        content = f.read()
    
    return {"content": content}


@router.get("/demos/{demo_id}/report")
async def get_demo_report(demo_id: str):
    """Get the HTML report for a demo."""
    # Find demo config
    config = next((c for c in DEMO_CONFIGS if c["id"] == demo_id), None)
    if not config:
        raise HTTPException(status_code=404, detail="Demo not found")
    
    # Construct file path
    report_path = DEMO_DIR / config["path"] / "COMPREHENSIVE_REPORT.html"
    
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    
    with open(report_path, 'r') as f:
        content = f.read()
    
    return HTMLResponse(content=content)


@router.get("/demos/{demo_id}/code")
async def get_demo_code(demo_id: str):
    """Get the standalone replication script for a demo."""
    # Find demo config
    config = next((c for c in DEMO_CONFIGS if c["id"] == demo_id), None)
    if not config:
        raise HTTPException(status_code=404, detail="Demo not found")
    
    # Construct file path
    code_path = DEMO_DIR / config["path"] / "replication_standalone.py"
    
    if not code_path.exists():
        raise HTTPException(status_code=404, detail="Code not found")
    
    with open(code_path, 'r') as f:
        content = f.read()
    
    return {"content": content, "filename": "replication_standalone.py"}

