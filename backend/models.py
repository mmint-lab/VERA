"""
Pydantic models for API request/response validation.
"""

from typing import Dict, List, Optional, Any, Literal
from pydantic import BaseModel, Field


class DemoSummary(BaseModel):
    """Summary information for a demo."""
    id: str
    title: str
    dataset: str
    paper_title: str
    models_count: int
    rm_score: float
    eq_score: float
    e2e_score: float
    demo_type: Literal["standard", "three_way"]
    path: str


class ModelMetrics(BaseModel):
    """Metrics for a single model."""
    accuracy: Optional[float] = None
    auc: Optional[float] = None
    f1: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    specificity: Optional[float] = None


class ProtocolResults(BaseModel):
    """Results for a specific protocol."""
    paper_values: Dict[str, ModelMetrics]
    replicated_values: Dict[str, ModelMetrics]
    deltas: Optional[Dict[str, Dict[str, float]]] = None


class DemoDetail(BaseModel):
    """Detailed information for a demo."""
    id: str
    dataset_name: str
    paper_title: str
    scores: Dict[str, float]
    protocols: Dict[str, Dict[str, Any]]
    figures: List[str]
    has_blueprint: bool
    has_report: bool
    has_code: bool


class ThreeWayComparison(BaseModel):
    """Three-way validation comparison (Paper vs Thesis vs Agent)."""
    original_paper_year: int
    original_paper_accuracy: float
    human_thesis_year: int
    human_thesis_accuracy: float
    agent_year: int
    agent_accuracy: float
    agent_vs_thesis_delta: float
    agent_vs_paper_delta: float

