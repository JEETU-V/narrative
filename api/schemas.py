"""Pydantic schemas for API requests and responses."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime

class TextAnalysisRequest(BaseModel):
    """Request schema for text analysis."""
    text: str = Field(..., min_length=1, description="Text to analyze")
    analysis_types: List[str] = Field(
        default=["consistency", "plot", "character"],
        description="Types of analysis to perform"
    )
    language: str = Field(default="en", description="Language of the text")

class ConsistencyResult(BaseModel):
    """Consistency analysis result."""
    score: float = Field(..., ge=0, le=1, description="Consistency score 0-1")
    issues: List[str] = Field(default=[], description="Found consistency issues")

class PlotAnalysisResult(BaseModel):
    """Plot analysis result."""
    holes: List[str] = Field(default=[], description="Detected plot holes")
    timeline_issues: List[str] = Field(default=[], description="Timeline inconsistencies")

class CharacterAnalysisResult(BaseModel):
    """Character analysis result."""
    arcs: Dict[str, Any] = Field(default={}, description="Character development arcs")
    relationships: Dict[str, Any] = Field(default={}, description="Character relationships")

class AnalysisResponse(BaseModel):
    """Response schema for analysis."""
    id: str = Field(..., description="Analysis ID")
    status: str = Field(..., description="Status: success or error")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    consistency: Optional[ConsistencyResult] = None
    plot: Optional[PlotAnalysisResult] = None
    character: Optional[CharacterAnalysisResult] = None
    errors: List[str] = Field(default=[], description="Any errors encountered")
