"""API endpoints for Narrative Analysis System."""

from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
import logging
from src.api_integration import get_analysis_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["analysis"])

# Get the analysis engine
engine = get_analysis_engine()

class AnalysisRequest(BaseModel):
    """Request model for narrative analysis."""
    text: str
    analysis_type: str = "consistency"
    analysis_types: list[str] = ["consistency", "plot", "character"]

class AnalysisResponse(BaseModel):
    """Response model for narrative analysis."""
    status: str
    results: dict
    errors: list[str] = []

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_narrative(request: AnalysisRequest):
    """
    Analyze narrative using ML models for consistency, plot holes, and character development.
    
    Supported analysis_type values:
    - consistency: Plot consistency and coherence
    - timeline: Chronological validation
    - characters: Character development analysis
    - dialogue: Dialogue consistency
    - emotions: Emotional arc analysis
    - plot: Plot structure and holes
    - themes: Thematic analysis
    - comprehensive: All analyses
    """
    try:
        if not request.text or len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        logger.info(f"Analyzing text ({len(request.text)} chars) with type: {request.analysis_type}")
        
        # Use the real analysis engine
        results = engine.analyze(request.text, analysis_type=request.analysis_type)
        
        return AnalysisResponse(
            status=results.get("status", "success"),
            results=results.get("results", {}),
            errors=results.get("errors", [])
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload-text")
async def upload_text(file: UploadFile = File(...)):
    """Upload text file for analysis."""
    try:
        content = await file.read()
        text = content.decode("utf-8")
        logger.info(f"Uploaded file: {file.filename} ({len(text)} chars)")
        return {
            "filename": file.filename,
            "size": len(text),
            "status": "uploaded",
            "text_preview": text[:200] + "..." if len(text) > 200 else text
        }
    except Exception as e:
        logger.error(f"Upload failed: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/models")
async def list_models():
    """List available analysis models and their status."""
    return {
        "available_models": {
            "consistency_checker": "Analyzes plot consistency and contradictions",
            "plot_detector": "Detects plot holes and logical inconsistencies",
            "character_analyzer": "Analyzes character development and consistency",
            "dialogue_analyzer": "Checks dialogue consistency and character voices",
            "emotion_analyzer": "Tracks emotional arcs and consistency",
            "timeline_validator": "Validates chronological consistency",
            "foreshadowing_detector": "Identifies foreshadowing elements",
            "theme_analyzer": "Analyzes thematic consistency",
            "ensemble_classifier": "Neural ensemble for quality scoring"
        },
        "initialized_modules": list(engine.modules.keys()),
        "engine_status": "ready" if engine.initialized else "initializing"
    }

@router.post("/batch-analyze")
async def batch_analyze(requests: list[AnalysisRequest]):
    """Analyze multiple texts in batch."""
    try:
        results = []
        for req in requests:
            analysis = engine.analyze(req.text, analysis_type=req.analysis_type)
            results.append(analysis)
        
        logger.info(f"Batch analysis complete: {len(results)} items")
        return {
            "status": "success",
            "batch_size": len(results),
            "results": results
        }
    except Exception as e:
        logger.error(f"Batch analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/comprehensive-analyze")
async def comprehensive_analyze(request: AnalysisRequest):
    """Run comprehensive analysis with all modules."""
    try:
        logger.info(f"Running comprehensive analysis on {len(request.text)} chars")
        results = engine.analyze(request.text, analysis_type="comprehensive")
        
        return AnalysisResponse(
            status=results.get("status", "success"),
            results=results.get("results", {}),
            errors=results.get("errors", [])
        )
    except Exception as e:
        logger.error(f"Comprehensive analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/engine-status")
async def engine_status():
    """Get analysis engine status and module information."""
    return {
        "engine_initialized": engine.initialized,
        "modules_loaded": len(engine.modules),
        "modules": {
            name: {
                "status": "loaded",
                "type": type(module).__name__
            }
            for name, module in engine.modules.items()
        },
        "capabilities": [
            "consistency",
            "timeline",
            "characters",
            "dialogue",
            "emotions",
            "plot",
            "themes",
            "comprehensive"
        ]
    }

