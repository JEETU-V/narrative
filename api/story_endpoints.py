"""Story Analysis Endpoint"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import logging
from src.backstory_analyzer import get_backstory_analyzer, ConsistencyVerdict

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/story", tags=["story-analysis"])

class StoryAnalysisRequest(BaseModel):
    """Request for story-backstory consistency analysis"""
    narrative: str  # Full text of the story
    backstory: str  # Character backstory and background
    character_name: Optional[str] = None  # Optional character name

class ModuleResult(BaseModel):
    """Single module analysis result"""
    module_name: str
    verdict: int  # 0 or 1
    score: float
    reasoning: str

class StoryAnalysisResponse(BaseModel):
    """Response for story analysis"""
    overall_verdict: int  # 1 = Consistent, 0 = Contradicts
    confidence: float
    module_results: list[ModuleResult]
    final_reasoning: str
    summary: str

@router.post("/analyze", response_model=StoryAnalysisResponse)
async def analyze_story(request: StoryAnalysisRequest):
    """
    Analyze narrative consistency against backstory
    
    Returns binary output (1 = Consistent, 0 = Contradicts) with detailed reasoning
    
    Modules used:
    1. Timeline Consistency - Check for age and date inconsistencies
    2. Character Arc - Verify character development aligns with backstory
    3. Knowledge Consistency - Ensure character knows what they should
    4. Emotional Coherence - Check emotional consistency
    5. Plot Causality - Verify actions are justified by backstory
    6. Rule Consistency - Check world rule violations
    7. Relationship Dynamics - Verify relationship consistency
    """
    
    try:
        if not request.narrative or len(request.narrative.strip()) < 50:
            raise HTTPException(status_code=400, detail="Narrative must be at least 50 characters")
        
        if not request.backstory or len(request.backstory.strip()) < 30:
            raise HTTPException(status_code=400, detail="Backstory must be at least 30 characters")
        
        logger.info(f"Analyzing story: {len(request.narrative)} chars, backstory: {len(request.backstory)} chars")
        
        # Get analyzer and run analysis
        analyzer = get_backstory_analyzer()
        verdict: ConsistencyVerdict = analyzer.analyze_consistency(
            request.narrative,
            request.backstory
        )
        
        # Convert module results
        module_results = [
            ModuleResult(
                module_name=result.module_name,
                verdict=result.verdict,
                score=result.score,
                reasoning=result.reasoning
            )
            for result in verdict.module_results
        ]
        
        # Create summary
        summary = (
            f"Analysis of '{request.character_name}' backstory consistency:\n"
            f"• Consistent: {verdict.consistency_count}/7 modules\n"
            f"• Contradicts: {verdict.contradiction_count}/7 modules\n"
            f"• Confidence: {verdict.confidence*100:.1f}%\n"
            f"• Result: {'✓ CONSISTENT' if verdict.overall_verdict == 1 else '✗ CONTRADICTS'}"
        )
        
        return StoryAnalysisResponse(
            overall_verdict=verdict.overall_verdict,
            confidence=verdict.confidence,
            module_results=module_results,
            final_reasoning=verdict.final_reasoning,
            summary=summary
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@router.get("/health")
async def story_analysis_health():
    """Health check for story analysis"""
    try:
        analyzer = get_backstory_analyzer()
        return {
            "status": "healthy",
            "modules_available": 7,
            "modules": [
                "Timeline Consistency",
                "Character Arc Consistency",
                "Knowledge Consistency",
                "Emotional Coherence",
                "Plot Causality",
                "Rule Consistency",
                "Relationship Dynamics"
            ]
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}
