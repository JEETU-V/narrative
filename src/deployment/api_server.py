"""
FastAPI REST API server for narrative analysis system.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
import uuid
import json
import asyncio
from pathlib import Path
import logging

# Import our modules
from consistency_checker import NarrativeConsistencyChecker
from dialogue_analyzer import DialogueAnalyzer
from timeline_validator import TimelineValidator
from plot_hole_detector import PlotHoleDetector
from model_registry import ModelRegistry, ModelDeployment

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API requests/responses
class AnalysisRequest(BaseModel):
    text: str = Field(..., description="Narrative text to analyze")
    analysis_type: str = Field("full", description="Type of analysis: 'full', 'consistency', 'dialogue', 'timeline', 'plot'")
    model_version: Optional[str] = Field(None, description="Specific model version to use")
    parameters: Optional[Dict[str, Any]] = Field({}, description="Analysis parameters")

class BatchAnalysisRequest(BaseModel):
    texts: List[str] = Field(..., description="List of narrative texts to analyze")
    analysis_type: str = Field("full", description="Type of analysis")
    parallel: bool = Field(False, description="Whether to process in parallel")

class ModelDeployRequest(BaseModel):
    model_name: str
    version: str
    endpoint_name: Optional[str] = None

class TrainingRequest(BaseModel):
    dataset_path: str
    model_config: Dict[str, Any]
    epochs: int = 10
    batch_size: int = 32

class AnalysisResponse(BaseModel):
    request_id: str
    status: str
    analysis_type: str
    results: Optional[Dict[str, Any]] = None
    errors: Optional[List[str]] = None
    processing_time: float
    generated_at: datetime

class BatchAnalysisResponse(BaseModel):
    request_id: str
    status: str
    completed: int
    total: int
    results: List[Dict[str, Any]]
    errors: List[str]
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: List[str]
    active_analyses: int
    uptime: float

# Initialize FastAPI app
app = FastAPI(
    title="Narrative Analysis API",
    description="REST API for narrative consistency checking and analysis",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Global state
class APIServer:
    def __init__(self):
        self.checker = None
        self.dialyzer = None
        self.timeline = None
        self.plot_hole = None
        self.model_registry = None
        self.deployment = None
        self.active_analyses = {}
        self.start_time = datetime.now()
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize analysis components."""
        try:
            # Initialize consistency checker
            self.checker = NarrativeConsistencyChecker()
            
            # Initialize dialogue analyzer
            self.dialyzer = DialogueAnalyzer()
            
            # Initialize timeline validator
            self.timeline = TimelineValidator()
            
            # Initialize plot hole detector
            self.plot_hole = PlotHoleDetector()
            
            # Initialize model registry
            registry_path = Path("models/registry")
            self.model_registry = ModelRegistry(registry_path)
            
            # Initialize deployment manager
            deployment_dir = Path("deployments")
            self.deployment = ModelDeployment(self.model_registry, deployment_dir)
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def get_uptime(self) -> float:
        """Get server uptime in seconds."""
        return (datetime.now() - self.start_time).total_seconds()

api_server = APIServer()

# Dependency for authentication
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API token."""
    # In production, validate against database or config
    token = credentials.credentials
    valid_tokens = ["test_token", "production_token"]  # Load from config
    
    if token not in valid_tokens:
        raise HTTPException(status_code=401, detail="Invalid token")
    
    return token

# API endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Narrative Analysis API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    models_loaded = []
    if api_server.checker:
        models_loaded.append("consistency_checker")
    if api_server.dialyzer:
        models_loaded.append("dialogue_analyzer")
    if api_server.timeline:
        models_loaded.append("timeline_validator")
    if api_server.plot_hole:
        models_loaded.append("plot_hole_detector")
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded=models_loaded,
        active_analyses=len(api_server.active_analyses),
        uptime=api_server.get_uptime()
    )

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_text(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_token)
):
    """
    Analyze narrative text for consistency and other metrics.
    """
    request_id = str(uuid.uuid4())
    start_time = datetime.now()
    
    try:
        logger.info(f"Starting analysis {request_id} for type: {request.analysis_type}")
        
        # Store analysis in active list
        api_server.active_analyses[request_id] = {
            "status": "processing",
            "start_time": start_time
        }
        
        # Process based on analysis type
        results = await _process_analysis(request, request_id)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Remove from active analyses
        api_server.active_analyses.pop(request_id, None)
        
        return AnalysisResponse(
            request_id=request_id,
            status="completed",
            analysis_type=request.analysis_type,
            results=results,
            processing_time=processing_time,
            generated_at=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Analysis failed for {request_id}: {e}")
        
        # Remove from active analyses
        api_server.active_analyses.pop(request_id, None)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return AnalysisResponse(
            request_id=request_id,
            status="failed",
            analysis_type=request.analysis_type,
            errors=[str(e)],
            processing_time=processing_time,
            generated_at=datetime.now()
        )

async def _process_analysis(request: AnalysisRequest, request_id: str) -> Dict[str, Any]:
    """Process analysis request."""
    results = {}
    
    if request.analysis_type == "full" or request.analysis_type == "consistency":
        # Narrative consistency check
        if api_server.checker:
            consistency_results = api_server.checker.check_consistency(request.text)
            results["consistency"] = consistency_results
    
    if request.analysis_type == "full" or request.analysis_type == "dialogue":
        # Dialogue analysis
        if api_server.dialyzer:
            # Extract dialogue from text (simplified)
            dialogue = _extract_dialogue(request.text)
            if dialogue:
                dialogue_results = api_server.dialyzer.analyze_dialogue(dialogue)
                results["dialogue"] = dialogue_results
    
    if request.analysis_type == "full" or request.analysis_type == "timeline":
        # Timeline analysis
        if api_server.timeline:
            timeline_results = api_server.timeline.extract_temporal_expressions(request.text)
            results["timeline"] = timeline_results
            
            # Check consistency
            consistency_check = api_server.timeline.check_consistency()
            results["timeline_consistency"] = consistency_check
    
    if request.analysis_type == "full" or request.analysis_type == "plot":
        # Plot hole detection
        if api_server.plot_hole:
            plot_results = api_server.plot_hole.analyze_plot(request.text)
            results["plot_holes"] = plot_results
    
    return results

def _extract_dialogue(text: str):
    """Extract dialogue from text (simplified)."""
    # This is a simplified implementation
    # In production, use proper dialogue extraction
    lines = text.split('\n')
    dialogue = []
    
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith('"') and line.endswith('"'):
            # Simple dialogue line detection
            speaker = "Unknown"  # Would need speaker detection
            dialogue.append({
                "speaker": speaker,
                "text": line[1:-1],
                "turn_index": i
            })
    
    return dialogue

@app.post("/analyze/batch", response_model=BatchAnalysisResponse)
async def batch_analyze(
    request: BatchAnalysisRequest,
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_token)
):
    """
    Analyze multiple texts in batch.
    """
    request_id = str(uuid.uuid4())
    start_time = datetime.now()
    
    try:
        logger.info(f"Starting batch analysis {request_id} for {len(request.texts)} texts")
        
        results = []
        errors = []
        completed = 0
        
        if request.parallel:
            # Parallel processing (simplified - would use proper async in production)
            import concurrent.futures
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                future_to_text = {
                    executor.submit(_process_single_text, text, request.analysis_type): text 
                    for text in request.texts
                }
                
                for future in concurrent.futures.as_completed(future_to_text):
                    text = future_to_text[future]
                    try:
                        result = future.result(timeout=30)
                        results.append({
                            "text": text[:100] + "..." if len(text) > 100 else text,
                            "result": result
                        })
                        completed += 1
                    except Exception as e:
                        errors.append(f"Failed to process text: {str(e)}")
        else:
            # Sequential processing
            for text in request.texts:
                try:
                    result = _process_single_text(text, request.analysis_type)
                    results.append({
                        "text": text[:100] + "..." if len(text) > 100 else text,
                        "result": result
                    })
                    completed += 1
                except Exception as e:
                    errors.append(f"Failed to process text: {str(e)}")
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return BatchAnalysisResponse(
            request_id=request_id,
            status="completed",
            completed=completed,
            total=len(request.texts),
            results=results,
            errors=errors,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch analysis failed for {request_id}: {e}")
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return BatchAnalysisResponse(
            request_id=request_id,
            status="failed",
            completed=0,
            total=len(request.texts),
            results=[],
            errors=[str(e)],
            processing_time=processing_time
        )

def _process_single_text(text: str, analysis_type: str) -> Dict[str, Any]:
    """Process single text for batch analysis."""
    # Simplified - in production, reuse analysis logic
    request = AnalysisRequest(text=text, analysis_type=analysis_type)
    return asyncio.run(_process_analysis(request, "batch_processing"))

@app.get("/analysis/{request_id}")
async def get_analysis_status(
    request_id: str,
    token: str = Depends(verify_token)
):
    """Get status of a specific analysis."""
    if request_id in api_server.active_analyses:
        return {
            "request_id": request_id,
            "status": "processing",
            "start_time": api_server.active_analyses[request_id]["start_time"]
        }
    
    # Check if result exists in storage
    result_path = Path(f"results/{request_id}.json")
    if result_path.exists():
        with open(result_path, 'r') as f:
            result = json.load(f)
        return {
            "request_id": request_id,
            "status": "completed",
            "result": result
        }
    
    raise HTTPException(status_code=404, detail="Analysis not found")

@app.get("/models", response_model=List[Dict[str, Any]])
async def list_models(
    token: str = Depends(verify_token)
):
    """List all available models."""
    if not api_server.model_registry:
        raise HTTPException(status_code=503, detail="Model registry not available")
    
    try:
        models = api_server.model_registry.list_models()
        return models
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/{model_name}")
async def get_model_versions(
    model_name: str,
    token: str = Depends(verify_token)
):
    """Get versions for a specific model."""
    if not api_server.model_registry:
        raise HTTPException(status_code=503, detail="Model registry not available")
    
    try:
        if model_name not in api_server.model_registry._index:
            raise HTTPException(status_code=404, detail="Model not found")
        
        versions = list(api_server.model_registry._index[model_name].keys())
        return {
            "model_name": model_name,
            "versions": versions,
            "latest": max(versions) if versions else None
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/deploy")
async def deploy_model(
    request: ModelDeployRequest,
    token: str = Depends(verify_token)
):
    """Deploy a model version."""
    if not api_server.deployment:
        raise HTTPException(status_code=503, detail="Deployment manager not available")
    
    try:
        endpoint_url = api_server.deployment.deploy_model(
            request.model_name,
            request.version,
            request.endpoint_name
        )
        
        return {
            "status": "deployed",
            "model": request.model_name,
            "version": request.version,
            "endpoint": endpoint_url,
            "endpoint_url": f"/api/v1/models/{endpoint_url.split('/')[-1]}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/deployments")
async def list_deployments(
    token: str = Depends(verify_token)
):
    """List all active deployments."""
    if not api_server.deployment:
        raise HTTPException(status_code=503, detail="Deployment manager not available")
    
    try:
        deployments = api_server.deployment.list_deployments()
        return deployments
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_model(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_token)
):
    """
    Train a new model (runs in background).
    """
    request_id = str(uuid.uuid4())
    
    # In production, this would start a training job
    background_tasks.add_task(_train_model_background, request, request_id)
    
    return {
        "request_id": request_id,
        "status": "training_started",
        "message": "Training started in background"
    }

async def _train_model_background(request: TrainingRequest, request_id: str):
    """Background task for model training."""
    # This is a placeholder for actual training logic
    logger.info(f"Starting training {request_id}")
    
    # Simulate training
    await asyncio.sleep(5)
    
    logger.info(f"Training completed {request_id}")

@app.get("/stats")
async def get_statistics(
    token: str = Depends(verify_token)
):
    """Get API statistics."""
    stats = {
        "uptime": api_server.get_uptime(),
        "active_analyses": len(api_server.active_analyses),
        "total_models": len(api_server.model_registry._index) if api_server.model_registry else 0,
        "deployments": len(api_server.deployment.config.get('deployments', {})) if api_server.deployment else 0
    }
    
    return stats

@app.get("/export/{request_id}")
async def export_analysis(
    request_id: str,
    format: str = Query("json", regex="^(json|csv|pdf)$"),
    token: str = Depends(verify_token)
):
    """Export analysis results in different formats."""
    # Check if result exists
    result_path = Path(f"results/{request_id}.json")
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    with open(result_path, 'r') as f:
        result = json.load(f)
    
    if format == "json":
        return JSONResponse(content=result)
    
    elif format == "csv":
        # Convert to CSV (simplified)
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Flatten results for CSV
        rows = _flatten_for_csv(result)
        writer.writerows(rows)
        
        return JSONResponse(content={"csv": output.getvalue()})
    
    elif format == "pdf":
        # Generate PDF report
        pdf_path = Path(f"reports/{request_id}.pdf")
        if not pdf_path.exists():
            # Generate PDF
            _generate_pdf_report(result, pdf_path)
        
        return FileResponse(
            path=pdf_path,
            filename=f"analysis_{request_id}.pdf",
            media_type="application/pdf"
        )

def _flatten_for_csv(data: Dict, prefix: str = "") -> List[List[str]]:
    """Flatten nested dict for CSV."""
    rows = []
    
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        
        if isinstance(value, dict):
            rows.extend(_flatten_for_csv(value, full_key))
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, dict):
                    rows.extend(_flatten_for_csv(item, f"{full_key}[{i}]"))
                else:
                    rows.append([f"{full_key}[{i}]", str(item)])
        else:
            rows.append([full_key, str(value)])
    
    return rows

def _generate_pdf_report(data: Dict, output_path: Path):
    """Generate PDF report from analysis results."""
    # This is a placeholder for PDF generation
    # In production, use a library like ReportLab or WeasyPrint
    from fpdf import FPDF
    
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    # Add content
    pdf.cell(200, 10, txt="Narrative Analysis Report", ln=1, align='C')
    pdf.ln(10)
    
    # Add data (simplified)
    for key, value in data.items():
        if isinstance(value, dict):
            pdf.cell(200, 10, txt=f"{key}:", ln=1)
            for subkey, subvalue in value.items():
                pdf.cell(200, 10, txt=f"  {subkey}: {str(subvalue)[:50]}...", ln=1)
        else:
            pdf.cell(200, 10, txt=f"{key}: {str(value)[:100]}...", ln=1)
    
    pdf.output(str(output_path))

# WebSocket endpoint for real-time analysis
from fastapi import WebSocket, WebSocketDisconnect

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)
    
    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)

manager = ConnectionManager()

@app.websocket("/ws/analyze")
async def websocket_analysis(websocket: WebSocket):
    """WebSocket endpoint for real-time analysis."""
    await manager.connect(websocket)
    
    try:
        while True:
            # Receive text to analyze
            data = await websocket.receive_text()
            
            # Parse request
            try:
                request_data = json.loads(data)
                text = request_data.get("text", "")
                analysis_type = request_data.get("analysis_type", "full")
                
                # Process analysis
                request = AnalysisRequest(
                    text=text,
                    analysis_type=analysis_type
                )
                
                results = await _process_analysis(request, "websocket")
                
                # Send results
                await websocket.send_json({
                    "status": "completed",
                    "results": results
                })
                
            except json.JSONDecodeError:
                await websocket.send_json({
                    "status": "error",
                    "message": "Invalid JSON"
                })
            except Exception as e:
                await websocket.send_json({
                    "status": "error",
                    "message": str(e)
                })
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )

# Run the application
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )