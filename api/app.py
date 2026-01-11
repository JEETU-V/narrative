"""FastAPI application for Narrative Analysis System."""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import logging

from api import endpoints, middleware, story_endpoints
from config.config import APIConfig

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create default API config
api_config = APIConfig()

# Create FastAPI app
app = FastAPI(
    title="Narrative Analysis API",
    description="API for analyzing narrative consistency, plot structure, and character development",
    version="0.1.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=api_config.cors_origins,
    allow_credentials=True,
    allow_methods=api_config.cors_methods,
    allow_headers=api_config.cors_headers,
)

# Add custom middleware
app.add_middleware(middleware.LoggingMiddleware)

# Include routers
app.include_router(endpoints.router)
app.include_router(story_endpoints.router)

# Serve static files (HTML interface)
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static')
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Root endpoint for analyzer
@app.get("/")
async def root():
    """Root endpoint - show analyzer interface"""
    static_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'analyzer.html')
    if os.path.exists(static_file):
        return FileResponse(static_file)
    else:
        return {
            "service": "Narrative Analysis API",
            "version": "0.1.0",
            "docs": "/docs",
            "health": "/health",
            "analyzer": "Visit http://localhost:8000/ for web interface"
        }

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring."""
    return JSONResponse(
        status_code=200,
        content={"status": "healthy", "service": "narrative-analysis-api"}
    )

@app.on_event("startup")
async def startup_event():
    """Initialize on app startup."""
    logger.info("Narrative Analysis API starting up...")
    # Add initialization logic here

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on app shutdown."""
    logger.info("Narrative Analysis API shutting down...")
    # Add cleanup logic here

def main():
    """Entry point for console script."""
    import uvicorn
    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("ENV") == "development"
    )

if __name__ == "__main__":
    main()
