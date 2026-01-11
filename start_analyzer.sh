#!/bin/bash

# Backstory Consistency Analyzer - Quick Start Script
# Auto-opens browser and starts server

echo "🎬 Starting Backstory Consistency Analyzer..."
echo "=============================================="
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run setup_local.sh first"
    exit 1
fi

# Check if required packages are installed
echo "📦 Verifying dependencies..."
./.venv/bin/python -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ FastAPI not installed!"
    echo "Installing dependencies..."
    ./.venv/bin/pip install -q -r requirements.txt
fi

echo "✅ Dependencies ready"
echo ""

# Function to open browser after server starts
open_browser() {
    sleep 3
    echo "🌐 Opening browser..."
    
    # Detect OS and open appropriate browser
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        open "http://localhost:8000"
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        xdg-open "http://localhost:8000" 2>/dev/null
    elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
        # Windows
        start "http://localhost:8000"
    fi
}

# Start server in background and open browser
open_browser &

echo "🚀 Starting FastAPI server on http://localhost:8000"
echo "📊 Analysis endpoint: POST /api/v1/story/analyze"
echo "🔗 Health check: GET /api/v1/story/health"
echo "🌐 Web interface: GET /"
echo ""
echo "Features:"
echo "  ✓ Upload text or CSV files"
echo "  ✓ 7 analysis modules"
echo "  ✓ Binary output (1 or 0)"
echo "  ✓ Detailed reasoning"
echo ""
echo "Press Ctrl+C to stop the server"
echo "=============================================="
echo ""

./.venv/bin/python -m uvicorn api.app:app --reload --port 8000 --host 0.0.0.0
