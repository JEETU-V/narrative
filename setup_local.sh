#!/bin/bash
# Quick setup script for Narrative Analysis System

set -e

echo "🚀 Setting up Narrative Analysis System..."

# Check Python version
python3_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python3_version"

# Create virtual environment if not exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

# Install development dependencies
echo "📦 Installing development dependencies..."
pip install pytest pytest-asyncio pytest-cov pytest-xdist

echo ""
echo "✅ Setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  source .venv/bin/activate"
echo ""
echo "To run the API server:"
echo "  uvicorn api.app:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "To run tests:"
echo "  pytest tests/ -v"
echo ""
