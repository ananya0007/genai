#!/bin/bash
# Lumen DocQA - Startup script
set -e

echo ""
echo "  ╔════════════════════════════════════╗"
echo "  ║   Lumen — Document Intelligence    ║"
echo "  ╚════════════════════════════════════╝"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "  ✗  Python 3 is required. Install from https://python.org"
    exit 1
fi

# Create venv if needed
if [ ! -d ".venv" ]; then
    echo "  → Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate venv
source .venv/bin/activate

# Install deps
echo "  → Installing dependencies..."
pip install -q -r requirements.txt

echo ""
echo "  ✓  Starting server at http://localhost:8000"
echo "  ✓  Press Ctrl+C to stop"
echo ""

uvicorn server:app --host 0.0.0.0 --port 8000 --reload
