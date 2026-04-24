#!/bin/bash
# ─────────────────────────────────────────────
#  AI Shield — One-Click Start (Mac / Linux)
#  Usage: bash start.sh
# ─────────────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════╗"
echo "║      AI SHIELD — STARTUP SCRIPT     ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Step 1: Check Python
if ! command -v python3 &> /dev/null; then
    echo "✗ Python3 not found. Install from https://python.org"
    exit 1
fi
echo "✓ Python3 found: $(python3 --version)"

# Step 2: Install dependencies
echo ""
echo "→ Installing dependencies..."
pip3 install -r requirements.txt -q
echo "✓ Dependencies installed"

# Step 3: Train model if not already trained
MODEL="models/phishing_model.pkl"
if [ ! -f "$MODEL" ]; then
    echo ""
    echo "→ Training phishing model (first time only)..."
    python3 train.py
else
    echo "✓ Model already trained — skipping"
fi

# Step 4: Open browser in background (Mac)
echo ""
echo "→ Opening frontend in browser..."
if command -v open &> /dev/null; then
    open frontend/index.html
elif command -v xdg-open &> /dev/null; then
    xdg-open frontend/index.html
fi

# Step 5: Start server
echo ""
echo "→ Starting backend server at http://localhost:8000"
echo "  API docs: http://localhost:8000/docs"
echo "  Press Ctrl+C to stop"
echo ""
python3 run.py
