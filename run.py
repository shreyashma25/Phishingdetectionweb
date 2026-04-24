"""
run.py — Start the AI Shield backend server.
Run this after training: python train.py

Usage:
    python run.py
"""

import sys
import subprocess
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishing_model.pkl"

print("=" * 50)
print("  AI SHIELD — Starting Server")
print("=" * 50)

# Check model exists
if not MODEL_PATH.exists():
    print("\n  ✗ Model not found. Run training first:")
    print("      python train.py\n")
    sys.exit(1)

print("\n  ✓ Model found")
print("  ✓ Starting FastAPI server on http://localhost:8000")
print("  ✓ API docs available at http://localhost:8000/docs")
print("\n  Open frontend/index.html in your browser.")
print("  Toggle Demo Mode OFF in the header to use live backend.\n")
print("=" * 50)
print("  Press Ctrl+C to stop the server")
print("=" * 50 + "\n")

subprocess.run([
    sys.executable, "-m", "uvicorn",
    "backend.main:app",
    "--host", "0.0.0.0",
    "--port", "8000",
    "--reload"
])
