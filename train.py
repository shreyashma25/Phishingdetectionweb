"""
train.py — Run this ONCE before starting the server.
Trains and saves the phishing detection model.

Usage:
    python train.py
"""

import sys
from pathlib import Path

# Make sure backend/ is on the import path
sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from phishing_model import train_phishing_model

print("=" * 50)
print("  AI SHIELD — Model Training")
print("=" * 50)

print("\n[1/1] Training phishing detection model...")
try:
    train_phishing_model()
    print("      ✓ Model trained and saved to models/phishing_model.pkl\n")
except Exception as e:
    print(f"      ✗ Failed: {e}\n")
    sys.exit(1)

print("=" * 50)
print("  All models ready. You can now run: python run.py")
print("=" * 50)
