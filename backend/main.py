import os
import sys
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Fix import path so this works when run from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phishing_model import predict_phishing
from audio_model import predict_audio
from image_model import predict_image

# ---------------------------------------------------------------------------
# Temp folder for uploaded audio (lives inside the project, not root)
# ---------------------------------------------------------------------------
TEMP_DIR = Path(__file__).resolve().parent.parent / "temp"
TEMP_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Clean up any leftover temp files from previous crashed sessions
    for f in TEMP_DIR.glob("*.tmp_audio*"):
        f.unlink(missing_ok=True)
    for f in TEMP_DIR.glob("*.tmp_image*"):
        f.unlink(missing_ok=True)
    yield


app = FastAPI(
    title="Deep Shield API",
    description="Real-time phishing and deepfake detection",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend on Vercel (and localhost for development)
ALLOWED_ORIGINS = [
    "*",                                # dev convenience — narrow in production
    "https://*.vercel.app",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/")
def home():
    return {"status": "ok", "service": "Deep Shield API", "version": "1.0.0"}


@app.get("/health")
def health():
    """Health check endpoint used by Render, Railway, and load balancers."""
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# Phishing detection — accepts text via query param or JSON body
# ---------------------------------------------------------------------------
@app.post("/detect/phishing")
async def detect_phishing(text: str = Query(..., min_length=1, description="Email or message text to analyse")):
    try:
        score = predict_phishing(text)
        return {
            "input_preview": text[:120] + "..." if len(text) > 120 else text,
            "phishing_score": round(score, 4),
            "risk": "HIGH" if score > 0.65 else "MEDIUM" if score > 0.35 else "LOW",
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Model not ready: {e}. Train it first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Audio deepfake detection — accepts an uploaded audio file
# ---------------------------------------------------------------------------
@app.post("/detect/audio")
async def detect_audio(file: UploadFile = File(...)):
    # Save to a unique temp path so concurrent requests don't collide
    temp_path = TEMP_DIR / f"tmp_audio_{uuid.uuid4().hex}_{file.filename}"

    try:
        # Write uploaded file to disk
        content = await file.read()
        temp_path.write_bytes(content)

        result = predict_audio(str(temp_path))
        return result

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Always clean up, even if prediction crashed
        temp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Image deepfake detection — accepts an uploaded image file
# ---------------------------------------------------------------------------
@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """Analyse an image for AI-generation or manipulation artifacts."""
    suffix = Path(file.filename).suffix.lower() or ".jpg"
    temp_path = TEMP_DIR / f"tmp_image_{uuid.uuid4().hex}{suffix}"

    try:
        content = await file.read()
        temp_path.write_bytes(content)
        result = predict_image(str(temp_path))
        return result

    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        temp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Combined threat score
# ---------------------------------------------------------------------------
@app.post("/detect/combined")
async def combined(
    text: str = Query(..., min_length=1, description="Email or message text"),
    file: UploadFile = File(...),
):
    temp_path = TEMP_DIR / f"tmp_audio_{uuid.uuid4().hex}_{file.filename}"

    try:
        # --- Phishing score ---
        phishing_score = predict_phishing(text)

        # --- Audio score ---
        content = await file.read()
        temp_path.write_bytes(content)
        audio_result = predict_audio(str(temp_path))
        audio_score = audio_result["confidence"]

        # --- Weighted fusion ---
        # Phishing text signal is stronger (0.6) than audio alone (0.4)
        # Only use audio as suspicious if deepfake was actually detected
        audio_contribution = audio_score if audio_result["deepfake"] else audio_score * 0.5
        threat_score = (phishing_score * 0.6) + (audio_contribution * 0.4)
        threat_score = round(min(threat_score, 1.0), 4)

        overall_risk = "HIGH" if threat_score > 0.65 else "MEDIUM" if threat_score > 0.35 else "LOW"

        return {
            "phishing_score": round(phishing_score, 4),
            "phishing_risk": "HIGH" if phishing_score > 0.65 else "MEDIUM" if phishing_score > 0.35 else "LOW",
            "audio_confidence": round(audio_score, 4),
            "deepfake_detected": audio_result["deepfake"],
            "audio_risk": audio_result["risk"],
            "final_threat_score": threat_score,
            "overall_risk": overall_risk,
            "action": _suggest_action(overall_risk),
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        temp_path.unlink(missing_ok=True)


def _suggest_action(risk: str) -> str:
    return {
        "HIGH":   "Block immediately and report to security team.",
        "MEDIUM": "Proceed with caution. Verify sender identity before acting.",
        "LOW":    "Appears safe. Stay alert for unusual requests.",
    }[risk]


# ---------------------------------------------------------------------------
# Run directly: python main.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
