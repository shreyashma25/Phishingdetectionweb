import librosa
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# HOW THIS WORKS (no GPU, no large model needed for MVP):
#
# Real (human) speech has:
#   - High MFCC variance across time  → voice is expressive, changes a lot
#   - High spectral contrast          → clear difference between peaks/valleys
#   - Irregular zero-crossing rate    → natural breath patterns
#   - Higher spectral rolloff spread  → wider frequency usage
#
# Synthetic (TTS/deepfake) speech tends to have:
#   - Low MFCC variance               → very uniform, robotic texture
#   - Low spectral contrast           → flatter frequency response
#   - Regular zero-crossing rate      → unnaturally consistent
#   - Lower spectral flatness range   → less natural noise
#
# We score each signal (0 = definitely real, 1 = likely synthetic),
# then invert to get a "deepfake confidence" score (0–1).
# ---------------------------------------------------------------------------

# Tunable thresholds (calibrated against real speech vs modern TTS)
MFCC_VAR_LOWER    = 15.0    # below this → too robotic (old TTS / flat speech)
MFCC_VAR_UPPER    = 300.0   # above this → too erratic / artificially varied (ElevenLabs, etc.)
CONTRAST_MEAN_THRESHOLD = 20.0
ZCR_STD_THRESHOLD       = 0.015
ROLLOFF_STD_THRESHOLD   = 500.0


def extract_features(file_path: str) -> dict:
    """
    Extract audio features used for deepfake detection.
    Returns a dict of named features.
    """
    y, sr = librosa.load(file_path, sr=None, duration=5)  # max 5s for speed

    # 1. MFCC — 13 coefficients, take variance across time
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_var = float(np.mean(np.var(mfcc, axis=1)))

    # 2. Spectral contrast — difference between peaks and valleys per band
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean = float(np.mean(contrast))

    # 3. Zero-crossing rate standard deviation — real speech is irregular
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_std = float(np.std(zcr))

    # 4. Spectral rolloff standard deviation — spread of energy distribution
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rolloff_std = float(np.std(rolloff))

    # 5. RMS energy variance — real speech has loud/quiet sections
    rms = librosa.feature.rms(y=y)
    rms_var = float(np.var(rms))

    return {
        "mfcc_var":      mfcc_var,
        "contrast_mean": contrast_mean,
        "zcr_std":       zcr_std,
        "rolloff_std":   rolloff_std,
        "rms_var":       rms_var,

        # 6. Spectral flatness — measures how tone-like vs noise-like the audio is.
        # Real speech: varies widely (0.01–0.5+). TTS is unnaturally consistent.
        "flatness_std": float(np.std(
            librosa.feature.spectral_flatness(y=y))),

        # 7. MFCC delta variance — rate of change of MFCC.
        # Real speech: rapid, irregular changes. TTS: smooth, slow transitions.
        "mfcc_delta_var": float(np.mean(np.var(
            librosa.feature.delta(mfcc), axis=1))),
    }


def score_features(features: dict) -> float:
    """
    Convert features into a deepfake score (0.0 = real, 1.0 = synthetic).
    Uses GRADED scoring: the further outside the natural range, the higher the penalty.

    Two-sided MFCC check catches:
      - Old robotic TTS (MFCC too LOW / too uniform)
      - Modern expressive TTS like ElevenLabs (MFCC too HIGH / artificially varied)
    """
    flags = []

    # --- MFCC variance: two-sided graded check ---
    mfcc_var = features["mfcc_var"]
    if mfcc_var < MFCC_VAR_LOWER:
        flags.append(max(0.0, 1.0 - mfcc_var / (MFCC_VAR_LOWER + 1e-9)))
    elif mfcc_var > MFCC_VAR_UPPER:
        flags.append(min(1.0, (mfcc_var - MFCC_VAR_UPPER) / (MFCC_VAR_UPPER + 1e-9)))
    else:
        flags.append(0.0)

    # Low spectral contrast → suspicious (graded)
    contrast_grade = max(0.0, 1.0 - features["contrast_mean"] / (CONTRAST_MEAN_THRESHOLD + 1e-9))
    flags.append(min(1.0, contrast_grade))

    # Too-regular ZCR → suspicious (graded)
    zcr_grade = max(0.0, 1.0 - features["zcr_std"] / (ZCR_STD_THRESHOLD + 1e-9))
    flags.append(min(1.0, zcr_grade))

    # Too-regular spectral rolloff → suspicious (graded)
    rolloff_grade = max(0.0, 1.0 - features["rolloff_std"] / (ROLLOFF_STD_THRESHOLD + 1e-9))
    flags.append(min(1.0, rolloff_grade))

    # Flat RMS energy → suspicious (graded)
    rms_grade = max(0.0, 1.0 - features["rms_var"] / 1e-5)
    flags.append(min(1.0, rms_grade))

    # --- Spectral flatness std: extremely low = unnaturally consistent ---
    # Real speech: flatness_std > 0.05. TTS: much more consistent.
    flatness_std = features.get("flatness_std", 0.05)
    flatness_grade = max(0.0, 1.0 - flatness_std / 0.05)
    flags.append(min(1.0, flatness_grade))

    # --- MFCC delta variance: too smooth → TTS-like ---
    # Real speech: mfcc_delta_var > 5.0. Modern TTS transitions too smoothly.
    delta_var = features.get("mfcc_delta_var", 5.0)
    if delta_var < 1.0:
        delta_grade = max(0.0, 1.0 - delta_var / 1.0)
        flags.append(min(1.0, delta_grade))
    elif delta_var > 500.0:   # artificially large delta → over-engineered TTS
        delta_grade = min(1.0, (delta_var - 500.0) / 500.0)
        flags.append(delta_grade)
    else:
        flags.append(0.0)

    # Weighted average: MFCC & flatness are most discriminative for modern TTS
    weights = [0.30, 0.16, 0.13, 0.11, 0.08, 0.13, 0.09]
    score = sum(f * w for f, w in zip(flags, weights))
    return float(score)


def predict_audio(file_path: str) -> dict:
    """
    Returns deepfake prediction with confidence and raw features.
    """
    if not Path(file_path).exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    features = extract_features(file_path)
    deepfake_score = score_features(features)

    return {
        "deepfake": deepfake_score > 0.28,
        "confidence": round(deepfake_score, 4),
        "risk": "HIGH" if deepfake_score > 0.55 else "MEDIUM" if deepfake_score > 0.28 else "LOW",
        "features": {k: round(v, 4) for k, v in features.items()},
    }


# ---------------------------------------------------------------------------
# UPGRADE PATH (when you have more time):
# Replace score_features() with a trained RandomForest/SVM using ASVspoof 2019
# dataset. The extract_features() function above already gives you the right
# feature vector — just call it on labelled real/fake audio and train a model.
# ---------------------------------------------------------------------------
