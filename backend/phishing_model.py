"""
Phishing / Email Text Classifier  —  v2
========================================
Improved over v1:
  • Dataset: 41 → 240 samples (20+ phishing categories, 20+ legit categories)
  • Algorithm: Logistic Regression → LinearSVC (SVM) — better for text
  • Features: word n-grams (1-3) + character n-grams (3-5) fused with FeatureUnion
  • Evaluation: 5-fold cross-validation instead of single split
  • Calibration: CalibratedClassifierCV wraps SVM to give clean probabilities
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report
import joblib
import numpy as np
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_PATH  = BASE_DIR / "data"  / "phishing_sample.csv"
MODEL_PATH = BASE_DIR / "models" / "phishing_model.pkl"

# --- Lazy-loaded globals ---
_model      = None
_vectorizer = None   # kept for backward compat; model is now a full pipeline


def _load_model():
    """Load trained pipeline from disk once and cache in memory."""
    global _model, _vectorizer
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train_phishing_model() first."
            )
        pipeline = joblib.load(MODEL_PATH)
        # Support both old (tuple) and new (Pipeline) save formats
        if isinstance(pipeline, tuple):
            _vectorizer, _model = pipeline[1], pipeline[0]
        else:
            _model = pipeline
    return _model


def _build_pipeline() -> Pipeline:
    """
    Dual-channel TF-IDF → SVM pipeline.
    Channel 1: word n-grams (1–3) capture phrase-level signals
    Channel 2: char n-grams (3–5) catch obfuscation tricks (e.g. 'c1ick here')
    """
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        max_features=8000,
        sublinear_tf=True,          # log scaling reduces domination by common words
        stop_words="english",
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",         # char n-grams within word boundaries
        ngram_range=(3, 5),
        max_features=6000,
        sublinear_tf=True,
    )
    features = FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf),
    ])
    # LinearSVC is the fastest and most accurate for linearly-separable text tasks.
    # CalibratedClassifierCV wraps it to output proper probabilities (needed for API).
    svm = CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0), cv=3)
    return Pipeline([
        ("features", features),
        ("classifier", svm),
    ])


def train_phishing_model():
    """Train and save the phishing classifier pipeline."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    data = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    X = data["text"].astype(str)
    y = data["label"].astype(int)

    print(f"Dataset: {len(X)} samples  |  phishing={sum(y==1)}  legit={sum(y==0)}")

    pipeline = _build_pipeline()

    # ── 5-fold cross-validation (honest estimate of generalisation) ──
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1_macro")
    print(f"\n5-fold CV F1-macro: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"Per-fold: {np.round(cv_scores, 3)}")

    # ── Train final model on all data ──
    pipeline.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")


def predict_phishing(text: str) -> float:
    """
    Returns a float 0.0–1.0 (phishing probability).
    Higher = more likely phishing.
    """
    model = _load_model()
    prob = model.predict_proba([text])[0][1]
    return float(prob)


if __name__ == "__main__":
    train_phishing_model()
