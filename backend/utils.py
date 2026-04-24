"""
Shared utility functions for the AI Shield backend.
"""

import re
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# URL feature extraction (used in phishing detection pipeline)
# ---------------------------------------------------------------------------

SUSPICIOUS_KEYWORDS = [
    "verify", "update", "suspended", "urgent", "login", "secure",
    "account", "confirm", "password", "bank", "paypal", "amazon",
    "limited", "expire", "click", "alert", "notification", "unusual",
    "activity", "immediately", "reset", "access", "credit", "debit",
]

SUSPICIOUS_TLDS = [".xyz", ".top", ".club", ".tk", ".ml", ".ga", ".cf"]


def extract_url_features(url: str) -> dict:
    """
    Extract features from a URL that are useful for phishing classification.
    Returns a dict of named feature flags (1 = suspicious, 0 = normal).
    """
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        path = parsed.path.lower()
        full = url.lower()
    except Exception:
        return {"error": True}

    features = {
        "has_ip_address": bool(re.match(r"https?://\d{1,3}(\.\d{1,3}){3}", url)),
        "url_is_long": len(url) > 75,
        "has_at_symbol": "@" in url,
        "has_double_slash_redirect": "//" in parsed.path,
        "has_suspicious_tld": any(domain.endswith(tld) for tld in SUSPICIOUS_TLDS),
        "has_suspicious_keyword": any(kw in full for kw in SUSPICIOUS_KEYWORDS),
        "subdomain_count": domain.count("."),
        "has_https": url.startswith("https://"),
        "has_hex_encoding": "%" in url,
    }

    return features


def url_risk_score(url: str) -> float:
    """
    Returns a simple 0.0–1.0 risk score based on URL features.
    """
    features = extract_url_features(url)
    if features.get("error"):
        return 0.5  # unknown

    score = 0.0
    score += 0.25 if features["has_ip_address"] else 0.0
    score += 0.10 if features["url_is_long"] else 0.0
    score += 0.15 if features["has_at_symbol"] else 0.0
    score += 0.10 if features["has_double_slash_redirect"] else 0.0
    score += 0.15 if features["has_suspicious_tld"] else 0.0
    score += 0.15 if features["has_suspicious_keyword"] else 0.0
    score += 0.05 * max(0, features["subdomain_count"] - 2)
    score += 0.05 if features["has_hex_encoding"] else 0.0
    score -= 0.05 if features["has_https"] else 0.0  # slight positive signal

    return round(min(max(score, 0.0), 1.0), 4)


# ---------------------------------------------------------------------------
# Text preprocessing (used before feeding to the phishing model)
# ---------------------------------------------------------------------------

def clean_email_text(text: str) -> str:
    """
    Basic cleanup of email text before vectorisation.
    - Remove HTML tags
    - Normalise whitespace
    - Lowercase
    """
    text = re.sub(r"<[^>]+>", " ", text)           # strip HTML
    text = re.sub(r"http\S+|www\.\S+", "URL", text) # replace URLs with token
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()
