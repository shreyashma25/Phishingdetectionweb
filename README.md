# 🛡 AI Shield — Real-Time Phishing & Deepfake Detector

A hackathon-ready multi-modal AI security system that detects:
- **Phishing** in emails and messages (NLP + TF-IDF + Logistic Regression)
- **Deepfake voice** in audio recordings (MFCC + spectral feature analysis)
- **Combined threat score** fusing both signals into a single 0–100 risk meter

---

## 🚀 Quick Start (3 steps)

### Mac / Linux
```bash
bash start.sh
```

### Windows
Double-click `start.bat`

### Manual (any OS)
```bash
pip install -r requirements.txt
python train.py
python run.py
# Then open frontend/index.html in Chrome
```

---

## 📁 Full Project Structure

```
deepfake-phishing-shield/
│
├── backend/
│   ├── main.py              ← FastAPI server (all endpoints)
│   ├── phishing_model.py    ← TF-IDF + Logistic Regression classifier
│   ├── audio_model.py       ← MFCC + spectral feature deepfake scorer
│   └── utils.py             ← URL feature extraction + text cleaning
│
├── data/
│   ├── phishing_sample.csv  ← Training data (40 labelled emails)
│   └── audio_samples/       ← Drop test audio files here
│
├── frontend/
│   └── index.html           ← Full React dashboard (no build needed)
│
├── models/
│   └── phishing_model.pkl   ← Auto-generated after python train.py
│
├── temp/                    ← Auto-cleaned audio uploads
│
├── train.py                 ← One-command model training
├── run.py                   ← One-command server startup
├── start.sh                 ← Mac/Linux one-click launcher
├── start.bat                ← Windows one-click launcher
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/detect/phishing?text=...` | Phishing probability score |
| POST | `/detect/audio` | Deepfake detection from audio file |
| POST | `/detect/combined?text=...` | Combined threat assessment |

Interactive API docs: http://localhost:8000/docs

---

## 🖥 Frontend

Open `frontend/index.html` directly in Chrome — no build step, no npm needed.

**Demo Mode** (toggle in header) — works with NO backend. Safe fallback for presentations.
**Live Mode** — connects to your FastAPI backend at http://localhost:8000

---

## 📊 Real Datasets

### Phishing Emails
- Enron Spam: https://www.kaggle.com/datasets/wanderfj/enron-spam
- Phishing Emails: https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset

Format as CSV with `text` and `label` columns (1=phishing, 0=legit), save as `data/phishing_sample.csv`, re-run `python train.py`.

### Deepfake Audio
- ASVspoof 2019 LA: https://datashare.ed.ac.uk/handle/10283/3336

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| ML (Phishing) | scikit-learn (TF-IDF + Logistic Regression) |
| ML (Audio) | librosa (MFCC, spectral features) |
| Frontend | React (CDN, no build step) |
| Model storage | joblib |
