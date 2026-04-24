# 🚀 Deep Shield — Deployment Guide

## Architecture

```
┌─────────────────────────────┐        ┌──────────────────────────────┐
│  FRONTEND (Static HTML)     │  HTTP  │  BACKEND (FastAPI + ML)       │
│  → Vercel (free)            │◄──────►│  → Render.com (free)          │
│  deep-shield.vercel.app     │        │  deep-shield-api.onrender.com │
└─────────────────────────────┘        └──────────────────────────────┘
```

**Why split?** Vercel cannot run Python ML libraries (librosa, sklearn, numpy)
at the scale required. Render.com supports full Python backends for free.

---

## STEP 1 — Deploy Backend to Render.com

### 1.1 Push code to GitHub
```bash
git init
git add .
git commit -m "Deep Shield v1.0 - hackathon build"
git remote add origin https://github.com/YOUR_USERNAME/deep-shield.git
git push -u origin main
```

### 1.2 Create Render service
1. Go to **https://render.com** → Sign up / Log in
2. Click **"New +"** → **"Web Service"**
3. Connect your GitHub repository
4. Fill in settings:
   - **Name**: `deep-shield-api`
   - **Region**: Singapore (closest to India)
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt && python backend/phishing_model.py`
   - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - **Plan**: Free
5. Click **"Create Web Service"**

### 1.3 Wait for deployment (~5-8 min)
Your backend will be available at:
```
https://deep-shield-api.onrender.com
```

Test it:
```
https://deep-shield-api.onrender.com/health   → {"status": "healthy"}
https://deep-shield-api.onrender.com/docs     → Swagger UI
```

---

## STEP 2 — Update Frontend with Render URL

Before deploying frontend, update the API URL in `frontend/index.html`:

Find this line (around line 230):
```javascript
const API_BASE = "http://localhost:8000";
```

Change it to your Render URL:
```javascript
const API_BASE = "https://deep-shield-api.onrender.com";
```

---

## STEP 3 — Deploy Frontend to Vercel

### Option A: Using CLI (recommended)
```bash
vercel login
vercel --prod
```
Follow the prompts. When asked:
- **Set up and deploy?** → Y
- **Which scope?** → your account
- **Link to existing project?** → N
- **Project name?** → deep-shield
- **In which directory?** → ./
- **Override settings?** → N

Your frontend will be live at:
```
https://deep-shield.vercel.app
```

### Option B: Using Vercel Dashboard
1. Go to **https://vercel.com** → Import project from GitHub
2. Select your repository
3. Framework preset: **Other**
4. Root directory: **Leave as /**
5. Click **Deploy**

---

## STEP 4 — Verify Everything Works

| Check | URL | Expected |
|-------|-----|----------|
| Backend health | `your-render-url/health` | `{"status":"healthy"}` |
| Backend API docs | `your-render-url/docs` | Swagger UI |
| Frontend | `your-app.vercel.app` | Deep Shield UI |
| Phishing test | Type an email in the UI | Score returned |

---

## ⚠️ Render Free Tier — Cold Start Warning

Render's free tier **spins down after 15 minutes** of inactivity.
First request after idle takes **~30 seconds** (cold start).

**For hackathon demo:** Open the backend URL 2 minutes before judging to wake it up:
```
https://your-render-url/health
```

To avoid this, upgrade to Render Starter ($7/mo) or use **Railway.app** ($5 free credit).

---

## Production Checklist

- [ ] GitHub repository created and pushed
- [ ] Render backend deployed and health check passing
- [ ] `frontend/index.html` API_BASE updated to Render URL
- [ ] Vercel frontend deployed
- [ ] Test all 4 detection modes end-to-end
- [ ] Warm up backend before demo

---

## Quick Commands Reference

```bash
# Deploy frontend update
vercel --prod

# Check backend logs
# Go to Render dashboard → your service → Logs

# Local development (unchanged)
python backend/main.py
python -m http.server 3000 --directory frontend
```
