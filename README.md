# Student Mental Health Predictor

Backend (FastAPI) + Streamlit app for stress prediction with explainability (counterfactuals, causal insights, interventions). Includes authentication, assessment history, and optional Gemini-powered chatbot.

## What’s inside
- `app.py`: Streamlit app (Gemini chatbot + dashboards)
- `backend/`: FastAPI API (auth, assessment, history)
- `balanced_stress_model.pkl` (expected): trained classifier
- `StressLevelDataset.csv`: training data
- `explainability_cache/`: optional saved explanations
- `*.md` guides: quick start, causal explainability, project checklist

## Prereqs
- Python 3.9+
- (Optional) Google Gemini API key for chatbot features (`GEMINI_API_KEY`)

## Setup
1) Create a virtual environment and install deps:
   ```bash
   pip install -r requirements_full.txt
   ```
   For backend-only, use `requirements_backend.txt`.

2) Configure env vars:
   ```bash
   copy .env.example .env  # Windows
   # edit .env → set SECRET_KEY, DATABASE_URL, GEMINI_API_KEY, ALLOWED_ORIGINS
   ```

3) Place model/data (if not already present):
   - `balanced_stress_model.pkl` next to `app.py`
   - `StressLevelDataset.csv` in repo root

## Run the backend (API)
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
Docs: http://localhost:8000/docs

## Run the Streamlit app
```bash
streamlit run app.py
```

## Tests
```bash
pytest
```

## GitHub readiness
- `.gitignore` excludes caches, env files, model artifacts, and local history.
- `.env.example` documents required environment variables.
- Remove or keep large data/model files as needed before pushing.

## Notes
- CORS origins can be overridden via `ALLOWED_ORIGINS` in `.env`.
- Explainability features require the model + dataset and optional Gemini key.

## Handoff (for project center)
- Repo excludes large/sensitive assets by default (`balanced_stress_model.pkl`, datasets, cache, notebooks, PNGs); share these out-of-band if needed. Expected locations: model + CSV in repo root next to `app.py`.
- Copy `.env.example` → `.env` and set `SECRET_KEY`, `DATABASE_URL`, `ALLOWED_ORIGINS`, and `GEMINI_API_KEY` (if using chatbot).
- Install deps with `pip install -r requirements_full.txt` (or `requirements_backend.txt` for API-only).
- Run API with `uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000`; run UI with `streamlit run app.py`.
- Tests: `pytest`.
