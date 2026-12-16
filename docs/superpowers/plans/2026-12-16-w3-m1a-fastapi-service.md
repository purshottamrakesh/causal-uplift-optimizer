# W3-M1a Implementation Plan: Lean FastAPI Scoring & Drift Service

> **Goal:** Build a Render Free (`512 MB` RAM) compatible FastAPI service exposing real-time CATE + split-conformal scoring alongside precomputed W2-M2 ROI/TreeSHAP and Evidently drift summaries.

## Tasks
1. **Extract lean inference module** (`src/causal_uplift/models/inference.py`): isolate `FEATURE_COLUMNS`, `BinaryProbaLGBM`, `IPWSLearner`, `UpliftIntervalPrediction`, `load_uplift_bundle`, and `predict_uplift_intervals` without importing `optuna`, `econml`, `shap`, `evidently`, `polars`, or `duckdb`. Re-export from `meta_learners.py` with zero duplication.
2. **TDD RED tests** (`tests/test_api.py`): test `/health`, `/score` (validates CATE + conformal intervals + ROI decision flags, rejects NaN/invalid payloads and invalid `alpha`), `/analytics/summary`, `/drift/summary`, and verify `api.app` module imports stay lean (`optuna`/`econml`/`evidently`/`shap` not imported).
3. **Implement FastAPI app & Render config** (`src/causal_uplift/api/__init__.py`, `src/causal_uplift/api/app.py`, `requirements-api.txt`, `render.yaml`).
4. **Verify**: Run full `pytest -v`, `ruff check .`, and measure real `create_app()` process RSS on Windows against the real `models/best_uplift_bundle.joblib` (< `250 MB` vs Render `512 MB` cap).
