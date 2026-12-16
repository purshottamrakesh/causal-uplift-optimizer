# W2-M2 Budget-Sweep ROI Curves, TreeSHAP Uplift Drivers, Evidently Drift & Kaggle 8.39M Runner Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Produce profit-optimal budget-sweep ROI curves (`5%–100%`) + `<5 MB` precomputed Streamlit lookup artifacts, compute causal `TreeSHAP` uplift drivers on a `10,000`-row stratified test sample, implement an `Evidently AI` PSI/Wasserstein drift monitoring suite (clean vs. shifted cohorts with automated recalibration alerts), and build a reproducible Kaggle `30 GB` RAM full `8.39M`-train validation runner.

**Architecture:**
1. `src/causal_uplift/eval/analytics.py`: Budget-sweep ROI & conformal-filtered cohort evaluator (`compute_budget_sweep`, `export_streamlit_lookup_parquet`), plus causal `TreeSHAP` explainer (`compute_uplift_shap_drivers`) computing $\phi_{\text{CATE}}(x) = \phi(x, T=1) - \phi(x, T=0)$ over `f0..f11` on a `10k` stratified sample.
2. `src/causal_uplift/monitoring/drift.py`: `Evidently AI` PSI & Wasserstein drift suite (`evaluate_drift_suite`) comparing a reference sample against simulated clean/moderate/severe drifted batches, returning typed `DriftReportSummary` + HTML report (`reports/evidently_drift_report.html`) and triggering `recalibration_recommended` alerts when thresholds breach.
3. `scripts/kaggle_full_scale.py` + `scripts/kernel-metadata.json`: Reproducible full `8.39M`-row `use_full_train=True` validation runner for Kaggle `30 GB` RAM notebooks.

**Tech Stack:** Python `3.11.9`, `evidently==0.7.x`, `shap==0.51.0`, `polars`, `numpy`, `lightgbm`, `pydantic`, `pytest`, `ruff`.

**Spec:** [2026-12-15-ml2-upgraded-design.md](file:///c:/My%20Projects/AI-ML-DL%20Projects/01-causal-uplift-optimizer/docs/superpowers/specs/2026-12-15-ml2-upgraded-design.md)

## Global Constraints
- All runtime Streamlit lookup Parquet artifacts (`reports/test_scored_sample_50k.parquet`, `reports/budget_curves.parquet`) must stay `< 5 MB` combined so Streamlit Community Cloud (`~2.7 GB` RAM) stays fast.
- Never compute dense TreeSHAP on `2.8M` rows locally — strictly cap at `10,000` stratified rows.
- Fixed `seed=42` across sampling and drift simulations.
- All outputs verified with fresh pytest + ruff runs before committing.

## Review Focus
- Budget sweep handles `k=1.0` (`100%`), small `k=0.05`, and multiple `offer_cost` sensitivity regimes cleanly.
- TreeSHAP helper normalizes `shap` `0.51` return shapes (2D `ndarray`, 3D `ndarray`, or 2-element `list`) and extracts only the `12` feature columns (`f0..f11`), excluding the `treatment` indicator column.
- Conformal-filtered cohort (`lower_90 > 0`) handles the case where zero rows pass the threshold cleanly (`n_targeted=0`, `net_profit=0.0`) without `ZeroDivisionError`.
- Evidently drift detector detects zero drift on identical/clean i.i.d. reference split (`recalibration_recommended=False`) and flags injected covariate drift (`recalibration_recommended=True`).
- Kaggle full-scale script supports dry-run/local path overrides so unit tests verify it without downloading data or requiring 30 GB RAM.

---

### Task 1: Budget-Sweep ROI Curves, `<5 MB` Lookup Parquet & Causal `TreeSHAP` Drivers (TDD)

**Files:**
- Create: `src/causal_uplift/eval/analytics.py`
- Create: `tests/test_analytics.py`

- [ ] **Step 1: Write failing tests for `compute_budget_sweep`, `evaluate_conformal_cohort`, `compute_uplift_shap_drivers`, and `<5 MB` Streamlit lookup Parquet export**
- [ ] **Step 2: Run `pytest tests/test_analytics.py` and confirm failure**
- [ ] **Step 3: Implement `analytics.py`**
- [ ] **Step 4: Run `pytest tests/test_analytics.py` and confirm pass**

### Task 2: `Evidently AI` PSI/Wasserstein Drift Suite & Kaggle `8.39M` Validation Script (TDD)

**Files:**
- Create: `src/causal_uplift/monitoring/__init__.py`
- Create: `src/causal_uplift/monitoring/drift.py`
- Create: `scripts/kaggle_full_scale.py`
- Create: `scripts/kernel-metadata.json`
- Create: `tests/test_drift_and_kaggle.py`

- [ ] **Step 1: Write failing tests for clean vs. drifted cohort PSI/Wasserstein detection (`recalibration_recommended` false vs. true), HTML report creation, and Kaggle script CLI execution on synthetic splits**
- [ ] **Step 2: Run `pytest tests/test_drift_and_kaggle.py` and confirm failure**
- [ ] **Step 3: Implement `drift.py`, `scripts/kaggle_full_scale.py`, and `scripts/kernel-metadata.json`**
- [ ] **Step 4: Run full `pytest -v` and `ruff check .` and confirm pass**

### Task 3: Execute `W2-M2` Analytics & Drift Suite on Real Criteo Artifacts & Checkpoint

- [ ] **Step 1: Run `analytics.py` on `test.parquet` + `models/best_uplift_bundle.joblib` → write `reports/budget_curves.parquet`, `reports/test_scored_sample_50k.parquet`, `reports/w2_m2_analytics.json`**
- [ ] **Step 2: Run `drift.py` on `train_3m.parquet` vs `test.parquet` (clean) and simulated shifted cohorts → write `reports/drift_summary.json` and `reports/evidently_drift_report.html`**
- [ ] **Step 3: Verify artifact sizes (`<5 MB`), full `pytest -v`, `ruff check .`, commit on `01-causal-uplift-optimizer`, and update workspace `PROGRESS.md`**
