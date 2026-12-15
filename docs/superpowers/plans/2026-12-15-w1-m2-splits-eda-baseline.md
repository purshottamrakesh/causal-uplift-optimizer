# W1-M2 Stratified Splits, RCT Balance EDA & Naive Propensity Baseline Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Produce leakage-free stratified `train/val/test` splits (plus a `3M`-row `train_3m` working split) on the 13.98M-row Criteo Parquet dataset, verify RCT randomization integrity (`SMD < 0.01`), and train/log a naive LightGBM conversion-propensity baseline evaluated on Qini, AUUC, Uplift@k, PR-AUC, Brier score, and simulated net ROI.

**Architecture:** Use DuckDB streaming `file_row_number` + 64-bit deterministic hash bucketing (`<1 GB` RAM) for zero-overlap stratified splits; compute per-feature SMDs in DuckDB/Polars; implement pure-NumPy/Polars uplift curve metrics (`Qini`, `AUUC`, `Uplift@k`, `Net ROI`) verified by analytical unit tests; train LightGBM `P(conversion | X)` baseline ignoring `treatment` on `train_3m` with `val` early stopping and evaluate strictly on held-out `test`.

**Tech Stack:** Python `3.11.9`, `duckdb`, `polars`, `numpy`, `lightgbm`, `scikit-learn`, `pydantic`, `pytest`, `ruff`.

**Spec:** [2026-12-15-ml2-upgraded-design.md](file:///c:/My%20Projects/AI-ML-DL%20Projects/01-causal-uplift-optimizer/docs/superpowers/specs/2026-12-15-ml2-upgraded-design.md)

## Global Constraints
- Split strictly before any model fitting, scaling, or propensity modeling.
- Never load full 13.98M dataset into Pandas; use DuckDB / Polars / float32 NumPy buffers within `15.7 GB` RAM.
- Pin `seed=42` across splits and LightGBM.
- Persist reproducible JSON telemetry to `reports/eda_balance.json` and `reports/baseline.json`.

## Review Focus
- Zero `row_id` overlap across `train`, `val`, `test`, and `train_3m <= train`.
- Stratification preserves rare conversion (`~0.29%`) and treatment (`~85%`) ratios across all splits.
- `SMD` handles zero-variance edge cases safely without division-by-zero (`0.0` when both group stds are `0`).
- Uplift metrics handle ties, empty control/treatment edges, and differentiate Oracle > Random > Anti-Oracle cleanly.
- Baseline trains strictly without `treatment` or `visit`/`exposure` leakage columns.

---

### Task 1: Leakage-Free Stratified Splits & RCT Balance Audit

**Files:**
- Create: `src/causal_uplift/features/__init__.py`
- Create: `src/causal_uplift/features/splits.py`
- Create: `tests/test_splits.py`

- [ ] **Step 1: Write failing tests for disjoint stratified splits, `train_3m` subsampling, and RCT `SMD` calculation (including zero-variance edge case)**
- [ ] **Step 2: Run `pytest tests/test_splits.py` and confirm failure**
- [ ] **Step 3: Implement `create_stratified_splits`, `compute_rct_balance`, and CLI in `splits.py`**
- [ ] **Step 4: Run `pytest tests/test_splits.py` and confirm pass**

### Task 2: Uplift Metrics (`Qini`, `AUUC`, `Uplift@k`, `Net ROI`) & Naive LightGBM Baseline

**Files:**
- Create: `src/causal_uplift/eval/__init__.py`
- Create: `src/causal_uplift/eval/metrics.py`
- Create: `src/causal_uplift/models/__init__.py`
- Create: `src/causal_uplift/models/baseline.py`
- Create: `tests/test_metrics_and_baseline.py`

- [ ] **Step 1: Write failing tests for analytical Qini/AUUC/Uplift@k/ROI curves and synthetic naive LightGBM baseline training without leakage columns**
- [ ] **Step 2: Run `pytest tests/test_metrics_and_baseline.py` and confirm failure**
- [ ] **Step 3: Implement `metrics.py` and `baseline.py` (with `reports/baseline.json` output)**
- [ ] **Step 4: Run `pytest -v` and `ruff check .` and confirm pass**

### Task 3: Execute on Full 13.98M Criteo Dataset & Checkpoint

- [ ] **Step 1: Run `splits.py` on `data/processed/criteo_uplift/` → emit `data/processed/splits/` + `reports/eda_balance.json`**
- [ ] **Step 2: Run `baseline.py` → train naive LightGBM baseline + log `reports/baseline.json`**
- [ ] **Step 3: Run full `uv run --no-sync pytest -v`, `uv run --no-sync ruff check .`, commit, and update workspace `PROGRESS.md`**
