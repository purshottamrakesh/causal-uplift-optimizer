# W2-M1 Causal Meta-Learners, Optuna Tuning & Split-Conformal CATE Bounds Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Train and benchmark S-Learner, T-Learner, X-Learner, and Doubly Robust (DR) LightGBM causal meta-learners on 3M stratified rows (`train_3m.parquet`), tune the top causal pipeline with Optuna on held-out `val`, add distribution-free 90%/95% heteroskedastic split-conformal CATE intervals, and compare all models side-by-side against `reports/baseline.json` on `test.parquet` (`2.80M` rows).

**Architecture:** Split `val.parquet` deterministically (`50% val_tune` / `50% val_cal`) to prevent calibration leakage. Wrap `econml` (`SLearner`, `TLearner`, `XLearner`, `DRLearner`) with `lightgbm` base learners (explicit float32 inputs + low memory footprint). Fit a lightweight propensity model `e(X) = P(T=1|X)` + outcome heads `mu_0(X), mu_1(X)` to compute AIPW pseudo-outcomes and heteroskedastic split-conformal quantiles (`90%` and `95%`), verifying empirical pseudo-outcome coverage on `test.parquet`. Persist models (`<25 MB` each) and `reports/w2_m1_comparison.json`.

**Tech Stack:** Python `3.11.9`, `econml`, `optuna`, `lightgbm`, `scikit-learn`, `polars`, `numpy`, `pydantic`, `pytest`, `ruff`.

**Spec:** [2026-12-15-ml2-upgraded-design.md](file:///c:/My%20Projects/AI-ML-DL%20Projects/01-causal-uplift-optimizer/docs/superpowers/specs/2026-12-15-ml2-upgraded-design.md)

## Global Constraints
- Strictly no `test.parquet` access during model training, Optuna tuning, or conformal calibration.
- Keep peak local RAM safely within `15.7 GB` (`float32` feature matrices, single active learner in RAM when scoring `2.8M` test rows, explicit `gc.collect()`).
- Fixed `seed=42` across splits, LightGBM, EconML cross-fitting, and Optuna TPE sampler.
- Save compact serialized artifacts (`<25 MB`) for downstream `W3-M1` Streamlit/Render free-tier serving.

## Review Focus
- `val` vs `cal` split must be deterministic and disjoint so conformal quantiles never leak tuning data.
- Conformal interval coverage `>= 1 - alpha` checked cleanly on finite samples (exact `(n+1)*(1-alpha)/n` finite-sample rank quantile).
- `sigma(X)` scale denominator floored (`>= 1e-4`) so near-zero conversion probabilities never divide by zero.
- Optuna objective optimizes validation **Qini** (`val_tune`), never raw classification accuracy or test-set metrics.
- Meta-learner wrapper handles single-process LightGBM cleanly without `n_jobs` thread thrashing inside EconML cross-fitting.

---

### Task 1: Split-Conformal CATE Calibration Module (TDD)

**Files:**
- Create: `src/causal_uplift/models/conformal.py`
- Create: `tests/test_conformal.py`

- [ ] **Step 1: Write failing tests for AIPW pseudo-outcome computation, finite-sample conformal quantile (`90%` / `95%`), heteroskedastic interval prediction (`lo <= cate <= hi`), invalid `alpha`/`sigma` guards, and empirical coverage on synthetic heteroskedastic CATE data**
- [ ] **Step 2: Run `pytest tests/test_conformal.py` and confirm failure**
- [ ] **Step 3: Implement `SplitConformalCATE` & `ConformalCoverageReport` in `conformal.py`**
- [ ] **Step 4: Run `pytest tests/test_conformal.py` and confirm pass**

### Task 2: Causal Meta-Learners (`S / T / X / DR`), Optuna Tuning & Benchmark Runner (TDD)

**Files:**
- Create: `src/causal_uplift/models/meta_learners.py`
- Create: `tests/test_meta_learners.py`

- [ ] **Step 1: Write failing tests verifying all 4 EconML LightGBM meta-learners (`s_learner`, `t_learner`, `x_learner`, `dr_learner`) fit on synthetic RCT data, produce positive Qini on heterogeneous uplift, tune via Optuna cleanly, attach conformal intervals, and export compact model bundle + comparison JSON**
- [ ] **Step 2: Run `pytest tests/test_meta_learners.py` and confirm failure**
- [ ] **Step 3: Implement `meta_learners.py` (with `train_benchmark_suite`, Optuna tuner, conformal calibration, and `reports/w2_m1_comparison.json` writer)**
- [ ] **Step 4: Run full `uv run --no-sync pytest -v` and `uv run --no-sync ruff check .` and confirm pass**

### Task 3: Train & Benchmark on Real Criteo `train_3m` + Evaluate on `2.80M` `test` + Checkpoint

- [ ] **Step 1: Run `python -m causal_uplift.models.meta_learners` on `data/processed/splits/`**
- [ ] **Step 2: Verify `reports/w2_m1_comparison.json` side-by-side vs `reports/baseline.json` (Qini, AUUC, Uplift@10/20/30%, Net ROI, 90%/95% empirical conformal coverage, serialized artifact sizes `<25 MB`)**
- [ ] **Step 3: Run full `pytest -v`, `ruff check .`, commit on `01-causal-uplift-optimizer`, and update workspace `PROGRESS.md`**
