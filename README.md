# Causal Uplift & Conformal Targeting Optimizer (`ML-2 Upgraded`)

> **Identify *who is genuinely persuadable* across 13.98M Criteo RCT records — not just who would convert organically — with heteroskedastic Split-Conformal CATE safety bounds and Evidently AI drift monitoring.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Pytest-40%20passed-26B5CE)](#reproducible-quickstart)
[![Ruff](https://img.shields.io/badge/Ruff-clean-5E6AD2)](pyproject.toml)
[![Dataset CC0-1.0](https://img.shields.io/badge/Dataset-Criteo%20Uplift%20v2.1%20(CC0--1.0)-8A8F98)](https://www.kaggle.com/datasets/arashnic/uplift-modeling)

**Live Demo & Endpoints:**
- **Interactive Dashboard (Streamlit Community Cloud):** https://causal-uplift-optimizer-bntanp7hpardgr4hxpbtah.streamlit.app/
- **Scoring & Drift API (Render Free, `/docs` & `/health`):** https://causal-uplift-api.onrender.com/docs *(cold start takes ~15–30s on free tier)*
- **Repository:** https://github.com/purshottamrakesh/causal-uplift-optimizer

![Causal Uplift & Conformal Targeting Optimizer Walkthrough](docs/assets/demo.gif)

---

## Problem Statement & Target Audience

Marketing and growth teams routinely target customers ranked by raw conversion propensity `P(Y=1 | X)`, wasting budget on **"Sure-Thing" users** who would convert anyway and annoying **"Sleeping-Dog" segments** whose conversion probability drops when contacted. Using **13,979,592** randomized controlled trial (RCT) observations from Criteo Uplift v2.1 (`$25.00` conversion value, `$0.02` intervention cost, break-even uplift `0.0008`), this system estimates heterogeneous treatment effects `CATE(x) = P(Y=1 | X, T=1) - P(Y=1 | X, T=0)`, guards decisions with **finite-sample Split-Conformal lower bounds**, and monitors production batches for feature/uplift drift. Built for growth data scientists, ML platform engineers, and performance marketing analysts.

---

## System Architecture

```mermaid
flowchart LR
    Raw["Criteo Uplift v2.1 CSV<br/>(13,979,592 rows, 3.25 GB)"] -->|DuckDB + Polars<br/>Out-of-Core ETL| Parq["ZSTD Parquet<br/>(106.69 MB, 876 MB Peak RSS)"]
    Parq -->|Leak-Free Stratified Split| Splits["train (8.39M) / train_3m (3.00M)<br/>val (2.80M) / test (2.80M)"]
    Splits -->|50/50 Val Split| Cal["val_tune (1.40M) -> Optuna<br/>val_cal (1.40M) -> Conformal"]
    Splits --> Models["Baseline Propensity +<br/>S / IPW-S / T / X / DR LightGBM"]
    Models -->|Best Compact Bundle<br/>0.6725 MB| Bundle["models/best_uplift_bundle.joblib<br/>+ conformal_calibrator.json"]
    Cal --> Bundle
    Bundle -->|10k Causal TreeSHAP &<br/>25k Evidently PSI/Wasserstein| Reports["Compact UI Cache (1.14 MB)<br/>budget_curves & 50k sample"]
    Bundle --> API["FastAPI on Render Free<br/>184.3 MB RSS (/score, /health)"]
    Reports --> UI["Streamlit Cloud Dashboard<br/>(4 Tabs + Local Fallback)"]
    API <-->|POST /score| UI
```

---

## Headline Benchmarks (Held-Out `test.parquet`, `n = 2,795,916`)

### 1. Model Comparison (`3,000,000`-row `train_3m` → `2,795,916`-row `test`)

All learners were evaluated strictly on held-out `test` using deterministic tie-shuffled ranking (`np.lexsort`) under `$25.00` conversion value and `$0.02` offer cost:

| Model / Strategy | Qini Coef | AUUC | Uplift@10% | Uplift@30% | Net Profit @30% | Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Targeting (30%) | `0.00000` | — | `0.00115` | `0.00115` | `$7,406.69` | — |
| `naive_lightgbm_propensity` (Baseline) | `0.19397` | `0.03105` | `0.00867` | `0.00356` | `$57,958.30` | `27.18s` |
| `s_learner` (EconML + LightGBM) | **`0.19406`** | **`0.03105`** | `0.00881` | `0.00351` | `$56,786.62` | `28.55s` |
| `ipw_s_learner` (50/50 Arm Weighted) | `0.19221` | `0.03076` | **`0.00888`** | `0.00353` | `$57,151.21` | `24.82s` |
| **`tuned_ipw_s_learner` (Deployed)** | `0.19148` | `0.03064` | `0.00885` | `0.00353` | `$57,172.44` | **`8.97s`** |
| `x_learner` | `0.16927` | `0.02707` | `0.00830` | `0.00331` | `$52,550.28` | `25.08s` |
| `dr_learner` | `0.16295` | `0.02593` | `0.00874` | `0.00336` | `$53,625.62` | `43.16s` |
| `t_learner` | `0.15943` | `0.02549` | `0.00816` | `0.00325` | `$51,374.16` | `25.76s` |

### 2. Budget Sweep & Split-Conformal Precision Gating

Because `85.00%` of Criteo rows received treatment and positive outcomes are concentrated in Decile 1 (`+0.00885` uplift vs `+0.00023` in Decile 2), restricting spend via causal ranking and split-conformal lower bounds multiplies return on ad spend:

| Targeting Policy | Users Targeted | Share | Observed Uplift | Net Profit | Campaign ROI | Empirical Conformal Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Optimal (`k = 20%`) | `559,183` | `20.00%` | `+0.00508` | `$59,855.41` | `535.20%` | — |
| Causal Optimal (`k = 15%`) | `419,387` | `15.00%` | `+0.00641` | **`$58,842.59`** | **`701.53%`** | — |
| Conformal Gate (`lower_90 > 0`) | `40,795` | `1.46%` | `+0.02909` | `$28,848.60` | **`3,535.80%`** | **`0.89997`** (`target 0.90`) |
| Conformal Gate (`lower_95 > 0`) | `15,019` | `0.54%` | **`+0.05067`** | `$18,723.20` | **`6,233.17%`** | **`0.95007`** (`target 0.95`) |

- **Causal `TreeSHAP` (`10,000`-row sample, `phi(X, T=1) - phi(X, T=0)`):** Top global uplift drivers are `f2` (`0.04179`), `f0` (`0.03501`), `f6` (`0.01999`), `f8` (`0.01869`), and `f3` (`0.01391`).
- **`Evidently AI` Drift Monitor (`25,000` `val` vs `test`):** `clean_val_vs_test_holdout` achieves `0.0%` PSI / `0.0%` Wasserstein drifted share (`recalibration_recommended = false`, max PSI `0.0110`), whereas `simulated_covariate_shift` (`+1.5 std` shift on `f0..f4`) triggers `38.46%` drifted share (`recalibration_recommended = true`).

---

## Key Engineering Decisions & Trade-offs

1. **Out-of-Core DuckDB + Polars (`876 MB` Peak RSS):** Loading `3.25 GB` Criteo CSV with Pandas exceeds `15.7 GB` usable local RAM during joins/splits. Streaming through DuckDB into ZSTD Parquet reduced storage `30x` (`3,098 MiB` → `106.69 MB`) in `9.67s` cleanly inside RAM limits.
2. **RCT Balance & IPW S-Learner Superiority (`max_abs_smd = 0.0493`):** Auditing `train.parquet` revealed `85% / 15%` treatment imbalance and slight covariate skew (`f3 = -0.0493`). Separate outcome heads (`T`/`X`/`DR` learners) underperformed because control positive examples are ultra-sparse (`0.194%` of `15%`), whereas inverse-propensity-weighted `IPW-S` pooled both arms cleanly while preserving top-decile calibration.
3. **Heteroskedastic Split-Conformal Over AIPW Pseudo-Outcomes:** Quantile residual bounds scaled by `sigma(x)` (`Var(Y|X,T=1)/e + Var(Y|X,T=0)/(1-e)`) achieved near-exact finite-sample coverage (`0.89997` at `90%`, `0.95007` at `95%`) without expensive bootstrap ensembles (`bundle = 0.6725 MB`).
4. **Decoupled Serving Architecture (`184.31 MB` API RSS):** Extracted inference code ([inference.py](src/causal_uplift/models/inference.py)) free of `optuna`, `econml`, `shap`, `evidently`, `polars`, and `duckdb` ([requirements-api.txt](requirements-api.txt)) so FastAPI fits comfortably under Render Free's `512 MB` RAM limit, while precomputing `1.14 MB` of Parquet lookups ([reports/budget_curves.parquet](reports/budget_curves.parquet), [reports/test_scored_sample_50k.parquet](reports/test_scored_sample_50k.parquet)) so Streamlit Cloud renders instantaneously with zero `3 GB` data downloads.

---

## Reproducible Quickstart

### 1. Run Dashboard & API Locally (`< 3 min`, Uses Included `0.67 MB` Bundle + `1.14 MB` UI Cache)

```bash
git clone https://github.com/purshottamrakesh/causal-uplift-optimizer.git
cd causal-uplift-optimizer
cp .env.example .env

# Sync Python 3.11 environment via uv
uv sync --python 3.11

# Verify lint + full 40-test TDD suite (ETL, splits, metrics, conformal, SHAP, drift, API, UI)
uv run --no-sync ruff check .
uv run --no-sync pytest -v

# Option A: Launch FastAPI service (http://localhost:8000/docs)
$env:PYTHONPATH="src"; uv run --no-sync uvicorn causal_uplift.api.app:app --port 8000

# Option B: Launch Streamlit simulator (http://localhost:8501)
uv run --no-sync streamlit run app.py
```

### 2. Full Pipeline Reproduction from Criteo CSV (`CC0-1.0` License)

Requires Kaggle API credentials (`~/.kaggle/kaggle.json`) and ~`5 GB` free disk:

```bash
# 1. Download arashnic/uplift-modeling & convert 13.98M CSV -> ZSTD Parquet (~10s)
uv run --no-sync python -m causal_uplift.data.criteo_etl

# 2. Create leak-free stratified splits + RCT balance audit + naive baseline
uv run --no-sync python -m causal_uplift.data.splits
uv run --no-sync python -m causal_uplift.models.baseline

# 3. Train & Optuna-tune S/IPW-S/T/X/DR LightGBM learners + conformal calibrator
uv run --no-sync python -m causal_uplift.models.meta_learners

# 4. Generate ROI budget curves, 10k TreeSHAP, 50k UI Parquet & Evidently drift reports
uv run --no-sync python -m causal_uplift.eval.analytics
uv run --no-sync python -m causal_uplift.monitoring.drift

# Optional (Kaggle 30 GB CPU RAM): Validate full 8,387,757-row training
# kaggle kernels push -p scripts/
```

---

## Error Analysis & Honest Limitations

### Concrete Failure Patterns Audited in `reports/test_scored_sample_50k.parquet`

1. **Sure-Thing / Propensity Trap (`93` high-propensity rows where `baseline_score > 0.05` yet `lower_90 < 0`):**
   - *Example (`f0=14.19, f2=8.22, f6=-7.82`):* Baseline propensity assigns `0.8616` (top 1%), whereas `tuned_ipw_s_learner` predicts `CATE = +0.0053` with `90%` conformal band `[-0.0428, +0.0534]`. High baseline variance blurs organic conversion vs. treatment lift (`treatment=0, conversion=1` occurs naturally at high rates, e.g., `f0=14.65, baseline_score=0.5096, lower_90=-0.0039`).
2. **Sleeping-Dog / Negative-Uplift Cohort (`1,919 / 50,000 = 3.84%` rows with `CATE < 0`):**
   - *Example (`f0=19.87, f2=8.89, f6=-18.33`):* `CATE = -0.0453` with strictly negative `90%` interval `[-0.0702, -0.0204]` (`treatment=1, conversion=0`). Sending promotions to this segment suppresses expected conversion and destroys campaign margin.
3. **Conformal Conservatism vs. Volume (`49,297 / 50,000 = 98.59%` intervals cross `0`):**
   - Because Criteo conversion rates are sparse (`0.309%` treated / `0.194%` control) and `85/15` assignment inflates `1 / (1 - e(x))` control variance, exact finite-sample intervals reserve `lower_90 > 0` for the sharpest `1.46%` of traffic (`40,795` users at `3,535.8%` ROI).

### Honest Limitations & Next Steps

- **Local 3M Subsample vs. Full 8.39M Training:** Due to the local `15.7 GB` RAM envelope during multi-learner Optuna hyperparameter search, meta-learners trained on stratified `3,000,000` `train_3m.parquet` while evaluating on all `2,795,916` `test` rows. The reproducible [scripts/kaggle_full_scale.py](scripts/kaggle_full_scale.py) script scales to all `8.39M` training rows on Kaggle `30 GB` CPU RAM, though the remote Kaggle kernel execution has not yet been pushed.
- **Cold Starts & Free Hosting Sleep:** Render Free spins down after 15 minutes of inactivity (~15–30s cold start on first `/score`), so [app.py](app.py) automatically falls back to the local `0.67 MB` bundle if `/score` times out.
- **Randomized Baseline Parity:** On an 85/15 RCT with monotonic propensity-uplift correlation in top deciles, the baseline propensity ranker achieved slightly higher Qini (`0.1940` vs `0.1915` tuned IPW-S) while `ipw_s_learner` led Decile-1 uplift (`0.00888` vs `0.00867`); adding multi-objective cost-aware custom LightGBM uplift losses is a clean next step.

---

## Measured Resume Impact (XYZ Format)

- **Built** an out-of-core causal uplift & split-conformal targeting pipeline on **13.98M Criteo RCT rows** using DuckDB, Polars, and LightGBM, compressing `3.25 GB` CSV to `106.69 MB` ZSTD Parquet (`9.67s`, `876 MB` peak RSS) and lifting held-out ROI to **`701.5%` (`$58.8k` net profit at `15%` budget)** vs. `345.5%` at naive `30%` targeting.
- **Calibrated** heteroskedastic split-conformal CATE bounds (`1.40M` calibration rows) hitting **`89.997%` (`90%`) and `95.007%` (`95%`)** empirical coverage, isolating high-confidence positive-uplift cohorts delivering **`3,535.8%` ROI** (`+0.0291` uplift) at `1.46%` spend.
- **Deployed** a decoupled `184.3 MB`-RSS FastAPI scoring service (Render Free), Evidently `PSI`/`Wasserstein` drift monitor (`0.0%` clean vs. `38.5%` shift alert), and 4-tab Streamlit simulator backed by `1.14 MB` precomputed Parquet caches.

---

## License

Code in this repository is released under the MIT License. The Criteo Uplift Prediction v2.1 dataset (`arashnic/uplift-modeling`) carries a **CC0-1.0** public domain dedication.
