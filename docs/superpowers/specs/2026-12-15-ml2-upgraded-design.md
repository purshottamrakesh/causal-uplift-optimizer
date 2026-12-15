# ML-2 Upgraded Design: Causal Uplift Modeling & Budget-Constrained Retention Optimizer

> **Date:** 2026-12-15
> **Status:** Approved (`brainstorming` + `/grill-me` locked)
> **Target Repo:** `01-causal-uplift-optimizer` (standalone GitHub repo)

## 1. Intent & Audience
Prevent wasted marketing spend on *Sure Things* and customer churn among *Sleeping Dogs* by estimating individual Conditional Average Treatment Effects (CATE), adding distribution-free Conformal uncertainty intervals and post-deployment drift monitoring, and optimizing retention ROI under explicit budget constraints—engineered for 16 GB RAM CPU hardware and zero-cost hosting.

## 2. Constraints & Non-Goals
- **Hardware Bound:** Intel i7-13700H (`15.7 GB` usable RAM, no local CUDA GPU), Python `3.11.9` via `uv`. Never run `pandas.read_csv()` on the `3.25 GB` raw CSV.
- **Zero Leakage:** Stratified `train / val / test` splits strictly precede any propensity estimation, meta-learner fitting, calibration, or scaling.
- **Hosting Bound:** Streamlit Cloud (`~2.7 GB` RAM) / Posit Connect Cloud (`4 GB` RAM) / Render Free (`512 MB` RAM); runtime loads only compact LightGBM models (`<25 MB`) and pre-computed lookup Parquet tables (`<5 MB`).
- **Non-Goals:** No distributed Spark/Ray cluster; full 13.98M-row scaling validation runs in Kaggle (`30 GB` RAM) in `W2-M2`.

## 3. Selected Approach & Upgrades
- **Out-of-Core ETL (`W1-M1`):** Stream `criteo-uplift-v2.1.csv` via DuckDB (`memory_limit='2GB'`, `preserve_insertion_order=false`, `COMPRESSION ZSTD`, `PARTITION_BY (treatment)`) into `data/processed/criteo_uplift/`, generating a Pydantic-validated `manifest.json`; read downstream lazily with Polars `scan_parquet`.
  - *Alternatives rejected:* Pandas OOMs on `15.7 GB` RAM; Polars-only sinks lack DuckDB's single-query SQL partitioned ZSTD export.
- **Causal + Conformal + Drift Engine (`W1-M2`–`W2-M2`):** Naive LightGBM propensity baseline → `S/T/X/Doubly Robust` LightGBM learners (`CausalML`/`EconML`) on `3M` local stratified rows (+ `13.98M` Kaggle verification) → Optuna tuning → Split-Conformal CATE intervals → TreeSHAP (`10k` sample) → Evidently AI PSI/Wasserstein drift monitor.
- **Serving (`W3-M1`–`W3-M2`):** FastAPI batch/single + drift endpoint + Streamlit/Posit Budget-vs-ROI & Drift Simulator (using Google Stitch selectively if richer custom HTML/CSS UX polish is warranted).
