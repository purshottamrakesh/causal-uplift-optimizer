# Causal Uplift Modeling & Budget-Constrained Retention Optimizer (`ML-2 Upgraded`)

> **Status:** Active build — Week 1 (`W1-M1`: Out-of-core DuckDB + Polars ZSTD Parquet ETL).

Out-of-core causal ML pipeline processing 13,979,592 randomized controlled trial (RCT) records from Criteo Uplift v2.1 on 16 GB RAM, paired with S/T/X/Doubly Robust LightGBM learners, split-conformal CATE intervals, Evidently AI drift observability, and a FastAPI + Streamlit/Posit Budget-vs-ROI simulator.
