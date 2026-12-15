# W1-M1 Out-of-Core Criteo Uplift ETL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Initialize the standalone `01-causal-uplift-optimizer` Python 3.11 repo and build a TDD-verified DuckDB + Polars out-of-core ETL pipeline converting Criteo Uplift v2.1 (`13,979,592` rows, `3.25 GB` CSV) into partitioned ZSTD Parquet in `<60s` and `<2 GB` peak RAM.

**Architecture:** Validate input CSV headers (`f0..f11, treatment, conversion, visit, exposure`), stream through DuckDB (`memory_limit='2GB'`, `preserve_insertion_order=false`) into an atomic clean staging directory before replacing `data/processed/criteo_uplift/`, then summarize and validate binary target invariants lazily via Polars `scan_parquet` into a Pydantic `ETLManifest` JSON artifact.

**Tech Stack:** Python `3.11.9`, `uv`, `duckdb`, `polars`, `pyarrow`, `pydantic`, `psutil`, `pytest`, `ruff`, `kaggle` CLI (`2.2.5`).

**Spec:** [2026-12-15-ml2-upgraded-design.md](file:///c:/My%20Projects/AI-ML-DL%20Projects/01-causal-uplift-optimizer/docs/superpowers/specs/2026-12-15-ml2-upgraded-design.md)

## Global Constraints
- Python `>=3.11,<3.12` managed by `uv`.
- Never load full CSV into Pandas (`pd.read_csv` forbidden on raw data).
- ETL peak RSS must stay `<2.0 GB` and full 13.98M conversion `<60s` on i7-13700H NVMe SSD.
- Raw CSV/ZIP and processed Parquet artifacts are gitignored and never committed.

## Review Focus
- Missing input CSV raises explicit `FileNotFoundError`.
- Missing or extra/renamed required columns raise `ValueError` before running DuckDB export.
- Re-running ETL on the same output directory is idempotent (replaces partition directory atomically without duplicating rows).
- Null or non-binary `{0, 1}` values in `treatment`, `conversion`, `visit`, or `exposure` raise `ValueError` during post-export verification.
- Missing Kaggle zip/extracted CSV edge cases handled cleanly by download helper (`--skip-existing`).

---

### Task 1: ETL Schema, Manifest Model, and Validation Helpers

**Files:**
- Create: `src/causal_uplift/__init__.py`
- Create: `src/causal_uplift/etl/__init__.py`
- Create: `src/causal_uplift/etl/criteo_etl.py`
- Test: `tests/test_criteo_etl.py`

**Interfaces:**
- Produces:
  - `EXPECTED_FEATURE_COLUMNS: tuple[str, ...]` (`f0`..`f11`)
  - `EXPECTED_BINARY_COLUMNS: tuple[str, ...]` (`treatment`, `conversion`, `visit`, `exposure`)
  - `EXPECTED_COLUMNS: tuple[str, ...]` (16 columns)
  - `class ETLManifest(BaseModel)`
  - `def validate_csv_header(csv_path: Path) -> list[str]`

- [ ] **Step 1: Write failing unit tests for `validate_csv_header` (missing file, missing columns, valid header)**
- [ ] **Step 2: Run `uv run pytest tests/test_criteo_etl.py -v` and confirm failure**
- [ ] **Step 3: Implement constants, `ETLManifest`, and `validate_csv_header` in `src/causal_uplift/etl/criteo_etl.py`**
- [ ] **Step 4: Run `uv run pytest tests/test_criteo_etl.py -v` and confirm pass**

### Task 2: Out-of-Core DuckDB Export, Idempotent Replacement, and Polars Lazy Verification

**Files:**
- Modify: `src/causal_uplift/etl/criteo_etl.py`
- Modify: `tests/test_criteo_etl.py`

**Interfaces:**
- Consumes: `validate_csv_header`, `ETLManifest`
- Produces:
  - `def run_etl(csv_path: Path, output_dir: Path, manifest_path: Path, *, memory_limit: str = "2GB", threads: int = 4) -> ETLManifest`
  - `def download_criteo_kaggle(raw_dir: Path, *, dataset: str = "arashnic/uplift-modeling", force: bool = False) -> Path`
  - CLI entrypoint `main(argv: Sequence[str] | None = None) -> int`

- [ ] **Step 1: Write failing TDD tests for `run_etl` covering: (a) partitioned ZSTD Parquet generation + manifest counts/rates, (b) idempotent rerun (row count does NOT double), (c) non-binary target rejection (`treatment=2`), (d) download helper `--skip-existing` when CSV already exists**
- [ ] **Step 2: Run `uv run pytest tests/test_criteo_etl.py -v` and confirm expected failures**
- [ ] **Step 3: Implement `run_etl`, `download_criteo_kaggle`, and CLI `main` in `src/causal_uplift/etl/criteo_etl.py`**
- [ ] **Step 4: Run full `uv run pytest -v` and `uv run ruff check .` and confirm all pass**

### Task 3: Live 13.98M Criteo Uplift v2.1 Download, ETL Execution, and Verification

- [ ] **Step 1: Download `arashnic/uplift-modeling` (`criteo-uplift-v2.1.csv`) to `data/raw/` via CLI**
- [ ] **Step 2: Execute `uv run python -m causal_uplift.etl.criteo_etl` and verify `elapsed_seconds < 60`, `peak_rss_mb < 2048`, `row_count == 13979592`, treatment ratio `~0.85`**
- [ ] **Step 3: Run `duckdb` / `polars.scan_parquet` sanity query against `data/processed/criteo_uplift/`**
- [ ] **Step 4: Run full `uv run pytest -v`, `uv run ruff check .`, initial git commit on `01-causal-uplift-optimizer`, and update workspace `PROGRESS.md`**
