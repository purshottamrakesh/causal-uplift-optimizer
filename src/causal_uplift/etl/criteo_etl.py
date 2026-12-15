"""Out-of-core DuckDB + Polars ETL pipeline for Criteo Uplift v2.1."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import duckdb
import polars as pl
import psutil
from pydantic import BaseModel, Field

EXPECTED_FEATURE_COLUMNS: tuple[str, ...] = tuple(f"f{i}" for i in range(12))
EXPECTED_BINARY_COLUMNS: tuple[str, ...] = ("treatment", "conversion", "visit", "exposure")
EXPECTED_COLUMNS: tuple[str, ...] = EXPECTED_FEATURE_COLUMNS + EXPECTED_BINARY_COLUMNS

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_CSV_NAME = "criteo-uplift-v2.1.csv"
DEFAULT_OUTPUT_DIR = Path("data/processed/criteo_uplift")
DEFAULT_MANIFEST_PATH = Path("data/processed/manifest.json")


class ETLManifest(BaseModel):
    """Validated summary metadata emitted by the out-of-core Criteo ETL."""

    source_csv: str
    output_dir: str
    row_count: int = Field(ge=1)
    treatment_rate: float = Field(ge=0.0, le=1.0)
    conversion_rate: float = Field(ge=0.0, le=1.0)
    visit_rate: float = Field(ge=0.0, le=1.0)
    exposure_rate: float = Field(ge=0.0, le=1.0)
    parquet_size_mb: float = Field(ge=0.0)
    elapsed_seconds: float = Field(ge=0.0)
    peak_rss_mb: float = Field(ge=0.0)


def validate_csv_header(csv_path: Path) -> list[str]:
    """Read only the header line of `csv_path` and verify all 16 required columns exist."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Raw Criteo CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            raw_header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {csv_path}") from exc

    columns = [col.strip() for col in raw_header]
    missing = [col for col in EXPECTED_COLUMNS if col not in columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    return columns


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _peak_rss_mb() -> float:
    mem = psutil.Process(os.getpid()).memory_info()
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    return round(peak_bytes / (1024 * 1024), 2)


def _dir_size_mb(root: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in root.rglob("*.parquet") if p.is_file())
    return round(total_bytes / (1024 * 1024), 4)


def _summarize_and_validate_parquet(parquet_dir: Path) -> dict[str, float | int]:
    lf = pl.scan_parquet(parquet_dir / "**" / "*.parquet", hive_partitioning=True)

    invalid_exprs = [
        ((~pl.col(col).is_in([0, 1])) | pl.col(col).is_null()).sum().alias(f"bad_{col}")
        for col in EXPECTED_BINARY_COLUMNS
    ]
    summary = lf.select(
        pl.len().alias("row_count"),
        pl.col("treatment").cast(pl.Float64).mean().alias("treatment_rate"),
        pl.col("conversion").cast(pl.Float64).mean().alias("conversion_rate"),
        pl.col("visit").cast(pl.Float64).mean().alias("visit_rate"),
        pl.col("exposure").cast(pl.Float64).mean().alias("exposure_rate"),
        *invalid_exprs,
    ).collect()

    row_count = int(summary["row_count"][0])
    if row_count < 1:
        raise ValueError(f"ETL produced zero rows in {parquet_dir}")

    for col in EXPECTED_BINARY_COLUMNS:
        bad_count = int(summary[f"bad_{col}"][0])
        if bad_count > 0:
            raise ValueError(
                f"Invalid binary values detected in '{col}' ({bad_count} non-0/1 or null rows)"
            )

    return {
        "row_count": row_count,
        "treatment_rate": float(summary["treatment_rate"][0]),
        "conversion_rate": float(summary["conversion_rate"][0]),
        "visit_rate": float(summary["visit_rate"][0]),
        "exposure_rate": float(summary["exposure_rate"][0]),
    }


def _atomic_swap_dir(staging_dir: Path, target_dir: Path) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists():
        backup_dir = target_dir.parent / f".backup_{target_dir.name}_{uuid4().hex[:8]}"
        target_dir.rename(backup_dir)
    try:
        staging_dir.rename(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def run_etl(
    csv_path: Path,
    output_dir: Path,
    manifest_path: Path,
    *,
    memory_limit: str = "2GB",
    threads: int = 4,
) -> ETLManifest:
    """Convert raw Criteo CSV to treatment-partitioned ZSTD Parquet out-of-core via DuckDB."""
    validate_csv_header(csv_path)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".staging_{output_dir.name}_{uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    feature_selects = ", ".join(
        f"CAST({col} AS FLOAT) AS {col}" for col in EXPECTED_FEATURE_COLUMNS
    )
    binary_selects = ", ".join(
        f"CAST({col} AS TINYINT) AS {col}" for col in EXPECTED_BINARY_COLUMNS
    )
    csv_sql = _escape_sql_literal(csv_path.resolve().as_posix())
    out_sql = _escape_sql_literal(staging_dir.resolve().as_posix())
    mem_sql = _escape_sql_literal(memory_limit)

    started = time.perf_counter()
    try:
        with duckdb.connect(database=":memory:") as conn:
            conn.execute(f"SET memory_limit='{mem_sql}';")
            conn.execute(f"SET threads={int(threads)};")
            conn.execute("SET preserve_insertion_order=false;")
            conn.execute(
                f"""
                COPY (
                    SELECT {feature_selects}, {binary_selects}
                    FROM read_csv_auto('{csv_sql}', header=true)
                )
                TO '{out_sql}'
                (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (treatment));
                """
            )

        stats = _summarize_and_validate_parquet(staging_dir)
        _atomic_swap_dir(staging_dir, output_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    elapsed = round(time.perf_counter() - started, 3)
    manifest = ETLManifest(
        source_csv=str(csv_path),
        output_dir=str(output_dir),
        row_count=int(stats["row_count"]),
        treatment_rate=float(stats["treatment_rate"]),
        conversion_rate=float(stats["conversion_rate"]),
        visit_rate=float(stats["visit_rate"]),
        exposure_rate=float(stats["exposure_rate"]),
        parquet_size_mb=_dir_size_mb(output_dir),
        elapsed_seconds=elapsed,
        peak_rss_mb=_peak_rss_mb(),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def _resolve_kaggle_executable() -> str:
    which_hit = shutil.which("kaggle")
    if which_hit:
        return which_hit
    fallback = Path.home() / ".local" / "bin" / "kaggle.exe"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(
        "kaggle CLI executable not found on PATH or ~/.local/bin/kaggle.exe"
    )


def download_criteo_kaggle(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    dataset: str = "arashnic/uplift-modeling",
    filename: str = DEFAULT_CSV_NAME,
    force: bool = False,
) -> Path:
    """Download and unzip Criteo Uplift v2.1 from Kaggle into `raw_dir` if absent."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / filename
    if csv_path.is_file() and not force:
        return csv_path

    kaggle_bin = _resolve_kaggle_executable()
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(raw_dir),
        "--unzip",
    ]
    if force:
        cmd.append("--force")

    subprocess.run(cmd, check=True)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Kaggle download completed but expected file is missing: {csv_path}"
        )
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Criteo Uplift v2.1 download and ETL."""
    parser = argparse.ArgumentParser(description="Out-of-core DuckDB ETL for Criteo Uplift v2.1")
    parser.add_argument("--download", action="store_true", help="Download CSV via Kaggle CLI first")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--csv", type=Path, default=DEFAULT_RAW_DIR / DEFAULT_CSV_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--memory-limit", type=str, default="2GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run optional Kaggle download followed by out-of-core DuckDB Parquet ETL."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    csv_path: Path = args.csv
    if args.download:
        csv_path = download_criteo_kaggle(args.raw_dir, filename=csv_path.name)

    manifest = run_etl(
        csv_path=csv_path,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )
    print(manifest.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
