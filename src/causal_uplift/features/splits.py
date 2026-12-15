"""Leakage-free stratified splitting and RCT balance verification via DuckDB."""

from __future__ import annotations

import argparse
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import duckdb
from pydantic import BaseModel, Field

from causal_uplift.etl.criteo_etl import EXPECTED_FEATURE_COLUMNS

DEFAULT_PARQUET_DIR = Path("data/processed/criteo_uplift")
DEFAULT_SPLITS_DIR = Path("data/processed/splits")
DEFAULT_BALANCE_REPORT = Path("reports/eda_balance.json")


class SplitManifest(BaseModel):
    """Metadata proving disjoint, stratified train/val/test and local sample splits."""

    source_dir: str
    splits_dir: str
    seed: int
    val_frac: float
    test_frac: float
    total_rows: int = Field(ge=1)
    train_rows: int = Field(ge=1)
    val_rows: int = Field(ge=1)
    test_rows: int = Field(ge=1)
    train_sample_rows: int = Field(ge=1)
    train_treatment_rate: float = Field(ge=0.0, le=1.0)
    val_treatment_rate: float = Field(ge=0.0, le=1.0)
    test_treatment_rate: float = Field(ge=0.0, le=1.0)
    train_conversion_rate: float = Field(ge=0.0, le=1.0)
    val_conversion_rate: float = Field(ge=0.0, le=1.0)
    test_conversion_rate: float = Field(ge=0.0, le=1.0)


class RCTBalanceReport(BaseModel):
    """Randomized Controlled Trial balance and ATE summary across treatment vs. control."""

    source_path: str
    n_total: int = Field(ge=1)
    n_treatment: int = Field(ge=1)
    n_control: int = Field(ge=1)
    treatment_ratio: float = Field(ge=0.0, le=1.0)
    conversion_rate_treatment: float = Field(ge=0.0, le=1.0)
    conversion_rate_control: float = Field(ge=0.0, le=1.0)
    conversion_ate: float
    visit_rate_treatment: float = Field(ge=0.0, le=1.0)
    visit_rate_control: float = Field(ge=0.0, le=1.0)
    visit_ate: float
    exposure_rate_treatment: float = Field(ge=0.0, le=1.0)
    feature_smd: dict[str, float]
    max_abs_smd: float = Field(ge=0.0)


def _escape_sql(value: str) -> str:
    return value.replace("'", "''")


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


def _parquet_stats(conn: duckdb.DuckDBPyConnection, path: Path) -> tuple[int, float, float]:
    sql_path = _escape_sql(path.resolve().as_posix())
    row = conn.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT,
            AVG(CAST(treatment AS DOUBLE)),
            AVG(CAST(conversion AS DOUBLE))
        FROM read_parquet('{sql_path}')
        """
    ).fetchone()
    if row is None or row[0] == 0:
        raise ValueError(f"Split file is empty: {path}")
    return int(row[0]), float(row[1]), float(row[2])


def create_stratified_splits(
    parquet_dir: Path = DEFAULT_PARQUET_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    *,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    sample_train_rows: int = 3_000_000,
    seed: int = 42,
    memory_limit: str = "2GB",
    threads: int = 4,
) -> SplitManifest:
    """Create disjoint, deterministic hash-stratified train/val/test + train_3m Parquet files."""
    if not (0.0 < val_frac < 1.0) or not (0.0 < test_frac < 1.0) or (val_frac + test_frac >= 1.0):
        raise ValueError(
            f"Invalid split fractions: val_frac={val_frac}, test_frac={test_frac}"
        )
    if sample_train_rows < 1:
        raise ValueError(f"sample_train_rows must be >= 1, got {sample_train_rows}")
    if not parquet_dir.exists():
        raise FileNotFoundError(f"Processed Parquet directory not found: {parquet_dir}")

    train_cut = int(round((1.0 - val_frac - test_frac) * 1000))
    val_cut = int(round((1.0 - test_frac) * 1000))

    parquet_glob = _escape_sql((parquet_dir / "**" / "*.parquet").resolve().as_posix())
    staging_dir = splits_dir.parent / f".staging_{splits_dir.name}_{uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    duck_tmp = staging_dir / "_ducktmp"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    tmp_sql = _escape_sql(duck_tmp.resolve().as_posix())
    mem_sql = _escape_sql(memory_limit)

    feature_cols = ", ".join(EXPECTED_FEATURE_COLUMNS)
    bucketed_parquet = staging_dir / "_bucketed.parquet"
    bucketed_sql = _escape_sql(bucketed_parquet.resolve().as_posix())

    try:
        with duckdb.connect(database=":memory:") as conn:
            conn.execute(f"SET memory_limit='{mem_sql}';")
            conn.execute(f"SET temp_directory='{tmp_sql}';")
            conn.execute(f"SET threads={int(threads)};")
            conn.execute("SET preserve_insertion_order=false;")

            conn.execute(
                f"""
                COPY (
                    SELECT
                        concat(
                            regexp_extract(filename, '([^/\\\\]+[/\\\\][^/\\\\]+)$', 1),
                            ':',
                            CAST(file_row_number AS VARCHAR)
                        ) AS row_id,
                        {feature_cols},
                        CAST(treatment AS TINYINT) AS treatment,
                        CAST(conversion AS TINYINT) AS conversion,
                        CAST(visit AS TINYINT) AS visit,
                        CAST(exposure AS TINYINT) AS exposure,
                        CAST(
                            FLOOR(
                                (ROW_NUMBER() OVER (
                                    PARTITION BY treatment, conversion
                                    ORDER BY hash(filename, file_row_number, {int(seed)})
                                ) - 1) * 1000.0
                                / COUNT(*) OVER (PARTITION BY treatment, conversion)
                            ) AS SMALLINT
                        ) AS _bucket
                    FROM read_parquet(
                        '{parquet_glob}',
                        hive_partitioning=true,
                        filename=true,
                        file_row_number=true
                    )
                )
                TO '{bucketed_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )

            split_specs = [
                ("train.parquet", f"_bucket < {train_cut}"),
                ("val.parquet", f"_bucket >= {train_cut} AND _bucket < {val_cut}"),
                ("test.parquet", f"_bucket >= {val_cut}"),
            ]
            for filename, predicate in split_specs:
                out_file = _escape_sql((staging_dir / filename).resolve().as_posix())
                conn.execute(
                    f"""
                    COPY (
                        SELECT row_id, {feature_cols}, treatment, conversion, visit, exposure
                        FROM read_parquet('{bucketed_sql}')
                        WHERE {predicate}
                    )
                    TO '{out_file}' (FORMAT PARQUET, COMPRESSION ZSTD);
                    """
                )

            bucketed_parquet.unlink(missing_ok=True)

            train_path = staging_dir / "train.parquet"
            val_path = staging_dir / "val.parquet"
            test_path = staging_dir / "test.parquet"
            sample_path = staging_dir / "train_3m.parquet"

            train_rows, train_tr, train_cr = _parquet_stats(conn, train_path)
            val_rows, val_tr, val_cr = _parquet_stats(conn, val_path)
            test_rows, test_tr, test_cr = _parquet_stats(conn, test_path)

            if sample_train_rows >= train_rows:
                shutil.copy2(train_path, sample_path)
            else:
                train_sql = _escape_sql(train_path.resolve().as_posix())
                sample_sql = _escape_sql(sample_path.resolve().as_posix())
                conn.execute(
                    f"""
                    COPY (
                        SELECT *
                        FROM read_parquet('{train_sql}')
                        ORDER BY
                            (ROW_NUMBER() OVER (
                                PARTITION BY treatment, conversion
                                ORDER BY hash(row_id, {int(seed) + 1})
                            ) - 1.0)
                            / COUNT(*) OVER (PARTITION BY treatment, conversion),
                            hash(row_id, {int(seed) + 1})
                        LIMIT {int(sample_train_rows)}
                    )
                    TO '{sample_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
                    """
                )

            sample_rows, _, _ = _parquet_stats(conn, sample_path)

        shutil.rmtree(duck_tmp, ignore_errors=True)

        manifest = SplitManifest(
            source_dir=str(parquet_dir),
            splits_dir=str(splits_dir),
            seed=seed,
            val_frac=val_frac,
            test_frac=test_frac,
            total_rows=train_rows + val_rows + test_rows,
            train_rows=train_rows,
            val_rows=val_rows,
            test_rows=test_rows,
            train_sample_rows=sample_rows,
            train_treatment_rate=train_tr,
            val_treatment_rate=val_tr,
            test_treatment_rate=test_tr,
            train_conversion_rate=train_cr,
            val_conversion_rate=val_cr,
            test_conversion_rate=test_cr,
        )
        (staging_dir / "split_manifest.json").write_text(
            manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        _atomic_swap_dir(staging_dir, splits_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return manifest


def compute_rct_balance(
    parquet_path: Path,
    *,
    memory_limit: str = "2GB",
    threads: int = 4,
) -> RCTBalanceReport:
    """Compute treatment/control rates, ATEs, and per-feature SMDs via DuckDB."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet path not found: {parquet_path}")

    source_sql = _escape_sql(parquet_path.resolve().as_posix())
    mem_sql = _escape_sql(memory_limit)

    stat_exprs = ", ".join(
        f"AVG(CAST({col} AS DOUBLE)) AS mean_{col}, "
        f"COALESCE(VAR_SAMP(CAST({col} AS DOUBLE)), 0.0) AS var_{col}"
        for col in EXPECTED_FEATURE_COLUMNS
    )

    with duckdb.connect(database=":memory:") as conn:
        conn.execute(f"SET memory_limit='{mem_sql}';")
        conn.execute(f"SET threads={int(threads)};")
        rows = conn.execute(
            f"""
            SELECT
                CAST(treatment AS INTEGER) AS treatment,
                COUNT(*)::BIGINT AS n_rows,
                AVG(CAST(conversion AS DOUBLE)) AS conv_rate,
                AVG(CAST(visit AS DOUBLE)) AS visit_rate,
                AVG(CAST(exposure AS DOUBLE)) AS exp_rate,
                {stat_exprs}
            FROM read_parquet('{source_sql}', hive_partitioning=true)
            GROUP BY CAST(treatment AS INTEGER)
            ORDER BY treatment
            """
        ).fetchall()

    if len(rows) != 2 or rows[0][0] != 0 or rows[1][0] != 1:
        raise ValueError(f"Expected both treatment=0 and treatment=1 groups in {parquet_path}")

    ctrl, trt = rows[0], rows[1]
    n_ctrl, n_trt = int(ctrl[1]), int(trt[1])
    n_total = n_ctrl + n_trt
    conv_c, conv_t = float(ctrl[2]), float(trt[2])
    visit_c, visit_t = float(ctrl[3]), float(trt[3])
    exp_t = float(trt[4])

    feature_smd: dict[str, float] = {}
    for idx, col in enumerate(EXPECTED_FEATURE_COLUMNS):
        base_offset = 5 + idx * 2
        mean_c, var_c = float(ctrl[base_offset]), float(ctrl[base_offset + 1])
        mean_t, var_t = float(trt[base_offset]), float(trt[base_offset + 1])
        pooled_sd = math.sqrt(max(0.0, (var_t + var_c) / 2.0))
        smd = 0.0 if pooled_sd <= 1e-12 else (mean_t - mean_c) / pooled_sd
        feature_smd[col] = round(smd, 6)

    max_abs_smd = max((abs(v) for v in feature_smd.values()), default=0.0)
    return RCTBalanceReport(
        source_path=str(parquet_path),
        n_total=n_total,
        n_treatment=n_trt,
        n_control=n_ctrl,
        treatment_ratio=n_trt / n_total,
        conversion_rate_treatment=conv_t,
        conversion_rate_control=conv_c,
        conversion_ate=conv_t - conv_c,
        visit_rate_treatment=visit_t,
        visit_rate_control=visit_c,
        visit_ate=visit_t - visit_c,
        exposure_rate_treatment=exp_t,
        feature_smd=feature_smd,
        max_abs_smd=max_abs_smd,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for stratified splits and RCT balance reporting."""
    parser = argparse.ArgumentParser(description="Create stratified splits & verify RCT balance")
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--balance-report", type=Path, default=DEFAULT_BALANCE_REPORT)
    parser.add_argument("--sample-train-rows", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run stratified split creation and RCT balance check on the training split."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    split_manifest = create_stratified_splits(
        parquet_dir=args.parquet_dir,
        splits_dir=args.splits_dir,
        sample_train_rows=args.sample_train_rows,
        seed=args.seed,
    )
    balance = compute_rct_balance(args.splits_dir / "train.parquet")
    args.balance_report.parent.mkdir(parents=True, exist_ok=True)
    args.balance_report.write_text(balance.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(split_manifest.model_dump_json(indent=2))
    print(balance.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
