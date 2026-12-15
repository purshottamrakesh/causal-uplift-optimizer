"""Unit and integration tests for the out-of-core Criteo Uplift v2.1 ETL pipeline."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from causal_uplift.etl.criteo_etl import (
    EXPECTED_COLUMNS,
    ETLManifest,
    download_criteo_kaggle,
    main,
    run_etl,
    validate_csv_header,
)


def _write_synthetic_criteo_csv(
    path: Path, n_rows: int = 20, *, bad_treatment: bool = False
) -> None:
    header = ",".join(EXPECTED_COLUMNS)
    lines = [header]
    for i in range(n_rows):
        features = [f"{(i + j) * 0.01:.4f}" for j in range(12)]
        treatment = "2" if (bad_treatment and i == 0) else ("1" if i < 17 else "0")
        visit = "1" if i % 4 == 0 else "0"
        conversion = "1" if i % 10 == 0 else "0"
        exposure = "1" if treatment == "1" and i % 2 == 0 else "0"
        lines.append(",".join(features + [treatment, conversion, visit, exposure]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_expected_columns_match_criteo_v21_schema() -> None:
    expected = tuple(f"f{i}" for i in range(12)) + (
        "treatment",
        "conversion",
        "visit",
        "exposure",
    )
    assert EXPECTED_COLUMNS == expected


def test_validate_csv_header_raises_when_file_missing(tmp_path: Path) -> None:
    missing_csv = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="CSV"):
        validate_csv_header(missing_csv)


def test_validate_csv_header_raises_when_columns_missing(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("f0,f1,treatment\n0.1,0.2,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_csv_header(bad_csv)


def test_validate_csv_header_accepts_valid_criteo_header(tmp_path: Path) -> None:
    good_csv = tmp_path / "good.csv"
    header = ",".join(EXPECTED_COLUMNS)
    row = ",".join(["0.0"] * 12 + ["1", "0", "0", "1"])
    good_csv.write_text(f"{header}\n{row}\n", encoding="utf-8")

    cols = validate_csv_header(good_csv)
    assert tuple(cols) == EXPECTED_COLUMNS


def test_run_etl_writes_partitioned_zstd_parquet_and_manifest(tmp_path: Path) -> None:
    csv_path = tmp_path / "criteo.csv"
    out_dir = tmp_path / "processed" / "criteo_uplift"
    manifest_path = tmp_path / "processed" / "manifest.json"
    _write_synthetic_criteo_csv(csv_path, n_rows=20)

    manifest = run_etl(csv_path, out_dir, manifest_path, memory_limit="512MB", threads=2)

    assert manifest_path.is_file()
    loaded = ETLManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert loaded == manifest
    assert manifest.row_count == 20
    assert manifest.treatment_rate == pytest.approx(0.85)
    assert manifest.visit_rate == pytest.approx(0.25)
    assert manifest.conversion_rate == pytest.approx(0.10)
    assert manifest.parquet_size_mb > 0.0
    assert manifest.peak_rss_mb > 0.0
    assert (out_dir / "treatment=0").is_dir()
    assert (out_dir / "treatment=1").is_dir()

    df = pl.scan_parquet(out_dir / "**" / "*.parquet").collect()
    assert df.height == 20
    assert df.schema["f0"] == pl.Float32
    assert df.schema["conversion"] == pl.Int8


def test_run_etl_is_idempotent_on_existing_output_dir(tmp_path: Path) -> None:
    csv_path = tmp_path / "criteo.csv"
    out_dir = tmp_path / "processed" / "criteo_uplift"
    manifest_path = tmp_path / "processed" / "manifest.json"
    _write_synthetic_criteo_csv(csv_path, n_rows=20)

    run_etl(csv_path, out_dir, manifest_path, memory_limit="512MB", threads=2)
    second = run_etl(csv_path, out_dir, manifest_path, memory_limit="512MB", threads=2)

    assert second.row_count == 20
    df = pl.scan_parquet(out_dir / "**" / "*.parquet").collect()
    assert df.height == 20


def test_run_etl_rejects_non_binary_target_values_atomically(tmp_path: Path) -> None:
    good_csv = tmp_path / "good.csv"
    bad_csv = tmp_path / "bad.csv"
    out_dir = tmp_path / "processed" / "criteo_uplift"
    manifest_path = tmp_path / "processed" / "manifest.json"
    _write_synthetic_criteo_csv(good_csv, n_rows=20)
    _write_synthetic_criteo_csv(bad_csv, n_rows=20, bad_treatment=True)

    run_etl(good_csv, out_dir, manifest_path, memory_limit="512MB", threads=2)

    with pytest.raises(ValueError, match="Invalid binary values"):
        run_etl(bad_csv, out_dir, manifest_path, memory_limit="512MB", threads=2)

    df = pl.scan_parquet(out_dir / "**" / "*.parquet").collect()
    assert df.height == 20


def test_download_criteo_kaggle_skips_when_csv_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    existing_csv = raw_dir / "criteo-uplift-v2.1.csv"
    existing_csv.write_text("placeholder\n", encoding="utf-8")

    def _fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("subprocess.run should not be called when CSV already exists")

    monkeypatch.setattr("causal_uplift.etl.criteo_etl.subprocess.run", _fail_if_called)
    result = download_criteo_kaggle(raw_dir)
    assert result == existing_csv


def test_cli_main_runs_etl_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "criteo.csv"
    out_dir = tmp_path / "processed" / "criteo_uplift"
    manifest_path = tmp_path / "processed" / "manifest.json"
    _write_synthetic_criteo_csv(csv_path, n_rows=20)

    exit_code = main(
        [
            "--csv",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--manifest",
            str(manifest_path),
            "--memory-limit",
            "512MB",
            "--threads",
            "2",
        ]
    )
    assert exit_code == 0
    assert manifest_path.is_file()
