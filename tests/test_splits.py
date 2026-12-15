"""TDD tests for leakage-free stratified splitting and RCT balance verification."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from causal_uplift.etl.criteo_etl import EXPECTED_COLUMNS, run_etl
from causal_uplift.features.splits import (
    RCTBalanceReport,
    SplitManifest,
    compute_rct_balance,
    create_stratified_splits,
)


def _make_sample_criteo_parquet(
    tmp_path: Path, n_rows: int = 1000, *, constant_f0: bool = False
) -> Path:
    import random

    rng = random.Random(123)
    csv_path = tmp_path / "sample.csv"
    out_dir = tmp_path / "criteo_uplift"
    manifest_path = tmp_path / "manifest.json"

    lines = [",".join(EXPECTED_COLUMNS)]
    for i in range(n_rows):
        treatment = 1 if (i % 20) < 17 else 0  # exact 85%
        visit = 1 if (i % 10 == 0) else 0
        conversion = 1 if (i % 25 == 0) else 0
        exposure = 1 if (treatment == 1 and i % 5 == 0) else 0
        feats = [
            "1.0" if (constant_f0 and j == 0) else f"{rng.gauss(0.0, 1.0):.5f}"
            for j in range(12)
        ]
        lines.append(",".join(feats + [str(treatment), str(conversion), str(visit), str(exposure)]))

    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_etl(csv_path, out_dir, manifest_path, memory_limit="512MB", threads=2)
    return out_dir


def test_create_stratified_splits_produces_disjoint_stratified_parquets(tmp_path: Path) -> None:
    parquet_dir = _make_sample_criteo_parquet(tmp_path, n_rows=1000)
    splits_dir = tmp_path / "splits"

    manifest = create_stratified_splits(
        parquet_dir=parquet_dir,
        splits_dir=splits_dir,
        val_frac=0.2,
        test_frac=0.2,
        sample_train_rows=300,
        seed=42,
    )

    assert isinstance(manifest, SplitManifest)
    assert manifest.total_rows == 1000
    assert manifest.train_rows + manifest.val_rows + manifest.test_rows == 1000
    assert 550 <= manifest.train_rows <= 650
    assert 150 <= manifest.val_rows <= 250
    assert 150 <= manifest.test_rows <= 250
    assert manifest.train_sample_rows == 300

    train_df = pl.read_parquet(splits_dir / "train.parquet")
    val_df = pl.read_parquet(splits_dir / "val.parquet")
    test_df = pl.read_parquet(splits_dir / "test.parquet")
    sample_df = pl.read_parquet(splits_dir / "train_3m.parquet")

    train_ids = set(train_df["row_id"].to_list())
    val_ids = set(val_df["row_id"].to_list())
    test_ids = set(test_df["row_id"].to_list())
    sample_ids = set(sample_df["row_id"].to_list())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert sample_ids.issubset(train_ids)
    assert abs(train_df["treatment"].mean() - 0.85) < 0.05
    assert abs(val_df["treatment"].mean() - 0.85) < 0.05
    assert abs(test_df["treatment"].mean() - 0.85) < 0.05
    assert abs(sample_df["treatment"].mean() - 0.85) < 0.05
    assert not (splits_dir / "_ducktmp").exists()


def test_create_stratified_splits_rejects_invalid_fractions(tmp_path: Path) -> None:
    parquet_dir = _make_sample_criteo_parquet(tmp_path, n_rows=100)
    with pytest.raises(ValueError, match="fractions"):
        create_stratified_splits(
            parquet_dir=parquet_dir,
            splits_dir=tmp_path / "splits",
            val_frac=0.5,
            test_frac=0.5,
        )


def test_compute_rct_balance_reports_smd_and_ates(tmp_path: Path) -> None:
    parquet_dir = _make_sample_criteo_parquet(tmp_path, n_rows=1000)
    splits_dir = tmp_path / "splits"
    create_stratified_splits(parquet_dir, splits_dir, sample_train_rows=300, seed=42)

    report = compute_rct_balance(splits_dir / "train.parquet")
    assert isinstance(report, RCTBalanceReport)
    assert report.n_total == report.n_treatment + report.n_control
    assert abs(report.treatment_ratio - 0.85) < 0.05
    assert set(report.feature_smd.keys()) == {f"f{i}" for i in range(12)}
    assert report.max_abs_smd == pytest.approx(
        max(abs(v) for v in report.feature_smd.values())
    )


def test_compute_rct_balance_handles_zero_variance_feature(tmp_path: Path) -> None:
    parquet_dir = _make_sample_criteo_parquet(tmp_path, n_rows=200, constant_f0=True)
    splits_dir = tmp_path / "splits"
    create_stratified_splits(parquet_dir, splits_dir, sample_train_rows=100, seed=42)

    report = compute_rct_balance(splits_dir / "train.parquet")
    assert report.feature_smd["f0"] == 0.0
