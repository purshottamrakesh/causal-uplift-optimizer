"""TDD tests for Evidently PSI/Wasserstein drift monitoring and Kaggle 30 GB full-scale runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

from causal_uplift.monitoring.drift import (
    DriftReportSummary,
    FeatureDriftMetric,
    evaluate_drift_suite,
)


def _synthetic_scored_batch(
    n: int, *, seed: int, shift_features: tuple[int, ...] = (), shift_magnitude: float = 0.0
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
    for col_idx in shift_features:
        x[:, col_idx] = x[:, col_idx] + np.float32(shift_magnitude)
    cate = (0.01 * x[:, 0] - 0.005 * x[:, 1]).astype(np.float32)
    data = {f"f{j}": x[:, j] for j in range(12)}
    data["cate"] = cate
    return pl.DataFrame(data)


def test_evaluate_drift_suite_distinguishes_clean_vs_shifted_batches(tmp_path: Path) -> None:
    ref_df = _synthetic_scored_batch(1000, seed=1)
    clean_df = _synthetic_scored_batch(1000, seed=2)
    shifted_df = _synthetic_scored_batch(
        1000, seed=3, shift_features=(0, 1, 2, 3, 4), shift_magnitude=2.5
    )

    clean_summary_path = tmp_path / "clean_drift.json"
    clean_html_path = tmp_path / "clean_drift.html"
    clean_report = evaluate_drift_suite(
        reference_df=ref_df.to_pandas(),
        current_df=clean_df.to_pandas(),
        scenario_name="clean_holdout",
        summary_path=clean_summary_path,
        html_path=clean_html_path,
    )
    assert isinstance(clean_report, DriftReportSummary)
    assert clean_report.scenario_name == "clean_holdout"
    assert clean_report.recalibration_recommended is False
    assert clean_report.psi_drift_share < 0.2
    assert len(clean_report.psi_metrics) == 13
    assert len(clean_report.wasserstein_metrics) == 13
    assert all(isinstance(m, FeatureDriftMetric) for m in clean_report.psi_metrics)
    assert clean_html_path.is_file() and clean_html_path.stat().st_size > 1000

    shift_summary_path = tmp_path / "shift_drift.json"
    shift_html_path = tmp_path / "shift_drift.html"
    shift_report = evaluate_drift_suite(
        reference_df=ref_df.to_pandas(),
        current_df=shifted_df.to_pandas(),
        scenario_name="simulated_covariate_shift",
        summary_path=shift_summary_path,
        html_path=shift_html_path,
    )
    assert shift_report.recalibration_recommended is True
    assert shift_report.psi_drift_share > 0.3
    assert shift_report.wasserstein_drift_share > 0.3
    assert shift_summary_path.is_file()
    assert shift_html_path.is_file()


def test_kaggle_full_scale_script_runs_on_synthetic_splits(tmp_path: Path) -> None:
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "kaggle_full_scale.py"
    )
    assert script_path.is_file()
    spec = importlib.util.spec_from_file_location("kaggle_full_scale", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(77)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    def _make_split(n: int) -> pl.DataFrame:
        x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
        t = rng.binomial(1, 0.85, size=n).astype(np.int8)
        logit = -1.0 + t * np.where(x[:, 0] > 0.0, 1.4, -0.6)
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))).astype(np.int8)
        return pl.DataFrame(
            {
                "row_id": [f"r_{i}" for i in range(n)],
                **{f"f{j}": x[:, j] for j in range(12)},
                "treatment": t,
                "conversion": y,
                "visit": y,
                "exposure": t,
            }
        )

    _make_split(1200).write_parquet(splits_dir / "train.parquet")
    _make_split(600).write_parquet(splits_dir / "val.parquet")
    _make_split(600).write_parquet(splits_dir / "test.parquet")

    out_dir = tmp_path / "kaggle_out"
    exit_code = mod.main(
        [
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(out_dir),
            "--n-estimators",
            "30",
            "--min-child-samples",
            "20",
            "--seed",
            "77",
        ]
    )
    assert exit_code == 0
    assert (out_dir / "kaggle_full_scale.json").is_file()
    assert (out_dir / "kaggle_full_bundle.joblib").is_file()
