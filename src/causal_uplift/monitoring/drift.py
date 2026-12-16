"""Evidently AI PSI & Wasserstein drift monitoring suite for causal uplift batches."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from evidently import Report
from evidently.presets import DataDriftPreset
from pydantic import BaseModel

from causal_uplift.models.meta_learners import (
    DEFAULT_MODELS_DIR,
    DEFAULT_SPLITS_DIR,
    FEATURE_COLUMNS,
    _predict_cate,
    load_uplift_bundle,
)

MONITORED_COLUMNS: tuple[str, ...] = (*FEATURE_COLUMNS, "cate")


class FeatureDriftMetric(BaseModel):
    """Per-column drift statistic and threshold verdict from Evidently."""

    column: str
    method: str
    score: float
    threshold: float
    drifted: bool


class DriftReportSummary(BaseModel):
    """Aggregated PSI + Wasserstein drift monitor result with recalibration trigger."""

    scenario_name: str
    reference_rows: int
    current_rows: int
    psi_drift_share: float
    wasserstein_drift_share: float
    alert_share_threshold: float
    recalibration_recommended: bool
    psi_metrics: list[FeatureDriftMetric]
    wasserstein_metrics: list[FeatureDriftMetric]
    html_report_path: str


class DualScenarioDriftSummary(BaseModel):
    """Saved W2-M2 monitoring artifact comparing clean holdout vs simulated covariate shift."""

    reference_source: str
    clean_holdout: DriftReportSummary
    simulated_covariate_shift: DriftReportSummary


def _extract_method_metrics(
    report_dict: dict[str, Any], method_name: str
) -> tuple[float, list[FeatureDriftMetric]]:
    drift_share = 0.0
    features: list[FeatureDriftMetric] = []
    for entry in report_dict.get("metrics", []):
        cfg = entry.get("config", {})
        mtype = str(cfg.get("type", ""))
        if mtype.endswith("DriftedColumnsCount"):
            val = entry.get("value", {})
            if isinstance(val, dict) and "share" in val:
                drift_share = float(val["share"])
        elif mtype.endswith("ValueDrift"):
            col = str(cfg.get("column", ""))
            threshold = float(cfg.get("threshold", 0.1))
            score = float(entry.get("value", 0.0))
            features.append(
                FeatureDriftMetric(
                    column=col,
                    method=str(cfg.get("method", method_name)),
                    score=score,
                    threshold=threshold,
                    drifted=bool(score >= threshold),
                )
            )
    features.sort(key=lambda m: m.score, reverse=True)
    return drift_share, features


def evaluate_drift_suite(
    *,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    scenario_name: str,
    summary_path: Path | None = None,
    html_path: Path | None = None,
    columns: Sequence[str] = MONITORED_COLUMNS,
    alert_share_threshold: float = 0.25,
) -> DriftReportSummary:
    """Run Evidently PSI and Wasserstein drift suites and trigger recalibration alerts."""
    cols = list(columns)
    ref = reference_df[cols].copy()
    cur = current_df[cols].copy()

    psi_snap = Report([DataDriftPreset(method="psi")]).run(cur, ref)
    was_snap = Report([DataDriftPreset(method="wasserstein")]).run(cur, ref)

    psi_share, psi_metrics = _extract_method_metrics(psi_snap.dict(), "psi")
    was_share, was_metrics = _extract_method_metrics(was_snap.dict(), "wasserstein")

    resolved_html = ""
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        psi_snap.save_html(str(html_path))
        resolved_html = str(html_path)

    recal = bool(
        (psi_share >= alert_share_threshold) or (was_share >= alert_share_threshold)
    )
    summary = DriftReportSummary(
        scenario_name=scenario_name,
        reference_rows=len(ref),
        current_rows=len(cur),
        psi_drift_share=psi_share,
        wasserstein_drift_share=was_share,
        alert_share_threshold=alert_share_threshold,
        recalibration_recommended=recal,
        psi_metrics=psi_metrics,
        wasserstein_metrics=was_metrics,
        html_report_path=resolved_html,
    )
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def _load_scored_sample(
    parquet_path: Path, estimator: Any, *, max_rows: int, seed: int
) -> pd.DataFrame:
    df = pl.read_parquet(parquet_path, columns=list(FEATURE_COLUMNS))
    if df.height > max_rows:
        df = df.sample(n=max_rows, with_replacement=False, shuffle=True, seed=seed)
    x = df.select(list(FEATURE_COLUMNS)).to_numpy().astype(np.float32, copy=False)
    cate = _predict_cate(estimator, x)
    pdf = df.to_pandas()
    pdf["cate"] = cate.astype(np.float32)
    return pdf


def run_criteo_drift_monitor(
    *,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = Path("reports"),
    sample_rows: int = 25_000,
    seed: int = 42,
) -> DualScenarioDriftSummary:
    """Evaluate clean val-vs-test holdout drift and a simulated +1.5 std covariate shift."""
    bundle = load_uplift_bundle(models_dir / "best_uplift_bundle.joblib")
    estimator = bundle["estimator"]

    ref_df = _load_scored_sample(
        splits_dir / "val.parquet", estimator, max_rows=sample_rows, seed=seed
    )
    test_clean_df = _load_scored_sample(
        splits_dir / "test.parquet", estimator, max_rows=sample_rows, seed=seed + 1
    )

    shifted_df = test_clean_df.copy()
    for col in ("f0", "f1", "f2", "f3", "f4"):
        col_std = float(ref_df[col].std())
        step = 1.5 * col_std if col_std > 1e-6 else 1.0
        shifted_df[col] = (shifted_df[col].to_numpy(dtype=np.float32) + step).astype(np.float32)
    x_shifted = shifted_df[list(FEATURE_COLUMNS)].to_numpy().astype(np.float32, copy=False)
    shifted_df["cate"] = _predict_cate(estimator, x_shifted).astype(np.float32)

    reports_dir.mkdir(parents=True, exist_ok=True)
    clean_summary = evaluate_drift_suite(
        reference_df=ref_df,
        current_df=test_clean_df,
        scenario_name="clean_val_vs_test_holdout",
        html_path=reports_dir / "evidently_drift_report_clean.html",
    )
    shift_summary = evaluate_drift_suite(
        reference_df=ref_df,
        current_df=shifted_df,
        scenario_name="simulated_covariate_shift",
        html_path=reports_dir / "evidently_drift_report.html",
    )

    dual = DualScenarioDriftSummary(
        reference_source=str(splits_dir / "val.parquet"),
        clean_holdout=clean_summary,
        simulated_covariate_shift=shift_summary,
    )
    (reports_dir / "drift_summary.json").write_text(
        dual.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return dual


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Evidently drift monitor suite."""
    parser = argparse.ArgumentParser(description="Run Evidently PSI & Wasserstein drift suite")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--sample-rows", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run clean and shifted Evidently drift scenarios and save JSON + HTML reports."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    summary = run_criteo_drift_monitor(
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        sample_rows=args.sample_rows,
        seed=args.seed,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
