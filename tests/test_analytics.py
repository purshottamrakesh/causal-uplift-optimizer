"""TDD tests for budget-sweep ROI curves, conformal cohorts, and TreeSHAP uplift drivers."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest

from causal_uplift.eval.analytics import (
    AnalyticsSummary,
    ShapDriver,
    compute_budget_sweep,
    compute_uplift_shap_drivers,
    evaluate_conformal_cohort,
    run_w2_m2_analytics,
)
from causal_uplift.models.baseline import train_and_eval_naive_propensity_baseline
from causal_uplift.models.meta_learners import IPWSLearner, train_benchmark_suite


def test_compute_budget_sweep_identifies_profit_optimal_fraction() -> None:
    n = 2000
    t = np.tile([1, 0], n // 2).astype(np.int8)
    # Top 10% (200 rows): uplift = +0.50; rest: uplift = 0.0
    score = np.linspace(1.0, 0.0, n, dtype=np.float64)
    y = np.zeros(n, dtype=np.int8)
    # In top 200 rows: treated convert 50% uniformly across decile, control convert 0%
    top_t = np.flatnonzero(t[:200] == 1)
    y[top_t[::2]] = 1

    rows = compute_budget_sweep(
        y_true=y,
        scores=score,
        treatment=t,
        model_name="test_model",
        budgets=(0.05, 0.10, 0.20, 0.30, 0.50, 1.00),
        conversion_value=20.0,
        offer_cost=2.0,
    )
    assert len(rows) == 6
    best = max(rows, key=lambda r: r.net_profit)
    at_100 = next(r for r in rows if r.budget_fraction == pytest.approx(1.0))
    assert best.budget_fraction == pytest.approx(0.10)
    assert best.net_profit > at_100.net_profit


def test_evaluate_conformal_cohort_handles_nonempty_and_empty_filters() -> None:
    t = np.tile([1, 0], 100).astype(np.int8)
    y = np.zeros(200, dtype=np.int8)
    y[np.flatnonzero(t[:40] == 1)] = 1
    lower_90 = np.array([0.1] * 40 + [-0.05] * 160, dtype=np.float64)

    nonempty = evaluate_conformal_cohort(
        y_true=y,
        treatment=t,
        lower_bound=lower_90,
        threshold=0.0,
        conversion_value=25.0,
        offer_cost=0.02,
    )
    assert nonempty.n_targeted == 40
    assert nonempty.uplift == pytest.approx(1.0)
    assert nonempty.net_profit > 0.0

    empty = evaluate_conformal_cohort(
        y_true=y,
        treatment=t,
        lower_bound=lower_90,
        threshold=1.5,
        conversion_value=25.0,
        offer_cost=0.02,
    )
    assert empty.n_targeted == 0
    assert empty.net_profit == 0.0
    assert empty.roi_pct == 0.0


def test_compute_uplift_shap_drivers_returns_12_features_with_top_driver() -> None:
    rng = np.random.default_rng(11)
    n = 800
    x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
    t = rng.binomial(1, 0.85, size=n).astype(np.int8)
    # Strong uplift interaction exclusively on f0
    logit = -1.5 + 2.5 * t * (x[:, 0] > 0.2)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))).astype(np.int8)

    est = IPWSLearner(n_estimators=40, num_leaves=15, min_child_samples=15, random_state=11)
    est.fit(y, t, X=x)

    drivers = compute_uplift_shap_drivers(est, x[:200], max_samples=150, seed=11)
    assert len(drivers) == 12
    assert all(isinstance(d, ShapDriver) for d in drivers)
    assert all(d.feature != "treatment" for d in drivers)
    assert drivers[0].feature == "f0"
    assert drivers[0].mean_abs_shap > drivers[-1].mean_abs_shap


def test_run_w2_m2_analytics_exports_compact_streamlit_artifacts(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    def _make_rct(n: int) -> pl.DataFrame:
        x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
        t = rng.binomial(1, 0.85, size=n).astype(np.int8)
        logit = -1.2 + 1.2 * x[:, 1] + t * np.where(x[:, 0] > 0.2, 1.5, -0.8)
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

    _make_rct(1600).write_parquet(splits_dir / "train_3m.parquet")
    _make_rct(800).write_parquet(splits_dir / "val.parquet")
    _make_rct(800).write_parquet(splits_dir / "test.parquet")

    baseline_model = tmp_path / "models" / "baseline_propensity.lgb"
    baseline_report = tmp_path / "reports" / "baseline.json"
    train_and_eval_naive_propensity_baseline(
        splits_dir=splits_dir,
        model_path=baseline_model,
        report_path=baseline_report,
        seed=42,
    )

    models_dir = tmp_path / "models"
    comparison_report = tmp_path / "reports" / "w2_m1_comparison.json"
    train_benchmark_suite(
        splits_dir=splits_dir,
        models_dir=models_dir,
        comparison_report_path=comparison_report,
        baseline_report_path=baseline_report,
        n_estimators=40,
        min_child_samples=20,
        optuna_trials=2,
        seed=42,
    )
    assert joblib.load(models_dir / "best_uplift_bundle.joblib") is not None

    reports_dir = tmp_path / "reports"
    summary = run_w2_m2_analytics(
        splits_dir=splits_dir,
        models_dir=models_dir,
        baseline_model_path=baseline_model,
        reports_dir=reports_dir,
        shap_samples=200,
        preview_samples=300,
        seed=42,
    )

    assert isinstance(summary, AnalyticsSummary)
    curves_pq = reports_dir / "budget_curves.parquet"
    preview_pq = reports_dir / "test_scored_sample_50k.parquet"
    summary_json = reports_dir / "w2_m2_analytics.json"
    assert curves_pq.is_file()
    assert preview_pq.is_file()
    assert summary_json.is_file()
    assert (curves_pq.stat().st_size + preview_pq.stat().st_size) < 5 * 1024 * 1024

    preview_df = pl.read_parquet(preview_pq)
    assert preview_df.height == 300
    assert {"cate", "lower_90", "upper_90", "lower_95", "upper_95", "baseline_score"}.issubset(
        set(preview_df.columns)
    )
