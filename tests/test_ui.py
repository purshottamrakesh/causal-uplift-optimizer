"""TDD tests for Streamlit dashboard data loaders, ROI simulator, and live/local scorer."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from causal_uplift.models.conformal import SplitConformalCATE
from causal_uplift.models.inference import FEATURE_COLUMNS, IPWSLearner
from causal_uplift.ui.data import (
    DashboardArtifacts,
    SimulatedCohortKPI,
    evaluate_holdout_kpi,
    load_dashboard_artifacts,
    load_design_tokens,
    score_single_customer,
    simulate_budget_economics,
)


def _seed_ui_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(9)
    n = 300
    x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
    t = np.tile([1, 0], n // 2).astype(np.int8)
    y = np.zeros(n, dtype=np.int8)
    # Strong uplift in first 60 rows
    y[np.flatnonzero(t[:60] == 1)] = 1

    cate = np.linspace(0.05, -0.01, n, dtype=np.float32)
    lower_90 = cate - 0.015
    upper_90 = cate + 0.015
    lower_95 = cate - 0.025
    upper_95 = cate + 0.025

    sample_df = pl.DataFrame(
        {
            **{f"f{j}": x[:, j] for j in range(12)},
            "treatment": t,
            "conversion": y,
            "baseline_score": np.linspace(0.2, 0.01, n, dtype=np.float32),
            "cate": cate,
            "lower_90": lower_90,
            "upper_90": upper_90,
            "lower_95": lower_95,
            "upper_95": upper_95,
        }
    )
    curves_df = pl.DataFrame(
        {
            "model_name": ["tuned_ipw_s_learner", "baseline_propensity"],
            "budget_fraction": [0.15, 0.20],
            "n_total": [2795916, 2795916],
            "n_targeted": [419387, 559183],
            "uplift": [0.0064, 0.0051],
            "incremental_conversions": [2689.2, 2841.6],
            "conversion_value": [25.0, 25.0],
            "offer_cost": [0.02, 0.02],
            "total_cost": [8387.74, 11183.66],
            "gross_incremental_value": [67230.3, 71039.1],
            "net_profit": [58842.6, 59855.4],
            "roi_pct": [701.5, 535.2],
        }
    )

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sample_df.write_parquet(reports_dir / "test_scored_sample_50k.parquet")
    curves_df.write_parquet(reports_dir / "budget_curves.parquet")
    (reports_dir / "w2_m2_analytics.json").write_text(
        json.dumps(
            {
                "test_rows": 2795916,
                "best_model_name": "tuned_ipw_s_learner",
                "shap_drivers": [
                    {"feature": "f2", "mean_abs_shap": 0.04, "mean_signed_shap": -0.007}
                ],
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "drift_summary.json").write_text(
        json.dumps(
            {
                "clean_holdout": {"recalibration_recommended": False, "psi_drift_share": 0.0},
                "simulated_covariate_shift": {
                    "recalibration_recommended": True,
                    "psi_drift_share": 0.3846,
                },
            }
        ),
        encoding="utf-8",
    )

    est = IPWSLearner(n_estimators=25, num_leaves=15, min_child_samples=15, random_state=9)
    est.fit(y, t, X=x)

    def _clf(seed: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=15,
            num_leaves=15,
            min_child_samples=15,
            random_state=seed,
            verbose=-1,
        )

    mu0 = _clf(1).fit(x[t == 0], y[t == 0])
    mu1 = _clf(2).fit(x[t == 1], y[t == 1])
    prop = _clf(3).fit(x, t)
    cal = SplitConformalCATE.fit_calibration(
        cate_cal=np.zeros(60),
        psi_cal=rng.normal(0.0, 0.04, size=60),
        sigma_cal=np.ones(60),
        alphas=(0.10, 0.05),
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": "tuned_ipw_s_learner",
            "feature_columns": list(FEATURE_COLUMNS),
            "estimator": est,
            "nuisance": {"mu0": mu0, "mu1": mu1, "propensity": prop},
        },
        models_dir / "best_uplift_bundle.joblib",
        compress=3,
    )
    (models_dir / "conformal_calibrator.json").write_text(
        cal.model_dump_json(indent=2), encoding="utf-8"
    )
    return reports_dir, models_dir


def test_load_design_tokens_and_artifacts(tmp_path: Path) -> None:
    tokens = load_design_tokens(Path(__file__).resolve().parents[1] / "design_tokens.json")
    assert tokens["colors"]["bg_canvas"] == "#08090A"
    assert tokens["colors"]["accent_lime"] == "#E4F222"

    reports_dir, _ = _seed_ui_fixtures(tmp_path)
    artifacts = load_dashboard_artifacts(reports_dir)
    assert isinstance(artifacts, DashboardArtifacts)
    assert artifacts.scored_sample.height == 300
    assert artifacts.budget_curves.height == 2
    assert artifacts.analytics["best_model_name"] == "tuned_ipw_s_learner"


def test_simulate_budget_economics_filters_and_scales_cleanly(tmp_path: Path) -> None:
    reports_dir, _ = _seed_ui_fixtures(tmp_path)
    artifacts = load_dashboard_artifacts(reports_dir)

    kpi_all = simulate_budget_economics(
        artifacts.scored_sample,
        budget_fraction=0.20,
        conversion_value=25.0,
        offer_cost=0.02,
        confidence_filter="none",
        population_scale=2_795_916,
    )
    assert isinstance(kpi_all, SimulatedCohortKPI)
    assert kpi_all.n_targeted_scaled == pytest.approx(2_795_916 * 0.20, rel=0.02)
    assert kpi_all.uplift > 0.5
    assert kpi_all.net_profit > 0.0

    kpi_c90 = simulate_budget_economics(
        artifacts.scored_sample,
        budget_fraction=1.00,
        conversion_value=25.0,
        offer_cost=0.02,
        confidence_filter="lower_90",
        population_scale=2_795_916,
    )
    assert 0 < kpi_c90.n_sample_selected < 300
    assert kpi_c90.net_profit > 0.0


def test_score_single_customer_falls_back_to_local_bundle(tmp_path: Path) -> None:
    _, models_dir = _seed_ui_fixtures(tmp_path)
    features = {f"f{j}": 0.0 for j in range(12)}
    result = score_single_customer(
        features,
        alpha=0.10,
        conversion_value=25.0,
        offer_cost=0.02,
        models_dir=models_dir,
        api_url=None,
    )
    assert result["source"] == "local_bundle"
    assert result["model_name"] == "tuned_ipw_s_learner"
    pred = result["prediction"]
    assert pred["lower"] <= pred["cate"] <= pred["upper"]


def test_streamlit_app_renders_all_tabs_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert not at.error
    assert len(at.tabs) == 4
    assert len(at.get("plotly_chart")) == 4


def test_evaluate_holdout_kpi_matches_exact_curve_metrics(tmp_path: Path) -> None:
    reports_dir, _ = _seed_ui_fixtures(tmp_path)
    artifacts = load_dashboard_artifacts(reports_dir)
    kpi = evaluate_holdout_kpi(
        artifacts,
        budget_fraction=0.15,
        conversion_value=25.0,
        offer_cost=0.02,
        confidence_filter="none",
    )
    assert kpi.n_targeted_scaled == 419387
    assert kpi.uplift == pytest.approx(0.0064)
    assert kpi.net_profit == pytest.approx(58714.2, rel=0.01)

