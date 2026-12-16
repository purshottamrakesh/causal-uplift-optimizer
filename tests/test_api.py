"""TDD tests for the lean FastAPI causal uplift scoring & drift observability API."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from fastapi.testclient import TestClient

from causal_uplift.api.app import create_app
from causal_uplift.models.conformal import SplitConformalCATE
from causal_uplift.models.inference import FEATURE_COLUMNS, IPWSLearner


def _seed_api_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(123)
    n = 400
    x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
    t = rng.binomial(1, 0.85, size=n).astype(np.int8)
    logit = -1.2 + t * np.where(x[:, 0] > 0.0, 1.8, -0.6)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))).astype(np.int8)

    est = IPWSLearner(n_estimators=30, num_leaves=15, min_child_samples=15, random_state=123)
    est.fit(y, t, X=x)

    import lightgbm as lgb

    def _clf(seed: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=20,
            num_leaves=15,
            min_child_samples=15,
            random_state=seed,
            verbose=-1,
        )

    mu0 = _clf(1).fit(x[t == 0], y[t == 0])
    mu1 = _clf(2).fit(x[t == 1], y[t == 1])
    prop = _clf(3).fit(x, t)

    calibrator = SplitConformalCATE.fit_calibration(
        cate_cal=np.zeros(100),
        psi_cal=rng.normal(0.0, 0.05, size=100),
        sigma_cal=np.ones(100),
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
        calibrator.model_dump_json(indent=2), encoding="utf-8"
    )

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "w2_m2_analytics.json").write_text(
        json.dumps({"test_rows": 2795916, "best_model_name": "tuned_ipw_s_learner"}),
        encoding="utf-8",
    )
    (reports_dir / "drift_summary.json").write_text(
        json.dumps(
            {
                "clean_holdout": {"recalibration_recommended": False},
                "simulated_covariate_shift": {"recalibration_recommended": True},
            }
        ),
        encoding="utf-8",
    )
    return models_dir, reports_dir


def test_api_health_and_cached_summaries(tmp_path: Path) -> None:
    models_dir, reports_dir = _seed_api_fixtures(tmp_path)
    with TestClient(create_app(models_dir=models_dir, reports_dir=reports_dir)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_name"] == "tuned_ipw_s_learner"
        assert body["feature_count"] == 12
        assert body["alphas"] == [0.1, 0.05]

        analytics = client.get("/analytics/summary")
        assert analytics.status_code == 200
        assert analytics.json()["test_rows"] == 2795916

        drift = client.get("/drift/summary")
        assert drift.status_code == 200
        assert drift.json()["clean_holdout"]["recalibration_recommended"] is False
        assert drift.json()["simulated_covariate_shift"]["recalibration_recommended"] is True


def test_api_score_returns_conformal_bounds_and_validates_inputs(tmp_path: Path) -> None:
    models_dir, reports_dir = _seed_api_fixtures(tmp_path)
    row_high = {f"f{j}": 0.0 for j in range(12)}
    row_high["f0"] = 2.0
    row_low = {f"f{j}": 0.0 for j in range(12)}
    row_low["f0"] = -2.0

    with TestClient(create_app(models_dir=models_dir, reports_dir=reports_dir)) as client:
        resp = client.post(
            "/score",
            json={
                "rows": [row_high, row_low],
                "alpha": 0.10,
                "conversion_value": 25.0,
                "offer_cost": 0.02,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == "tuned_ipw_s_learner"
        assert data["alpha"] == 0.10
        assert len(data["predictions"]) == 2
        for pred in data["predictions"]:
            assert pred["lower"] <= pred["cate"] <= pred["upper"]
            assert isinstance(pred["conformal_positive"], bool)
            assert isinstance(pred["net_profitable_at_floor"], bool)

        bad_alpha = client.post("/score", json={"rows": [row_high], "alpha": 0.33})
        assert bad_alpha.status_code == 422


def test_api_module_does_not_import_heavy_training_or_drift_deps() -> None:
    import subprocess

    script = (
        "import sys, causal_uplift.api.app; "
        "heavy = ('optuna', 'econml', 'shap', 'evidently', 'polars', 'duckdb'); "
        "loaded = [p for p in heavy if p in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
