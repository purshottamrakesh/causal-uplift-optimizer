"""Lean FastAPI scoring, split-conformal uncertainty, and cached analytics/drift service."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from causal_uplift.models.conformal import SplitConformalCATE
from causal_uplift.models.inference import (
    FEATURE_COLUMNS,
    load_uplift_bundle,
    predict_uplift_with_intervals,
)


class UpliftFeatureRow(BaseModel):
    """Single Criteo 12-feature vector for causal uplift scoring."""

    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float


class ScoreRequest(BaseModel):
    """Batch scoring request with business economics and conformal miscoverage level."""

    rows: list[UpliftFeatureRow] = Field(..., min_length=1, max_length=5000)
    alpha: Literal[0.10, 0.05] = 0.10
    conversion_value: float = Field(default=25.0, gt=0.0)
    offer_cost: float = Field(default=0.02, gt=0.0)


class RowScoreOutput(BaseModel):
    """Per-user causal uplift estimate, split-conformal bounds, and ROI recommendation."""

    cate: float
    lower: float
    upper: float
    expected_net_value: float
    conformal_positive: bool
    net_profitable_at_floor: bool


class ScoreResponse(BaseModel):
    """Batch scoring response with per-row predictions and cohort targeting counts."""

    model_name: str
    alpha: float
    n_rows: int
    n_conformal_positive: int
    n_profitable_at_floor: int
    predictions: list[RowScoreOutput]


def _read_json_artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Report artifact not found: {path.name}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def create_app(
    *,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> FastAPI:
    """Create configured FastAPI app loading the compact uplift bundle and conformal bounds."""
    resolved_models = models_dir or Path(os.getenv("CAUSAL_UPLIFT_MODELS_DIR", "models"))
    resolved_reports = reports_dir or Path(os.getenv("CAUSAL_UPLIFT_REPORTS_DIR", "reports"))

    @asynccontextmanager
    async def _lifespan(application: FastAPI):
        bundle = load_uplift_bundle(resolved_models / "best_uplift_bundle.joblib")
        calibrator = SplitConformalCATE.model_validate_json(
            (resolved_models / "conformal_calibrator.json").read_text(encoding="utf-8")
        )
        application.state.bundle = bundle
        application.state.calibrator = calibrator
        application.state.reports_dir = resolved_reports
        yield

    application = FastAPI(
        title="Causal Uplift & Conformal Decision API",
        version="0.1.0",
        description="Real-time CATE + split-conformal intervals & cached ROI/drift summaries.",
        lifespan=_lifespan,
    )

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        bundle: dict[str, Any] = request.app.state.bundle
        calibrator: SplitConformalCATE = request.app.state.calibrator
        return {
            "status": "ok",
            "model_name": str(bundle.get("model_name", "unknown")),
            "feature_count": len(FEATURE_COLUMNS),
            "alphas": sorted((float(k) for k in calibrator.quantiles.keys()), reverse=True),
        }

    @application.post("/score", response_model=ScoreResponse)
    def score_batch(payload: ScoreRequest, request: Request) -> ScoreResponse:
        bundle: dict[str, Any] = request.app.state.bundle
        calibrator: SplitConformalCATE = request.app.state.calibrator

        x_mat = np.asarray(
            [[getattr(row, col) for col in FEATURE_COLUMNS] for row in payload.rows],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(x_mat)):
            raise HTTPException(status_code=422, detail="Feature inputs must be finite")

        preds = predict_uplift_with_intervals(bundle, calibrator, x_mat)
        lower_arr = preds.lower_90 if payload.alpha == 0.10 else preds.lower_95
        upper_arr = preds.upper_90 if payload.alpha == 0.10 else preds.upper_95

        outputs: list[RowScoreOutput] = []
        n_pos = 0
        n_prof = 0
        for cate_val, lo_val, hi_val in zip(preds.cate, lower_arr, upper_arr, strict=True):
            c_f = float(cate_val)
            lo_f = float(lo_val)
            hi_f = float(hi_val)
            conformal_pos = lo_f > 0.0
            floor_profit = (lo_f * payload.conversion_value - payload.offer_cost) > 0.0
            n_pos += int(conformal_pos)
            n_prof += int(floor_profit)
            outputs.append(
                RowScoreOutput(
                    cate=c_f,
                    lower=lo_f,
                    upper=hi_f,
                    expected_net_value=c_f * payload.conversion_value - payload.offer_cost,
                    conformal_positive=conformal_pos,
                    net_profitable_at_floor=floor_profit,
                )
            )

        return ScoreResponse(
            model_name=str(bundle.get("model_name", "unknown")),
            alpha=float(payload.alpha),
            n_rows=len(outputs),
            n_conformal_positive=n_pos,
            n_profitable_at_floor=n_prof,
            predictions=outputs,
        )

    @application.get("/analytics/summary")
    def analytics_summary(request: Request) -> dict[str, Any]:
        reports_path: Path = request.app.state.reports_dir
        return _read_json_artifact(reports_path / "w2_m2_analytics.json")

    @application.get("/drift/summary")
    def drift_summary(request: Request) -> dict[str, Any]:
        reports_path: Path = request.app.state.reports_dir
        return _read_json_artifact(reports_path / "drift_summary.json")

    return application


app = create_app()
