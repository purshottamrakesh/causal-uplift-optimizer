"""Data loading, cohort ROI simulation, and FastAPI/local scoring helpers for Streamlit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import polars as pl
from pydantic import BaseModel

from causal_uplift.models.conformal import SplitConformalCATE
from causal_uplift.models.inference import (
    FEATURE_COLUMNS,
    load_uplift_bundle,
    predict_uplift_with_intervals,
)


@dataclass
class DashboardArtifacts:
    """Precomputed lightweight Parquet and JSON artifacts backing the simulator UI."""

    scored_sample: pl.DataFrame
    budget_curves: pl.DataFrame
    analytics: dict[str, Any]
    drift: dict[str, Any]


class SimulatedCohortKPI(BaseModel):
    """Scaled cohort KPI metrics under a budget fraction and conformal confidence filter."""

    n_sample_selected: int
    n_targeted_scaled: int
    budget_fraction_selected: float
    uplift: float
    incremental_conversions: float
    total_cost: float
    gross_value: float
    net_profit: float
    roi_pct: float


def load_design_tokens(path: Path = Path("design_tokens.json")) -> dict[str, Any]:
    """Load extracted Visual DNA design tokens JSON."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_dashboard_artifacts(reports_dir: Path = Path("reports")) -> DashboardArtifacts:
    """Load precomputed <5 MB lookup Parquets and W2-M2 analytics/drift JSONs."""
    return DashboardArtifacts(
        scored_sample=pl.read_parquet(reports_dir / "test_scored_sample_50k.parquet"),
        budget_curves=pl.read_parquet(reports_dir / "budget_curves.parquet"),
        analytics=json.loads((reports_dir / "w2_m2_analytics.json").read_text(encoding="utf-8")),
        drift=json.loads((reports_dir / "drift_summary.json").read_text(encoding="utf-8")),
    )


def simulate_budget_economics(
    scored_sample: pl.DataFrame,
    *,
    budget_fraction: float,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
    confidence_filter: Literal["none", "lower_90", "lower_95"] = "none",
    population_scale: int = 2_795_916,
) -> SimulatedCohortKPI:
    """Simulate cohort uplift and net profit across the 50k stratified sample scaled to holdout."""
    n_sample = scored_sample.height
    if n_sample == 0:
        raise ValueError("scored_sample cannot be empty")

    target_cap = max(1, int(round(n_sample * float(budget_fraction))))
    df = scored_sample
    if confidence_filter == "lower_90":
        df = df.filter(pl.col("lower_90") > 0.0)
    elif confidence_filter == "lower_95":
        df = df.filter(pl.col("lower_95") > 0.0)

    if df.height == 0:
        return SimulatedCohortKPI(
            n_sample_selected=0,
            n_targeted_scaled=0,
            budget_fraction_selected=0.0,
            uplift=0.0,
            incremental_conversions=0.0,
            total_cost=0.0,
            gross_value=0.0,
            net_profit=0.0,
            roi_pct=0.0,
        )

    selected = df.sort("cate", descending=True).head(min(target_cap, df.height))
    t = selected["treatment"].to_numpy()
    y = selected["conversion"].to_numpy()
    mask_t = t == 1
    mask_c = t == 0

    n_selected = selected.height
    frac_selected = float(n_selected / n_sample)
    n_scaled = max(1, int(round(population_scale * frac_selected)))
    total_cost = float(n_scaled * offer_cost)

    if not np.any(mask_t) or not np.any(mask_c):
        return SimulatedCohortKPI(
            n_sample_selected=n_selected,
            n_targeted_scaled=n_scaled,
            budget_fraction_selected=frac_selected,
            uplift=0.0,
            incremental_conversions=0.0,
            total_cost=total_cost,
            gross_value=0.0,
            net_profit=-total_cost,
            roi_pct=-100.0 if total_cost > 0 else 0.0,
        )

    uplift = float(np.mean(y[mask_t]) - np.mean(y[mask_c]))
    inc_conv = uplift * n_scaled
    gross_val = inc_conv * conversion_value
    net_profit = gross_val - total_cost
    roi_pct = (net_profit / total_cost) * 100.0 if total_cost > 0 else 0.0

    return SimulatedCohortKPI(
        n_sample_selected=n_selected,
        n_targeted_scaled=n_scaled,
        budget_fraction_selected=frac_selected,
        uplift=uplift,
        incremental_conversions=inc_conv,
        total_cost=total_cost,
        gross_value=gross_val,
        net_profit=net_profit,
        roi_pct=roi_pct,
    )


def evaluate_holdout_kpi(
    artifacts: DashboardArtifacts,
    *,
    budget_fraction: float,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
    confidence_filter: Literal["none", "lower_90", "lower_95"] = "none",
) -> SimulatedCohortKPI:
    """Compute full 2.80M holdout KPIs from curve/conformal reports or 50k sample fallback."""
    analytics = artifacts.analytics
    n_total = int(analytics["test_rows"])

    if confidence_filter in ("lower_90", "lower_95"):
        key = "conformal_90_cohort" if confidence_filter == "lower_90" else "conformal_95_cohort"
        cohort = analytics.get(key)
        if cohort and (budget_fraction * n_total) >= cohort["n_targeted"]:
            n_targeted = int(cohort["n_targeted"])
            uplift = float(cohort["uplift"])
            inc_conv = uplift * n_targeted
            total_cost = float(n_targeted * offer_cost)
            gross_val = inc_conv * conversion_value
            net_profit = gross_val - total_cost
            roi_pct = (net_profit / total_cost) * 100.0 if total_cost > 0 else 0.0
            sample_n = int(round(artifacts.scored_sample.height * (n_targeted / n_total)))
            return SimulatedCohortKPI(
                n_sample_selected=sample_n,
                n_targeted_scaled=n_targeted,
                budget_fraction_selected=float(n_targeted / n_total),
                uplift=uplift,
                incremental_conversions=inc_conv,
                total_cost=total_cost,
                gross_value=gross_val,
                net_profit=net_profit,
                roi_pct=roi_pct,
            )

    if confidence_filter == "none":
        best_name = str(analytics["best_model_name"])
        curve = artifacts.budget_curves.filter(pl.col("model_name") == best_name).sort(
            "budget_fraction"
        )
        if curve.height > 0:
            fracs = curve["budget_fraction"].to_numpy()
            uplifts = curve["uplift"].to_numpy()
            uplift = float(np.interp(float(budget_fraction), fracs, uplifts))
            n_targeted = max(1, int(round(n_total * float(budget_fraction))))
            inc_conv = uplift * n_targeted
            total_cost = float(n_targeted * offer_cost)
            gross_val = inc_conv * conversion_value
            net_profit = gross_val - total_cost
            roi_pct = (net_profit / total_cost) * 100.0 if total_cost > 0 else 0.0
            sample_n = int(round(artifacts.scored_sample.height * float(budget_fraction)))
            return SimulatedCohortKPI(
                n_sample_selected=sample_n,
                n_targeted_scaled=n_targeted,
                budget_fraction_selected=float(budget_fraction),
                uplift=uplift,
                incremental_conversions=inc_conv,
                total_cost=total_cost,
                gross_value=gross_val,
                net_profit=net_profit,
                roi_pct=roi_pct,
            )

    return simulate_budget_economics(
        artifacts.scored_sample,
        budget_fraction=budget_fraction,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
        confidence_filter=confidence_filter,
        population_scale=n_total,
    )


def score_single_customer(
    features: dict[str, float],
    *,
    alpha: Literal[0.10, 0.05] = 0.10,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
    models_dir: Path = Path("models"),
    api_url: str | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Score one feature vector via FastAPI `/score` if live, else fall back to local bundle."""
    row_payload = {col: float(features[col]) for col in FEATURE_COLUMNS}
    if api_url:
        try:
            resp = httpx.post(
                f"{api_url.rstrip('/')}/score",
                json={
                    "rows": [row_payload],
                    "alpha": alpha,
                    "conversion_value": conversion_value,
                    "offer_cost": offer_cost,
                },
                timeout=timeout_sec,
            )
            if resp.status_code == 200:
                body = resp.json()
                return {
                    "source": "fastapi",
                    "model_name": body["model_name"],
                    "prediction": body["predictions"][0],
                }
        except httpx.HTTPError:
            pass

    bundle = load_uplift_bundle(models_dir / "best_uplift_bundle.joblib")
    calibrator = SplitConformalCATE.model_validate_json(
        (models_dir / "conformal_calibrator.json").read_text(encoding="utf-8")
    )
    x_vec = np.asarray([[row_payload[col] for col in FEATURE_COLUMNS]], dtype=np.float32)
    preds = predict_uplift_with_intervals(bundle, calibrator, x_vec)
    lo = float(preds.lower_90[0] if alpha == 0.10 else preds.lower_95[0])
    hi = float(preds.upper_90[0] if alpha == 0.10 else preds.upper_95[0])
    cate = float(preds.cate[0])
    return {
        "source": "local_bundle",
        "model_name": str(bundle.get("model_name", "unknown")),
        "prediction": {
            "cate": cate,
            "lower": lo,
            "upper": hi,
            "expected_net_value": cate * conversion_value - offer_cost,
            "conformal_positive": bool(lo > 0.0),
            "net_profitable_at_floor": bool((lo * conversion_value - offer_cost) > 0.0),
        },
    }
