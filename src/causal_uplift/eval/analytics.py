"""Budget-sweep ROI analytics, conformal cohorts, TreeSHAP drivers, and compact exports."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import shap
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel

from causal_uplift.eval.metrics import ROISummary, simulate_net_roi
from causal_uplift.models.meta_learners import (
    DEFAULT_MODELS_DIR,
    DEFAULT_SPLITS_DIR,
    FEATURE_COLUMNS,
    load_and_predict_with_intervals,
    load_uplift_bundle,
)

DEFAULT_BASELINE_MODEL = Path("models/baseline_propensity.lgb")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_BUDGETS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00)


class BudgetSweepPoint(ROISummary):
    """ROI evaluation at a budget fraction tagged with strategy/model name."""

    model_name: str


class ShapDriver(BaseModel):
    """Global causal uplift attribution summary for one feature."""

    feature: str
    mean_abs_shap: float
    mean_signed_shap: float


class AnalyticsSummary(BaseModel):
    """Complete W2-M2 ROI sweep, conformal targeting, TreeSHAP, and export metadata."""

    test_rows: int
    best_model_name: str
    conversion_value: float
    offer_cost: float
    optimal_uplift_point: BudgetSweepPoint
    optimal_baseline_point: BudgetSweepPoint
    conformal_90_cohort: ROISummary
    conformal_95_cohort: ROISummary
    shap_sample_size: int
    shap_drivers: list[ShapDriver]
    budget_curves_path: str
    scored_sample_path: str
    combined_parquet_bytes: int


def compute_budget_sweep(
    y_true: ArrayLike,
    scores: ArrayLike,
    treatment: ArrayLike,
    *,
    model_name: str,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
) -> list[BudgetSweepPoint]:
    """Evaluate expected incremental profit & ROI across targeting budget fractions."""
    sweep: list[BudgetSweepPoint] = []
    for k in budgets:
        roi = simulate_net_roi(
            y_true,
            scores,
            treatment,
            k=float(k),
            conversion_value=conversion_value,
            offer_cost=offer_cost,
        )
        sweep.append(BudgetSweepPoint(model_name=model_name, **roi.model_dump()))
    return sweep


def evaluate_conformal_cohort(
    y_true: ArrayLike,
    treatment: ArrayLike,
    lower_bound: ArrayLike,
    *,
    threshold: float = 0.0,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
) -> ROISummary:
    """Evaluate realized uplift and net ROI on observations where `lower_bound > threshold`."""
    if offer_cost <= 0.0:
        raise ValueError(f"offer_cost must be > 0, got {offer_cost}")
    y = np.asarray(y_true, dtype=np.float64)
    t = np.asarray(treatment, dtype=np.float64)
    lb = np.asarray(lower_bound, dtype=np.float64)
    if y.ndim != 1 or t.ndim != 1 or lb.ndim != 1 or not (len(y) == len(t) == len(lb)):
        raise ValueError("y_true, treatment, and lower_bound must be 1D arrays of equal length")
    if len(y) == 0:
        raise ValueError("Inputs must be non-empty")

    mask = lb > threshold
    n_total = len(y)
    n_targeted = int(np.sum(mask))
    if n_targeted == 0:
        return ROISummary(
            budget_fraction=0.0,
            n_total=n_total,
            n_targeted=0,
            uplift=0.0,
            incremental_conversions=0.0,
            conversion_value=conversion_value,
            offer_cost=offer_cost,
            total_cost=0.0,
            gross_incremental_value=0.0,
            net_profit=0.0,
            roi_pct=0.0,
        )

    y_sel = y[mask]
    t_sel = t[mask]
    mask_t = t_sel == 1.0
    mask_c = t_sel == 0.0
    total_cost = float(n_targeted * offer_cost)

    if not np.any(mask_t) or not np.any(mask_c):
        return ROISummary(
            budget_fraction=float(n_targeted / n_total),
            n_total=n_total,
            n_targeted=n_targeted,
            uplift=0.0,
            incremental_conversions=0.0,
            conversion_value=conversion_value,
            offer_cost=offer_cost,
            total_cost=total_cost,
            gross_incremental_value=0.0,
            net_profit=-total_cost,
            roi_pct=-100.0,
        )

    uplift = float(np.mean(y_sel[mask_t]) - np.mean(y_sel[mask_c]))
    inc_conv = uplift * n_targeted
    gross_val = inc_conv * conversion_value
    net_profit = gross_val - total_cost
    roi_pct = (net_profit / total_cost) * 100.0
    return ROISummary(
        budget_fraction=float(n_targeted / n_total),
        n_total=n_total,
        n_targeted=n_targeted,
        uplift=uplift,
        incremental_conversions=inc_conv,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
        total_cost=total_cost,
        gross_incremental_value=gross_val,
        net_profit=net_profit,
        roi_pct=roi_pct,
    )


def _positive_class_shap(tree_model: Any, x_mat: NDArray[np.float32]) -> NDArray[np.float64]:
    """Compute 2D SHAP array `(n_rows, n_cols)` for a LightGBM classifier/regressor/booster."""
    explainer_target = getattr(tree_model, "booster_", tree_model)
    explainer = shap.TreeExplainer(explainer_target)
    sv = explainer.shap_values(x_mat)
    if isinstance(sv, list):
        sv_arr = np.asarray(sv[-1], dtype=np.float64)
    else:
        sv_arr = np.asarray(sv, dtype=np.float64)
    if sv_arr.ndim == 3:
        sv_arr = sv_arr[:, :, -1]
    return sv_arr


def _causal_shap_matrix(estimator: Any, x_sub: NDArray[np.float32]) -> NDArray[np.float64]:
    """Extract counterfactual uplift SHAP `phi(X, T=1) - phi(X, T=0)` over the 12 features."""
    n_rows, n_feats = x_sub.shape

    # Custom IPWSLearner wrapping a single LGBMClassifier on [f0..f11, treatment]
    if hasattr(estimator, "estimator_"):
        x1 = np.column_stack([x_sub, np.ones(n_rows, dtype=np.float32)])
        x0 = np.column_stack([x_sub, np.zeros(n_rows, dtype=np.float32)])
        return (
            _positive_class_shap(estimator.estimator_, x1)[:, :n_feats]
            - _positive_class_shap(estimator.estimator_, x0)[:, :n_feats]
        )

    # EconML SLearner (`overall_model` takes [X, T] or [X, one_hot(T)])
    if hasattr(estimator, "overall_model"):
        model = estimator.overall_model
        n_in = int(getattr(model, "n_features_in_", n_feats + 1))
        if n_in == n_feats + 1:
            x1 = np.column_stack([x_sub, np.ones(n_rows, dtype=np.float32)])
            x0 = np.column_stack([x_sub, np.zeros(n_rows, dtype=np.float32)])
        elif n_in == n_feats + 2:
            x1 = np.column_stack(
                [x_sub, np.zeros(n_rows, dtype=np.float32), np.ones(n_rows, dtype=np.float32)]
            )
            x0 = np.column_stack(
                [x_sub, np.ones(n_rows, dtype=np.float32), np.zeros(n_rows, dtype=np.float32)]
            )
        else:
            raise ValueError(f"Unsupported SLearner feature count {n_in} for {n_feats} features")
        return (
            _positive_class_shap(model, x1)[:, :n_feats]
            - _positive_class_shap(model, x0)[:, :n_feats]
        )

    # EconML XLearner directly fits stage-2 CATE regressors
    if hasattr(estimator, "cate_models"):
        mats = [_positive_class_shap(m, x_sub)[:, :n_feats] for m in estimator.cate_models]
        return np.mean(mats, axis=0)

    # EconML TLearner contrasts treated outcome model vs control outcome model
    if hasattr(estimator, "models") and len(estimator.models) == 2:
        return (
            _positive_class_shap(estimator.models[1], x_sub)[:, :n_feats]
            - _positive_class_shap(estimator.models[0], x_sub)[:, :n_feats]
        )

    # EconML DRLearner final stage predicts CATE directly from X
    if hasattr(estimator, "model_final_"):
        return _positive_class_shap(estimator.model_final_, x_sub)[:, :n_feats]

    raise TypeError(f"Unsupported uplift estimator for TreeSHAP: {type(estimator).__name__}")


def compute_uplift_shap_drivers(
    estimator: Any,
    x: NDArray[np.float32],
    *,
    max_samples: int = 10_000,
    seed: int = 42,
) -> list[ShapDriver]:
    """Rank Criteo features `f0..f11` by causal TreeSHAP uplift attribution."""
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(f"Expected 2D array with {len(FEATURE_COLUMNS)} features")

    if len(x_arr) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(x_arr), size=max_samples, replace=False)
        idx.sort()
        x_sub = x_arr[idx]
    else:
        x_sub = x_arr

    causal_sv = _causal_shap_matrix(estimator, x_sub)
    drivers = [
        ShapDriver(
            feature=feat,
            mean_abs_shap=float(np.mean(np.abs(causal_sv[:, j]))),
            mean_signed_shap=float(np.mean(causal_sv[:, j])),
        )
        for j, feat in enumerate(FEATURE_COLUMNS)
    ]
    drivers.sort(key=lambda d: d.mean_abs_shap, reverse=True)
    return drivers


def _stratified_sample_indices(
    t: NDArray[np.int8], y: NDArray[np.int8], n_samples: int, *, seed: int
) -> NDArray[np.int64]:
    n_total = len(y)
    if n_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    strata = (y.astype(np.int8) * 2 + t.astype(np.int8)).astype(np.int8)
    chosen: list[NDArray[np.int64]] = []
    remaining = n_samples
    unique_strata = np.unique(strata)

    for idx_s, s_val in enumerate(unique_strata):
        s_idx = np.flatnonzero(strata == s_val).astype(np.int64)
        if idx_s == len(unique_strata) - 1:
            take = min(len(s_idx), remaining)
        else:
            take = max(1, int(round(n_samples * (len(s_idx) / n_total))))
            take = min(take, len(s_idx), remaining)
        if take > 0:
            picked = rng.choice(s_idx, size=take, replace=False).astype(np.int64)
            chosen.append(picked)
            remaining -= take

    out = np.concatenate(chosen)
    out.sort()
    return out


def run_w2_m2_analytics(
    *,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    baseline_model_path: Path = DEFAULT_BASELINE_MODEL,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
    shap_samples: int = 10_000,
    preview_samples: int = 50_000,
    seed: int = 42,
) -> AnalyticsSummary:
    """Run W2-M2 budget-sweep ROI, conformal targeting, TreeSHAP, and compact Parquet export."""
    cols = list(FEATURE_COLUMNS) + ["treatment", "conversion"]
    df_test = pl.read_parquet(splits_dir / "test.parquet", columns=cols)
    x_test = df_test.select(list(FEATURE_COLUMNS)).to_numpy().astype(np.float32, copy=False)
    t_test = df_test["treatment"].to_numpy().astype(np.int8, copy=False)
    y_test = df_test["conversion"].to_numpy().astype(np.int8, copy=False)

    baseline_booster = lgb.Booster(model_file=str(baseline_model_path))
    baseline_score = np.asarray(baseline_booster.predict(x_test), dtype=np.float64)

    bundle = load_uplift_bundle(models_dir / "best_uplift_bundle.joblib")
    best_model_name = str(bundle["model_name"])
    preds = load_and_predict_with_intervals(models_dir, x_test)

    baseline_sweep = compute_budget_sweep(
        y_test,
        baseline_score,
        t_test,
        model_name="baseline_propensity",
        budgets=budgets,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )
    uplift_sweep = compute_budget_sweep(
        y_test,
        preds.cate,
        t_test,
        model_name=best_model_name,
        budgets=budgets,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )
    conformal_ranked_sweep = compute_budget_sweep(
        y_test,
        preds.lower_90,
        t_test,
        model_name="conformal_90_lower_ranked",
        budgets=budgets,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )

    c90_cohort = evaluate_conformal_cohort(
        y_test,
        t_test,
        preds.lower_90,
        threshold=0.0,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )
    c95_cohort = evaluate_conformal_cohort(
        y_test,
        t_test,
        preds.lower_95,
        threshold=0.0,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )

    actual_shap_n = min(shap_samples, len(x_test))
    shap_drivers = compute_uplift_shap_drivers(
        bundle["estimator"], x_test, max_samples=actual_shap_n, seed=seed
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    curves_path = reports_dir / "budget_curves.parquet"
    sample_path = reports_dir / "test_scored_sample_50k.parquet"
    summary_path = reports_dir / "w2_m2_analytics.json"

    all_curves = baseline_sweep + uplift_sweep + conformal_ranked_sweep
    pl.DataFrame([row.model_dump() for row in all_curves]).write_parquet(
        curves_path, compression="zstd"
    )

    sample_idx = _stratified_sample_indices(t_test, y_test, preview_samples, seed=seed)
    sample_dict: dict[str, Any] = {
        col: x_test[sample_idx, idx_c].astype(np.float32)
        for idx_c, col in enumerate(FEATURE_COLUMNS)
    }
    sample_dict["treatment"] = t_test[sample_idx]
    sample_dict["conversion"] = y_test[sample_idx]
    sample_dict["baseline_score"] = baseline_score[sample_idx].astype(np.float32)
    sample_dict["cate"] = preds.cate[sample_idx].astype(np.float32)
    sample_dict["lower_90"] = preds.lower_90[sample_idx].astype(np.float32)
    sample_dict["upper_90"] = preds.upper_90[sample_idx].astype(np.float32)
    sample_dict["lower_95"] = preds.lower_95[sample_idx].astype(np.float32)
    sample_dict["upper_95"] = preds.upper_95[sample_idx].astype(np.float32)
    pl.DataFrame(sample_dict).write_parquet(sample_path, compression="zstd")

    combined_bytes = int(curves_path.stat().st_size + sample_path.stat().st_size)
    opt_uplift = max(uplift_sweep, key=lambda r: r.net_profit)
    opt_baseline = max(baseline_sweep, key=lambda r: r.net_profit)

    summary = AnalyticsSummary(
        test_rows=len(y_test),
        best_model_name=best_model_name,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
        optimal_uplift_point=opt_uplift,
        optimal_baseline_point=opt_baseline,
        conformal_90_cohort=c90_cohort,
        conformal_95_cohort=c95_cohort,
        shap_sample_size=actual_shap_n,
        shap_drivers=shap_drivers,
        budget_curves_path=str(curves_path),
        scored_sample_path=str(sample_path),
        combined_parquet_bytes=combined_bytes,
    )
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for W2-M2 analytics export."""
    parser = argparse.ArgumentParser(description="Compute ROI sweeps, conformal cohorts & TreeSHAP")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--baseline-model", type=Path, default=DEFAULT_BASELINE_MODEL)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--shap-samples", type=int, default=10_000)
    parser.add_argument("--preview-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run W2-M2 analytics export and print JSON summary."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    summary = run_w2_m2_analytics(
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        baseline_model_path=args.baseline_model,
        reports_dir=args.reports_dir,
        shap_samples=args.shap_samples,
        preview_samples=args.preview_samples,
        seed=args.seed,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
