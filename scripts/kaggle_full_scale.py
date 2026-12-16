"""Reproducible full 8.39M-train Criteo scaling script designed for Kaggle 30 GB CPU RAM."""

import argparse
import gc
import time
from collections.abc import Sequence
from pathlib import Path

import joblib
from pydantic import BaseModel

from causal_uplift.eval.metrics import auuc_score, qini_auc_score, simulate_net_roi, uplift_at_k
from causal_uplift.models.conformal import (
    ConformalCoverageReport,
    SplitConformalCATE,
    compute_aipw_pseudo_outcomes,
    estimate_heteroskedastic_scale,
)
from causal_uplift.models.meta_learners import (
    FEATURE_COLUMNS,
    _build_learner,
    _fit_nuisance_models,
    _load_arrays,
    _predict_cate,
    _predict_nuisances,
    split_val_for_tuning_and_calibration,
)


class FullScaleLearnerResult(BaseModel):
    """Held-out 2.80M test evaluation for a full-train causal model."""

    model_name: str
    qini_coef: float
    auuc: float
    uplift_at_10: float
    uplift_at_30: float
    net_profit_at_30: float
    fit_seconds: float


class KaggleFullScaleReport(BaseModel):
    """Full 13.98M-dataset scaling summary across train (8.39M), val (2.80M), and test (2.80M)."""

    train_rows: int
    val_rows: int
    test_rows: int
    best_model_name: str
    results: list[FullScaleLearnerResult]
    conformal_90: ConformalCoverageReport
    conformal_95: ConformalCoverageReport
    bundle_path: str


def run_full_scale_validation(
    *,
    splits_dir: Path,
    output_dir: Path,
    n_estimators: int = 250,
    min_child_samples: int = 500,
    seed: int = 42,
) -> KaggleFullScaleReport:
    """Train S/IPW-S learners on full train.parquet and calibrate split-conformal bounds."""
    x_train, t_train, y_train = _load_arrays(splits_dir / "train.parquet")
    n_train_rows = len(y_train)
    x_val, t_val, y_val = _load_arrays(splits_dir / "val.parquet")
    n_val_rows = len(y_val)
    _, cal_idx = split_val_for_tuning_and_calibration(len(y_val), seed=seed)
    x_cal, t_cal, y_cal = x_val[cal_idx], t_val[cal_idx], y_val[cal_idx]
    del x_val, t_val, y_val
    gc.collect()

    x_test, t_test, y_test = _load_arrays(splits_dir / "test.parquet")

    params = {
        "n_estimators": n_estimators,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": min_child_samples,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
    }

    trained: dict[str, tuple[object, FullScaleLearnerResult]] = {}
    for arch in ("s_learner", "ipw_s_learner"):
        t0 = time.perf_counter()
        est = _build_learner(arch, params, seed=seed)
        est.fit(y_train, t_train, X=x_train)
        fit_sec = round(time.perf_counter() - t0, 3)

        scores = _predict_cate(est, x_test)
        roi30 = simulate_net_roi(y_test, scores, t_test, k=0.30)
        res = FullScaleLearnerResult(
            model_name=arch,
            qini_coef=qini_auc_score(y_test, scores, t_test),
            auuc=auuc_score(y_test, scores, t_test),
            uplift_at_10=uplift_at_k(y_test, scores, t_test, k=0.10),
            uplift_at_30=uplift_at_k(y_test, scores, t_test, k=0.30),
            net_profit_at_30=roi30.net_profit,
            fit_seconds=fit_sec,
        )
        trained[arch] = (est, res)

    best_arch = max(trained, key=lambda k: trained[k][1].qini_coef)
    best_est = trained[best_arch][0]

    nuisance = _fit_nuisance_models(
        x_train, t_train, y_train, n_estimators=min(n_estimators, 120), seed=seed
    )
    del x_train, t_train, y_train
    gc.collect()

    mu0_cal, mu1_cal, e_cal = _predict_nuisances(nuisance, x_cal)
    psi_cal = compute_aipw_pseudo_outcomes(y_cal, t_cal, mu0_cal, mu1_cal, e_cal)
    sigma_cal = estimate_heteroskedastic_scale(mu0_cal, mu1_cal, e_cal)
    cate_cal = _predict_cate(best_est, x_cal)
    calibrator = SplitConformalCATE.fit_calibration(
        cate_cal=cate_cal, psi_cal=psi_cal, sigma_cal=sigma_cal, alphas=(0.10, 0.05)
    )

    mu0_test, mu1_test, e_test = _predict_nuisances(nuisance, x_test)
    psi_test = compute_aipw_pseudo_outcomes(y_test, t_test, mu0_test, mu1_test, e_test)
    sigma_test = estimate_heteroskedastic_scale(mu0_test, mu1_test, e_test)
    cate_test = _predict_cate(best_est, x_test)
    cov90 = calibrator.evaluate_coverage(cate_test, sigma_test, psi_test, alpha=0.10)
    cov95 = calibrator.evaluate_coverage(cate_test, sigma_test, psi_test, alpha=0.05)

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / "kaggle_full_bundle.joblib"
    joblib.dump(
        {
            "model_name": best_arch,
            "feature_columns": list(FEATURE_COLUMNS),
            "estimator": best_est,
            "nuisance": nuisance,
        },
        bundle_path,
        compress=3,
    )

    report = KaggleFullScaleReport(
        train_rows=n_train_rows,
        val_rows=n_val_rows,
        test_rows=len(y_test),
        best_model_name=best_arch,
        results=[trained[k][1] for k in ("s_learner", "ipw_s_learner")],
        conformal_90=cov90,
        conformal_95=cov95,
        bundle_path=str(bundle_path),
    )
    (output_dir / "kaggle_full_scale.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for full-scale Kaggle Criteo validation."""
    parser = argparse.ArgumentParser(description="Full 8.39M-train Criteo Kaggle validation")
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("/kaggle/input/criteo-uplift-splits"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--n-estimators", type=int, default=250)
    parser.add_argument("--min-child-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute full-scale validation and print JSON summary."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = run_full_scale_validation(
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        min_child_samples=args.min_child_samples,
        seed=args.seed,
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
