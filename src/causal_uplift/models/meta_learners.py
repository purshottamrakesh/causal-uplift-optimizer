"""Causal meta-learners (EconML + LightGBM), Optuna Qini tuning, and split-conformal CATE."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import polars as pl
from econml.dr import DRLearner
from econml.metalearners import SLearner, TLearner, XLearner
from numpy.typing import NDArray
from pydantic import BaseModel
from sklearn.base import BaseEstimator, RegressorMixin

from causal_uplift.eval.metrics import (
    ROISummary,
    UpliftDecile,
    auuc_score,
    compute_uplift_deciles,
    qini_auc_score,
    simulate_net_roi,
    uplift_at_k,
)
from causal_uplift.models.baseline import (
    DEFAULT_REPORT_PATH as DEFAULT_BASELINE_REPORT,
)
from causal_uplift.models.baseline import (
    DEFAULT_SPLITS_DIR,
    FEATURE_COLUMNS,
    BaselineReport,
)
from causal_uplift.models.conformal import (
    ConformalCoverageReport,
    SplitConformalCATE,
    compute_aipw_pseudo_outcomes,
    estimate_heteroskedastic_scale,
)

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_COMPARISON_REPORT = Path("reports/w2_m1_comparison.json")


class BinaryProbaLGBM(BaseEstimator, RegressorMixin):
    """Scikit-learn RegressorMixin wrapper over LGBMClassifier returning P(y=1 | X)."""

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_child_samples: int = 100,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: np.ndarray) -> BinaryProbaLGBM:
        """Fit binary LightGBM classifier on 1D targets."""
        self.estimator_ = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self.estimator_.fit(X, np.asarray(y).ravel().astype(np.int8))
        return self

    def predict(self, X: np.ndarray) -> NDArray[np.float64]:
        """Return continuous positive-class probabilities."""
        return np.asarray(self.estimator_.predict_proba(X)[:, 1], dtype=np.float64)


class IPWSLearner:
    """Inverse-propensity-balanced LightGBM S-Learner equalizing treated/control split weight."""

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.03,
        num_leaves: int = 15,
        min_child_samples: int = 500,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 10.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.estimator_ = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )

    def fit(self, Y: np.ndarray, T: np.ndarray, *, X: np.ndarray) -> IPWSLearner:
        """Fit single LightGBM model with 50/50 inverse-propensity arm balancing weights."""
        t_arr = np.asarray(T).ravel().astype(np.int8)
        y_arr = np.asarray(Y).ravel().astype(np.int8)
        p_trt = float(np.clip(np.mean(t_arr), 0.01, 0.99))
        weights = np.where(t_arr == 1, 0.5 / p_trt, 0.5 / (1.0 - p_trt))
        x_aug = np.column_stack([X, t_arr.astype(np.float32)])
        self.estimator_.fit(x_aug, y_arr, sample_weight=weights)
        return self

    def effect(self, X: np.ndarray) -> NDArray[np.float64]:
        """Predict CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0)."""
        n = len(X)
        x1 = np.column_stack([X, np.ones(n, dtype=np.float32)])
        x0 = np.column_stack([X, np.zeros(n, dtype=np.float32)])
        p1 = self.estimator_.predict_proba(x1)[:, 1]
        p0 = self.estimator_.predict_proba(x0)[:, 1]
        return np.asarray(p1 - p0, dtype=np.float64)


class LearnerMetrics(BaseModel):
    """Held-out test evaluation metrics for one causal uplift estimator."""

    model_name: str
    params: dict[str, Any]
    qini_coef: float
    auuc: float
    uplift_at_10: float
    uplift_at_20: float
    uplift_at_30: float
    roi_at_30: ROISummary
    fit_seconds: float
    deciles: list[UpliftDecile]


class MetaLearnerComparisonReport(BaseModel):
    """Side-by-side comparison of baseline vs. S/T/X/DR/Tuned learners and conformal bounds."""

    train_source: str
    train_rows: int
    val_tune_rows: int
    val_cal_rows: int
    test_rows: int
    seed: int
    baseline_model_name: str
    baseline_qini_coef: float
    baseline_auuc: float
    baseline_uplift_at_30: float
    baseline_net_profit_at_30: float
    models: list[LearnerMetrics]
    best_model_name: str
    tuned_best_model: LearnerMetrics
    qini_gain_over_baseline: float
    net_profit_gain_over_baseline: float
    bundle_size_mb: float
    conformal_90: ConformalCoverageReport
    conformal_95: ConformalCoverageReport


@dataclass
class UpliftIntervalPrediction:
    """Point CATE estimates with 90% and 95% split-conformal bounds."""

    cate: NDArray[np.float64]
    lower_90: NDArray[np.float64]
    upper_90: NDArray[np.float64]
    lower_95: NDArray[np.float64]
    upper_95: NDArray[np.float64]


def split_val_for_tuning_and_calibration(
    n_rows: int, *, seed: int = 42
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Deterministically split validation indices 50/50 into Optuna tuning and conformal cal."""
    if n_rows < 2:
        raise ValueError(f"Need at least 2 validation rows to split, got {n_rows}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_rows).astype(np.int64)
    mid = n_rows // 2
    return perm[:mid], perm[mid:]


def _load_arrays(
    parquet_path: Path,
) -> tuple[NDArray[np.float32], NDArray[np.int8], NDArray[np.int8]]:
    cols = list(FEATURE_COLUMNS) + ["treatment", "conversion"]
    df = pl.read_parquet(parquet_path, columns=cols)
    x = df.select(list(FEATURE_COLUMNS)).to_numpy().astype(np.float32, copy=False)
    t = df["treatment"].to_numpy().astype(np.int8, copy=False)
    y = df["conversion"].to_numpy().astype(np.int8, copy=False)
    return x, t, y


def _build_learner(name: str, params: dict[str, Any], *, seed: int) -> Any:
    min_child = int(params.get("min_child_samples", 100))
    n_est = int(params.get("n_estimators", 150))
    lr = float(params.get("learning_rate", 0.05))
    leaves = int(params.get("num_leaves", 63))
    subsample = float(params.get("subsample", 0.8))
    colsample = float(params.get("colsample_bytree", 0.8))
    reg_lambda = float(params.get("reg_lambda", 1.0))

    def _outcome_clf(seed_offset: int = 0) -> BinaryProbaLGBM:
        return BinaryProbaLGBM(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=min_child,
            subsample=subsample,
            colsample_bytree=colsample,
            reg_lambda=reg_lambda,
            random_state=seed + seed_offset,
            n_jobs=-1,
        )

    def _propensity_clf() -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=min(n_est, 100),
            learning_rate=lr,
            num_leaves=min(leaves, 31),
            min_child_samples=min_child,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample,
            random_state=seed + 10,
            n_jobs=-1,
            verbose=-1,
        )

    def _cate_reg(seed_offset: int = 20) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=min_child,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample,
            reg_lambda=reg_lambda,
            random_state=seed + seed_offset,
            n_jobs=-1,
            verbose=-1,
        )

    if name == "s_learner":
        return SLearner(overall_model=_outcome_clf())
    if name == "ipw_s_learner":
        return IPWSLearner(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=min_child,
            subsample=subsample,
            colsample_bytree=colsample,
            reg_lambda=reg_lambda,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "t_learner":
        return TLearner(models=[_outcome_clf(1), _outcome_clf(2)])
    if name == "x_learner":
        return XLearner(
            models=[_outcome_clf(1), _outcome_clf(2)],
            propensity_model=_propensity_clf(),
            cate_models=[_cate_reg(21), _cate_reg(22)],
        )
    if name == "dr_learner":
        return DRLearner(
            model_propensity=_propensity_clf(),
            model_regression=_propensity_clf(),
            model_final=_cate_reg(30),
            discrete_outcome=True,
            cv=2,
            random_state=seed,
        )
    raise ValueError(f"Unknown learner name: {name}")


def _predict_cate(estimator: Any, x: NDArray[np.float32]) -> NDArray[np.float64]:
    return np.asarray(estimator.effect(x), dtype=np.float64).ravel()


def _evaluate_learner(
    name: str,
    params: dict[str, Any],
    scores: NDArray[np.float64],
    y_test: NDArray[np.int8],
    t_test: NDArray[np.int8],
    *,
    fit_seconds: float,
    conversion_value: float,
    offer_cost: float,
) -> LearnerMetrics:
    return LearnerMetrics(
        model_name=name,
        params=params,
        qini_coef=qini_auc_score(y_test, scores, t_test),
        auuc=auuc_score(y_test, scores, t_test),
        uplift_at_10=uplift_at_k(y_test, scores, t_test, k=0.10),
        uplift_at_20=uplift_at_k(y_test, scores, t_test, k=0.20),
        uplift_at_30=uplift_at_k(y_test, scores, t_test, k=0.30),
        roi_at_30=simulate_net_roi(
            y_test,
            scores,
            t_test,
            k=0.30,
            conversion_value=conversion_value,
            offer_cost=offer_cost,
        ),
        fit_seconds=fit_seconds,
        deciles=compute_uplift_deciles(y_test, scores, t_test, n_bins=10),
    )


def _fit_nuisance_models(
    x_train: NDArray[np.float32],
    t_train: NDArray[np.int8],
    y_train: NDArray[np.int8],
    *,
    n_estimators: int,
    seed: int,
) -> dict[str, lgb.LGBMClassifier]:
    ctrl_mask = t_train == 0
    trt_mask = t_train == 1

    def _clf(s: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=s,
            n_jobs=-1,
            verbose=-1,
        )

    mu0 = _clf(seed + 101).fit(x_train[ctrl_mask], y_train[ctrl_mask])
    mu1 = _clf(seed + 102).fit(x_train[trt_mask], y_train[trt_mask])
    prop = _clf(seed + 103).fit(x_train, t_train)
    return {"mu0": mu0, "mu1": mu1, "propensity": prop}


def _predict_nuisances(
    nuisance: dict[str, lgb.LGBMClassifier], x: NDArray[np.float32]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    mu0 = np.asarray(nuisance["mu0"].predict_proba(x)[:, 1], dtype=np.float64)
    mu1 = np.asarray(nuisance["mu1"].predict_proba(x)[:, 1], dtype=np.float64)
    e_hat = np.asarray(nuisance["propensity"].predict_proba(x)[:, 1], dtype=np.float64)
    return mu0, mu1, e_hat


def train_benchmark_suite(
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    comparison_report_path: Path = DEFAULT_COMPARISON_REPORT,
    baseline_report_path: Path = DEFAULT_BASELINE_REPORT,
    *,
    n_estimators: int = 200,
    learning_rate: float = 0.03,
    num_leaves: int = 15,
    min_child_samples: int = 500,
    reg_lambda: float = 10.0,
    optuna_trials: int = 8,
    optuna_train_cap: int = 3_000_000,
    seed: int = 42,
    use_full_train: bool = False,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
) -> MetaLearnerComparisonReport:
    """Train S/T/X/DR learners, Optuna-tune best architecture, and calibrate conformal bounds."""
    baseline = BaselineReport.model_validate_json(
        baseline_report_path.read_text(encoding="utf-8")
    )

    train_file = splits_dir / ("train.parquet" if use_full_train else "train_3m.parquet")
    x_train, t_train, y_train = _load_arrays(train_file)
    x_val, t_val, y_val = _load_arrays(splits_dir / "val.parquet")
    tune_idx, cal_idx = split_val_for_tuning_and_calibration(len(y_val), seed=seed)

    x_val_tune, t_val_tune, y_val_tune = x_val[tune_idx], t_val[tune_idx], y_val[tune_idx]
    x_val_cal, t_val_cal, y_val_cal = x_val[cal_idx], t_val[cal_idx], y_val[cal_idx]
    del x_val, t_val, y_val
    gc.collect()

    x_test, t_test, y_test = _load_arrays(splits_dir / "test.parquet")

    base_params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": reg_lambda,
    }

    learner_names = ("s_learner", "ipw_s_learner", "t_learner", "x_learner", "dr_learner")
    results: list[LearnerMetrics] = []
    val_tune_scores: dict[str, float] = {}

    for name in learner_names:
        t0 = time.perf_counter()
        est = _build_learner(name, base_params, seed=seed)
        est.fit(y_train, t_train, X=x_train)
        fit_sec = round(time.perf_counter() - t0, 3)

        val_tune_scores[name] = qini_auc_score(
            y_val_tune, _predict_cate(est, x_val_tune), t_val_tune
        )
        test_scores = _predict_cate(est, x_test)
        results.append(
            _evaluate_learner(
                name=name,
                params=base_params,
                scores=test_scores,
                y_test=y_test,
                t_test=t_test,
                fit_seconds=fit_sec,
                conversion_value=conversion_value,
                offer_cost=offer_cost,
            )
        )
        del est, test_scores
        gc.collect()

    # Select winning architecture strictly on val_tune (never test!)
    best_arch = max(val_tune_scores, key=lambda k: val_tune_scores[k])

    # Optuna tuning on deterministic sub-slice for speed within 16 GB RAM, then refit on full train
    if len(y_train) > optuna_train_cap:
        rng = np.random.default_rng(seed + 500)
        sub_idx = rng.choice(len(y_train), size=optuna_train_cap, replace=False)
        x_opt, t_opt, y_opt = x_train[sub_idx], t_train[sub_idx], y_train[sub_idx]
    else:
        x_opt, t_opt, y_opt = x_train, t_train, y_train

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.enqueue_trial(
        {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "reg_lambda": reg_lambda,
            "colsample_bytree": 0.8,
        }
    )

    min_child_lo = max(10, min(200, min_child_samples // 2))
    min_child_hi = max(min_child_lo + 10, min(2000, len(y_opt) // 25))

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", max(30, int(n_estimators * 0.6)), max(60, int(n_estimators * 1.75))
            ),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 35),
            "min_child_samples": trial.suggest_int("min_child_samples", min_child_lo, min_child_hi),
            "subsample": 0.8,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
        }
        est = _build_learner(best_arch, params, seed=seed)
        est.fit(y_opt, t_opt, X=x_opt)
        score = qini_auc_score(y_val_tune, _predict_cate(est, x_val_tune), t_val_tune)
        del est
        gc.collect()
        return score

    study.optimize(_objective, n_trials=optuna_trials)
    tuned_params = {**base_params, **study.best_trial.params}

    t0 = time.perf_counter()
    tuned_est = _build_learner(best_arch, tuned_params, seed=seed)
    tuned_est.fit(y_train, t_train, X=x_train)
    tuned_fit_sec = round(time.perf_counter() - t0, 3)

    cate_test = _predict_cate(tuned_est, x_test)
    tuned_metrics = _evaluate_learner(
        name=f"tuned_{best_arch}",
        params=tuned_params,
        scores=cate_test,
        y_test=y_test,
        t_test=t_test,
        fit_seconds=tuned_fit_sec,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )

    # Fit nuisance bundle & calibrate heteroskedastic split-conformal bounds on held-out val_cal
    nuisance = _fit_nuisance_models(
        x_train, t_train, y_train, n_estimators=min(n_estimators, 120), seed=seed
    )
    mu0_cal, mu1_cal, e_cal = _predict_nuisances(nuisance, x_val_cal)
    psi_cal = compute_aipw_pseudo_outcomes(y_val_cal, t_val_cal, mu0_cal, mu1_cal, e_cal)
    sigma_cal = estimate_heteroskedastic_scale(mu0_cal, mu1_cal, e_cal)
    cate_cal = _predict_cate(tuned_est, x_val_cal)
    calibrator = SplitConformalCATE.fit_calibration(
        cate_cal=cate_cal,
        psi_cal=psi_cal,
        sigma_cal=sigma_cal,
        alphas=(0.10, 0.05),
    )

    mu0_test, mu1_test, e_test = _predict_nuisances(nuisance, x_test)
    psi_test = compute_aipw_pseudo_outcomes(y_test, t_test, mu0_test, mu1_test, e_test)
    sigma_test = estimate_heteroskedastic_scale(mu0_test, mu1_test, e_test)
    cov90 = calibrator.evaluate_coverage(cate_test, sigma_test, psi_test, alpha=0.10)
    cov95 = calibrator.evaluate_coverage(cate_test, sigma_test, psi_test, alpha=0.05)

    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / "best_uplift_bundle.joblib"
    cal_path = models_dir / "conformal_calibrator.json"
    joblib.dump(
        {
            "model_name": tuned_metrics.model_name,
            "feature_columns": list(FEATURE_COLUMNS),
            "estimator": tuned_est,
            "nuisance": nuisance,
        },
        bundle_path,
        compress=3,
    )
    cal_path.write_text(calibrator.model_dump_json(indent=2) + "\n", encoding="utf-8")
    bundle_size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 4)

    report = MetaLearnerComparisonReport(
        train_source=str(train_file),
        train_rows=len(y_train),
        val_tune_rows=len(y_val_tune),
        val_cal_rows=len(y_val_cal),
        test_rows=len(y_test),
        seed=seed,
        baseline_model_name=baseline.model_name,
        baseline_qini_coef=baseline.qini_coef,
        baseline_auuc=baseline.auuc,
        baseline_uplift_at_30=baseline.uplift_at_30,
        baseline_net_profit_at_30=baseline.roi_at_30.net_profit,
        models=results,
        best_model_name=best_arch,
        tuned_best_model=tuned_metrics,
        qini_gain_over_baseline=tuned_metrics.qini_coef - baseline.qini_coef,
        net_profit_gain_over_baseline=(
            tuned_metrics.roi_at_30.net_profit - baseline.roi_at_30.net_profit
        ),
        bundle_size_mb=bundle_size_mb,
        conformal_90=cov90,
        conformal_95=cov95,
    )
    comparison_report_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def load_uplift_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load serialized uplift bundle while tolerating `__main__`-pickled custom classes."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        if not hasattr(main_mod, "IPWSLearner"):
            setattr(main_mod, "IPWSLearner", IPWSLearner)
        if not hasattr(main_mod, "BinaryProbaLGBM"):
            setattr(main_mod, "BinaryProbaLGBM", BinaryProbaLGBM)
    bundle: dict[str, Any] = joblib.load(bundle_path)
    return bundle


def load_and_predict_with_intervals(
    models_dir: Path, x: NDArray[np.float32]
) -> UpliftIntervalPrediction:
    """Load saved uplift bundle and conformal calibrator to score CATE + 90%/95% intervals."""
    bundle = load_uplift_bundle(models_dir / "best_uplift_bundle.joblib")
    calibrator = SplitConformalCATE.model_validate_json(
        (models_dir / "conformal_calibrator.json").read_text(encoding="utf-8")
    )
    x_f32 = np.asarray(x, dtype=np.float32)
    cate = _predict_cate(bundle["estimator"], x_f32)
    mu0, mu1, e_hat = _predict_nuisances(bundle["nuisance"], x_f32)
    sigma = estimate_heteroskedastic_scale(mu0, mu1, e_hat)
    lo90, hi90 = calibrator.predict_intervals(cate, sigma, alpha=0.10)
    lo95, hi95 = calibrator.predict_intervals(cate, sigma, alpha=0.05)
    return UpliftIntervalPrediction(
        cate=cate, lower_90=lo90, upper_90=hi90, lower_95=lo95, upper_95=hi95
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for causal meta-learner benchmark and conformal calibration."""
    parser = argparse.ArgumentParser(
        description="Train & benchmark S/T/X/DR LightGBM meta-learners"
    )
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--comparison-report", type=Path, default=DEFAULT_COMPARISON_REPORT)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--min-child-samples", type=int, default=500)
    parser.add_argument("--optuna-trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run full meta-learner comparison suite and emit JSON report."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = train_benchmark_suite(
        splits_dir=args.splits_dir,
        models_dir=args.models_dir,
        comparison_report_path=args.comparison_report,
        baseline_report_path=args.baseline_report,
        n_estimators=args.n_estimators,
        min_child_samples=args.min_child_samples,
        optuna_trials=args.optuna_trials,
        seed=args.seed,
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
