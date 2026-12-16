"""Lightweight causal inference helpers (no Optuna, EconML, SHAP, Evidently, or Polars)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from causal_uplift.models.conformal import SplitConformalCATE, estimate_heteroskedastic_scale

FEATURE_COLUMNS: tuple[str, ...] = tuple(f"f{idx}" for idx in range(12))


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


@dataclass
class UpliftIntervalPrediction:
    """Point CATE estimates with 90% and 95% split-conformal bounds."""

    cate: NDArray[np.float64]
    lower_90: NDArray[np.float64]
    upper_90: NDArray[np.float64]
    lower_95: NDArray[np.float64]
    upper_95: NDArray[np.float64]


def _predict_cate(estimator: Any, x: NDArray[np.float32]) -> NDArray[np.float64]:
    return np.asarray(estimator.effect(x), dtype=np.float64).ravel()


def _predict_nuisances(
    nuisance: dict[str, lgb.LGBMClassifier], x: NDArray[np.float32]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    mu0 = np.asarray(nuisance["mu0"].predict_proba(x)[:, 1], dtype=np.float64)
    mu1 = np.asarray(nuisance["mu1"].predict_proba(x)[:, 1], dtype=np.float64)
    e_hat = np.asarray(nuisance["propensity"].predict_proba(x)[:, 1], dtype=np.float64)
    return mu0, mu1, e_hat


def load_uplift_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load serialized uplift bundle while resolving `__main__`-pickled classes."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        if not hasattr(main_mod, "IPWSLearner"):
            setattr(main_mod, "IPWSLearner", IPWSLearner)
        if not hasattr(main_mod, "BinaryProbaLGBM"):
            setattr(main_mod, "BinaryProbaLGBM", BinaryProbaLGBM)
    bundle: dict[str, Any] = joblib.load(bundle_path)
    return bundle


def predict_uplift_with_intervals(
    bundle: dict[str, Any],
    calibrator: SplitConformalCATE,
    x: NDArray[np.float32],
) -> UpliftIntervalPrediction:
    """Compute CATE and 90%/95% split-conformal bounds from preloaded bundle + calibrator."""
    x_f32 = np.asarray(x, dtype=np.float32)
    cate = _predict_cate(bundle["estimator"], x_f32)
    mu0, mu1, e_hat = _predict_nuisances(bundle["nuisance"], x_f32)
    sigma = estimate_heteroskedastic_scale(mu0, mu1, e_hat)
    lo90, hi90 = calibrator.predict_intervals(cate, sigma, alpha=0.10)
    lo95, hi95 = calibrator.predict_intervals(cate, sigma, alpha=0.05)
    return UpliftIntervalPrediction(
        cate=cate, lower_90=lo90, upper_90=hi90, lower_95=lo95, upper_95=hi95
    )


def load_and_predict_with_intervals(
    models_dir: Path, x: NDArray[np.float32]
) -> UpliftIntervalPrediction:
    """Load saved uplift bundle and conformal calibrator to score CATE + 90%/95% intervals."""
    bundle = load_uplift_bundle(models_dir / "best_uplift_bundle.joblib")
    calibrator = SplitConformalCATE.model_validate_json(
        (models_dir / "conformal_calibrator.json").read_text(encoding="utf-8")
    )
    return predict_uplift_with_intervals(bundle, calibrator, x)
