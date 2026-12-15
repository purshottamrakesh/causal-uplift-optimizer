"""Heteroskedastic split-conformal prediction intervals for CATE via AIPW pseudo-outcomes."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field


class ConformalCoverageReport(BaseModel):
    """Empirical coverage and width diagnostics for conformal CATE intervals."""

    alpha: float
    target_coverage: float
    empirical_coverage: float
    quantile_multiplier: float
    mean_width: float
    median_width: float
    positive_lower_bound_fraction: float
    n_eval: int = Field(ge=1)


def compute_aipw_pseudo_outcomes(
    y: ArrayLike,
    t: ArrayLike,
    mu0: ArrayLike,
    mu1: ArrayLike,
    e_hat: ArrayLike,
    *,
    propensity_clip: float = 0.01,
) -> NDArray[np.float64]:
    """Compute Neyman-orthogonal AIPW pseudo-outcomes whose conditional expectation equals CATE."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    mu0_arr = np.asarray(mu0, dtype=np.float64)
    mu1_arr = np.asarray(mu1, dtype=np.float64)
    e_arr = np.clip(np.asarray(e_hat, dtype=np.float64), propensity_clip, 1.0 - propensity_clip)

    return (
        (mu1_arr - mu0_arr)
        + (t_arr * (y_arr - mu1_arr)) / e_arr
        - ((1.0 - t_arr) * (y_arr - mu0_arr)) / (1.0 - e_arr)
    )


def estimate_heteroskedastic_scale(
    mu0: ArrayLike,
    mu1: ArrayLike,
    e_hat: ArrayLike,
    *,
    propensity_clip: float = 0.01,
    min_scale: float = 1e-3,
) -> NDArray[np.float64]:
    """Estimate local CATE standard-error scale from Bernoulli outcome & propensity variances."""
    p0 = np.clip(np.asarray(mu0, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    p1 = np.clip(np.asarray(mu1, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    e_arr = np.clip(np.asarray(e_hat, dtype=np.float64), propensity_clip, 1.0 - propensity_clip)

    var_term = (p1 * (1.0 - p1)) / e_arr + (p0 * (1.0 - p0)) / (1.0 - e_arr)
    return np.sqrt(np.maximum(var_term, 0.0) + min_scale**2)


def _alpha_key(alpha: float) -> str:
    return f"{alpha:.4f}"


class SplitConformalCATE(BaseModel):
    """Serializable finite-sample split-conformal calibrator for CATE predictions."""

    n_calibration: int = Field(ge=1)
    quantiles: dict[str, float]
    min_scale: float = 1e-3

    @classmethod
    def fit_calibration(
        cls,
        cate_cal: ArrayLike,
        psi_cal: ArrayLike,
        sigma_cal: ArrayLike,
        *,
        alphas: tuple[float, ...] = (0.10, 0.05),
        min_scale: float = 1e-3,
    ) -> SplitConformalCATE:
        """Fit conformal quantile multipliers on held-out calibration residuals."""
        tau = np.asarray(cate_cal, dtype=np.float64)
        psi = np.asarray(psi_cal, dtype=np.float64)
        sig = np.maximum(np.asarray(sigma_cal, dtype=np.float64), min_scale)

        n = len(tau)
        if n < 1 or len(psi) != n or len(sig) != n:
            raise ValueError("Calibration arrays must have identical non-zero length")

        scores = np.abs(psi - tau) / sig
        quantiles: dict[str, float] = {}
        for alpha in alphas:
            if not (0.0 < alpha < 1.0):
                raise ValueError(f"alpha must be in (0, 1), got {alpha}")
            level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
            quantiles[_alpha_key(alpha)] = float(np.quantile(scores, level, method="higher"))

        return cls(n_calibration=n, quantiles=quantiles, min_scale=min_scale)

    def _get_quantile(self, alpha: float) -> float:
        key = _alpha_key(alpha)
        if key not in self.quantiles:
            raise ValueError(
                f"alpha={alpha} was not calibrated; available alphas: {list(self.quantiles.keys())}"
            )
        return self.quantiles[key]

    def predict_intervals(
        self,
        cate_pred: ArrayLike,
        sigma_pred: ArrayLike,
        *,
        alpha: float = 0.10,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return `(lower_bound, upper_bound)` conformal CATE intervals at level `1 - alpha`."""
        q = self._get_quantile(alpha)
        tau = np.asarray(cate_pred, dtype=np.float64)
        sig = np.maximum(np.asarray(sigma_pred, dtype=np.float64), self.min_scale)
        half_width = q * sig
        return tau - half_width, tau + half_width

    def evaluate_coverage(
        self,
        cate_pred: ArrayLike,
        sigma_pred: ArrayLike,
        psi_eval: ArrayLike,
        *,
        alpha: float = 0.10,
    ) -> ConformalCoverageReport:
        """Verify empirical pseudo-outcome coverage, interval widths, and positive lower bounds."""
        q = self._get_quantile(alpha)
        lo, hi = self.predict_intervals(cate_pred, sigma_pred, alpha=alpha)
        psi = np.asarray(psi_eval, dtype=np.float64)
        widths = hi - lo
        covered = (psi >= lo) & (psi <= hi)
        return ConformalCoverageReport(
            alpha=alpha,
            target_coverage=1.0 - alpha,
            empirical_coverage=float(np.mean(covered)),
            quantile_multiplier=q,
            mean_width=float(np.mean(widths)),
            median_width=float(np.median(widths)),
            positive_lower_bound_fraction=float(np.mean(lo > 0.0)),
            n_eval=len(psi),
        )
