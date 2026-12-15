"""TDD tests for heteroskedastic split-conformal CATE calibration and coverage."""

from __future__ import annotations

import numpy as np
import pytest

from causal_uplift.models.conformal import (
    ConformalCoverageReport,
    SplitConformalCATE,
    compute_aipw_pseudo_outcomes,
    estimate_heteroskedastic_scale,
)


def test_aipw_pseudo_outcomes_are_unbiased_on_known_rct() -> None:
    rng = np.random.default_rng(123)
    n = 10_000
    t = rng.binomial(1, 0.85, size=n).astype(np.float64)
    # True tau = 0.05 everywhere, mu0 = 0.10, mu1 = 0.15
    y = np.where(t == 1, rng.binomial(1, 0.15, size=n), rng.binomial(1, 0.10, size=n)).astype(
        np.float64
    )
    mu0 = np.full(n, 0.12)  # intentionally slightly misspecified nuisance
    mu1 = np.full(n, 0.13)
    e_hat = np.full(n, 0.85)

    psi = compute_aipw_pseudo_outcomes(y=y, t=t, mu0=mu0, mu1=mu1, e_hat=e_hat)
    assert psi.shape == (n,)
    assert np.mean(psi) == pytest.approx(0.05, abs=0.015)


def test_estimate_heteroskedastic_scale_respects_floor_and_propensity_clip() -> None:
    mu0 = np.array([0.0, 0.5, 1.0])
    mu1 = np.array([0.0, 0.5, 1.0])
    e_hat = np.array([0.0, 0.5, 1.0])

    sigma = estimate_heteroskedastic_scale(mu0=mu0, mu1=mu1, e_hat=e_hat, min_scale=1e-3)
    assert np.all(np.isfinite(sigma))
    assert np.all(sigma >= 1e-3)
    # Interior p=0.5 has much larger variance than boundary p=0/1
    assert sigma[1] > sigma[0]


def test_split_conformal_guarantees_finite_sample_coverage_on_test() -> None:
    rng = np.random.default_rng(99)
    n_cal, n_test = 2000, 3000

    def _simulate(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = rng.uniform(0.5, 2.0, size=n)
        true_tau = 0.02 * x
        sigma = 0.05 * x
        psi = true_tau + rng.normal(0.0, sigma)
        cate_hat = true_tau + rng.normal(0.0, 0.005, size=n)
        return cate_hat, sigma, psi

    cate_cal, sigma_cal, psi_cal = _simulate(n_cal)
    cate_test, sigma_test, psi_test = _simulate(n_test)

    calibrator = SplitConformalCATE.fit_calibration(
        cate_cal=cate_cal,
        psi_cal=psi_cal,
        sigma_cal=sigma_cal,
        alphas=(0.10, 0.05),
    )

    lo90, hi90 = calibrator.predict_intervals(cate_test, sigma_test, alpha=0.10)
    lo95, hi95 = calibrator.predict_intervals(cate_test, sigma_test, alpha=0.05)

    assert np.all(lo95 <= lo90)
    assert np.all(lo90 <= cate_test)
    assert np.all(cate_test <= hi90)
    assert np.all(hi90 <= hi95)

    cov90 = calibrator.evaluate_coverage(cate_test, sigma_test, psi_test, alpha=0.10)
    cov95 = calibrator.evaluate_coverage(cate_test, sigma_test, psi_test, alpha=0.05)

    assert isinstance(cov90, ConformalCoverageReport)
    assert cov90.empirical_coverage >= 0.88
    assert cov95.empirical_coverage >= 0.93
    assert cov95.mean_width > cov90.mean_width

    # Serialization round-trip preserves exact interval bounds
    reloaded = SplitConformalCATE.model_validate_json(calibrator.model_dump_json())
    lo90_r, hi90_r = reloaded.predict_intervals(cate_test, sigma_test, alpha=0.10)
    np.testing.assert_allclose(lo90, lo90_r)
    np.testing.assert_allclose(hi90, hi90_r)


def test_split_conformal_rejects_uncalibrated_alpha() -> None:
    cal = SplitConformalCATE.fit_calibration(
        cate_cal=np.array([0.1, 0.2, 0.3]),
        psi_cal=np.array([0.1, 0.2, 0.3]),
        sigma_cal=np.array([0.1, 0.1, 0.1]),
        alphas=(0.10,),
    )
    with pytest.raises(ValueError, match="alpha"):
        cal.predict_intervals(np.array([0.1]), np.array([0.1]), alpha=0.05)
