"""TDD tests for EconML LightGBM meta-learners, Optuna tuning, and conformal evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.base import clone

from causal_uplift.models.baseline import train_and_eval_naive_propensity_baseline
from causal_uplift.models.meta_learners import (
    BinaryProbaLGBM,
    IPWSLearner,
    MetaLearnerComparisonReport,
    load_and_predict_with_intervals,
    split_val_for_tuning_and_calibration,
    train_benchmark_suite,
)


def test_binary_proba_lgbm_clones_and_predicts_continuous_probabilities() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 12)).astype(np.float32)
    prob = 1.0 / (1.0 + np.exp(-(2.0 * x[:, 0] - 1.0)))
    y = rng.binomial(1, prob).astype(np.int8)

    est = BinaryProbaLGBM(n_estimators=25, num_leaves=15, min_child_samples=10, random_state=7)
    cloned = clone(est)
    assert cloned.n_estimators == 25
    assert cloned.num_leaves == 15
    assert cloned.min_child_samples == 10
    assert cloned.random_state == 7

    cloned.fit(x, y)
    preds = cloned.predict(x)
    assert preds.shape == (200,)
    assert np.all((preds > 0.0) & (preds < 1.0))
    assert len(np.unique(preds)) > 5


def test_split_val_for_tuning_and_calibration_is_disjoint() -> None:
    tune_idx, cal_idx = split_val_for_tuning_and_calibration(101, seed=42)
    assert len(tune_idx) + len(cal_idx) == 101
    assert set(tune_idx).isdisjoint(set(cal_idx))
    assert len(tune_idx) >= 45 and len(cal_idx) >= 45


def test_train_benchmark_suite_runs_all_4_learners_with_optuna_and_conformal(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    def _make_rct(n: int) -> pl.DataFrame:
        x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
        t = rng.binomial(1, 0.85, size=n).astype(np.int8)
        # Base conversion driven strongly by f1 ("Sure Things"), while CATE driven by f0
        logit_base = 1.6 * x[:, 1] - 1.2
        tau_shift = np.where(x[:, 0] > 0.3, 1.4, np.where(x[:, 0] < -0.5, -1.2, 0.0))
        prob = 1.0 / (1.0 + np.exp(-(logit_base + t * tau_shift)))
        y = rng.binomial(1, prob).astype(np.int8)
        return pl.DataFrame(
            {
                "row_id": [f"r_{i}" for i in range(n)],
                **{f"f{j}": x[:, j] for j in range(12)},
                "treatment": t,
                "conversion": y,
                "visit": y,
                "exposure": t,
            }
        )

    _make_rct(2500).write_parquet(splits_dir / "train_3m.parquet")
    _make_rct(1200).write_parquet(splits_dir / "val.parquet")
    _make_rct(1200).write_parquet(splits_dir / "test.parquet")

    baseline_report_path = tmp_path / "reports" / "baseline.json"
    train_and_eval_naive_propensity_baseline(
        splits_dir=splits_dir,
        model_path=tmp_path / "models" / "baseline.lgb",
        report_path=baseline_report_path,
        seed=42,
    )

    models_dir = tmp_path / "models"
    comparison_path = tmp_path / "reports" / "w2_m1_comparison.json"

    report = train_benchmark_suite(
        splits_dir=splits_dir,
        models_dir=models_dir,
        comparison_report_path=comparison_path,
        baseline_report_path=baseline_report_path,
        n_estimators=40,
        min_child_samples=25,
        optuna_trials=3,
        seed=42,
    )

    assert isinstance(report, MetaLearnerComparisonReport)
    assert comparison_path.is_file()
    names = {m.model_name for m in report.models}
    assert {"s_learner", "ipw_s_learner", "t_learner", "x_learner", "dr_learner"}.issubset(
        names
    )
    assert report.best_model_name in {
        "s_learner",
        "ipw_s_learner",
        "t_learner",
        "x_learner",
        "dr_learner",
    }
    assert report.tuned_best_model.model_name.startswith("tuned_")
    assert report.tuned_best_model.qini_coef > report.baseline_qini_coef

    assert report.conformal_90.empirical_coverage >= 0.85
    assert report.conformal_95.empirical_coverage >= 0.90
    assert (models_dir / "best_uplift_bundle.joblib").is_file()
    assert (models_dir / "conformal_calibrator.json").is_file()

    x_sample = rng.normal(0.0, 1.0, size=(10, 12)).astype(np.float32)
    scored = load_and_predict_with_intervals(models_dir, x_sample)
    assert scored.cate.shape == (10,)
    assert scored.lower_90.shape == (10,)
    assert scored.upper_90.shape == (10,)
    assert np.all(scored.lower_90 <= scored.cate)
    assert np.all(scored.cate <= scored.upper_90)


def test_ipw_s_learner_balances_arms_and_predicts_1d_cate() -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(size=(400, 12)).astype(np.float32)
    t = rng.binomial(1, 0.85, size=400).astype(np.int8)
    prob = 1.0 / (1.0 + np.exp(-(-0.5 + 1.5 * t * (x[:, 0] > 0))))
    y = rng.binomial(1, prob).astype(np.int8)

    est = IPWSLearner(n_estimators=40, num_leaves=15, min_child_samples=15, random_state=19)
    est.fit(y, t, X=x)
    eff = est.effect(x)
    assert eff.shape == (400,)
    assert np.mean(eff[x[:, 0] > 0]) > np.mean(eff[x[:, 0] <= 0])
