"""TDD tests for uplift evaluation metrics and naive LightGBM propensity baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from causal_uplift.eval.metrics import (
    auuc_score,
    compute_uplift_deciles,
    qini_auc_score,
    simulate_net_roi,
    uplift_at_k,
)
from causal_uplift.models.baseline import (
    FEATURE_COLUMNS,
    BaselineReport,
    train_and_eval_naive_propensity_baseline,
)


def test_qini_and_auuc_rank_oracle_above_random_above_anti_oracle() -> None:
    rng = np.random.default_rng(7)
    n = 400
    # Group A (idx 0..199): persuadables (T=1 -> Y=1, T=0 -> Y=0)
    # Group B (idx 200..399): sleeping dogs (T=1 -> Y=0, T=0 -> Y=1)
    treatment = np.tile([1, 0], 200).astype(np.int8)
    y = np.zeros(n, dtype=np.int8)
    y[:200] = (treatment[:200] == 1).astype(np.int8)
    y[200:] = (treatment[200:] == 0).astype(np.int8)

    oracle_score = np.array([1.0] * 200 + [-1.0] * 200, dtype=np.float32)
    anti_oracle_score = -oracle_score
    noise_score = rng.normal(0.0, 1.0, size=n).astype(np.float32)

    qini_oracle = qini_auc_score(y, oracle_score, treatment)
    qini_noise = qini_auc_score(y, noise_score, treatment)
    qini_anti = qini_auc_score(y, anti_oracle_score, treatment)

    auuc_oracle = auuc_score(y, oracle_score, treatment)
    auuc_anti = auuc_score(y, anti_oracle_score, treatment)

    radcliffe_rank = np.where(
        (treatment == 1) & (y == 1),
        3.0,
        np.where((treatment == 0) & (y == 0), 2.0, np.where((treatment == 1) & (y == 0), 1.0, 0.0)),
    )
    # Break ties strictly inside each bucket so tie-collapsing keeps row-level resolution
    radcliffe_strict = radcliffe_rank - np.arange(n, dtype=np.float64) * 1e-6
    qini_radcliffe_perfect = qini_auc_score(y, radcliffe_strict, treatment)
    qini_constant = qini_auc_score(y, np.full(n, 0.5, dtype=np.float32), treatment)

    assert qini_radcliffe_perfect == pytest.approx(1.0)
    assert qini_constant == pytest.approx(0.0)
    assert 0.80 <= qini_oracle < 1.0
    assert qini_oracle > qini_noise > qini_anti
    assert qini_anti < 0.0
    assert auuc_oracle > auuc_anti
    assert uplift_at_k(y, oracle_score, treatment, k=0.5) == pytest.approx(1.0)
    assert uplift_at_k(y, anti_oracle_score, treatment, k=0.5) == pytest.approx(-1.0)


def test_uplift_at_k_validates_bounds() -> None:
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    s = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32)
    t = np.array([1, 0, 1, 0], dtype=np.int8)
    with pytest.raises(ValueError, match="k"):
        uplift_at_k(y, s, t, k=0.0)
    with pytest.raises(ValueError, match="k"):
        uplift_at_k(y, s, t, k=1.2)


def test_simulate_net_roi_and_deciles() -> None:
    treatment = np.tile([1, 0], 100).astype(np.int8)
    y = np.zeros(200, dtype=np.int8)
    y[:100] = (treatment[:100] == 1).astype(np.int8)
    score = np.linspace(1.0, 0.0, 200, dtype=np.float32)

    roi = simulate_net_roi(y, score, treatment, k=0.5, conversion_value=20.0, offer_cost=1.0)
    # Top 50% (100 rows): uplift = 1.0 -> 100 incremental conversions -> 100*20 - 100*1 = 1900.0
    assert roi.n_targeted == 100
    assert roi.uplift == pytest.approx(1.0)
    assert roi.net_profit == pytest.approx(1900.0)
    assert roi.roi_pct == pytest.approx(1900.0)

    deciles = compute_uplift_deciles(y, score, treatment, n_bins=5)
    assert len(deciles) == 5
    assert deciles[0].decile == 1
    assert deciles[0].uplift == pytest.approx(1.0)


def test_uplift_at_k_and_deciles_break_ties_without_row_order_bias() -> None:
    # Construct 10,000 rows sorted with ALL treatment=0 first, ALL treatment=1 second,
    # and constant tied score=0.0 across all rows (true uplift = 0.0 everywhere).
    n = 10_000
    t = np.array([0] * 1500 + [1] * 8500, dtype=np.int8)
    rng = np.random.default_rng(11)
    y = rng.binomial(1, 0.05, size=n).astype(np.int8)
    tied_scores = np.zeros(n, dtype=np.float64)

    deciles = compute_uplift_deciles(y, tied_scores, t, n_bins=10)
    # Every decile must contain ~15% control (~150 rows), never 0 or 1000!
    for d in deciles:
        assert 100 <= d.n_control <= 200
        assert abs(d.uplift) < 0.06
    assert abs(uplift_at_k(y, tied_scores, t, k=0.30)) < 0.05


def test_naive_propensity_baseline_trains_without_leakage_and_logs_report(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    def _make_split(n: int) -> pl.DataFrame:
        x = rng.normal(0.0, 1.0, size=(n, 12)).astype(np.float32)
        t = rng.binomial(1, 0.85, size=n).astype(np.int8)
        # Conversion depends strongly on f0 and mildly on f1 + treatment
        prob = 1.0 / (1.0 + np.exp(-(1.8 * x[:, 0] + 0.6 * x[:, 1] + 0.4 * t - 1.2)))
        y = rng.binomial(1, prob).astype(np.int8)
        data: dict[str, object] = {
            "row_id": [f"r_{i}" for i in range(n)],
            **{f"f{j}": x[:, j] for j in range(12)},
            "treatment": t,
            "conversion": y,
            "visit": y,
            "exposure": t,
        }
        return pl.DataFrame(data)

    _make_split(1200).write_parquet(splits_dir / "train_3m.parquet")
    _make_split(400).write_parquet(splits_dir / "val.parquet")
    _make_split(400).write_parquet(splits_dir / "test.parquet")

    model_path = tmp_path / "models" / "baseline_propensity.txt"
    report_path = tmp_path / "reports" / "baseline.json"

    report = train_and_eval_naive_propensity_baseline(
        splits_dir=splits_dir,
        model_path=model_path,
        report_path=report_path,
        seed=42,
    )

    assert isinstance(report, BaselineReport)
    assert model_path.is_file()
    assert report_path.is_file()
    assert tuple(report.feature_columns) == FEATURE_COLUMNS
    assert "treatment" not in report.feature_columns
    assert "visit" not in report.feature_columns
    assert "exposure" not in report.feature_columns
    assert report.roc_auc > 0.70
    assert 0.0 <= report.brier_score <= 0.25
    assert len(report.deciles) == 10
