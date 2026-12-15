"""Naive conversion-propensity LightGBM baseline (ignores treatment T during training)."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from pydantic import BaseModel
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from causal_uplift.etl.criteo_etl import EXPECTED_FEATURE_COLUMNS
from causal_uplift.eval.metrics import (
    ROISummary,
    UpliftDecile,
    auuc_score,
    compute_uplift_deciles,
    qini_auc_score,
    simulate_net_roi,
    uplift_at_k,
)

FEATURE_COLUMNS: tuple[str, ...] = EXPECTED_FEATURE_COLUMNS
DEFAULT_SPLITS_DIR = Path("data/processed/splits")
DEFAULT_MODEL_PATH = Path("models/baseline_propensity.lgb")
DEFAULT_REPORT_PATH = Path("reports/baseline.json")


class BaselineReport(BaseModel):
    """Evaluation report for the naive conversion-propensity baseline on held-out test split."""

    model_name: str
    train_source: str
    train_rows: int
    val_rows: int
    test_rows: int
    seed: int
    best_iteration: int
    feature_columns: list[str]
    roc_auc: float
    pr_auc: float
    brier_score: float
    qini_coef: float
    auuc: float
    uplift_at_10: float
    uplift_at_20: float
    uplift_at_30: float
    roi_at_30: ROISummary
    random_net_profit_at_30: float
    elapsed_seconds: float
    deciles: list[UpliftDecile]


def _load_split_arrays(
    parquet_path: Path, *, include_treatment: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    cols = list(FEATURE_COLUMNS) + ["conversion"]
    if include_treatment:
        cols.append("treatment")
    df = pl.read_parquet(parquet_path, columns=cols)
    x = df.select(list(FEATURE_COLUMNS)).to_numpy().astype(np.float32, copy=False)
    y = df["conversion"].to_numpy().astype(np.int8, copy=False)
    t = df["treatment"].to_numpy().astype(np.int8, copy=False) if include_treatment else None
    return x, y, t


def train_and_eval_naive_propensity_baseline(
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    seed: int = 42,
    use_full_train: bool = False,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
) -> BaselineReport:
    """Train naive `P(conversion | X)` LightGBM baseline and evaluate uplift on `test.parquet`."""
    train_file = splits_dir / ("train.parquet" if use_full_train else "train_3m.parquet")
    val_file = splits_dir / "val.parquet"
    test_file = splits_dir / "test.parquet"

    started = time.perf_counter()
    x_train, y_train, _ = _load_split_arrays(train_file, include_treatment=False)
    x_val, y_val, _ = _load_split_arrays(val_file, include_treatment=False)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(model_path))

    x_test, y_test, t_test = _load_split_arrays(test_file, include_treatment=True)
    assert t_test is not None
    y_prob = model.predict_proba(x_test)[:, 1].astype(np.float64)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    brier = float(brier_score_loss(y_test, y_prob))

    qini = qini_auc_score(y_test, y_prob, t_test)
    auuc = auuc_score(y_test, y_prob, t_test)
    u10 = uplift_at_k(y_test, y_prob, t_test, k=0.10)
    u20 = uplift_at_k(y_test, y_prob, t_test, k=0.20)
    u30 = uplift_at_k(y_test, y_prob, t_test, k=0.30)
    roi30 = simulate_net_roi(
        y_test,
        y_prob,
        t_test,
        k=0.30,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
    )

    overall_ate = float(np.mean(y_test[t_test == 1]) - np.mean(y_test[t_test == 0]))
    random_profit_30 = (
        overall_ate * roi30.n_targeted * conversion_value - roi30.n_targeted * offer_cost
    )
    deciles = compute_uplift_deciles(y_test, y_prob, t_test, n_bins=10)

    elapsed = round(time.perf_counter() - started, 3)
    report = BaselineReport(
        model_name="naive_lightgbm_propensity",
        train_source=str(train_file),
        train_rows=len(y_train),
        val_rows=len(y_val),
        test_rows=len(y_test),
        seed=seed,
        best_iteration=int(model.best_iteration_ or model.n_estimators),
        feature_columns=list(FEATURE_COLUMNS),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        brier_score=brier,
        qini_coef=qini,
        auuc=auuc,
        uplift_at_10=u10,
        uplift_at_20=u20,
        uplift_at_30=u30,
        roi_at_30=roi30,
        random_net_profit_at_30=float(random_profit_30),
        elapsed_seconds=elapsed,
        deciles=deciles,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for training & evaluating the naive propensity baseline."""
    parser = argparse.ArgumentParser(description="Train naive LightGBM propensity baseline")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--use-full-train", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute baseline training and print JSON evaluation summary."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = train_and_eval_naive_propensity_baseline(
        splits_dir=args.splits_dir,
        model_path=args.model_path,
        report_path=args.report_path,
        seed=args.seed,
        use_full_train=args.use_full_train,
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
