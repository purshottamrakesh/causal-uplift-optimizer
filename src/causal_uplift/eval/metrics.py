"""Vectorized causal uplift evaluation metrics (Qini, AUUC, Uplift@k, ROI, deciles)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel


class ROISummary(BaseModel):
    """Expected incremental business profit under a budget fraction `k`."""

    budget_fraction: float
    n_total: int
    n_targeted: int
    uplift: float
    incremental_conversions: float
    conversion_value: float
    offer_cost: float
    total_cost: float
    gross_incremental_value: float
    net_profit: float
    roi_pct: float


class UpliftDecile(BaseModel):
    """Observed outcomes and uplift inside one score-ranked quantile bucket."""

    decile: int
    n_rows: int
    n_treated: int
    n_control: int
    conv_rate_treated: float
    conv_rate_control: float
    uplift: float
    mean_score: float


def _validate_inputs(
    y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(uplift_score, dtype=np.float64)
    t = np.asarray(treatment, dtype=np.float64)

    if y.ndim != 1 or s.ndim != 1 or t.ndim != 1:
        raise ValueError("y_true, uplift_score, and treatment must be 1D arrays")
    if not (len(y) == len(s) == len(t)) or len(y) == 0:
        raise ValueError("Inputs must have identical non-zero length")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("y_true must contain only binary {0, 1} values")
    if not np.all(np.isin(t, (0.0, 1.0))):
        raise ValueError("treatment must contain only binary {0, 1} values")
    if np.sum(t == 1.0) == 0 or np.sum(t == 0.0) == 0:
        raise ValueError("Both treatment=1 and treatment=0 groups must be non-empty")
    return y, s, t


def _tie_collapsed_cumulative(
    y: NDArray[np.float64], score: NDArray[np.float64], t: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Aggregate outcomes by descending unique score so ties never leak row-order bias."""
    order = np.argsort(-score, kind="mergesort")
    s_ord = score[order]
    y_ord = y[order]
    t_ord = t[order]

    # Identify ends of each contiguous tie block
    is_last_in_tie = np.empty(len(s_ord), dtype=bool)
    is_last_in_tie[:-1] = s_ord[:-1] != s_ord[1:]
    is_last_in_tie[-1] = True
    idx = np.flatnonzero(is_last_in_tie)

    n_cum = (idx + 1).astype(np.float64)
    n_t_cum = np.cumsum(t_ord)[idx]
    n_c_cum = n_cum - n_t_cum
    y_t_cum = np.cumsum(t_ord * y_ord)[idx]
    y_c_cum = np.cumsum((1.0 - t_ord) * y_ord)[idx]
    return n_cum, n_t_cum, n_c_cum, y_t_cum, y_c_cum


def qini_curve(
    y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return `(fraction_targeted, qini_values, random_values)` using Radcliffe Qini formula."""
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    n_total = float(len(y))
    n_cum, n_t_cum, n_c_cum, y_t_cum, y_c_cum = _tie_collapsed_cumulative(y, s, t)

    q_vals = np.where(n_c_cum > 0.0, y_t_cum - y_c_cum * (n_t_cum / np.maximum(n_c_cum, 1.0)), 0.0)
    frac = np.concatenate(([0.0], n_cum / n_total))
    qini = np.concatenate(([0.0], q_vals))
    random_line = frac * qini[-1]
    return frac, qini, random_line


def uplift_curve(
    y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return `(fraction_targeted, uplift_values, random_values)` cumulative uplift curve."""
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    n_total = float(len(y))
    n_cum, n_t_cum, n_c_cum, y_t_cum, y_c_cum = _tie_collapsed_cumulative(y, s, t)

    valid = (n_t_cum > 0.0) & (n_c_cum > 0.0)
    rate_t = np.where(valid, y_t_cum / np.maximum(n_t_cum, 1.0), 0.0)
    rate_c = np.where(valid, y_c_cum / np.maximum(n_c_cum, 1.0), 0.0)
    u_vals = np.where(valid, (rate_t - rate_c) * n_cum, 0.0)

    frac = np.concatenate(([0.0], n_cum / n_total))
    uplift = np.concatenate(([0.0], u_vals))
    random_line = frac * uplift[-1]
    return frac, uplift, random_line


def _perfect_radcliffe_cumulative(
    y: NDArray[np.float64], t: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Row-level Radcliffe optimal order: (T=1,Y=1) > (T=0,Y=0) > (T=1,Y=0) > (T=0,Y=1)."""
    rank = np.where(
        (t == 1.0) & (y == 1.0),
        3.0,
        np.where((t == 0.0) & (y == 0.0), 2.0, np.where((t == 1.0) & (y == 0.0), 1.0, 0.0)),
    )
    order = np.argsort(-rank, kind="mergesort")
    y_ord = y[order]
    t_ord = t[order]
    n_cum = np.arange(1, len(y_ord) + 1, dtype=np.float64)
    n_t_cum = np.cumsum(t_ord)
    n_c_cum = n_cum - n_t_cum
    y_t_cum = np.cumsum(t_ord * y_ord)
    y_c_cum = np.cumsum((1.0 - t_ord) * y_ord)
    return n_cum, n_t_cum, n_c_cum, y_t_cum, y_c_cum


def qini_auc_score(
    y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike
) -> float:
    """Compute normalized Radcliffe Qini coefficient (1.0 = theoretical bound, 0.0 = random)."""
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    n_total = float(len(y))
    frac, q_model, q_rand = qini_curve(y, s, t)

    n_p, n_tp, n_cp, y_tp, y_cp = _perfect_radcliffe_cumulative(y, t)
    q_p_vals = np.where(n_cp > 0.0, y_tp - y_cp * (n_tp / np.maximum(n_cp, 1.0)), 0.0)
    frac_p = np.concatenate(([0.0], n_p / n_total))
    q_perf = np.concatenate(([0.0], q_p_vals))
    q_perf_rand = frac_p * q_perf[-1]

    area_model = float(np.trapezoid(q_model - q_rand, frac))
    area_perf = float(np.trapezoid(q_perf - q_perf_rand, frac_p))
    if abs(area_perf) <= 1e-12:
        return 0.0
    return area_model / area_perf


def auuc_score(y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike) -> float:
    """Compute normalized Area Under Uplift Curve (1.0 = theoretical bound, 0.0 = random)."""
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    n_total = float(len(y))
    frac, u_model, u_rand = uplift_curve(y, s, t)

    n_p, n_tp, n_cp, y_tp, y_cp = _perfect_radcliffe_cumulative(y, t)
    valid = (n_tp > 0.0) & (n_cp > 0.0)
    rate_t = np.where(valid, y_tp / np.maximum(n_tp, 1.0), 0.0)
    rate_c = np.where(valid, y_cp / np.maximum(n_cp, 1.0), 0.0)
    u_p_vals = np.where(valid, (rate_t - rate_c) * n_p, 0.0)
    frac_p = np.concatenate(([0.0], n_p / n_total))
    u_perf = np.concatenate(([0.0], u_p_vals))
    u_perf_rand = frac_p * u_perf[-1]

    area_model = float(np.trapezoid(u_model - u_rand, frac))
    area_perf = float(np.trapezoid(u_perf - u_perf_rand, frac_p))
    if abs(area_perf) <= 1e-12:
        return 0.0
    return area_model / area_perf


def _descending_order_with_tie_shuffle(
    score: NDArray[np.float64], *, seed: int = 42
) -> NDArray[np.intp]:
    """Sort scores descending while breaking exact ties deterministically without row-order bias."""
    tie_noise = np.random.default_rng(seed).random(len(score))
    return np.lexsort((tie_noise, -score))


def uplift_at_k(
    y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike, k: float = 0.3
) -> float:
    """Compute observed CATE (treatment rate minus control rate) in top `k` score fraction."""
    if not (0.0 < k <= 1.0):
        raise ValueError(f"k must be in (0, 1], got {k}")
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    n_top = max(1, int(round(len(y) * k)))
    top_idx = _descending_order_with_tie_shuffle(s)[:n_top]
    y_top = y[top_idx]
    t_top = t[top_idx]

    mask_t = t_top == 1.0
    mask_c = t_top == 0.0
    if not np.any(mask_t) or not np.any(mask_c):
        raise ValueError("Top-k slice must contain both treated and control observations")

    return float(np.mean(y_top[mask_t]) - np.mean(y_top[mask_c]))


def simulate_net_roi(
    y_true: ArrayLike,
    uplift_score: ArrayLike,
    treatment: ArrayLike,
    *,
    k: float = 0.3,
    conversion_value: float = 25.0,
    offer_cost: float = 0.02,
) -> ROISummary:
    """Simulate expected incremental profit & ROI% when targeting top `k` fraction."""
    if offer_cost <= 0.0:
        raise ValueError(f"offer_cost must be > 0, got {offer_cost}")
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    n_total = len(y)
    n_targeted = max(1, int(round(n_total * k)))
    uplift = uplift_at_k(y, s, t, k=k)
    inc_conversions = uplift * n_targeted
    gross_value = inc_conversions * conversion_value
    total_cost = n_targeted * offer_cost
    net_profit = gross_value - total_cost
    roi_pct = (net_profit / total_cost) * 100.0
    return ROISummary(
        budget_fraction=k,
        n_total=n_total,
        n_targeted=n_targeted,
        uplift=uplift,
        incremental_conversions=inc_conversions,
        conversion_value=conversion_value,
        offer_cost=offer_cost,
        total_cost=total_cost,
        gross_incremental_value=gross_value,
        net_profit=net_profit,
        roi_pct=roi_pct,
    )


def compute_uplift_deciles(
    y_true: ArrayLike, uplift_score: ArrayLike, treatment: ArrayLike, n_bins: int = 10
) -> list[UpliftDecile]:
    """Bin observations into `n_bins` descending score quantiles and compute per-bin uplift."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    y, s, t = _validate_inputs(y_true, uplift_score, treatment)
    order = _descending_order_with_tie_shuffle(s)
    chunks = np.array_split(order, n_bins)

    deciles: list[UpliftDecile] = []
    for idx, chunk in enumerate(chunks, start=1):
        y_b, t_b, s_b = y[chunk], t[chunk], s[chunk]
        mask_t = t_b == 1.0
        mask_c = t_b == 0.0
        n_t = int(np.sum(mask_t))
        n_c = int(np.sum(mask_c))
        rate_t = float(np.mean(y_b[mask_t])) if n_t > 0 else 0.0
        rate_c = float(np.mean(y_b[mask_c])) if n_c > 0 else 0.0
        deciles.append(
            UpliftDecile(
                decile=idx,
                n_rows=len(chunk),
                n_treated=n_t,
                n_control=n_c,
                conv_rate_treated=rate_t,
                conv_rate_control=rate_c,
                uplift=rate_t - rate_c,
                mean_score=float(np.mean(s_b)),
            )
        )
    return deciles
