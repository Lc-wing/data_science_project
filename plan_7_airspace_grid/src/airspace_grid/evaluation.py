"""Forecast evaluation losses, 10-bin ECE, day-block bootstrap CIs, HLN-DM & Holm adjustment."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

# Single prediction floor shared by every Poisson-deviance score in the project (CPU benchmark,
# GPU ablation table, ST-GATv2 / Chronos early stopping). A zero-flow forecast (e.g. persistence)
# has an unbounded unit deviance wherever y > 0, so the floor fixes its penalty; all model
# comparisons must use the same value or the persistence baseline is not comparable across tables.
POISSON_MU_FLOOR: float = 1e-6


def poisson_deviance_losses(
    y: ArrayLike,
    mu: ArrayLike,
    *,
    eps: float = POISSON_MU_FLOOR,
) -> np.ndarray:
    """Compute per-observation unit Poisson deviance losses `2 * (y * log(y / mu) - (y - mu))`.

    Predictions are floored at `eps` (default `POISSON_MU_FLOOR`) wherever `y > 0`.
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    if y_arr.shape != mu_arr.shape:
        raise ValueError(f"Shape mismatch in poisson_deviance: {y_arr.shape} vs {mu_arr.shape}")
    if y_arr.size == 0:
        raise ValueError("poisson_deviance requires non-empty arrays.")
    if np.any(y_arr < 0.0):
        raise ValueError("Observed count target y must be non-negative for Poisson deviance.")
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive.")

    mu_nonneg = np.maximum(mu_arr, 0.0)
    mu_safe = np.maximum(mu_nonneg, eps)
    pos_mask = y_arr > 0.0
    safe_y = np.where(pos_mask, y_arr, 1.0)
    pos_loss = 2.0 * (safe_y * np.log(safe_y / mu_safe) - (safe_y - mu_safe))
    zero_loss = 2.0 * mu_nonneg
    return np.where(pos_mask, pos_loss, zero_loss)


def poisson_deviance(
    y: ArrayLike,
    mu: ArrayLike,
    *,
    eps: float = POISSON_MU_FLOOR,
) -> float:
    """Compute mean unit Poisson deviance across all observations."""
    return float(np.mean(poisson_deviance_losses(y, mu, eps=eps)))


def compute_ece(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    n_bins: int = 10,
) -> float:
    """Compute M-bin equal-width Expected Calibration Error (ECE) on `[0, 1]`."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    y_arr = np.asarray(y_true, dtype=np.float64).ravel()
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"Shape mismatch in compute_ece: {y_arr.shape} vs {p_arr.shape}")
    if y_arr.size == 0:
        raise ValueError("compute_ece requires non-empty arrays.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p_arr, edges[1:-1], right=True), 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)
    non_empty = counts > 0
    if not np.any(non_empty):
        return 0.0
    sum_y = np.bincount(bin_idx, weights=y_arr, minlength=n_bins)
    sum_p = np.bincount(bin_idx, weights=p_arr, minlength=n_bins)
    ece = float(np.sum(np.abs(sum_y[non_empty] - sum_p[non_empty])) / float(y_arr.size))
    return ece


def day_block_bootstrap_ci(
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike | None,
    day_ids: Sequence[Any] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    *,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute paired (or single-model) moving day-block bootstrap confidence intervals.

    Resamples whole day blocks with replacement (`n_boot` replicates, fixed `seed`) so all
    intra-day spatial and temporal correlation across the 344-cell 3D grid is preserved intact.
    """
    if n_boot < 10:
        raise ValueError("n_boot must be >= 10.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError("ci_level must lie strictly in (0, 1).")

    y_arr = np.asarray(y_true, dtype=np.float64).ravel()
    a_arr = np.asarray(pred_a, dtype=np.float64).ravel()
    days_arr = np.asarray(day_ids)
    if y_arr.shape != a_arr.shape or y_arr.shape[0] != days_arr.shape[0]:
        raise ValueError("y_true, pred_a, and day_ids must have identical length.")
    if y_arr.size == 0:
        raise ValueError("day_block_bootstrap_ci requires non-empty inputs.")

    b_arr: np.ndarray | None = None
    if pred_b is not None:
        b_arr = np.asarray(pred_b, dtype=np.float64).ravel()
        if b_arr.shape != y_arr.shape:
            raise ValueError("pred_b must match y_true shape.")

    uniq_days = np.unique(days_arr)
    n_days = int(uniq_days.size)
    if n_days < 2:
        raise ValueError("day_block_bootstrap_ci requires at least 2 distinct day blocks.")

    y_blocks = [y_arr[days_arr == d] for d in uniq_days]
    a_blocks = [a_arr[days_arr == d] for d in uniq_days]
    b_blocks = [b_arr[days_arr == d] for d in uniq_days] if b_arr is not None else None
    equal_block_sizes = len({blk.size for blk in y_blocks}) == 1

    est_a = float(metric_fn(y_arr, a_arr))
    est_b = float(metric_fn(y_arr, b_arr)) if b_arr is not None else None

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))

    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_b = np.empty(n_boot, dtype=np.float64) if b_arr is not None else None

    if equal_block_sizes:
        y_2d = np.stack(y_blocks, axis=0)
        a_2d = np.stack(a_blocks, axis=0)
        b_2d = np.stack(b_blocks, axis=0) if b_blocks is not None else None
        for idx_b in range(n_boot):
            pick = draws[idx_b]
            yb = y_2d[pick].ravel()
            ab = a_2d[pick].ravel()
            try:
                boot_a[idx_b] = float(metric_fn(yb, ab))
            except ValueError:
                boot_a[idx_b] = np.nan
            if b_2d is not None and boot_b is not None:
                bb = b_2d[pick].ravel()
                try:
                    boot_b[idx_b] = float(metric_fn(yb, bb))
                except ValueError:
                    boot_b[idx_b] = np.nan
    else:
        for idx_b in range(n_boot):
            pick = draws[idx_b].tolist()
            yb = np.concatenate([y_blocks[i] for i in pick])
            ab = np.concatenate([a_blocks[i] for i in pick])
            try:
                boot_a[idx_b] = float(metric_fn(yb, ab))
            except ValueError:
                boot_a[idx_b] = np.nan
            if b_blocks is not None and boot_b is not None:
                bb = np.concatenate([b_blocks[i] for i in pick])
                try:
                    boot_b[idx_b] = float(metric_fn(yb, bb))
                except ValueError:
                    boot_b[idx_b] = np.nan

    alpha_tail = 0.5 * (1.0 - ci_level)
    q_lo, q_hi = 100.0 * alpha_tail, 100.0 * (1.0 - alpha_tail)
    ci_a_lo, ci_a_hi = np.nanpercentile(boot_a, [q_lo, q_hi]).tolist()

    result: dict[str, Any] = {
        "estimate_a": est_a,
        "ci_low_a": float(ci_a_lo),
        "ci_high_a": float(ci_a_hi),
        "ci95_a": [float(ci_a_lo), float(ci_a_hi)],
        "n_days": n_days,
        "n_boot": int(n_boot),
    }

    if b_arr is not None and boot_b is not None and est_b is not None:
        ci_b_lo, ci_b_hi = np.nanpercentile(boot_b, [q_lo, q_hi]).tolist()
        diff_boot = boot_a - boot_b
        diff_lo, diff_hi = np.nanpercentile(diff_boot, [q_lo, q_hi]).tolist()
        diff_est = float(est_a - est_b)
        result.update(
            {
                "estimate_b": est_b,
                "ci_low_b": float(ci_b_lo),
                "ci_high_b": float(ci_b_hi),
                "ci95_b": [float(ci_b_lo), float(ci_b_hi)],
                "diff_estimate": diff_est,
                "diff_ci95": [float(diff_lo), float(diff_hi)],
                "ci_low": float(diff_lo),
                "ci_high": float(diff_hi),
            }
        )
    else:
        result.update(
            {
                "ci_low": float(ci_a_lo),
                "ci_high": float(ci_a_hi),
            }
        )

    return result


def hln_dm_test(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    h: int = 1,
) -> dict[str, Any]:
    """Harvey-Leybourne-Newbold (1997) modified Diebold-Mariano test (`df = T - 1`)."""
    if h < 1:
        raise ValueError("Forecast horizon h must be >= 1.")
    la = np.asarray(loss_a, dtype=np.float64).ravel()
    lb = np.asarray(loss_b, dtype=np.float64).ravel()
    if la.shape != lb.shape:
        raise ValueError(f"Shape mismatch in hln_dm_test: {la.shape} vs {lb.shape}")
    t_len = int(la.size)
    if t_len <= max(2, h):
        raise ValueError(f"Insufficient time periods T={t_len} for horizon h={h}.")

    d = la - lb
    d_bar = float(np.mean(d))
    d_tilde = d - d_bar

    gamma0 = float(np.dot(d_tilde, d_tilde) / t_len)
    if gamma0 <= 1e-30:
        return {
            "mean_loss_diff": 0.0,
            "dm_stat": 0.0,
            "hln_stat": 0.0,
            "p_value": 1.0,
            "df": t_len - 1,
            "n_periods": t_len,
            "h": int(h),
        }

    lrv = gamma0
    for lag in range(1, h):
        gamma_k = float(np.dot(d_tilde[lag:], d_tilde[:-lag]) / t_len)
        lrv += 2.0 * gamma_k

    # Fallback to Bartlett-weighted non-negative LRV if unwindowed truncated autocovariance <= 0
    if lrv <= 0.0:
        lrv = gamma0
        for lag in range(1, h):
            weight = 1.0 - lag / float(h)
            gamma_k = float(np.dot(d_tilde[lag:], d_tilde[:-lag]) / t_len)
            lrv += 2.0 * weight * gamma_k
        lrv = max(lrv, 1e-30)

    var_dbar = lrv / float(t_len)
    dm_stat = d_bar / math.sqrt(var_dbar)

    hln_num = t_len + 1.0 - 2.0 * h + (h * (h - 1.0)) / float(t_len)
    if hln_num <= 0.0:
        raise ValueError(f"Non-positive HLN small-sample factor for T={t_len}, h={h}.")
    hln_factor = math.sqrt(hln_num / float(t_len))
    hln_stat = float(dm_stat * hln_factor)
    df_t = t_len - 1
    p_val = float(2.0 * stats.t.sf(abs(hln_stat), df=df_t))

    return {
        "mean_loss_diff": d_bar,
        "dm_stat": float(dm_stat),
        "hln_stat": hln_stat,
        "p_value": p_val,
        "df": int(df_t),
        "n_periods": t_len,
        "h": int(h),
    }


def holm_adjust(p_values: Sequence[float] | ArrayLike) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving original index order."""
    raw = [float(p) for p in np.asarray(p_values, dtype=np.float64).ravel().tolist()]
    m = len(raw)
    if m == 0:
        return []
    for p in raw:
        if math.isnan(p) or p < 0.0 or p > 1.0 + 1e-9:
            raise ValueError(f"Invalid p-value in holm_adjust: {p!r}")

    indexed = sorted(enumerate(min(1.0, max(0.0, p)) for p in raw), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * float(m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


__all__ = [
    "compute_ece",
    "day_block_bootstrap_ci",
    "hln_dm_test",
    "holm_adjust",
    "poisson_deviance",
    "poisson_deviance_losses",
]
