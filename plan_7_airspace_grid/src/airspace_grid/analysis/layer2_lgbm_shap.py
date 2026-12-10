"""Section 3.2 (H2 CPU): Persistence, Panel GLM, Val-OOF Calibrated Global LightGBM & TreeSHAP."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from airspace_grid.config import RANDOM_SEED, ProjectPaths, utc_now_iso
from airspace_grid.evaluation import (
    compute_ece,
    hln_dm_test,
    holm_adjust,
    poisson_deviance,
    poisson_deviance_losses,
)
from airspace_grid.grid.freeze import verify_freeze_manifest

LGBM_FEATURE_COLUMNS: tuple[str, ...] = (
    "flow_t",
    "flow_lag1",
    "flow_lag2",
    "flow_lag3",
    "flow_roll4_mean_t",
    "aircraft_seconds_t",
    "mean_speed_ms_t",
    "heading_dispersion_t",
    "hazard_t",
    "neighbor_inflow_t",
    "flow_x_neighbor_inflow_t",
    "wind_along_ms_t",
    "wind_cross_ms_t",
    "abs_wind_cross_ms_t",
    "wind_gust_ms_t",
    "wind_gust_excess_ms_t",
    "visibility_sm_t",
    "ix",
    "iy",
    "iz",
    "is_terminal_approach_num",
    "has_active_neighborhood_num",
    "window_idx",
    "hour_of_day",
    "cell_train_mean_flow",
    "cell_train_max_flow",
    "cell_train_hazard_rate",
)


def _clean_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _fit_platt_logit_fn(y_tr: np.ndarray, p_tr: np.ndarray, seed: int) -> Any:
    pos_sum = int(np.sum(y_tr == 1))
    if pos_sum == 0 or pos_sum == int(y_tr.size):
        const_p = float(np.clip(np.mean(y_tr), 1e-7, 1.0 - 1e-7))
        return lambda p_new: np.full(len(p_new), const_p, dtype=np.float64)
    z_tr = _safe_logit(p_tr).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", max_iter=300, random_state=seed)
    lr.fit(z_tr, y_tr.astype(np.int64))
    return lambda p_new: lr.predict_proba(_safe_logit(p_new).reshape(-1, 1))[:, 1]


def _fit_isotonic_fn(y_tr: np.ndarray, p_tr: np.ndarray) -> Any:
    pos_sum = int(np.sum(y_tr == 1))
    if pos_sum == 0 or pos_sum == int(y_tr.size):
        const_p = float(np.clip(np.mean(y_tr), 1e-7, 1.0 - 1e-7))
        return lambda p_new: np.full(len(p_new), const_p, dtype=np.float64)
    iso = IsotonicRegression(y_min=1e-7, y_max=1.0 - 1e-7, out_of_bounds="clip")
    iso.fit(np.asarray(p_tr, dtype=np.float64), y_tr.astype(np.float64))
    return lambda p_new: np.asarray(
        iso.predict(np.asarray(p_new, dtype=np.float64)), dtype=np.float64
    )


def _make_l2_logistic_regression(
    *,
    alpha: float = 0.01,
    solver: str = "lbfgs",
    max_iter: int = 300,
    random_state: int | None = RANDOM_SEED,
    cls: type[Any] = LogisticRegression,
) -> Any:
    """Instantiate L2 LogisticRegression compatibly across scikit-learn 1.5-1.8 (C) and 1.9+."""
    params = inspect.signature(cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "solver": solver,
        "max_iter": max_iter,
        "random_state": random_state,
    }
    if "alpha" in params:
        kwargs["alpha"] = float(alpha)
    else:
        kwargs["C"] = 1.0 / max(float(alpha), 1e-12)
    return cls(**kwargs)


def fit_val_oof_calibrator(
    y_val: np.ndarray,
    p_val_raw: np.ndarray,
    val_day_ids: Sequence[Any] | np.ndarray,
    *,
    n_blocks: int = 4,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fit 4-block chronological OOF probability calibration strictly inside `Val` (never `Test`).

    Compares Platt scaling (on log-odds) vs Isotonic regression across 4 contiguous chronological
    day blocks of `Val`, selects the winner strictly on `Val` OOF Brier score (ECE tie-breaker),
    and freezes the full-`Val` winner for single-shot `Test` evaluation.
    """
    yv = np.asarray(y_val, dtype=np.int64).ravel()
    pv = np.clip(np.asarray(p_val_raw, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
    days = np.asarray(val_day_ids)
    if yv.shape != pv.shape or yv.shape[0] != days.shape[0]:
        raise ValueError("y_val, p_val_raw, and val_day_ids must share identical length.")

    sorted_days = np.unique(days)
    eff_blocks = min(max(2, int(n_blocks)), int(sorted_days.size))
    if eff_blocks < 2:
        raise ValueError("fit_val_oof_calibrator requires at least 2 distinct validation days.")

    day_chunks = np.array_split(sorted_days, eff_blocks)
    day_to_block: dict[Any, int] = {}
    for b_idx, chunk in enumerate(day_chunks):
        for d in chunk.tolist():
            day_to_block[d] = b_idx
    block_assign = np.array([day_to_block[d] for d in days.tolist()], dtype=np.int64)

    oof_platt = np.empty_like(pv)
    oof_iso = np.empty_like(pv)
    for b_idx in range(eff_blocks):
        hold_mask = block_assign == b_idx
        fit_mask = ~hold_mask
        platt_fn = _fit_platt_logit_fn(yv[fit_mask], pv[fit_mask], seed=seed)
        iso_fn = _fit_isotonic_fn(yv[fit_mask], pv[fit_mask])
        oof_platt[hold_mask] = platt_fn(pv[hold_mask])
        oof_iso[hold_mask] = iso_fn(pv[hold_mask])

    brier_raw = float(np.mean((yv - pv) ** 2))
    ece_raw = compute_ece(yv, pv, n_bins=10)
    brier_platt = float(np.mean((yv - oof_platt) ** 2))
    ece_platt = compute_ece(yv, oof_platt, n_bins=10)
    brier_iso = float(np.mean((yv - oof_iso) ** 2))
    ece_iso = compute_ece(yv, oof_iso, n_bins=10)

    if (brier_platt < brier_iso - 1e-9) or (
        abs(brier_platt - brier_iso) <= 1e-9 and ece_platt <= ece_iso
    ):
        winner = "platt_logit"
        val_oof_winner = oof_platt
        frozen_predict = _fit_platt_logit_fn(yv, pv, seed=seed)
    else:
        winner = "isotonic"
        val_oof_winner = oof_iso
        frozen_predict = _fit_isotonic_fn(yv, pv)

    return {
        "winner_method": winner,
        "n_blocks": eff_blocks,
        "val_oof_pred": val_oof_winner,
        "val_oof_platt": oof_platt,
        "val_oof_isotonic": oof_iso,
        "val_block_assignment": block_assign,
        "val_oof_metrics": {
            "raw": {"brier": brier_raw, "ece_10bin": ece_raw},
            "platt_logit": {"brier": brier_platt, "ece_10bin": ece_platt},
            "isotonic": {"brier": brier_iso, "ece_10bin": ece_iso},
        },
        "predict": frozen_predict,
    }


def _select_stratified_train_background(
    X_train: pd.DataFrame,
    train_active_mask: np.ndarray,
    *,
    n_background: int,
    seed: int,
) -> pd.DataFrame:
    """Draw `n_background` rows strictly from `X_train`, stratified across active/inactive cells."""
    n_total = len(X_train)
    target_n = min(int(n_background), n_total)
    if target_n == n_total:
        return X_train.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    act_mask = np.asarray(train_active_mask, dtype=bool)
    act_idx = np.flatnonzero(act_mask)
    inact_idx = np.flatnonzero(~act_mask)

    half_act = min(target_n // 2, int(act_idx.size))
    half_inact = min(target_n - half_act, int(inact_idx.size))
    if half_act + half_inact < target_n:
        if int(act_idx.size) > half_act:
            half_act = min(int(act_idx.size), target_n - half_inact)
        elif int(inact_idx.size) > half_inact:
            half_inact = min(int(inact_idx.size), target_n - half_act)

    picked: list[int] = []
    if half_act > 0:
        picked.extend(rng.choice(act_idx, size=half_act, replace=False).tolist())
    if half_inact > 0:
        picked.extend(rng.choice(inact_idx, size=half_inact, replace=False).tolist())
    picked.sort()
    return X_train.iloc[picked].copy().reset_index(drop=True)


def _select_day_stratified_explain_rows(
    X_test_active: pd.DataFrame,
    test_day_ids: np.ndarray | None,
    *,
    max_explain_rows: int,
    seed: int,
) -> pd.DataFrame:
    """Select up to `max_explain_rows` Test active-corridor rows stratified across Test days."""
    n_act = len(X_test_active)
    if n_act <= max_explain_rows:
        return X_test_active.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    if test_day_ids is None:
        picks = np.sort(rng.choice(n_act, size=max_explain_rows, replace=False))
        return X_test_active.iloc[picks].copy().reset_index(drop=True)

    days = np.asarray(test_day_ids)
    uniq_days = np.unique(days)
    per_day = max(1, max_explain_rows // int(uniq_days.size))
    chosen: list[int] = []
    chosen_set: set[int] = set()
    for d in uniq_days:
        pool = np.flatnonzero(days == d)
        take = min(per_day, int(pool.size))
        sel = rng.choice(pool, size=take, replace=False).tolist()
        chosen.extend(sel)
        chosen_set.update(sel)

    if len(chosen) < max_explain_rows:
        rem = [i for i in range(n_act) if i not in chosen_set]
        extra = rng.choice(rem, size=max_explain_rows - len(chosen), replace=False).tolist()
        chosen.extend(extra)
    elif len(chosen) > max_explain_rows:
        chosen = chosen[:max_explain_rows]

    chosen.sort()
    return X_test_active.iloc[chosen].copy().reset_index(drop=True)


def compute_treeshap_explanations(
    model: Any,
    X_train: pd.DataFrame,
    train_active_mask: np.ndarray,
    X_test_active: pd.DataFrame,
    *,
    n_background: int = 512,
    max_explain_rows: int = 1024,
    test_day_ids: np.ndarray | None = None,
    seed: int = RANDOM_SEED,
    additivity_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compute interventional TreeSHAP with Train-only background & verify `< 1e-4` additivity."""
    X_bg = _select_stratified_train_background(
        X_train, train_active_mask, n_background=n_background, seed=seed
    ).astype(np.float64)
    X_exp = _select_day_stratified_explain_rows(
        X_test_active, test_day_ids, max_explain_rows=max_explain_rows, seed=seed
    ).astype(np.float64)

    booster = model.booster_ if hasattr(model, "booster_") else model
    masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
    explainer = shap.TreeExplainer(
        booster,
        data=masker,
        feature_perturbation="interventional",
        model_output="raw",
    )
    shap_vals = np.asarray(explainer.shap_values(X_exp, check_additivity=False), dtype=np.float64)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, -1]

    ev_raw = explainer.expected_value
    expected_val = (
        float(ev_raw[-1])
        if isinstance(ev_raw, (list, tuple, np.ndarray)) and np.ndim(ev_raw) > 0
        else float(ev_raw)
    )
    raw_margin = np.asarray(model.predict(X_exp, raw_score=True), dtype=np.float64).ravel()
    reconstructed = expected_val + np.sum(shap_vals, axis=1)
    abs_err = np.abs(reconstructed - raw_margin)
    max_err = float(np.max(abs_err))
    mean_err = float(np.mean(abs_err))
    if max_err >= additivity_tol:
        raise ValueError(
            f"TreeSHAP additivity check failed: max_abs_error={max_err:.3e} >= {additivity_tol:.3e}"
        )

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    mean_signed_shap = np.mean(shap_vals, axis=0)
    total_abs = max(float(np.sum(mean_abs_shap)), 1e-12)
    feat_names = list(X_exp.columns)
    order = np.argsort(-mean_abs_shap)

    importance_rows: list[dict[str, Any]] = []
    for rank_idx, col_idx in enumerate(order.tolist(), start=1):
        f_vals = X_exp.iloc[:, col_idx].to_numpy(dtype=np.float64)
        s_vals = shap_vals[:, col_idx]
        corr_fs = (
            float(np.corrcoef(f_vals, s_vals)[0, 1])
            if float(np.std(f_vals)) > 1e-12 and float(np.std(s_vals)) > 1e-12
            else 0.0
        )
        importance_rows.append(
            {
                "rank": rank_idx,
                "feature": feat_names[col_idx],
                "mean_abs_shap": float(mean_abs_shap[col_idx]),
                "share_of_total_abs_shap": float(mean_abs_shap[col_idx] / total_abs),
                "mean_signed_shap": float(mean_signed_shap[col_idx]),
                "feature_shap_pearson_r": corr_fs,
            }
        )

    return {
        "background_split": "train",
        "explained_split": "test_active_corridor",
        "n_background_rows": int(len(X_bg)),
        "n_explained_rows": int(len(X_exp)),
        "n_test_active_total": int(len(X_test_active)),
        "expected_value_raw_margin": expected_val,
        "max_abs_additivity_error": max_err,
        "mean_abs_additivity_error": mean_err,
        "additivity_verified_lt_1e4": bool(max_err < additivity_tol),
        "feature_importance": importance_rows,
    }


def _fast_day_block_mean_ci(
    per_obs_loss: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
    draws: np.ndarray,
    *,
    sqrt_transform: bool = False,
) -> tuple[float, list[float]]:
    """Exact O(D * n_boot) day-block bootstrap 95% CI for additive mean (or RMSE) losses."""
    point = float(np.mean(per_obs_loss))
    if sqrt_transform:
        point = math.sqrt(max(0.0, point))

    day_counts = np.bincount(day_codes, minlength=n_days).astype(np.float64)
    day_sums = np.bincount(day_codes, weights=per_obs_loss, minlength=n_days)
    # Multiplicity matrix W of shape (n_boot, n_days)
    boot_sums = np.sum(day_sums[draws], axis=1)
    boot_cnts = np.sum(day_counts[draws], axis=1)
    boot_means = boot_sums / np.maximum(boot_cnts, 1.0)
    if sqrt_transform:
        boot_means = np.sqrt(np.maximum(0.0, boot_means))
    lo, hi = np.percentile(boot_means, [2.5, 97.5]).tolist()
    return point, [float(lo), float(hi)]


def _fast_day_block_ece_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
    draws: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, list[float]]:
    """Exact 10-bin ECE day-block bootstrap 95% CI via `(n_days, n_bins)` sufficient statistics."""
    p_c = np.clip(y_prob, 0.0, 1.0)
    point = compute_ece(y_true, p_c, n_bins=n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    b_idx = np.clip(np.digitize(p_c, edges[1:-1], right=True), 0, n_bins - 1)
    joint_idx = day_codes * n_bins + b_idx

    cnt_db = np.bincount(joint_idx, minlength=n_days * n_bins).reshape(n_days, n_bins).astype(float)
    diff_db = np.bincount(joint_idx, weights=(y_true - p_c), minlength=n_days * n_bins).reshape(
        n_days, n_bins
    )
    day_n = np.sum(cnt_db, axis=1)

    # Sum across sampled days per bootstrap draw: shape (n_boot, n_bins)
    boot_diff = np.sum(diff_db[draws], axis=1)
    boot_n = np.maximum(np.sum(day_n[draws], axis=1), 1.0)
    boot_ece = np.sum(np.abs(boot_diff), axis=1) / boot_n
    lo, hi = np.percentile(boot_ece, [2.5, 97.5]).tolist()
    return point, [float(lo), float(hi)]


def _compressed_day_threshold_counts(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress descending score thresholds into <= 2*N_pos + 1 exact `(P, F)` day matrices."""
    y_b = np.asarray(y_true, dtype=np.int64)
    p_f = np.asarray(y_prob, dtype=np.float64)
    order = np.argsort(-p_f, kind="mergesort")
    p_s = p_f[order]
    y_s = y_b[order]
    d_s = day_codes[order]

    # Distinct threshold boundaries
    is_end = np.empty(p_s.size, dtype=bool)
    is_end[:-1] = p_s[:-1] != p_s[1:]
    is_end[-1] = True
    end_idx = np.flatnonzero(is_end)
    start_idx = np.empty_like(end_idx)
    start_idx[0] = 0
    start_idx[1:] = end_idx[:-1] + 1

    # Cumulative day counts to slice any [start, end] range in O(1)
    pos_1hot = np.zeros((p_s.size, n_days), dtype=np.int64)
    neg_1hot = np.zeros((p_s.size, n_days), dtype=np.int64)
    pos_mask = y_s == 1
    pos_1hot[pos_mask, d_s[pos_mask]] = 1
    neg_1hot[~pos_mask, d_s[~pos_mask]] = 1
    csum_pos = np.vstack([np.zeros((1, n_days), dtype=np.int64), np.cumsum(pos_1hot, axis=0)])
    csum_neg = np.vstack([np.zeros((1, n_days), dtype=np.int64), np.cumsum(neg_1hot, axis=0)])

    t_pos = csum_pos[end_idx + 1] - csum_pos[start_idx]
    t_neg = csum_neg[end_idx + 1] - csum_neg[start_idx]
    has_pos = np.sum(t_pos, axis=1) > 0

    # Merge consecutive pure-negative thresholds into a single horizontal ROC / zero-dTP segment
    p_segs: list[np.ndarray] = []
    f_segs: list[np.ndarray] = []
    acc_neg = np.zeros(n_days, dtype=np.int64)
    in_neg_run = False
    for idx_t in range(len(end_idx)):
        if has_pos[idx_t]:
            if in_neg_run:
                p_segs.append(np.zeros(n_days, dtype=np.float64))
                f_segs.append(acc_neg.astype(np.float64))
                acc_neg = np.zeros(n_days, dtype=np.int64)
                in_neg_run = False
            p_segs.append(t_pos[idx_t].astype(np.float64))
            f_segs.append(t_neg[idx_t].astype(np.float64))
        else:
            acc_neg += t_neg[idx_t]
            in_neg_run = True
    if in_neg_run:
        p_segs.append(np.zeros(n_days, dtype=np.float64))
        f_segs.append(acc_neg.astype(np.float64))

    return np.vstack(p_segs), np.vstack(f_segs)


def _fast_day_block_pr_roc_boot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    day_codes: np.ndarray,
    n_days: int,
    w_mat: np.ndarray,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Compute exact PR-AUC & ROC-AUC point estimates and `n_boot` day-block replicates."""
    pos_total = int(np.sum(y_true == 1))
    if pos_total == 0 or pos_total == int(y_true.size):
        nan_vec = np.full(w_mat.shape[1], np.nan, dtype=np.float64)
        return float("nan"), nan_vec, float("nan"), nan_vec

    pr_pt = float(average_precision_score(y_true, y_prob))
    roc_pt = float(roc_auc_score(y_true, y_prob))

    p_mat, f_mat = _compressed_day_threshold_counts(y_true, y_prob, day_codes, n_days)
    # d_tp, d_fp have shape (U_seg, n_boot) where U_seg <= 2 * N_pos + 1
    d_tp = p_mat @ w_mat
    d_fp = f_mat @ w_mat
    tp = np.cumsum(d_tp, axis=0)
    fp = np.cumsum(d_fp, axis=0)
    tot_pos = tp[-1]
    tot_neg = fp[-1]
    valid_b = (tot_pos > 0.0) & (tot_neg > 0.0)

    denom_pr = np.maximum(tp + fp, 1e-12)
    prec = tp / denom_pr
    pr_boot = np.where(
        valid_b,
        np.sum(d_tp * prec, axis=0) / np.maximum(tot_pos, 1.0),
        np.nan,
    )

    tp_prev = np.vstack([np.zeros((1, w_mat.shape[1]), dtype=np.float64), tp[:-1]])
    trap_num = np.sum(d_fp * 0.5 * (tp_prev + tp), axis=0)
    roc_boot = np.where(
        valid_b,
        trap_num / np.maximum(tot_pos * tot_neg, 1.0),
        np.nan,
    )
    return pr_pt, pr_boot, roc_pt, roc_boot


def _evaluate_scope_metrics(
    sub_df: pd.DataFrame,
    *,
    scope_name: str,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all y_flow and y_hazard models on `sub_df` with day-block CIs and h=1 HLN-DM."""
    y_flow = sub_df["y_flow"].to_numpy(dtype=np.float64)
    y_haz = sub_df["y_hazard"].to_numpy(dtype=np.int64)
    days = sub_df["date"].to_numpy()
    uniq_days = np.unique(days)
    n_days = int(uniq_days.size)
    day_codes = pd.Categorical(days, categories=uniq_days, ordered=True).codes.astype(np.int64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    w_mat = np.zeros((n_days, n_boot), dtype=np.float64)
    for b_i in range(n_boot):
        w_mat[:, b_i] = np.bincount(draws[b_i], minlength=n_days)

    flow_models = [
        ("persistence", sub_df["y_flow_hat_persistence"].to_numpy(dtype=np.float64)),
        ("panel_glm", sub_df["y_flow_hat_glm"].to_numpy(dtype=np.float64)),
        ("global_lightgbm", sub_df["y_flow_hat_lgbm"].to_numpy(dtype=np.float64)),
    ]
    hazard_models = [
        ("persistence", sub_df["p_hazard_persistence"].to_numpy(dtype=np.float64)),
        ("panel_glm", sub_df["p_hazard_glm"].to_numpy(dtype=np.float64)),
        ("global_lightgbm_raw", sub_df["p_hazard_lgbm_raw"].to_numpy(dtype=np.float64)),
        ("global_lightgbm_calibrated", sub_df["p_hazard_lgbm_cal"].to_numpy(dtype=np.float64)),
    ]

    flow_summary: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for m_name, pred in flow_models:
        dev_losses = poisson_deviance_losses(y_flow, pred)
        sq_losses = (y_flow - pred) ** 2
        abs_losses = np.abs(y_flow - pred)
        dev_pt, dev_ci = _fast_day_block_mean_ci(dev_losses, day_codes, n_days, draws)
        rmse_pt, rmse_ci = _fast_day_block_mean_ci(
            sq_losses, day_codes, n_days, draws, sqrt_transform=True
        )
        mae_pt, mae_ci = _fast_day_block_mean_ci(abs_losses, day_codes, n_days, draws)
        # Ensure exact parity with standalone poisson_deviance()
        dev_exact = poisson_deviance(y_flow, pred)
        flow_summary[m_name] = {
            "poisson_deviance": dev_exact,
            "poisson_deviance_ci95": dev_ci,
            "rmse": rmse_pt,
            "rmse_ci95": rmse_ci,
            "mae": mae_pt,
            "mae_ci95": mae_ci,
        }
        table_rows.append(
            {
                "scope": scope_name,
                "target": "y_flow",
                "model": m_name,
                "n_rows": int(len(sub_df)),
                "n_days": n_days,
                "poisson_deviance": dev_exact,
                "poisson_deviance_ci_low": dev_ci[0],
                "poisson_deviance_ci_high": dev_ci[1],
                "rmse": rmse_pt,
                "rmse_ci_low": rmse_ci[0],
                "rmse_ci_high": rmse_ci[1],
                "mae": mae_pt,
                "mae_ci_low": mae_ci[0],
                "mae_ci_high": mae_ci[1],
                "pr_auc": np.nan,
                "pr_auc_ci_low": np.nan,
                "pr_auc_ci_high": np.nan,
                "roc_auc": np.nan,
                "roc_auc_ci_low": np.nan,
                "roc_auc_ci_high": np.nan,
                "brier": np.nan,
                "brier_ci_low": np.nan,
                "brier_ci_high": np.nan,
                "ece_10bin": np.nan,
                "ece_ci_low": np.nan,
                "ece_ci_high": np.nan,
            }
        )

    hazard_summary: dict[str, Any] = {}
    pr_boots: dict[str, np.ndarray] = {}
    for m_name, prob in hazard_models:
        brier_losses = (y_haz.astype(np.float64) - prob) ** 2
        brier_pt, brier_ci = _fast_day_block_mean_ci(brier_losses, day_codes, n_days, draws)
        ece_pt, ece_ci = _fast_day_block_ece_ci(
            y_haz.astype(np.float64), prob, day_codes, n_days, draws, n_bins=10
        )
        pr_pt, pr_boot, roc_pt, roc_boot = _fast_day_block_pr_roc_boot(
            y_haz, prob, day_codes, n_days, w_mat
        )
        pr_boots[m_name] = pr_boot
        pr_ci = (
            np.nanpercentile(pr_boot, [2.5, 97.5]).tolist()
            if not np.all(np.isnan(pr_boot))
            else [float("nan"), float("nan")]
        )
        roc_ci = (
            np.nanpercentile(roc_boot, [2.5, 97.5]).tolist()
            if not np.all(np.isnan(roc_boot))
            else [float("nan"), float("nan")]
        )
        hazard_summary[m_name] = {
            "pr_auc": pr_pt,
            "pr_auc_ci95": [float(pr_ci[0]), float(pr_ci[1])],
            "roc_auc": roc_pt,
            "roc_auc_ci95": [float(roc_ci[0]), float(roc_ci[1])],
            "brier": brier_pt,
            "brier_ci95": brier_ci,
            "ece": ece_pt,
            "ece_ci95": ece_ci,
        }
        table_rows.append(
            {
                "scope": scope_name,
                "target": "y_hazard",
                "model": m_name,
                "n_rows": int(len(sub_df)),
                "n_days": n_days,
                "poisson_deviance": np.nan,
                "poisson_deviance_ci_low": np.nan,
                "poisson_deviance_ci_high": np.nan,
                "rmse": np.nan,
                "rmse_ci_low": np.nan,
                "rmse_ci_high": np.nan,
                "mae": np.nan,
                "mae_ci_low": np.nan,
                "mae_ci_high": np.nan,
                "pr_auc": pr_pt,
                "pr_auc_ci_low": float(pr_ci[0]),
                "pr_auc_ci_high": float(pr_ci[1]),
                "roc_auc": roc_pt,
                "roc_auc_ci_low": float(roc_ci[0]),
                "roc_auc_ci_high": float(roc_ci[1]),
                "brier": brier_pt,
                "brier_ci_low": brier_ci[0],
                "brier_ci_high": brier_ci[1],
                "ece_10bin": ece_pt,
                "ece_ci_low": ece_ci[0],
                "ece_ci_high": ece_ci[1],
            }
        )

    # Paired PR-AUC day-block bootstrap difference CIs (Calibrated LightGBM minus baselines)
    pr_diff_cis: dict[str, Any] = {}
    cal_pr_pt = hazard_summary["global_lightgbm_calibrated"]["pr_auc"]
    cal_pr_b = pr_boots["global_lightgbm_calibrated"]
    for ref_name in ("persistence", "panel_glm"):
        ref_pt = hazard_summary[ref_name]["pr_auc"]
        diff_b = cal_pr_b - pr_boots[ref_name]
        if not np.all(np.isnan(diff_b)):
            d_lo, d_hi = np.nanpercentile(diff_b, [2.5, 97.5]).tolist()
        else:
            d_lo, d_hi = float("nan"), float("nan")
        pr_diff_cis[f"global_lightgbm_calibrated_minus_{ref_name}"] = {
            "diff_pr_auc": float(cal_pr_pt - ref_pt),
            "ci95": [float(d_lo), float(d_hi)],
        }

    # Chronological (date, window_idx) time-series aggregation for h=1 HLN-DM tests
    tw_df = pd.DataFrame(
        {
            "date": sub_df["date"].to_numpy(),
            "window_idx": sub_df["window_idx"].to_numpy(),
            "dev_pers": poisson_deviance_losses(
                y_flow, sub_df["y_flow_hat_persistence"].to_numpy(dtype=np.float64)
            ),
            "dev_glm": poisson_deviance_losses(
                y_flow, sub_df["y_flow_hat_glm"].to_numpy(dtype=np.float64)
            ),
            "dev_lgbm": poisson_deviance_losses(
                y_flow, sub_df["y_flow_hat_lgbm"].to_numpy(dtype=np.float64)
            ),
            "brier_pers": (
                y_haz.astype(np.float64) - sub_df["p_hazard_persistence"].to_numpy(dtype=np.float64)
            )
            ** 2,
            "brier_glm": (
                y_haz.astype(np.float64) - sub_df["p_hazard_glm"].to_numpy(dtype=np.float64)
            )
            ** 2,
            "brier_lgbm_cal": (
                y_haz.astype(np.float64) - sub_df["p_hazard_lgbm_cal"].to_numpy(dtype=np.float64)
            )
            ** 2,
        }
    )
    tw_agg = (
        tw_df.groupby(["date", "window_idx"], sort=True)[
            [
                "dev_pers",
                "dev_glm",
                "dev_lgbm",
                "brier_pers",
                "brier_glm",
                "brier_lgbm_cal",
            ]
        ]
        .mean()
        .reset_index(drop=True)
    )

    dm_entries: list[dict[str, Any]] = []
    for cmp_id, col_a, col_b, loss_label in (
        (
            f"{scope_name}:y_flow:lgbm_vs_persistence_poisson_deviance",
            "dev_lgbm",
            "dev_pers",
            "poisson_deviance",
        ),
        (
            f"{scope_name}:y_flow:lgbm_vs_panel_glm_poisson_deviance",
            "dev_lgbm",
            "dev_glm",
            "poisson_deviance",
        ),
        (
            f"{scope_name}:y_hazard:lgbm_cal_vs_persistence_brier",
            "brier_lgbm_cal",
            "brier_pers",
            "brier",
        ),
        (
            f"{scope_name}:y_hazard:lgbm_cal_vs_panel_glm_brier",
            "brier_lgbm_cal",
            "brier_glm",
            "brier",
        ),
    ):
        dm_res = hln_dm_test(tw_agg[col_a].to_numpy(), tw_agg[col_b].to_numpy(), h=1)
        dm_entries.append(
            {
                "comparison_id": cmp_id,
                "scope": scope_name,
                "loss": loss_label,
                **dm_res,
            }
        )

    scope_payload = {
        "n_rows": int(len(sub_df)),
        "n_days": n_days,
        "positive_hazard_events": int(np.sum(y_haz == 1)),
        "positive_hazard_rate": float(np.mean(y_haz == 1)),
        "mean_y_flow": float(np.mean(y_flow)),
        "y_flow": flow_summary,
        "y_hazard": hazard_summary,
        "pr_auc_paired_diff_ci95": pr_diff_cis,
    }
    return scope_payload, table_rows, dm_entries


def run_h2_cpu_baselines_and_lgbm(
    paths: ProjectPaths,
    *,
    n_boot: int = 1000,
    shap_background_rows: int = 512,
    shap_max_explain_rows: int = 1024,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train & evaluate Persistence, Panel GLM, Val-OOF Calibrated LightGBM & TreeSHAP on KBTP."""
    verify_freeze_manifest(paths.frozen_dir)
    paths.ensure_dirs()

    read_cols = [
        "cell_id",
        "ix",
        "iy",
        "iz",
        "is_terminal_approach_cell",
        "date",
        "day_idx",
        "split",
        "window_idx",
        "hour_of_day",
        "flow_t",
        "flow_lag1",
        "flow_lag2",
        "flow_lag3",
        "aircraft_seconds_t",
        "mean_speed_ms_t",
        "heading_dispersion_t",
        "hazard_t",
        "neighbor_inflow_t",
        "wind_along_ms_t",
        "wind_cross_ms_t",
        "abs_wind_cross_ms_t",
        "wind_gust_ms_t",
        "visibility_sm_t",
        "has_active_neighborhood",
        "y_flow",
        "y_hazard",
        "has_valid_target",
    ]
    raw_df = pd.read_parquet(paths.frozen_dir / "trajair_3d_panel.parquet", columns=read_cols)
    panel = raw_df.loc[raw_df["has_valid_target"].astype(bool)].copy().reset_index(drop=True)
    del raw_df

    # 1. Fit cell-level empirical priors STRICTLY on split == "train"
    train_mask = (panel["split"] == "train").to_numpy()
    val_mask = (panel["split"] == "val").to_numpy()
    test_mask = (panel["split"] == "test").to_numpy()

    train_sub = panel.loc[train_mask]
    global_tr_flow = float(train_sub["y_flow"].mean())
    global_tr_haz = float(train_sub["y_hazard"].mean())

    cell_grp = train_sub.groupby("cell_id", sort=False)
    cell_mean_flow = cell_grp["y_flow"].mean().to_dict()
    cell_max_flow = cell_grp["flow_t"].max().to_dict()
    cell_haz_sum = cell_grp["y_hazard"].sum().to_dict()
    cell_tr_cnt = cell_grp["y_hazard"].count().to_dict()
    cell_haz_rate = {
        cid: float((cell_haz_sum[cid] + 5.0 * global_tr_haz) / (cell_tr_cnt[cid] + 5.0))
        for cid in cell_tr_cnt
    }

    # Empirical Bayes Persistence hazard baseline strictly from Train (cell_id, lag_state)
    lag_state_all = 2 * (panel["hazard_t"].to_numpy(dtype=np.int8) > 0).astype(np.int8) + (
        (
            panel["flow_t"].to_numpy(dtype=np.float32)
            + panel["neighbor_inflow_t"].to_numpy(dtype=np.float32)
        )
        > 0.0
    ).astype(np.int8)
    panel["_lag_state"] = lag_state_all
    tr_cs = (
        panel.loc[train_mask]
        .groupby(["cell_id", "_lag_state"], sort=False)["y_hazard"]
        .agg(["sum", "count"])
        .reset_index()
    )
    cs_rate_lookup: dict[tuple[str, int], float] = {}
    for row in tr_cs.to_dict(orient="records"):
        cid = str(row["cell_id"])
        st = int(row["_lag_state"])
        prior_r = cell_haz_rate.get(cid, global_tr_haz)
        cs_rate_lookup[(cid, st)] = float((row["sum"] + 20.0 * prior_r) / (row["count"] + 20.0))

    cids_series = panel["cell_id"].astype(str)
    panel["cell_train_mean_flow"] = (
        cids_series.map(cell_mean_flow).fillna(global_tr_flow).astype(np.float32)
    )
    panel["cell_train_max_flow"] = cids_series.map(cell_max_flow).fillna(1.0).astype(np.float32)
    panel["cell_train_hazard_rate"] = (
        cids_series.map(cell_haz_rate).fillna(global_tr_haz).astype(np.float32)
    )

    p_haz_pers = np.array(
        [
            cs_rate_lookup.get((cid, int(st)), cell_haz_rate.get(cid, global_tr_haz))
            for cid, st in zip(cids_series.tolist(), lag_state_all.tolist(), strict=True)
        ],
        dtype=np.float32,
    )
    y_flow_pers = panel["flow_t"].to_numpy(dtype=np.float32)

    # 2. Engineer causal <= t features in float32
    sustained_w = np.hypot(
        panel["wind_along_ms_t"].to_numpy(dtype=np.float32),
        panel["wind_cross_ms_t"].to_numpy(dtype=np.float32),
    )
    panel["wind_gust_excess_ms_t"] = np.maximum(
        np.float32(0.0), panel["wind_gust_ms_t"].to_numpy(dtype=np.float32) - sustained_w
    ).astype(np.float32)
    panel["flow_roll4_mean_t"] = (
        0.25
        * (
            panel["flow_t"].to_numpy(dtype=np.float32)
            + panel["flow_lag1"].to_numpy(dtype=np.float32)
            + panel["flow_lag2"].to_numpy(dtype=np.float32)
            + panel["flow_lag3"].to_numpy(dtype=np.float32)
        )
    ).astype(np.float32)
    panel["flow_x_neighbor_inflow_t"] = (
        panel["flow_t"].to_numpy(dtype=np.float32)
        * panel["neighbor_inflow_t"].to_numpy(dtype=np.float32)
    ).astype(np.float32)
    panel["is_terminal_approach_num"] = panel["is_terminal_approach_cell"].astype(np.float32)
    panel["has_active_neighborhood_num"] = panel["has_active_neighborhood"].astype(np.float32)

    # 3. Fit Panel GLM baselines STRICTLY on split == "train"
    w_ang = (2.0 * math.pi * panel["window_idx"].to_numpy(dtype=np.float64)) / 56.0
    glm_raw_mat = np.column_stack(
        [
            np.log1p(panel["flow_t"].to_numpy(dtype=np.float64)),
            np.log1p(panel["flow_lag1"].to_numpy(dtype=np.float64)),
            np.log1p(panel["flow_lag2"].to_numpy(dtype=np.float64)),
            np.log1p(panel["flow_lag3"].to_numpy(dtype=np.float64)),
            np.log1p(panel["aircraft_seconds_t"].to_numpy(dtype=np.float64)),
            panel["mean_speed_ms_t"].to_numpy(dtype=np.float64),
            panel["heading_dispersion_t"].to_numpy(dtype=np.float64),
            panel["hazard_t"].to_numpy(dtype=np.float64),
            np.log1p(panel["neighbor_inflow_t"].to_numpy(dtype=np.float64)),
            panel["wind_along_ms_t"].to_numpy(dtype=np.float64),
            panel["abs_wind_cross_ms_t"].to_numpy(dtype=np.float64),
            panel["wind_gust_excess_ms_t"].to_numpy(dtype=np.float64),
            panel["visibility_sm_t"].to_numpy(dtype=np.float64),
            np.log(panel["cell_train_mean_flow"].to_numpy(dtype=np.float64) + 1e-4),
            np.log(panel["cell_train_hazard_rate"].to_numpy(dtype=np.float64) + 1e-6),
            np.sin(w_ang),
            np.cos(w_ang),
            panel["is_terminal_approach_num"].to_numpy(dtype=np.float64),
            panel["has_active_neighborhood_num"].to_numpy(dtype=np.float64),
            (panel["iz"].to_numpy() == 1).astype(np.float64),
            (panel["iz"].to_numpy() == 2).astype(np.float64),
        ]
    )
    tr_glm_mean = np.mean(glm_raw_mat[train_mask], axis=0)
    tr_glm_std = np.where(
        np.std(glm_raw_mat[train_mask], axis=0) > 1e-8,
        np.std(glm_raw_mat[train_mask], axis=0),
        1.0,
    )
    glm_std_mat = ((glm_raw_mat - tr_glm_mean) / tr_glm_std).astype(np.float64)
    del glm_raw_mat

    y_flow_all = panel["y_flow"].to_numpy(dtype=np.float64)
    y_haz_all = panel["y_hazard"].to_numpy(dtype=np.int64)

    pois_glm = PoissonRegressor(alpha=1e-5, max_iter=300)
    pois_glm.fit(glm_std_mat[train_mask], y_flow_all[train_mask])
    y_flow_glm_val = pois_glm.predict(glm_std_mat[val_mask]).astype(np.float32)
    y_flow_glm_test = pois_glm.predict(glm_std_mat[test_mask]).astype(np.float32)

    if int(np.sum(y_haz_all[train_mask] == 1)) > 0:
        logit_glm = _make_l2_logistic_regression(
            alpha=0.01, solver="lbfgs", max_iter=300, random_state=seed
        )
        logit_glm.fit(glm_std_mat[train_mask], y_haz_all[train_mask])
        p_haz_glm_val = logit_glm.predict_proba(glm_std_mat[val_mask])[:, 1].astype(np.float32)
        p_haz_glm_test = logit_glm.predict_proba(glm_std_mat[test_mask])[:, 1].astype(np.float32)
    else:
        p_haz_glm_val = np.full(int(np.sum(val_mask)), 1e-6, dtype=np.float32)
        p_haz_glm_test = np.full(int(np.sum(test_mask)), 1e-6, dtype=np.float32)
    del glm_std_mat

    # 4. Fit Global LightGBM models STRICTLY on split == "train"
    #    (internal chronological Train-tail early stopping keeps Val 100% untouched)
    col_decimals = {
        "cell_train_hazard_rate": 6,
        "cell_train_mean_flow": 5,
    }
    X_cols_dict: dict[str, np.ndarray] = {}
    for col in LGBM_FEATURE_COLUMNS:
        arr64 = panel[col].to_numpy(dtype=np.float64)
        dec = col_decimals.get(col, 3)
        X_cols_dict[col] = np.round(arr64, decimals=dec).astype(np.float32)
    X_all = pd.DataFrame(X_cols_dict)
    del X_cols_dict
    X_train = X_all.loc[train_mask].reset_index(drop=True)
    X_val = X_all.loc[val_mask].reset_index(drop=True)
    X_test = X_all.loc[test_mask].reset_index(drop=True)
    del X_all

    y_flow_tr = y_flow_all[train_mask]
    y_haz_tr = y_haz_all[train_mask]
    train_dates = panel.loc[train_mask, "date"].to_numpy()
    uniq_tr_dates = np.unique(train_dates)
    min_child = min(50, max(5, len(X_train) // 20))

    if uniq_tr_dates.size >= 6:
        n_hold = max(1, int(uniq_tr_dates.size) // 6)
        inner_val_dates = set(uniq_tr_dates[-n_hold:].tolist())
        inner_val_m = np.array([d in inner_val_dates for d in train_dates.tolist()], dtype=bool)
        inner_tr_m = ~inner_val_m

        probe_reg = lgb.LGBMRegressor(
            objective="poisson",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=8,
            min_child_samples=min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        probe_reg.fit(
            X_train.loc[inner_tr_m],
            y_flow_tr[inner_tr_m],
            eval_set=[(X_train.loc[inner_val_m], y_flow_tr[inner_val_m])],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        best_flow_trees = max(30, int(probe_reg.best_iteration_ or 200))

        if (
            int(np.sum(y_haz_tr[inner_tr_m] == 1)) >= 2
            and int(np.sum(y_haz_tr[inner_val_m] == 1)) >= 1
        ):
            probe_clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=350,
                learning_rate=0.04,
                num_leaves=31,
                max_depth=8,
                min_child_samples=min_child,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=0.1,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=1,
                deterministic=True,
                force_row_wise=True,
                verbose=-1,
            )
            probe_clf.fit(
                X_train.loc[inner_tr_m],
                y_haz_tr[inner_tr_m],
                eval_set=[(X_train.loc[inner_val_m], y_haz_tr[inner_val_m])],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
            best_haz_trees = max(30, int(probe_clf.best_iteration_ or 150))
        else:
            best_haz_trees = 120
    else:
        best_flow_trees = 80
        best_haz_trees = 80

    lgbm_flow = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=best_flow_trees,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=8,
        min_child_samples=min_child,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    lgbm_flow.fit(X_train, y_flow_tr)

    lgbm_hazard = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=best_haz_trees,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=8,
        min_child_samples=min_child,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    lgbm_hazard.fit(X_train, y_haz_tr)

    y_flow_lgbm_val = np.maximum(1e-7, lgbm_flow.predict(X_val)).astype(np.float32)
    y_flow_lgbm_test = np.maximum(1e-7, lgbm_flow.predict(X_test)).astype(np.float32)

    p_haz_lgbm_val_raw = lgbm_hazard.predict_proba(X_val)[:, 1].astype(np.float64)
    p_haz_lgbm_test_raw = lgbm_hazard.predict_proba(X_test)[:, 1].astype(np.float64)

    # 5. 4-Block Chronological OOF Probability Calibration strictly inside Val (Days 78-94)
    val_days_arr = panel.loc[val_mask, "date"].to_numpy()
    cal_res = fit_val_oof_calibrator(
        y_haz_all[val_mask],
        p_haz_lgbm_val_raw,
        val_days_arr,
        n_blocks=4,
        seed=seed,
    )
    p_haz_lgbm_val_cal = np.asarray(cal_res["val_oof_pred"], dtype=np.float32)
    p_haz_lgbm_test_cal = np.asarray(cal_res["predict"](p_haz_lgbm_test_raw), dtype=np.float32)

    # 6. Assemble and persist compact zstd float32 Val & Test prediction Parquets (< 10 MB each)
    def _build_pred_frame(
        mask: np.ndarray,
        yf_glm: np.ndarray,
        yf_lgbm: np.ndarray,
        ph_glm: np.ndarray,
        ph_raw: np.ndarray,
        ph_cal: np.ndarray,
    ) -> pd.DataFrame:
        sub = panel.loc[mask]
        return pd.DataFrame(
            {
                "cell_id": sub["cell_id"].to_numpy(),
                "date": sub["date"].to_numpy(),
                "day_idx": sub["day_idx"].to_numpy(dtype=np.int32),
                "window_idx": sub["window_idx"].to_numpy(dtype=np.int16),
                "iz": sub["iz"].to_numpy(dtype=np.int8),
                "has_active_neighborhood": sub["has_active_neighborhood"].to_numpy(dtype=bool),
                "y_flow": sub["y_flow"].to_numpy(dtype=np.float32),
                "y_flow_hat_persistence": y_flow_pers[mask].astype(np.float32),
                "y_flow_hat_glm": yf_glm.astype(np.float32),
                "y_flow_hat_lgbm": yf_lgbm.astype(np.float32),
                "y_hazard": sub["y_hazard"].to_numpy(dtype=np.int8),
                "p_hazard_persistence": p_haz_pers[mask].astype(np.float32),
                "p_hazard_glm": ph_glm.astype(np.float32),
                "p_hazard_lgbm_raw": ph_raw.astype(np.float32),
                "p_hazard_lgbm_cal": ph_cal.astype(np.float32),
            }
        )

    val_pred_df = _build_pred_frame(
        val_mask,
        y_flow_glm_val,
        y_flow_lgbm_val,
        p_haz_glm_val,
        p_haz_lgbm_val_raw,
        p_haz_lgbm_val_cal,
    )
    test_pred_df = _build_pred_frame(
        test_mask,
        y_flow_glm_test,
        y_flow_lgbm_test,
        p_haz_glm_test,
        p_haz_lgbm_test_raw,
        p_haz_lgbm_test_cal,
    )

    val_pq_path = paths.predictions_dir / "lgbm_val_predictions.parquet"
    test_pq_path = paths.predictions_dir / "lgbm_test_predictions.parquet"
    val_pred_df.to_parquet(val_pq_path, index=False, compression="zstd")
    test_pred_df.to_parquet(test_pq_path, index=False, compression="zstd")

    # 7. Evaluate metrics, 1000-rep day-block bootstrap CIs & h=1 HLN-DM on Full & Active Test
    full_metrics, full_rows, full_dm = _evaluate_scope_metrics(
        test_pred_df, scope_name="full_grid", n_boot=n_boot, seed=seed
    )
    test_active_pred_df = test_pred_df.loc[
        test_pred_df["has_active_neighborhood"].astype(bool)
    ].reset_index(drop=True)
    act_metrics, act_rows, act_dm = _evaluate_scope_metrics(
        test_active_pred_df, scope_name="active_corridor", n_boot=n_boot, seed=seed
    )

    all_dm = [*full_dm, *act_dm]
    dm_holm = holm_adjust([d["p_value"] for d in all_dm])
    for entry, ph in zip(all_dm, dm_holm, strict=True):
        entry["p_holm"] = ph
        entry["significant_holm_05"] = bool(ph < 0.05)

    bench_df = pd.DataFrame([*full_rows, *act_rows])
    bench_df.to_csv(paths.tables_dir / "h2_forecast_benchmark.csv", index=False)

    # 8. Exact Interventional TreeSHAP (512-row Train-only background, additivity verified < 1e-4)
    train_active_mask = panel.loc[train_mask, "has_active_neighborhood"].to_numpy(dtype=bool)
    test_active_mask_local = panel.loc[test_mask, "has_active_neighborhood"].to_numpy(dtype=bool)
    X_test_active = X_test.loc[test_active_mask_local].reset_index(drop=True)
    test_active_days = test_pred_df.loc[test_active_mask_local, "date"].to_numpy()

    shap_flow = compute_treeshap_explanations(
        lgbm_flow,
        X_train,
        train_active_mask,
        X_test_active,
        n_background=shap_background_rows,
        max_explain_rows=shap_max_explain_rows,
        test_day_ids=test_active_days,
        seed=seed,
        additivity_tol=1e-4,
    )
    shap_hazard = compute_treeshap_explanations(
        lgbm_hazard,
        X_train,
        train_active_mask,
        X_test_active,
        n_background=shap_background_rows,
        max_explain_rows=shap_max_explain_rows,
        test_day_ids=test_active_days,
        seed=seed,
        additivity_tol=1e-4,
    )

    shap_csv_rows: list[dict[str, Any]] = []
    for target_name, s_res in (("y_flow", shap_flow), ("y_hazard", shap_hazard)):
        for r in s_res["feature_importance"]:
            shap_csv_rows.append({"target": target_name, **r})
    pd.DataFrame(shap_csv_rows).to_csv(paths.tables_dir / "shap_importance.csv", index=False)

    shap_payload = _clean_for_json(
        {
            "schema_version": "1.0",
            "generated_at_utc": utc_now_iso(),
            "interpretation_boundary": (
                "TreeSHAP values measure predictive feature attribution inside the fitted "
                "Global LightGBM ensembles relative to the 512-row Train-only background "
                "distribution; strictly associational model-behavior summary (zero causal claims)."
            ),
            "y_flow_lgbm_poisson": shap_flow,
            "y_hazard_lgbm_binary": shap_hazard,
        }
    )
    (paths.metrics_dir / "shap_summary.json").write_text(
        json.dumps(shap_payload, indent=2) + "\n", encoding="utf-8"
    )

    h2_payload = _clean_for_json(
        {
            "schema_version": "1.0",
            "hypothesis": "H2_CPU",
            "generated_at_utc": utc_now_iso(),
            "scope_note": (
                "Out-of-sample short-horizon (15-min t+1) 3D route-grid occupancy and proximity "
                "conflict forecasting on KBTP Test Days 95-111; models trained strictly on "
                "Train Days 1-77 and probability-calibrated strictly via 4-block chronological "
                "OOF inside Val Days 78-94."
            ),
            "split_rows": {
                "train_valid_rows": int(np.sum(train_mask)),
                "val_valid_rows": int(np.sum(val_mask)),
                "test_valid_rows": int(np.sum(test_mask)),
                "test_active_corridor_rows": int(len(test_active_pred_df)),
            },
            "lgbm_hyperparameters": {
                "feature_columns": list(LGBM_FEATURE_COLUMNS),
                "flow_n_estimators": best_flow_trees,
                "hazard_n_estimators": best_haz_trees,
                "num_leaves": 31,
                "max_depth": 8,
                "min_child_samples": min_child,
                "random_seed": int(seed),
            },
            "val_oof_calibration": {
                "winner_method": cal_res["winner_method"],
                "n_blocks": cal_res["n_blocks"],
                "val_oof_metrics": cal_res["val_oof_metrics"],
            },
            "test_metrics": {
                "full_grid": full_metrics,
                "active_corridor": act_metrics,
            },
            "hln_dm_tests_holm": all_dm,
            "prediction_artifacts": {
                "val_parquet": str(val_pq_path.relative_to(paths.root)),
                "val_size_bytes": int(val_pq_path.stat().st_size),
                "test_parquet": str(test_pq_path.relative_to(paths.root)),
                "test_size_bytes": int(test_pq_path.stat().st_size),
            },
            "treeshap_additivity": {
                "y_flow_max_abs_error": shap_flow["max_abs_additivity_error"],
                "y_hazard_max_abs_error": shap_hazard["max_abs_additivity_error"],
            },
        }
    )
    (paths.metrics_dir / "h2_cpu_metrics.json").write_text(
        json.dumps(h2_payload, indent=2) + "\n", encoding="utf-8"
    )
    return h2_payload


__all__ = [
    "LGBM_FEATURE_COLUMNS",
    "compute_treeshap_explanations",
    "fit_val_oof_calibrator",
    "run_h2_cpu_baselines_and_lgbm",
]
