"""Section 3.2 (H1b): Cell-FE & Band-Stratified Panel Poisson / NB2 QMLE with Bartlett DK SEs."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from airspace_grid.config import ProjectPaths, utc_now_iso
from airspace_grid.evaluation import holm_adjust
from airspace_grid.grid.freeze import verify_freeze_manifest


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


def driscoll_kraay_bandwidth(n_periods: int) -> int:
    """Pre-registered Bartlett kernel bandwidth `L = max(5, floor(4 * (T / 100)^(2/9)))`."""
    if n_periods < 2:
        raise ValueError("n_periods must be >= 2 for Driscoll-Kraay covariance.")
    return max(5, int(math.floor(4.0 * ((float(n_periods) / 100.0) ** (2.0 / 9.0)))))


def bartlett_driscoll_kraay_meat(
    scores: np.ndarray,
    time_codes: np.ndarray,
    *,
    n_periods: int,
    maxlags: int,
) -> np.ndarray:
    """Compute guaranteed-PSD Bartlett kernel Driscoll-Kraay time-clustered meat matrix `S`."""
    sc = np.asarray(scores, dtype=np.float64)
    tc = np.asarray(time_codes, dtype=np.int64).ravel()
    if sc.ndim != 2 or sc.shape[0] != tc.shape[0]:
        raise ValueError("scores must be (N, k) matching 1D time_codes of length N.")
    if n_periods < 1:
        raise ValueError("n_periods must be >= 1.")

    k_params = sc.shape[1]
    h_mat = np.zeros((n_periods, k_params), dtype=np.float64)
    for j in range(k_params):
        h_mat[:, j] = np.bincount(tc, weights=sc[:, j], minlength=n_periods)

    eff_l = min(max(0, int(maxlags)), n_periods - 1)
    meat = h_mat.T @ h_mat
    for lag in range(1, eff_l + 1):
        weight = 1.0 - float(lag) / float(eff_l + 1)
        gamma = h_mat[lag:].T @ h_mat[:-lag]
        meat = meat + weight * (gamma + gamma.T)

    return 0.5 * (meat + meat.T)


def _encode_chronological_time_codes(
    df: pd.DataFrame,
    time_cols: Sequence[str],
) -> tuple[np.ndarray, int]:
    """Map sorted unique chronological `time_cols` tuples to contiguous integer codes `0..T-1`."""
    if len(time_cols) == 1:
        col = time_cols[0]
        uniq = sorted(df[col].unique().tolist())
        codes = pd.Categorical(df[col], categories=uniq, ordered=True).codes.astype(np.int64)
        return codes, len(uniq)

    t_df = df[list(time_cols)]
    uniq_df = (
        t_df.drop_duplicates().sort_values(list(time_cols), kind="mergesort").reset_index(drop=True)
    )
    uniq_df["_t_code"] = np.arange(len(uniq_df), dtype=np.int64)
    merged = t_df.merge(uniq_df, on=list(time_cols), how="left", sort=False)
    return merged["_t_code"].to_numpy(dtype=np.int64), int(len(uniq_df))


def _format_coef_records(
    terms: Sequence[str],
    beta: np.ndarray,
    cov: np.ndarray,
    df_t: int,
) -> list[dict[str, Any]]:
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stat = np.where(se > 1e-15, beta / np.where(se > 1e-15, se, 1.0), 0.0)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=max(1, df_t))
    t_crit = float(stats.t.ppf(0.975, df=max(1, df_t)))
    ci_lo = beta - t_crit * se
    ci_hi = beta + t_crit * se

    out: list[dict[str, Any]] = []
    for idx, term in enumerate(terms):
        b_i = float(beta[idx])
        lo_i = float(ci_lo[idx])
        hi_i = float(ci_hi[idx])
        out.append(
            {
                "term": str(term),
                "coef": b_i,
                "irr": float(math.exp(max(-20.0, min(20.0, b_i)))),
                "se_dk": float(se[idx]),
                "t_stat_dk": float(t_stat[idx]),
                "p_value_dk": float(p_val[idx]),
                "ci95_low_dk": lo_i,
                "ci95_high_dk": hi_i,
                "irr_ci95_low_dk": float(math.exp(max(-20.0, min(20.0, lo_i)))),
                "irr_ci95_high_dk": float(math.exp(max(-20.0, min(20.0, hi_i)))),
            }
        )
    return out


def fit_cell_fe_poisson_dk(
    df: pd.DataFrame,
    *,
    y_col: str,
    x_cols: Sequence[str],
    entity_col: str = "cell_id",
    time_cols: Sequence[str] = ("date", "window_idx"),
    maxlags: int | None = None,
    ridge: float = 1e-8,
    max_iter: int = 60,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit exact Hausman-Hall-Griliches / Wooldridge (1999) cell-FE Poisson QMLE in O(N*k) RAM.

    Concentrates out all cell fixed effects (`mu_gt = Y_g * exp(x_gt'b) / sum_s exp(x_gs'b)`)
    so zero `N x G` dummy matrices are allocated, and computes exact Schur-complement Bartlett
    Driscoll-Kraay time-clustered standard errors across `time_cols`.
    """
    if not x_cols:
        raise ValueError("x_cols must be non-empty.")

    time_codes_all, n_periods = _encode_chronological_time_codes(df, time_cols)
    lag_l = int(maxlags) if maxlags is not None else driscoll_kraay_bandwidth(n_periods)

    y_all = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(y_all)) or np.any(y_all < 0.0):
        raise ValueError(f"Target {y_col!r} contains NaN or negative counts.")

    ent_cat = pd.Categorical(df[entity_col])
    ent_codes_all = ent_cat.codes.astype(np.int64)
    n_entities_total = int(len(ent_cat.categories))
    ent_totals_all = np.bincount(ent_codes_all, weights=y_all, minlength=n_entities_total)

    pos_entities = np.flatnonzero(ent_totals_all > 0.0)
    if pos_entities.size == 0:
        raise ValueError(f"Target {y_col!r} is identically zero across all entities.")

    # Remap positive-sum entities to 0..G_pos-1 (conditional FE drops all-zero outcome entities)
    remap = np.full(n_entities_total, -1, dtype=np.int64)
    remap[pos_entities] = np.arange(pos_entities.size, dtype=np.int64)
    mapped_codes = remap[ent_codes_all]
    keep_mask = mapped_codes >= 0

    g_codes = mapped_codes[keep_mask]
    y = y_all[keep_mask]
    t_codes = time_codes_all[keep_mask]
    y_g = ent_totals_all[pos_entities]
    n_entities_pos = int(pos_entities.size)
    n_eff = int(y.size)
    k_params = len(x_cols)

    if n_eff <= k_params + n_entities_pos:
        raise ValueError(
            f"Insufficient effective degrees of freedom: n_eff={n_eff} <= "
            f"k_params + n_entities_pos = {k_params + n_entities_pos}."
        )

    x_mat = np.column_stack(
        [
            pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)[keep_mask]
            for col in x_cols
        ]
    )

    def _eval_obj_mu(b_vec: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x_mat @ b_vec
        m_g = np.full(n_entities_pos, -np.inf, dtype=np.float64)
        np.maximum.at(m_g, g_codes, eta)
        shifted = np.clip(eta - m_g[g_codes], -500.0, 50.0)
        exp_eta = np.exp(shifted)
        s_g = np.bincount(g_codes, weights=exp_eta, minlength=n_entities_pos)
        s_g_safe = np.maximum(s_g, 1e-300)
        mu_vec = y_g[g_codes] * (exp_eta / s_g_safe[g_codes])
        ll_c = float(
            np.dot(y, eta)
            - np.dot(y_g, m_g + np.log(s_g_safe))
            - 0.5 * ridge * float(np.dot(b_vec, b_vec))
        )
        return ll_c, mu_vec

    beta = np.zeros(k_params, dtype=np.float64)
    ll_curr, mu = _eval_obj_mu(beta)
    converged = False
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        x_bar_g = np.column_stack(
            [
                np.bincount(g_codes, weights=mu * x_mat[:, j], minlength=n_entities_pos) / y_g
                for j in range(k_params)
            ]
        )
        x_tilde = x_mat - x_bar_g[g_codes]
        resid = y - mu
        grad = (x_tilde.T @ resid) - ridge * beta
        bread = (x_tilde.T @ (mu[:, None] * x_tilde)) + max(ridge, 1e-12) * np.eye(k_params)

        try:
            step = np.linalg.solve(bread, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(bread, grad, rcond=None)[0]

        max_step = float(np.max(np.abs(step)))
        if max_step > 2.0:
            step = step * (2.0 / max_step)

        step_scale = 1.0
        ll_next = ll_curr
        mu_next = mu
        beta_next = beta
        for _ in range(25):
            cand = beta + step_scale * step
            cand_ll, cand_mu = _eval_obj_mu(cand)
            if math.isfinite(cand_ll) and cand_ll >= ll_curr - 1e-9:
                beta_next = cand
                ll_next = cand_ll
                mu_next = cand_mu
                break
            step_scale *= 0.5

        delta = float(np.max(np.abs(beta_next - beta)))
        beta = beta_next
        ll_curr = ll_next
        mu = mu_next
        if delta < tol:
            converged = True
            break

    # Final exact concentrated projection & Bartlett Driscoll-Kraay sandwich
    x_bar_g = np.column_stack(
        [
            np.bincount(g_codes, weights=mu * x_mat[:, j], minlength=n_entities_pos) / y_g
            for j in range(k_params)
        ]
    )
    x_tilde = x_mat - x_bar_g[g_codes]
    resid = y - mu
    bread = (x_tilde.T @ (mu[:, None] * x_tilde)) + (
        ridge * np.eye(k_params) if ridge > 0.0 else 0.0
    )
    try:
        bread_inv = np.linalg.inv(bread)
    except np.linalg.LinAlgError:
        bread_inv = np.linalg.pinv(bread)

    scores = x_tilde * resid[:, None]
    meat = bartlett_driscoll_kraay_meat(scores, t_codes, n_periods=n_periods, maxlags=lag_l)
    dof_scale = (float(n_eff) / max(1.0, float(n_eff - k_params - n_entities_pos))) * (
        float(n_periods) / max(1.0, float(n_periods - 1))
    )
    raw_cov = dof_scale * (bread_inv @ meat @ bread_inv)
    cov = 0.5 * (raw_cov + raw_cov.T)
    df_t = max(1, n_periods - 1)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # Pseudo-R2 relative to cell-FE-only baseline beta=0
    ll_null, _ = _eval_obj_mu(np.zeros(k_params, dtype=np.float64))
    pseudo_r2 = float(1.0 - (ll_curr / ll_null)) if ll_null < 0.0 else float("nan")

    return {
        "estimator": "cell_fe_poisson_qmle_driscoll_kraay",
        "y_col": y_col,
        "x_cols": list(x_cols),
        "beta": beta,
        "se": se,
        "cov": cov,
        "coefficients": _format_coef_records(x_cols, beta, cov, df_t=df_t),
        "n_obs_total": int(len(df)),
        "n_obs_effective": n_eff,
        "n_entities_total": n_entities_total,
        "n_entities_effective": n_entities_pos,
        "n_periods": n_periods,
        "df_t": df_t,
        "bartlett_bandwidth_L": lag_l,
        "concentrated_llf": ll_curr,
        "concentrated_llf_null": ll_null,
        "within_pseudo_r2": pseudo_r2,
        "converged": converged,
        "n_iter": n_iter,
    }


def _estimate_nb2_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    mu_s = np.maximum(mu, 1e-8)
    msq = mu_s**2
    denom = float(np.dot(msq, msq))
    if denom <= 1e-12:
        return 0.25
    numer = float(np.dot((y - mu_s) ** 2 - y, msq))
    return float(min(10.0, max(0.01, numer / denom)))


def fit_pooled_count_qmle_dk(
    df: pd.DataFrame,
    *,
    y_col: str,
    x_cols: Sequence[str],
    family: str = "poisson",
    offset_col: str | None = None,
    time_cols: Sequence[str] = ("date", "window_idx"),
    maxlags: int | None = None,
    alpha: float | None = None,
    ridge: float = 1e-8,
    max_iter: int = 60,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit pooled log-link Poisson or NB2 count QMLE with Bartlett Driscoll-Kraay time SEs."""
    if family not in ("poisson", "nb2"):
        raise ValueError(f"Unsupported count family: {family!r}")

    t_codes, n_periods = _encode_chronological_time_codes(df, time_cols)
    lag_l = int(maxlags) if maxlags is not None else driscoll_kraay_bandwidth(n_periods)

    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
    n_obs = int(y.size)
    offset = (
        pd.to_numeric(df[offset_col], errors="coerce").to_numpy(dtype=np.float64)
        if offset_col is not None
        else np.zeros(n_obs, dtype=np.float64)
    )
    terms = ["const", *x_cols]
    x_mat = np.column_stack(
        [
            np.ones(n_obs, dtype=np.float64),
            *[pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in x_cols],
        ]
    )
    k_params = len(terms)
    pen_diag = np.array([0.0, *([ridge] * len(x_cols))], dtype=np.float64)

    def _solve_log_link(alpha_disp: float) -> tuple[np.ndarray, np.ndarray, bool, int]:
        b = np.zeros(k_params, dtype=np.float64)
        mean_y = max(float(np.mean(y)), 1e-6)
        b[0] = math.log(mean_y) - float(np.mean(offset))
        conv = False
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            eta = np.clip(offset + x_mat @ b, -25.0, 15.0)
            mu_v = np.exp(eta)
            denom = 1.0 + alpha_disp * mu_v if alpha_disp > 0.0 else np.ones_like(mu_v)
            w_v = mu_v / denom
            grad_v = (x_mat.T @ ((y - mu_v) / denom)) - pen_diag * b
            bread_v = (x_mat.T @ (w_v[:, None] * x_mat)) + np.diag(np.maximum(pen_diag, 1e-12))
            try:
                step = np.linalg.solve(bread_v, grad_v)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(bread_v, grad_v, rcond=None)[0]
            m_step = float(np.max(np.abs(step)))
            if m_step > 1.5:
                step = step * (1.5 / m_step)
            b_next = b + step
            if float(np.max(np.abs(b_next - b))) < tol:
                b = b_next
                conv = True
                break
            b = b_next
        eta_f = np.clip(offset + x_mat @ b, -25.0, 15.0)
        return b, np.exp(eta_f), conv, iters

    if family == "poisson":
        alpha_val = 0.0
        beta, mu, converged, n_iter = _solve_log_link(0.0)
    else:
        if alpha is None:
            _, mu_init, _, _ = _solve_log_link(0.0)
            alpha_val = _estimate_nb2_alpha(y, mu_init)
        else:
            alpha_val = float(alpha)
        beta, mu, converged, n_iter = _solve_log_link(alpha_val)

    denom = 1.0 + alpha_val * mu if alpha_val > 0.0 else np.ones_like(mu)
    w_vec = mu / denom
    bread = (x_mat.T @ (w_vec[:, None] * x_mat)) + np.diag(pen_diag)
    bread_inv = np.linalg.pinv(bread, rcond=1e-10)

    scores = x_mat * ((y - mu) / denom)[:, None]
    meat = bartlett_driscoll_kraay_meat(scores, t_codes, n_periods=n_periods, maxlags=lag_l)
    dof_scale = (float(n_obs) / max(1.0, float(n_obs - k_params))) * (
        float(n_periods) / max(1.0, float(n_periods - 1))
    )
    raw_cov = dof_scale * (bread_inv @ meat @ bread_inv)
    cov = 0.5 * (raw_cov + raw_cov.T)
    df_t = max(1, n_periods - 1)

    return {
        "estimator": f"pooled_{family}_qmle_driscoll_kraay",
        "family": family,
        "alpha_dispersion": alpha_val,
        "y_col": y_col,
        "x_cols": terms,
        "beta": beta,
        "cov": cov,
        "coefficients": _format_coef_records(terms, beta, cov, df_t=df_t),
        "n_obs": n_obs,
        "n_periods": n_periods,
        "df_t": df_t,
        "bartlett_bandwidth_L": lag_l,
        "converged": converged,
        "n_iter": n_iter,
    }


def run_h1b_trajair_panel_econometrics(paths: ProjectPaths) -> dict[str, Any]:
    """Execute Section 3.2 (H1b) KBTP 3D panel Poisson / NB2 econometrics with Bartlett DK SEs."""
    verify_freeze_manifest(paths.frozen_dir)
    paths.ensure_dirs()

    needed_cols = [
        "cell_id",
        "iz",
        "band_label",
        "is_terminal_approach_cell",
        "date",
        "day_idx",
        "split",
        "window_idx",
        "flow_t",
        "flow_lag1",
        "flow_lag2",
        "flow_lag3",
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
    raw_df = pd.read_parquet(paths.frozen_dir / "trajair_3d_panel.parquet", columns=needed_cols)
    panel = raw_df.loc[raw_df["has_valid_target"].astype(bool)].copy().reset_index(drop=True)
    del raw_df

    w_along = panel["wind_along_ms_t"].to_numpy(dtype=np.float64)
    w_cross = panel["wind_cross_ms_t"].to_numpy(dtype=np.float64)
    w_gust = panel["wind_gust_ms_t"].to_numpy(dtype=np.float64)
    sustained = np.hypot(w_along, w_cross)
    panel["wind_gust_excess_ms_t"] = np.maximum(0.0, w_gust - sustained)
    panel["band_L2_350_650m"] = (panel["iz"] == 1).astype(np.float64)
    panel["band_L3_650_1200m"] = (panel["iz"] == 2).astype(np.float64)
    panel["band_upper_ge_350m"] = (panel["iz"] >= 1).astype(np.float64)
    panel["is_terminal_approach_num"] = panel["is_terminal_approach_cell"].astype(np.float64)

    # Descriptive vertical band summary
    band_stats: dict[str, Any] = {}
    for iz_val in sorted(panel["iz"].unique().tolist()):
        sub_b = panel.loc[panel["iz"] == iz_val]
        blab = str(sub_b["band_label"].iloc[0])
        band_stats[f"iz_{iz_val}_{blab}"] = {
            "n_obs": int(len(sub_b)),
            "y_flow_sum": float(sub_b["y_flow"].sum()),
            "y_flow_mean": float(sub_b["y_flow"].mean()),
            "y_hazard_sum": int(sub_b["y_hazard"].sum()),
            "y_hazard_rate": float(sub_b["y_hazard"].mean()),
        }

    flow_fe_cols = [
        "abs_wind_cross_ms_t",
        "wind_gust_excess_ms_t",
        "wind_along_ms_t",
        "visibility_sm_t",
        "neighbor_inflow_t",
        "flow_t",
        "flow_lag1",
        "flow_lag2",
        "flow_lag3",
    ]
    hazard_fe_cols = [
        "abs_wind_cross_ms_t",
        "wind_gust_excess_ms_t",
        "wind_along_ms_t",
        "visibility_sm_t",
        "neighbor_inflow_t",
        "flow_t",
        "flow_lag1",
        "hazard_t",
    ]

    # 1. Primary Full-Panel Cell-FE Poisson QMLE with Bartlett Driscoll-Kraay SEs
    full_fe_flow = fit_cell_fe_poisson_dk(
        panel,
        y_col="y_flow",
        x_cols=flow_fe_cols,
        entity_col="cell_id",
        time_cols=("date", "window_idx"),
    )
    full_fe_hazard = fit_cell_fe_poisson_dk(
        panel,
        y_col="y_hazard",
        x_cols=hazard_fe_cols,
        entity_col="cell_id",
        time_cols=("date", "window_idx"),
    )

    # 2. Pooled Vertical-Band Poisson QMLE with Bartlett Driscoll-Kraay SEs
    pooled_band_flow_cols = [
        "band_L2_350_650m",
        "band_L3_650_1200m",
        "is_terminal_approach_num",
        *flow_fe_cols,
    ]
    pooled_band_flow = fit_pooled_count_qmle_dk(
        panel,
        y_col="y_flow",
        x_cols=pooled_band_flow_cols,
        family="poisson",
        time_cols=("date", "window_idx"),
    )
    pooled_band_hazard_cols = [
        "band_upper_ge_350m",
        "is_terminal_approach_num",
        *hazard_fe_cols,
    ]
    pooled_band_hazard = fit_pooled_count_qmle_dk(
        panel,
        y_col="y_hazard",
        x_cols=pooled_band_hazard_cols,
        family="poisson",
        time_cols=("date", "window_idx"),
    )

    # 3. Active-Neighborhood Panel Negative Binomial (NB2) & Cell-FE Poisson QMLE
    active_panel = panel.loc[panel["has_active_neighborhood"].astype(bool)].reset_index(drop=True)
    active_nb2_flow = fit_pooled_count_qmle_dk(
        active_panel,
        y_col="y_flow",
        x_cols=pooled_band_flow_cols,
        family="nb2",
        time_cols=("date", "window_idx"),
    )
    active_nb2_hazard = fit_pooled_count_qmle_dk(
        active_panel,
        y_col="y_hazard",
        x_cols=pooled_band_hazard_cols,
        family="nb2",
        time_cols=("date", "window_idx"),
    )
    active_fe_flow = fit_cell_fe_poisson_dk(
        active_panel,
        y_col="y_flow",
        x_cols=flow_fe_cols,
        entity_col="cell_id",
        time_cols=("date", "window_idx"),
    )

    # 4. Altitude-Band-Stratified Cell-FE Poisson QMLE (L1, L2, L3) & Train-only sensitivity
    band_strat_flow: dict[str, Any] = {}
    for iz_val in sorted(panel["iz"].unique().tolist()):
        sub_iz = panel.loc[panel["iz"] == iz_val].reset_index(drop=True)
        if float(sub_iz["y_flow"].sum()) > 0.0 and int(sub_iz["cell_id"].nunique()) >= 1:
            blab = str(sub_iz["band_label"].iloc[0])
            band_strat_flow[f"iz_{iz_val}_{blab}"] = fit_cell_fe_poisson_dk(
                sub_iz,
                y_col="y_flow",
                x_cols=flow_fe_cols,
                entity_col="cell_id",
                time_cols=("date", "window_idx"),
            )

    train_panel = panel.loc[panel["split"] == "train"].reset_index(drop=True)
    train_fe_flow = fit_cell_fe_poisson_dk(
        train_panel,
        y_col="y_flow",
        x_cols=flow_fe_cols,
        entity_col="cell_id",
        time_cols=("date", "window_idx"),
    )

    # 5. Holm-Bonferroni adjustment across pre-specified H1b confirmatory family
    def _get_coef(m_res: dict[str, Any], term: str) -> dict[str, Any]:
        for c in m_res["coefficients"]:
            if c["term"] == term:
                return c
        raise KeyError(f"Term {term!r} not found in {m_res['estimator']}")

    conf_items = [
        ("y_flow:cell_fe:abs_wind_cross_ms_t", full_fe_flow, "abs_wind_cross_ms_t"),
        ("y_flow:cell_fe:wind_gust_excess_ms_t", full_fe_flow, "wind_gust_excess_ms_t"),
        ("y_flow:cell_fe:neighbor_inflow_t", full_fe_flow, "neighbor_inflow_t"),
        ("y_flow:pooled_band:band_L2_350_650m", pooled_band_flow, "band_L2_350_650m"),
        ("y_flow:pooled_band:band_L3_650_1200m", pooled_band_flow, "band_L3_650_1200m"),
        ("y_hazard:cell_fe:abs_wind_cross_ms_t", full_fe_hazard, "abs_wind_cross_ms_t"),
        ("y_hazard:cell_fe:wind_gust_excess_ms_t", full_fe_hazard, "wind_gust_excess_ms_t"),
        ("y_hazard:cell_fe:neighbor_inflow_t", full_fe_hazard, "neighbor_inflow_t"),
        ("y_hazard:pooled_band:band_upper_ge_350m", pooled_band_hazard, "band_upper_ge_350m"),
    ]
    holm_p = holm_adjust([_get_coef(m, t)["p_value_dk"] for _, m, t in conf_items])
    conf_family: list[dict[str, Any]] = []
    for (tid, m, t), ph in zip(conf_items, holm_p, strict=True):
        c = _get_coef(m, t)
        conf_family.append(
            {
                "test_id": tid,
                "estimator": m["estimator"],
                "y_col": m["y_col"],
                "term": t,
                "coef": c["coef"],
                "irr": c["irr"],
                "se_dk": c["se_dk"],
                "t_stat_dk": c["t_stat_dk"],
                "p_value_dk": c["p_value_dk"],
                "p_holm": ph,
                "significant_holm_05": bool(ph < 0.05),
                "ci95_low_dk": c["ci95_low_dk"],
                "ci95_high_dk": c["ci95_high_dk"],
            }
        )

    # Assemble tidy CSV across all specifications
    csv_rows: list[dict[str, Any]] = []
    named_models: list[tuple[str, dict[str, Any]]] = [
        ("full_cell_fe_poisson_y_flow", full_fe_flow),
        ("full_cell_fe_poisson_y_hazard", full_fe_hazard),
        ("pooled_vertical_band_poisson_y_flow", pooled_band_flow),
        ("pooled_vertical_band_poisson_y_hazard", pooled_band_hazard),
        ("active_corridor_nb2_y_flow", active_nb2_flow),
        ("active_corridor_nb2_y_hazard", active_nb2_hazard),
        ("active_corridor_cell_fe_poisson_y_flow", active_fe_flow),
        ("train_only_cell_fe_poisson_y_flow", train_fe_flow),
        *[(f"band_stratified_cell_fe_y_flow_{k}", v) for k, v in band_strat_flow.items()],
    ]
    for spec_name, m_dict in named_models:
        n_used = m_dict.get("n_obs_effective", m_dict.get("n_obs"))
        for c in m_dict["coefficients"]:
            csv_rows.append(
                {
                    "specification": spec_name,
                    "estimator": m_dict["estimator"],
                    "y_col": m_dict["y_col"],
                    "n_obs_used": n_used,
                    "n_periods": m_dict["n_periods"],
                    "bartlett_bandwidth_L": m_dict["bartlett_bandwidth_L"],
                    "term": c["term"],
                    "coef": c["coef"],
                    "irr": c["irr"],
                    "se_dk": c["se_dk"],
                    "t_stat_dk": c["t_stat_dk"],
                    "p_value_dk": c["p_value_dk"],
                    "ci95_low_dk": c["ci95_low_dk"],
                    "ci95_high_dk": c["ci95_high_dk"],
                }
            )
    pd.DataFrame(csv_rows).to_csv(paths.tables_dir / "h1b_panel_econometrics.csv", index=False)

    def _serialize_model(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if k not in ("beta", "se", "cov")}

    payload = _clean_for_json(
        {
            "schema_version": "1.0",
            "hypothesis": "H1b",
            "generated_at_utc": utc_now_iso(),
            "scope_note": (
                "Associational panel count econometrics on KBTP 3D route-grid occupancy and "
                "co-occupancy conflict counts with Bartlett Driscoll-Kraay time-clustered SEs; "
                "no causal claims."
            ),
            "sample_summary": {
                "valid_panel_rows": int(len(panel)),
                "active_corridor_rows": int(len(active_panel)),
                "train_valid_rows": int(len(train_panel)),
                "n_cells": int(panel["cell_id"].nunique()),
                "n_days": int(panel["date"].nunique()),
                "vertical_band_breakdown": band_stats,
            },
            "primary_models": {
                "full_cell_fe_poisson_y_flow": _serialize_model(full_fe_flow),
                "full_cell_fe_poisson_y_hazard": _serialize_model(full_fe_hazard),
                "pooled_vertical_band_poisson_y_flow": _serialize_model(pooled_band_flow),
                "pooled_vertical_band_poisson_y_hazard": _serialize_model(pooled_band_hazard),
            },
            "active_corridor_models": {
                "active_nb2_y_flow": _serialize_model(active_nb2_flow),
                "active_nb2_y_hazard": _serialize_model(active_nb2_hazard),
                "active_cell_fe_poisson_y_flow": _serialize_model(active_fe_flow),
            },
            "band_stratified_cell_fe_y_flow": {
                k: _serialize_model(v) for k, v in band_strat_flow.items()
            },
            "sensitivities": {
                "train_only_cell_fe_poisson_y_flow": _serialize_model(train_fe_flow),
            },
            "confirmatory_family_holm": conf_family,
        }
    )

    (paths.metrics_dir / "h1b_econometrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


__all__ = [
    "bartlett_driscoll_kraay_meat",
    "driscoll_kraay_bandwidth",
    "fit_cell_fe_poisson_dk",
    "fit_pooled_count_qmle_dk",
    "run_h1b_trajair_panel_econometrics",
]
