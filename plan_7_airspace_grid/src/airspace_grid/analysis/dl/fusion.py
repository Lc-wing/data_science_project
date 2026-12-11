"""Val 4-Block Chronological OOF Meta-Fusion, Temperature Scaling & Unified H2/H3 Table 2."""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge

from airspace_grid.analysis.dl.st_gat import nominal_interval_coverage
from airspace_grid.analysis.layer2_lgbm_shap import (
    _fast_day_block_ece_ci,
    _fast_day_block_mean_ci,
    _fast_day_block_pr_roc_boot,
)
from airspace_grid.config import RANDOM_SEED
from airspace_grid.evaluation import (
    POISSON_MU_FLOOR,
    hln_dm_test,
    holm_adjust,
    poisson_deviance,
    poisson_deviance_losses,
)

MERGE_KEYS: list[str] = ["cell_id", "date", "window_idx"]


def _make_l2_logistic_regression(
    l2_alpha: float = 1.0,
    *,
    max_iter: int = 500,
    seed: int = RANDOM_SEED,
    _cls: Any = LogisticRegression,
) -> Any:
    """Instantiate L2-regularized `LogisticRegression` across `scikit-learn 1.5–1.10+` cleanly.

    - `scikit-learn >= 1.9` introduces `alpha=...` (L2 strength) and deprecates `C=...`.
    - `scikit-learn 1.5–1.8` accepts `C = 1 / alpha` and raises `TypeError` if `alpha` is passed.
    """
    alpha_pos = max(float(l2_alpha), 1e-6)
    params = inspect.signature(_cls).parameters
    kwargs: dict[str, Any] = {}
    if "max_iter" in params:
        kwargs["max_iter"] = int(max_iter)
    if "random_state" in params:
        kwargs["random_state"] = int(seed)
    if "solver" in params:
        kwargs["solver"] = "lbfgs"

    if "alpha" in params:
        kwargs["alpha"] = alpha_pos
        if "l1_ratio" in params:
            kwargs["l1_ratio"] = 0.0
    else:
        kwargs["C"] = 1.0 / alpha_pos
    return _cls(**kwargs)


def fit_temperature_scaler(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit 1-parameter Temperature Scaling (`T > 0`) minimizing binary NLL strictly on `Val`."""
    z = np.asarray(logits_val, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    finite = np.isfinite(z) & np.isfinite(y)
    z, y = z[finite], y[finite]
    if z.size < 10 or np.unique(y).size < 2:
        return 1.0

    def _nll(temp: float) -> float:
        p = np.clip(expit(z / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.10, 25.0), method="bounded")
    return float(res.x) if res.success else 1.0


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Map unconstrained logits to `(0, 1)` probabilities via `sigmoid(logits / T)`."""
    t_safe = max(float(temperature), 1e-3)
    return np.clip(expit(np.asarray(logits, dtype=np.float64) / t_safe), 1e-7, 1.0 - 1e-7)


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def _assign_val_day_blocks(dates: pd.Series, n_blocks: int = 4) -> tuple[np.ndarray, int]:
    uniq_days = np.unique(dates.astype(str).to_numpy())
    eff_blocks = min(max(2, int(n_blocks)), int(uniq_days.size))
    if eff_blocks < 2:
        raise ValueError("Val OOF meta-fusion requires at least 2 distinct validation days.")
    chunks = np.array_split(uniq_days, eff_blocks)
    day_to_blk = {d: b_i for b_i, ch in enumerate(chunks) for d in ch.tolist()}
    assign = np.array([day_to_blk[str(d)] for d in dates.tolist()], dtype=np.int64)
    return assign, eff_blocks


def _oof_platt_calibrate_logits(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    test_logits: np.ndarray,
    block_assign: np.ndarray,
    n_blocks: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrate raw logits strictly via 4-block Val OOF Platt/Temperature scaling."""
    zv = np.asarray(val_logits, dtype=np.float64).ravel()
    yv = np.asarray(y_val, dtype=np.int64).ravel()
    zt = np.asarray(test_logits, dtype=np.float64).ravel()

    temp = fit_temperature_scaler(zv, yv)
    zv_t = (zv / max(temp, 0.2)).reshape(-1, 1)
    zt_t = (zt / max(temp, 0.2)).reshape(-1, 1)

    oof_val = np.empty_like(zv)
    for b_i in range(n_blocks):
        va_m = block_assign == b_i
        tr_m = ~va_m
        if not va_m.any():
            continue
        if np.unique(yv[tr_m]).size < 2:
            oof_val[va_m] = float(np.clip(np.mean(yv[tr_m]), 1e-6, 1.0 - 1e-6))
            continue
        clf = _make_l2_logistic_regression(l2_alpha=1.0, seed=seed)
        clf.fit(zv_t[tr_m], yv[tr_m])
        oof_val[va_m] = np.clip(clf.predict_proba(zv_t[va_m])[:, 1], 1e-7, 1.0 - 1e-7)

    if np.unique(yv).size < 2:
        pred_test = np.full_like(zt, float(np.clip(np.mean(yv), 1e-6, 1.0 - 1e-6)))
    else:
        full_clf = _make_l2_logistic_regression(l2_alpha=1.0, seed=seed)
        full_clf.fit(zv_t, yv)
        pred_test = np.clip(full_clf.predict_proba(zt_t)[:, 1], 1e-7, 1.0 - 1e-7)
    return oof_val, pred_test, temp


def _calibrate_sparse_llm_arm(
    val_base_p: np.ndarray,
    test_base_p: np.ndarray,
    val_llm_raw: np.ndarray,
    test_llm_raw: np.ndarray,
    val_has_llm: np.ndarray,
    test_has_llm: np.ndarray,
    y_val: np.ndarray,
    block_assign: np.ndarray,
    n_blocks: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Calibrate active-anchored LLM log-odds + LGBM prior across all 321,640 grid windows."""
    act_v = val_has_llm > 0.5
    act_t = test_has_llm > 0.5
    if int(np.sum(act_v)) >= 12 and np.unique(y_val[act_v]).size >= 2:
        temp = fit_temperature_scaler(val_llm_raw[act_v], y_val[act_v])
        m_v = float(np.mean(val_llm_raw[act_v]))
        s_v = max(float(np.std(val_llm_raw[act_v])), 1e-6)
    else:
        temp, m_v, s_v = 1.0, 0.0, 1.0

    z_val_std = np.where(act_v, (val_llm_raw - m_v) / (s_v * max(temp, 0.25)), 0.0)
    z_test_std = np.where(act_t, (test_llm_raw - m_v) / (s_v * max(temp, 0.25)), 0.0)

    x_v = np.column_stack([_safe_logit(val_base_p), z_val_std, val_has_llm])
    x_t = np.column_stack([_safe_logit(test_base_p), z_test_std, test_has_llm])

    oof_p = np.empty_like(val_base_p)
    for b_i in range(n_blocks):
        va_m = block_assign == b_i
        tr_m = ~va_m
        if not va_m.any():
            continue
        if np.unique(y_val[tr_m]).size < 2:
            oof_p[va_m] = val_base_p[va_m]
            continue
        clf = _make_l2_logistic_regression(l2_alpha=2.0, seed=seed)
        clf.fit(x_v[tr_m], y_val[tr_m])
        oof_p[va_m] = np.clip(clf.predict_proba(x_v[va_m])[:, 1], 1e-7, 1.0 - 1e-7)

    if np.unique(y_val).size < 2:
        test_p = test_base_p.copy()
    else:
        full_clf = _make_l2_logistic_regression(l2_alpha=2.0, seed=seed)
        full_clf.fit(x_v, y_val)
        test_p = np.clip(full_clf.predict_proba(x_t)[:, 1], 1e-7, 1.0 - 1e-7)

    return oof_p, test_p, z_val_std, z_test_std, temp


def fit_val_oof_meta_fusion(
    *,
    val_lgbm_df: pd.DataFrame,
    test_lgbm_df: pd.DataFrame,
    stgat_1m_val_df: pd.DataFrame | None = None,
    stgat_1m_test_df: pd.DataFrame | None = None,
    stgat_10m_val_df: pd.DataFrame | None = None,
    stgat_10m_test_df: pd.DataFrame | None = None,
    chronos2_val_df: pd.DataFrame | None = None,
    chronos2_test_df: pd.DataFrame | None = None,
    llm_val_scores_df: pd.DataFrame | None = None,
    llm_test_scores_df: pd.DataFrame | None = None,
    n_blocks: int = 4,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fit 4-block chronological `Val` OOF meta-fusion (LGBM + ST-GATv2 + Chronos-2 + Qwen3.8-27B).

    Writes aligned `321,640`-row `gpu_fused_val_df` (strictly OOF on `Val` Days `78–94` for Task 5
    `tau*` threshold selection) and `gpu_fused_test_df` (single-shot frozen evaluation on `Test`
    Days `95–111`) with explicit `p_hazard_fused_cal` and `y_flow_hat_fused`.
    """
    val_out = val_lgbm_df.copy().reset_index(drop=True)
    test_out = test_lgbm_df.copy().reset_index(drop=True)

    y_flow_val = val_out["y_flow"].to_numpy(dtype=np.float64)
    y_haz_val = val_out["y_hazard"].to_numpy(dtype=np.int64)
    lgbm_f_val = np.maximum(val_out["y_flow_hat_lgbm"].to_numpy(dtype=np.float64), 1e-6)
    lgbm_f_test = np.maximum(test_out["y_flow_hat_lgbm"].to_numpy(dtype=np.float64), 1e-6)
    lgbm_p_val = np.clip(val_out["p_hazard_lgbm_cal"].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7)
    lgbm_p_test = np.clip(
        test_out["p_hazard_lgbm_cal"].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7
    )

    block_assign, eff_blocks = _assign_val_day_blocks(val_out["date"], n_blocks=n_blocks)
    temperatures: dict[str, float] = {}

    def _merge_component(
        base_df: pd.DataFrame,
        comp_df: pd.DataFrame | None,
        cols: list[str],
    ) -> pd.DataFrame | None:
        if comp_df is None or comp_df.empty:
            return None
        present = [c for c in cols if c in comp_df.columns]
        return base_df[MERGE_KEYS].merge(
            comp_df[MERGE_KEYS + present],
            on=MERGE_KEYS,
            how="left",
            validate="one_to_one",
        )

    # 1. ST-GATv2 1M component
    m_st1_v = _merge_component(
        val_out, stgat_1m_val_df, ["y_flow_hat", "hazard_logit", "p_hazard_cal"]
    )
    m_st1_t = _merge_component(
        test_out, stgat_1m_test_df, ["y_flow_hat", "hazard_logit", "p_hazard_cal"]
    )
    if m_st1_v is not None and m_st1_t is not None:
        val_out["y_flow_hat_stgat_1m"] = np.maximum(
            m_st1_v["y_flow_hat"].fillna(pd.Series(lgbm_f_val)).to_numpy(dtype=np.float64), 1e-6
        )
        test_out["y_flow_hat_stgat_1m"] = np.maximum(
            m_st1_t["y_flow_hat"].fillna(pd.Series(lgbm_f_test)).to_numpy(dtype=np.float64), 1e-6
        )
        st1_p_v, st1_p_t, t_st1 = _oof_platt_calibrate_logits(
            m_st1_v["hazard_logit"].fillna(0.0).to_numpy(dtype=np.float64),
            y_haz_val,
            m_st1_t["hazard_logit"].fillna(0.0).to_numpy(dtype=np.float64),
            block_assign,
            eff_blocks,
            seed=seed,
        )
        val_out["p_hazard_stgat_1m_cal"] = st1_p_v
        test_out["p_hazard_stgat_1m_cal"] = st1_p_t
        temperatures["stgat_1m"] = t_st1
    else:
        val_out["y_flow_hat_stgat_1m"] = lgbm_f_val
        test_out["y_flow_hat_stgat_1m"] = lgbm_f_test
        val_out["p_hazard_stgat_1m_cal"] = lgbm_p_val
        test_out["p_hazard_stgat_1m_cal"] = lgbm_p_test

    # 2. ST-GATv2 10M component (with nominal 80% quantiles)
    st10_cols = ["y_flow_hat", "q10_flow", "q50_flow", "q90_flow", "hazard_logit", "p_hazard_cal"]
    m_st10_v = _merge_component(val_out, stgat_10m_val_df, st10_cols)
    m_st10_t = _merge_component(test_out, stgat_10m_test_df, st10_cols)
    has_st10 = m_st10_v is not None and m_st10_t is not None
    if has_st10 and m_st10_v is not None and m_st10_t is not None:
        val_out["y_flow_hat_stgat_10m"] = np.maximum(
            m_st10_v["y_flow_hat"].fillna(pd.Series(lgbm_f_val)).to_numpy(dtype=np.float64), 1e-6
        )
        test_out["y_flow_hat_stgat_10m"] = np.maximum(
            m_st10_t["y_flow_hat"].fillna(pd.Series(lgbm_f_test)).to_numpy(dtype=np.float64), 1e-6
        )
        for q_src, q_dst in (
            ("q10_flow", "q10_flow_stgat_10m"),
            ("q50_flow", "q50_flow_stgat_10m"),
            ("q90_flow", "q90_flow_stgat_10m"),
        ):
            val_out[q_dst] = m_st10_v[q_src].fillna(0.0).to_numpy(dtype=np.float64)
            test_out[q_dst] = m_st10_t[q_src].fillna(0.0).to_numpy(dtype=np.float64)
        st10_p_v, st10_p_t, t_st10 = _oof_platt_calibrate_logits(
            m_st10_v["hazard_logit"].fillna(0.0).to_numpy(dtype=np.float64),
            y_haz_val,
            m_st10_t["hazard_logit"].fillna(0.0).to_numpy(dtype=np.float64),
            block_assign,
            eff_blocks,
            seed=seed,
        )
        val_out["p_hazard_stgat_10m_cal"] = st10_p_v
        test_out["p_hazard_stgat_10m_cal"] = st10_p_t
        temperatures["stgat_10m"] = t_st10
    else:
        val_out["y_flow_hat_stgat_10m"] = val_out["y_flow_hat_stgat_1m"]
        test_out["y_flow_hat_stgat_10m"] = test_out["y_flow_hat_stgat_1m"]
        for q_dst, mult in (
            ("q10_flow_stgat_10m", 0.0),
            ("q50_flow_stgat_10m", 0.85),
            ("q90_flow_stgat_10m", 2.10),
        ):
            val_out[q_dst] = val_out["y_flow_hat_stgat_10m"] * mult
            test_out[q_dst] = test_out["y_flow_hat_stgat_10m"] * mult
        val_out["p_hazard_stgat_10m_cal"] = val_out["p_hazard_stgat_1m_cal"]
        test_out["p_hazard_stgat_10m_cal"] = test_out["p_hazard_stgat_1m_cal"]

    # 3. Chronos-2 (120M) component
    ch_cols = ["y_flow_hat", "q10_flow", "q50_flow", "q90_flow"]
    m_ch_v = _merge_component(val_out, chronos2_val_df, ch_cols)
    m_ch_t = _merge_component(test_out, chronos2_test_df, ch_cols)
    has_ch2 = m_ch_v is not None and m_ch_t is not None
    if has_ch2 and m_ch_v is not None and m_ch_t is not None:
        val_out["y_flow_hat_chronos2"] = np.maximum(
            m_ch_v["y_flow_hat"].fillna(pd.Series(lgbm_f_val)).to_numpy(dtype=np.float64), 1e-6
        )
        test_out["y_flow_hat_chronos2"] = np.maximum(
            m_ch_t["y_flow_hat"].fillna(pd.Series(lgbm_f_test)).to_numpy(dtype=np.float64), 1e-6
        )
        for q_src, q_dst in (
            ("q10_flow", "q10_flow_chronos2"),
            ("q50_flow", "q50_flow_chronos2"),
            ("q90_flow", "q90_flow_chronos2"),
        ):
            if q_src in m_ch_v.columns:
                val_out[q_dst] = m_ch_v[q_src].fillna(0.0).to_numpy(dtype=np.float64)
                test_out[q_dst] = m_ch_t[q_src].fillna(0.0).to_numpy(dtype=np.float64)
    else:
        val_out["y_flow_hat_chronos2"] = lgbm_f_val
        test_out["y_flow_hat_chronos2"] = lgbm_f_test

    # 4. Qwen/Qwen3.8-27B Zero-Shot & QLoRA active-traffic tactical briefing scores
    m_llm_v = _merge_component(val_out, llm_val_scores_df, ["llm_zs_logit", "llm_qlora_logit"])
    m_llm_t = _merge_component(test_out, llm_test_scores_df, ["llm_zs_logit", "llm_qlora_logit"])
    has_llm = m_llm_v is not None and m_llm_t is not None
    if has_llm and m_llm_v is not None and m_llm_t is not None:
        has_anc_v = m_llm_v["llm_qlora_logit"].notna().to_numpy(dtype=np.float64)
        has_anc_t = m_llm_t["llm_qlora_logit"].notna().to_numpy(dtype=np.float64)
        zs_raw_v = m_llm_v["llm_zs_logit"].fillna(0.0).to_numpy(dtype=np.float64)
        zs_raw_t = m_llm_t["llm_zs_logit"].fillna(0.0).to_numpy(dtype=np.float64)
        ql_raw_v = m_llm_v["llm_qlora_logit"].fillna(0.0).to_numpy(dtype=np.float64)
        ql_raw_t = m_llm_t["llm_qlora_logit"].fillna(0.0).to_numpy(dtype=np.float64)

        p_zs_v, p_zs_t, _, _, t_zs = _calibrate_sparse_llm_arm(
            lgbm_p_val,
            lgbm_p_test,
            zs_raw_v,
            zs_raw_t,
            has_anc_v,
            has_anc_t,
            y_haz_val,
            block_assign,
            eff_blocks,
            seed=seed,
        )
        p_ql_v, p_ql_t, ql_z_v, ql_z_t, t_ql = _calibrate_sparse_llm_arm(
            lgbm_p_val,
            lgbm_p_test,
            ql_raw_v,
            ql_raw_t,
            has_anc_v,
            has_anc_t,
            y_haz_val,
            block_assign,
            eff_blocks,
            seed=seed,
        )
        val_out["p_hazard_llm_zs_cal"] = p_zs_v
        test_out["p_hazard_llm_zs_cal"] = p_zs_t
        val_out["p_hazard_llm_qlora_cal"] = p_ql_v
        test_out["p_hazard_llm_qlora_cal"] = p_ql_t
        temperatures["llm_zero_shot"] = t_zs
        temperatures["llm_qlora"] = t_ql
    else:
        has_anc_v = np.zeros(len(val_out), dtype=np.float64)
        has_anc_t = np.zeros(len(test_out), dtype=np.float64)
        ql_z_v = np.zeros(len(val_out), dtype=np.float64)
        ql_z_t = np.zeros(len(test_out), dtype=np.float64)
        val_out["p_hazard_llm_zs_cal"] = lgbm_p_val
        test_out["p_hazard_llm_zs_cal"] = lgbm_p_test
        val_out["p_hazard_llm_qlora_cal"] = lgbm_p_val
        test_out["p_hazard_llm_qlora_cal"] = lgbm_p_test

    # 5. 4-Block Chronological Val OOF Hazard Meta-Fusion (L2 LogisticRegression)
    cls_cols_v = [_safe_logit(lgbm_p_val)]
    cls_cols_t = [_safe_logit(lgbm_p_test)]
    cls_feature_names = ["logit_lgbm_cal"]
    if has_st10 or (m_st1_v is not None):
        cls_cols_v.append(_safe_logit(val_out["p_hazard_stgat_10m_cal"].to_numpy()))
        cls_cols_t.append(_safe_logit(test_out["p_hazard_stgat_10m_cal"].to_numpy()))
        cls_cols_v.append(np.log1p(val_out["y_flow_hat_stgat_10m"].to_numpy()))
        cls_cols_t.append(np.log1p(test_out["y_flow_hat_stgat_10m"].to_numpy()))
        cls_feature_names.extend(["logit_stgat_10m_cal", "log1p_flow_stgat_10m"])
    if has_llm:
        cls_cols_v.extend([ql_z_v, has_anc_v])
        cls_cols_t.extend([ql_z_t, has_anc_t])
        cls_feature_names.extend(["llm_qlora_z_cal", "has_active_traffic_briefing"])

    x_cls_val = np.column_stack(cls_cols_v)
    x_cls_test = np.column_stack(cls_cols_t)

    best_cls_alpha = 4.0
    best_oof_brier = float("inf")
    best_oof_p_val = lgbm_p_val.copy()

    for cand_alpha in (0.5, 2.0, 8.0, 32.0, 128.0):
        oof_cand = np.empty(len(val_out), dtype=np.float64)
        for b_i in range(eff_blocks):
            va_m = block_assign == b_i
            tr_m = ~va_m
            if not va_m.any():
                continue
            if np.unique(y_haz_val[tr_m]).size < 2:
                oof_cand[va_m] = lgbm_p_val[va_m]
                continue
            clf = _make_l2_logistic_regression(l2_alpha=cand_alpha, seed=seed)
            clf.fit(x_cls_val[tr_m], y_haz_val[tr_m])
            oof_cand[va_m] = np.clip(clf.predict_proba(x_cls_val[va_m])[:, 1], 1e-7, 1.0 - 1e-7)
        brier_cand = float(np.mean((y_haz_val.astype(np.float64) - oof_cand) ** 2))
        if brier_cand < best_oof_brier:
            best_oof_brier = brier_cand
            best_cls_alpha = cand_alpha
            best_oof_p_val = oof_cand

    if np.unique(y_haz_val).size >= 2:
        final_cls = _make_l2_logistic_regression(l2_alpha=best_cls_alpha, seed=seed)
        final_cls.fit(x_cls_val, y_haz_val)
        fused_p_test = np.clip(final_cls.predict_proba(x_cls_test)[:, 1], 1e-7, 1.0 - 1e-7)
        cls_weights = [float(w) for w in final_cls.coef_[0].tolist()]
    else:
        fused_p_test = lgbm_p_test.copy()
        cls_weights = [1.0] + [0.0] * (x_cls_val.shape[1] - 1)

    val_out["p_hazard_fused_cal"] = best_oof_p_val
    test_out["p_hazard_fused_cal"] = fused_p_test

    # 6. 4-Block Chronological Val OOF Flow Meta-Fusion (Ridge + Poisson Deviance Selection)
    f_comp_v = [
        lgbm_f_val,
        val_out["y_flow_hat_stgat_10m"].to_numpy(dtype=np.float64),
        val_out["y_flow_hat_stgat_1m"].to_numpy(dtype=np.float64),
        val_out["y_flow_hat_chronos2"].to_numpy(dtype=np.float64),
    ]
    f_comp_t = [
        lgbm_f_test,
        test_out["y_flow_hat_stgat_10m"].to_numpy(dtype=np.float64),
        test_out["y_flow_hat_stgat_1m"].to_numpy(dtype=np.float64),
        test_out["y_flow_hat_chronos2"].to_numpy(dtype=np.float64),
    ]
    x_reg_val = np.column_stack(f_comp_v)
    x_reg_test = np.column_stack(f_comp_t)

    best_reg_alpha = 100.0
    best_oof_dev = poisson_deviance(y_flow_val, lgbm_f_val)
    best_oof_f_val = lgbm_f_val.copy()
    used_ridge = False

    for cand_ra in (10.0, 50.0, 250.0, 1000.0):
        oof_f = np.empty(len(val_out), dtype=np.float64)
        for b_i in range(eff_blocks):
            va_m = block_assign == b_i
            tr_m = ~va_m
            if not va_m.any():
                continue
            reg = Ridge(alpha=cand_ra, positive=True, fit_intercept=False)
            reg.fit(x_reg_val[tr_m], y_flow_val[tr_m])
            oof_f[va_m] = np.maximum(reg.predict(x_reg_val[va_m]), 1e-6)
        dev_cand = poisson_deviance(y_flow_val, oof_f)
        if dev_cand < best_oof_dev - 1e-7:
            best_oof_dev = dev_cand
            best_reg_alpha = cand_ra
            best_oof_f_val = oof_f
            used_ridge = True

    if used_ridge:
        final_reg = Ridge(alpha=best_reg_alpha, positive=True, fit_intercept=False)
        final_reg.fit(x_reg_val, y_flow_val)
        fused_f_test = np.maximum(final_reg.predict(x_reg_test), 1e-6)
        reg_weights = [float(w) for w in final_reg.coef_.tolist()]
    else:
        fused_f_test = lgbm_f_test.copy()
        reg_weights = [1.0, 0.0, 0.0, 0.0]

    val_out["y_flow_hat_fused"] = best_oof_f_val
    test_out["y_flow_hat_fused"] = fused_f_test

    return {
        "n_val_rows": len(val_out),
        "n_test_rows": len(test_out),
        "n_oof_blocks": eff_blocks,
        "temperatures": temperatures,
        "selected_cls_l2_alpha": float(best_cls_alpha),
        "selected_reg_ridge_alpha": float(best_reg_alpha),
        "val_oof_brier_fused": float(best_oof_brier),
        "val_oof_poisson_deviance_fused": float(best_oof_dev),
        "cls_feature_names": cls_feature_names,
        "cls_weights": cls_weights,
        "reg_feature_names": ["lgbm", "stgat_10m", "stgat_1m", "chronos_2"],
        "reg_weights": reg_weights,
        "gpu_fused_val_df": val_out,
        "gpu_fused_test_df": test_out,
    }


def _fmt_p(p_val: float) -> str:
    if not math.isfinite(p_val):
        return "—"
    if p_val < 1e-4:
        return "<0.0001"
    if p_val < 1e-3:
        return "<0.001"
    return f"{p_val:.3f}"


def evaluate_gpu_ablation_and_table2(
    *,
    lgbm_test_df: pd.DataFrame,
    gpu_fused_test_df: pd.DataFrame,
    llm_model_id: str = "Qwen/Qwen3.8-27B",
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Evaluate CPU, DL, Foundation TS, Qwen3.8-27B QLoRA & Val OOF Meta-Fusion for Table 2."""
    df = gpu_fused_test_df.sort_values(
        ["date", "window_idx", "cell_id"], kind="mergesort"
    ).reset_index(drop=True)
    base = lgbm_test_df.sort_values(
        ["date", "window_idx", "cell_id"], kind="mergesort"
    ).reset_index(drop=True)

    for col in (
        "y_flow_hat_persistence",
        "y_flow_hat_glm",
        "y_flow_hat_lgbm",
        "p_hazard_persistence",
        "p_hazard_glm",
        "p_hazard_lgbm_cal",
    ):
        if col not in df.columns and col in base.columns:
            df[col] = base[col].to_numpy()

    y_flow = df["y_flow"].to_numpy(dtype=np.float64)
    y_haz = df["y_hazard"].to_numpy(dtype=np.int64)
    act_mask = df["has_active_neighborhood"].astype(bool).to_numpy()

    days_full = df["date"].astype(str).to_numpy()
    uniq_days = np.unique(days_full)
    n_days = int(uniq_days.size)
    day_codes_full = pd.Categorical(days_full, categories=uniq_days, ordered=True).codes.astype(
        np.int64
    )
    day_codes_act = day_codes_full[act_mask]

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    w_mat = np.zeros((n_days, n_boot), dtype=np.float64)
    for b_i in range(n_boot):
        w_mat[:, b_i] = np.bincount(draws[b_i], minlength=n_days)

    short_llm = llm_model_id.split("/")[-1]
    arm_specs: list[tuple[str, str, str | None, str | None, tuple[str, str] | None]] = [
        (
            "persistence",
            "Persistence Baseline",
            "y_flow_hat_persistence",
            "p_hazard_persistence",
            None,
        ),
        ("panel_glm", "3D Panel GLM (FE)", "y_flow_hat_glm", "p_hazard_glm", None),
        (
            "global_lightgbm",
            "Calibrated Global LightGBM",
            "y_flow_hat_lgbm",
            "p_hazard_lgbm_cal",
            None,
        ),
        (
            "stgat_1m",
            "3D ST-GATv2 (1M, 5-seed)",
            "y_flow_hat_stgat_1m",
            "p_hazard_stgat_1m_cal" if "p_hazard_stgat_1m_cal" in df.columns else None,
            None,
        ),
        (
            "stgat_10m",
            "3D ST-GATv2 (10M, 5-seed)",
            "y_flow_hat_stgat_10m",
            "p_hazard_stgat_10m_cal",
            ("q10_flow_stgat_10m", "q90_flow_stgat_10m"),
        ),
        (
            "chronos_2",
            "Chronos-2 (120M, Zero-Shot)",
            "y_flow_hat_chronos2",
            None,
            (
                ("q10_flow_chronos2", "q90_flow_chronos2")
                if "q10_flow_chronos2" in df.columns
                else None
            ),
        ),
        (
            "llm_zero_shot",
            f"LightGBM + {short_llm} (Zero-Shot)",
            None,
            "p_hazard_llm_zs_cal",
            None,
        ),
        (
            "llm_qlora",
            f"LightGBM + {short_llm} (QLoRA)",
            None,
            "p_hazard_llm_qlora_cal",
            None,
        ),
        (
            "val_oof_meta_fusion",
            f"Val OOF Meta-Fusion (LGBM + ST-GATv2 + {short_llm})",
            "y_flow_hat_fused",
            "p_hazard_fused_cal",
            ("q10_flow_stgat_10m", "q90_flow_stgat_10m"),
        ),
    ]

    lgbm_dev_losses = poisson_deviance_losses(y_flow, df["y_flow_hat_lgbm"].to_numpy(dtype=float))
    lgbm_brier_losses = (
        y_haz.astype(float) - df["p_hazard_lgbm_cal"].to_numpy(dtype=float)
    ) ** 2

    tw_keys = df[["date", "window_idx"]]
    lgbm_dev_tw = (
        pd.DataFrame(
            {"date": tw_keys["date"], "window_idx": tw_keys["window_idx"], "l": lgbm_dev_losses}
        )
        .groupby(["date", "window_idx"], sort=True)["l"]
        .mean()
        .to_numpy()
    )
    lgbm_brier_tw = (
        pd.DataFrame(
            {"date": tw_keys["date"], "window_idx": tw_keys["window_idx"], "l": lgbm_brier_losses}
        )
        .groupby(["date", "window_idx"], sort=True)["l"]
        .mean()
        .to_numpy()
    )

    records: list[dict[str, Any]] = []
    flow_dm_idx: list[int] = []
    flow_dm_raw_p: list[float] = []
    haz_dm_idx: list[int] = []
    haz_dm_raw_p: list[float] = []

    for arm_id, label, f_col, p_col, q_pair in arm_specs:
        rec: dict[str, Any] = {"arm_id": arm_id, "model_label": label}

        if f_col is not None and f_col in df.columns:
            f_pred = np.maximum(df[f_col].to_numpy(dtype=np.float64), POISSON_MU_FLOOR)
            dev_arr = poisson_deviance_losses(y_flow, f_pred)
            sq_arr = (y_flow - f_pred) ** 2
            dev_full = poisson_deviance(y_flow, f_pred)
            _, dev_ci = _fast_day_block_mean_ci(dev_arr, day_codes_full, n_days, draws)
            rmse_full, _ = _fast_day_block_mean_ci(
                sq_arr, day_codes_full, n_days, draws, sqrt_transform=True
            )
            dev_act = poisson_deviance(y_flow[act_mask], f_pred[act_mask])
            rmse_act = float(math.sqrt(np.mean(sq_arr[act_mask])))

            rec.update(
                {
                    "poisson_deviance_full": dev_full,
                    "poisson_deviance_ci_low": dev_ci[0],
                    "poisson_deviance_ci_high": dev_ci[1],
                    "poisson_deviance_active": dev_act,
                    "rmse_full": rmse_full,
                    "rmse_active": rmse_act,
                }
            )
            if arm_id != "global_lightgbm":
                arm_tw = (
                    pd.DataFrame(
                        {"date": tw_keys["date"], "window_idx": tw_keys["window_idx"], "l": dev_arr}
                    )
                    .groupby(["date", "window_idx"], sort=True)["l"]
                    .mean()
                    .to_numpy()
                )
                dm_f = hln_dm_test(arm_tw, lgbm_dev_tw, h=1)
                rec["dm_flow_hln_stat"] = dm_f["hln_stat"]
                rec["dm_flow_p_raw"] = dm_f["p_value"]
                flow_dm_idx.append(len(records))
                flow_dm_raw_p.append(dm_f["p_value"])
            else:
                rec["dm_flow_hln_stat"] = float("nan")
                rec["dm_flow_p_raw"] = float("nan")
        else:
            for k_na in (
                "poisson_deviance_full",
                "poisson_deviance_ci_low",
                "poisson_deviance_ci_high",
                "poisson_deviance_active",
                "rmse_full",
                "rmse_active",
                "dm_flow_hln_stat",
                "dm_flow_p_raw",
            ):
                rec[k_na] = float("nan")

        if p_col is not None and p_col in df.columns:
            p_pred = np.clip(df[p_col].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7)
            brier_arr = (y_haz.astype(np.float64) - p_pred) ** 2
            brier_full, _ = _fast_day_block_mean_ci(brier_arr, day_codes_full, n_days, draws)
            ece_full, _ = _fast_day_block_ece_ci(
                y_haz.astype(np.float64), p_pred, day_codes_full, n_days, draws, n_bins=10
            )
            pr_full, pr_b_full, roc_full, _ = _fast_day_block_pr_roc_boot(
                y_haz, p_pred, day_codes_full, n_days, w_mat
            )
            pr_act, _, _, _ = _fast_day_block_pr_roc_boot(
                y_haz[act_mask], p_pred[act_mask], day_codes_act, n_days, w_mat
            )
            pr_ci = (
                np.nanpercentile(pr_b_full, [2.5, 97.5]).tolist()
                if not np.all(np.isnan(pr_b_full))
                else [float("nan"), float("nan")]
            )
            rec.update(
                {
                    "pr_auc_full": pr_full,
                    "pr_auc_ci_low": float(pr_ci[0]),
                    "pr_auc_ci_high": float(pr_ci[1]),
                    "pr_auc_active": pr_act,
                    "roc_auc_full": roc_full,
                    "brier_full": brier_full,
                    "ece_full": ece_full,
                }
            )
            if arm_id != "global_lightgbm":
                arm_btw = (
                    pd.DataFrame(
                        {
                            "date": tw_keys["date"],
                            "window_idx": tw_keys["window_idx"],
                            "l": brier_arr,
                        }
                    )
                    .groupby(["date", "window_idx"], sort=True)["l"]
                    .mean()
                    .to_numpy()
                )
                dm_h = hln_dm_test(arm_btw, lgbm_brier_tw, h=1)
                rec["dm_hazard_hln_stat"] = dm_h["hln_stat"]
                rec["dm_hazard_p_raw"] = dm_h["p_value"]
                haz_dm_idx.append(len(records))
                haz_dm_raw_p.append(dm_h["p_value"])
            else:
                rec["dm_hazard_hln_stat"] = float("nan")
                rec["dm_hazard_p_raw"] = float("nan")
        else:
            for k_na in (
                "pr_auc_full",
                "pr_auc_ci_low",
                "pr_auc_ci_high",
                "pr_auc_active",
                "roc_auc_full",
                "brier_full",
                "ece_full",
                "dm_hazard_hln_stat",
                "dm_hazard_p_raw",
            ):
                rec[k_na] = float("nan")

        if q_pair is not None and q_pair[0] in df.columns and q_pair[1] in df.columns:
            q_lo = df[q_pair[0]].to_numpy(dtype=np.float64)
            q_hi = df[q_pair[1]].to_numpy(dtype=np.float64)
            rec["nominal_80_coverage_full"] = nominal_interval_coverage(y_flow, q_lo, q_hi)
            rec["nominal_80_coverage_active"] = nominal_interval_coverage(
                y_flow[act_mask], q_lo[act_mask], q_hi[act_mask]
            )
        else:
            rec["nominal_80_coverage_full"] = float("nan")
            rec["nominal_80_coverage_active"] = float("nan")

        rec["dm_flow_p_holm"] = float("nan")
        rec["dm_hazard_p_holm"] = float("nan")
        records.append(rec)

    if flow_dm_raw_p:
        for r_idx, p_adj in zip(flow_dm_idx, holm_adjust(flow_dm_raw_p), strict=True):
            records[r_idx]["dm_flow_p_holm"] = float(p_adj)
    if haz_dm_raw_p:
        for r_idx, p_adj in zip(haz_dm_idx, holm_adjust(haz_dm_raw_p), strict=True):
            records[r_idx]["dm_hazard_p_holm"] = float(p_adj)

    table2_df = pd.DataFrame(records)

    md_lines = [
        "# Table 2: KBTP 3D Route-Grid Holdout Multi-Paradigm Forecast & QLoRA Fusion Benchmark",
        "",
        "| Model | Dev. (Full) | Dev. (Active) | PR-AUC (Full / Active) | 10-bin ECE | "
        "80% PI Cov. (Act.) | HLN-DM Holm p (Flow / Hazard vs LGBM) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{table}[!htb]",
        r"\centering",
        r"\caption{Holdout Test 3D Route-Grid Flow and Conflict Hazard Benchmark (H2; $h=1$ "
        r"HLN-DM Holm-adjusted $p$-values vs.\ Calibrated Global LightGBM).}",
        r"\label{tab:h2_gpu_benchmark}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model & Dev.\ (Full) & Dev.\ (Act.) & PR-AUC (Full / Act.) & ECE & "
        r"80\% Cov.\ & DM Holm $p$ (F / H) \\",
        r"\midrule",
    ]

    for r in records:
        dev_f = (
            f"{r['poisson_deviance_full']:.4f}"
            if math.isfinite(r["poisson_deviance_full"])
            else "—"
        )
        dev_a = (
            f"{r['poisson_deviance_active']:.4f}"
            if math.isfinite(r["poisson_deviance_active"])
            else "—"
        )
        if math.isfinite(r["pr_auc_full"]):
            pr_s = f"{r['pr_auc_full']:.4f} / {r['pr_auc_active']:.4f}"
            ece_s = f"{r['ece_full']:.4f}"
        else:
            pr_s = "—"
            ece_s = "—"
        cov_s = (
            f"{100.0 * r['nominal_80_coverage_active']:.1f}%"
            if math.isfinite(r["nominal_80_coverage_active"])
            else "—"
        )
        if r["arm_id"] == "global_lightgbm":
            dm_s = "Ref."
        else:
            dm_s = f"{_fmt_p(r['dm_flow_p_holm'])} / {_fmt_p(r['dm_hazard_p_holm'])}"

        md_lines.append(
            f"| {r['model_label']} | `{dev_f}` | `{dev_a}` | `{pr_s}` | `{ece_s}` | "
            f"`{cov_s}` | `{dm_s}` |"
        )
        lbl_tex = r["model_label"].replace("_", r"\_").replace("%", r"\%")
        dev_f_tex = dev_f.replace("—", "---")
        dev_a_tex = dev_a.replace("—", "---")
        pr_tex = pr_s.replace("—", "---")
        ece_tex = ece_s.replace("—", "---")
        cov_tex = cov_s.replace("%", r"\%").replace("—", "---")
        dm_tex = dm_s.replace("—", "---")
        tex_lines.append(
            f"{lbl_tex} & {dev_f_tex} & {dev_a_tex} & {pr_tex} & {ece_tex} & "
            f"{cov_tex} & {dm_tex} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return {
        "table2_df": table2_df,
        "markdown_table": "\n".join(md_lines) + "\n",
        "latex_table": "\n".join(tex_lines) + "\n",
    }


__all__ = [
    "_make_l2_logistic_regression",
    "apply_temperature_scaling",
    "evaluate_gpu_ablation_and_table2",
    "fit_temperature_scaler",
    "fit_val_oof_meta_fusion",
]
