"""Section 3.1 (H1a): FAA LAANC ceiling-cliff Moran's I, NB/Binomial GLMs & Gold NLP audit."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN, Queen, W
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from statsmodels.stats.multitest import multipletests

from airspace_grid.config import RANDOM_SEED, ProjectPaths, utc_now_iso
from airspace_grid.evaluation import holm_adjust
from airspace_grid.grid.faa_text_parser import parse_faa_narrative
from airspace_grid.grid.freeze import verify_freeze_manifest

_LEAK_TOKEN_CHECK_RE = re.compile(
    r"\b(?:EVASIVE|NMAC|NOTIFIED|NTFYD|NTFD|LAW\s+ENFORCEMENT)\b",
    re.IGNORECASE,
)


def _clean_for_json(obj: Any) -> Any:
    """Recursively convert NaN/inf floats and NumPy scalars into valid JSON primitives."""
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


def _binary_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    acc = accuracy_score(yt, yp)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "support_pos": int(np.sum(yt == 1)),
        "pred_pos": int(np.sum(yp == 1)),
        "n_rows": int(yt.size),
    }


def evaluate_regex_parser_on_gold(
    gold_df: pd.DataFrame,
    airports_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate deterministic baseline `parse_faa_narrative` against `faa_gold_audit_240.csv`."""
    if gold_df.empty:
        raise ValueError("gold_df must not be empty.")

    parsed_records = [
        parse_faa_narrative(
            summary=str(row["summary"]),
            city=str(row["city"]) if pd.notna(row.get("city")) else None,
            state=str(row["state"]) if pd.notna(row.get("state")) else None,
            airports_df=airports_df,
        )
        for row in gold_df.to_dict(orient="records")
    ]
    parsed_live = pd.DataFrame(parsed_records, index=gold_df.index)

    work = gold_df.copy()
    work["live_uas_altitude_ft"] = pd.to_numeric(parsed_live["uas_altitude_ft"], errors="coerce")
    work["live_exceeds_400ft"] = parsed_live["exceeds_400ft"].astype(int)
    work["live_is_approach_departure"] = parsed_live["is_approach_departure"].astype(int)
    work["live_is_close_or_evasive"] = parsed_live["is_close_or_evasive"].astype(int)
    work["live_masked_text"] = parsed_live["masked_pre_outcome_text"].astype(str)

    partitions: list[tuple[str, pd.DataFrame]] = [("all_240", work)]
    for sp in ("train", "val", "test"):
        sub = work.loc[work["split"] == sp]
        if not sub.empty:
            partitions.append((f"{sp}_{len(sub)}", sub))

    summary_by_scope: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for scope_name, sub in partitions:
        m_exc = _binary_cls_metrics(
            sub["gold_exceeds_400ft"].to_numpy(), sub["live_exceeds_400ft"].to_numpy()
        )
        m_apch = _binary_cls_metrics(
            sub["gold_is_approach_departure"].to_numpy(),
            sub["live_is_approach_departure"].to_numpy(),
        )
        m_close = _binary_cls_metrics(
            sub["gold_is_close_or_evasive"].to_numpy(),
            sub["live_is_close_or_evasive"].to_numpy(),
        )
        macro_f1 = float((m_exc["f1"] + m_apch["f1"] + m_close["f1"]) / 3.0)

        g_alt = pd.to_numeric(sub["gold_uas_altitude_ft"], errors="coerce").to_numpy(dtype=float)
        p_alt = sub["live_uas_altitude_ft"].to_numpy(dtype=float)
        g_known = np.isfinite(g_alt)
        p_known = np.isfinite(p_alt)
        both_known = g_known & p_known
        both_missing = (~g_known) & (~p_known)
        exact_all = float(
            np.mean(
                both_missing
                | (both_known & (np.abs(np.where(both_known, p_alt - g_alt, 0.0)) <= 1e-6))
            )
        )
        if int(np.sum(g_known)) > 0:
            exact_known = float(
                np.sum(both_known & (np.abs(np.where(both_known, p_alt - g_alt, 1e9)) <= 1e-6))
                / float(np.sum(g_known))
            )
            within_50_known = float(
                np.sum(both_known & (np.abs(np.where(both_known, p_alt - g_alt, 1e9)) <= 50.0))
                / float(np.sum(g_known))
            )
            cov_known = float(np.sum(both_known) / float(np.sum(g_known)))
        else:
            exact_known = float("nan")
            within_50_known = float("nan")
            cov_known = float("nan")

        mae_ft = (
            float(np.mean(np.abs(p_alt[both_known] - g_alt[both_known])))
            if int(np.sum(both_known)) > 0
            else float("nan")
        )
        leak_hits = int(
            sum(1 for txt in sub["live_masked_text"].tolist() if _LEAK_TOKEN_CHECK_RE.search(txt))
        )

        scope_payload = {
            "n_rows": int(len(sub)),
            "exceeds_400ft": m_exc,
            "is_approach_departure": m_apch,
            "is_close_or_evasive": m_close,
            "macro_f1_3task": macro_f1,
            "uas_altitude_ft": {
                "n_gold_known": int(np.sum(g_known)),
                "n_both_known": int(np.sum(both_known)),
                "coverage_on_known_gold": cov_known,
                "exact_match_all": exact_all,
                "exact_match_known_gold": exact_known,
                "within_50ft_known_gold": within_50_known,
                "mae_ft": mae_ft,
            },
            "masked_text_leak_count": leak_hits,
        }
        summary_by_scope[scope_name] = scope_payload
        if scope_name.startswith("test_"):
            summary_by_scope["test"] = scope_payload
        elif scope_name == "all_240":
            summary_by_scope["overall"] = scope_payload

        table_rows.append(
            {
                "model": "deterministic_regex_parser",
                "split_scope": "test" if scope_name.startswith("test_") else scope_name,
                "n_rows": int(len(sub)),
                "exceeds_400ft_precision": m_exc["precision"],
                "exceeds_400ft_recall": m_exc["recall"],
                "exceeds_400ft_f1": m_exc["f1"],
                "is_approach_departure_precision": m_apch["precision"],
                "is_approach_departure_recall": m_apch["recall"],
                "is_approach_departure_f1": m_apch["f1"],
                "is_close_or_evasive_precision": m_close["precision"],
                "is_close_or_evasive_recall": m_close["recall"],
                "is_close_or_evasive_f1": m_close["f1"],
                "macro_f1_3task": macro_f1,
                "uas_altitude_mae_ft": mae_ft,
                "uas_altitude_exact_match": exact_all,
                "uas_altitude_known_exact_match": exact_known,
                "uas_altitude_within_50ft_known": within_50_known,
                "uas_altitude_coverage": cov_known,
                "masked_text_leak_count": leak_hits,
            }
        )

    return summary_by_scope, pd.DataFrame(table_rows)


def _build_connected_queen_weights(sub_gdf: gpd.GeoDataFrame) -> tuple[W, int]:
    """Build row-standardized Queen spatial weights with KNN-1 fallback for isolated islands."""
    sub_clean = sub_gdf.reset_index(drop=True)
    w_q = Queen.from_dataframe(sub_clean, use_index=False, silence_warnings=True)
    n_islands = len(w_q.islands)
    if n_islands == 0 or len(sub_clean) < 2:
        w_q.transform = "R"
        return w_q, n_islands

    knn1 = KNN.from_dataframe(sub_clean, k=1, silence_warnings=True)
    neighbors = {int(k): list(v) for k, v in w_q.neighbors.items()}
    for isl in w_q.islands:
        nbrs = list(knn1.neighbors.get(isl, []))
        neighbors[int(isl)] = nbrs
        for nb in nbrs:
            if int(isl) not in neighbors[int(nb)]:
                neighbors[int(nb)].append(int(isl))
    w_fixed = W(neighbors, silence_warnings=True)
    w_fixed.transform = "R"
    return w_fixed, n_islands


def _combine_disjoint_weights(weights_list: Sequence[W]) -> W:
    """Combine per-airport spatial weights into a block-diagonal row-standardized `W`."""
    neighbors: dict[int, list[int]] = {}
    offset = 0
    for w_sub in weights_list:
        for local_i in range(w_sub.n):
            nbrs = w_sub.neighbors.get(local_i, [])
            neighbors[offset + local_i] = [offset + int(j) for j in nbrs]
        offset += w_sub.n
    w_comb = W(neighbors, silence_warnings=True)
    w_comb.transform = "R"
    return w_comb


def _moran_and_lisa_stats(
    y: np.ndarray,
    w: W,
    *,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Run Global Moran's I and Local Moran's I (LISA) with BH-FDR multiple-testing adjustment."""
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.size < 4 or float(np.std(y_arr)) <= 1e-12:
        return {
            "n_cells": int(y_arr.size),
            "moran_I": 0.0,
            "expected_I": float(-1.0 / max(1, y_arr.size - 1)),
            "z_sim": 0.0,
            "p_sim": 1.0,
            "lisa_sig_raw_05": 0,
            "lisa_sig_fdr_05": 0,
            "lisa_hh_fdr_05": 0,
            "lisa_lh_fdr_05": 0,
            "lisa_ll_fdr_05": 0,
            "lisa_hl_fdr_05": 0,
            "lisa_hh_raw_05": 0,
            "lisa_ll_raw_05": 0,
        }

    np.random.seed(seed)
    mi = Moran(y_arr, w, permutations=permutations)
    lisa = Moran_Local(y_arr, w, permutations=permutations, seed=seed, alternative="two-sided")
    raw_sig = lisa.p_sim < 0.05
    _, p_fdr, _, _ = multipletests(lisa.p_sim, alpha=0.05, method="fdr_bh")
    fdr_sig = p_fdr < 0.05
    q = lisa.q

    return {
        "n_cells": int(y_arr.size),
        "moran_I": float(mi.I),
        "expected_I": float(mi.EI),
        "z_sim": float(mi.z_sim),
        "p_sim": float(mi.p_sim),
        "permutations": int(permutations),
        "lisa_sig_raw_05": int(np.sum(raw_sig)),
        "lisa_sig_fdr_05": int(np.sum(fdr_sig)),
        "lisa_hh_fdr_05": int(np.sum(fdr_sig & (q == 1))),
        "lisa_lh_fdr_05": int(np.sum(fdr_sig & (q == 2))),
        "lisa_ll_fdr_05": int(np.sum(fdr_sig & (q == 3))),
        "lisa_hl_fdr_05": int(np.sum(fdr_sig & (q == 4))),
        "lisa_hh_raw_05": int(np.sum(raw_sig & (q == 1))),
        "lisa_ll_raw_05": int(np.sum(raw_sig & (q == 3))),
    }


def compute_hub_morans_i(
    hub_gdf: gpd.GeoDataFrame,
    *,
    permutations: int = 999,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute Global & Local Moran's I (`999` permutations, BH-FDR) on LAANC ceiling cliffs."""
    if hub_gdf.empty:
        raise ValueError("hub_gdf must not be empty.")

    work = hub_gdf.copy()
    if "airport_faaid" not in work.columns:
        work["airport_faaid"] = work["APT1_FAAID"].astype(str).str.strip().str.upper()

    # Order with Pittsburgh regional pair (PIT, AGC) first, followed by remaining hubs sorted
    present_hubs = sorted(work["airport_faaid"].dropna().astype(str).unique().tolist())
    ordered_hubs = [h for h in ("PIT", "AGC") if h in present_hubs] + [
        h for h in present_hubs if h not in ("PIT", "AGC")
    ]

    by_hub: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    hub_weights: dict[str, W] = {}
    hub_frames: dict[str, gpd.GeoDataFrame] = {}

    for hub_code in ordered_hubs:
        sub = work.loc[work["airport_faaid"] == hub_code].copy().reset_index(drop=True)
        w_hub, n_islands = _build_connected_queen_weights(sub)
        hub_weights[hub_code] = w_hub
        hub_frames[hub_code] = sub

        cliff_res = _moran_and_lisa_stats(
            sub["cell_cliff_max_ft"].to_numpy(dtype=float),
            w_hub,
            permutations=permutations,
            seed=seed,
        )
        ceil_res = _moran_and_lisa_stats(
            sub["ceiling_ft"].to_numpy(dtype=float),
            w_hub,
            permutations=permutations,
            seed=seed,
        )
        pct_zero = float(np.mean(sub["ceiling_ft"].to_numpy(dtype=float) == 0.0))
        mean_cliff = float(np.mean(sub["cell_cliff_max_ft"].to_numpy(dtype=float)))

        hub_entry = {
            "airport_faaid": hub_code,
            "n_cells": int(len(sub)),
            "n_islands_repaired": int(n_islands),
            "pct_zero_ceiling": pct_zero,
            "mean_cell_cliff_max_ft": mean_cliff,
            "cell_cliff_max_ft": cliff_res,
            "ceiling_ft": ceil_res,
        }
        by_hub[hub_code] = hub_entry
        rows.append(
            {
                "scope": hub_code,
                "n_cells": int(len(sub)),
                "pct_zero_ceiling": pct_zero,
                "mean_cell_cliff_max_ft": mean_cliff,
                "cliff_moran_I": cliff_res["moran_I"],
                "cliff_z_sim": cliff_res["z_sim"],
                "cliff_p_sim": cliff_res["p_sim"],
                "cliff_lisa_sig_raw_05": cliff_res["lisa_sig_raw_05"],
                "cliff_lisa_sig_fdr_05": cliff_res["lisa_sig_fdr_05"],
                "cliff_lisa_hh_fdr_05": cliff_res["lisa_hh_fdr_05"],
                "cliff_lisa_ll_fdr_05": cliff_res["lisa_ll_fdr_05"],
                "ceiling_moran_I": ceil_res["moran_I"],
                "ceiling_z_sim": ceil_res["z_sim"],
                "ceiling_p_sim": ceil_res["p_sim"],
            }
        )

    pooled_scopes: dict[str, Any] = {}
    if "PIT" in hub_weights and "AGC" in hub_weights:
        w_pa = _combine_disjoint_weights([hub_weights["PIT"], hub_weights["AGC"]])
        df_pa = pd.concat([hub_frames["PIT"], hub_frames["AGC"]], ignore_index=True)
        pa_cliff = _moran_and_lisa_stats(
            df_pa["cell_cliff_max_ft"].to_numpy(dtype=float),
            w_pa,
            permutations=permutations,
            seed=seed,
        )
        pa_ceil = _moran_and_lisa_stats(
            df_pa["ceiling_ft"].to_numpy(dtype=float),
            w_pa,
            permutations=permutations,
            seed=seed,
        )
        pooled_scopes["KPIT_KAGC_regional"] = {
            "n_cells": int(len(df_pa)),
            "cell_cliff_max_ft": pa_cliff,
            "ceiling_ft": pa_ceil,
        }
        rows.append(
            {
                "scope": "KPIT_KAGC_regional",
                "n_cells": int(len(df_pa)),
                "pct_zero_ceiling": float(
                    np.mean(df_pa["ceiling_ft"].to_numpy(dtype=float) == 0.0)
                ),
                "mean_cell_cliff_max_ft": float(
                    np.mean(df_pa["cell_cliff_max_ft"].to_numpy(dtype=float))
                ),
                "cliff_moran_I": pa_cliff["moran_I"],
                "cliff_z_sim": pa_cliff["z_sim"],
                "cliff_p_sim": pa_cliff["p_sim"],
                "cliff_lisa_sig_raw_05": pa_cliff["lisa_sig_raw_05"],
                "cliff_lisa_sig_fdr_05": pa_cliff["lisa_sig_fdr_05"],
                "cliff_lisa_hh_fdr_05": pa_cliff["lisa_hh_fdr_05"],
                "cliff_lisa_ll_fdr_05": pa_cliff["lisa_ll_fdr_05"],
                "ceiling_moran_I": pa_ceil["moran_I"],
                "ceiling_z_sim": pa_ceil["z_sim"],
                "ceiling_p_sim": pa_ceil["p_sim"],
            }
        )

    if len(ordered_hubs) >= 2:
        w_all = _combine_disjoint_weights([hub_weights[h] for h in ordered_hubs])
        df_all = pd.concat([hub_frames[h] for h in ordered_hubs], ignore_index=True)
        all_cliff = _moran_and_lisa_stats(
            df_all["cell_cliff_max_ft"].to_numpy(dtype=float),
            w_all,
            permutations=permutations,
            seed=seed,
        )
        all_ceil = _moran_and_lisa_stats(
            df_all["ceiling_ft"].to_numpy(dtype=float),
            w_all,
            permutations=permutations,
            seed=seed,
        )
        pooled_scopes["ALL_HUBS_block_diagonal"] = {
            "n_cells": int(len(df_all)),
            "cell_cliff_max_ft": all_cliff,
            "ceiling_ft": all_ceil,
        }
        rows.append(
            {
                "scope": "ALL_HUBS_block_diagonal",
                "n_cells": int(len(df_all)),
                "pct_zero_ceiling": float(
                    np.mean(df_all["ceiling_ft"].to_numpy(dtype=float) == 0.0)
                ),
                "mean_cell_cliff_max_ft": float(
                    np.mean(df_all["cell_cliff_max_ft"].to_numpy(dtype=float))
                ),
                "cliff_moran_I": all_cliff["moran_I"],
                "cliff_z_sim": all_cliff["z_sim"],
                "cliff_p_sim": all_cliff["p_sim"],
                "cliff_lisa_sig_raw_05": all_cliff["lisa_sig_raw_05"],
                "cliff_lisa_sig_fdr_05": all_cliff["lisa_sig_fdr_05"],
                "cliff_lisa_hh_fdr_05": all_cliff["lisa_hh_fdr_05"],
                "cliff_lisa_ll_fdr_05": all_cliff["lisa_ll_fdr_05"],
                "ceiling_moran_I": all_ceil["moran_I"],
                "ceiling_z_sim": all_ceil["z_sim"],
                "ceiling_p_sim": all_ceil["p_sim"],
            }
        )

    # Apply Holm adjustment across per-hub global Moran's I p_sim values
    hub_pvals = [rows[i]["cliff_p_sim"] for i in range(len(ordered_hubs))]
    hub_holm = holm_adjust(hub_pvals)
    for idx, hub_code in enumerate(ordered_hubs):
        by_hub[hub_code]["cell_cliff_max_ft"]["p_holm_across_hubs"] = hub_holm[idx]
        rows[idx]["cliff_p_holm_hubs"] = hub_holm[idx]

    return {"by_hub": by_hub, "pooled": pooled_scopes}, pd.DataFrame(rows)


def _build_glm_design_matrix(
    df: pd.DataFrame,
    x_cols: Sequence[str],
    *,
    fe_col: str | None,
    reference_fe: str | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build explicit `[const, x_cols, fe_dummies]` design DataFrame dropping reference FE."""
    parts: list[pd.Series | pd.DataFrame] = [
        pd.Series(np.ones(len(df), dtype=np.float64), index=df.index, name="const")
    ]
    col_names: list[str] = ["const"]
    for col in x_cols:
        s = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        parts.append(s.rename(col))
        col_names.append(col)

    if fe_col is not None and fe_col in df.columns:
        levels = sorted(df[fe_col].dropna().astype(str).unique().tolist())
        if levels:
            ref = reference_fe if (reference_fe in levels) else levels[0]
            for lvl in levels:
                if lvl == ref:
                    continue
                d_name = f"{fe_col}_{lvl}"
                d_s = (df[fe_col].astype(str) == lvl).astype(np.float64).rename(d_name)
                parts.append(d_s)
                col_names.append(d_name)

    design = pd.concat(parts, axis=1)
    return design, col_names


def _estimate_cameron_trivedi_alpha(y: np.ndarray, mu_pois: np.ndarray) -> float:
    """Estimate NB2 dispersion alpha via Cameron-Trivedi auxiliary OLS, clamped to [0.01, 5.0]."""
    mu_safe = np.maximum(mu_pois, 1e-8)
    denom = float(np.dot(mu_safe, mu_safe))
    if denom <= 1e-12:
        return 0.25
    # Standard NB2 variance: Var(Y) = mu + alpha * mu^2 -> E[(Y - mu)^2 - Y] = alpha * mu^2
    # Least-squares regression of ((y - mu)^2 - y) on mu^2 through origin:
    lhs = (y - mu_safe) ** 2 - y
    msq = mu_safe**2
    numer = float(np.dot(lhs, msq))
    denom_msq = float(np.dot(msq, msq))
    if denom_msq <= 1e-12:
        return 0.25
    alpha_raw = numer / denom_msq
    return float(min(5.0, max(0.01, alpha_raw)))


def fit_exposure_nb_glm(
    df: pd.DataFrame,
    *,
    y_col: str,
    exposure_col: str,
    x_cols: Sequence[str],
    fe_col: str | None = "airspace_class",
    reference_fe: str | None = "D",
    cluster_col: str | None = "airport_faaid",
    alpha: float | None = None,
) -> dict[str, Any]:
    """Fit Negative Binomial GLM with `offset=log(exposure)` and airport-clustered + HC3 SEs."""
    req = [y_col, exposure_col, *x_cols]
    if fe_col is not None and fe_col in df.columns:
        req.append(fe_col)
    if cluster_col is not None and cluster_col in df.columns:
        req.append(cluster_col)

    work = df.dropna(subset=list(dict.fromkeys(req))).copy()
    work = work.loc[pd.to_numeric(work[exposure_col], errors="coerce") > 0].reset_index(drop=True)
    if len(work) < len(x_cols) + 3:
        raise ValueError(f"Insufficient valid rows ({len(work)}) for NB GLM on {y_col!r}.")

    y = pd.to_numeric(work[y_col], errors="coerce").to_numpy(dtype=np.float64)
    exposure = pd.to_numeric(work[exposure_col], errors="coerce").to_numpy(dtype=np.float64)
    offset = np.log(exposure)
    design, terms = _build_glm_design_matrix(work, x_cols, fe_col=fe_col, reference_fe=reference_fe)

    if alpha is None:
        pois_init = sm.GLM(y, design, family=sm.families.Poisson(), offset=offset).fit(maxiter=100)
        alpha_val = _estimate_cameron_trivedi_alpha(y, np.asarray(pois_init.mu, dtype=np.float64))
    else:
        alpha_val = float(alpha)

    nb_model = sm.GLM(
        y,
        design,
        family=sm.families.NegativeBinomial(alpha=alpha_val),
        offset=offset,
    )
    res_hc3 = nb_model.fit(cov_type="HC3", maxiter=100)

    has_clusters = (
        cluster_col is not None
        and cluster_col in work.columns
        and int(work[cluster_col].nunique()) >= 2
    )
    if has_clusters:
        groups = work[cluster_col].astype(str).to_numpy()
        res_cl = nb_model.fit(
            cov_type="cluster",
            cov_kwds={"groups": groups},
            maxiter=100,
        )
        n_clusters = int(work[cluster_col].nunique())
    else:
        res_cl = res_hc3
        n_clusters = int(len(work))

    coefs: list[dict[str, Any]] = []
    for term in terms:
        beta_hat = float(res_cl.params[term])
        se_cl = float(res_cl.bse[term])
        z_cl = float(res_cl.tvalues[term])
        p_cl = float(res_cl.pvalues[term])
        se_hc3 = float(res_hc3.bse[term])
        z_hc3 = float(res_hc3.tvalues[term])
        p_hc3 = float(res_hc3.pvalues[term])
        ci_lo = beta_hat - 1.959963984540054 * se_cl
        ci_hi = beta_hat + 1.959963984540054 * se_cl
        coefs.append(
            {
                "term": term,
                "coef": beta_hat,
                "irr": float(math.exp(max(-20.0, min(20.0, beta_hat)))),
                "se_cluster": se_cl,
                "z_cluster": z_cl,
                "p_cluster": p_cl,
                "ci95_low_cluster": ci_lo,
                "ci95_high_cluster": ci_hi,
                "irr_ci95_low_cluster": float(math.exp(max(-20.0, min(20.0, ci_lo)))),
                "irr_ci95_high_cluster": float(math.exp(max(-20.0, min(20.0, ci_hi)))),
                "se_hc3": se_hc3,
                "z_hc3": z_hc3,
                "p_hc3": p_hc3,
            }
        )

    return {
        "model_type": "negative_binomial_exposure_glm",
        "y_col": y_col,
        "exposure_col": exposure_col,
        "n_obs": int(len(work)),
        "n_clusters": n_clusters,
        "alpha_dispersion": alpha_val,
        "deviance": float(res_cl.deviance),
        "pearson_chi2": float(res_cl.pearson_chi2),
        "llf": float(res_cl.llf),
        "aic": float(res_cl.aic),
        "coefficients": coefs,
        "fitted_mu": np.asarray(res_cl.mu, dtype=np.float64),
    }


def fit_incident_binomial_glm(
    df: pd.DataFrame,
    *,
    y_col: str,
    x_cols: Sequence[str],
    fe_col: str | None = "primary_airspace_class",
    reference_fe: str | None = "D",
    cluster_col: str | None = "airport_faaid",
) -> dict[str, Any]:
    """Fit incident Binomial Logit GLM with airspace-class FE & airport-clustered + HC3 SEs."""
    req = [y_col, *x_cols]
    if fe_col is not None and fe_col in df.columns:
        req.append(fe_col)
    if cluster_col is not None and cluster_col in df.columns:
        req.append(cluster_col)

    work = df.dropna(subset=list(dict.fromkeys(req))).copy().reset_index(drop=True)
    if len(work) < len(x_cols) + 3:
        raise ValueError(f"Insufficient valid rows ({len(work)}) for Binomial GLM on {y_col!r}.")

    y = pd.to_numeric(work[y_col], errors="coerce").to_numpy(dtype=np.float64)
    design, terms = _build_glm_design_matrix(work, x_cols, fe_col=fe_col, reference_fe=reference_fe)

    binom_model = sm.GLM(y, design, family=sm.families.Binomial())
    res_hc3 = binom_model.fit(cov_type="HC3", maxiter=100)

    has_clusters = (
        cluster_col is not None
        and cluster_col in work.columns
        and int(work[cluster_col].nunique()) >= 2
    )
    if has_clusters:
        groups = work[cluster_col].astype(str).to_numpy()
        res_cl = binom_model.fit(
            cov_type="cluster",
            cov_kwds={"groups": groups},
            maxiter=100,
        )
        n_clusters = int(work[cluster_col].nunique())
    else:
        res_cl = res_hc3
        n_clusters = int(len(work))

    coefs: list[dict[str, Any]] = []
    for term in terms:
        beta_hat = float(res_cl.params[term])
        se_cl = float(res_cl.bse[term])
        z_cl = float(res_cl.tvalues[term])
        p_cl = float(res_cl.pvalues[term])
        se_hc3 = float(res_hc3.bse[term])
        z_hc3 = float(res_hc3.tvalues[term])
        p_hc3 = float(res_hc3.pvalues[term])
        ci_lo = beta_hat - 1.959963984540054 * se_cl
        ci_hi = beta_hat + 1.959963984540054 * se_cl
        coefs.append(
            {
                "term": term,
                "coef": beta_hat,
                "odds_ratio": float(math.exp(max(-20.0, min(20.0, beta_hat)))),
                "se_cluster": se_cl,
                "z_cluster": z_cl,
                "p_cluster": p_cl,
                "ci95_low_cluster": ci_lo,
                "ci95_high_cluster": ci_hi,
                "or_ci95_low_cluster": float(math.exp(max(-20.0, min(20.0, ci_lo)))),
                "or_ci95_high_cluster": float(math.exp(max(-20.0, min(20.0, ci_hi)))),
                "se_hc3": se_hc3,
                "z_hc3": z_hc3,
                "p_hc3": p_hc3,
            }
        )

    return {
        "model_type": "incident_binomial_logit_glm",
        "y_col": y_col,
        "n_obs": int(len(work)),
        "n_clusters": n_clusters,
        "positive_rate": float(np.mean(y)),
        "deviance": float(res_cl.deviance),
        "llf": float(res_cl.llf),
        "aic": float(res_cl.aic),
        "coefficients": coefs,
    }


def _standardize_with_train_scalers(
    df: pd.DataFrame,
    faa_scalers: dict[str, Any],
) -> pd.DataFrame:
    """Create Train-standardized `*_z` morphology columns and `log_total_cells`."""
    out = df.copy()
    for col in ("ceiling_cliff_index", "pct_zero_ceiling", "multi_airport_overlap_share"):
        if col in out.columns:
            sc = faa_scalers.get(col, {})
            mean_v = float(sc.get("mean", out[col].mean()))
            std_v = float(sc.get("std", out[col].std())) or 1.0
            out[f"{col}_z"] = (pd.to_numeric(out[col], errors="coerce") - mean_v) / std_v
    if "total_cells" in out.columns:
        out["log_total_cells"] = np.log1p(
            np.maximum(0.0, pd.to_numeric(out["total_cells"], errors="coerce"))
        )
    return out


def run_h1a_faa_static_analysis(
    paths: ProjectPaths,
    *,
    permutations: int = 999,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run Section 3.1 (H1a) FAA LAANC spatial Moran's I, NB/Binomial GLMs & Gold NLP audit."""
    verify_freeze_manifest(paths.frozen_dir)
    paths.ensure_dirs()

    inc_df = pd.read_parquet(paths.frozen_dir / "faa_incidents.parquet")
    aq_df = pd.read_parquet(paths.frozen_dir / "faa_airport_quarter.parquet")
    hub_gdf = gpd.read_file(paths.frozen_dir / "faa_hub_grids.gpkg")
    gold_df = pd.read_csv(paths.frozen_dir / "faa_gold_audit_240.csv")
    feat_man = json.loads((paths.frozen_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    faa_scalers = feat_man.get("faa_scalers", {})

    # 1. Deterministic regex parser benchmark on faa_gold_audit_240.csv
    airports_lookup = (
        aq_df[
            [
                c
                for c in (
                    "airport_faaid",
                    "airport_icao",
                    "airport_name",
                    "total_cells",
                    "centroid_lat",
                    "centroid_lon",
                )
                if c in aq_df.columns
            ]
        ]
        .drop_duplicates(subset=["airport_faaid"])
        .reset_index(drop=True)
    )
    nlp_summary, nlp_table_df = evaluate_regex_parser_on_gold(gold_df, airports_df=airports_lookup)
    nlp_table_df.to_csv(paths.tables_dir / "faa_nlp_benchmark_cpu.csv", index=False)

    # 2. Global & Local Moran's I across KPIT/KAGC + core FAA LAANC hub grids
    moran_summary, moran_table_df = compute_hub_morans_i(
        hub_gdf, permutations=permutations, seed=seed
    )
    moran_table_df.to_csv(paths.tables_dir / "h1a_morans_i_hubs.csv", index=False)

    # 3. Airport x fiscal_quarter Negative Binomial GLMs with offset=log(total_sightings)
    aq_std = _standardize_with_train_scalers(aq_df, faa_scalers)
    aq_x_z = [
        "ceiling_cliff_index_z",
        "pct_zero_ceiling_z",
        "multi_airport_overlap_share_z",
        "log_total_cells",
    ]
    aq_nb_close = fit_exposure_nb_glm(
        aq_std,
        y_col="close_or_evasive_count",
        exposure_col="total_sightings",
        x_cols=aq_x_z,
        fe_col="airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )
    aq_nb_severe_exceed = fit_exposure_nb_glm(
        aq_std,
        y_col="severe_or_exceed_count",
        exposure_col="total_sightings",
        x_cols=aq_x_z,
        fe_col="airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )
    aq_nb_exceed400 = fit_exposure_nb_glm(
        aq_std,
        y_col="exceeds_400ft_count",
        exposure_col="total_sightings",
        x_cols=aq_x_z,
        fe_col="airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )
    aq_nb_apch = fit_exposure_nb_glm(
        aq_std,
        y_col="approach_departure_count",
        exposure_col="total_sightings",
        x_cols=aq_x_z,
        fe_col="airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )

    # 4. Incident-level Binomial Logit GLMs on matched LAANC airport incidents
    inc_matched = inc_df.loc[inc_df["airport_faaid"].notna()].copy()
    inc_matched["severe_or_exceed"] = (
        (inc_matched["is_close_or_evasive"] > 0) | (inc_matched["exceeds_400ft"] > 0)
    ).astype(int)
    inc_std = _standardize_with_train_scalers(inc_matched, faa_scalers)
    inc_x_z = [
        "ceiling_cliff_index_z",
        "pct_zero_ceiling_z",
        "multi_airport_overlap_share_z",
        "log_total_cells",
        "is_approach_departure",
    ]
    inc_logit_close = fit_incident_binomial_glm(
        inc_std,
        y_col="is_close_or_evasive",
        x_cols=inc_x_z,
        fe_col="primary_airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )
    inc_logit_severe_exceed = fit_incident_binomial_glm(
        inc_std,
        y_col="severe_or_exceed",
        x_cols=inc_x_z,
        fe_col="primary_airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )
    inc_alt_known = inc_std.loc[inc_std["altitude_known"].astype(bool)].copy()
    inc_logit_exceed400 = fit_incident_binomial_glm(
        inc_alt_known,
        y_col="exceeds_400ft",
        x_cols=inc_x_z,
        fe_col="primary_airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
    )

    # 5. Holm-Bonferroni adjustment across H1a focal morphology tests
    def _extract_term(model_res: dict[str, Any], term_name: str) -> dict[str, Any]:
        for c in model_res["coefficients"]:
            if c["term"] == term_name:
                return c
        raise KeyError(f"Term {term_name!r} missing from model {model_res['y_col']!r}")

    conf_specs = [
        ("aq_nb_close_or_evasive:ceiling_cliff_index_z", aq_nb_close, "ceiling_cliff_index_z"),
        ("aq_nb_close_or_evasive:pct_zero_ceiling_z", aq_nb_close, "pct_zero_ceiling_z"),
        (
            "aq_nb_severe_or_exceed:ceiling_cliff_index_z",
            aq_nb_severe_exceed,
            "ceiling_cliff_index_z",
        ),
        ("aq_nb_severe_or_exceed:pct_zero_ceiling_z", aq_nb_severe_exceed, "pct_zero_ceiling_z"),
        (
            "inc_logit_close_or_evasive:ceiling_cliff_index_z",
            inc_logit_close,
            "ceiling_cliff_index_z",
        ),
        ("inc_logit_close_or_evasive:pct_zero_ceiling_z", inc_logit_close, "pct_zero_ceiling_z"),
        (
            "inc_logit_severe_or_exceed:ceiling_cliff_index_z",
            inc_logit_severe_exceed,
            "ceiling_cliff_index_z",
        ),
        (
            "inc_logit_severe_or_exceed:pct_zero_ceiling_z",
            inc_logit_severe_exceed,
            "pct_zero_ceiling_z",
        ),
    ]
    raw_pvals = [_extract_term(m, t)["p_cluster"] for _, m, t in conf_specs]
    holm_pvals = holm_adjust(raw_pvals)
    conf_family: list[dict[str, Any]] = []
    for (test_id, m, t), p_holm in zip(conf_specs, holm_pvals, strict=True):
        c_row = _extract_term(m, t)
        conf_family.append(
            {
                "test_id": test_id,
                "model_type": m["model_type"],
                "y_col": m["y_col"],
                "term": t,
                "coef": c_row["coef"],
                "effect_multiplier": c_row.get("irr", c_row.get("odds_ratio")),
                "se_cluster": c_row["se_cluster"],
                "z_cluster": c_row["z_cluster"],
                "p_cluster": c_row["p_cluster"],
                "p_hc3": c_row["p_hc3"],
                "p_holm": p_holm,
                "significant_holm_05": bool(p_holm < 0.05),
            }
        )

    # Assemble tidy regression table CSV
    glm_table_rows: list[dict[str, Any]] = []
    for spec_label, model_dict in (
        ("aq_nb_close_or_evasive", aq_nb_close),
        ("aq_nb_severe_or_exceed", aq_nb_severe_exceed),
        ("aq_nb_exceeds_400ft", aq_nb_exceed400),
        ("aq_nb_approach_departure", aq_nb_apch),
        ("inc_logit_close_or_evasive", inc_logit_close),
        ("inc_logit_severe_or_exceed", inc_logit_severe_exceed),
        ("inc_logit_exceeds_400ft_known_alt", inc_logit_exceed400),
    ):
        for c in model_dict["coefficients"]:
            glm_table_rows.append(
                {
                    "specification": spec_label,
                    "model_type": model_dict["model_type"],
                    "y_col": model_dict["y_col"],
                    "n_obs": model_dict["n_obs"],
                    "n_clusters": model_dict["n_clusters"],
                    "term": c["term"],
                    "coef": c["coef"],
                    "irr_or_odds_ratio": c.get("irr", c.get("odds_ratio")),
                    "se_cluster": c["se_cluster"],
                    "z_cluster": c["z_cluster"],
                    "p_cluster": c["p_cluster"],
                    "se_hc3": c["se_hc3"],
                    "z_hc3": c["z_hc3"],
                    "p_hc3": c["p_hc3"],
                    "ci95_low_cluster": c["ci95_low_cluster"],
                    "ci95_high_cluster": c["ci95_high_cluster"],
                }
            )
    pd.DataFrame(glm_table_rows).to_csv(paths.tables_dir / "h1a_faa_glm_results.csv", index=False)

    # Strip large fitted_mu arrays before JSON serialization
    def _strip_fitted(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if k != "fitted_mu"}

    payload = _clean_for_json(
        {
            "schema_version": "1.0",
            "hypothesis": "H1a",
            "generated_at_utc": utc_now_iso(),
            "scope_note": (
                "Associational spatial and count-GLM analysis of FAA LAANC static ceiling "
                "morphology and non-leaky UAS sighting reports; no causal claims."
            ),
            "sample_summary": {
                "faa_incidents_total": int(len(inc_df)),
                "faa_incidents_matched": int(len(inc_matched)),
                "faa_airport_quarter_rows": int(len(aq_df)),
                "faa_unique_matched_airports": int(aq_df["airport_faaid"].nunique()),
                "faa_hub_polygons": int(len(hub_gdf)),
                "faa_gold_audit_rows": int(len(gold_df)),
            },
            "nlp_regex_baseline_gold_240": nlp_summary,
            "morans_i": moran_summary,
            "airport_quarter_nb_glms": {
                "close_or_evasive_count": _strip_fitted(aq_nb_close),
                "severe_or_exceed_count": _strip_fitted(aq_nb_severe_exceed),
                "exceeds_400ft_count": _strip_fitted(aq_nb_exceed400),
                "approach_departure_count": _strip_fitted(aq_nb_apch),
            },
            "incident_binomial_glms": {
                "is_close_or_evasive": inc_logit_close,
                "severe_or_exceed": inc_logit_severe_exceed,
                "exceeds_400ft_known_altitude": inc_logit_exceed400,
            },
            "confirmatory_family_holm": conf_family,
        }
    )

    out_json = paths.metrics_dir / "h1a_faa_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


__all__ = [
    "compute_hub_morans_i",
    "evaluate_regex_parser_on_gold",
    "fit_exposure_nb_glm",
    "fit_incident_binomial_glm",
    "run_h1a_faa_static_analysis",
]
