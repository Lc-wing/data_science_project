"""Counterfactual 3D route-grid rerouting + terminal slot-holding Pareto engine (H3: P0/P1/P2)."""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from airspace_grid.config import GRID_3D_SPEC, RANDOM_SEED, Grid3DSpec, ProjectPaths, utc_now_iso
from airspace_grid.evaluation import day_block_bootstrap_ci
from airspace_grid.grid.freeze import verify_freeze_manifest
from airspace_grid.grid.trajair_voxelizer import (
    build_3d_grid_edges,
    is_terminal_approach_voxel,
)

DEFAULT_VAL_THRESHOLD_GRID: tuple[float, ...] = (
    0.0005,
    0.001,
    0.002,
    0.0035,
    0.005,
    0.008,
    0.012,
    0.020,
    0.035,
    0.060,
    0.100,
    0.180,
    0.300,
)

SLOT_HOLD_CANDIDATES_S: tuple[int, ...] = (60, 120, 180)

_HAZARD_COL_PRIORITY: tuple[str, ...] = (
    "p_hazard_fused_cal",
    "p_hazard_gpu_cal",
    "p_hazard_cal",
    "p_hazard_lgbm_cal",
    "p_hat",
    "p_hazard",
)
_FLOW_COL_PRIORITY: tuple[str, ...] = (
    "y_flow_hat_fused",
    "y_flow_hat_gpu",
    "y_flow_hat_stgat",
    "y_flow_hat",
    "y_flow_hat_lgbm",
)

CompiledTrack = tuple[str, str, str, float, list[dict[str, Any]]]
CompiledDay = tuple[str, list[CompiledTrack]]


def _resolve_prediction_columns(
    pred_df: pd.DataFrame,
    *,
    p_col: str | None = None,
    flow_col: str | None = None,
) -> tuple[str, str]:
    """Identify calibrated hazard probability and flow forecast columns in a prediction table."""
    resolved_p = p_col
    if resolved_p is None:
        resolved_p = next((c for c in _HAZARD_COL_PRIORITY if c in pred_df.columns), None)
    if resolved_p is None or resolved_p not in pred_df.columns:
        raise ValueError(
            f"Could not resolve calibrated hazard column in {list(pred_df.columns)}; "
            f"expected one of {_HAZARD_COL_PRIORITY}."
        )

    resolved_f = flow_col
    if resolved_f is None:
        resolved_f = next((c for c in _FLOW_COL_PRIORITY if c in pred_df.columns), None)
    if resolved_f is None or resolved_f not in pred_df.columns:
        raise ValueError(
            f"Could not resolve flow forecast column in {list(pred_df.columns)}; "
            f"expected one of {_FLOW_COL_PRIORITY}."
        )
    return resolved_p, resolved_f


def discover_prediction_arms(predictions_dir: Path) -> dict[str, dict[str, Any]]:
    """Load `P2-LGBM` and automatically include `P2-GPU` whenever `gpu_fused_*` exists on disk."""
    pdir = Path(predictions_dir)
    lgbm_val_path = pdir / "lgbm_val_predictions.parquet"
    lgbm_test_path = pdir / "lgbm_test_predictions.parquet"
    if not (lgbm_val_path.is_file() and lgbm_test_path.is_file()):
        raise FileNotFoundError(
            f"Missing required LightGBM Val/Test predictions in {pdir}: "
            f"{lgbm_val_path.name}, {lgbm_test_path.name}"
        )

    arms: dict[str, dict[str, Any]] = {
        "P2-LGBM": {
            "val": pd.read_parquet(lgbm_val_path),
            "test": pd.read_parquet(lgbm_test_path),
            "arm_name": "lgbm",
            "policy_label": "P2-LGBM (Predictive Dynamic 3D Grid Management)",
            "p_col": "p_hazard_lgbm_cal",
            "flow_col": "y_flow_hat_lgbm",
        }
    }

    gpu_val_path = pdir / "gpu_fused_val_predictions.parquet"
    gpu_test_path = pdir / "gpu_fused_test_predictions.parquet"
    if gpu_val_path.is_file() and gpu_test_path.is_file():
        arms["P2-GPU"] = {
            "val": pd.read_parquet(gpu_val_path),
            "test": pd.read_parquet(gpu_test_path),
            "arm_name": "gpu_fused",
            "policy_label": "P2-GPU (Meta-Fused ST-GATv2 + Qwen3.8-27B Dynamic 3D Management)",
            "p_col": "p_hazard_fused_cal",
            "flow_col": "y_flow_hat_fused",
        }

    return arms


def _split_flight_paths(
    flight_paths: pd.DataFrame | Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize `flight_paths` input into disjoint `(val_paths_df, test_paths_df)` DataFrames."""
    if isinstance(flight_paths, Mapping):
        if "test" not in flight_paths:
            raise ValueError("Mapping flight_paths must include a 'test' DataFrame.")
        test_df = flight_paths["test"].copy().reset_index(drop=True)
        val_df = (
            flight_paths["val"].copy().reset_index(drop=True)
            if "val" in flight_paths
            else pd.DataFrame(columns=test_df.columns)
        )
        return val_df, test_df

    if "split" not in flight_paths.columns:
        raise ValueError("DataFrame flight_paths must contain a 'split' column ('val'/'test').")
    val_df = flight_paths.loc[flight_paths["split"] == "val"].copy().reset_index(drop=True)
    test_df = flight_paths.loc[flight_paths["split"] == "test"].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("flight_paths contains zero 'test' rows.")
    return val_df, test_df


def _precompile_day_tracks(paths_df: pd.DataFrame) -> list[CompiledDay]:
    """Pre-extract chronologically sorted flight tracks per day once for fast threshold sweeps."""
    if paths_df.empty:
        return []
    sorted_df = paths_df.sort_values(
        ["date", "flight_track_id", "step_idx"], kind="mergesort"
    ).reset_index(drop=True)

    by_day: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in sorted_df.itertuples(index=False):
        dt_str = str(row.date)
        tid_str = str(row.flight_track_id)
        step_dict = {
            "flight_track_id": tid_str,
            "aircraft_id": str(row.aircraft_id),
            "date": dt_str,
            "split": str(row.split),
            "step_idx": int(row.step_idx),
            "entry_time_s": float(row.entry_time_s),
            "dwell_seconds": int(row.dwell_seconds),
            "window_idx": int(row.window_idx),
            "cell_id": str(row.cell_id),
            "ix": int(row.ix),
            "iy": int(row.iy),
            "iz": int(row.iz),
            "is_terminal_approach_cell": bool(row.is_terminal_approach_cell),
            "segment_dist_km": float(row.segment_dist_km),
        }
        by_day.setdefault(dt_str, {}).setdefault(tid_str, []).append(step_dict)

    compiled: list[CompiledDay] = []
    for dt_str in sorted(by_day.keys()):
        day_tracks_raw: list[tuple[float, str, CompiledTrack]] = []
        for tid_str, st_list in by_day[dt_str].items():
            t0 = float(st_list[0]["entry_time_s"])
            ac_id = str(st_list[0]["aircraft_id"])
            sp_str = str(st_list[0]["split"])
            orig_km = float(sum(float(s["segment_dist_km"]) for s in st_list))
            day_tracks_raw.append((t0, tid_str, (tid_str, ac_id, sp_str, orig_km, st_list)))
        day_tracks_raw.sort(key=lambda item: (item[0], item[1]))
        compiled.append((dt_str, [item[2] for item in day_tracks_raw]))
    return compiled


def _parse_cell_coords(cell_id: str, spec: Grid3DSpec = GRID_3D_SPEC) -> dict[str, Any]:
    """Parse canonical `'C_x06_y04_z0'` identifier into 3D grid indices & metric coordinates."""
    parts = str(cell_id).split("_")
    ix = int(parts[1][1:])
    iy = int(parts[2][1:])
    iz = int(parts[3][1:])
    x_c = spec.x_bounds_km[0] + (ix + 0.5) * spec.dx_km
    y_c = spec.y_bounds_km[0] + (iy + 0.5) * spec.dy_km
    z_lo, z_hi = spec.z_bands_m[iz]
    z_c_km = 0.5 * (z_lo + z_hi) / 1000.0
    is_term = bool(is_terminal_approach_voxel(ix, iy, iz, spec))
    is_static_laanc_outer_l1 = bool((iz == 0) and (not is_term) and (abs(y_c) <= 0.85))
    return {
        "cell_id": str(cell_id),
        "ix": ix,
        "iy": iy,
        "iz": iz,
        "x_center_km": float(x_c),
        "y_center_km": float(y_c),
        "z_center_km": float(z_c_km),
        "is_terminal_approach_cell": is_term,
        "is_term_l1": bool(is_term and iz == 0),
        "is_static_laanc_outer_l1": is_static_laanc_outer_l1,
    }


def _build_graph_structures(
    all_cell_ids: set[str],
    edges_df: pd.DataFrame | None,
    spec: Grid3DSpec = GRID_3D_SPEC,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[str, float, bool]]]]:
    """Build per-cell metadata map and 6-connected adjacency list `(dst_id, dist_km, is_vert)`."""
    cell_meta: dict[str, dict[str, Any]] = {
        cid: _parse_cell_coords(cid, spec) for cid in sorted(all_cell_ids)
    }
    if edges_df is None:
        meta_table = pd.DataFrame(list(cell_meta.values()))
        resolved_edges = build_3d_grid_edges(meta_table, spec=spec)
    else:
        resolved_edges = edges_df
        for col in ("src_cell_id", "dst_cell_id"):
            for cid in resolved_edges[col].astype(str).unique().tolist():
                if cid not in cell_meta:
                    cell_meta[cid] = _parse_cell_coords(cid, spec)

    adj: dict[str, list[tuple[str, float, bool]]] = {cid: [] for cid in cell_meta}
    for row in resolved_edges.itertuples(index=False):
        src = str(row.src_cell_id)
        dst = str(row.dst_cell_id)
        dist_km = float(row.dist_km)
        is_vert = (
            int(getattr(row, "delta_iz", 0)) != 0
            or str(getattr(row, "edge_type", "")) == "vertical"
        )
        adj.setdefault(src, []).append((dst, dist_km, is_vert))
    return cell_meta, adj


def _build_causal_forecast_lookup(
    pred_df: pd.DataFrame,
    *,
    p_col: str,
    flow_col: str,
) -> dict[tuple[str, str, int], tuple[float, float]]:
    """Map prediction row `(cell_id, date, u)` strictly onto NEXT window `(cell_id, date, u + 1)`.

    CRITICAL CAUSAL GUARDRAIL:
    In `trajair_3d_panel.parquet` and `lgbm_*_predictions.parquet`, row `window_idx = u` holds
    the causal forecast produced at the end of window `u` for target window `w = u + 1`.
    Thus target window `w >= 1` reads strictly from row `u = w - 1`, and target window `w == 0`
    has NO entry in this dictionary (forcing fallback to the `Train`-only static cell prior).
    """
    lookup: dict[tuple[str, str, int], tuple[float, float]] = {}
    cids = pred_df["cell_id"].astype(str).tolist()
    dates = pred_df["date"].astype(str).tolist()
    wins = pred_df["window_idx"].to_numpy(dtype=np.int64).tolist()
    p_vals = np.clip(pred_df[p_col].to_numpy(dtype=np.float64), 0.0, 1.0).tolist()
    f_vals = np.maximum(pred_df[flow_col].to_numpy(dtype=np.float64), 0.0).tolist()

    for cid, dt_iso, u_idx, p_v, f_v in zip(cids, dates, wins, p_vals, f_vals, strict=False):
        lookup[(cid, dt_iso, int(u_idx) + 1)] = (float(p_v), float(f_v))
    return lookup


def _build_causal_wind_lookup(
    weather_panel_df: pd.DataFrame | None,
) -> dict[tuple[str, int], tuple[float, float]]:
    """Map `(date, window_idx = u)` ASOS crosswind & gust excess onto target `w = u + 1`."""
    if weather_panel_df is None or weather_panel_df.empty:
        return {}
    cols_needed = {"date", "window_idx", "abs_wind_cross_ms_t", "wind_gust_ms_t"}
    if not cols_needed.issubset(set(weather_panel_df.columns)):
        return {}

    dedup = weather_panel_df[
        ["date", "window_idx", "abs_wind_cross_ms_t", "wind_gust_ms_t", "wind_along_ms_t"]
        if "wind_along_ms_t" in weather_panel_df.columns
        else ["date", "window_idx", "abs_wind_cross_ms_t", "wind_gust_ms_t"]
    ].drop_duplicates(subset=["date", "window_idx"])

    wind_map: dict[tuple[str, int], tuple[float, float]] = {}
    for row in dedup.itertuples(index=False):
        xw = abs(float(row.abs_wind_cross_ms_t))
        along = abs(float(getattr(row, "wind_along_ms_t", 0.0)))
        sustained = math.hypot(xw, along)
        gust_ex = max(0.0, float(row.wind_gust_ms_t) - sustained)
        wind_map[(str(row.date), int(row.window_idx) + 1)] = (xw, gust_ex)
    return wind_map


def _shift_window_idx(orig_entry_s: float, orig_win_idx: int, delay_s: float) -> int:
    """Update 15-minute `window_idx` (`0..55`) when `entry_time_s` shifts forward by `delay_s`."""
    if delay_s <= 0.0:
        return int(orig_win_idx)
    offset_in_win = float(orig_entry_s) % 900.0
    win_shift = int((offset_in_win + float(delay_s)) // 900.0)
    return min(55, max(0, int(orig_win_idx) + win_shift))


def _step_slots_60s(entry_time_s: float, dwell_seconds: int) -> range:
    """Return inclusive range of integer 60-second clock slots occupied by a traversal step."""
    s0 = int(entry_time_s // 60.0)
    end_s = entry_time_s + max(dwell_seconds, 1) - 1.0
    s1 = int((end_s if end_s > entry_time_s else entry_time_s) // 60.0)
    return range(s0, s1 + 1)


def _chord_dist_km(c_a: dict[str, Any], c_b: dict[str, Any]) -> float:
    """Compute 3D Manhattan grid distance (`km`) between two voxel centers (admissible A* h)."""
    return (
        abs(c_a["x_center_km"] - c_b["x_center_km"])
        + abs(c_a["y_center_km"] - c_b["y_center_km"])
        + abs(c_a["z_center_km"] - c_b["z_center_km"])
    )


def _astar_min_cost_3d(
    start_cid: str,
    goal_cid: str,
    *,
    adj: dict[str, list[tuple[str, float, bool]]],
    cell_meta: dict[str, dict[str, Any]],
    node_penalty_fn: Any,
    max_hops: int = 16,
) -> list[str] | None:
    """Find min-cost 6-connected 3D path from `start_cid` to `goal_cid` avoiding terminal L1 box."""
    if start_cid == goal_cid:
        return [start_cid]
    if start_cid not in cell_meta or goal_cid not in cell_meta:
        return None

    goal_info = cell_meta[goal_cid]
    gx, gy, gz = goal_info["x_center_km"], goal_info["y_center_km"], goal_info["z_center_km"]
    st_info = cell_meta[start_cid]
    h0 = (
        abs(st_info["x_center_km"] - gx)
        + abs(st_info["y_center_km"] - gy)
        + abs(st_info["z_center_km"] - gz)
    )

    open_heap: list[tuple[float, float, int, str]] = [(h0, 0.0, 0, start_cid)]
    best_g: dict[str, float] = {start_cid: 0.0}
    came_from: dict[str, str] = {}
    pen_cache: dict[str, float] = {}

    while open_heap:
        _, g_cur, hops_cur, cur = heapq.heappop(open_heap)
        if cur == goal_cid:
            path = [goal_cid]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            return path

        if g_cur > best_g.get(cur, math.inf) + 1e-12:
            continue
        if hops_cur >= max_hops:
            continue

        for nbr, edge_km, is_vert in adj.get(cur, ()):
            nbr_info = cell_meta[nbr]
            # Transit detours must never intrude into un-scheduled terminal L1 approach voxels!
            if nbr != goal_cid and nbr_info["is_term_l1"]:
                continue
            pen = pen_cache.get(nbr)
            if pen is None:
                pen = float(node_penalty_fn(nbr))
                pen_cache[nbr] = pen
            step_cost = edge_km + (0.05 if is_vert else 0.0) + pen
            g_cand = g_cur + step_cost
            if g_cand + 1e-12 < best_g.get(nbr, math.inf):
                best_g[nbr] = g_cand
                came_from[nbr] = cur
                h_nbr = (
                    abs(nbr_info["x_center_km"] - gx)
                    + abs(nbr_info["y_center_km"] - gy)
                    + abs(nbr_info["z_center_km"] - gz)
                )
                heapq.heappush(open_heap, (g_cand + h_nbr, g_cand, hops_cur + 1, nbr))

    return None


def _simulate_policy_rows(
    compiled_days: list[CompiledDay],
    *,
    mode: str,
    tau: float | None,
    forecast_lookup: dict[tuple[str, str, int], tuple[float, float]],
    wind_lookup: dict[tuple[str, int], tuple[float, float]],
    cell_meta: dict[str, dict[str, Any]],
    adj: dict[str, list[tuple[str, float, bool]]],
    static_caps: dict[str, float],
    train_priors: dict[str, tuple[float, float]],
    gamma_cross: float = 0.035,
    gamma_gust: float = 0.12,
) -> list[dict[str, Any]]:
    """Simulate `P0`, `P1`, or `P2(tau)` chronologically day-by-day on precompiled flight demand."""
    realized_rows: list[dict[str, Any]] = []
    if mode == "P0":
        for _, day_tracks in compiled_days:
            for _, _, _, orig_dist_km, orig_steps in day_tracks:
                for st in orig_steps:
                    realized_rows.append(
                        {
                            **st,
                            "hold_delay_s": 0.0,
                            "rerouted_step": False,
                            "vertical_shift_step": False,
                            "orig_track_dist_km": orig_dist_km,
                        }
                    )
        return realized_rows

    tau_val = float(tau) if tau is not None else 1.0
    alpha_q = min(0.49, max(1e-4, tau_val))
    z_upper = float(stats.norm.ppf(1.0 - alpha_q))
    default_prior = (0.0005, 0.05)

    def _query_forecast(cid: str, dt_iso: str, target_w: int) -> tuple[float, float]:
        if target_w <= 0:
            return train_priors.get(cid, default_prior)
        res = forecast_lookup.get((cid, dt_iso, target_w))
        return res if res is not None else train_priors.get(cid, default_prior)

    def _dynamic_cap(cid: str, dt_iso: str, target_w: int) -> float:
        c_stat = static_caps.get(cid, 1.0)
        if mode != "P2" or target_w <= 0:
            return c_stat
        w_pair = wind_lookup.get((dt_iso, target_w))
        if w_pair is None:
            return c_stat
        decay = math.exp(-gamma_cross * w_pair[0] - gamma_gust * w_pair[1])
        return max(1.0, c_stat * max(0.50, min(1.0, decay)))

    def _is_cell_triggered_p2(
        cid: str,
        dt_iso: str,
        target_w: int,
        win_occ_excluding_self: int,
    ) -> bool:
        p_hat, mu_hat = _query_forecast(cid, dt_iso, target_w)
        if p_hat > tau_val:
            return True
        c_dyn = _dynamic_cap(cid, dt_iso, target_w)
        q_upper = mu_hat + 0.65 * z_upper * math.sqrt(max(mu_hat, 0.02))
        if q_upper > c_dyn and p_hat >= 0.85 * tau_val:
            return True
        if (win_occ_excluding_self + 1) > c_dyn and p_hat >= 0.85 * tau_val:
            return True
        return False

    for dt_str, day_tracks in compiled_days:
        slot_ledger: dict[tuple[str, int], set[str]] = {}
        win_ledger: dict[tuple[str, int], set[str]] = {}

        for tid_str, ac_id, sp_str, orig_dist_km, orig_steps in day_tracks:
            n_k = len(orig_steps)

            # 1. Pre-entry temporal slot holding check on un-bypassable terminal L1 cells
            chosen_delay_s = 0.0
            if mode == "P2":
                has_triggered_term_contention = False
                for st in orig_steps:
                    if not (st["is_terminal_approach_cell"] and st["iz"] == 0):
                        continue
                    cid = st["cell_id"]
                    w_cur = st["window_idx"]
                    s_range = _step_slots_60s(st["entry_time_s"], st["dwell_seconds"])
                    co_occ_now = False
                    for sl in s_range:
                        occ_set = slot_ledger.get((cid, sl))
                        if occ_set and (len(occ_set) > 1 or ac_id not in occ_set):
                            co_occ_now = True
                            break
                    if not co_occ_now:
                        continue
                    w_set = win_ledger.get((cid, w_cur))
                    win_occ_other = (
                        (len(w_set) - (1 if (w_set and ac_id in w_set) else 0)) if w_set else 0
                    )
                    if _is_cell_triggered_p2(cid, dt_str, w_cur, win_occ_other):
                        has_triggered_term_contention = True
                        break

                if has_triggered_term_contention:

                    def _count_track_conflicts(
                        cand_delay: float,
                        _steps: list[dict[str, Any]] = orig_steps,
                        _s_ledger: dict[tuple[str, int], set[str]] = slot_ledger,
                        _ac: str = ac_id,
                    ) -> tuple[int, int]:
                        term_c = 0
                        tot_c = 0
                        for st_i in _steps:
                            c_i = st_i["cell_id"]
                            t_i = st_i["entry_time_s"] + cand_delay
                            d_i = st_i["dwell_seconds"]
                            is_tl1 = st_i["is_terminal_approach_cell"] and st_i["iz"] == 0
                            for sl in _step_slots_60s(t_i, d_i):
                                s_set = _s_ledger.get((c_i, sl))
                                if s_set:
                                    others = len(s_set) - (1 if _ac in s_set else 0)
                                    if others > 0:
                                        tot_c += others
                                        if is_tl1:
                                            term_c += others
                        return term_c, tot_c

                    base_score = _count_track_conflicts(0.0)
                    best_score = base_score
                    for cand_dt in SLOT_HOLD_CANDIDATES_S:
                        sc = _count_track_conflicts(float(cand_dt))
                        if sc < best_score:
                            best_score = sc
                            chosen_delay_s = float(cand_dt)
                            if sc == (0, 0):
                                break

            if chosen_delay_s > 0.0:
                shifted_steps = [
                    {
                        **st,
                        "entry_time_s": st["entry_time_s"] + chosen_delay_s,
                        "window_idx": _shift_window_idx(
                            st["entry_time_s"], st["window_idx"], chosen_delay_s
                        ),
                    }
                    for st in orig_steps
                ]
            else:
                shifted_steps = [dict(st) for st in orig_steps]

            # 2. Identify anchored vs detourable interior transit steps
            if n_k <= 2:
                final_steps = [
                    {
                        **st,
                        "hold_delay_s": chosen_delay_s,
                        "rerouted_step": False,
                        "vertical_shift_step": False,
                        "orig_track_dist_km": orig_dist_km,
                    }
                    for st in shifted_steps
                ]
            else:
                step_triggered = [False] * n_k
                for idx in range(1, n_k - 1):
                    st = shifted_steps[idx]
                    if st["is_terminal_approach_cell"] and st["iz"] == 0:
                        continue
                    cid = st["cell_id"]
                    w_cur = st["window_idx"]
                    w_set = win_ledger.get((cid, w_cur))
                    win_occ_other = (
                        (len(w_set) - (1 if (w_set and ac_id in w_set) else 0)) if w_set else 0
                    )
                    if mode == "P1":
                        c_stat = static_caps.get(cid, 1.0)
                        if (
                            cell_meta[cid]["is_static_laanc_outer_l1"]
                            or (win_occ_other + 1) > c_stat
                        ):
                            step_triggered[idx] = True
                    elif mode == "P2":
                        if _is_cell_triggered_p2(cid, dt_str, w_cur, win_occ_other):
                            step_triggered[idx] = True

                if not any(step_triggered):
                    final_steps = [
                        {
                            **st,
                            "hold_delay_s": chosen_delay_s,
                            "rerouted_step": False,
                            "vertical_shift_step": False,
                            "orig_track_dist_km": orig_dist_km,
                        }
                        for st in shifted_steps
                    ]
                else:
                    rebuilt: list[dict[str, Any]] = []
                    cursor = 0
                    while cursor < n_k:
                        if cursor == n_k - 1 or not step_triggered[cursor + 1]:
                            rebuilt.append(
                                {
                                    **shifted_steps[cursor],
                                    "hold_delay_s": chosen_delay_s,
                                    "rerouted_step": False,
                                    "vertical_shift_step": False,
                                }
                            )
                            cursor += 1
                            continue

                        a_idx = cursor
                        b_idx = cursor + 2
                        while b_idx < n_k - 1 and step_triggered[b_idx]:
                            b_idx += 1

                        st_a = shifted_steps[a_idx]
                        st_b = shifted_steps[b_idx]
                        rebuilt.append(
                            {
                                **st_a,
                                "hold_delay_s": chosen_delay_s,
                                "rerouted_step": False,
                                "vertical_shift_step": False,
                            }
                        )

                        u_cid = st_a["cell_id"]
                        v_cid = st_b["cell_id"]
                        orig_span_cells = [
                            shifted_steps[k]["cell_id"] for k in range(a_idx, b_idx + 1)
                        ]
                        rep_w = shifted_steps[a_idx + 1]["window_idx"]
                        span_dwell = max(
                            1,
                            sum(shifted_steps[k]["dwell_seconds"] for k in range(a_idx + 1, b_idx)),
                        )
                        rep_slots = list(
                            _step_slots_60s(shifted_steps[a_idx + 1]["entry_time_s"], span_dwell)
                        )

                        if mode == "P1":

                            def _p1_penalty(
                                cand_cid: str,
                                _w: int = rep_w,
                                _w_ledger: dict[tuple[str, int], set[str]] = win_ledger,
                                _ac: str = ac_id,
                            ) -> float:
                                c_s = static_caps.get(cand_cid, 1.0)
                                w_s = _w_ledger.get((cand_cid, _w))
                                occ = (
                                    (len(w_s) - (1 if (w_s and _ac in w_s) else 0)) if w_s else 0
                                )
                                pen = (
                                    2.8 if cell_meta[cand_cid]["is_static_laanc_outer_l1"] else 0.0
                                )
                                if (occ + 1) > c_s:
                                    pen += 4.0 * (1.0 + (occ + 1 - c_s) / max(c_s, 1.0))
                                return pen

                            penalty_fn = _p1_penalty
                        else:

                            def _p2_penalty(
                                cand_cid: str,
                                _w: int = rep_w,
                                _slots: list[int] = rep_slots,
                                _dt: str = dt_str,
                                _w_ledger: dict[tuple[str, int], set[str]] = win_ledger,
                                _s_ledger: dict[tuple[str, int], set[str]] = slot_ledger,
                                _ac: str = ac_id,
                            ) -> float:
                                p_h, mu_h = _query_forecast(cand_cid, _dt, _w)
                                c_d = _dynamic_cap(cand_cid, _dt, _w)
                                c_s = static_caps.get(cand_cid, 1.0)
                                cap_eff = min(c_d, c_s)
                                w_s = _w_ledger.get((cand_cid, _w))
                                w_occ = (
                                    (len(w_s) - (1 if (w_s and _ac in w_s) else 0)) if w_s else 0
                                )
                                s_occ = 0
                                for sl in _slots:
                                    sl_s = _s_ledger.get((cand_cid, sl))
                                    if sl_s:
                                        cnt = len(sl_s) - (1 if _ac in sl_s else 0)
                                        if cnt > s_occ:
                                            s_occ = cnt
                                is_trig = _is_cell_triggered_p2(cand_cid, _dt, _w, w_occ)
                                load_ratio = (mu_h + float(w_occ)) / max(cap_eff, 1.0)
                                overload_pen = (
                                    5.0 * (1.0 + (float(w_occ + 1) - cap_eff) / max(cap_eff, 1.0))
                                    if (w_occ + 1) > cap_eff
                                    else 0.0
                                )
                                return (
                                    6.0 * p_h
                                    + (2.5 if is_trig else 0.0)
                                    + 6.0 * float(s_occ)
                                    + overload_pen
                                    + 0.4 * load_ratio
                                )

                            penalty_fn = _p2_penalty

                        max_hops = min(18, max(8, 2 * (b_idx - a_idx) + 4))
                        astar_cells = _astar_min_cost_3d(
                            u_cid,
                            v_cid,
                            adj=adj,
                            cell_meta=cell_meta,
                            node_penalty_fn=penalty_fn,
                            max_hops=max_hops,
                        )

                        if (
                            astar_cells is None
                            or astar_cells == orig_span_cells
                            or len(astar_cells) < 2
                        ):
                            for k in range(a_idx + 1, b_idx):
                                rebuilt.append(
                                    {
                                        **shifted_steps[k],
                                        "hold_delay_s": chosen_delay_s,
                                        "rerouted_step": False,
                                        "vertical_shift_step": False,
                                    }
                                )
                        else:
                            orig_graph_km = sum(
                                _chord_dist_km(
                                    cell_meta[orig_span_cells[m]], cell_meta[orig_span_cells[m + 1]]
                                )
                                for m in range(len(orig_span_cells) - 1)
                            )
                            new_edge_kms = [
                                max(
                                    0.3,
                                    _chord_dist_km(
                                        cell_meta[astar_cells[m]], cell_meta[astar_cells[m + 1]]
                                    ),
                                )
                                for m in range(len(astar_cells) - 1)
                            ]
                            new_graph_km = float(sum(new_edge_kms))
                            orig_span_seg_km = float(
                                sum(
                                    shifted_steps[k]["segment_dist_km"]
                                    for k in range(a_idx + 1, b_idx + 1)
                                )
                            )
                            detour_add_km = max(0.05, new_graph_km - orig_graph_km)
                            total_new_span_km = orig_span_seg_km + detour_add_km

                            interior_cells = astar_cells[1:-1]
                            orig_iz_set = {shifted_steps[k]["iz"] for k in range(a_idx + 1, b_idx)}
                            t_span_start = shifted_steps[a_idx + 1]["entry_time_s"]
                            total_int_dwell = max(len(interior_cells), span_dwell)

                            if not interior_cells:
                                shifted_steps[b_idx] = {
                                    **shifted_steps[b_idx],
                                    "segment_dist_km": round(total_new_span_km, 5),
                                }
                            else:
                                int_edge_kms = new_edge_kms[:-1]
                                int_km_sum = max(sum(int_edge_kms), 1e-6)
                                all_km_sum = max(new_graph_km, 1e-6)
                                t_run = t_span_start
                                rem_dwell = total_int_dwell
                                for idx_int, int_cid in enumerate(interior_cells):
                                    c_info = cell_meta[int_cid]
                                    if idx_int == len(interior_cells) - 1:
                                        d_int = max(1, rem_dwell)
                                    else:
                                        d_int = max(
                                            1,
                                            int(
                                                round(
                                                    total_int_dwell
                                                    * (int_edge_kms[idx_int] / int_km_sum)
                                                )
                                            ),
                                        )
                                        d_int = min(
                                            d_int,
                                            max(1, rem_dwell - (len(interior_cells) - 1 - idx_int)),
                                        )
                                    rem_dwell -= d_int
                                    seg_d = total_new_span_km * (int_edge_kms[idx_int] / all_km_sum)
                                    dt_from_a = max(0.0, t_run - st_a["entry_time_s"])
                                    w_int = _shift_window_idx(
                                        st_a["entry_time_s"], st_a["window_idx"], dt_from_a
                                    )
                                    rebuilt.append(
                                        {
                                            "flight_track_id": tid_str,
                                            "aircraft_id": ac_id,
                                            "date": dt_str,
                                            "split": sp_str,
                                            "step_idx": 0,
                                            "entry_time_s": t_run,
                                            "dwell_seconds": int(d_int),
                                            "window_idx": int(w_int),
                                            "cell_id": int_cid,
                                            "ix": int(c_info["ix"]),
                                            "iy": int(c_info["iy"]),
                                            "iz": int(c_info["iz"]),
                                            "is_terminal_approach_cell": bool(
                                                c_info["is_terminal_approach_cell"]
                                            ),
                                            "segment_dist_km": round(max(seg_d, 0.001), 5),
                                            "hold_delay_s": chosen_delay_s,
                                            "rerouted_step": True,
                                            "vertical_shift_step": int(c_info["iz"])
                                            not in orig_iz_set,
                                        }
                                    )
                                    t_run += float(d_int)

                                b_seg_km = total_new_span_km * (new_edge_kms[-1] / all_km_sum)
                                shifted_steps[b_idx] = {
                                    **shifted_steps[b_idx],
                                    "segment_dist_km": round(max(b_seg_km, 0.001), 5),
                                }

                        cursor = b_idx

                    final_steps = []
                    for new_s_idx, st_item in enumerate(rebuilt):
                        st_item["step_idx"] = new_s_idx
                        st_item["orig_track_dist_km"] = orig_dist_km
                        final_steps.append(st_item)

            # 3. Commit realized flight steps into the live day sub-slot & window ledgers
            for st_real in final_steps:
                c_real = st_real["cell_id"]
                w_real = st_real["window_idx"]
                win_ledger.setdefault((c_real, w_real), set()).add(ac_id)
                for sl in _step_slots_60s(st_real["entry_time_s"], st_real["dwell_seconds"]):
                    slot_ledger.setdefault((c_real, sl), set()).add(ac_id)
                realized_rows.append(st_real)

    return realized_rows


def _compute_schedule_metrics_from_rows(
    schedule_rows: list[dict[str, Any]],
    *,
    static_caps: dict[str, float],
    baseline_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fast exact post-policy 60 s conflict, window overload, detour, and delay aggregation."""
    if not schedule_rows:
        raise ValueError("Cannot compute management metrics on empty schedule rows.")

    slot_ac: dict[tuple[str, str, int], set[str]] = {}
    slot_term: dict[tuple[str, str, int], bool] = {}
    win_ac: dict[tuple[str, str, int], set[str]] = {}
    # flight_acc[tid] = [real_dist_km, orig_dist_km, max_delay_s, any_rerouted]
    flight_acc: dict[str, list[Any]] = {}
    n_vert_steps = 0

    for st in schedule_rows:
        dt_str = st["date"]
        cid = st["cell_id"]
        ac_id = st["aircraft_id"]
        tid = st["flight_track_id"]
        is_term_l1 = bool(st["is_terminal_approach_cell"]) and int(st["iz"]) == 0

        for sl in _step_slots_60s(st["entry_time_s"], st["dwell_seconds"]):
            s_key = (dt_str, cid, sl)
            s_set = slot_ac.get(s_key)
            if s_set is None:
                slot_ac[s_key] = {ac_id}
                slot_term[s_key] = is_term_l1
            else:
                s_set.add(ac_id)
                if is_term_l1:
                    slot_term[s_key] = True

        w_key = (dt_str, cid, int(st["window_idx"]))
        w_set = win_ac.get(w_key)
        if w_set is None:
            win_ac[w_key] = {ac_id}
        else:
            w_set.add(ac_id)

        if st["vertical_shift_step"]:
            n_vert_steps += 1

        f_entry = flight_acc.get(tid)
        if f_entry is None:
            flight_acc[tid] = [
                float(st["segment_dist_km"]),
                float(st["orig_track_dist_km"]),
                float(st["hold_delay_s"]),
                bool(st["rerouted_step"]),
            ]
        else:
            f_entry[0] += float(st["segment_dist_km"])
            if float(st["hold_delay_s"]) > f_entry[2]:
                f_entry[2] = float(st["hold_delay_s"])
            if st["rerouted_step"]:
                f_entry[3] = True

    conflict_slots = 0
    term_conflict_slots = 0
    transit_conflict_slots = 0
    pair_co_occ = 0
    for s_key, ac_set in slot_ac.items():
        n_ac = len(ac_set)
        if n_ac >= 2:
            conflict_slots += 1
            pair_co_occ += (n_ac * (n_ac - 1)) // 2
            if slot_term[s_key]:
                term_conflict_slots += 1
            else:
                transit_conflict_slots += 1

    overload_windows = 0
    overload_excess = 0.0
    peak_load = 0
    for (_, cid, _), ac_set in win_ac.items():
        fl = len(ac_set)
        if fl > peak_load:
            peak_load = fl
        cap_v = static_caps.get(cid, 1.0)
        if fl > cap_v:
            overload_windows += 1
            overload_excess += float(fl) - cap_v

    n_flights = len(flight_acc)
    sum_detour_pct = 0.0
    tot_orig_km = 0.0
    tot_real_km = 0.0
    sum_delay_s = 0.0
    max_delay_s = 0.0
    n_held = 0
    n_rerouted = 0
    for real_d, orig_raw, d_s, any_rer in flight_acc.values():
        orig_d = max(orig_raw, 1e-6)
        tot_orig_km += orig_d
        tot_real_km += real_d
        if real_d > orig_d:
            sum_detour_pct += 100.0 * (real_d - orig_d) / orig_d
        sum_delay_s += d_s
        if d_s > max_delay_s:
            max_delay_s = d_s
        if d_s > 0.0:
            n_held += 1
        if any_rer:
            n_rerouted += 1

    mean_detour_pct = sum_detour_pct / float(n_flights)
    fleet_detour_pct = 100.0 * max(0.0, tot_real_km - tot_orig_km) / max(tot_orig_km, 1e-6)
    mean_delay_s = sum_delay_s / float(n_flights)
    pct_held = 100.0 * float(n_held) / float(n_flights)
    pct_rerouted = 100.0 * float(n_rerouted) / float(n_flights)
    n_steps = len(schedule_rows)
    vert_shift_rate = 100.0 * float(n_vert_steps) / float(n_steps)
    combined_events = conflict_slots + overload_windows

    if baseline_metrics is None:
        conf_red_pct = 0.0
        pair_red_pct = 0.0
        over_red_pct = 0.0
        comb_red_pct = 0.0
    else:
        b_conf = int(baseline_metrics["conflict_slots_60s"])
        b_pair = int(baseline_metrics["pair_co_occupancy_60s"])
        b_over = int(baseline_metrics["overload_cell_windows"])
        b_comb = int(baseline_metrics["conflict_overload_events"])
        conf_red_pct = 100.0 * (b_conf - conflict_slots) / float(b_conf) if b_conf > 0 else 0.0
        pair_red_pct = 100.0 * (b_pair - pair_co_occ) / float(b_pair) if b_pair > 0 else 0.0
        over_red_pct = 100.0 * (b_over - overload_windows) / float(b_over) if b_over > 0 else 0.0
        comb_red_pct = 100.0 * (b_comb - combined_events) / float(b_comb) if b_comb > 0 else 0.0

    return {
        "n_flights": n_flights,
        "n_steps": n_steps,
        "conflict_slots_60s": conflict_slots,
        "conflict_reduction_pct": round(float(conf_red_pct), 4),
        "pair_co_occupancy_60s": pair_co_occ,
        "pair_co_occupancy_reduction_pct": round(float(pair_red_pct), 4),
        "terminal_conflict_slots_60s": term_conflict_slots,
        "transit_conflict_slots_60s": transit_conflict_slots,
        "overload_cell_windows": overload_windows,
        "overload_excess_aircraft": round(overload_excess, 4),
        "overload_reduction_pct": round(float(over_red_pct), 4),
        "conflict_overload_events": combined_events,
        "conflict_overload_reduction_pct": round(float(comb_red_pct), 4),
        "mean_detour_overhead_pct": round(mean_detour_pct, 4),
        "fleet_detour_overhead_pct": round(fleet_detour_pct, 4),
        "total_dist_km": round(tot_real_km, 4),
        "mean_slot_delay_s": round(mean_delay_s, 4),
        "mean_slot_delay_held_s": round(sum_delay_s / float(n_held), 4) if n_held else 0.0,
        "max_slot_delay_s": round(max_delay_s, 4),
        "pct_flights_held": round(pct_held, 4),
        "pct_flights_rerouted": round(pct_rerouted, 4),
        "vertical_shift_rate_pct": round(vert_shift_rate, 4),
        "peak_cell_window_load": peak_load,
    }


def _tune_tau_strictly_on_val(
    compiled_val_days: list[CompiledDay],
    val_pred_df: pd.DataFrame,
    val_threshold_grid: Sequence[float],
    *,
    p_col: str,
    flow_col: str,
    wind_lookup: dict[tuple[str, int], tuple[float, float]],
    cell_meta: dict[str, dict[str, Any]],
    adj: dict[str, list[tuple[str, float, bool]]],
    static_caps: dict[str, float],
    train_priors: dict[str, tuple[float, float]],
    max_detour_pct: float = 15.0,
    max_mean_delay_s: float = 60.0,
) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:
    """Select risk trigger `tau*` strictly on `Val` without touching `Test` under any condition."""
    thresholds = [float(t) for t in val_threshold_grid]
    if not thresholds:
        raise ValueError("val_threshold_grid must contain at least one candidate threshold.")
    if not compiled_val_days:
        if len(thresholds) == 1:
            return thresholds[0], [], {}
        raise ValueError("Val flight paths required to tune tau* without Test leakage.")

    val_forecast_lookup = _build_causal_forecast_lookup(val_pred_df, p_col=p_col, flow_col=flow_col)
    p0_val_rows = _simulate_policy_rows(
        compiled_val_days,
        mode="P0",
        tau=None,
        forecast_lookup={},
        wind_lookup=wind_lookup,
        cell_meta=cell_meta,
        adj=adj,
        static_caps=static_caps,
        train_priors=train_priors,
    )
    p0_val_metrics = _compute_schedule_metrics_from_rows(p0_val_rows, static_caps=static_caps)

    sweep_rows: list[dict[str, Any]] = []
    best_feasible_tau: float | None = None
    best_feasible_utility = -math.inf
    best_fallback_tau = thresholds[0]
    best_fallback_violation = math.inf

    for tau_cand in thresholds:
        rows = _simulate_policy_rows(
            compiled_val_days,
            mode="P2",
            tau=tau_cand,
            forecast_lookup=val_forecast_lookup,
            wind_lookup=wind_lookup,
            cell_meta=cell_meta,
            adj=adj,
            static_caps=static_caps,
            train_priors=train_priors,
        )
        m = _compute_schedule_metrics_from_rows(
            rows, static_caps=static_caps, baseline_metrics=p0_val_metrics
        )
        detour = float(m["mean_detour_overhead_pct"])
        delay = float(m["mean_slot_delay_s"])
        feasible = (detour <= max_detour_pct) and (delay <= max_mean_delay_s)
        utility = (
            float(m["conflict_reduction_pct"])
            + 0.35 * float(m["overload_reduction_pct"])
            - 0.35 * detour
            - 0.08 * delay
        )
        violation = max(0.0, detour - max_detour_pct) / max(max_detour_pct, 1e-6) + max(
            0.0, delay - max_mean_delay_s
        ) / max(max_mean_delay_s, 1e-6)

        row_entry = {
            "split": "val",
            "tau": float(tau_cand),
            "is_feasible_val_budget": bool(feasible),
            "val_objective_utility": round(float(utility), 4),
            **m,
        }
        sweep_rows.append(row_entry)

        if feasible and (
            best_feasible_tau is None
            or utility > best_feasible_utility + 1e-9
            or (
                abs(utility - best_feasible_utility) <= 1e-9 and float(tau_cand) > best_feasible_tau
            )
        ):
            best_feasible_utility = max(best_feasible_utility, utility)
            best_feasible_tau = float(tau_cand)
        if violation < best_fallback_violation - 1e-9 or (
            abs(violation - best_fallback_violation) <= 1e-9 and float(tau_cand) > best_fallback_tau
        ):
            best_fallback_violation = min(best_fallback_violation, violation)
            best_fallback_tau = float(tau_cand)

    tau_star = best_feasible_tau if best_feasible_tau is not None else best_fallback_tau
    for r in sweep_rows:
        r["is_selected_val_tau"] = abs(float(r["tau"]) - tau_star) <= 1e-12

    return tau_star, sweep_rows, p0_val_metrics


def evaluate_management_policies(
    flight_paths: pd.DataFrame | Mapping[str, pd.DataFrame],
    predictions_by_arm: Mapping[str, Any],
    val_threshold_grid: Sequence[float] = DEFAULT_VAL_THRESHOLD_GRID,
    *,
    edges_df: pd.DataFrame | None = None,
    cell_static_caps: Mapping[str, Any] | None = None,
    weather_panel_df: pd.DataFrame | None = None,
    max_detour_pct: float = 15.0,
    max_mean_delay_s: float = 60.0,
    spec: Grid3DSpec = GRID_3D_SPEC,
) -> pd.DataFrame:
    """Evaluate `P0`, `P1`, and `P2` arms on `Test` with `tau*` frozen strictly from `Val`."""
    if not predictions_by_arm:
        raise ValueError(
            "predictions_by_arm must specify at least one predictive arm (e.g. P2-LGBM)."
        )

    val_paths_df, test_paths_df = _split_flight_paths(flight_paths)
    compiled_val_days = _precompile_day_tracks(val_paths_df)
    compiled_test_days = _precompile_day_tracks(test_paths_df)

    all_cids: set[str] = set(test_paths_df["cell_id"].astype(str).unique().tolist())
    if not val_paths_df.empty:
        all_cids.update(val_paths_df["cell_id"].astype(str).unique().tolist())
    if cell_static_caps:
        all_cids.update(str(k) for k in cell_static_caps.keys())
    for arm_spec in predictions_by_arm.values():
        if isinstance(arm_spec, Mapping):
            for k in ("val", "test"):
                if k in arm_spec and isinstance(arm_spec[k], pd.DataFrame):
                    all_cids.update(arm_spec[k]["cell_id"].astype(str).unique().tolist())
        elif isinstance(arm_spec, pd.DataFrame):
            all_cids.update(arm_spec["cell_id"].astype(str).unique().tolist())

    cell_meta, adj = _build_graph_structures(all_cids, edges_df, spec=spec)

    static_caps: dict[str, float] = {}
    train_priors: dict[str, tuple[float, float]] = {}
    for cid in cell_meta:
        cap_entry = (cell_static_caps or {}).get(cid, {})
        if isinstance(cap_entry, Mapping):
            static_caps[cid] = max(1.0, float(cap_entry.get("q90_active_flow", 1.0)))
            train_priors[cid] = (
                float(cap_entry.get("train_hazard_rate", 0.0005)),
                float(cap_entry.get("mean_train_flow", 0.05)),
            )
        elif isinstance(cap_entry, (int, float)):
            static_caps[cid] = max(1.0, float(cap_entry))
            train_priors[cid] = (0.0005, 0.05)
        else:
            static_caps[cid] = 1.0
            train_priors[cid] = (0.0005, 0.05)

    wind_lookup = _build_causal_wind_lookup(weather_panel_df)

    # 1. Evaluate P0 (Observed Unmanaged) and P1 (Static LAANC Template) on Test
    p0_test_rows = _simulate_policy_rows(
        compiled_test_days,
        mode="P0",
        tau=None,
        forecast_lookup={},
        wind_lookup=wind_lookup,
        cell_meta=cell_meta,
        adj=adj,
        static_caps=static_caps,
        train_priors=train_priors,
    )
    p0_test_metrics = _compute_schedule_metrics_from_rows(p0_test_rows, static_caps=static_caps)

    p1_test_rows = _simulate_policy_rows(
        compiled_test_days,
        mode="P1",
        tau=None,
        forecast_lookup={},
        wind_lookup=wind_lookup,
        cell_meta=cell_meta,
        adj=adj,
        static_caps=static_caps,
        train_priors=train_priors,
    )
    p1_test_metrics = _compute_schedule_metrics_from_rows(
        p1_test_rows, static_caps=static_caps, baseline_metrics=p0_test_metrics
    )

    summary_rows: list[dict[str, Any]] = [
        {
            "policy_id": "P0",
            "policy_label": "P0 (Observed Unmanaged)",
            "arm_name": "unmanaged",
            "split": "test",
            "selected_val_tau": math.nan,
            **p0_test_metrics,
        },
        {
            "policy_id": "P1",
            "policy_label": "P1 (Static LAANC Template)",
            "arm_name": "static_laanc",
            "split": "test",
            "selected_val_tau": math.nan,
            **p1_test_metrics,
        },
    ]

    pareto_rows: list[dict[str, Any]] = [
        {
            "policy_id": "P0",
            "policy_label": "P0 (Observed Unmanaged)",
            "arm_name": "unmanaged",
            "split": "test",
            "tau": math.nan,
            "is_selected_val_tau": True,
            "is_feasible_val_budget": True,
            **p0_test_metrics,
        },
        {
            "policy_id": "P1",
            "policy_label": "P1 (Static LAANC Template)",
            "arm_name": "static_laanc",
            "split": "test",
            "tau": math.nan,
            "is_selected_val_tau": True,
            "is_feasible_val_budget": True,
            **p1_test_metrics,
        },
    ]

    test_schedules: dict[str, pd.DataFrame] = {
        "P0": pd.DataFrame(p0_test_rows),
        "P1": pd.DataFrame(p1_test_rows),
    }
    val_tuning_meta: dict[str, Any] = {}

    val_dates_set = set(val_paths_df["date"].astype(str).unique().tolist())
    test_dates_set = set(test_paths_df["date"].astype(str).unique().tolist())

    for arm_key, arm_spec in predictions_by_arm.items():
        policy_id = str(arm_key) if str(arm_key).startswith("P2") else f"P2-{str(arm_key).upper()}"
        if isinstance(arm_spec, Mapping):
            val_pred_df = arm_spec["val"]
            test_pred_df = arm_spec["test"]
            p_col_hint = arm_spec.get("p_col")
            f_col_hint = arm_spec.get("flow_col")
            arm_name = str(arm_spec.get("arm_name", policy_id.lower().replace("p2-", "")))
            policy_label = str(
                arm_spec.get("policy_label", f"{policy_id} (Predictive Dynamic 3D Grid Management)")
            )
        elif isinstance(arm_spec, pd.DataFrame):
            if "split" in arm_spec.columns:
                val_pred_df = arm_spec.loc[arm_spec["split"] == "val"]
                test_pred_df = arm_spec.loc[arm_spec["split"] == "test"]
            else:
                val_pred_df = arm_spec.loc[arm_spec["date"].astype(str).isin(val_dates_set)]
                test_pred_df = arm_spec.loc[arm_spec["date"].astype(str).isin(test_dates_set)]
            p_col_hint = None
            f_col_hint = None
            arm_name = policy_id.lower().replace("p2-", "")
            policy_label = f"{policy_id} (Predictive Dynamic 3D Grid Management)"
        else:
            raise TypeError(
                f"Unsupported predictions_by_arm entry for {arm_key!r}: {type(arm_spec)}"
            )

        p_col_v, f_col_v = _resolve_prediction_columns(
            val_pred_df, p_col=p_col_hint, flow_col=f_col_hint
        )
        p_col_t, f_col_t = _resolve_prediction_columns(
            test_pred_df, p_col=p_col_hint, flow_col=f_col_hint
        )

        # STRICT VAL-ONLY TUNING (Test is never passed in!)
        tau_star, val_sweep, p0_val_metrics = _tune_tau_strictly_on_val(
            compiled_val_days,
            val_pred_df,
            val_threshold_grid,
            p_col=p_col_v,
            flow_col=f_col_v,
            wind_lookup=wind_lookup,
            cell_meta=cell_meta,
            adj=adj,
            static_caps=static_caps,
            train_priors=train_priors,
            max_detour_pct=max_detour_pct,
            max_mean_delay_s=max_mean_delay_s,
        )
        val_tuning_meta[policy_id] = {
            "selected_val_tau": tau_star,
            "max_detour_pct_budget": max_detour_pct,
            "max_mean_delay_s_budget": max_mean_delay_s,
            "p0_val_baseline": p0_val_metrics,
            "val_grid_results": val_sweep,
        }
        for vr in val_sweep:
            pareto_rows.append(
                {
                    "policy_id": policy_id,
                    "policy_label": policy_label,
                    "arm_name": arm_name,
                    **vr,
                }
            )

        test_forecast_lookup = _build_causal_forecast_lookup(
            test_pred_df, p_col=p_col_t, flow_col=f_col_t
        )
        locked_test_metrics: dict[str, Any] | None = None
        locked_test_rows: list[dict[str, Any]] | None = None

        for tau_cand in [float(t) for t in val_threshold_grid]:
            t_rows = _simulate_policy_rows(
                compiled_test_days,
                mode="P2",
                tau=tau_cand,
                forecast_lookup=test_forecast_lookup,
                wind_lookup=wind_lookup,
                cell_meta=cell_meta,
                adj=adj,
                static_caps=static_caps,
                train_priors=train_priors,
            )
            t_metrics = _compute_schedule_metrics_from_rows(
                t_rows, static_caps=static_caps, baseline_metrics=p0_test_metrics
            )
            is_star = abs(tau_cand - tau_star) <= 1e-12
            pareto_rows.append(
                {
                    "policy_id": policy_id,
                    "policy_label": policy_label,
                    "arm_name": arm_name,
                    "split": "test",
                    "tau": tau_cand,
                    "is_selected_val_tau": bool(is_star),
                    "is_feasible_val_budget": bool(
                        t_metrics["mean_detour_overhead_pct"] <= max_detour_pct
                        and t_metrics["mean_slot_delay_s"] <= max_mean_delay_s
                    ),
                    **t_metrics,
                }
            )
            if is_star:
                locked_test_metrics = t_metrics
                locked_test_rows = t_rows

        if locked_test_metrics is None or locked_test_rows is None:
            locked_test_rows = _simulate_policy_rows(
                compiled_test_days,
                mode="P2",
                tau=tau_star,
                forecast_lookup=test_forecast_lookup,
                wind_lookup=wind_lookup,
                cell_meta=cell_meta,
                adj=adj,
                static_caps=static_caps,
                train_priors=train_priors,
            )
            locked_test_metrics = _compute_schedule_metrics_from_rows(
                locked_test_rows, static_caps=static_caps, baseline_metrics=p0_test_metrics
            )

        test_schedules[policy_id] = pd.DataFrame(locked_test_rows)
        summary_rows.append(
            {
                "policy_id": policy_id,
                "policy_label": policy_label,
                "arm_name": arm_name,
                "split": "test",
                "selected_val_tau": tau_star,
                **locked_test_metrics,
            }
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.attrs["pareto_df"] = pd.DataFrame(pareto_rows)
    out_df.attrs["val_tuning"] = val_tuning_meta
    out_df.attrs["test_schedules"] = test_schedules
    return out_df


def _compute_daily_conflict_bootstrap_ci(
    p0_sched: pd.DataFrame,
    policy_sched: pd.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Compute moving day-block bootstrap 95% CI on Test conflict-slot reduction (%) vs P0."""

    def _daily_conflicts(sched: pd.DataFrame) -> dict[str, float]:
        day_slots: dict[str, dict[tuple[str, int], set[str]]] = {}
        for r in sched.itertuples(index=False):
            d_map = day_slots.setdefault(str(r.date), {})
            cid = str(r.cell_id)
            ac_id = str(r.aircraft_id)
            for sl in _step_slots_60s(float(r.entry_time_s), int(r.dwell_seconds)):
                d_map.setdefault((cid, sl), set()).add(ac_id)
        return {
            dt: float(sum(1 for acs in smap.values() if len(acs) >= 2))
            for dt, smap in day_slots.items()
        }

    d_p0 = _daily_conflicts(p0_sched)
    d_pol = _daily_conflicts(policy_sched)
    days = sorted(set(d_p0.keys()) | set(d_pol.keys()))
    y_p0 = np.array([d_p0.get(d, 0.0) for d in days], dtype=np.float64)
    y_pol = np.array([d_pol.get(d, 0.0) for d in days], dtype=np.float64)
    if len(days) < 2 or float(np.sum(y_p0)) <= 0.0:
        est = 100.0 * (float(np.sum(y_p0)) - float(np.sum(y_pol))) / max(float(np.sum(y_p0)), 1.0)
        return {"estimate_pct": round(est, 4), "ci95_pct": [round(est, 4), round(est, 4)]}

    def _red_metric(base_arr: np.ndarray, pol_arr: np.ndarray) -> float:
        denom = float(np.sum(base_arr))
        if denom <= 0.0:
            return 0.0
        return 100.0 * (denom - float(np.sum(pol_arr))) / denom

    boot = day_block_bootstrap_ci(
        y_p0,
        y_pol,
        None,
        days,
        _red_metric,
        n_boot=max(20, int(n_boot)),
        seed=seed,
    )
    return {
        "estimate_pct": round(float(boot["estimate_a"]), 4),
        "ci95_pct": [round(float(boot["ci_low_a"]), 4), round(float(boot["ci_high_a"]), 4)],
        "n_days": int(boot["n_days"]),
        "n_boot": int(boot["n_boot"]),
    }


def run_management_analysis(
    paths: ProjectPaths,
    *,
    val_threshold_grid: Sequence[float] = DEFAULT_VAL_THRESHOLD_GRID,
    max_detour_pct: float = 15.0,
    max_mean_delay_s: float = 60.0,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Execute full Section 3.3 counterfactual 3D management analysis and write H3 outputs."""
    paths.ensure_dirs()
    verify_freeze_manifest(paths.frozen_dir)

    val_paths_df = pd.read_parquet(paths.frozen_dir / "trajair_val_flight_paths.parquet")
    test_paths_df = pd.read_parquet(paths.frozen_dir / "trajair_test_flight_paths.parquet")
    edges_df = pd.read_csv(paths.frozen_dir / "trajair_graph_edges.csv")
    feat_manifest = json.loads(
        (paths.frozen_dir / "feature_manifest.json").read_text(encoding="utf-8")
    )
    cell_caps = feat_manifest.get("trajair_cell_train_caps", {})

    panel_cols = [
        "date",
        "window_idx",
        "abs_wind_cross_ms_t",
        "wind_gust_ms_t",
        "wind_along_ms_t",
    ]
    weather_panel_df = pd.read_parquet(
        paths.frozen_dir / "trajair_3d_panel.parquet",
        columns=panel_cols,
    ).drop_duplicates(subset=["date", "window_idx"])

    arms = discover_prediction_arms(paths.predictions_dir)

    summary_df = evaluate_management_policies(
        {"val": val_paths_df, "test": test_paths_df},
        arms,
        val_threshold_grid=val_threshold_grid,
        edges_df=edges_df,
        cell_static_caps=cell_caps,
        weather_panel_df=weather_panel_df,
        max_detour_pct=max_detour_pct,
        max_mean_delay_s=max_mean_delay_s,
    )
    pareto_df: pd.DataFrame = summary_df.attrs["pareto_df"]
    val_tuning: dict[str, Any] = summary_df.attrs["val_tuning"]
    test_schedules: dict[str, pd.DataFrame] = summary_df.attrs["test_schedules"]

    bootstrap_cis: dict[str, Any] = {}
    p0_sched = test_schedules["P0"]
    for pol_id, sched in test_schedules.items():
        if pol_id == "P0":
            continue
        bootstrap_cis[pol_id] = _compute_daily_conflict_bootstrap_ci(
            p0_sched, sched, n_boot=n_boot, seed=seed
        )

    summary_csv_path = paths.tables_dir / "management_policy_summary.csv"
    pareto_csv_path = paths.tables_dir / "management_pareto.csv"
    metrics_json_path = paths.metrics_dir / "h3_management_metrics.json"

    summary_df.to_csv(summary_csv_path, index=False)
    pareto_df.to_csv(pareto_csv_path, index=False)

    clean_policy_records = [
        {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()}
        for rec in summary_df.to_dict(orient="records")
    ]
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "hypothesis": "H3",
        "generated_at_utc": utc_now_iso(),
        "scope_note": (
            "Counterfactual 3D corridor rerouting (6-connected A*) and terminal L1 pre-entry "
            "slot holding (60/120/180 s) on KBTP Test Days 95-111. Trigger thresholds tau* are "
            "tuned strictly on Val Days 78-94 using causal t-1 -> t forecasts."
        ),
        "arms_evaluated": list(arms.keys()),
        "gpu_fused_included": "P2-GPU" in arms,
        "val_threshold_grid": [float(x) for x in val_threshold_grid],
        "val_budgets": {
            "max_detour_overhead_pct": float(max_detour_pct),
            "max_mean_slot_delay_s": float(max_mean_delay_s),
        },
        "causal_timing_contract": (
            "Flights entering window w >= 1 consult forecast row window_idx = w - 1; "
            "window w == 0 consults Train-only static cell prior (zero same-window peeking)."
        ),
        "policies_test": clean_policy_records,
        "conflict_reduction_day_block_bootstrap_ci95": bootstrap_cis,
        "val_tuning": val_tuning,
        "artifacts": {
            "policy_summary_csv": "outputs/tables/management_policy_summary.csv",
            "pareto_csv": "outputs/tables/management_pareto.csv",
        },
    }
    metrics_json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return payload


__all__ = [
    "DEFAULT_VAL_THRESHOLD_GRID",
    "SLOT_HOLD_CANDIDATES_S",
    "discover_prediction_arms",
    "evaluate_management_policies",
    "run_management_analysis",
]
