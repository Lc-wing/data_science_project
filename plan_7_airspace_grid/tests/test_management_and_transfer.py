"""Task 5 TDD tests: 3D rerouting + slot-holding management (P0/P1/P2) & Hengqin-Macao transfer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from airspace_grid.analysis.hengqin_transfer import (
    ISSUE_C5_SYNOPTIC_WIND_CAVEAT,
    compute_vmmc_tiered_ceiling_m,
    run_hengqin_macao_transfer,
    run_hengqin_transfer_analysis,
)
from airspace_grid.analysis.management import (
    DEFAULT_VAL_THRESHOLD_GRID,
    discover_prediction_arms,
    evaluate_management_policies,
    run_management_analysis,
)
from airspace_grid.config import GRID_3D_SPEC, ProjectPaths, sha256_file, utc_now_iso
from airspace_grid.grid.trajair_voxelizer import (
    build_3d_grid_edges,
    format_cell_id,
    is_terminal_approach_voxel,
)


def _make_mini_corridor_meta_and_edges() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build a 4x3x2 6-connected 3D sub-grid spanning terminal L1 & transit neighbor cells."""
    rows: list[dict[str, Any]] = []
    caps: dict[str, Any] = {}
    for ix in (5, 6, 7, 8):
        for iy in (3, 4, 5):
            for iz in (0, 1):
                cid = format_cell_id(ix, iy, iz)
                is_term = bool(is_terminal_approach_voxel(ix, iy, iz, GRID_3D_SPEC))
                # Note: in GRID_3D_SPEC, iy=3 (-0.4 km) and iy=4 (+0.4 km) at iz=0 are terminal;
                # iy=5 (+1.2 km) at iz=0 and all iz=1 (L2) cells are non-terminal transit cells!
                x_c = GRID_3D_SPEC.x_bounds_km[0] + (ix + 0.5) * GRID_3D_SPEC.dx_km
                y_c = GRID_3D_SPEC.y_bounds_km[0] + (iy + 0.5) * GRID_3D_SPEC.dy_km
                z_lo, z_hi = GRID_3D_SPEC.z_bands_m[iz]
                rows.append(
                    {
                        "cell_id": cid,
                        "ix": ix,
                        "iy": iy,
                        "iz": iz,
                        "x_center_km": round(float(x_c), 4),
                        "y_center_km": round(float(y_c), 4),
                        "z_center_m": round(0.5 * (z_lo + z_hi), 2),
                        "is_terminal_approach_cell": is_term,
                    }
                )
                caps[cid] = {
                    "q90_active_flow": 2.0 if is_term else 1.5,
                    "max_train_flow": 4.0,
                    "mean_train_flow": 0.15 if is_term else 0.05,
                    "train_hazard_rate": 0.002 if is_term else 0.0005,
                }
    meta_df = pd.DataFrame(rows).sort_values("cell_id", kind="mergesort").reset_index(drop=True)
    edges_df = build_3d_grid_edges(meta_df, spec=GRID_3D_SPEC)
    return meta_df, edges_df, caps


def _build_predictions_for_dates(
    meta_df: pd.DataFrame,
    dates: list[tuple[str, int]],
    *,
    high_risk_triples: dict[tuple[str, str, int], tuple[float, float]] | None = None,
    base_p: float = 0.002,
    base_flow: float = 0.08,
    max_pred_window: int = 6,
) -> pd.DataFrame:
    """Create lgbm-schema causal forecast table where row `window_idx = u` predicts `u + 1`."""
    overrides = high_risk_triples or {}
    records: list[dict[str, Any]] = []
    for cid, iz in zip(meta_df["cell_id"].tolist(), meta_df["iz"].tolist(), strict=False):
        for dt_iso, day_idx in dates:
            for w_idx in range(max_pred_window):
                p_cal, f_hat = overrides.get((cid, dt_iso, w_idx), (base_p, base_flow))
                records.append(
                    {
                        "cell_id": cid,
                        "date": dt_iso,
                        "day_idx": int(day_idx),
                        "window_idx": int(w_idx),
                        "iz": int(iz),
                        "has_active_neighborhood": bool(p_cal > base_p),
                        "y_flow": float(f_hat),
                        "y_flow_hat_persistence": float(base_flow),
                        "y_flow_hat_glm": float(f_hat),
                        "y_flow_hat_lgbm": float(f_hat),
                        "y_hazard": int(p_cal > 0.20),
                        "p_hazard_persistence": float(base_p),
                        "p_hazard_glm": float(p_cal),
                        "p_hazard_lgbm_raw": float(p_cal),
                        "p_hazard_lgbm_cal": float(p_cal),
                    }
                )
    return pd.DataFrame(records)


def _append_track(
    rows: list[dict[str, Any]],
    *,
    track_id: str,
    aircraft_id: str,
    date: str,
    split: str,
    start_time_s: float,
    cells: list[tuple[int, int, int]],
    dwell_s: int = 18,
    seg_km: float = 0.8,
) -> None:
    """Append sequential cell steps for one synthetic flight track."""
    t_cur = float(start_time_s)
    for step_idx, (ix, iy, iz) in enumerate(cells):
        win_idx = int((t_cur % 86400.0) // 900.0)
        rows.append(
            {
                "flight_track_id": track_id,
                "aircraft_id": aircraft_id,
                "date": date,
                "split": split,
                "step_idx": step_idx,
                "entry_time_s": t_cur,
                "dwell_seconds": int(dwell_s),
                "window_idx": win_idx,
                "cell_id": format_cell_id(ix, iy, iz),
                "ix": int(ix),
                "iy": int(iy),
                "iz": int(iz),
                "is_terminal_approach_cell": bool(
                    is_terminal_approach_voxel(ix, iy, iz, GRID_3D_SPEC)
                ),
                "segment_dist_km": float(seg_km),
            }
        )
        t_cur += float(dwell_s)


def test_dynamic_management_applies_slot_holding_on_terminal_cells() -> None:
    """Verify Review Focus #4: terminal L1 contention uses 60/120/180s holding, not skipping."""
    meta_df, edges_df, caps = _make_mini_corridor_meta_and_edges()
    term_c1 = format_cell_id(6, 4, 0)
    term_c2 = format_cell_id(7, 4, 0)
    transit_mid = format_cell_id(6, 5, 0)

    path_rows: list[dict[str, Any]] = []
    for split, dt_iso in (("val", "2021-03-18"), ("test", "2021-04-04")):
        # Two arrivals contending for un-bypassable terminal L1 cells in window 2 (1800..2699 s)
        # within the exact same 60 s sub-slot (1805..1855 s)
        _append_track(
            path_rows,
            track_id=f"{dt_iso}_TERM_A",
            aircraft_id="AC_TERM_A",
            date=dt_iso,
            split=split,
            start_time_s=1805.0,
            cells=[(5, 4, 1), (6, 4, 0), (7, 4, 0)],
            dwell_s=18,
        )
        _append_track(
            path_rows,
            track_id=f"{dt_iso}_TERM_B",
            aircraft_id="AC_TERM_B",
            date=dt_iso,
            split=split,
            start_time_s=1812.0,
            cells=[(5, 4, 1), (6, 4, 0), (7, 4, 0)],
            dwell_s=18,
        )
        # Two non-terminal transit flights contending on transit cell (6, 5, 0) in window 3
        # where 3D A* can detour via upper band L2: (5,5,0)->(5,5,1)->(6,5,1)->(7,5,1)->(7,5,0)
        _append_track(
            path_rows,
            track_id=f"{dt_iso}_TRANS_A",
            aircraft_id="AC_TRANS_A",
            date=dt_iso,
            split=split,
            start_time_s=2710.0,
            cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
            dwell_s=18,
        )
        _append_track(
            path_rows,
            track_id=f"{dt_iso}_TRANS_B",
            aircraft_id="AC_TRANS_B",
            date=dt_iso,
            split=split,
            start_time_s=2715.0,
            cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
            dwell_s=18,
        )

    paths_df = pd.DataFrame(path_rows)
    # Causal forecasts for window 2 sit at window_idx=1; for window 3 sit at window_idx=2!
    high_val = {
        (term_c1, "2021-03-18", 1): (0.32, 2.4),
        (term_c2, "2021-03-18", 1): (0.30, 2.4),
        (transit_mid, "2021-03-18", 2): (0.35, 2.2),
    }
    high_test = {
        (term_c1, "2021-04-04", 1): (0.34, 2.4),
        (term_c2, "2021-04-04", 1): (0.31, 2.4),
        (transit_mid, "2021-04-04", 2): (0.36, 2.2),
    }
    val_preds = _build_predictions_for_dates(
        meta_df, [("2021-03-18", 77)], high_risk_triples=high_val
    )
    test_preds = _build_predictions_for_dates(
        meta_df, [("2021-04-04", 94)], high_risk_triples=high_test
    )

    summary_df = evaluate_management_policies(
        paths_df,
        {"P2-LGBM": {"val": val_preds, "test": test_preds}},
        val_threshold_grid=[0.05, 0.15, 0.50],
        edges_df=edges_df,
        cell_static_caps=caps,
    )

    p0 = summary_df.loc[summary_df["policy_id"] == "P0"].iloc[0]
    p2 = summary_df.loc[summary_df["policy_id"] == "P2-LGBM"].iloc[0]

    assert p0["terminal_conflict_slots_60s"] >= 2
    assert p0["mean_slot_delay_s"] == pytest.approx(0.0)
    assert p2["terminal_conflict_slots_60s"] == 0
    assert p2["conflict_slots_60s"] < p0["conflict_slots_60s"]
    assert p2["mean_slot_delay_s"] > 0.0
    assert p2["max_slot_delay_s"] in (60.0, 120.0, 180.0)
    assert p2["pct_flights_rerouted"] > 0.0

    # Verify landing geometry invariant: neither terminal flight skipped term_c1 or term_c2!
    schedules = summary_df.attrs["test_schedules"]["P2-LGBM"]
    for tid in ("2021-04-04_TERM_A", "2021-04-04_TERM_B"):
        f_cells = set(schedules.loc[schedules["flight_track_id"] == tid, "cell_id"].tolist())
        assert term_c1 in f_cells
        assert term_c2 in f_cells
    term_b_delays = schedules.loc[
        schedules["flight_track_id"] == "2021-04-04_TERM_B", "hold_delay_s"
    ].unique()
    assert len(term_b_delays) == 1
    assert float(term_b_delays[0]) in (60.0, 120.0, 180.0)


def test_p2_dominates_unmanaged_conflicts_without_touching_test_for_tau() -> None:
    """Verify tau* is tuned strictly on Val (invariant to Test corruption) and P2 dominates P0."""
    meta_df, edges_df, caps = _make_mini_corridor_meta_and_edges()
    hotspot_transit = format_cell_id(6, 5, 0)
    hotspot_term = format_cell_id(6, 4, 0)

    path_rows: list[dict[str, Any]] = []
    high_val: dict[tuple[str, str, int], tuple[float, float]] = {}
    high_test: dict[tuple[str, str, int], tuple[float, float]] = {}

    # 2 Val days and 2 Test days with hotspot conflicts plus several calm background flights
    for split, dates_info, high_map in (
        ("val", [("2021-03-18", 77), ("2021-03-19", 78)], high_val),
        ("test", [("2021-04-04", 94), ("2021-04-05", 95)], high_test),
    ):
        for dt_iso, _ in dates_info:
            # Conflict pair on transit hotspot in window 2 (forecast at window 1 = 0.22)
            _append_track(
                path_rows,
                track_id=f"{dt_iso}_H1",
                aircraft_id=f"AC_{dt_iso}_1",
                date=dt_iso,
                split=split,
                start_time_s=1820.0,
                cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0), (8, 5, 0)],
            )
            _append_track(
                path_rows,
                track_id=f"{dt_iso}_H2",
                aircraft_id=f"AC_{dt_iso}_2",
                date=dt_iso,
                split=split,
                start_time_s=1828.0,
                cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0), (8, 5, 0)],
            )
            high_map[(hotspot_transit, dt_iso, 1)] = (0.22, 2.1)

            # Conflict pair on terminal hotspot in window 3 (forecast at window 2 = 0.24)
            _append_track(
                path_rows,
                track_id=f"{dt_iso}_T1",
                aircraft_id=f"AC_{dt_iso}_3",
                date=dt_iso,
                split=split,
                start_time_s=2730.0,
                cells=[(5, 4, 1), (6, 4, 0), (7, 4, 0)],
            )
            _append_track(
                path_rows,
                track_id=f"{dt_iso}_T2",
                aircraft_id=f"AC_{dt_iso}_4",
                date=dt_iso,
                split=split,
                start_time_s=2738.0,
                cells=[(5, 4, 1), (6, 4, 0), (7, 4, 0)],
            )
            high_map[(hotspot_term, dt_iso, 2)] = (0.24, 2.3)

            # 6 calm non-conflicting flights with mild background p=0.04 (so ultra-low tau=0.01
            # over-detours calm flights >15%, whereas tau=0.12 selectively resolves true conflicts)
            for bg_i in range(6):
                t_bg = 900.0 + bg_i * 130.0
                w_bg = int(t_bg // 900.0)
                _append_track(
                    path_rows,
                    track_id=f"{dt_iso}_BG_{bg_i}",
                    aircraft_id=f"AC_{dt_iso}_BG_{bg_i}",
                    date=dt_iso,
                    split=split,
                    start_time_s=t_bg,
                    cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
                )
                if w_bg >= 1 and (hotspot_transit, dt_iso, w_bg - 1) not in high_map:
                    high_map[(hotspot_transit, dt_iso, w_bg - 1)] = (0.04, 0.3)

    paths_df = pd.DataFrame(path_rows)
    val_preds = _build_predictions_for_dates(
        meta_df, [("2021-03-18", 77), ("2021-03-19", 78)], high_risk_triples=high_val
    )
    test_preds = _build_predictions_for_dates(
        meta_df, [("2021-04-04", 94), ("2021-04-05", 95)], high_risk_triples=high_test
    )

    tau_grid = [0.01, 0.06, 0.12, 0.30, 0.60]
    res_clean = evaluate_management_policies(
        paths_df,
        {"P2-LGBM": {"val": val_preds, "test": test_preds}},
        val_threshold_grid=tau_grid,
        edges_df=edges_df,
        cell_static_caps=caps,
    )

    p0_row = res_clean.loc[res_clean["policy_id"] == "P0"].iloc[0]
    p2_row = res_clean.loc[res_clean["policy_id"] == "P2-LGBM"].iloc[0]
    assert p2_row["conflict_slots_60s"] < p0_row["conflict_slots_60s"]
    assert p2_row["pair_co_occupancy_60s"] < p0_row["pair_co_occupancy_60s"]
    assert p2_row["conflict_reduction_pct"] > 50.0
    assert p2_row["mean_detour_overhead_pct"] <= 15.0
    assert p2_row["mean_slot_delay_s"] <= 60.0
    assert float(p2_row["selected_val_tau"]) == pytest.approx(0.12)

    # Corrupt Test predictions & Test flight paths completely while keeping Val untouched:
    test_preds_poisoned = test_preds.copy()
    test_preds_poisoned["p_hazard_lgbm_cal"] = 0.99 - test_preds_poisoned["p_hazard_lgbm_cal"]
    test_preds_poisoned["y_flow_hat_lgbm"] = 9.5
    paths_poisoned = paths_df.copy()
    paths_poisoned.loc[paths_poisoned["split"] == "test", "entry_time_s"] = 1805.0

    res_poisoned = evaluate_management_policies(
        paths_poisoned,
        {"P2-LGBM": {"val": val_preds, "test": test_preds_poisoned}},
        val_threshold_grid=tau_grid,
        edges_df=edges_df,
        cell_static_caps=caps,
    )
    tau_clean = float(
        res_clean.loc[res_clean["policy_id"] == "P2-LGBM", "selected_val_tau"].iloc[0]
    )
    tau_poisoned = float(
        res_poisoned.loc[res_poisoned["policy_id"] == "P2-LGBM", "selected_val_tau"].iloc[0]
    )
    assert tau_clean == tau_poisoned


def test_p2_detours_avoid_creating_secondary_neighbor_window_overloads() -> None:
    """Verify P2 3D A* load penalty avoids dumping multiple flights into a 1-cap neighbor voxel."""
    meta_df, edges_df, caps = _make_mini_corridor_meta_and_edges()
    # Give L1 transit (6,5,0) cap=3.0, direct L2 above (5..7,5,1) tight cap=1.0,
    # and adjacent L2 lane (5..7,4,1) generous cap=3.0.
    caps[format_cell_id(6, 5, 0)]["q90_active_flow"] = 3.0
    for ix in (5, 6, 7):
        caps[format_cell_id(ix, 5, 1)]["q90_active_flow"] = 1.0
        caps[format_cell_id(ix, 4, 1)]["q90_active_flow"] = 3.0
        caps[format_cell_id(ix, 5, 0)]["q90_active_flow"] = 3.0

    path_rows: list[dict[str, Any]] = []
    for split, dt_iso in (("val", "2021-03-18"), ("test", "2021-04-04")):
        # 3 flights in window 2 spaced 200 s apart (different 60 s sub-slots, same 15-min window)
        for idx, t_s in enumerate((1820.0, 2040.0, 2260.0)):
            _append_track(
                path_rows,
                track_id=f"{dt_iso}_SP_{idx}",
                aircraft_id=f"AC_{dt_iso}_SP_{idx}",
                date=dt_iso,
                split=split,
                start_time_s=t_s,
                cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
            )
    paths_df = pd.DataFrame(path_rows)
    trig_c = format_cell_id(6, 5, 0)
    val_preds = _build_predictions_for_dates(
        meta_df, [("2021-03-18", 77)], high_risk_triples={(trig_c, "2021-03-18", 1): (0.28, 2.5)}
    )
    test_preds = _build_predictions_for_dates(
        meta_df, [("2021-04-04", 94)], high_risk_triples={(trig_c, "2021-04-04", 1): (0.28, 2.5)}
    )

    res = evaluate_management_policies(
        paths_df,
        {"P2-LGBM": {"val": val_preds, "test": test_preds}},
        val_threshold_grid=[0.10],
        edges_df=edges_df,
        cell_static_caps=caps,
    )
    p0 = res.loc[res["policy_id"] == "P0"].iloc[0]
    p2 = res.loc[res["policy_id"] == "P2-LGBM"].iloc[0]
    assert p0["overload_cell_windows"] == 0
    assert p2["overload_cell_windows"] <= p0["overload_cell_windows"]


def test_causal_window_shift_prevents_same_window_target_peeking() -> None:
    """Verify window `w` flights consult strictly `w - 1` forecasts (`w == 0` uses Train prior)."""
    meta_df, edges_df, caps = _make_mini_corridor_meta_and_edges()
    transit_cell = format_cell_id(6, 5, 0)

    path_rows: list[dict[str, Any]] = []
    for split, dt_iso in (("val", "2021-03-18"), ("test", "2021-04-04")):
        # Flight in window 0 (t = 120 s) and flight in window 3 (t = 2750 s)
        _append_track(
            path_rows,
            track_id=f"{dt_iso}_W0",
            aircraft_id=f"AC_{dt_iso}_W0",
            date=dt_iso,
            split=split,
            start_time_s=120.0,
            cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
        )
        _append_track(
            path_rows,
            track_id=f"{dt_iso}_W3",
            aircraft_id=f"AC_{dt_iso}_W3",
            date=dt_iso,
            split=split,
            start_time_s=2750.0,
            cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
        )
    paths_df = pd.DataFrame(path_rows)

    # Case A: Same-window rows (window_idx=0 for W0; window_idx=3 for W3) have HUGE hazard=0.95,
    # while causal row (window_idx=2 for W3) and Train prior (train_hazard_rate=0.0005) are tiny!
    peeking_bait_val = {
        (transit_cell, "2021-03-18", 0): (0.95, 5.0),
        (transit_cell, "2021-03-18", 3): (0.95, 5.0),
        (transit_cell, "2021-03-18", 4): (0.95, 5.0),
    }
    peeking_bait_test = {
        (transit_cell, "2021-04-04", 0): (0.95, 5.0),
        (transit_cell, "2021-04-04", 3): (0.95, 5.0),
        (transit_cell, "2021-04-04", 4): (0.95, 5.0),
    }
    val_preds_a = _build_predictions_for_dates(
        meta_df, [("2021-03-18", 77)], high_risk_triples=peeking_bait_val
    )
    test_preds_a = _build_predictions_for_dates(
        meta_df, [("2021-04-04", 94)], high_risk_triples=peeking_bait_test
    )

    res_a = evaluate_management_policies(
        paths_df,
        {"P2-LGBM": {"val": val_preds_a, "test": test_preds_a}},
        val_threshold_grid=[0.10],
        edges_df=edges_df,
        cell_static_caps=caps,
    )
    p2_a = res_a.loc[res_a["policy_id"] == "P2-LGBM"].iloc[0]
    assert p2_a["pct_flights_rerouted"] == pytest.approx(0.0)
    assert p2_a["mean_detour_overhead_pct"] == pytest.approx(0.0)
    assert p2_a["mean_slot_delay_s"] == pytest.approx(0.0)

    # Case B: Put high risk at causal row window_idx=2 (predicting window 3) -> W3 flight reroutes,
    # while W0 flight STILL stays un-rerouted (because W0 uses Train static prior 0.0005 < 0.10)!
    causal_test = {(transit_cell, "2021-04-04", 2): (0.85, 3.0)}
    test_preds_b = _build_predictions_for_dates(
        meta_df, [("2021-04-04", 94)], high_risk_triples=causal_test
    )
    res_b = evaluate_management_policies(
        paths_df,
        {"P2-LGBM": {"val": val_preds_a, "test": test_preds_b}},
        val_threshold_grid=[0.10],
        edges_df=edges_df,
        cell_static_caps=caps,
    )
    p2_b = res_b.loc[res_b["policy_id"] == "P2-LGBM"].iloc[0]
    assert p2_b["pct_flights_rerouted"] == pytest.approx(50.0)
    sched_b = res_b.attrs["test_schedules"]["P2-LGBM"]
    w0_cells = sched_b.loc[sched_b["flight_track_id"] == "2021-04-04_W0", "cell_id"].tolist()
    w3_cells = sched_b.loc[sched_b["flight_track_id"] == "2021-04-04_W3", "cell_id"].tolist()
    assert transit_cell in w0_cells
    assert transit_cell not in w3_cells


def test_optional_gpu_fused_arm_auto_included_when_present(tmp_project_paths: ProjectPaths) -> None:
    """Verify P2-GPU is absent on CPU-only predictions and auto-evaluated when gpu_fused exists."""
    meta_df, edges_df, caps = _make_mini_corridor_meta_and_edges()
    transit_cell = format_cell_id(6, 5, 0)

    path_rows: list[dict[str, Any]] = []
    for split, dt_iso in (("val", "2021-03-18"), ("test", "2021-04-04")):
        for idx, offset in enumerate((0.0, 10.0)):
            _append_track(
                path_rows,
                track_id=f"{dt_iso}_F{idx}",
                aircraft_id=f"AC_{dt_iso}_{idx}",
                date=dt_iso,
                split=split,
                start_time_s=1820.0 + offset,
                cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
            )
    paths_df = pd.DataFrame(path_rows)

    lgbm_val = _build_predictions_for_dates(
        meta_df,
        [("2021-03-18", 77)],
        high_risk_triples={(transit_cell, "2021-03-18", 1): (0.28, 2.0)},
    )
    lgbm_test = _build_predictions_for_dates(
        meta_df,
        [("2021-04-04", 94)],
        high_risk_triples={(transit_cell, "2021-04-04", 1): (0.30, 2.0)},
    )
    lgbm_val.to_parquet(
        tmp_project_paths.predictions_dir / "lgbm_val_predictions.parquet", index=False
    )
    lgbm_test.to_parquet(
        tmp_project_paths.predictions_dir / "lgbm_test_predictions.parquet", index=False
    )

    arms_cpu = discover_prediction_arms(tmp_project_paths.predictions_dir)
    assert list(arms_cpu.keys()) == ["P2-LGBM"]
    df_cpu = evaluate_management_policies(
        paths_df,
        arms_cpu,
        val_threshold_grid=[0.05, 0.15, 0.40],
        edges_df=edges_df,
        cell_static_caps=caps,
    )
    assert set(df_cpu["policy_id"].tolist()) == {"P0", "P1", "P2-LGBM"}

    # Now persist Pass-2 GPU meta-fused prediction files with fused schema columns
    gpu_val = lgbm_val[
        ["cell_id", "date", "day_idx", "window_idx", "iz", "y_flow", "y_hazard"]
    ].copy()
    gpu_val["y_flow_hat_fused"] = lgbm_val["y_flow_hat_lgbm"] * 1.05
    gpu_val["p_hazard_fused_cal"] = np.clip(lgbm_val["p_hazard_lgbm_cal"] * 1.15, 0.0, 0.99)
    gpu_test = lgbm_test[
        ["cell_id", "date", "day_idx", "window_idx", "iz", "y_flow", "y_hazard"]
    ].copy()
    gpu_test["y_flow_hat_fused"] = lgbm_test["y_flow_hat_lgbm"] * 1.05
    gpu_test["p_hazard_fused_cal"] = np.clip(lgbm_test["p_hazard_lgbm_cal"] * 1.15, 0.0, 0.99)

    gpu_val.to_parquet(
        tmp_project_paths.predictions_dir / "gpu_fused_val_predictions.parquet", index=False
    )
    gpu_test.to_parquet(
        tmp_project_paths.predictions_dir / "gpu_fused_test_predictions.parquet", index=False
    )

    arms_gpu = discover_prediction_arms(tmp_project_paths.predictions_dir)
    assert list(arms_gpu.keys()) == ["P2-LGBM", "P2-GPU"]
    df_gpu = evaluate_management_policies(
        paths_df,
        arms_gpu,
        val_threshold_grid=[0.05, 0.15, 0.40],
        edges_df=edges_df,
        cell_static_caps=caps,
    )
    assert set(df_gpu["policy_id"].tolist()) == {"P0", "P1", "P2-LGBM", "P2-GPU"}
    pareto_arms = set(df_gpu.attrs["pareto_df"]["policy_id"].unique().tolist())
    assert "P2-GPU" in pareto_arms


def _make_synthetic_hengqin_grid_and_wind() -> tuple[
    gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]
]:
    """Construct synthetic EPSG:32649 Hengqin-Macao 3-band H3 grid + 2-regime hourly wind table."""
    # Distances from VMMC Runway 16/34 spanning all 4 LAANC tiers: 300m, 1100m, 2200m, 4000m, 5200m
    specs_2d = [
        ("8841036401fffff", 300.0, 4000.0, False, 2400.0, 10.0, False, "EAST_VMMC_CONTROL"),
        ("8841036403fffff", 1100.0, 4200.0, False, 1900.0, 18.0, False, "EAST_VMMC_CONTROL"),
        ("8841036405fffff", 2200.0, 4500.0, False, 1400.0, 22.0, False, "EAST_VMMC_CONTROL"),
        ("8841036407fffff", 3500.0, 400.0, True, 2800.0, 15.0, False, "HELIPORT_EXCLUSION"),
        (
            "8841036409fffff",
            4100.0,
            6000.0,
            False,
            250.0,
            52.0,
            True,
            "WEST_CENTRAL_CROSS_BORDER_CORRIDOR",
        ),
        (
            "884103640bfffff",
            4800.0,
            6500.0,
            False,
            180.0,
            28.0,
            True,
            "WEST_CENTRAL_CROSS_BORDER_CORRIDOR",
        ),
        (
            "884103640dfffff",
            5600.0,
            7100.0,
            False,
            1500.0,
            16.0,
            False,
            "WEST_HENGQIN_MACAO_GENERAL",
        ),
    ]
    vmmc_ceils = compute_vmmc_tiered_ceiling_m(np.array([s[1] for s in specs_2d], dtype=np.float64))

    rows: list[dict[str, Any]] = []
    geoms = []
    bands = ((0.0, 60.0), (60.0, 120.0), (120.0, 300.0))
    for h_i, (h3_id, r_dist, h_dist, is_heli, c_dist, max_bh, in_corr, zone) in enumerate(specs_2d):
        v_ceil = float(vmmc_ceils[h_i])
        h_ceil = 0.0 if is_heli else (60.0 if h_dist <= 1200.0 else 300.0)
        s_ceil = min(v_ceil, h_ceil)
        cliff_m = 180.0 if (in_corr and r_dist < 4500.0) else 60.0
        for b_idx, (z_lo, z_hi) in enumerate(bands):
            clears = (s_ceil >= z_hi) and ((max_bh + 15.0) < z_hi)
            rows.append(
                {
                    "grid_cell_id": f"{h3_id}_B{b_idx + 1}",
                    "h3_cell_id": h3_id,
                    "band_idx": b_idx,
                    "band_label": f"B{b_idx + 1}_{int(z_lo)}_{int(z_hi)}m",
                    "z_low_m": z_lo,
                    "z_high_m": z_hi,
                    "centroid_lat": 22.14 + 0.004 * h_i,
                    "centroid_lon": 113.59 - 0.007 * h_i,
                    "centroid_x_m": 766000.0 - 750.0 * h_i,
                    "centroid_y_m": 2450000.0 + 400.0 * h_i,
                    "cell_area_km2": 0.735,
                    "vmmc_runway_dist_m": r_dist,
                    "vmmc_ceiling_m": v_ceil,
                    "heliport_dist_m": h_dist,
                    "in_heliport_exclusion": is_heli,
                    "heliport_ceiling_m": h_ceil,
                    "static_ceiling_m": s_ceil,
                    "corridor_dist_m": c_dist,
                    "static_ceiling_cliff_m": cliff_m,
                    "building_count": 180,
                    "building_footprint_share": 0.12,
                    "mean_building_height_m": max_bh * 0.45,
                    "max_building_height_m": max_bh,
                    "roughness_index": round(0.12 * np.log1p(max_bh) + 0.02 * np.log1p(180), 5),
                    "nearest_poi_id": f"POI_{h_i}",
                    "nearest_poi_dist_m": 320.0,
                    "in_cross_border_corridor": in_corr,
                    "governance_zone": zone,
                    "is_tier1_authorized": bool(clears),
                }
            )
            x0 = 766000.0 - 750.0 * h_i
            y0 = 2450000.0 + 400.0 * h_i
            geoms.append(box(x0 - 400.0, y0 - 400.0, x0 + 400.0, y0 + 400.0))

    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:32649")

    rng = np.random.default_rng(42)
    wind_rows: list[dict[str, Any]] = []
    for st_id, slat, slon in (("VMMC", 22.1496, 113.5915), ("HENGQIN_PORT", 22.1389, 113.5461)):
        for regime, month, w100_loc, gust_loc, xw_corr_loc, xw_vmmc_loc in (
            ("WINTER_NE_MONSOON", 1, 6.2, 8.5, 4.4, 3.9),
            ("SUMMER_TYPHOON_GUST", 8, 5.6, 8.8, 3.8, 3.5),
        ):
            n_h = 300
            w100 = np.clip(rng.lognormal(np.log(w100_loc), 0.35, size=n_h), 1.0, 22.0)
            w10 = w100 * 0.65
            gust10 = np.maximum(w10 + rng.exponential(2.2, size=n_h), gust_loc * 0.6)
            if regime == "SUMMER_TYPHOON_GUST":
                # Inject typhoon outer-band tail > 17 m/s at p99
                gust10[-6:] = 19.2
                w100[-6:] = 15.5
            ts_seq = pd.date_range("2024-01-01", periods=n_h, freq="h")
            for idx in range(n_h):
                wind_rows.append(
                    {
                        "station_id": st_id,
                        "station_lat": slat,
                        "station_lon": slon,
                        "timestamp_local": ts_seq[idx],
                        "wind_speed_10m_ms": float(w10[idx]),
                        "wind_speed_100m_ms": float(w100[idx]),
                        "wind_gusts_10m_ms": float(gust10[idx]),
                        "vertical_wind_shear_ms": float(abs(w100[idx] - w10[idx])),
                        "vmmc_crosswind_100m_ms": float(w100[idx] * (xw_vmmc_loc / w100_loc)),
                        "corridor_along_100m_ms": float(w100[idx] * 0.55),
                        "corridor_crosswind_100m_ms": float(w100[idx] * (xw_corr_loc / w100_loc)),
                        "month": month,
                        "season_regime": regime,
                    }
                )
    wind_df = pd.DataFrame(wind_rows)

    econ_params = {
        "primary_models": {
            "full_cell_fe_poisson_y_flow": {
                "coefficients": [
                    {"term": "abs_wind_cross_ms_t", "coef": -0.02244},
                    {"term": "wind_gust_excess_ms_t", "coef": -0.19544},
                ]
            },
            "pooled_vertical_band_poisson_y_hazard": {
                "coefficients": [
                    {"term": "band_upper_ge_350m", "coef": -3.15673},
                    {"term": "flow_t", "coef": 0.46627},
                ]
            },
        }
    }
    return gdf, wind_df, econ_params


def test_hengqin_vmmc_ceiling_monotone_with_runway_distance() -> None:
    """Verify VMMC ceiling monotonicity, Tier-1 enforcement, dynamic layer split gain & Issue C5."""
    probe_d = np.array([0.0, 400.0, 650.0, 651.0, 1550.0, 1551.0, 2850.0, 2851.0, 6000.0])
    ceils = compute_vmmc_tiered_ceiling_m(probe_d)
    assert ceils.tolist() == [0.0, 0.0, 0.0, 60.0, 60.0, 120.0, 120.0, 300.0, 300.0]
    assert np.all(np.diff(ceils) >= 0.0)

    hq_gdf, wind_df, econ_params = _make_synthetic_hengqin_grid_and_wind()
    cell_stress_gdf, summary_df = run_hengqin_macao_transfer(hq_gdf, wind_df, econ_params)

    assert isinstance(cell_stress_gdf, gpd.GeoDataFrame)
    assert len(cell_stress_gdf) == len(hq_gdf)

    # Check strict monotonicity of vmmc_ceiling_m ordered by vmmc_runway_dist_m
    hex_ordered = (
        cell_stress_gdf.drop_duplicates("h3_cell_id")
        .sort_values("vmmc_runway_dist_m", kind="mergesort")
        .reset_index(drop=True)
    )
    assert np.all(np.diff(hex_ordered["vmmc_ceiling_m"].to_numpy()) >= 0.0)

    # Unauthorized Tier-1 cells (VMMC inner ceiling < band top, heliport exclusion, or obstacle)
    # MUST have zero dynamic capacity across every season & percentile!
    unauth = cell_stress_gdf.loc[~cell_stress_gdf["is_tier1_authorized"]]
    assert len(unauth) > 0
    for col in [c for c in cell_stress_gdf.columns if c.startswith("dynamic_cap_")]:
        assert np.allclose(unauth[col].to_numpy(dtype=np.float64), 0.0)

    # Across West/Central Cross-Border Corridor, dynamic bi-directional vertical layer splitting
    # (60-120 m vs 120-240 m) must boost capacity & reduce conflict stress vs static single-layer!
    corr_summary = summary_df.loc[
        summary_df["governance_zone"] == "WEST_CENTRAL_CROSS_BORDER_CORRIDOR"
    ]
    assert set(corr_summary["season_regime"].unique()) == {
        "WINTER_NE_MONSOON",
        "SUMMER_TYPHOON_GUST",
    }
    assert set(corr_summary["wind_percentile"].unique()) == {"p50", "p90", "p99"}

    for regime in ("WINTER_NE_MONSOON", "SUMMER_TYPHOON_GUST"):
        sub = corr_summary.loc[corr_summary["season_regime"] == regime].set_index("wind_percentile")
        # Capacity decreases monotonically as wind escalates p50 -> p90 -> p99
        assert (
            sub.loc["p50", "dynamic_split_corridor_cap"]
            > sub.loc["p90", "dynamic_split_corridor_cap"]
            > sub.loc["p99", "dynamic_split_corridor_cap"]
        )
        # Dynamic layer splitting outperforms static single-layer (60-120 m) on stress & capacity
        for pct in ("p50", "p90"):
            assert (
                sub.loc[pct, "dynamic_split_corridor_cap"] > sub.loc[pct, "static_single_layer_cap"]
            )
            assert (
                sub.loc[pct, "dynamic_split_conflict_stress"]
                < sub.loc[pct, "static_single_layer_conflict_stress"]
            )

    assert "Open-Meteo" in ISSUE_C5_SYNOPTIC_WIND_CAVEAT
    assert "synoptic" in ISSUE_C5_SYNOPTIC_WIND_CAVEAT.lower()
    assert summary_df.attrs.get("synoptic_wind_caveat") == ISSUE_C5_SYNOPTIC_WIND_CAVEAT


def test_cli_04_verifies_freeze_manifest_and_writes_all_outputs(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify 04_grid_management_and_hengqin.py enforces verify_freeze_manifest & writes outputs."""
    assert len(DEFAULT_VAL_THRESHOLD_GRID) >= 9
    meta_df, edges_df, caps = _make_mini_corridor_meta_and_edges()
    hotspot = format_cell_id(6, 5, 0)

    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for idx, off in enumerate((0.0, 12.0)):
        _append_track(
            val_rows,
            track_id=f"2021-03-18_V{idx}",
            aircraft_id=f"AC_V{idx}",
            date="2021-03-18",
            split="val",
            start_time_s=1820.0 + off,
            cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
        )
        _append_track(
            test_rows,
            track_id=f"2021-04-04_T{idx}",
            aircraft_id=f"AC_T{idx}",
            date="2021-04-04",
            split="test",
            start_time_s=1820.0 + off,
            cells=[(5, 5, 0), (6, 5, 0), (7, 5, 0)],
        )
    val_paths_df = pd.DataFrame(val_rows)
    test_paths_df = pd.DataFrame(test_rows)

    # Minimal trajair_3d_panel.parquet with train/val/test wind columns
    panel_records: list[dict[str, Any]] = []
    for cid in meta_df["cell_id"].tolist():
        is_term = bool(meta_df.loc[meta_df["cell_id"] == cid, "is_terminal_approach_cell"].iloc[0])
        ix_v = int(meta_df.loc[meta_df["cell_id"] == cid, "ix"].iloc[0])
        iy_v = int(meta_df.loc[meta_df["cell_id"] == cid, "iy"].iloc[0])
        iz_v = int(meta_df.loc[meta_df["cell_id"] == cid, "iz"].iloc[0])
        xc = float(meta_df.loc[meta_df["cell_id"] == cid, "x_center_km"].iloc[0])
        yc = float(meta_df.loc[meta_df["cell_id"] == cid, "y_center_km"].iloc[0])
        zc = float(meta_df.loc[meta_df["cell_id"] == cid, "z_center_m"].iloc[0])
        for sp, dt_iso, d_idx in (
            ("train", "2020-09-12", 0),
            ("val", "2021-03-18", 77),
            ("test", "2021-04-04", 94),
        ):
            for w_i in range(6):
                panel_records.append(
                    {
                        "cell_id": cid,
                        "ix": ix_v,
                        "iy": iy_v,
                        "iz": iz_v,
                        "x_center_km": xc,
                        "y_center_km": yc,
                        "z_center_m": zc,
                        "is_terminal_approach_cell": is_term,
                        "date": dt_iso,
                        "day_idx": d_idx,
                        "split": sp,
                        "window_idx": w_i,
                        "flow_t": 0,
                        "hazard_t": 0,
                        "wind_along_ms_t": 2.0,
                        "wind_cross_ms_t": 3.0,
                        "abs_wind_cross_ms_t": 3.0,
                        "wind_gust_ms_t": 5.5,
                        "visibility_sm_t": 10.0,
                        "has_active_neighborhood": True,
                        "y_flow": 0.1,
                        "y_hazard": 0.0,
                        "has_valid_target": w_i < 5,
                    }
                )
    panel_df = pd.DataFrame(panel_records)

    hq_gdf, hq_wind_df, econ_params = _make_synthetic_hengqin_grid_and_wind()
    feat_manifest = {
        "schema_version": "1.0",
        "fitted_strictly_on_split": "train",
        "trajair_cell_train_caps": caps,
    }

    fdir = tmp_project_paths.frozen_dir
    files_to_lock: list[Path] = []
    for fname, writer in [
        ("trajair_3d_panel.parquet", lambda p: panel_df.to_parquet(p, index=False)),
        ("trajair_graph_edges.csv", lambda p: edges_df.to_csv(p, index=False)),
        ("trajair_val_flight_paths.parquet", lambda p: val_paths_df.to_parquet(p, index=False)),
        ("trajair_test_flight_paths.parquet", lambda p: test_paths_df.to_parquet(p, index=False)),
        ("hengqin_macao_h3_grid.gpkg", lambda p: hq_gdf.to_file(p, driver="GPKG")),
        ("hengqin_macao_wind_hourly.parquet", lambda p: hq_wind_df.to_parquet(p, index=False)),
        (
            "feature_manifest.json",
            lambda p: p.write_text(json.dumps(feat_manifest, indent=2) + "\n", encoding="utf-8"),
        ),
    ]:
        fp = fdir / fname
        writer(fp)
        files_to_lock.append(fp)

    manifest_payload = {
        "schema_version": "1.0",
        "frozen_at_utc": utc_now_iso(),
        "random_seed": 42,
        "splits": {
            "trajair": {
                "train_dates": ["2020-09-12"],
                "val_dates": ["2021-03-18"],
                "test_dates": ["2021-04-04"],
                "zero_day_overlap": True,
            }
        },
        "artifacts": {
            fp.name: {
                "relative_path": f"data/frozen/{fp.name}",
                "size_bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            }
            for fp in files_to_lock
        },
    }
    (fdir / "FREEZE_MANIFEST.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )

    (tmp_project_paths.metrics_dir / "h1b_econometrics.json").write_text(
        json.dumps(econ_params, indent=2) + "\n", encoding="utf-8"
    )
    lgbm_val = _build_predictions_for_dates(
        meta_df, [("2021-03-18", 77)], high_risk_triples={(hotspot, "2021-03-18", 1): (0.30, 2.2)}
    )
    lgbm_test = _build_predictions_for_dates(
        meta_df, [("2021-04-04", 94)], high_risk_triples={(hotspot, "2021-04-04", 1): (0.32, 2.2)}
    )
    lgbm_val.to_parquet(
        tmp_project_paths.predictions_dir / "lgbm_val_predictions.parquet", index=False
    )
    lgbm_test.to_parquet(
        tmp_project_paths.predictions_dir / "lgbm_test_predictions.parquet", index=False
    )

    # Load CLI script module dynamically
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "04_grid_management_and_hengqin.py"
    )
    spec = importlib.util.spec_from_file_location("script_04_mgmt", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(["--project-root", str(tmp_project_paths.root), "--n-boot", "50"])
    assert rc == 0

    expected_outputs = [
        tmp_project_paths.metrics_dir / "h3_management_metrics.json",
        tmp_project_paths.tables_dir / "management_policy_summary.csv",
        tmp_project_paths.tables_dir / "management_pareto.csv",
        tmp_project_paths.metrics_dir / "hengqin_transfer_metrics.json",
        tmp_project_paths.tables_dir / "hengqin_corridor_summary.csv",
        tmp_project_paths.tables_dir / "hengqin_cell_stress.parquet",
    ]
    for out_p in expected_outputs:
        assert out_p.is_file(), f"Expected output missing: {out_p}"
        assert out_p.stat().st_size > 0

    def _reject_nan_inf(const: str) -> None:
        raise ValueError(f"Non-standard JSON constant {const!r} found!")

    mgt_json = json.loads(
        (tmp_project_paths.metrics_dir / "h3_management_metrics.json").read_text(encoding="utf-8"),
        parse_constant=_reject_nan_inf,
    )
    hq_json = json.loads(
        (tmp_project_paths.metrics_dir / "hengqin_transfer_metrics.json").read_text(
            encoding="utf-8"
        ),
        parse_constant=_reject_nan_inf,
    )
    assert mgt_json["policies_test"][0]["selected_val_tau"] is None
    assert "synoptic_wind_caveat" in hq_json
    assert "Open-Meteo" in hq_json["synoptic_wind_caveat"]

    # Also verify direct runner helpers return non-empty payloads
    m_res = run_management_analysis(tmp_project_paths, n_boot=50)
    h_res = run_hengqin_transfer_analysis(tmp_project_paths)
    assert "policies_test" in m_res
    assert "synoptic_wind_caveat" in h_res

    # Tamper with frozen file -> CLI MUST abort via verify_freeze_manifest!
    (fdir / "trajair_graph_edges.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="size mismatch|SHA-256"):
        mod.main(["--project-root", str(tmp_project_paths.root), "--n-boot", "50"])


def test_p2_gpu_discovery_pins_fused_columns_and_rejects_lgbm_fallback(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Important #5: P2-GPU discovery pins fused columns so malformed files cannot use LGBM cols."""
    from airspace_grid.analysis.management import _resolve_prediction_columns

    base = pd.DataFrame(
        {
            "cell_id": ["x06_y05_z0"],
            "date": ["2021-03-18"],
            "window_idx": [1],
            "p_hazard_lgbm_cal": [0.1],
            "y_flow_hat_lgbm": [1.0],
        }
    )
    for name in (
        "lgbm_val_predictions.parquet",
        "lgbm_test_predictions.parquet",
        "gpu_fused_val_predictions.parquet",
        "gpu_fused_test_predictions.parquet",
    ):
        base.to_parquet(tmp_project_paths.predictions_dir / name, index=False)

    arms = discover_prediction_arms(tmp_project_paths.predictions_dir)
    assert arms["P2-GPU"].get("p_col") == "p_hazard_fused_cal"
    assert arms["P2-GPU"].get("flow_col") == "y_flow_hat_fused"
    with pytest.raises(ValueError, match="p_hazard_fused_cal|calibrated hazard"):
        _resolve_prediction_columns(
            arms["P2-GPU"]["val"],
            p_col=arms["P2-GPU"]["p_col"],
            flow_col=arms["P2-GPU"]["flow_col"],
        )

