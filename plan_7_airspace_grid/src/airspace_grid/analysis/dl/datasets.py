"""Frozen DL/LLM dataset loaders, intra-day L=8 3D ST-GATv2 windows & zero-leakage prompts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airspace_grid.config import PROJECT_ROOT, ProjectPaths
from airspace_grid.grid.freeze import TRAJAIR_CONTINUOUS_FEATURES, verify_freeze_manifest

# 17 continuous causal (<= t) predictors standardized strictly using Train-only statistics
STGAT_CONT_FEATURES: tuple[str, ...] = TRAJAIR_CONTINUOUS_FEATURES

# Total node input channels per lag step:
# 17 standardized continuous + 4 causal context channels (hour_sin, hour_cos, is_term, is_act_nbhd)
# + 1 intra-day lag_valid indicator = 22 channels
STGAT_IN_CHANNELS: int = len(STGAT_CONT_FEATURES) + 5
STGAT_EDGE_DIM: int = 5

_OUTCOME_LEAK_SCRUB_RE = re.compile(
    r"[^.?!;\n]*\b(?:EVASIVE|NMAC|NOTIFIED|NTFYD|NTFD|LAW\s+ENFORCEMENT)\b[^.?!;\n]*[.?!;]?",
    re.IGNORECASE,
)


def load_frozen_dl_inputs(project_root: Path | None = None) -> dict[str, Any]:
    """Verify `FREEZE_MANIFEST.json` SHA-256 integrity and load frozen Layer 1 & Layer 2 tables."""
    paths = ProjectPaths.from_root(project_root or PROJECT_ROOT)
    freeze_check = verify_freeze_manifest(paths.frozen_dir)

    manifest = json.loads((paths.frozen_dir / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    feature_manifest = json.loads(
        (paths.frozen_dir / "feature_manifest.json").read_text(encoding="utf-8")
    )
    trajair_panel_df = pd.read_parquet(paths.frozen_dir / "trajair_3d_panel.parquet")
    trajair_edges_df = pd.read_csv(paths.frozen_dir / "trajair_graph_edges.csv")
    faa_incidents_df = pd.read_parquet(paths.frozen_dir / "faa_incidents.parquet")
    faa_gold_df = pd.read_csv(paths.frozen_dir / "faa_gold_audit_240.csv")

    return {
        "paths": paths,
        "freeze_check": freeze_check,
        "manifest": manifest,
        "feature_manifest": feature_manifest,
        "trajair_panel_df": trajair_panel_df,
        "trajair_edges_df": trajair_edges_df,
        "faa_incidents_df": faa_incidents_df,
        "faa_gold_df": faa_gold_df,
    }


def build_stgat_graph_tensors(
    panel_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    feature_manifest: Mapping[str, Any],
    *,
    lookback: int = 8,
    cont_features: tuple[str, ...] = STGAT_CONT_FEATURES,
) -> dict[str, Any]:
    """Build strictly intra-day `L=8` (`2h`) 3D corridor graph snapshots standardized on `Train`.

    Boundary Purge Contract:
    - Every snapshot `(date, window_idx = w)` with `has_valid_target == True` (`w in 0..54`)
      constructs its `L`-step lookback strictly within that same calendar `date` (`w - L + 1 .. w`).
    - Pre-`07:00` intra-day steps (`t_src < 0`) are strictly zero-filled across all channels with
      `lag_valid == 0.0` (final channel `-1`), guaranteeing zero cross-day boundary leakage from
      `date - 1` into `date`.
    """
    if lookback < 2:
        raise ValueError(f"lookback must be >= 2, got {lookback}")

    cell_ids = sorted(panel_df["cell_id"].astype(str).unique().tolist())
    cell_to_idx = {cid: idx for idx, cid in enumerate(cell_ids)}
    num_nodes = len(cell_ids)

    # Filter/remap directed 6-connected 3D edges onto present canonical node indices [0..N-1]
    e_sub = edges_df.loc[
        edges_df["src_cell_id"].astype(str).isin(cell_to_idx)
        & edges_df["dst_cell_id"].astype(str).isin(cell_to_idx)
    ].copy()
    src_idx = np.array([cell_to_idx[str(c)] for c in e_sub["src_cell_id"]], dtype=np.int64)
    dst_idx = np.array([cell_to_idx[str(c)] for c in e_sub["dst_cell_id"]], dtype=np.int64)
    edge_index = np.stack([src_idx, dst_idx], axis=0)

    is_vert = (
        (e_sub["delta_iz"].to_numpy(dtype=np.int64) != 0)
        | (e_sub["edge_type"].astype(str).to_numpy() == "vertical")
    ).astype(np.float32)
    edge_attr = np.column_stack(
        [
            e_sub["dist_km"].to_numpy(dtype=np.float32),
            e_sub["delta_ix"].to_numpy(dtype=np.float32),
            e_sub["delta_iy"].to_numpy(dtype=np.float32),
            e_sub["delta_iz"].to_numpy(dtype=np.float32),
            is_vert,
        ]
    ).astype(np.float32)

    # Extract altitude band id (0, 1, 2) per node
    cell_band_df = (
        panel_df[["cell_id", "iz"]]
        .drop_duplicates(subset=["cell_id"])
        .assign(node_idx=lambda d: d["cell_id"].astype(str).map(cell_to_idx))
        .sort_values("node_idx")
    )
    band_ids = cell_band_df["iz"].to_numpy(dtype=np.int64)

    scalers = feature_manifest.get("trajair_scalers", {})
    means = np.array(
        [float(scalers.get(col, {}).get("mean", 0.0)) for col in cont_features],
        dtype=np.float32,
    )
    stds = np.maximum(
        np.array(
            [float(scalers.get(col, {}).get("std", 1.0)) for col in cont_features],
            dtype=np.float32,
        ),
        1e-6,
    )

    n_cont = len(cont_features)
    total_channels = n_cont + 5
    work = panel_df.sort_values(["date", "window_idx", "cell_id"], kind="mergesort").reset_index(
        drop=True
    )

    splits_out: dict[str, dict[str, Any]] = {}
    for sp_name in ("train", "val", "test"):
        sp_df = work.loc[work["split"] == sp_name]
        if sp_df.empty:
            splits_out[sp_name] = {
                "x_seq": np.empty((0, lookback, num_nodes, total_channels), dtype=np.float32),
                "y_flow": np.empty((0, num_nodes), dtype=np.float32),
                "y_hazard": np.empty((0, num_nodes), dtype=np.int64),
                "meta_df": pd.DataFrame(),
            }
            continue

        snap_x_list: list[np.ndarray] = []
        snap_yf_list: list[np.ndarray] = []
        snap_yh_list: list[np.ndarray] = []
        meta_parts: list[pd.DataFrame] = []

        for _, day_df in sp_df.groupby("date", sort=True):
            day_sorted = day_df.sort_values(["window_idx", "cell_id"], kind="mergesort")
            uniq_wins = sorted(day_sorted["window_idx"].unique().tolist())
            w_to_pos = {int(w): pos for pos, w in enumerate(uniq_wins)}
            n_w = len(uniq_wins)
            if len(day_sorted) != n_w * num_nodes:
                raise ValueError(
                    f"Incomplete day grid on {day_sorted['date'].iloc[0]}: "
                    f"got {len(day_sorted)} rows, expected {n_w * num_nodes}."
                )

            raw_cont = day_sorted[list(cont_features)].to_numpy(dtype=np.float32)
            raw_cont = np.where(np.isfinite(raw_cont), raw_cont, means)
            norm_cont = ((raw_cont - means) / stds).reshape(n_w, num_nodes, n_cont)

            hrs = day_sorted["hour_of_day"].to_numpy(dtype=np.float32).reshape(n_w, num_nodes)
            hr_angle = (2.0 * math.pi * hrs) / 24.0
            is_term = (
                day_sorted["is_terminal_approach_cell"]
                .to_numpy(dtype=np.float32)
                .reshape(n_w, num_nodes)
            )
            is_act = (
                day_sorted["has_active_neighborhood"]
                .to_numpy(dtype=np.float32)
                .reshape(n_w, num_nodes)
            )

            day_feat = np.empty((n_w, num_nodes, total_channels), dtype=np.float32)
            day_feat[:, :, :n_cont] = norm_cont
            day_feat[:, :, n_cont] = np.sin(hr_angle)
            day_feat[:, :, n_cont + 1] = np.cos(hr_angle)
            day_feat[:, :, n_cont + 2] = is_term
            day_feat[:, :, n_cont + 3] = is_act
            day_feat[:, :, n_cont + 4] = 1.0  # lag_valid == 1.0 on observed intra-day steps

            valid_mask = day_sorted["has_valid_target"].to_numpy(dtype=bool).reshape(n_w, num_nodes)
            yf_day = (
                day_sorted["y_flow"]
                .fillna(0.0)
                .to_numpy(dtype=np.float32)
                .reshape(n_w, num_nodes)
            )
            yh_day = (
                day_sorted["y_hazard"]
                .fillna(0)
                .to_numpy(dtype=np.int64)
                .reshape(n_w, num_nodes)
            )

            for w_val in uniq_wins:
                pos = w_to_pos[int(w_val)]
                if not bool(valid_mask[pos].all()):
                    continue
                x_win = np.zeros((lookback, num_nodes, total_channels), dtype=np.float32)
                for lag_i in range(lookback):
                    src_w = int(w_val) - (lookback - 1 - lag_i)
                    if src_w >= 0 and src_w in w_to_pos:
                        x_win[lag_i] = day_feat[w_to_pos[src_w]]
                snap_x_list.append(x_win)
                snap_yf_list.append(yf_day[pos])
                snap_yh_list.append(yh_day[pos])

            meta_day = day_sorted.loc[
                day_sorted["has_valid_target"],
                [
                    "cell_id",
                    "date",
                    "day_idx",
                    "window_idx",
                    "iz",
                    "has_active_neighborhood",
                    "split",
                    "y_flow",
                    "y_hazard",
                ],
            ].copy()
            meta_parts.append(meta_day)

        splits_out[sp_name] = {
            "x_seq": np.stack(snap_x_list, axis=0).astype(np.float32),
            "y_flow": np.stack(snap_yf_list, axis=0).astype(np.float32),
            "y_hazard": np.stack(snap_yh_list, axis=0).astype(np.int64),
            "meta_df": pd.concat(meta_parts, ignore_index=True),
        }

    return {
        "cell_ids": cell_ids,
        "num_nodes": num_nodes,
        "in_channels": total_channels,
        "edge_dim": STGAT_EDGE_DIM,
        "lookback": int(lookback),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "band_ids": band_ids,
        "splits": splits_out,
    }


def build_active_traffic_briefing_splits(
    panel_df: pd.DataFrame,
    feature_manifest: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Extract strictly causal active-traffic-anchored cell-windows (`flow_t > 0 | hazard_t > 0`).

    Covers `Train` (Days `1–77`), `Val` (Days `78–94`), and `Test` (Days `95–111`), attaching
    `Train`-only static cell baselines (`cell_train_mean_flow`, `cell_train_q90_cap`).
    """
    active = panel_df.loc[
        panel_df["has_valid_target"].astype(bool)
        & ((panel_df["flow_t"] > 0) | (panel_df["hazard_t"] > 0))
    ].copy()

    caps = feature_manifest.get("trajair_cell_train_caps", {})
    mean_map = {str(cid): float(v.get("mean_train_flow", 0.0)) for cid, v in caps.items()}
    q90_map = {str(cid): float(v.get("q90_active_flow", 1.0)) for cid, v in caps.items()}
    active["cell_train_mean_flow"] = active["cell_id"].astype(str).map(mean_map).fillna(0.0)
    active["cell_train_q90_cap"] = active["cell_id"].astype(str).map(q90_map).fillna(1.0)

    out: dict[str, pd.DataFrame] = {}
    for sp_name in ("train", "val", "test"):
        sub = (
            active.loc[active["split"] == sp_name]
            .sort_values(["date", "window_idx", "cell_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        out[sp_name] = sub
    return out


def estimate_token_budget(text: str) -> int:
    """Return a conservative upper-bound BPE token estimate (`<= 320` budget guard)."""
    s = str(text or "")
    if not s:
        return 0
    word_like = len(re.findall(r"\w+|[^\w\s]", s))
    return int(math.ceil(max(word_like * 1.15, len(s) / 3.5)))


def _format_window_clock_et(window_idx: int) -> str:
    mins_from_0700 = int(window_idx) * 15
    hh0 = 7 + (mins_from_0700 // 60)
    mm0 = mins_from_0700 % 60
    mins_end = mins_from_0700 + 15
    hh1 = 7 + (mins_end // 60)
    mm1 = mins_end % 60
    return f"{hh0:02d}:{mm0:02d}-{hh1:02d}:{mm1:02d} ET"


def build_utm_tactical_briefing_prompt(row: Mapping[str, Any]) -> str:
    """Serialize strictly `<= t` 3D voxel & ASOS wind state into a `<= 320`-token UTM briefing.

    ZERO-LEAKAGE CONTRACT:
    Explicitly whitelists only `<= t` causal indicators and Train-only static cell priors.
    Forward target columns (`y_flow`, `y_hazard`) are NEVER accessed.
    """
    cid = str(row["cell_id"])
    iz = int(row.get("iz", 0))
    band_default = ("L1_50_350m", "L2_350_650m", "L3_650_1200m")[min(max(iz, 0), 2)]
    band = str(row.get("band_label", band_default))
    xc = float(row.get("x_center_km", 0.0))
    yc = float(row.get("y_center_km", 0.0))
    zc = float(row.get("z_center_m", 200.0))
    is_term = "YES" if bool(row.get("is_terminal_approach_cell", False)) else "NO"
    win_idx = int(row.get("window_idx", 0))
    clock_str = _format_window_clock_et(win_idx)

    f0 = float(row.get("flow_t", 0.0))
    fl1 = float(row.get("flow_lag1", 0.0))
    fl2 = float(row.get("flow_lag2", 0.0))
    fl3 = float(row.get("flow_lag3", 0.0))
    ac_sec = float(row.get("aircraft_seconds_t", 0.0))
    spd = float(row.get("mean_speed_ms_t", 0.0))
    hdg_disp = float(row.get("heading_dispersion_t", 0.0))
    haz_t = int(round(float(row.get("hazard_t", 0.0))))
    nbr_in = float(row.get("neighbor_inflow_t", 0.0))

    w_along = float(row.get("wind_along_ms_t", 0.0))
    w_cross = float(row.get("wind_cross_ms_t", 0.0))
    w_gust = float(row.get("wind_gust_ms_t", 0.0))
    vis_sm = float(row.get("visibility_sm_t", 10.0))
    tr_mean = float(row.get("cell_train_mean_flow", 0.0))
    tr_cap = float(row.get("cell_train_q90_cap", 1.0))

    return (
        "UTM 3D Corridor Tactical Risk Briefing (KBTP Runway 08/26, strictly <= t):\n"
        f"Voxel: {cid} ({band}, x={xc:+.1f}km, y={yc:+.1f}km, z={zc:.0f}m AGL, "
        f"terminal_approach={is_term}) | Window t={win_idx} ({clock_str})\n"
        f"Traffic (<= t): flow_lags=[t-3:{fl3:.0f}, t-2:{fl2:.0f}, t-1:{fl1:.0f}, t:{f0:.0f}], "
        f"dwell={ac_sec:.0f}s, speed={spd:.1f}m/s, hdg_disp={hdg_disp:.2f}, "
        f"hazard_t={haz_t}, 6nbr_inflow={nbr_in:.0f}, "
        f"train_prior_mean={tr_mean:.2f}, static_cap={tr_cap:.1f}\n"
        f"ASOS Weather (<= t): rwy_along={w_along:+.1f}m/s, crosswind={w_cross:+.1f}m/s "
        f"(|cross|={abs(w_cross):.1f}m/s), gust={w_gust:.1f}m/s, vis={vis_sm:.1f}sm\n"
        f"Question: Will voxel {cid} experience a multi-aircraft co-occupancy or <=500m/100m "
        "3D conflict hazard in the next 15-minute window (t+1)?\n"
        "Answer YES or NO:"
    )


def _extract_safe_masked_faa_text(row: Mapping[str, Any], max_text_chars: int) -> str:
    raw_masked = str(row.get("masked_pre_outcome_text", "") or "").strip()
    scrubbed = _OUTCOME_LEAK_SCRUB_RE.sub(" ", raw_masked)
    scrubbed = re.sub(r"\s+", " ", scrubbed).strip()
    if len(scrubbed) > max_text_chars:
        scrubbed = scrubbed[: max_text_chars - 3].rstrip() + "..."
    return scrubbed


def build_faa_conflict_yes_no_prompt(
    row: Mapping[str, Any],
    *,
    max_text_chars: int = 900,
) -> str:
    """Build a zero-leakage FAA UAS sighting severe-conflict prompt (`<= t` masked narrative)."""
    fq = str(row.get("fiscal_quarter", "UNKNOWN") or "UNKNOWN")
    city = str(row.get("city", "") or "UNKNOWN")
    state = str(row.get("state", "") or "UNKNOWN")
    fac = str(row.get("facility_code", "") or row.get("airport_faaid", "") or "UNSPECIFIED")
    text = _extract_safe_masked_faa_text(row, max_text_chars=max_text_chars)

    return (
        "FAA Terminal Airspace UAS Conflict Risk Assessment (pre-outcome masked report):\n"
        f"Quarter: {fq} | Location: {city}, {state} | Facility: {fac}\n"
        f"Narrative: {text}\n"
        "Question: Does this sighting involve close proximity (<=500 ft / same-altitude / "
        "overhead / near-miss hazard) to manned aircraft?\n"
        "Answer YES or NO:"
    )


def build_faa_structured_extraction_prompt(
    row: Mapping[str, Any],
    *,
    max_text_chars: int = 950,
) -> str:
    """Build a zero-leakage JSON extraction prompt for the 240-row FAA gold audit benchmark."""
    fq = str(row.get("fiscal_quarter", "UNKNOWN") or "UNKNOWN")
    city = str(row.get("city", "") or "UNKNOWN")
    state = str(row.get("state", "") or "UNKNOWN")
    fac = str(row.get("facility_code", "") or row.get("airport_faaid", "") or "UNSPECIFIED")
    text = _extract_safe_masked_faa_text(row, max_text_chars=max_text_chars)

    return (
        "Extract structured aviation attributes from this pre-outcome FAA UAS sighting report.\n"
        f"Quarter: {fq} | Location: {city}, {state} | Facility: {fac}\n"
        f"Narrative: {text}\n"
        "Return ONLY a valid JSON object with keys:\n"
        '{"uas_altitude_ft": <float or null>, "exceeds_400ft": <0 or 1>, '
        '"is_approach_departure": <0 or 1>, "is_close_or_evasive": <0 or 1>}\n'
        "Rules: exceeds_400ft=1 iff UAS altitude > 400 ft; is_approach_departure=1 iff aircraft "
        "is on final/approach/base/downwind/runway/departure/climbout; is_close_or_evasive=1 iff "
        "<=500 ft lateral/vertical proximity, overhead/underneath/wingtip/cockpit pass, or "
        "same-altitude conflict.\n"
        "JSON:"
    )


def parse_faa_llm_json_output(raw_text: str) -> dict[str, Any]:
    """Parse structured FAA extraction JSON from raw or markdown-fenced LLM generation output."""
    txt = str(raw_text or "").strip()
    fenced = re.search(r"\{[^{}]*\}", txt, flags=re.DOTALL)
    candidate = fenced.group(0) if fenced else txt

    parsed: dict[str, Any] = {}
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = {}

    raw_alt = parsed.get("uas_altitude_ft")
    alt_val: float | None
    if raw_alt is None or raw_alt == "" or str(raw_alt).lower() in {"null", "none", "nan"}:
        alt_val = None
    else:
        try:
            v = float(raw_alt)
            alt_val = v if math.isfinite(v) and 0.0 <= v <= 65000.0 else None
        except (TypeError, ValueError):
            alt_val = None

    def _to_bin(key: str, default: int = 0) -> int:
        val = parsed.get(key, default)
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, (int, float)):
            return 1 if float(val) >= 0.5 else 0
        s_val = str(val).strip().lower()
        if s_val in {"1", "true", "yes"}:
            return 1
        return 0

    exc = _to_bin("exceeds_400ft", 1 if (alt_val is not None and alt_val > 400.0) else 0)
    if alt_val is not None:
        exc = 1 if alt_val > 400.0 else 0
    return {
        "uas_altitude_ft": alt_val,
        "exceeds_400ft": exc,
        "is_approach_departure": _to_bin("is_approach_departure", 0),
        "is_close_or_evasive": _to_bin("is_close_or_evasive", 0),
    }


__all__ = [
    "STGAT_CONT_FEATURES",
    "STGAT_EDGE_DIM",
    "STGAT_IN_CHANNELS",
    "build_active_traffic_briefing_splits",
    "build_faa_conflict_yes_no_prompt",
    "build_faa_structured_extraction_prompt",
    "build_stgat_graph_tensors",
    "build_utm_tactical_briefing_prompt",
    "estimate_token_budget",
    "load_frozen_dl_inputs",
    "parse_faa_llm_json_output",
]
