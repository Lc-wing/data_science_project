"""Cryptographic SHA-256 panel freezer, Train-only scaler fitter & data dictionary writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from airspace_grid.config import (
    GRID_3D_SPEC,
    RANDOM_SEED,
    TRAJAIR_SPLIT_COUNTS,
    Grid3DSpec,
    ProjectPaths,
    sha256_file,
    utc_now_iso,
)
from airspace_grid.grid.faa_text_parser import build_faa_panels
from airspace_grid.grid.hengqin_macao_grid import (
    build_hengqin_macao_h3_grid,
    build_hengqin_macao_wind_hourly,
)
from airspace_grid.grid.trajair_voxelizer import voxelize_trajair_111d
from airspace_grid.ingest.faa_sightings import quarter_sort_key

FREEZE_MANIFEST_FILENAME: str = "FREEZE_MANIFEST.json"

TRAJAIR_CONTINUOUS_FEATURES: tuple[str, ...] = (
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
    "x_center_km",
    "y_center_km",
    "z_center_m",
)

FAA_MORPHOLOGY_FEATURES: tuple[str, ...] = (
    "total_cells",
    "pct_zero_ceiling",
    "mean_ceiling_ft",
    "ceiling_cliff_index",
    "multi_airport_overlap_share",
)


def _fit_column_scaler_stats(df_train: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, Any]:
    """Compute Train-only mean, std (floor 1e-6), min, max, and quantiles (`q10/q50/q90`)."""
    stats: dict[str, Any] = {}
    for col in columns:
        if col not in df_train.columns:
            continue
        vals = pd.to_numeric(df_train[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            stats[col] = {
                "count": 0,
                "mean": 0.0,
                "std": 1.0,
                "min": 0.0,
                "q10": 0.0,
                "q50": 0.0,
                "q90": 0.0,
                "max": 0.0,
            }
            continue
        std_val = float(np.std(vals, ddof=0))
        q10, q50, q90 = np.quantile(vals, [0.10, 0.50, 0.90]).tolist()
        stats[col] = {
            "count": int(vals.size),
            "mean": float(np.mean(vals)),
            "std": float(std_val if std_val > 1e-8 else 1.0),
            "min": float(np.min(vals)),
            "q10": float(q10),
            "q50": float(q50),
            "q90": float(q90),
            "max": float(np.max(vals)),
        }
    return stats


def _build_data_dictionary_markdown(summary_meta: dict[str, Any]) -> str:
    """Render comprehensive `data/frozen/data_dictionary.md` documenting every frozen artifact."""
    tr = summary_meta["trajair"]
    faa = summary_meta["faa"]
    hq = summary_meta["hengqin_macao"]
    faa_tr = faa["split_counts"].get("train", 0)
    faa_va = faa["split_counts"].get("val", 0)
    faa_te = faa["split_counts"].get("test", 0)
    lines = [
        "# Plan 7 Frozen Data Dictionary (`data/frozen/`)",
        "",
        "All tables in `data/frozen/` are cryptographically locked via `FREEZE_MANIFEST.json`",
        "(`SHA-256`) and serialized with `zstd` Parquet compression. Every feature scaler and",
        'active-corridor filter is fit **strictly on `split == "train"`**.',
        "",
        "---",
        "",
        "## 1. Layer 1 — FAA LAANC Static Grids & Non-Leaky UAS Sightings",
        "",
        f"### `faa_incidents.parquet` (`{faa['incident_rows']}` rows)",
        f"- **Chronological split**: `train` (`<= FY24_Q4`, `{faa_tr}` rows),",
        f"  `val` (`FY25`, `{faa_va}` rows), `test` (`FY26`, `{faa_te}` rows).",
        "- **Key columns**:",
        "  - `incident_id`: Unique deterministic identifier (`FAA_00001`..).",
        "  - `fiscal_quarter`, `fiscal_year`, `split`, `event_date`, `state`, `city`,",
        "    `source_file`.",
        "  - `facility_code`: Reporting ATC facility/airport code extracted from narrative.",
        "  - `airport_faaid`, `match_method`: Linked FAA UASFM LAANC airport (`explicit_facility`,",
        "    `governing_hub_35km` such as `KJFK -> LGA`, `city_state_exact`, `city_state_35km`,",
        "    or `unmatched`).",
        "  - `aircraft_altitude_ft`, `uas_altitude_ft`, `altitude_known`,",
        "    `exceeds_400ft` (`1` iff `uas_altitude_ft > 400.0`).",
        "  - `is_approach_departure` (`1` iff terminal final/approach/runway/departure/climbout).",
        "  - `is_close_or_evasive` (`1` iff explicit non-negated evasive maneuver,",
        "    `NMAC`/`NEAR MISS`/`OVERHEAD`/`SAME ALTITUDE`, or `<= 500 ft` proximity).",
        "  - `masked_pre_outcome_text`: Pre-outcome narrative stripped of `[NO ]EVASIVE ACTION`",
        "    and law-enforcement `NOTIFIED` sentences (zero tautological target leakage).",
        "  - `airport_icao`, `airport_name`, `region`, `primary_airspace_class`, `total_cells`,",
        "    `pct_zero_ceiling`, `mean_ceiling_ft`, `ceiling_cliff_index`,",
        "    `multi_airport_overlap_share`, `centroid_lat`, `centroid_lon`.",
        "",
        f"### `faa_airport_quarter.parquet` (`{faa['airport_quarter_rows']}` rows)",
        "- Aggregated `airport_faaid x fiscal_quarter` count panel with `total_sightings`,",
        "  `close_or_evasive_count`, `exceeds_400ft_count`, `approach_departure_count`,",
        "  `severe_or_exceed_count`, and LAANC static grid morphology covariates.",
        "",
        f"### `faa_hub_grids.gpkg` (`{faa['hub_polygon_rows']}` polygons, `EPSG:4326`)",
        '- `30"x30"` FAA UASFM terminal polygons for core hubs enriched with `ceiling_ft`,',
        "  `is_zero_ceiling`, `cell_cliff_max_ft`, and `cell_cliff_mean_ft`.",
        "",
        f"### `faa_gold_audit_240.csv` (`{faa['gold_rows']}` rows: 80 train / 80 val / 80 test)",
        "- Stratified real FAA sighting benchmark independently adjudicated across multi-section",
        "  `PRELIM INFO` + `MOR Alert` clauses, relative altitude offsets, flight levels,",
        "  implicit cockpit/wingtip proximity phrases, and routine negatives.",
        "",
        "---",
        "",
        "## 2. Layer 2 — KBTP (`TrajAir`) Dynamic 3D Route-Grid Panel",
        "",
        f"### `trajair_3d_panel.parquet` (`{tr['panel_rows']}` rows = "
        f"`{tr['active_cells']}` cells x `{tr['total_days']}`d x `{tr['windows_per_day']}`w)",
        "- **Coordinate frame**: `KBTP_ORIGIN = (40.7766N, -79.9508W, 380.4 m)`,",
        "  Runway `08/26` heading `79.0 deg`, candidate grid `13 x 9 x 3 = 351` voxels",
        "  (`0.8 km x 0.8 km`, bands `L1: 50-350 m`, `L2: 350-650 m`, `L3: 650-1200 m` AGL).",
        "- **Airborne gate**: Raw ADS-B states filtered strictly to `z_agl_m >= 50.0` AND",
        "  `speed_ms >= 15.0` (converting raw FlightBox ADS-B knots via `0.514444`) BEFORE",
        "  1 Hz track interpolation, cell occupancy, and conflict detection.",
        f"- **Chronological day split**: `train` (`{tr['train_days']}` days: "
        f"`{tr['train_date_range'][0]}..{tr['train_date_range'][1]}`), "
        f"`val` (`{tr['val_days']}` days: "
        f"`{tr['val_date_range'][0]}..{tr['val_date_range'][1]}`), "
        f"`test` (`{tr['test_days']}` days: "
        f"`{tr['test_date_range'][0]}..{tr['test_date_range'][1]}`).",
        "- **Causal `<= t` features** (`07:00-21:00 America/New_York`, 15-min windows `0..55`):",
        "  `flow_t`, `flow_lag1`, `flow_lag2`, `flow_lag3` (intra-day only), `aircraft_seconds_t`,",
        "  `mean_speed_ms_t`, `heading_dispersion_t`, `hazard_t`, `neighbor_inflow_t`,",
        "  `wind_along_ms_t`, `wind_cross_ms_t`, `abs_wind_cross_ms_t`, `wind_gust_ms_t`,",
        "  `visibility_sm_t`, `has_active_neighborhood`.",
        "- **Same-day `t+1` targets**: `y_flow`, `y_hazard`,",
        "  `has_valid_target = (window_idx < 55)` (`NaN` at `55` so day `d` never leaks `d+1`).",
        "",
        f"### `trajair_graph_edges.csv` (`{tr['edge_rows']}` directed edges)",
        "- 6-connected face-adjacent 3D corridor graph (`src_cell_id`, `dst_cell_id`,",
        "  `src_node_idx`, `dst_node_idx`, `edge_type`, `dist_km`,",
        "  `delta_ix`, `delta_iy`, `delta_iz`).",
        "",
        f"### `trajair_val_flight_paths.parquet` (`{tr['val_path_steps']}` steps) & "
        f"`trajair_test_flight_paths.parquet` (`{tr['test_path_steps']}` steps)",
        "- Observed airborne cell-traversal sequences (`flight_track_id`, `aircraft_id`, `date`,",
        "  `split`, `step_idx`, `entry_time_s`, `dwell_seconds`, `window_idx`, `cell_id`,",
        "  `ix`, `iy`, `iz`, `is_terminal_approach_cell`, `segment_dist_km`).",
        "",
        "---",
        "",
        "## 3. Layer 3 — Hengqin-Macao Cross-Border Transfer Grid",
        "",
        f"### `hengqin_macao_h3_grid.gpkg` (`{hq['grid_3d_rows']}` 3D cells = "
        f"`{hq['hex_2d_count']}` H3 Res-8 hexagons x `3` bands, `EPSG:32649`)",
        "- Altitude bands `0-60 m`, `60-120 m`, `120-300 m` with `VMMC` Runway `16/34` tiered",
        "  approach ceilings (`0 / 60 / 120 / 300 m`), Outer Harbour Heliport exclusion buffer,",
        "  OSM building count/height/roughness, and East (`VMMC`) vs West/Central corridor tags.",
        "",
        f"### `hengqin_macao_wind_hourly.parquet` (`{hq['wind_rows']}` hourly station records)",
        "- 2024-2025 Open-Meteo `10 m` & `100 m` wind speeds converted from `km/h` to `m/s`",
        "  (`wind_speed_10m_ms`, `wind_speed_100m_ms`, `wind_gusts_10m_ms`,",
        "  `vertical_wind_shear_ms`, `vmmc_crosswind_100m_ms`, `corridor_crosswind_100m_ms`,",
        "  `season_regime`).",
        "",
    ]
    return "\n".join(lines)


def _assert_chronological_splits_disjoint(
    faa_incidents_df: pd.DataFrame,
    trajair_panel_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify strict chronological ordering and zero date/quarter overlap across Train/Val/Test."""
    tr_train = sorted(trajair_panel_df.loc[trajair_panel_df["split"] == "train", "date"].unique())
    tr_val = sorted(trajair_panel_df.loc[trajair_panel_df["split"] == "val", "date"].unique())
    tr_test = sorted(trajair_panel_df.loc[trajair_panel_df["split"] == "test", "date"].unique())

    if not (tr_train and tr_val and tr_test):
        raise ValueError("TrajAir split produced an empty train, val, or test partition.")
    if not (
        set(tr_train).isdisjoint(tr_val)
        and set(tr_train).isdisjoint(tr_test)
        and set(tr_val).isdisjoint(tr_test)
    ):
        raise ValueError("TrajAir chronological split violation: overlapping dates across splits!")
    if not (max(tr_train) < min(tr_val) and max(tr_val) < min(tr_test)):
        raise ValueError("TrajAir chronological ordering violation: train < val < test broken!")

    faa_train_q = sorted(
        faa_incidents_df.loc[faa_incidents_df["split"] == "train", "fiscal_quarter"].unique(),
        key=quarter_sort_key,
    )
    faa_val_q = sorted(
        faa_incidents_df.loc[faa_incidents_df["split"] == "val", "fiscal_quarter"].unique(),
        key=quarter_sort_key,
    )
    faa_test_q = sorted(
        faa_incidents_df.loc[faa_incidents_df["split"] == "test", "fiscal_quarter"].unique(),
        key=quarter_sort_key,
    )
    if not (faa_train_q and faa_val_q and faa_test_q):
        raise ValueError("FAA split produced an empty train, val, or test partition.")
    if not (
        set(faa_train_q).isdisjoint(faa_val_q)
        and set(faa_train_q).isdisjoint(faa_test_q)
        and set(faa_val_q).isdisjoint(faa_test_q)
    ):
        raise ValueError("FAA chronological split violation: overlapping quarters across splits!")
    if not (
        quarter_sort_key(faa_train_q[-1]) < quarter_sort_key(faa_val_q[0])
        and quarter_sort_key(faa_val_q[-1]) < quarter_sort_key(faa_test_q[0])
    ):
        raise ValueError("FAA chronological ordering violation: train < val < test broken!")

    return {
        "trajair": {
            "train_dates": tr_train,
            "val_dates": tr_val,
            "test_dates": tr_test,
            "zero_day_overlap": True,
        },
        "faa": {
            "train_quarters": faa_train_q,
            "val_quarters": faa_val_q,
            "test_quarters": faa_test_q,
            "zero_quarter_overlap": True,
        },
    }


def freeze_all_panels(
    paths: ProjectPaths,
    *,
    spec: Grid3DSpec = GRID_3D_SPEC,
    trajair_split_counts: tuple[int, int, int] = TRAJAIR_SPLIT_COUNTS,
    min_train_traversals: int = 5,
    gold_per_split: int = 80,
    seed: int = RANDOM_SEED,
) -> Path:
    """Build all Layer 1-3 grids/panels, fit Train-only scalers, and lock `FREEZE_MANIFEST.json`."""
    paths.ensure_dirs()
    frozen_dir = paths.frozen_dir

    # 1. Layer 1: FAA UASFM + Sightings + 240-row Gold Set
    airports_df = pd.read_parquet(paths.raw_dir / "faa_uasfm_airports.parquet")
    hub_gdf = gpd.read_file(paths.raw_dir / "faa_uasfm_hub_grids.gpkg")
    sightings_df = pd.read_parquet(paths.interim_dir / "faa_sightings_normalized.parquet")

    faa_incidents_df, faa_aq_df, faa_hub_enriched_gdf, faa_gold_240_df = build_faa_panels(
        sightings_df,
        airports_df,
        hub_gdf,
        gold_per_split=gold_per_split,
        seed=seed,
    )

    # 2. Layer 2: KBTP TrajAir 3D Airborne Voxel Panel + Graph Edges + Val/Test Flight Paths
    trajair_panel_df, trajair_edges_df, trajair_paths_df = voxelize_trajair_111d(
        paths.raw_dir,
        spec=spec,
        split_counts=trajair_split_counts,
        min_train_traversals=min_train_traversals,
    )
    val_paths_df = (
        trajair_paths_df.loc[trajair_paths_df["split"] == "val"].copy().reset_index(drop=True)
    )
    test_paths_df = (
        trajair_paths_df.loc[trajair_paths_df["split"] == "test"].copy().reset_index(drop=True)
    )

    # 3. Layer 3: Hengqin-Macao H3 Res-8 x 3-band 3D Grid + Hourly Wind Panel
    hengqin_grid_gdf = build_hengqin_macao_h3_grid(paths.raw_dir)
    hengqin_wind_df = build_hengqin_macao_wind_hourly(paths.raw_dir)

    # 4. Assert zero split overlap before persisting
    split_audit = _assert_chronological_splits_disjoint(faa_incidents_df, trajair_panel_df)

    # 5. Fit Train-only feature scalers & Train-only static cell capacity caps (for P1/P2 in Task 5)
    traj_train = trajair_panel_df.loc[trajair_panel_df["split"] == "train"]
    faa_train = faa_incidents_df.loc[faa_incidents_df["split"] == "train"]

    # Static 90th-percentile active-window historical Train cell cap C_g^static (min floor 1.0)
    cell_static_caps: dict[str, dict[str, float]] = {}
    for cid, grp in traj_train.groupby("cell_id", sort=True):
        pos_flows = grp.loc[grp["flow_t"] > 0, "flow_t"].to_numpy(dtype=np.float64)
        q90_pos = float(np.quantile(pos_flows, 0.90)) if pos_flows.size > 0 else 1.0
        cell_static_caps[str(cid)] = {
            "q90_active_flow": max(1.0, q90_pos),
            "max_train_flow": float(grp["flow_t"].max()),
            "mean_train_flow": float(grp["flow_t"].mean()),
            "train_hazard_rate": float(grp["hazard_t"].mean()),
        }

    feature_manifest = {
        "schema_version": "1.0",
        "fitted_strictly_on_split": "train",
        "random_seed": int(seed),
        "trajair_continuous_features": list(TRAJAIR_CONTINUOUS_FEATURES),
        "trajair_target_columns": ["y_flow", "y_hazard"],
        "faa_morphology_features": list(FAA_MORPHOLOGY_FEATURES),
        "trajair_scalers": _fit_column_scaler_stats(traj_train, TRAJAIR_CONTINUOUS_FEATURES),
        "faa_scalers": _fit_column_scaler_stats(faa_train, FAA_MORPHOLOGY_FEATURES),
        "trajair_cell_train_caps": cell_static_caps,
    }

    # 6. Write all frozen artifacts using compact zstd compression for Parquet
    parquet_opts: dict[str, Any] = {"index": False, "compression": "zstd"}

    p_faa_inc = frozen_dir / "faa_incidents.parquet"
    p_faa_aq = frozen_dir / "faa_airport_quarter.parquet"
    p_faa_hub = frozen_dir / "faa_hub_grids.gpkg"
    p_faa_gold = frozen_dir / "faa_gold_audit_240.csv"
    p_tr_panel = frozen_dir / "trajair_3d_panel.parquet"
    p_tr_edges = frozen_dir / "trajair_graph_edges.csv"
    p_tr_val_paths = frozen_dir / "trajair_val_flight_paths.parquet"
    p_tr_test_paths = frozen_dir / "trajair_test_flight_paths.parquet"
    p_hq_grid = frozen_dir / "hengqin_macao_h3_grid.gpkg"
    p_hq_wind = frozen_dir / "hengqin_macao_wind_hourly.parquet"
    p_feat_man = frozen_dir / "feature_manifest.json"
    p_data_dict = frozen_dir / "data_dictionary.md"

    faa_incidents_df.to_parquet(p_faa_inc, **parquet_opts)
    faa_aq_df.to_parquet(p_faa_aq, **parquet_opts)
    if p_faa_hub.exists():
        p_faa_hub.unlink()
    faa_hub_enriched_gdf.to_file(p_faa_hub, driver="GPKG")
    faa_gold_240_df.to_csv(p_faa_gold, index=False)

    trajair_panel_df.to_parquet(p_tr_panel, **parquet_opts)
    trajair_edges_df.to_csv(p_tr_edges, index=False)
    val_paths_df.to_parquet(p_tr_val_paths, **parquet_opts)
    test_paths_df.to_parquet(p_tr_test_paths, **parquet_opts)

    if p_hq_grid.exists():
        p_hq_grid.unlink()
    hengqin_grid_gdf.to_file(p_hq_grid, driver="GPKG")
    hengqin_wind_df.to_parquet(p_hq_wind, **parquet_opts)

    p_feat_man.write_text(
        json.dumps(feature_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    tr_dates = split_audit["trajair"]
    n_windows = int(((spec.active_hours[1] - spec.active_hours[0]) * 60) // spec.window_minutes)
    summary_meta = {
        "faa": {
            "incident_rows": int(len(faa_incidents_df)),
            "matched_airport_incidents": int(faa_incidents_df["airport_faaid"].notna().sum()),
            "airport_quarter_rows": int(len(faa_aq_df)),
            "hub_polygon_rows": int(len(faa_hub_enriched_gdf)),
            "gold_rows": int(len(faa_gold_240_df)),
            "split_counts": {
                k: int(v) for k, v in faa_incidents_df["split"].value_counts().to_dict().items()
            },
        },
        "trajair": {
            "panel_rows": int(len(trajair_panel_df)),
            "candidate_cells": int(spec.total_candidate_cells),
            "active_cells": int(trajair_panel_df["cell_id"].nunique()),
            "total_days": int(trajair_panel_df["date"].nunique()),
            "windows_per_day": n_windows,
            "train_days": len(tr_dates["train_dates"]),
            "val_days": len(tr_dates["val_dates"]),
            "test_days": len(tr_dates["test_dates"]),
            "train_date_range": [tr_dates["train_dates"][0], tr_dates["train_dates"][-1]],
            "val_date_range": [tr_dates["val_dates"][0], tr_dates["val_dates"][-1]],
            "test_date_range": [tr_dates["test_dates"][0], tr_dates["test_dates"][-1]],
            "positive_flow_windows": int((trajair_panel_df["flow_t"] > 0).sum()),
            "positive_hazard_windows": int((trajair_panel_df["hazard_t"] > 0).sum()),
            "edge_rows": int(len(trajair_edges_df)),
            "val_path_steps": int(len(val_paths_df)),
            "test_path_steps": int(len(test_paths_df)),
        },
        "hengqin_macao": {
            "grid_3d_rows": int(len(hengqin_grid_gdf)),
            "hex_2d_count": int(hengqin_grid_gdf["h3_cell_id"].nunique()),
            "wind_rows": int(len(hengqin_wind_df)),
        },
    }
    p_data_dict.write_text(_build_data_dictionary_markdown(summary_meta), encoding="utf-8")

    # 7. Assemble cryptographic FREEZE_MANIFEST.json
    tracked_files: list[tuple[Path, int | None]] = [
        (p_faa_inc, len(faa_incidents_df)),
        (p_faa_aq, len(faa_aq_df)),
        (p_faa_hub, len(faa_hub_enriched_gdf)),
        (p_faa_gold, len(faa_gold_240_df)),
        (p_tr_panel, len(trajair_panel_df)),
        (p_tr_edges, len(trajair_edges_df)),
        (p_tr_val_paths, len(val_paths_df)),
        (p_tr_test_paths, len(test_paths_df)),
        (p_hq_grid, len(hengqin_grid_gdf)),
        (p_hq_wind, len(hengqin_wind_df)),
        (p_feat_man, None),
        (p_data_dict, None),
    ]

    artifacts_manifest: dict[str, dict[str, Any]] = {}
    for fpath, row_cnt in tracked_files:
        entry: dict[str, Any] = {
            "relative_path": f"data/frozen/{fpath.name}",
            "size_bytes": int(fpath.stat().st_size),
            "sha256": sha256_file(fpath),
        }
        if row_cnt is not None:
            entry["row_count"] = int(row_cnt)
        artifacts_manifest[fpath.name] = entry

    manifest_payload = {
        "schema_version": "1.0",
        "frozen_at_utc": utc_now_iso(),
        "random_seed": int(seed),
        "summary": summary_meta,
        "splits": split_audit,
        "artifacts": artifacts_manifest,
    }
    manifest_path = frozen_dir / FREEZE_MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    verify_freeze_manifest(frozen_dir)
    return manifest_path


def verify_freeze_manifest(frozen_dir: Path) -> dict[str, Any]:
    """Verify every frozen file's existence, byte size, SHA-256 digest & split disjointness."""
    fdir = Path(frozen_dir)
    manifest_path = fdir / FREEZE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing freeze manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"Invalid or empty 'artifacts' table in {manifest_path}")

    # Verify chronological split metadata invariants
    splits = manifest.get("splits", {})
    tr_sp = splits.get("trajair", {})
    t_tr = set(tr_sp.get("train_dates", []))
    t_va = set(tr_sp.get("val_dates", []))
    t_te = set(tr_sp.get("test_dates", []))
    if not (t_tr and t_va and t_te):
        raise ValueError("FREEZE_MANIFEST.json missing non-empty TrajAir split date lists.")
    if not (t_tr.isdisjoint(t_va) and t_tr.isdisjoint(t_te) and t_va.isdisjoint(t_te)):
        raise ValueError("FREEZE_MANIFEST.json contains overlapping TrajAir dates across splits.")
    if not (max(t_tr) < min(t_va) and max(t_va) < min(t_te)):
        raise ValueError("FREEZE_MANIFEST.json violates chronological train < val < test ordering.")

    total_bytes = 0
    checked_files: list[str] = []
    for fname, meta in sorted(artifacts.items()):
        fpath = fdir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Frozen artifact missing on disk: {fpath}")
        actual_size = int(fpath.stat().st_size)
        expected_size = int(meta["size_bytes"])
        if actual_size != expected_size:
            raise ValueError(
                f"Frozen file size mismatch for {fname}: expected {expected_size} bytes, "
                f"found {actual_size} bytes."
            )
        actual_sha = sha256_file(fpath)
        expected_sha = str(meta["sha256"]).lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for frozen artifact {fname}: expected {expected_sha}, "
                f"computed {actual_sha}."
            )
        total_bytes += actual_size
        checked_files.append(fname)

    return {
        "verified": True,
        "frozen_dir": str(fdir),
        "artifact_count": len(checked_files),
        "total_size_bytes": total_bytes,
        "checked_files": checked_files,
    }
