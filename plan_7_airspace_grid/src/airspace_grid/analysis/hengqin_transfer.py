"""Parametric Two-Tier Governance & Monsoon Capacity Stress-Test for Hengqin-Macao (Layer 3)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from airspace_grid.config import ProjectPaths, utc_now_iso
from airspace_grid.grid.freeze import verify_freeze_manifest

# Explicit disclosure required by 00_review_report.md Issue C5 (coarse synoptic reanalysis scale)
ISSUE_C5_SYNOPTIC_WIND_CAVEAT: str = (
    "Methodological boundary (00_review_report.md Issue C5): Open-Meteo Archive 2024-2025 "
    "10 m and 100 m hourly winds represent regional synoptic reanalysis (~9-25 km ERA5-Land/IFS "
    "grid) rather than sub-kilometer urban street-canyon anemometer observations, and commercial "
    "multi-UAS flight logs in Hengqin-Macao are non-public. Layer 3 results therefore represent "
    "a parametric two-tier governance and monsoon capacity stress-test combining real VMMC Runway "
    "16/34 and Outer Harbour Heliport protection surfaces, OSM building morphology, synoptic "
    "monsoon/typhoon wind percentiles (p50/p90/p99), and KBTP-calibrated H1b wind sensitivities."
)

# Reference cruise speeds (m/s) for dimensionless Wind-to-Airspeed scale transfer (Design Sec. 4.3)
REF_GA_AIRSPEED_MS: float = 42.0
REF_UAS_CRUISE_SPEED_MS: float = 18.0
WIND_TO_AIRSPEED_SCALE_RATIO: float = REF_GA_AIRSPEED_MS / REF_UAS_CRUISE_SPEED_MS

PRIMARY_STRESS_REGIMES: tuple[tuple[str, str], ...] = (
    ("WINTER_NE_MONSOON", "winter"),
    ("SUMMER_TYPHOON_GUST", "summer"),
)
STRESS_PERCENTILES: tuple[tuple[str, float], ...] = (
    ("p50", 0.50),
    ("p90", 0.90),
    ("p99", 0.99),
)


def compute_vmmc_tiered_ceiling_m(runway_dist_m: ArrayLike) -> np.ndarray:
    """Compute ICAO Annex 14 / LAANC-style monotone tiered VMMC ceiling (`0 / 60 / 120 / 300 m`)."""
    d_arr = np.asarray(runway_dist_m, dtype=np.float64)
    if np.any(d_arr < 0.0):
        raise ValueError("runway_dist_m must be non-negative.")
    out = np.full(d_arr.shape, 300.0, dtype=np.float64)
    out = np.where(d_arr <= 2850.0, 120.0, out)
    out = np.where(d_arr <= 1550.0, 60.0, out)
    out = np.where(d_arr <= 650.0, 0.0, out)
    return out


def _extract_h1b_calibrated_sensitivities(
    econometric_params: Mapping[str, Any],
) -> dict[str, float]:
    """Extract calibrated H1b crosswind, gust-excess, and vertical-band log-rate parameters."""
    primary = econometric_params.get("primary_models", {})

    def _find_coef(model_key: str, term_name: str, default_val: float) -> float:
        coeffs = primary.get(model_key, {}).get("coefficients", [])
        for entry in coeffs:
            if isinstance(entry, Mapping) and str(entry.get("term")) == term_name:
                val = entry.get("coef")
                if val is not None and math.isfinite(float(val)):
                    return float(val)
        return default_val

    beta_cross_flow = _find_coef("full_cell_fe_poisson_y_flow", "abs_wind_cross_ms_t", -0.02244)
    beta_gust_flow = _find_coef("full_cell_fe_poisson_y_flow", "wind_gust_excess_ms_t", -0.19544)
    beta_upper_haz = _find_coef(
        "pooled_vertical_band_poisson_y_hazard", "band_upper_ge_350m", -3.15673
    )
    beta_flow_haz = _find_coef("pooled_vertical_band_poisson_y_hazard", "flow_t", 0.46627)

    return {
        "beta_cross_flow": beta_cross_flow,
        "beta_gust_flow": beta_gust_flow,
        "abs_beta_cross_scaled_uas": abs(beta_cross_flow) * WIND_TO_AIRSPEED_SCALE_RATIO,
        "abs_beta_gust_scaled_uas": min(
            0.16, abs(beta_gust_flow) * 0.45 * WIND_TO_AIRSPEED_SCALE_RATIO
        ),
        "beta_upper_band_hazard": beta_upper_haz,
        "upper_band_hazard_irr": math.exp(max(-5.0, min(0.0, beta_upper_haz))),
        "beta_flow_hazard": max(0.05, abs(beta_flow_haz)),
        "wind_to_airspeed_ratio": WIND_TO_AIRSPEED_SCALE_RATIO,
    }


def _compute_station_regime_percentiles(
    wind_df: pd.DataFrame,
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Compute `(station_id, season_regime, pct_label)` wind/gust/shear percentiles (`m/s`)."""
    df = wind_df.copy()
    if "gust_excess_10m_ms" not in df.columns:
        df["gust_excess_10m_ms"] = np.maximum(
            0.0,
            df["wind_gusts_10m_ms"].to_numpy(dtype=np.float64)
            - df["wind_speed_10m_ms"].to_numpy(dtype=np.float64),
        )

    stations = sorted(df["station_id"].astype(str).unique().tolist())
    stats_map: dict[tuple[str, str, str], dict[str, float]] = {}

    for st_id in stations:
        st_df = df.loc[df["station_id"].astype(str) == st_id]
        for regime_name, _ in PRIMARY_STRESS_REGIMES:
            reg_df = st_df.loc[st_df["season_regime"].astype(str) == regime_name]
            if reg_df.empty:
                reg_df = st_df
            for pct_label, q_val in STRESS_PERCENTILES:
                stats_map[(st_id, regime_name, pct_label)] = {
                    "wind_speed_10m_ms": float(np.quantile(reg_df["wind_speed_10m_ms"], q_val)),
                    "wind_speed_100m_ms": float(np.quantile(reg_df["wind_speed_100m_ms"], q_val)),
                    "wind_gusts_10m_ms": float(np.quantile(reg_df["wind_gusts_10m_ms"], q_val)),
                    "gust_excess_10m_ms": float(np.quantile(reg_df["gust_excess_10m_ms"], q_val)),
                    "vertical_wind_shear_ms": float(
                        np.quantile(reg_df["vertical_wind_shear_ms"], q_val)
                    ),
                    "vmmc_crosswind_100m_ms": float(
                        np.quantile(reg_df["vmmc_crosswind_100m_ms"], q_val)
                    ),
                    "corridor_crosswind_100m_ms": float(
                        np.quantile(reg_df["corridor_crosswind_100m_ms"], q_val)
                    ),
                    "abs_corridor_along_100m_ms": float(
                        np.quantile(np.abs(reg_df["corridor_along_100m_ms"]), q_val)
                    ),
                }
    return stats_map


def _station_weights_for_cells(
    gdf: gpd.GeoDataFrame,
    wind_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Compute inverse-distance weights from H3 centroids to synoptic reference points."""
    stations_meta = (
        wind_df[["station_id", "station_lat", "station_lon"]]
        .drop_duplicates("station_id")
        .sort_values("station_id")
    )
    if len(stations_meta) == 1:
        only_id = str(stations_meta["station_id"].iloc[0])
        return {only_id: np.ones(len(gdf), dtype=np.float64)}

    clats = gdf["centroid_lat"].to_numpy(dtype=np.float64)
    clons = gdf["centroid_lon"].to_numpy(dtype=np.float64)
    inv_dists: dict[str, np.ndarray] = {}
    total_w = np.zeros(len(gdf), dtype=np.float64)
    for row in stations_meta.itertuples(index=False):
        d_deg = np.hypot(clats - float(row.station_lat), clons - float(row.station_lon))
        w = 1.0 / np.maximum(d_deg, 1e-4)
        inv_dists[str(row.station_id)] = w
        total_w += w
    return {st_id: w / total_w for st_id, w in inv_dists.items()}


def run_hengqin_macao_transfer(
    h3_grid: gpd.GeoDataFrame,
    wind_df: pd.DataFrame,
    econometric_params: Mapping[str, Any],
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Compute seasonal two-tier capacity & conflict-stress maps across Hengqin-Macao H3 cells."""
    if h3_grid.empty:
        raise ValueError("h3_grid cannot be empty.")
    if wind_df.empty:
        raise ValueError("wind_df cannot be empty.")

    gdf = (
        h3_grid.copy()
        .sort_values(["h3_cell_id", "band_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Re-verify Tier-1 VMMC ceiling monotonicity & authorization safety invariant
    expected_vmmc_ceil = compute_vmmc_tiered_ceiling_m(gdf["vmmc_runway_dist_m"].to_numpy())
    gdf["vmmc_ceiling_m"] = np.minimum(
        gdf["vmmc_ceiling_m"].to_numpy(dtype=np.float64), expected_vmmc_ceil
    )
    gdf["static_ceiling_m"] = np.minimum(
        gdf["static_ceiling_m"].to_numpy(dtype=np.float64), gdf["vmmc_ceiling_m"].to_numpy()
    )
    clears_ceiling = gdf["static_ceiling_m"].to_numpy(dtype=np.float64) >= gdf["z_high_m"].to_numpy(
        dtype=np.float64
    )
    clears_obstacles = (gdf["max_building_height_m"].to_numpy(dtype=np.float64) + 15.0) < gdf[
        "z_high_m"
    ].to_numpy(dtype=np.float64)
    not_heli_excl = ~gdf["in_heliport_exclusion"].to_numpy(dtype=bool)
    tier1_auth = clears_ceiling & clears_obstacles & not_heli_excl
    gdf["is_tier1_authorized"] = tier1_auth

    sens = _extract_h1b_calibrated_sensitivities(econometric_params)
    st_pct = _compute_station_regime_percentiles(wind_df)
    st_weights = _station_weights_for_cells(gdf, wind_df)

    # Nominal calm-weather 15-min slot capacity per authorized 3D cell-band (scaled to ~0.74 km2 H3)
    area_scale = gdf["cell_area_km2"].to_numpy(dtype=np.float64) / 0.64
    b_idx_arr = gdf["band_idx"].to_numpy(dtype=np.int64)
    bldg_share = np.clip(gdf["building_footprint_share"].to_numpy(dtype=np.float64), 0.0, 0.85)
    roughness = np.maximum(0.0, gdf["roughness_index"].to_numpy(dtype=np.float64))
    cliff_m = np.maximum(0.0, gdf["static_ceiling_cliff_m"].to_numpy(dtype=np.float64))
    is_east_zone = (
        gdf["governance_zone"]
        .astype(str)
        .isin(["EAST_VMMC_CONTROL", "HELIPORT_EXCLUSION"])
        .to_numpy(dtype=bool)
    )

    canopy_factor = np.where(
        b_idx_arr == 0,
        1.0 - 0.65 * bldg_share,
        np.where(b_idx_arr == 1, 1.0 - 0.20 * bldg_share, 1.0),
    )
    nominal_clear_cap = np.where(tier1_auth, 12.0 * area_scale * canopy_factor, 0.0)
    gdf["nominal_clear_cap"] = np.round(nominal_clear_cap, 4)

    # Vertical wind & wake multipliers across B1 (0-60 m), B2 (60-120 m), B3 (120-300 m)
    band_wind_scale = np.where(b_idx_arr == 0, 0.82, np.where(b_idx_arr == 1, 1.00, 1.12))
    band_wake_turb = np.where(b_idx_arr == 0, 0.22, np.where(b_idx_arr == 1, 0.11, 0.04))

    for regime_name, reg_short in PRIMARY_STRESS_REGIMES:
        for pct_label, _ in STRESS_PERCENTILES:
            xw_vmmc = np.zeros(len(gdf), dtype=np.float64)
            xw_corr = np.zeros(len(gdf), dtype=np.float64)
            gust10 = np.zeros(len(gdf), dtype=np.float64)
            gust_ex = np.zeros(len(gdf), dtype=np.float64)
            v_shear = np.zeros(len(gdf), dtype=np.float64)

            for st_id, w_vec in st_weights.items():
                s_vals = st_pct[(st_id, regime_name, pct_label)]
                xw_vmmc += w_vec * s_vals["vmmc_crosswind_100m_ms"]
                xw_corr += w_vec * s_vals["corridor_crosswind_100m_ms"]
                gust10 += w_vec * s_vals["wind_gusts_10m_ms"]
                gust_ex += w_vec * s_vals["gust_excess_10m_ms"]
                v_shear += w_vec * s_vals["vertical_wind_shear_ms"]

            eff_crosswind = np.where(is_east_zone, xw_vmmc, xw_corr) * band_wind_scale
            # Smooth gust operational envelope curtailing small-UAS slots above ~16.5 m/s gusts
            gust_envelope = 1.0 / (1.0 + np.exp(0.90 * (gust10 - 16.5)))
            log_decay = (
                -sens["abs_beta_cross_scaled_uas"] * eff_crosswind
                - sens["abs_beta_gust_scaled_uas"] * gust_ex
                - band_wake_turb * roughness * v_shear
            )
            retention = np.where(
                tier1_auth, np.clip(np.exp(log_decay) * gust_envelope, 0.02, 1.0), 0.0
            )
            dyn_cap = nominal_clear_cap * retention

            # Cell-band conflict stress index (0..100 scale): captures wind drift, gust shear,
            # H3 1-ring LAANC ceiling cliffs, and altitude-band compression
            band_factor = np.where(
                b_idx_arr == 2,
                0.35 + 0.65 * sens["upper_band_hazard_irr"],
                np.where(b_idx_arr == 1, 0.72, 1.00),
            )
            raw_stress = (
                18.0
                * band_factor
                * np.exp(
                    0.075 * eff_crosswind
                    + 0.095 * gust_ex
                    + 0.30 * (cliff_m / 180.0)
                    + 0.15 * roughness
                )
            )
            stress_idx = np.clip(raw_stress, 0.0, 100.0)

            tag = f"{reg_short}_{pct_label}"
            gdf[f"crosswind_ms_{tag}"] = np.round(eff_crosswind, 4)
            gdf[f"gust_ms_{tag}"] = np.round(gust10, 4)
            gdf[f"gust_excess_ms_{tag}"] = np.round(gust_ex, 4)
            gdf[f"vertical_shear_ms_{tag}"] = np.round(v_shear, 4)
            gdf[f"cap_retention_{tag}"] = np.round(retention, 4)
            gdf[f"dynamic_cap_{tag}"] = np.round(dyn_cap, 4)
            gdf[f"conflict_stress_{tag}"] = np.round(stress_idx, 4)

    # Assign column-level two-tier governance mode across the 224 H3 hexagons
    b2_auth_map = (
        gdf.loc[gdf["band_idx"] == 1].set_index("h3_cell_id")["is_tier1_authorized"].to_dict()
    )
    b3_auth_map = (
        gdf.loc[gdf["band_idx"] == 2].set_index("h3_cell_id")["is_tier1_authorized"].to_dict()
    )
    rec_modes: list[str] = []
    for row in gdf.itertuples(index=False):
        hid = str(row.h3_cell_id)
        z_name = str(row.governance_zone)
        b2_ok = bool(b2_auth_map.get(hid, False))
        b3_ok = bool(b3_auth_map.get(hid, False))
        if z_name == "HELIPORT_EXCLUSION" or float(row.static_ceiling_m) <= 0.0:
            rec_modes.append("TIER1_ZERO_CEILING_EXCLUSION")
        elif z_name == "EAST_VMMC_CONTROL" and not b3_ok:
            rec_modes.append("TIER1_VMMC_APPROACH_STATIC_CAP")
        elif bool(row.in_cross_border_corridor) and b2_ok and b3_ok:
            rec_modes.append("TIER2_BIDIRECTIONAL_SPLIT_60_120_AND_120_240M")
        elif b2_ok and b3_ok:
            rec_modes.append("TIER2_DUAL_LAYER_FLEX_60_240M")
        elif b2_ok or b3_ok:
            rec_modes.append("TIER2_SINGLE_AUTHORIZED_BAND")
        else:
            rec_modes.append("OBSTACLE_OR_CEILING_RESTRICTED")
    gdf["recommended_corridor_mode"] = rec_modes

    # Build governance_zone x season_regime x wind_percentile corridor comparison table:
    # Static single-layer routing (60-120 m B2 shared two-way) vs
    # Dynamic wind-adaptive bi-directional vertical layer splitting (60-120 m vs 120-240 m)
    b1_df = gdf.loc[gdf["band_idx"] == 0].set_index("h3_cell_id")
    b2_df = gdf.loc[gdf["band_idx"] == 1].set_index("h3_cell_id")
    b3_df = gdf.loc[gdf["band_idx"] == 2].set_index("h3_cell_id")

    summary_rows: list[dict[str, Any]] = []
    zone_order = [
        z
        for z in (
            "WEST_CENTRAL_CROSS_BORDER_CORRIDOR",
            "EAST_VMMC_CONTROL",
            "WEST_HENGQIN_MACAO_GENERAL",
            "HELIPORT_EXCLUSION",
        )
        if z in set(b2_df["governance_zone"].astype(str).unique())
    ]
    for extra_z in sorted(set(b2_df["governance_zone"].astype(str).unique()) - set(zone_order)):
        zone_order.append(extra_z)

    ref_demand_2way = 10.0
    for z_name in zone_order:
        h_ids = b2_df.index[b2_df["governance_zone"].astype(str) == z_name].tolist()
        if not h_ids:
            continue
        b1_z = b1_df.loc[h_ids]
        b2_z = b2_df.loc[h_ids]
        b3_z = b3_df.loc[h_ids]

        n_hex = len(h_ids)
        n_b1_ok = int(b1_z["is_tier1_authorized"].sum())
        n_b2_ok = int(b2_z["is_tier1_authorized"].sum())
        n_b3_ok = int(b3_z["is_tier1_authorized"].sum())
        split_ok_mask = b2_z["is_tier1_authorized"].to_numpy(dtype=bool) & b3_z[
            "is_tier1_authorized"
        ].to_numpy(dtype=bool)
        n_split_ok = int(np.sum(split_ok_mask))
        cliff_z = b2_z["static_ceiling_cliff_m"].to_numpy(dtype=np.float64)

        for regime_name, reg_short in PRIMARY_STRESS_REGIMES:
            for pct_label, _ in STRESS_PERCENTILES:
                tag = f"{reg_short}_{pct_label}"
                c_b2 = b2_z[f"dynamic_cap_{tag}"].to_numpy(dtype=np.float64)
                c_b3 = b3_z[f"dynamic_cap_{tag}"].to_numpy(dtype=np.float64)
                xw_z = b2_z[f"crosswind_ms_{tag}"].to_numpy(dtype=np.float64)
                gust_z = b2_z[f"gust_ms_{tag}"].to_numpy(dtype=np.float64)
                gex_z = b2_z[f"gust_excess_ms_{tag}"].to_numpy(dtype=np.float64)
                shr_z = b2_z[f"vertical_shear_ms_{tag}"].to_numpy(dtype=np.float64)

                # Static Single-Layer (60-120 m B2 shared bi-directional): opposing streams share B2
                # (0.82 opposing-stream separation factor; 0 where B2 is Tier-1 unauthorized)
                cap_static_single = 0.82 * c_b2

                # Dynamic Wind-Adaptive Bi-Directional Vertical Split (60-120 m vs 120-240 m):
                # Segregates Eastbound & Westbound streams across B2 (60-120 m) and the 120-240 m
                # sub-band of B3 whenever Tier-1 authorizes both bands (single-band fallback)
                cap_dyn_split = np.where(split_ok_mask, c_b2 + 0.78 * c_b3, cap_static_single)

                # Conflict stress index comparison on active hexagons
                active_b2 = b2_z["is_tier1_authorized"].to_numpy(dtype=bool)
                if np.any(active_b2):
                    load_single = ref_demand_2way / np.maximum(cap_static_single[active_b2], 1.2)
                    stress_single_vec = np.clip(
                        16.0
                        * np.exp(
                            0.38 * sens["beta_flow_hazard"] * np.minimum(load_single, 4.5)
                            + 0.06 * xw_z[active_b2]
                            + 0.25 * (cliff_z[active_b2] / 180.0)
                        ),
                        0.0,
                        100.0,
                    )
                    split_sub = split_ok_mask[active_b2]
                    # Vertically segregated directional streams halve per-layer traffic & suppress
                    # opposing-direction co-occupancy via H1b upper-band separation factor
                    load_split = (0.5 * ref_demand_2way) / np.maximum(
                        0.5 * cap_dyn_split[active_b2], 1.2
                    )
                    vert_sep_factor = np.where(
                        split_sub, 0.48 + 0.52 * sens["upper_band_hazard_irr"], 0.92
                    )
                    stress_split_vec = np.clip(
                        16.0
                        * vert_sep_factor
                        * np.exp(
                            0.24 * sens["beta_flow_hazard"] * np.minimum(load_split, 4.5)
                            + 0.05 * xw_z[active_b2]
                            + 0.20 * (cliff_z[active_b2] / 180.0)
                        ),
                        0.0,
                        100.0,
                    )
                    mean_stress_single = float(np.mean(stress_single_vec))
                    mean_stress_split = float(np.mean(stress_split_vec))
                    stress_red_pct = (
                        100.0
                        * (mean_stress_single - mean_stress_split)
                        / max(mean_stress_single, 1e-6)
                    )
                else:
                    mean_stress_single = 0.0
                    mean_stress_split = 0.0
                    stress_red_pct = 0.0

                mean_cap_single = float(np.mean(cap_static_single))
                mean_cap_split = float(np.mean(cap_dyn_split))
                cap_gain_pct = (
                    100.0 * (mean_cap_split - mean_cap_single) / max(mean_cap_single, 1e-6)
                    if mean_cap_single > 0.0
                    else 0.0
                )
                pct_curtailed = float(100.0 * np.mean(gust_z >= 15.0))

                summary_rows.append(
                    {
                        "governance_zone": z_name,
                        "season_regime": regime_name,
                        "wind_percentile": pct_label,
                        "n_hexagons": n_hex,
                        "n_authorized_b1_0_60m": n_b1_ok,
                        "n_authorized_b2_60_120m": n_b2_ok,
                        "n_authorized_b3_120_300m": n_b3_ok,
                        "n_vertical_split_hexagons": n_split_ok,
                        "mean_crosswind_ms": round(float(np.mean(xw_z)), 4),
                        "mean_gust_ms": round(float(np.mean(gust_z)), 4),
                        "mean_gust_excess_ms": round(float(np.mean(gex_z)), 4),
                        "mean_vertical_shear_ms": round(float(np.mean(shr_z)), 4),
                        "static_single_layer_cap": round(mean_cap_single, 4),
                        "dynamic_split_corridor_cap": round(mean_cap_split, 4),
                        "total_static_single_layer_slots_15m": round(
                            float(np.sum(cap_static_single)), 2
                        ),
                        "total_dynamic_split_slots_15m": round(float(np.sum(cap_dyn_split)), 2),
                        "capacity_gain_pct": round(cap_gain_pct, 4),
                        "static_single_layer_conflict_stress": round(mean_stress_single, 4),
                        "dynamic_split_conflict_stress": round(mean_stress_split, 4),
                        "conflict_stress_reduction_pct": round(stress_red_pct, 4),
                        "pct_hexagons_gust_curtailed": round(pct_curtailed, 4),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.attrs["synoptic_wind_caveat"] = ISSUE_C5_SYNOPTIC_WIND_CAVEAT
    summary_df.attrs["calibrated_sensitivities"] = sens
    gdf.attrs["synoptic_wind_caveat"] = ISSUE_C5_SYNOPTIC_WIND_CAVEAT
    return gdf, summary_df


def run_hengqin_transfer_analysis(paths: ProjectPaths) -> dict[str, Any]:
    """Execute full Section 3.4 Hengqin-Macao transfer stress-test and persist metrics/tables."""
    paths.ensure_dirs()
    verify_freeze_manifest(paths.frozen_dir)

    h3_grid = gpd.read_file(paths.frozen_dir / "hengqin_macao_h3_grid.gpkg")
    wind_df = pd.read_parquet(paths.frozen_dir / "hengqin_macao_wind_hourly.parquet")

    h1b_path = paths.metrics_dir / "h1b_econometrics.json"
    if not h1b_path.is_file():
        raise FileNotFoundError(
            f"Missing calibrated H1b econometrics metrics file required for transfer: {h1b_path}"
        )
    econometric_params = json.loads(h1b_path.read_text(encoding="utf-8"))

    cell_stress_gdf, summary_df = run_hengqin_macao_transfer(h3_grid, wind_df, econometric_params)

    summary_csv_path = paths.tables_dir / "hengqin_corridor_summary.csv"
    cell_parquet_path = paths.tables_dir / "hengqin_cell_stress.parquet"
    metrics_json_path = paths.metrics_dir / "hengqin_transfer_metrics.json"

    summary_df.to_csv(summary_csv_path, index=False)
    cell_stress_gdf.to_parquet(cell_parquet_path, index=False, compression="zstd")

    hex_2d = cell_stress_gdf.drop_duplicates("h3_cell_id").sort_values(
        "vmmc_runway_dist_m", kind="mergesort"
    )
    vmmc_monotone = bool(
        np.all(np.diff(hex_2d["vmmc_ceiling_m"].to_numpy(dtype=np.float64)) >= 0.0)
    )

    corridor_sub = summary_df.loc[
        summary_df["governance_zone"] == "WEST_CENTRAL_CROSS_BORDER_CORRIDOR"
    ]
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "section": "3.4_hengqin_macao_transfer",
        "generated_at_utc": utc_now_iso(),
        "synoptic_wind_caveat": ISSUE_C5_SYNOPTIC_WIND_CAVEAT,
        "grid_summary": {
            "total_3d_cells": int(len(cell_stress_gdf)),
            "total_h3_hexagons": int(cell_stress_gdf["h3_cell_id"].nunique()),
            "crs": str(cell_stress_gdf.crs),
            "vmmc_ceiling_monotone_with_runway_dist": vmmc_monotone,
            "tier1_authorized_3d_cells": int(cell_stress_gdf["is_tier1_authorized"].sum()),
            "governance_zone_hexagon_counts": {
                str(k): int(v)
                for k, v in hex_2d["governance_zone"].value_counts().sort_index().to_dict().items()
            },
            "recommended_mode_hexagon_counts": {
                str(k): int(v)
                for k, v in hex_2d["recommended_corridor_mode"]
                .value_counts()
                .sort_index()
                .to_dict()
                .items()
            },
        },
        "calibrated_transfer_parameters": summary_df.attrs.get("calibrated_sensitivities", {}),
        "cross_border_corridor_stress_test": corridor_sub.to_dict(orient="records"),
        "all_zones_stress_test": summary_df.to_dict(orient="records"),
        "artifacts": {
            "corridor_summary_csv": "outputs/tables/hengqin_corridor_summary.csv",
            "cell_stress_parquet": "outputs/tables/hengqin_cell_stress.parquet",
        },
    }
    metrics_json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return payload


__all__ = [
    "ISSUE_C5_SYNOPTIC_WIND_CAVEAT",
    "REF_GA_AIRSPEED_MS",
    "REF_UAS_CRUISE_SPEED_MS",
    "WIND_TO_AIRSPEED_SCALE_RATIO",
    "compute_vmmc_tiered_ceiling_m",
    "run_hengqin_macao_transfer",
    "run_hengqin_transfer_analysis",
]
