"""Task 3 offline unit tests: KBTP 3D airborne voxelizer, Hengqin-Macao H3 grid & SHA-256 freeze."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from datetime import timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from airspace_grid.config import (
    GRID_3D_SPEC,
    KBTP_ORIGIN,
    ProjectPaths,
)


def _write_synthetic_kbtp_archives(raw_dir: Path) -> None:
    """Build a deterministic 6-day synthetic KBTP ADS-B + ASOS weather archive for tests."""
    lat0, lon0, _ = KBTP_ORIGIN
    # Days sorted chronologically across 2020->2021 boundary:
    # Days 0..3 -> train, Day 4 -> val, Day 5 -> test (when split=(4, 1, 1))
    day_tags = [
        ("09-12-20", "09/12/2020", "2020-09-12"),
        ("09-13-20", "09/13/2020", "2020-09-13"),
        ("10-05-20", "10/05/2020", "2020-10-05"),
        ("12-01-20", "12/01/2020", "2020-12-01"),
        ("01-15-21", "01/15/2021", "2021-01-15"),
        ("03-20-21", "03/20/2021", "2021-03-20"),
    ]

    weather_rows = ["station,valid,drct,sknt,gust,vsby"]
    days_zip = raw_dir / "111_days.zip"
    with zipfile.ZipFile(days_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for d_idx, (tag, mdy, iso_d) in enumerate(day_tags):
            # ASOS weather in UTC: 14:00Z has 10 kt @ 169 deg (+90 deg crosswind to 79 deg)
            # Future 14:20Z weather has 40 kt @ 79 deg (must NOT leak backward into 14:00-14:15Z)
            weather_rows.append(f"BTP,{iso_d} 11:00,79,8,M,10.0")
            weather_rows.append(f"BTP,{iso_d} 14:00,169,10,16,9.0")
            weather_rows.append(f"BTP,{iso_d} 14:20,79,40,55,4.0")

            csv_lines = ["ID,Time,Date,Altitude,Speed,Heading,Lat,Lon"]
            if d_idx == 0:
                # Window covering 14:05 UTC (10:05 America/New_York -> window_idx = 12):
                # 1) Airborne aircraft 1001 at 1,800 ft (~168 m AGL >= 50 m), Speed 60 kt
                for s in range(0, 6):
                    lat_pt = lat0 + s * 0.00006
                    lon_pt = lon0 + s * 0.00030
                    csv_lines.append(
                        f"1001,14:05:0{s}.000,{mdy},1800,60,79,{lat_pt:.6f},{lon_pt:.6f}"
                    )
                # 2) Ground rollout aircraft 1002 underneath at 1,260 ft (~3.6 m AGL < 50 m)
                for s in range(0, 6):
                    lat_pt = lat0 + s * 0.00006
                    lon_pt = lon0 + s * 0.00030
                    csv_lines.append(
                        f"1002,14:05:0{s}.000,{mdy},1260,55,79,{lat_pt:.6f},{lon_pt:.6f}"
                    )
                # 3) Slow ramp transponder 1003 at 1,800 ft but Speed 8 kt (~4.1 m/s < 15 m/s)
                for s in range(0, 6):
                    csv_lines.append(f"1003,14:05:0{s}.000,{mdy},1800,8,79,{lat0:.6f},{lon0:.6f}")

                # Next 15-min window 14:20 UTC (10:20 America/New_York -> window_idx = 13):
                # Two airborne aircraft 2001 & 2002 co-occupying origin voxel in same 60s sub-slot
                for s in range(0, 6):
                    lat_pt = lat0 + 0.00005 + s * 0.00006
                    lon_a = lon0 + s * 0.00030
                    lon_b = lon0 + 0.00020 + s * 0.00030
                    csv_lines.append(
                        f"2001,14:20:1{s}.000,{mdy},1800,62,79,{lat_pt:.6f},{lon_a:.6f}"
                    )
                    csv_lines.append(
                        f"2002,14:20:1{s}.000,{mdy},1850,58,259,{lat_pt:.6f},{lon_b:.6f}"
                    )
            else:
                # Populate airborne traversals across origin (ix=6, iy=4) & neighbor (ix=7, iy=4),
                # plus first window 07:05 EDT/EST so we verify zero cross-day target/lag leakage!
                first_utc_hr = (
                    11 if iso_d.startswith("2020-09") or iso_d.startswith("2020-10") else 12
                )
                for s in range(0, 6):
                    lat_pt = lat0 + s * 0.00040
                    lon_pt = lon0 + s * 0.00250
                    t_early = f"{first_utc_hr:02d}:05:0{s}.000"
                    csv_lines.append(
                        f"{3000 + d_idx},{t_early},{mdy},1820,65,79,{lat_pt:.6f},{lon_pt:.6f}"
                    )
                    csv_lines.append(
                        f"{4000 + d_idx},14:05:0{s}.000,{mdy},1820,64,79,{lat_pt:.6f},{lon_pt:.6f}"
                    )

            zf.writestr(f"111_days/raw_data/{tag}_adsb/1.csv", "\n".join(csv_lines) + "\n")

    weather_zip = raw_dir / "weather_data.zip"
    with zipfile.ZipFile(weather_zip, "w", compression=zipfile.ZIP_DEFLATED) as wzf:
        wzf.writestr("weather_data/weather.csv", "\n".join(weather_rows) + "\n")


def _write_synthetic_hengqin_raw_layers(raw_dir: Path) -> None:
    """Create deterministic offline Hengqin-Macao GIS & hourly wind files in `raw_dir`."""
    rwy_line = LineString([(113.5866, 22.1636), (113.5964, 22.1356)])
    heli_pt = Point(113.5592, 22.1965)

    aero_gdf = gpd.GeoDataFrame(
        {
            "facility_code": [
                "VMMC_RWY_16_34",
                "VMMC_APPROACH_SURFACE",
                "MACAU_OUTER_HARBOUR_HELIPORT",
            ],
            "name": ["VMMC Runway", "VMMC Approach", "Outer Harbour Heliport"],
            "aeroway_type": ["runway_strip", "approach_transition", "heliport"],
            "tier1_ceiling_m": [0.0, 60.0, 0.0],
        },
        geometry=[
            rwy_line.buffer(0.004),
            rwy_line.buffer(0.011),
            heli_pt.buffer(0.0045),
        ],
        crs="EPSG:4326",
    )
    aero_gdf.to_file(raw_dir / "hengqin_macao_aerodromes.gpkg", driver="GPKG")

    bldg_gdf = gpd.GeoDataFrame(
        {
            "osm_id": ["B1", "B2"],
            "name": ["Hengqin IFC", "Cotai Resort Tower"],
            "building_type": ["commercial", "hotel"],
            "height_m": [337.0, 110.0],
            "building_levels": [68.0, 32.0],
            "source": ["overpass_osm", "overpass_osm"],
        },
        geometry=[
            box(113.545, 22.138, 113.547, 22.140),
            box(113.563, 22.142, 113.565, 22.144),
        ],
        crs="EPSG:4326",
    )
    bldg_gdf.to_file(raw_dir / "hengqin_macao_buildings.gpkg", driver="GPKG")

    bnd_gdf = gpd.GeoDataFrame(
        {
            "osm_id": ["BND1"],
            "name": ["Macau-Hengqin Boundary"],
            "boundary_type": ["administrative"],
            "source": ["overpass_osm"],
        },
        geometry=[LineString([(113.548, 22.110), (113.552, 22.180)])],
        crs="EPSG:4326",
    )
    bnd_gdf.to_file(raw_dir / "hengqin_macao_boundaries.gpkg", driver="GPKG")

    poi_gdf = gpd.GeoDataFrame(
        {
            "poi_id": ["HENGQIN_PORT", "LOTUS_BRIDGE", "COTAI_HUB", "MUST_CAMPUS"],
            "name": ["Hengqin Port", "Lotus Bridge", "Cotai Hub", "MUST"],
            "category": ["border_port", "bridge", "medical", "university"],
            "source": ["canonical", "canonical", "canonical", "canonical"],
        },
        geometry=[
            Point(113.5461, 22.1389),
            Point(113.5525, 22.1404),
            Point(113.5645, 22.1435),
            Point(113.5686, 22.1506),
        ],
        crs="EPSG:4326",
    )
    poi_gdf.to_file(raw_dir / "hengqin_macao_pois.gpkg", driver="GPKG")

    wind_df = pd.DataFrame(
        {
            "station_id": ["VMMC", "VMMC", "HENGQIN_PORT", "HENGQIN_PORT"],
            "station_lat": [22.1496, 22.1496, 22.1389, 22.1389],
            "station_lon": [113.5915, 113.5915, 113.5461, 113.5461],
            "timestamp_local": pd.to_datetime(
                [
                    "2024-01-15 08:00:00",
                    "2024-08-15 14:00:00",
                    "2024-01-15 08:00:00",
                    "2024-08-15 14:00:00",
                ]
            ),
            "wind_speed_10m": [18.0, 36.0, 14.4, 32.4],
            "wind_speed_100m": [28.8, 54.0, 25.2, 50.4],
            "wind_direction_100m": [45.0, 110.0, 50.0, 115.0],
            "wind_gusts_10m": [32.4, 72.0, 28.8, 68.4],
            "precipitation": [0.0, 5.2, 0.0, 4.8],
        }
    )
    wind_df.to_parquet(raw_dir / "hengqin_macao_weather_hourly.parquet", index=False)


def test_voxelizer_excludes_ground_rollout_from_airborne_conflicts(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify airborne gate excludes runway rollout & slow clutter BEFORE occupancy/conflicts."""
    from airspace_grid.grid.trajair_voxelizer import voxelize_trajair_111d

    _write_synthetic_kbtp_archives(tmp_project_paths.raw_dir)
    panel_df, edges_df, paths_df = voxelize_trajair_111d(
        tmp_project_paths.raw_dir,
        GRID_3D_SPEC,
        split_counts=(4, 1, 1),
        min_train_traversals=1,
    )

    assert not panel_df.empty
    assert not edges_df.empty
    assert not paths_df.empty

    # Origin cell in L1: x=0.0 in [-4.8, 5.6) -> ix=6; y=0.0 in [-3.2, 4.0) -> iy=4; iz=0
    origin_rows = panel_df.loc[
        (panel_df["ix"] == 6)
        & (panel_df["iy"] == 4)
        & (panel_df["iz"] == 0)
        & (panel_df["date"] == "2020-09-12")
    ].sort_values("window_idx")
    assert len(origin_rows) == 56

    # Window 12 (10:00-10:15 EDT == 14:00-14:15 UTC):
    # Only aircraft 1001 is airborne; 1002 (z_agl < 50m) & 1003 (speed < 15 m/s) MUST be excluded!
    w12 = origin_rows.loc[origin_rows["window_idx"] == 12].iloc[0]
    assert int(w12["flow_t"]) == 1
    assert int(w12["hazard_t"]) == 0
    # Next-window target (t+1 == window 13, 14:15-14:30Z) has airborne pair 2001 & 2002 co-occupying
    assert w12["has_valid_target"] is True or bool(w12["has_valid_target"]) is True
    assert float(w12["y_flow"]) == pytest.approx(2.0)
    assert float(w12["y_hazard"]) == pytest.approx(1.0)

    # Backward ASOS weather join at window 12 (end 14:15 UTC) must use 14:00 UTC (10 kt @ 169 deg),
    # NOT future 14:20 UTC (40 kt @ 79 deg)!
    # 10 kt * 0.514444 = 5.14444 m/s at drct=169 deg -> delta=+90 deg -> along=0, cross=+5.14444
    assert float(w12["wind_along_ms_t"]) == pytest.approx(0.0, abs=1e-3)
    assert float(w12["wind_cross_ms_t"]) == pytest.approx(10.0 * 0.514444, rel=1e-3)
    assert float(w12["abs_wind_cross_ms_t"]) == pytest.approx(10.0 * 0.514444, rel=1e-3)
    assert float(w12["wind_gust_ms_t"]) == pytest.approx(16.0 * 0.514444, rel=1e-3)
    assert float(w12["visibility_sm_t"]) == pytest.approx(9.0)

    # Final daylight window (window_idx == 55) MUST NOT predict next day's window 0!
    w55 = origin_rows.loc[origin_rows["window_idx"] == 55].iloc[0]
    assert bool(w55["has_valid_target"]) is False
    assert np.isnan(float(w55["y_flow"]))
    assert np.isnan(float(w55["y_hazard"]))

    # Ground/clutter aircraft 1002 & 1003 must never appear in airborne flight paths
    observed_ac = set(paths_df["aircraft_id"].astype(str))
    assert "1001" in observed_ac
    assert "1002" not in observed_ac
    assert "1003" not in observed_ac


def test_hengqin_macao_h3_grid_vmmc_ceilings(tmp_project_paths: ProjectPaths) -> None:
    """Verify EPSG:32649 H3 Res-8 x 3-band grid, VMMC tiered ceilings, heliport & wind m/s."""
    from airspace_grid.grid.hengqin_macao_grid import (
        build_hengqin_macao_h3_grid,
        build_hengqin_macao_wind_hourly,
    )

    _write_synthetic_hengqin_raw_layers(tmp_project_paths.raw_dir)
    grid_gdf = build_hengqin_macao_h3_grid(tmp_project_paths.raw_dir)
    wind_df = build_hengqin_macao_wind_hourly(tmp_project_paths.raw_dir)

    assert grid_gdf.crs is not None and grid_gdf.crs.to_epsg() == 32649
    assert set(grid_gdf["band_idx"]) == {0, 1, 2}
    # Every 2D H3 hexagon appears across exactly 3 altitude bands
    band_counts = grid_gdf.groupby("h3_cell_id")["band_idx"].nunique()
    assert (band_counts == 3).all()

    # VMMC tiered approach ceilings cover {0, 60, 120, 300} m and are monotone with runway distance
    assert set(grid_gdf["vmmc_ceiling_m"].unique()) == {0.0, 60.0, 120.0, 300.0}
    b0 = grid_gdf.loc[grid_gdf["band_idx"] == 0].sort_values("vmmc_runway_dist_m")
    diffs = np.diff(b0["vmmc_ceiling_m"].to_numpy(dtype=float))
    assert (diffs >= -1e-9).all(), "VMMC ceiling must be non-decreasing with runway distance"

    # Outer Harbour Heliport exclusion cells must have static_ceiling_m == 0.0
    heli_cells = b0.loc[b0["in_heliport_exclusion"]]
    assert len(heli_cells) >= 1
    assert (heli_cells["static_ceiling_m"] == 0.0).all()

    # OSM building height roughness & East vs West/Central cross-border corridor tags populated
    assert float(b0["max_building_height_m"].max()) == pytest.approx(337.0)
    assert int(b0["in_cross_border_corridor"].sum()) >= 3
    assert "EAST_VMMC_CONTROL" in set(b0["governance_zone"])
    assert "WEST_CENTRAL_CROSS_BORDER_CORRIDOR" in set(b0["governance_zone"])

    # Open-Meteo km/h converted cleanly to m/s (/ 3.6)
    vmmc_winter = wind_df.loc[
        (wind_df["station_id"] == "VMMC")
        & (wind_df["timestamp_local"] == pd.Timestamp("2024-01-15 08:00:00"))
    ].iloc[0]
    assert float(vmmc_winter["wind_speed_10m_ms"]) == pytest.approx(18.0 / 3.6)
    assert float(vmmc_winter["wind_speed_100m_ms"]) == pytest.approx(28.8 / 3.6)
    assert float(vmmc_winter["wind_gusts_10m_ms"]) == pytest.approx(32.4 / 3.6)


def test_chronological_split_zero_day_overlap_and_sha256_freeze(
    tmp_project_paths: ProjectPaths,
    project_root: Path,
) -> None:
    """Verify chronological splits, Train-only scaler fit, SHA-256 manifest & tamper detection."""
    from airspace_grid.grid.freeze import freeze_all_panels, verify_freeze_manifest

    _write_synthetic_kbtp_archives(tmp_project_paths.raw_dir)
    _write_synthetic_hengqin_raw_layers(tmp_project_paths.raw_dir)

    # Synthetic FAA UASFM airports & hub polygons
    step = 30.0 / 3600.0
    airports_df = pd.DataFrame(
        {
            "airport_faaid": ["PIT", "MIA", "SAN"],
            "airport_icao": ["KPIT", "KMIA", "KSAN"],
            "airport_name": ["Pittsburgh Intl", "Miami Intl", "San Diego Intl"],
            "region": ["Eastern", "Southern", "Western-Pacific"],
            "primary_airspace_class": ["B", "B", "B"],
            "total_cells": [872, 558, 318],
            "pct_zero_ceiling": [0.22, 0.31, 0.27],
            "mean_ceiling_ft": [210.0, 185.0, 195.0],
            "ceiling_cliff_index": [29.0, 34.5, 31.2],
            "multi_airport_overlap_share": [0.04, 0.18, 0.11],
            "centroid_lat": [40.4915, 25.7959, 32.7338],
            "centroid_lon": [-80.2329, -80.2870, -117.1933],
        }
    )
    airports_df.to_parquet(tmp_project_paths.raw_dir / "faa_uasfm_airports.parquet", index=False)

    hub_gdf = gpd.GeoDataFrame(
        {
            "OBJECTID": [1, 2, 3],
            "APT1_FAAID": ["PIT", "PIT", "MIA"],
            "APT1_ICAO": ["KPIT", "KPIT", "KMIA"],
            "CEILING": [0, 200, 100],
            "LATITUDE": [40.50, 40.50, 25.80],
            "LONGITUDE": [-80.20, -80.20 + step, -80.28],
            "AIRSPACE_1": ["B", "B", "B"],
            "ARPT_COUNT": [1, 1, 1],
        },
        geometry=[
            box(-80.20 - step / 2, 40.50 - step / 2, -80.20 + step / 2, 40.50 + step / 2),
            box(-80.20 + step / 2, 40.50 - step / 2, -80.20 + 1.5 * step, 40.50 + step / 2),
            box(-80.28 - step / 2, 25.80 - step / 2, -80.28 + step / 2, 25.80 + step / 2),
        ],
        crs="EPSG:4326",
    )
    hub_gdf.to_file(tmp_project_paths.raw_dir / "faa_uasfm_hub_grids.gpkg", driver="GPKG")

    # 300 synthetic FAA sightings rows (100 train <= FY24, 100 val FY25, 100 test FY26)
    sightings_rows = []
    for idx in range(100):
        sightings_rows.append(
            {
                "fiscal_quarter": "FY24_Q2" if idx % 2 == 0 else "FY21_Q3",
                "event_date": pd.Timestamp("2024-02-10") + timedelta(days=idx % 20),
                "state": "PENNSYLVANIA",
                "city": "PITTSBURGH",
                "summary": (
                    f"PRELIM INFO FROM FAA OPS: PITTSBURGH, PA/UAS INCIDENT/14{idx % 60:02d}E/"
                    f"PIT ATCT ADVISED B738 ON FINAL AT 2,400 FEET REPORTED UAS "
                    f"{300 if idx % 3 == 0 else 800} FEET BELOW. NO EVASIVE ACTION TAKEN."
                ),
                "source_file": "fy24_q2.xlsx",
            }
        )
        sightings_rows.append(
            {
                "fiscal_quarter": "FY25_Q2",
                "event_date": pd.Timestamp("2025-02-10") + timedelta(days=idx % 20),
                "state": "FLORIDA",
                "city": "MIAMI",
                "summary": (
                    f"PRELIM INFO FROM FAA OPS: MIAMI, FL/UAS SIGHTING/15{idx % 60:02d}E/"
                    f"MIA ATCT ADVISED A320 REPORTED UAS AT {350 if idx % 2 == 0 else 1200} FEET "
                    f"WHILE AT 2,000 FEET. NO EVASIVE ACTION TAKEN. MIAMI PD NOTIFIED."
                ),
                "source_file": "fy25_q2.xlsx",
            }
        )
        sightings_rows.append(
            {
                "fiscal_quarter": "FY26_Q3",
                "event_date": pd.Timestamp("2026-05-10") + timedelta(days=idx % 20),
                "state": "CALIFORNIA",
                "city": "SAN DIEGO",
                "summary": (
                    f"PRELIM INFO FROM FAA OPS: SAN DIEGO, CA/UAS INCIDENT/16{idx % 60:02d}P/"
                    f"SAN ATCT ADVISED C172 ON APPROACH REPORTED UAS AT SAME ALTITUDE "
                    f"AT 1,500 FEET. EVASIVE ACTION TAKEN. SAN DIEGO PD NOTIFIED."
                ),
                "source_file": "FY26_Q3_UAS_Sightings.xlsx",
            }
        )
    pd.DataFrame(sightings_rows).to_parquet(
        tmp_project_paths.interim_dir / "faa_sightings_normalized.parquet",
        index=False,
    )

    manifest_path = freeze_all_panels(
        tmp_project_paths,
        trajair_split_counts=(4, 1, 1),
        min_train_traversals=1,
    )
    assert manifest_path == tmp_project_paths.frozen_dir / "FREEZE_MANIFEST.json"
    assert manifest_path.is_file()

    # Verify zero day overlap & strict chronological ordering on TrajAir
    panel_df = pd.read_parquet(tmp_project_paths.frozen_dir / "trajair_3d_panel.parquet")
    train_days = set(panel_df.loc[panel_df["split"] == "train", "date"])
    val_days = set(panel_df.loc[panel_df["split"] == "val", "date"])
    test_days = set(panel_df.loc[panel_df["split"] == "test", "date"])
    assert len(train_days) == 4 and len(val_days) == 1 and len(test_days) == 1
    assert train_days.isdisjoint(val_days)
    assert train_days.isdisjoint(test_days)
    assert val_days.isdisjoint(test_days)
    assert max(train_days) < min(val_days) < min(test_days)

    # Verify FAA chronological split & 240-row stratified gold audit
    faa_df = pd.read_parquet(tmp_project_paths.frozen_dir / "faa_incidents.parquet")
    assert set(faa_df.loc[faa_df["split"] == "train", "fiscal_quarter"]) <= {"FY21_Q3", "FY24_Q2"}
    assert set(faa_df.loc[faa_df["split"] == "val", "fiscal_quarter"]) == {"FY25_Q2"}
    assert set(faa_df.loc[faa_df["split"] == "test", "fiscal_quarter"]) == {"FY26_Q3"}

    gold_df = pd.read_csv(tmp_project_paths.frozen_dir / "faa_gold_audit_240.csv")
    assert len(gold_df) == 240
    assert gold_df["split"].value_counts().to_dict() == {"train": 80, "val": 80, "test": 80}

    # Verify Train-only feature scaler statistics in feature_manifest.json
    feat_manifest = json.loads(
        (tmp_project_paths.frozen_dir / "feature_manifest.json").read_text(encoding="utf-8")
    )
    train_only = panel_df.loc[panel_df["split"] == "train"]
    expected_flow_mean = float(train_only["flow_t"].mean())
    assert feat_manifest["trajair_scalers"]["flow_t"]["mean"] == pytest.approx(expected_flow_mean)

    # Verify cryptographic SHA-256 check passes via Python API and CLI `--check`
    verify_res = verify_freeze_manifest(tmp_project_paths.frozen_dir)
    assert verify_res["verified"] is True

    script_path = project_root / "scripts" / "02_build_grids_and_freeze.py"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--project-root",
            str(tmp_project_paths.root),
            "--check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"--check failed:\n{proc_ok.stdout}\n{proc_ok.stderr}"

    # Tampering with a frozen file MUST trigger SHA-256 verification failure!
    edges_file = tmp_project_paths.frozen_dir / "trajair_graph_edges.csv"
    orig_bytes = edges_file.read_bytes()
    edges_file.write_bytes(orig_bytes + b"\n")
    try:
        with pytest.raises(ValueError, match="SHA-256|size"):
            verify_freeze_manifest(tmp_project_paths.frozen_dir)
    finally:
        edges_file.write_bytes(orig_bytes)


def test_kinematic_heading_fallback_aligns_with_runway_true_north() -> None:
    """Regression: pure +X Runway 08 track with NaN ADS-B Heading yields 79.0 deg True North."""
    import math

    from airspace_grid.config import GRID_3D_SPEC, KBTP_ORIGIN, KBTP_RUNWAY_HEADING_DEG
    from airspace_grid.grid.trajair_voxelizer import (
        FT_TO_M,
        _stream_and_interpolate_day_csv,
        _wgs84_radii_km,
    )

    lat0, lon0, elev_m = KBTP_ORIGIN
    km_lat, km_lon = _wgs84_radii_km(lat0)
    theta = math.radians(KBTP_RUNWAY_HEADING_DEG)
    alt_ft = (elev_m + 120.0) / FT_TO_M  # 120 m AGL (>= 50 m gate)

    # Pure +X trajectory (y_km = 0.0) advancing at 50 m/s along Runway 08 (79.0 deg True North)
    lines = ["ID,Time,Date,Altitude,Speed,Heading,Lat,Lon"]
    for step in range(5):
        x_km = -0.4 + step * 0.20  # 200 m every 4 s = 50 m/s
        east_km = x_km * math.sin(theta)
        north_km = x_km * math.cos(theta)
        lat = lat0 + north_km / km_lat
        lon = lon0 + east_km / km_lon
        lines.append(
            f"AC_NAN_HDG,14:00:{step * 4:02d},09/18/2020,{alt_ft:.2f},97.2,,{lat:.7f},{lon:.7f}"
        )
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    tracks = _stream_and_interpolate_day_csv(
        csv_bytes,
        spec=GRID_3D_SPEC,
        origin=KBTP_ORIGIN,
        runway_heading_deg=KBTP_RUNWAY_HEADING_DEG,
    )
    assert not tracks.empty
    derived_deg = (
        np.degrees(np.arctan2(tracks["sin_hdg"].to_numpy(), tracks["cos_hdg"].to_numpy())) % 360.0
    )
    np.testing.assert_allclose(derived_deg, KBTP_RUNWAY_HEADING_DEG, atol=0.25)

