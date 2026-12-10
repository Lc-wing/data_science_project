"""Day-1 multi-source completeness, spatial/range integrity, SHA-256 provenance & gap auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from airspace_grid.config import (
    FAA_HUB_AIRPORTS,
    HENGQIN_MACAO_BBOX,
    KBTP_ORIGIN,
    KBTP_RUNWAY_HEADING_DEG,
    sha256_file,
    utc_now_iso,
)
from airspace_grid.ingest.faa_sightings import (
    FAA_SIGHTINGS_INDEX_URL,
    detect_missing_fiscal_quarters,
    fetch_and_normalize_faa_sightings,
    quarter_sort_key,
)
from airspace_grid.ingest.faa_uasfm import FAA_UASFM_QUERY_URL
from airspace_grid.ingest.hengqin_macao import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_HOURLY_VARS,
)
from airspace_grid.ingest.trajair import inspect_trajair_archives


def _artifact_record(path: Path, *, rel_to: Path, source_url: str, layer: str) -> dict[str, Any]:
    try:
        rel_path = path.resolve().relative_to(rel_to.resolve()).as_posix()
    except ValueError:
        rel_path = path.name
    return {
        "relative_path": rel_path,
        "layer": layer,
        "source_url": source_url,
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def run_day1_audit(
    raw_dir: Path,
    outputs_dir: Path,
    *,
    interim_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit all 4 raw data layers offline and write `data_provenance.json` + `day1_audit.json`."""
    raw_path = Path(raw_dir)
    out_path = Path(outputs_dir)
    metrics_dir = out_path / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    resolved_interim = (
        Path(interim_dir) if interim_dir is not None else raw_path.parent / "interim"
    )
    resolved_interim.mkdir(parents=True, exist_ok=True)
    project_base = raw_path.parent.parent if raw_path.parent.name == "data" else raw_path.parent

    generated_at = utc_now_iso()

    # 1. Layer 1A: FAA UAS Facility Maps (LAANC)
    uasfm_airports_path = raw_path / "faa_uasfm_airports.parquet"
    uasfm_hubs_path = raw_path / "faa_uasfm_hub_grids.gpkg"
    airports_df = pd.read_parquet(uasfm_airports_path)
    hubs_gdf = gpd.read_file(uasfm_hubs_path)

    hub_bounds = hubs_gdf.total_bounds.tolist() if not hubs_gdf.empty else [0.0, 0.0, 0.0, 0.0]
    wgs84_valid = bool(
        not hubs_gdf.empty
        and -180.0 <= hub_bounds[0] <= hub_bounds[2] <= 180.0
        and -90.0 <= hub_bounds[1] <= hub_bounds[3] <= 90.0
    )
    valid_geom_share = (
        float(hubs_gdf.geometry.is_valid.mean()) if not hubs_gdf.empty else 0.0
    )
    hub_ceilings = pd.to_numeric(hubs_gdf["CEILING"], errors="coerce")
    ceiling_domain_valid = bool(
        hub_ceilings.notna().all()
        and float(hub_ceilings.min()) >= 0.0
        and float(hub_ceilings.max()) <= 400.0
    )

    airport_cells_lookup = dict(
        zip(
            airports_df["airport_faaid"].astype(str),
            airports_df["total_cells"].astype(int),
            strict=False,
        )
    )
    pit_cells = int(airport_cells_lookup.get("PIT", 0))
    agc_cells = int(airport_cells_lookup.get("AGC", 0))
    present_hubs = [h for h in FAA_HUB_AIRPORTS if h in airport_cells_lookup]
    missing_hubs = [h for h in FAA_HUB_AIRPORTS if h not in airport_cells_lookup]

    uasfm_audit: dict[str, Any] = {
        "source_url": FAA_UASFM_QUERY_URL,
        "total_airports": int(len(airports_df)),
        "total_nationwide_cells": int(airports_df["total_cells"].sum()),
        "hub_polygon_count": int(len(hubs_gdf)),
        "pittsburgh_pit_cells": pit_cells,
        "pittsburgh_agc_cells": agc_cells,
        "pittsburgh_combined_cells": pit_cells + agc_cells,
        "requested_hub_airports": list(FAA_HUB_AIRPORTS),
        "present_hub_airports": present_hubs,
        "missing_from_laanc_uasfm": missing_hubs,
        "missing_hub_note": (
            "FAA official UASFM FeatureServer does not publish a standalone APT1_FAAID='JFK' grid; "
            "New York Class B cells covering KJFK are governed under APT1_FAAID='LGA' with manual "
            "DroneZone surface cells (APT1_LAANC=0)."
            if "JFK" in missing_hubs
            else ""
        ),
        "mean_ceiling_cliff_index_ft": float(airports_df["ceiling_cliff_index"].mean()),
        "max_ceiling_cliff_index_ft": float(airports_df["ceiling_cliff_index"].max()),
        "valid_geometry_share": valid_geom_share,
        "wgs84_bounds": [round(float(x), 6) for x in hub_bounds],
        "wgs84_bounds_valid": wgs84_valid,
        "ceiling_domain_0_to_400_valid": ceiling_domain_valid,
    }

    # 2. Layer 1B: FAA UAS Sightings Quarterly Reports & Publication Gap Audit
    sightings_parquet = resolved_interim / "faa_sightings_normalized.parquet"
    xlsx_dir = raw_path / "faa_sightings_xlsx"
    if not sightings_parquet.is_file():
        sightings_df = fetch_and_normalize_faa_sightings(
            raw_path,
            interim_dir=resolved_interim,
            skip_download=True,
        )
    else:
        sightings_df = pd.read_parquet(sightings_parquet)

    xlsx_files = sorted(xlsx_dir.glob("*.xlsx"))
    present_quarters = sorted(
        {str(q) for q in sightings_df["fiscal_quarter"].dropna().unique()},
        key=quarter_sort_key,
    )
    missing_quarters = detect_missing_fiscal_quarters(
        present_quarters,
        start_quarter="FY20_Q1",
        end_quarter="FY26_Q4",
    )
    valid_dates = pd.to_datetime(sightings_df["event_date"], errors="coerce").dropna()

    sightings_audit: dict[str, Any] = {
        "source_url": FAA_SIGHTINGS_INDEX_URL,
        "xlsx_file_count": len(xlsx_files),
        "normalized_row_count": int(len(sightings_df)),
        "present_quarters": present_quarters,
        "present_quarter_count": len(present_quarters),
        "missing_quarters": missing_quarters,
        "missing_quarter_count": len(missing_quarters),
        "publication_gap_span": "FY22_Q2..FY23_Q3",
        "gap_handling": "official_faa_unreleased_quarters_recorded_unimputed",
        "earliest_event_date": (
            valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None
        ),
        "latest_event_date": (
            valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None
        ),
        "event_date_non_null_rate": float(sightings_df["event_date"].notna().mean()),
        "summary_non_null_rate": float(sightings_df["summary"].notna().mean()),
    }

    # 3. Layer 2: CMU AirLab TrajAir (KBTP 111 days + ASOS weather)
    trajair_info = inspect_trajair_archives(raw_path)
    sample_ts = trajair_info.get("sample_adsb_timestamp")
    has_utc_ts = bool(
        sample_ts is not None and pd.notna(pd.to_datetime(sample_ts, errors="coerce"))
    )
    trajair_audit: dict[str, Any] = {
        "figshare_article_id": trajair_info["figshare_article_id"],
        "kbtp_origin_lat_lon_elev_m": list(KBTP_ORIGIN),
        "kbtp_runway_heading_deg": KBTP_RUNWAY_HEADING_DEG,
        "adsb_day_count": int(trajair_info["adsb_day_count"]),
        "first_adsb_day_folder": (
            trajair_info["adsb_day_folders"][0] if trajair_info["adsb_day_folders"] else None
        ),
        "last_adsb_day_folder": (
            trajair_info["adsb_day_folders"][-1] if trajair_info["adsb_day_folders"] else None
        ),
        "raw_adsb_csv_count": int(trajair_info["raw_adsb_csv_count"]),
        "processed_txt_count": int(trajair_info["processed_txt_count"]),
        "sample_adsb_header": trajair_info["sample_adsb_header"],
        "sample_adsb_timestamp": sample_ts,
        "has_utc_calendar_timestamps": has_utc_ts,
        "has_weather_csv": bool(trajair_info["has_weather_csv"]),
        "weather_csv_rows": int(trajair_info["weather_csv_rows"]),
        "weather_columns": trajair_info["weather_columns"],
    }

    # 4. Layer 3: Hengqin-Macao Wind & Spatial Layers
    hm_weather_path = raw_path / "hengqin_macao_weather_hourly.parquet"
    hm_bldg_path = raw_path / "hengqin_macao_buildings.gpkg"
    hm_bnd_path = raw_path / "hengqin_macao_boundaries.gpkg"
    hm_aero_path = raw_path / "hengqin_macao_aerodromes.gpkg"
    hm_poi_path = raw_path / "hengqin_macao_pois.gpkg"

    hm_weather_df = pd.read_parquet(hm_weather_path)
    hm_bldg_gdf = gpd.read_file(hm_bldg_path)
    hm_bnd_gdf = gpd.read_file(hm_bnd_path)
    hm_aero_gdf = gpd.read_file(hm_aero_path)
    hm_poi_gdf = gpd.read_file(hm_poi_path)

    hours_by_station = {
        str(st): int(cnt)
        for st, cnt in hm_weather_df.groupby("station_id", sort=True).size().items()
    }
    weather_nulls = {
        var: int(hm_weather_df[var].isna().sum()) for var in OPEN_METEO_HOURLY_VARS
    }
    heights = pd.to_numeric(hm_bldg_gdf.get("height_m"), errors="coerce")

    all_aero_codes = sorted(hm_aero_gdf["facility_code"].astype(str).tolist())
    canonical_aero_codes = [c for c in all_aero_codes if not c.startswith("OSM_")]
    osm_aero_count = sum(1 for c in all_aero_codes if c.startswith("OSM_"))

    hengqin_audit: dict[str, Any] = {
        "weather_source_url": OPEN_METEO_ARCHIVE_URL,
        "study_bbox_lon_lat": list(HENGQIN_MACAO_BBOX),
        "stations": sorted(hours_by_station.keys()),
        "hours_per_station": hours_by_station,
        "total_weather_rows": int(len(hm_weather_df)),
        "weather_missing_values_by_var": weather_nulls,
        "weather_total_missing_values": int(sum(weather_nulls.values())),
        "building_footprint_count": int(len(hm_bldg_gdf)),
        "buildings_with_explicit_height_count": int(heights.notna().sum()),
        "max_building_height_m": float(heights.max()) if heights.notna().any() else None,
        "boundary_feature_count": int(len(hm_bnd_gdf)),
        "aerodrome_protection_zone_count": int(len(hm_aero_gdf)),
        "canonical_aerodrome_codes": canonical_aero_codes,
        "osm_aeroway_feature_count": osm_aero_count,
        "corridor_poi_count": int(len(hm_poi_gdf)),
        "all_spatial_geometries_valid": bool(
            hm_bldg_gdf.geometry.is_valid.all()
            and hm_aero_gdf.geometry.is_valid.all()
            and hm_poi_gdf.geometry.is_valid.all()
        ),
    }

    checks = {
        "uasfm_non_empty": (
            uasfm_audit["total_airports"] > 0 and uasfm_audit["hub_polygon_count"] > 0
        ),
        "uasfm_geometries_and_ceilings_valid": wgs84_valid
        and valid_geom_share == 1.0
        and ceiling_domain_valid,
        "faa_sightings_non_empty": sightings_audit["normalized_row_count"] > 0,
        "faa_sightings_fy22q2_fy23q3_gap_recorded": all(
            q in missing_quarters
            for q in ("FY22_Q2", "FY22_Q3", "FY22_Q4", "FY23_Q1", "FY23_Q2", "FY23_Q3")
        ),
        "trajair_days_and_weather_verified": trajair_audit["adsb_day_count"] > 0
        and trajair_audit["has_weather_csv"]
        and has_utc_ts,
        "hengqin_macao_weather_complete": hengqin_audit["weather_total_missing_values"] == 0
        and set(hours_by_station.keys()) == {"HENGQIN_PORT", "VMMC"},
        "hengqin_macao_spatial_layers_valid": hengqin_audit["building_footprint_count"] > 0
        and "VMMC_RWY_16_34" in canonical_aero_codes
        and "MACAU_OUTER_HARBOUR_HELIPORT" in canonical_aero_codes
        and hengqin_audit["all_spatial_geometries_valid"],
    }

    # Build SHA-256 provenance manifest
    artifacts: dict[str, dict[str, Any]] = {
        "faa_uasfm_airports.parquet": _artifact_record(
            uasfm_airports_path,
            rel_to=project_base,
            source_url=FAA_UASFM_QUERY_URL,
            layer="layer_1a_faa_uasfm",
        ),
        "faa_uasfm_hub_grids.gpkg": _artifact_record(
            uasfm_hubs_path,
            rel_to=project_base,
            source_url=FAA_UASFM_QUERY_URL,
            layer="layer_1a_faa_uasfm",
        ),
        "faa_sightings_normalized.parquet": _artifact_record(
            sightings_parquet,
            rel_to=project_base,
            source_url=FAA_SIGHTINGS_INDEX_URL,
            layer="layer_1b_faa_sightings",
        ),
        "hengqin_macao_weather_hourly.parquet": _artifact_record(
            hm_weather_path,
            rel_to=project_base,
            source_url=OPEN_METEO_ARCHIVE_URL,
            layer="layer_3_hengqin_macao",
        ),
        "hengqin_macao_buildings.gpkg": _artifact_record(
            hm_bldg_path,
            rel_to=project_base,
            source_url="https://www.openstreetmap.org",
            layer="layer_3_hengqin_macao",
        ),
        "hengqin_macao_boundaries.gpkg": _artifact_record(
            hm_bnd_path,
            rel_to=project_base,
            source_url="https://www.openstreetmap.org",
            layer="layer_3_hengqin_macao",
        ),
        "hengqin_macao_aerodromes.gpkg": _artifact_record(
            hm_aero_path,
            rel_to=project_base,
            source_url="https://www.aacm.gov.mo",
            layer="layer_3_hengqin_macao",
        ),
        "hengqin_macao_pois.gpkg": _artifact_record(
            hm_poi_path,
            rel_to=project_base,
            source_url="https://www.openstreetmap.org",
            layer="layer_3_hengqin_macao",
        ),
    }

    for fname, fmeta in trajair_info["files"].items():
        artifacts[fname] = _artifact_record(
            Path(fmeta["path"]),
            rel_to=project_base,
            source_url=str(fmeta["url"]),
            layer="layer_2_trajair",
        )

    sightings_xlsx_provenance = [
        _artifact_record(
            xf,
            rel_to=project_base,
            source_url=FAA_SIGHTINGS_INDEX_URL,
            layer="layer_1b_faa_sightings_raw_xlsx",
        )
        for xf in xlsx_files
    ]

    provenance_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": generated_at,
        "sources": {
            "layer_1a_faa_uasfm": {
                "name": "US FAA UAS Facility Maps (LAANC)",
                "url": FAA_UASFM_QUERY_URL,
                "license": "US Federal Public Domain (17 U.S.C. 105)",
                "total_airports": uasfm_audit["total_airports"],
                "total_cells": uasfm_audit["total_nationwide_cells"],
            },
            "layer_1b_faa_sightings": {
                "name": "US FAA UAS Sightings Quarterly Reports",
                "url": FAA_SIGHTINGS_INDEX_URL,
                "license": "US Federal Public Domain (17 U.S.C. 105)",
                "workbook_count": sightings_audit["xlsx_file_count"],
                "normalized_rows": sightings_audit["normalized_row_count"],
                "official_unreleased_quarters_gap": missing_quarters,
                "gap_note": (
                    "FAA did not publish quarterly Excel sightings tables for FY22_Q2 through "
                    "FY23_Q3 (6 quarters) on its public portal; recorded transparently with zero "
                    "synthetic imputation."
                ),
            },
            "layer_2_trajair": {
                "name": "CMU AirLab TrajAir General Aviation Terminal Trajectory Dataset (KBTP)",
                "url": "https://figshare.com/articles/dataset/TrajAir_Dataset/14866251",
                "license": "CC-BY 4.0",
                "adsb_days": trajair_audit["adsb_day_count"],
                "weather_rows": trajair_audit["weather_csv_rows"],
            },
            "layer_3_hengqin_macao": {
                "name": "Open-Meteo ERA5/IFS Archive + OpenStreetMap + AIP Macao VMMC Surfaces",
                "weather_url": OPEN_METEO_ARCHIVE_URL,
                "osm_license": "ODbL 1.0 (OpenStreetMap Contributors)",
                "weather_license": "CC-BY 4.0 (Open-Meteo)",
                "hours_per_station": hours_by_station,
                "building_footprints": hengqin_audit["building_footprint_count"],
            },
        },
        "artifacts": artifacts,
        "faa_sightings_xlsx_files": sightings_xlsx_provenance,
    }

    provenance_path = raw_path / "data_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance_doc, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    audit_doc: dict[str, Any] = {
        "generated_at_utc": generated_at,
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "faa_uasfm": uasfm_audit,
        "faa_sightings": sightings_audit,
        "trajair": trajair_audit,
        "hengqin_macao": hengqin_audit,
    }

    audit_path = metrics_dir / "day1_audit.json"
    audit_path.write_text(
        json.dumps(audit_doc, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return audit_doc


__all__ = ["run_day1_audit"]
