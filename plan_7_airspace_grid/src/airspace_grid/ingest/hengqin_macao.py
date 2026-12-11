"""Hengqin-Macao Open-Meteo Archive wind fields & cross-border OSM/AIP spatial layer builder."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString, Point, Polygon, box
from shapely.validation import make_valid

from airspace_grid.config import HENGQIN_MACAO_BBOX, HENGQIN_MACAO_CRS

OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_START_DATE: str = "2024-01-01"
OPEN_METEO_END_DATE: str = "2025-12-31"
OPEN_METEO_TIMEZONE: str = "Asia/Macau"
OPEN_METEO_HOURLY_VARS: tuple[str, ...] = (
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "wind_gusts_10m",
    "precipitation",
)

WEATHER_STATIONS: dict[str, tuple[float, float]] = {
    "VMMC": (22.1496, 113.5915),
    "HENGQIN_PORT": (22.1389, 113.5461),
}

DEFAULT_OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)

CANONICAL_CORRIDOR_POIS: tuple[dict[str, Any], ...] = (
    {
        "poi_id": "HENGQIN_PORT",
        "name": "Hengqin Port Joint Checkpoint",
        "category": "border_port",
        "lat": 22.1389,
        "lon": 113.5461,
    },
    {
        "poi_id": "LOTUS_BRIDGE",
        "name": "Lotus Bridge Cross-Border Corridor",
        "category": "cross_border_bridge",
        "lat": 22.1404,
        "lon": 113.5525,
    },
    {
        "poi_id": "COTAI_HUB",
        "name": "Cotai Medical & Logistics Hub",
        "category": "medical_logistics_hub",
        "lat": 22.1435,
        "lon": 113.5645,
    },
    {
        "poi_id": "MUST_CAMPUS",
        "name": "Macau University of Science and Technology",
        "category": "university_campus",
        "lat": 22.1506,
        "lon": 113.5686,
    },
    {
        "poi_id": "UM_HENGQIN_CAMPUS",
        "name": "University of Macau Hengqin Campus",
        "category": "university_campus",
        "lat": 22.1258,
        "lon": 113.5463,
    },
    {
        "poi_id": "VMMC_TERMINAL",
        "name": "Macau International Airport (VMMC)",
        "category": "airport",
        "lat": 22.1496,
        "lon": 113.5915,
    },
    {
        "poi_id": "OUTER_HARBOUR_HELIPORT",
        "name": "Macau Outer Harbour Ferry & Heliport",
        "category": "heliport_ferry",
        "lat": 22.1965,
        "lon": 113.5592,
    },
)

_HEIGHT_NUM_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*(m|meter|meters|ft|feet|')?", re.IGNORECASE)
_METERS_PER_LEVEL: float = 3.2


def parse_osm_height_m(tags: Mapping[str, Any] | None) -> float | None:
    """Parse OSM `height` (meters or feet) or `building:levels` (`3.2 m/level`) into meters."""
    if not tags:
        return None

    raw_height = tags.get("height") or tags.get("building:height")
    if raw_height is not None:
        match = _HEIGHT_NUM_RE.search(str(raw_height).strip())
        if match is not None:
            val = float(match.group(1))
            unit = (match.group(2) or "m").lower()
            if unit in {"ft", "feet", "'"}:
                val *= 0.3048
            if 0.5 <= val <= 800.0:
                return float(val)

    raw_levels = tags.get("building:levels")
    if raw_levels is not None:
        match = _HEIGHT_NUM_RE.search(str(raw_levels).strip())
        if match is not None:
            levels = float(match.group(1))
            if 0.5 <= levels <= 200.0:
                return float(levels * _METERS_PER_LEVEL)

    return None


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    match = _HEIGHT_NUM_RE.search(str(val).strip())
    if match is None:
        return None
    return float(match.group(1))


def _fetch_open_meteo_hourly(
    session: requests.Session,
    *,
    api_url: str = OPEN_METEO_ARCHIVE_URL,
    retries: int = 3,
) -> pd.DataFrame:
    """Download 2024-2025 hourly 10m/100m wind & precipitation at VMMC and Hengqin Port."""
    frames: list[pd.DataFrame] = []
    hourly_param = ",".join(OPEN_METEO_HOURLY_VARS)

    for station_id, (lat, lon) in WEATHER_STATIONS.items():
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": OPEN_METEO_START_DATE,
            "end_date": OPEN_METEO_END_DATE,
            "hourly": hourly_param,
            "timezone": OPEN_METEO_TIMEZONE,
        }
        payload: dict[str, Any] | None = None
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = session.get(api_url, params=params, timeout=45.0)
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict) or "hourly" not in data:
                    raise RuntimeError(f"Malformed Open-Meteo response for {station_id}: {data!r}")
                payload = data
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(0.5 * (2**attempt))
        if payload is None:
            raise RuntimeError(
                f"Failed fetching Open-Meteo Archive for {station_id}: {last_err}"
            ) from last_err

        hourly = payload["hourly"]
        df = pd.DataFrame({"timestamp_local": pd.to_datetime(hourly["time"])})
        df.insert(0, "station_id", station_id)
        df.insert(1, "station_lat", float(lat))
        df.insert(2, "station_lon", float(lon))
        for var in OPEN_METEO_HOURLY_VARS:
            df[var] = pd.to_numeric(hourly[var], errors="coerce").astype(float)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def _query_overpass_with_failover(
    session: requests.Session,
    bbox: tuple[float, float, float, float],
    overpass_urls: Sequence[str],
) -> list[dict[str, Any]]:
    """Query Overpass mirrors with JSON/elements validation and automatic mirror failover."""
    lon_min, lat_min, lon_max, lat_max = bbox
    b_str = f"{lat_min},{lon_min},{lat_max},{lon_max}"
    query = (
        f"[out:json][timeout:45];("
        f'way["building"]({b_str});'
        f'way["aeroway"]({b_str});'
        f'way["natural"="coastline"]({b_str});'
        f'way["boundary"="administrative"]({b_str});'
        f'node["aeroway"]({b_str});'
        f'node["amenity"~"hospital|university|ferry_terminal"]({b_str});'
        f'node["barrier"="border_control"]({b_str});'
        f");out geom;"
    )

    errors: list[str] = []
    for mirror in overpass_urls:
        try:
            resp = session.post(mirror, data={"data": query}, timeout=45.0)
            resp.raise_for_status()
            text = resp.text.lstrip()
            if not text.startswith("{"):
                raise RuntimeError(f"Non-JSON response prefix: {text[:80]!r}")
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise RuntimeError(f"Unexpected payload type {type(payload)!r}")
            if "error" in payload:
                raise RuntimeError(f"Overpass server error: {payload['error']}")
            elements = payload.get("elements")
            if not isinstance(elements, list):
                raise RuntimeError("Overpass JSON missing 'elements' list")
            return elements
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{mirror}: {exc}")
            continue

    raise RuntimeError(f"All Overpass mirrors failed: {'; '.join(errors)}")


def _build_canonical_aerodromes_gdf() -> gpd.GeoDataFrame:
    """Construct canonical VMMC Runway 16/34 & Outer Harbour Heliport metric protection zones."""
    # VMMC Runway 16/34 thresholds (AIP Macao): THR 16 (22.1636N, 113.5866E), THR 34 (22.1356N)
    rwy_centerline = LineString([(113.5866, 22.1636), (113.5964, 22.1356)])
    heliport_pt = Point(113.5592, 22.1965)

    base_gdf = gpd.GeoDataFrame(
        {
            "facility_code": [
                "VMMC_RWY_16_34",
                "VMMC_APPROACH_SURFACE",
                "MACAU_OUTER_HARBOUR_HELIPORT",
            ],
            "name": [
                "Macau International Airport Runway 16/34 Inner Protection Zone",
                "Macau International Airport Runway 16/34 Approach Transition Zone",
                "Macau Outer Harbour Heliport Protection Zone",
            ],
            "aeroway_type": ["runway_strip", "approach_transition", "heliport"],
            "tier1_ceiling_m": [0.0, 60.0, 0.0],
        },
        geometry=[rwy_centerline, rwy_centerline, heliport_pt],
        crs="EPSG:4326",
    )
    metric_gdf = base_gdf.to_crs(HENGQIN_MACAO_CRS)
    metric_gdf["geometry"] = [
        metric_gdf.geometry.iloc[0].buffer(450.0, cap_style="flat"),
        metric_gdf.geometry.iloc[1].buffer(1200.0),
        metric_gdf.geometry.iloc[2].buffer(500.0),
    ]
    return metric_gdf.to_crs("EPSG:4326")


def _resolve_default_sibling_plan5(raw_dir: Path) -> Path | None:
    """Auto-discover `plan_5_spatial_equity/data/raw` only when anchored inside the repo."""
    resolved = Path(raw_dir).resolve()
    if len(resolved.parents) >= 3:
        candidate = resolved.parents[2] / "plan_5_spatial_equity" / "data" / "raw"
        if candidate.is_dir():
            return candidate
    return None


def _load_local_macau_cache(
    sibling_raw: Path | None,
    domain_box: Polygon,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, int]:
    """Load Macao buildings, admin boundaries & POIs from local Geofabrik GPKG cache if present."""
    empty_bldg = gpd.GeoDataFrame(
        columns=["osm_id", "name", "building_type", "height_m", "building_levels", "source"],
        geometry=[],
        crs="EPSG:4326",
    )
    empty_bnd = gpd.GeoDataFrame(
        columns=["osm_id", "name", "boundary_type", "source"],
        geometry=[],
        crs="EPSG:4326",
    )
    empty_poi = gpd.GeoDataFrame(
        columns=["poi_id", "name", "category", "source"],
        geometry=[],
        crs="EPSG:4326",
    )

    if sibling_raw is None:
        return empty_bldg, empty_bnd, empty_poi, 0

    dsec_count = 0
    dsec_json = Path(sibling_raw) / "dsec_buildings_2021.json"
    if dsec_json.is_file():
        try:
            dsec_meta = json.loads(dsec_json.read_text(encoding="utf-8"))
            dsec_count = int(dsec_meta.get("feature_count") or len(dsec_meta.get("features", [])))
        except Exception:  # noqa: BLE001
            dsec_count = 0

    gpkg_zip = Path(sibling_raw) / "macau-latest-free.gpkg.zip"
    if not gpkg_zip.is_file():
        return empty_bldg, empty_bnd, empty_poi, dsec_count

    vsi_uri = f"zip://{gpkg_zip}!macau.gpkg"
    raw_bldg = gpd.read_file(vsi_uri, layer="gis_osm_buildings_a_free")
    if raw_bldg.crs is None:
        raw_bldg = raw_bldg.set_crs("EPSG:4326")
    else:
        raw_bldg = raw_bldg.to_crs("EPSG:4326")
    raw_bldg = raw_bldg.loc[raw_bldg.geometry.intersects(domain_box)].copy()
    bldg_gdf = gpd.GeoDataFrame(
        {
            "osm_id": raw_bldg["osm_id"].astype(str),
            "name": raw_bldg.get("name", pd.Series(dtype=str)),
            "building_type": raw_bldg.get("type", raw_bldg.get("fclass", "building")).fillna(
                "building"
            ),
            "height_m": np.nan,
            "building_levels": np.nan,
            "source": "geofabrik_macau_gpkg",
        },
        geometry=raw_bldg.geometry,
        crs="EPSG:4326",
    )

    raw_bnd = gpd.read_file(vsi_uri, layer="gis_osm_adminareas_a_free")
    raw_bnd = raw_bnd.to_crs("EPSG:4326") if raw_bnd.crs else raw_bnd.set_crs("EPSG:4326")
    raw_bnd = raw_bnd.loc[raw_bnd.geometry.intersects(domain_box)].copy()
    bnd_gdf = gpd.GeoDataFrame(
        {
            "osm_id": raw_bnd["osm_id"].astype(str),
            "name": raw_bnd.get("name", pd.Series(dtype=str)),
            "boundary_type": raw_bnd.get("fclass", "administrative"),
            "source": "geofabrik_macau_gpkg",
        },
        geometry=raw_bnd.geometry,
        crs="EPSG:4326",
    )

    raw_poi = gpd.read_file(vsi_uri, layer="gis_osm_pois_free")
    raw_poi = raw_poi.to_crs("EPSG:4326") if raw_poi.crs else raw_poi.set_crs("EPSG:4326")
    keep_fclass = {"hospital", "clinic", "university", "college", "ferry_terminal", "post_office"}
    if "fclass" in raw_poi.columns:
        raw_poi = raw_poi.loc[raw_poi["fclass"].isin(keep_fclass)].copy()
    raw_poi = raw_poi.loc[raw_poi.geometry.intersects(domain_box)].copy()
    poi_gdf = gpd.GeoDataFrame(
        {
            "poi_id": "OSM_" + raw_poi["osm_id"].astype(str),
            "name": raw_poi.get("name", pd.Series(dtype=str)),
            "category": raw_poi.get("fclass", "poi"),
            "source": "geofabrik_macau_gpkg",
        },
        geometry=raw_poi.geometry,
        crs="EPSG:4326",
    )

    return bldg_gdf, bnd_gdf, poi_gdf, dsec_count


def _parse_overpass_elements(
    elements: list[dict[str, Any]],
    domain_box: Polygon,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Convert Overpass `out geom;` JSON elements into building, boundary, aerodrome & POI GDFs."""
    bldg_rows: list[dict[str, Any]] = []
    bldg_geoms: list[Any] = []

    bnd_rows: list[dict[str, Any]] = []
    bnd_geoms: list[Any] = []

    aero_rows: list[dict[str, Any]] = []
    aero_geoms: list[Any] = []

    poi_rows: list[dict[str, Any]] = []
    poi_geoms: list[Any] = []

    for elem in elements:
        etype = elem.get("type")
        eid = str(elem.get("id", ""))
        tags: dict[str, Any] = dict(elem.get("tags") or {})

        if etype == "way":
            coords = [
                (float(pt["lon"]), float(pt["lat"]))
                for pt in (elem.get("geometry") or [])
                if "lon" in pt and "lat" in pt
            ]
            if len(coords) < 2:
                continue

            if "building" in tags:
                ring = coords if coords[0] == coords[-1] else [*coords, coords[0]]
                if len(ring) < 4:
                    continue
                poly = make_valid(Polygon(ring))
                if poly.is_empty or not poly.intersects(domain_box):
                    continue
                bldg_rows.append(
                    {
                        "osm_id": eid,
                        "name": tags.get("name"),
                        "building_type": str(tags.get("building") or "yes"),
                        "height_m": parse_osm_height_m(tags),
                        "building_levels": _parse_optional_float(tags.get("building:levels")),
                        "source": "overpass_osm",
                    }
                )
                bldg_geoms.append(poly)
            elif "aeroway" in tags:
                geom: Any
                if coords[0] == coords[-1] and len(coords) >= 4:
                    geom = make_valid(Polygon(coords))
                else:
                    geom = LineString(coords).buffer(0.0002)
                if not geom.is_empty and geom.intersects(domain_box):
                    aero_rows.append(
                        {
                            "facility_code": f"OSM_AEROWAY_{eid}",
                            "name": tags.get("name") or f"OSM {tags.get('aeroway')}",
                            "aeroway_type": str(tags.get("aeroway")),
                            "tier1_ceiling_m": 0.0,
                        }
                    )
                    aero_geoms.append(geom)
            elif tags.get("natural") == "coastline" or tags.get("boundary") == "administrative":
                line = LineString(coords)
                if not line.is_empty and line.intersects(domain_box):
                    bnd_rows.append(
                        {
                            "osm_id": eid,
                            "name": tags.get("name"),
                            "boundary_type": str(
                                tags.get("natural") or tags.get("boundary") or "boundary"
                            ),
                            "source": "overpass_osm",
                        }
                    )
                    bnd_geoms.append(line)

        elif etype == "node" and "lon" in elem and "lat" in elem:
            pt = Point(float(elem["lon"]), float(elem["lat"]))
            if not pt.intersects(domain_box):
                continue
            if "aeroway" in tags and tags.get("aeroway") in {"helipad", "heliport", "aerodrome"}:
                aero_rows.append(
                    {
                        "facility_code": f"OSM_NODE_{eid}",
                        "name": tags.get("name") or f"OSM {tags.get('aeroway')}",
                        "aeroway_type": str(tags.get("aeroway")),
                        "tier1_ceiling_m": 0.0,
                    }
                )
                aero_geoms.append(pt.buffer(0.0015))
            else:
                cat = (
                    tags.get("amenity")
                    or tags.get("barrier")
                    or tags.get("aeroway")
                    or "corridor_poi"
                )
                poi_rows.append(
                    {
                        "poi_id": f"OSM_NODE_{eid}",
                        "name": tags.get("name"),
                        "category": str(cat),
                        "source": "overpass_osm",
                    }
                )
                poi_geoms.append(pt)

    bldg_gdf = (
        gpd.GeoDataFrame(bldg_rows, geometry=bldg_geoms, crs="EPSG:4326")
        if bldg_rows
        else gpd.GeoDataFrame(
            columns=["osm_id", "name", "building_type", "height_m", "building_levels", "source"],
            geometry=[],
            crs="EPSG:4326",
        )
    )
    bnd_gdf = (
        gpd.GeoDataFrame(bnd_rows, geometry=bnd_geoms, crs="EPSG:4326")
        if bnd_rows
        else gpd.GeoDataFrame(
            columns=["osm_id", "name", "boundary_type", "source"],
            geometry=[],
            crs="EPSG:4326",
        )
    )
    aero_gdf = (
        gpd.GeoDataFrame(aero_rows, geometry=aero_geoms, crs="EPSG:4326")
        if aero_rows
        else gpd.GeoDataFrame(
            columns=["facility_code", "name", "aeroway_type", "tier1_ceiling_m"],
            geometry=[],
            crs="EPSG:4326",
        )
    )
    poi_gdf = (
        gpd.GeoDataFrame(poi_rows, geometry=poi_geoms, crs="EPSG:4326")
        if poi_rows
        else gpd.GeoDataFrame(
            columns=["poi_id", "name", "category", "source"],
            geometry=[],
            crs="EPSG:4326",
        )
    )
    return bldg_gdf, bnd_gdf, aero_gdf, poi_gdf


def _atomic_write_gpkg(gdf: gpd.GeoDataFrame, target: Path) -> None:
    tmp = target.with_name(target.stem + ".part.gpkg")
    if tmp.exists():
        tmp.unlink()
    gdf.to_file(tmp, driver="GPKG")
    tmp.replace(target)


def fetch_hengqin_macao_layers(
    raw_dir: Path,
    sibling_plan5_raw: Path | None = None,
    *,
    session: requests.Session | None = None,
    overpass_urls: Sequence[str] | None = None,
    skip_download: bool = False,
    force: bool = False,
) -> dict[str, Path]:
    """Fetch & cache Hengqin-Macao 2024-2025 hourly wind fields and GIS obstacle/corridor layers."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    output_paths: dict[str, Path] = {
        "weather_hourly": raw_path / "hengqin_macao_weather_hourly.parquet",
        "buildings": raw_path / "hengqin_macao_buildings.gpkg",
        "boundaries": raw_path / "hengqin_macao_boundaries.gpkg",
        "aerodromes": raw_path / "hengqin_macao_aerodromes.gpkg",
        "pois": raw_path / "hengqin_macao_pois.gpkg",
    }

    if not force and all(p.is_file() for p in output_paths.values()):
        return output_paths

    if skip_download:
        missing = [k for k, p in output_paths.items() if not p.is_file()]
        raise FileNotFoundError(
            f"Missing cached Hengqin-Macao layer files under --skip-download: {missing}"
        )

    resolved_sibling = (
        Path(sibling_plan5_raw)
        if sibling_plan5_raw is not None
        else _resolve_default_sibling_plan5(raw_path)
    )
    mirrors = tuple(overpass_urls) if overpass_urls is not None else DEFAULT_OVERPASS_MIRRORS
    domain_box = box(*HENGQIN_MACAO_BBOX)

    owns_session = session is None
    active_session = session if session is not None else requests.Session()
    if owns_session:
        active_session.headers.update({"User-Agent": "CS482-AirspaceGrid-Research/0.1"})

    try:
        weather_df = _fetch_open_meteo_hourly(active_session)
        overpass_elements = _query_overpass_with_failover(
            active_session,
            HENGQIN_MACAO_BBOX,
            mirrors,
        )
    finally:
        if owns_session:
            active_session.close()

    local_bldg, local_bnd, local_poi, _ = _load_local_macau_cache(resolved_sibling, domain_box)
    ov_bldg, ov_bnd, ov_aero, ov_poi = _parse_overpass_elements(overpass_elements, domain_box)

    # 1. Hourly weather Parquet
    tmp_weather = output_paths["weather_hourly"].with_suffix(".parquet.part")
    weather_df.to_parquet(tmp_weather, index=False)
    tmp_weather.replace(output_paths["weather_hourly"])

    # 2. Buildings: prioritize Overpass rows with explicit height/levels over untagged footprints
    bldg_parts = [g for g in (ov_bldg, local_bldg) if not g.empty]
    if bldg_parts:
        merged_bldg = gpd.GeoDataFrame(
            pd.concat(bldg_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326"
        )
        merged_bldg["_has_h"] = merged_bldg["height_m"].notna().astype(int)
        merged_bldg = (
            merged_bldg.sort_values(["_has_h", "osm_id"], ascending=[False, True], kind="mergesort")
            .drop_duplicates(subset=["osm_id"], keep="first")
            .drop(columns=["_has_h"])
            .reset_index(drop=True)
        )
    else:
        merged_bldg = ov_bldg
    _atomic_write_gpkg(merged_bldg, output_paths["buildings"])

    # 3. Boundaries: study domain bbox + local Macao admin + Overpass coastline/admin
    domain_bnd = gpd.GeoDataFrame(
        {
            "osm_id": ["HENGQIN_MACAO_BBOX"],
            "name": ["Hengqin-Macao Study Domain"],
            "boundary_type": ["study_bbox"],
            "source": ["canonical_config"],
        },
        geometry=[domain_box],
        crs="EPSG:4326",
    )
    bnd_parts = [g for g in (domain_bnd, local_bnd, ov_bnd) if not g.empty]
    merged_bnd = gpd.GeoDataFrame(
        pd.concat(bnd_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326"
    ).drop_duplicates(subset=["osm_id", "boundary_type"], keep="first")
    _atomic_write_gpkg(merged_bnd.reset_index(drop=True), output_paths["boundaries"])

    # 4. Aerodromes: canonical VMMC Runway 16/34 & Outer Harbour Heliport + Overpass aeroways
    canonical_aero = _build_canonical_aerodromes_gdf()
    aero_parts = [g for g in (canonical_aero, ov_aero) if not g.empty]
    merged_aero = gpd.GeoDataFrame(
        pd.concat(aero_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326"
    ).drop_duplicates(subset=["facility_code"], keep="first")
    _atomic_write_gpkg(merged_aero.reset_index(drop=True), output_paths["aerodromes"])

    # 5. Cross-border corridor POIs: canonical anchor nodes + local/Overpass logistics & civic POIs
    canonical_pois = gpd.GeoDataFrame(
        [
            {
                "poi_id": item["poi_id"],
                "name": item["name"],
                "category": item["category"],
                "source": "canonical_corridor_anchor",
            }
            for item in CANONICAL_CORRIDOR_POIS
        ],
        geometry=[Point(item["lon"], item["lat"]) for item in CANONICAL_CORRIDOR_POIS],
        crs="EPSG:4326",
    )
    poi_parts = [g for g in (canonical_pois, ov_poi, local_poi) if not g.empty]
    merged_poi = gpd.GeoDataFrame(
        pd.concat(poi_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326"
    ).drop_duplicates(subset=["poi_id"], keep="first")
    _atomic_write_gpkg(merged_poi.reset_index(drop=True), output_paths["pois"])

    return output_paths


__all__ = [
    "CANONICAL_CORRIDOR_POIS",
    "DEFAULT_OVERPASS_MIRRORS",
    "OPEN_METEO_ARCHIVE_URL",
    "OPEN_METEO_END_DATE",
    "OPEN_METEO_HOURLY_VARS",
    "OPEN_METEO_START_DATE",
    "OPEN_METEO_TIMEZONE",
    "WEATHER_STATIONS",
    "fetch_hengqin_macao_layers",
    "parse_osm_height_m",
]
