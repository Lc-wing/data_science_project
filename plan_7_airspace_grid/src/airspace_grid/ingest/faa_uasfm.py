"""FAA UAS Facility Maps (LAANC) nationwide morphology & terminal hub polygon downloader."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from shapely.geometry import shape

from airspace_grid.config import FAA_HUB_AIRPORTS

FAA_UASFM_QUERY_URL: str = (
    "https://services6.arcgis.com/ssFJjBXIUyZDrSYZ/arcgis/rest/services/"
    "FAA_UAS_FacilityMap_Data/FeatureServer/0/query"
)

_ATTR_OUT_FIELDS: str = (
    "OBJECTID,CEILING,LATITUDE,LONGITUDE,ARPT_COUNT,"
    "APT1_FAAID,APT1_ICAO,APT1_NAME,APT1_LAANC,AIRSPACE_1,REGION"
)

_HUB_OUT_FIELDS: str = (
    "OBJECTID,CEILING,UNIT,LATITUDE,LONGITUDE,ARPT_COUNT,"
    "APT1_FAAID,APT1_ICAO,APT1_NAME,APT1_LAANC,"
    "APT2_FAAID,APT3_FAAID,APT4_FAAID,APT5_FAAID,"
    "AIRSPACE_1,REGION"
)

SUMMARY_COLUMNS: list[str] = [
    "airport_faaid",
    "airport_icao",
    "airport_name",
    "region",
    "primary_airspace_class",
    "total_cells",
    "pct_zero_ceiling",
    "mean_ceiling_ft",
    "ceiling_cliff_index",
    "multi_airport_overlap_share",
    "centroid_lat",
    "centroid_lon",
]


def _build_pooled_session(pool_maxsize: int = 16) -> requests.Session:
    """Create a keep-alive `requests.Session` tuned for concurrent ArcGIS pagination."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": "CS482-AirspaceGrid-Research/0.1"})
    adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _arcgis_get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    *,
    retries: int = 3,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Execute a GET query against ArcGIS FeatureServer with retry on transient or JSON errors."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and "error" in payload:
                raise RuntimeError(f"ArcGIS error payload: {payload['error']}")
            if not isinstance(payload, dict):
                raise RuntimeError(f"Unexpected non-dict ArcGIS response: {type(payload)!r}")
            return payload
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"ArcGIS request failed after {retries} attempts: {last_err}") from last_err


def compute_ceiling_cliff_index(
    latitudes: Sequence[float] | np.ndarray,
    longitudes: Sequence[float] | np.ndarray,
    ceilings_ft: Sequence[float] | np.ndarray,
) -> float:
    """Compute mean `|CEILING_u - CEILING_v|` across orthogonal `30"x30"` neighbor pairs.

    Cell centroids in FAA UASFM sit on a uniform `30"` (`1/120` degree) lattice. Relative
    indexing `(coord - coord.min()) * 120.0` eliminates half-cell (`+0.5`) centroid offsets so
    integer `(row, col)` adjacency is exact for both `(k + 0.5)/120` and `k/120` grids.
    Returns `0.0` when fewer than 2 cells or zero orthogonal neighbor pairs exist.
    """
    lats_arr = np.asarray(latitudes, dtype=np.float64)
    lons_arr = np.asarray(longitudes, dtype=np.float64)
    ceil_arr = np.asarray(ceilings_ft, dtype=np.float64)

    valid_mask = np.isfinite(lats_arr) & np.isfinite(lons_arr) & np.isfinite(ceil_arr)
    lats_arr = lats_arr[valid_mask]
    lons_arr = lons_arr[valid_mask]
    ceil_arr = ceil_arr[valid_mask]

    if lats_arr.size < 2:
        return 0.0

    rows = np.rint((lats_arr - lats_arr.min()) * 120.0).astype(np.int64)
    cols = np.rint((lons_arr - lons_arr.min()) * 120.0).astype(np.int64)

    cell_map: dict[tuple[int, int], float] = {}
    for r, c, val in zip(rows.tolist(), cols.tolist(), ceil_arr.tolist(), strict=False):
        key = (r, c)
        existing = cell_map.get(key)
        if existing is None or val < existing:
            cell_map[key] = val

    if len(cell_map) < 2:
        return 0.0

    diffs: list[float] = []
    for (r, c), val in cell_map.items():
        east = cell_map.get((r, c + 1))
        if east is not None:
            diffs.append(abs(val - east))
        north = cell_map.get((r + 1, c))
        if north is not None:
            diffs.append(abs(val - north))

    return float(np.mean(diffs)) if diffs else 0.0


def _first_non_empty_str(series: pd.Series, default: str = "") -> str:
    for val in series:
        if pd.notna(val):
            text = str(val).strip()
            if text:
                return text
    return default


def _modal_airspace_class(series: pd.Series) -> str:
    cleaned = [str(v).strip().upper() for v in series if pd.notna(v) and str(v).strip()]
    if not cleaned:
        return "UNKNOWN"
    counts: dict[str, int] = {}
    for token in cleaned:
        counts[token] = counts.get(token, 0) + 1
    # Sort descending by frequency, tie-breaking alphabetically (B < C < D < E)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def summarize_uasfm_airports(cells_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cell-level FAA UASFM attributes into per-airport LAANC morphology metrics."""
    if cells_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    work = cells_df.copy()
    work["APT1_FAAID"] = work["APT1_FAAID"].fillna("").astype(str).str.strip().str.upper()
    work = work.loc[work["APT1_FAAID"] != ""].copy()
    if "OBJECTID" in work.columns:
        work = work.drop_duplicates(subset=["OBJECTID"], keep="first")

    work["CEILING"] = pd.to_numeric(work["CEILING"], errors="coerce")
    work["LATITUDE"] = pd.to_numeric(work["LATITUDE"], errors="coerce")
    work["LONGITUDE"] = pd.to_numeric(work["LONGITUDE"], errors="coerce")
    if "ARPT_COUNT" in work.columns:
        work["ARPT_COUNT"] = pd.to_numeric(work["ARPT_COUNT"], errors="coerce").fillna(1)
    else:
        work["ARPT_COUNT"] = 1

    work = work.dropna(subset=["CEILING", "LATITUDE", "LONGITUDE"])

    records: list[dict[str, Any]] = []
    for faaid, grp in work.groupby("APT1_FAAID", sort=True):
        ceilings = grp["CEILING"].to_numpy(dtype=np.float64)
        lats = grp["LATITUDE"].to_numpy(dtype=np.float64)
        lons = grp["LONGITUDE"].to_numpy(dtype=np.float64)
        arpt_counts = grp["ARPT_COUNT"].to_numpy(dtype=np.float64)
        n_cells = int(len(grp))

        records.append(
            {
                "airport_faaid": str(faaid),
                "airport_icao": _first_non_empty_str(
                    grp["APT1_ICAO"] if "APT1_ICAO" in grp else pd.Series(dtype=str)
                ),
                "airport_name": _first_non_empty_str(
                    grp["APT1_NAME"] if "APT1_NAME" in grp else pd.Series(dtype=str)
                ),
                "region": _first_non_empty_str(
                    grp["REGION"] if "REGION" in grp else pd.Series(dtype=str)
                ),
                "primary_airspace_class": _modal_airspace_class(
                    grp["AIRSPACE_1"] if "AIRSPACE_1" in grp else pd.Series(dtype=str)
                ),
                "total_cells": n_cells,
                "pct_zero_ceiling": float(np.mean(ceilings == 0.0)),
                "mean_ceiling_ft": float(np.mean(ceilings)),
                "ceiling_cliff_index": compute_ceiling_cliff_index(lats, lons, ceilings),
                "multi_airport_overlap_share": float(np.mean(arpt_counts > 1.0)),
                "centroid_lat": float(np.mean(lats)),
                "centroid_lon": float(np.mean(lons)),
            }
        )

    out = pd.DataFrame(records, columns=SUMMARY_COLUMNS)
    return out.sort_values("airport_faaid", kind="mergesort").reset_index(drop=True)


def _paginate_nationwide_attributes(
    session: requests.Session,
    *,
    query_url: str,
    page_size: int,
    max_workers: int,
) -> pd.DataFrame:
    """Paginate attribute-only UASFM records across all nationwide cells."""
    count_payload = _arcgis_get_json(
        session,
        query_url,
        {"where": "1=1", "returnCountOnly": "true", "f": "json"},
    )
    total_count = int(count_payload.get("count", 0))
    if total_count <= 0:
        return pd.DataFrame()

    offsets = list(range(0, total_count, page_size))

    def _fetch_offset(offset: int) -> list[dict[str, Any]]:
        payload = _arcgis_get_json(
            session,
            query_url,
            {
                "where": "1=1",
                "outFields": _ATTR_OUT_FIELDS,
                "returnGeometry": "false",
                "orderByFields": "OBJECTID",
                "resultRecordCount": page_size,
                "resultOffset": offset,
                "f": "json",
            },
        )
        feats = payload.get("features", [])
        return [f["attributes"] for f in feats if isinstance(f, dict) and "attributes" in f]

    rows: list[dict[str, Any]] = []
    if max_workers > 1 and len(offsets) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_fetch_offset, off): off for off in offsets}
            for fut in as_completed(futures):
                rows.extend(fut.result())
    else:
        for off in offsets:
            rows.extend(_fetch_offset(off))

    df = pd.DataFrame(rows)
    if "OBJECTID" in df.columns:
        df = df.sort_values("OBJECTID", kind="mergesort").drop_duplicates(
            subset=["OBJECTID"], keep="first"
        )
    return df.reset_index(drop=True)


def _paginate_hub_polygons(
    session: requests.Session,
    *,
    query_url: str,
    hub_airports: tuple[str, ...],
    page_size: int,
) -> gpd.GeoDataFrame:
    """Fetch full WGS84 GeoJSON cell polygons for `hub_airports` via paginated queries."""
    clean_hubs = tuple(sorted({h.strip().upper() for h in hub_airports if h.strip()}))
    if not clean_hubs:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    quoted = ",".join(f"'{h}'" for h in clean_hubs)
    where_clause = f"APT1_FAAID IN ({quoted})"

    records: list[dict[str, Any]] = []
    geometries: list[Any] = []
    offset = 0
    while True:
        payload = _arcgis_get_json(
            session,
            query_url,
            {
                "where": where_clause,
                "outFields": _HUB_OUT_FIELDS,
                "returnGeometry": "true",
                "outSR": "4326",
                "orderByFields": "OBJECTID",
                "resultRecordCount": page_size,
                "resultOffset": offset,
                "f": "geojson",
            },
        )
        feats = payload.get("features", [])
        if not feats:
            break
        for feat in feats:
            props = dict(feat.get("properties") or {})
            geom_json = feat.get("geometry")
            if geom_json is None:
                continue
            props["airport_faaid"] = str(props.get("APT1_FAAID") or "").strip().upper()
            props["ceiling_ft"] = props.get("CEILING")
            records.append(props)
            geometries.append(shape(geom_json))
        if len(feats) < page_size:
            break
        offset += page_size

    if not records:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    gdf = gpd.GeoDataFrame(records, geometry=geometries, crs="EPSG:4326")
    if "OBJECTID" in gdf.columns:
        gdf = gdf.sort_values("OBJECTID", kind="mergesort").drop_duplicates(
            subset=["OBJECTID"], keep="first"
        )
    return gdf.reset_index(drop=True)


def fetch_faa_uasfm_summary_and_hubs(
    raw_dir: Path,
    hub_airports: tuple[str, ...] = FAA_HUB_AIRPORTS,
    *,
    session: requests.Session | None = None,
    query_url: str = FAA_UASFM_QUERY_URL,
    page_size: int = 2000,
    max_workers: int = 8,
    force: bool = False,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Download/cache nationwide FAA UASFM airport morphology & hub cell polygons."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    airports_parquet = raw_path / "faa_uasfm_airports.parquet"
    hubs_gpkg = raw_path / "faa_uasfm_hub_grids.gpkg"

    if not force and airports_parquet.is_file() and hubs_gpkg.is_file():
        cached_airports = pd.read_parquet(airports_parquet)
        cached_hubs = gpd.read_file(hubs_gpkg)
        if not cached_airports.empty and not cached_hubs.empty:
            return cached_airports, cached_hubs

    owns_session = session is None
    active_session = session if session is not None else _build_pooled_session(max(8, max_workers))
    try:
        cells_df = _paginate_nationwide_attributes(
            active_session,
            query_url=query_url,
            page_size=page_size,
            max_workers=max_workers,
        )
        airports_df = summarize_uasfm_airports(cells_df)
        hubs_gdf = _paginate_hub_polygons(
            active_session,
            query_url=query_url,
            hub_airports=hub_airports,
            page_size=page_size,
        )
    finally:
        if owns_session:
            active_session.close()

    tmp_parquet = airports_parquet.with_suffix(".parquet.part")
    airports_df.to_parquet(tmp_parquet, index=False)
    tmp_parquet.replace(airports_parquet)

    tmp_gpkg = hubs_gpkg.with_name("faa_uasfm_hub_grids.part.gpkg")
    if tmp_gpkg.exists():
        tmp_gpkg.unlink()
    hubs_gdf.to_file(tmp_gpkg, driver="GPKG")
    tmp_gpkg.replace(hubs_gpkg)

    return airports_df, hubs_gdf


__all__ = [
    "FAA_UASFM_QUERY_URL",
    "SUMMARY_COLUMNS",
    "compute_ceiling_cliff_index",
    "fetch_faa_uasfm_summary_and_hubs",
    "summarize_uasfm_airports",
]
