"""Hengqin-Macao H3 Res-8 x 3-band 3D corridor grid (`EPSG:32649`) & wind field standardizer."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from airspace_grid.config import (
    HENGQIN_ALT_BANDS_M,
    HENGQIN_H3_RES,
    HENGQIN_MACAO_BBOX,
    HENGQIN_MACAO_CRS,
)

KMH_TO_MS: float = 1.0 / 3.6
VMMC_RUNWAY_HEADING_DEG: float = 164.0
LOTUS_CORRIDOR_HEADING_DEG: float = 78.0

# Canonical AIP Macao VMMC Runway 16/34 thresholds & Outer Harbour Heliport (WGS-84 lon, lat)
_VMMC_RWY_16_34_LONLAT: tuple[tuple[float, float], tuple[float, float]] = (
    (113.5866, 22.1636),
    (113.5964, 22.1356),
)
_OUTER_HARBOUR_HELIPORT_LONLAT: tuple[float, float] = (113.5592, 22.1965)

# Cross-border O-D corridor spine: UM Hengqin -> Hengqin Port -> Lotus Bridge -> Cotai -> MUST
_CROSS_BORDER_SPINE_LONLAT: tuple[tuple[float, float], ...] = (
    (113.5463, 22.1258),
    (113.5461, 22.1389),
    (113.5525, 22.1404),
    (113.5645, 22.1435),
    (113.5686, 22.1506),
)


def _tiered_vmmc_ceiling_from_dist_m(dist_m: np.ndarray) -> np.ndarray:
    """ICAO Annex 14 / LAANC-style monotone tiered approach ceiling (`0 / 60 / 120 / 300 m`)."""
    out = np.full(dist_m.shape, 300.0, dtype=np.float64)
    out = np.where(dist_m <= 2850.0, 120.0, out)
    out = np.where(dist_m <= 1550.0, 60.0, out)
    out = np.where(dist_m <= 650.0, 0.0, out)
    return out


def build_hengqin_macao_h3_grid(
    raw_dir: Path,
    *,
    bbox: tuple[float, float, float, float] = HENGQIN_MACAO_BBOX,
    h3_res: int = HENGQIN_H3_RES,
    alt_bands_m: tuple[tuple[float, float], ...] = HENGQIN_ALT_BANDS_M,
    target_crs: str = HENGQIN_MACAO_CRS,
) -> gpd.GeoDataFrame:
    """Build `EPSG:32649` H3 Res-8 x 3-band 3D grid with VMMC ceilings, obstacles & corridors."""
    raw_path = Path(raw_dir)
    lon_min, lat_min, lon_max, lat_max = bbox

    bbox_poly = h3.LatLngPoly(
        [
            (lat_min, lon_min),
            (lat_min, lon_max),
            (lat_max, lon_max),
            (lat_max, lon_min),
        ]
    )
    h3_cells = sorted(h3.polygon_to_cells(bbox_poly, h3_res))
    if not h3_cells:
        raise RuntimeError(f"No H3 res-{h3_res} cells generated for bbox={bbox}")

    hex_polys_wgs84: list[Polygon] = []
    cent_lats: list[float] = []
    cent_lons: list[float] = []
    for cid in h3_cells:
        boundary_latlon = h3.cell_to_boundary(cid)
        ring_lonlat = [(float(lon), float(lat)) for lat, lon in boundary_latlon]
        if ring_lonlat[0] != ring_lonlat[-1]:
            ring_lonlat.append(ring_lonlat[0])
        hex_polys_wgs84.append(Polygon(ring_lonlat))
        clat, clon = h3.cell_to_latlng(cid)
        cent_lats.append(float(clat))
        cent_lons.append(float(clon))

    hex_2d = gpd.GeoDataFrame(
        {
            "h3_cell_id": h3_cells,
            "centroid_lat": np.asarray(cent_lats, dtype=np.float64),
            "centroid_lon": np.asarray(cent_lons, dtype=np.float64),
        },
        geometry=hex_polys_wgs84,
        crs="EPSG:4326",
    ).to_crs(target_crs)

    centroids_metric = hex_2d.geometry.centroid
    hex_2d["centroid_x_m"] = centroids_metric.x.to_numpy(dtype=np.float64)
    hex_2d["centroid_y_m"] = centroids_metric.y.to_numpy(dtype=np.float64)
    hex_2d["cell_area_km2"] = (hex_2d.geometry.area / 1e6).to_numpy(dtype=np.float64)

    # Canonical VMMC Runway 16/34 centerline & Outer Harbour Heliport in EPSG:32649
    ref_gdf = gpd.GeoDataFrame(
        {"ref": ["rwy", "heli", "spine"]},
        geometry=[
            LineString(list(_VMMC_RWY_16_34_LONLAT)),
            Point(*_OUTER_HARBOUR_HELIPORT_LONLAT),
            LineString(list(_CROSS_BORDER_SPINE_LONLAT)),
        ],
        crs="EPSG:4326",
    ).to_crs(target_crs)
    rwy_metric = ref_gdf.geometry.iloc[0]
    heli_metric = ref_gdf.geometry.iloc[1]
    spine_metric = ref_gdf.geometry.iloc[2]

    rwy_dist_m = centroids_metric.distance(rwy_metric).to_numpy(dtype=np.float64)
    heli_dist_m = centroids_metric.distance(heli_metric).to_numpy(dtype=np.float64)
    corridor_dist_m = centroids_metric.distance(spine_metric).to_numpy(dtype=np.float64)

    vmmc_ceiling_m = _tiered_vmmc_ceiling_from_dist_m(rwy_dist_m)
    in_heli_excl = heli_dist_m <= 650.0
    heli_ceiling_m = np.where(in_heli_excl, 0.0, np.where(heli_dist_m <= 1200.0, 60.0, 300.0))
    static_ceiling_m = np.minimum(vmmc_ceiling_m, heli_ceiling_m)

    hex_2d["vmmc_runway_dist_m"] = rwy_dist_m
    hex_2d["vmmc_ceiling_m"] = vmmc_ceiling_m
    hex_2d["heliport_dist_m"] = heli_dist_m
    hex_2d["in_heliport_exclusion"] = in_heli_excl
    hex_2d["heliport_ceiling_m"] = heli_ceiling_m
    hex_2d["static_ceiling_m"] = static_ceiling_m
    hex_2d["corridor_dist_m"] = corridor_dist_m

    # Compute H3 1-ring static ceiling cliff gradient (m)
    ceil_map = dict(zip(h3_cells, static_ceiling_m.tolist(), strict=False))
    cliff_vals: list[float] = []
    for cid, c_val in zip(h3_cells, static_ceiling_m.tolist(), strict=False):
        nbrs = [n for n in h3.grid_disk(cid, 1) if n != cid and n in ceil_map]
        cliff_vals.append(max((abs(c_val - ceil_map[n]) for n in nbrs), default=0.0))
    hex_2d["static_ceiling_cliff_m"] = np.asarray(cliff_vals, dtype=np.float64)

    # Spatial join with OSM building footprints & heights
    bldg_path = raw_path / "hengqin_macao_buildings.gpkg"
    n_hex = len(hex_2d)
    bldg_counts = np.zeros(n_hex, dtype=np.int32)
    bldg_area_share = np.zeros(n_hex, dtype=np.float64)
    mean_bldg_h = np.zeros(n_hex, dtype=np.float64)
    max_bldg_h = np.zeros(n_hex, dtype=np.float64)

    if bldg_path.is_file():
        bldg_gdf = gpd.read_file(bldg_path)
        if not bldg_gdf.empty:
            bldg_gdf = (
                bldg_gdf.to_crs(target_crs)
                if bldg_gdf.crs is not None
                else bldg_gdf.set_crs("EPSG:4326").to_crs(target_crs)
            )
            bldg_gdf["height_num"] = pd.to_numeric(bldg_gdf.get("height_m"), errors="coerce")
            bldg_gdf["bldg_area_m2"] = bldg_gdf.geometry.area

            joined = gpd.sjoin(
                hex_2d[["h3_cell_id", "geometry"]].reset_index(names="hex_idx"),
                bldg_gdf[["height_num", "bldg_area_m2", "geometry"]],
                how="inner",
                predicate="intersects",
            )
            if not joined.empty:
                hex_areas_m2 = hex_2d.geometry.area.to_numpy(dtype=np.float64)
                for h_idx, grp in joined.groupby("hex_idx", sort=False):
                    hi = int(h_idx)
                    bldg_counts[hi] = int(len(grp))
                    area_ratio = float(grp["bldg_area_m2"].sum()) / max(hex_areas_m2[hi], 1.0)
                    bldg_area_share[hi] = min(1.0, area_ratio)
                    valid_h = grp["height_num"].dropna()
                    if len(valid_h) > 0:
                        mean_bldg_h[hi] = float(valid_h.mean())
                        max_bldg_h[hi] = float(valid_h.max())
                    else:
                        # Unlabelled low-rise urban structures default to 10 m mean / 12 m max
                        mean_bldg_h[hi] = 10.0
                        max_bldg_h[hi] = 12.0

    hex_2d["building_count"] = bldg_counts
    hex_2d["building_footprint_share"] = np.round(bldg_area_share, 5)
    hex_2d["mean_building_height_m"] = np.round(mean_bldg_h, 2)
    hex_2d["max_building_height_m"] = np.round(max_bldg_h, 2)
    hex_2d["roughness_index"] = np.round(
        bldg_area_share * np.log1p(max_bldg_h) + 0.02 * np.log1p(bldg_counts),
        5,
    )

    # Nearest POI lookup if hengqin_macao_pois.gpkg is present
    poi_path = raw_path / "hengqin_macao_pois.gpkg"
    nearest_poi_ids = ["NONE"] * n_hex
    nearest_poi_dists = np.full(n_hex, np.nan, dtype=np.float64)
    if poi_path.is_file():
        poi_gdf = gpd.read_file(poi_path)
        if not poi_gdf.empty:
            poi_gdf = (
                poi_gdf.to_crs(target_crs)
                if poi_gdf.crs is not None
                else poi_gdf.set_crs("EPSG:4326").to_crs(target_crs)
            )
            poi_pts = poi_gdf.geometry.centroid.tolist()
            poi_labels = poi_gdf.get("poi_id", pd.Series(range(len(poi_gdf)))).astype(str).tolist()
            for idx, c_pt in enumerate(centroids_metric):
                dists = [float(c_pt.distance(p)) for p in poi_pts]
                best_i = int(np.argmin(dists))
                nearest_poi_ids[idx] = poi_labels[best_i]
                nearest_poi_dists[idx] = round(dists[best_i], 2)

    hex_2d["nearest_poi_id"] = nearest_poi_ids
    hex_2d["nearest_poi_dist_m"] = nearest_poi_dists

    # Governance zones: East VMMC LAANC vs Heliport exclusion vs West/Central cross-border corridor
    in_corridor = (corridor_dist_m <= 1250.0) & (~in_heli_excl) & (vmmc_ceiling_m >= 120.0)
    gov_zones: list[str] = []
    for is_heli, is_corr, r_dist, clon in zip(
        in_heli_excl.tolist(),
        in_corridor.tolist(),
        rwy_dist_m.tolist(),
        hex_2d["centroid_lon"].tolist(),
        strict=False,
    ):
        if is_heli:
            gov_zones.append("HELIPORT_EXCLUSION")
        elif r_dist <= 2850.0 or (clon >= 113.576 and not is_corr):
            gov_zones.append("EAST_VMMC_CONTROL")
        elif is_corr:
            gov_zones.append("WEST_CENTRAL_CROSS_BORDER_CORRIDOR")
        else:
            gov_zones.append("WEST_HENGQIN_MACAO_GENERAL")

    hex_2d["in_cross_border_corridor"] = in_corridor
    hex_2d["governance_zone"] = gov_zones

    # Expand 2D H3 hexagons across the 3 vertical low-altitude bands
    band_frames: list[gpd.GeoDataFrame] = []
    for b_idx, (z_lo, z_hi) in enumerate(alt_bands_m):
        layer = hex_2d.copy()
        layer.insert(0, "grid_cell_id", [f"{cid}_B{b_idx + 1}" for cid in layer["h3_cell_id"]])
        layer.insert(2, "band_idx", int(b_idx))
        layer.insert(3, "band_label", f"B{b_idx + 1}_{int(z_lo)}_{int(z_hi)}m")
        layer.insert(4, "z_low_m", float(z_lo))
        layer.insert(5, "z_high_m", float(z_hi))

        # Tier-1 static clearance: ceiling permits band top and 15 m obstacle margin holds
        clears_ceiling = layer["static_ceiling_m"].to_numpy() >= z_hi
        clears_obstacles = (layer["max_building_height_m"].to_numpy() + 15.0) < z_hi
        layer["is_tier1_authorized"] = (clears_ceiling & clears_obstacles).astype(bool)
        band_frames.append(layer)

    full_3d_gdf = gpd.GeoDataFrame(
        pd.concat(band_frames, ignore_index=True),
        geometry="geometry",
        crs=target_crs,
    )
    return full_3d_gdf.sort_values(["h3_cell_id", "band_idx"], kind="mergesort").reset_index(
        drop=True
    )


def build_hengqin_macao_wind_hourly(raw_dir: Path) -> pd.DataFrame:
    """Convert raw Open-Meteo hourly `km/h` wind archive into standardized `m/s` corridor wind."""
    weather_path = Path(raw_dir) / "hengqin_macao_weather_hourly.parquet"
    if not weather_path.is_file():
        raise FileNotFoundError(f"Missing Hengqin-Macao hourly wind parquet: {weather_path}")

    df = pd.read_parquet(weather_path).copy()
    df["timestamp_local"] = pd.to_datetime(df["timestamp_local"])
    df = df.sort_values(["station_id", "timestamp_local"], kind="mergesort").reset_index(drop=True)

    w10_ms = pd.to_numeric(df["wind_speed_10m"], errors="coerce").fillna(0.0).to_numpy() * KMH_TO_MS
    w100_ms = (
        pd.to_numeric(df["wind_speed_100m"], errors="coerce").fillna(0.0).to_numpy() * KMH_TO_MS
    )
    gust10_ms = (
        pd.to_numeric(df["wind_gusts_10m"], errors="coerce").fillna(0.0).to_numpy() * KMH_TO_MS
    )
    wdir_deg = pd.to_numeric(df["wind_direction_100m"], errors="coerce").fillna(0.0).to_numpy()

    vmmc_delta = np.radians(wdir_deg - VMMC_RUNWAY_HEADING_DEG)
    corr_delta = np.radians(wdir_deg - LOTUS_CORRIDOR_HEADING_DEG)

    df["wind_speed_10m_ms"] = w10_ms.astype(np.float32)
    df["wind_speed_100m_ms"] = w100_ms.astype(np.float32)
    df["wind_gusts_10m_ms"] = np.maximum(w10_ms, gust10_ms).astype(np.float32)
    df["vertical_wind_shear_ms"] = np.abs(w100_ms - w10_ms).astype(np.float32)
    df["vmmc_crosswind_100m_ms"] = np.abs(w100_ms * np.sin(vmmc_delta)).astype(np.float32)
    df["corridor_along_100m_ms"] = (w100_ms * np.cos(corr_delta)).astype(np.float32)
    df["corridor_crosswind_100m_ms"] = np.abs(w100_ms * np.sin(corr_delta)).astype(np.float32)

    months = df["timestamp_local"].dt.month.to_numpy(dtype=np.int16)
    df["month"] = months
    regimes = np.where(
        np.isin(months, [11, 12, 1, 2, 3]),
        "WINTER_NE_MONSOON",
        np.where(np.isin(months, [5, 6, 7, 8, 9]), "SUMMER_TYPHOON_GUST", "TRANSITION"),
    )
    df["season_regime"] = regimes
    return df
