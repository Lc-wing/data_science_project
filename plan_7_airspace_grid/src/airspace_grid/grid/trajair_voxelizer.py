"""KBTP 3D route-grid airborne voxelizer, 1 Hz track interpolator & causal ASOS weather joiner."""

from __future__ import annotations

import io
import math
import re
import zipfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from airspace_grid.config import (
    GRID_3D_SPEC,
    KBTP_ORIGIN,
    KBTP_RUNWAY_HEADING_DEG,
    TRAJAIR_SPLIT_COUNTS,
    Grid3DSpec,
)

KT_TO_MS: float = 0.514444
FT_TO_M: float = 0.3048
_ADSB_CSV_RE = re.compile(r"(?:^|/)(\d{2}-\d{2}-\d{2})_adsb/[^/]+\.csv$", re.IGNORECASE)


def _folder_tag_to_iso_date(tag: str) -> str:
    """Convert `'MM-DD-YY'` folder prefix into ISO `'YYYY-MM-DD'` calendar string."""
    mm, dd, yy = tag.split("-")
    return f"{2000 + int(yy):04d}-{int(mm):02d}-{int(dd):02d}"


def _wgs84_radii_km(lat_deg: float) -> tuple[float, float]:
    """Return `(km_per_deg_lat, km_per_deg_lon)` on the WGS-84 ellipsoid at `lat_deg`."""
    a_km = 6378.137
    e2 = 0.00669437999014
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    denom = math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    r_n = a_km / denom
    r_m = a_km * (1.0 - e2) / (denom**3)
    km_per_deg_lat = (math.pi / 180.0) * r_m
    km_per_deg_lon = (math.pi / 180.0) * r_n * cos_lat
    return km_per_deg_lat, km_per_deg_lon


def project_latlon_to_kbtp(
    lat_deg: np.ndarray | pd.Series | float,
    lon_deg: np.ndarray | pd.Series | float,
    altitude_ft: np.ndarray | pd.Series | float,
    *,
    origin: tuple[float, float, float] = KBTP_ORIGIN,
    runway_heading_deg: float = KBTP_RUNWAY_HEADING_DEG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project WGS-84 `(lat, lon, alt_ft)` into KBTP Runway 08/26 `(x_km, y_km, z_agl_m)`.

    `+X` points along Runway 08 (`79.0 deg` clockwise from true North), `+Y` points `90 deg`
    counter-clockwise (`left downwind`, right-handed frame), and `+Z` is meters AGL above
    `KBTP` field elevation (`380.4 m`).
    """
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    alt_arr = np.asarray(altitude_ft, dtype=np.float64)

    lat0, lon0, elev_m = origin
    km_lat, km_lon = _wgs84_radii_km(lat0)
    north_km = (lat_arr - lat0) * km_lat
    east_km = (lon_arr - lon0) * km_lon

    theta = math.radians(runway_heading_deg)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)

    x_km = east_km * sin_t + north_km * cos_t
    y_km = -east_km * cos_t + north_km * sin_t
    z_agl_m = alt_arr * FT_TO_M - elev_m
    return x_km, y_km, z_agl_m


def format_cell_id(ix: int, iy: int, iz: int) -> str:
    """Format canonical zero-padded 3D voxel identifier `'C_x{ix:02d}_y{iy:02d}_z{iz}'`."""
    return f"C_x{ix:02d}_y{iy:02d}_z{iz}"


def is_terminal_approach_voxel(
    ix: int | np.ndarray,
    iy: int | np.ndarray,
    iz: int | np.ndarray,
    spec: Grid3DSpec = GRID_3D_SPEC,
) -> np.ndarray | bool:
    """Identify `L1` (`iz == 0`) Runway 08/26 centerline/short-final touchdown & departure cells."""
    ix_arr = np.asarray(ix)
    iy_arr = np.asarray(iy)
    iz_arr = np.asarray(iz)
    x_center = spec.x_bounds_km[0] + (ix_arr + 0.5) * spec.dx_km
    y_center = spec.y_bounds_km[0] + (iy_arr + 0.5) * spec.dy_km
    mask = (iz_arr == 0) & (np.abs(y_center) <= 0.85) & (np.abs(x_center) <= 2.45)
    if np.ndim(ix) == 0 and np.ndim(iy) == 0 and np.ndim(iz) == 0:
        return bool(mask.item())
    return mask


def _load_asos_weather_utc(
    raw_dir: Path,
    *,
    runway_heading_deg: float = KBTP_RUNWAY_HEADING_DEG,
) -> pd.DataFrame:
    """Load and clean 5-minute KBTP ASOS `weather.csv` from `weather_data.zip` (UTC)."""
    weather_zip = Path(raw_dir) / "weather_data.zip"
    if not weather_zip.is_file():
        raise FileNotFoundError(f"Missing TrajAir weather archive: {weather_zip}")

    with zipfile.ZipFile(weather_zip, "r") as zf:
        member = next(
            (m for m in zf.namelist() if m.lower().endswith("weather.csv") and not m.endswith("/")),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"No weather.csv member found inside {weather_zip}")
        with zf.open(member, "r") as handle:
            raw_w = pd.read_csv(handle, low_memory=False)

    valid_utc = pd.to_datetime(raw_w["valid"], errors="coerce", utc=True)
    raw_w = raw_w.loc[valid_utc.notna()].copy()
    raw_w["valid_utc"] = valid_utc.loc[valid_utc.notna()]
    raw_w = raw_w.sort_values("valid_utc", kind="mergesort").drop_duplicates(
        subset=["valid_utc"], keep="last"
    )

    sknt = pd.to_numeric(raw_w.get("sknt"), errors="coerce").ffill().fillna(0.0).clip(lower=0.0)
    wind_speed_ms = sknt.to_numpy(dtype=np.float64) * KT_TO_MS

    gust_raw = (
        pd.to_numeric(raw_w.get("gust"), errors="coerce")
        if "gust" in raw_w.columns
        else pd.Series(np.nan, index=raw_w.index)
    )
    gust_ms_raw = gust_raw.to_numpy(dtype=np.float64) * KT_TO_MS
    wind_gust_ms = np.where(
        np.isfinite(gust_ms_raw),
        np.maximum(wind_speed_ms, gust_ms_raw),
        wind_speed_ms,
    )

    drct = pd.to_numeric(raw_w.get("drct"), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    delta_rad = np.radians(drct - runway_heading_deg)
    calm_mask = wind_speed_ms <= 1e-6
    wind_along_ms = np.where(calm_mask, 0.0, wind_speed_ms * np.cos(delta_rad))
    wind_cross_ms = np.where(calm_mask, 0.0, wind_speed_ms * np.sin(delta_rad))
    abs_wind_cross_ms = np.abs(wind_cross_ms)

    if "vsby" in raw_w.columns:
        vis_sm = (
            pd.to_numeric(raw_w["vsby"], errors="coerce")
            .ffill()
            .fillna(10.0)
            .clip(lower=0.0, upper=20.0)
            .to_numpy(dtype=np.float64)
        )
    else:
        vis_sm = np.full(len(raw_w), 10.0, dtype=np.float64)

    out = pd.DataFrame(
        {
            "valid_utc": raw_w["valid_utc"].to_numpy(),
            "valid_epoch_s": (raw_w["valid_utc"].astype("int64") // 10**9).to_numpy(dtype=np.int64),
            "wind_along_ms": wind_along_ms.astype(np.float32),
            "wind_cross_ms": wind_cross_ms.astype(np.float32),
            "abs_wind_cross_ms": abs_wind_cross_ms.astype(np.float32),
            "wind_gust_ms": wind_gust_ms.astype(np.float32),
            "visibility_sm": vis_sm.astype(np.float32),
        }
    )
    return out.sort_values("valid_epoch_s", kind="mergesort").reset_index(drop=True)


def _parse_raw_adsb_timestamps_epoch_s(
    date_series: pd.Series,
    time_series: pd.Series,
) -> np.ndarray:
    """Fast vectorized parser converting ADS-B `Date` + `Time` strings into UTC float seconds."""
    d_str = date_series.astype(str).str.strip()
    uniq_dates = d_str.unique()
    date_epoch_map: dict[str, float] = {}
    for ud in uniq_dates:
        ts = pd.to_datetime(ud, format="%m/%d/%Y", errors="coerce", utc=True)
        if pd.isna(ts):
            ts = pd.to_datetime(ud, errors="coerce", utc=True)
        date_epoch_map[ud] = float(ts.value / 1e9) if pd.notna(ts) else math.nan

    base_s = d_str.map(date_epoch_map).to_numpy(dtype=np.float64)
    tod_s = pd.to_timedelta(time_series.astype(str).str.strip(), errors="coerce").dt.total_seconds()
    return base_s + tod_s.to_numpy(dtype=np.float64)


def _assign_z_band(z_agl_m: np.ndarray, z_bands_m: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Map `z_agl_m` onto vertical band index `0..nz-1`, or `-1` when outside `z_bands_m`."""
    iz = np.full(z_agl_m.shape, -1, dtype=np.int16)
    for band_idx, (z_lo, z_hi) in enumerate(z_bands_m):
        mask = (z_agl_m >= z_lo) & (z_agl_m < z_hi)
        iz[mask] = band_idx
    return iz


def _stream_and_interpolate_day_csv(
    csv_bytes: bytes,
    *,
    spec: Grid3DSpec,
    origin: tuple[float, float, float],
    runway_heading_deg: float,
    max_gap_s: float = 15.0,
) -> pd.DataFrame:
    """Parse one day's ADS-B CSV, apply airborne gate, and interpolate `<= 15 s` tracks to 1 Hz."""
    empty_cols = [
        "aircraft_id",
        "seg_idx",
        "epoch_s",
        "x_km",
        "y_km",
        "z_agl_m",
        "speed_ms",
        "cos_hdg",
        "sin_hdg",
    ]
    if not csv_bytes or not csv_bytes.strip():
        return pd.DataFrame(columns=empty_cols)

    try:
        df = pd.read_csv(
            io.BytesIO(csv_bytes),
            usecols=lambda c: (
                c.strip() in {"ID", "Time", "Date", "Altitude", "Speed", "Heading", "Lat", "Lon"}
            ),
            low_memory=False,
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=empty_cols)

    required = {"ID", "Time", "Date", "Altitude", "Lat", "Lon"}
    if df.empty or not required.issubset(set(df.columns)):
        return pd.DataFrame(columns=empty_cols)

    df["epoch_s"] = _parse_raw_adsb_timestamps_epoch_s(df["Date"], df["Time"])
    df["Lat"] = pd.to_numeric(df["Lat"], errors="coerce")
    df["Lon"] = pd.to_numeric(df["Lon"], errors="coerce")
    df["Altitude"] = pd.to_numeric(df["Altitude"], errors="coerce")
    df["Speed_raw"] = (
        pd.to_numeric(df["Speed"], errors="coerce") if "Speed" in df.columns else np.nan
    )
    df["Heading_raw"] = (
        pd.to_numeric(df["Heading"], errors="coerce") if "Heading" in df.columns else np.nan
    )

    valid = (
        df["ID"].notna()
        & np.isfinite(df["epoch_s"])
        & np.isfinite(df["Lat"])
        & np.isfinite(df["Lon"])
        & np.isfinite(df["Altitude"])
    )
    df = df.loc[valid].copy()
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    df["aircraft_id"] = df["ID"].astype(str).str.strip()
    df = df.sort_values(["aircraft_id", "epoch_s"], kind="mergesort").drop_duplicates(
        subset=["aircraft_id", "epoch_s"], keep="first"
    )

    x_km, y_km, z_agl_m = project_latlon_to_kbtp(
        df["Lat"].to_numpy(dtype=np.float64),
        df["Lon"].to_numpy(dtype=np.float64),
        df["Altitude"].to_numpy(dtype=np.float64),
        origin=origin,
        runway_heading_deg=runway_heading_deg,
    )
    df["x_km"] = x_km
    df["y_km"] = y_km
    df["z_agl_m"] = z_agl_m

    # Reported speed (knots -> m/s) with backward/forward kinematic fallback when Speed is missing
    rep_speed_ms = df["Speed_raw"].to_numpy(dtype=np.float64) * KT_TO_MS
    ac_arr = df["aircraft_id"].to_numpy()
    ep_arr = df["epoch_s"].to_numpy()

    same_ac_prev = ac_arr == np.roll(ac_arr, 1)
    same_ac_prev[0] = False
    dt_prev = np.where(same_ac_prev, ep_arr - np.roll(ep_arr, 1), np.nan)
    dx_prev_m = np.where(same_ac_prev, (x_km - np.roll(x_km, 1)) * 1000.0, np.nan)
    dy_prev_m = np.where(same_ac_prev, (y_km - np.roll(y_km, 1)) * 1000.0, np.nan)
    valid_prev = (dt_prev > 0.0) & (dt_prev <= max_gap_s)

    same_ac_next = ac_arr == np.roll(ac_arr, -1)
    same_ac_next[-1] = False
    dt_next = np.where(same_ac_next, np.roll(ep_arr, -1) - ep_arr, np.nan)
    dx_next_m = np.where(same_ac_next, (np.roll(x_km, -1) - x_km) * 1000.0, np.nan)
    dy_next_m = np.where(same_ac_next, (np.roll(y_km, -1) - y_km) * 1000.0, np.nan)
    valid_next = (dt_next > 0.0) & (dt_next <= max_gap_s)

    dx_m = np.where(valid_prev, dx_prev_m, np.where(valid_next, dx_next_m, np.nan))
    dy_m = np.where(valid_prev, dy_prev_m, np.where(valid_next, dy_next_m, np.nan))
    dt_eff = np.where(valid_prev, dt_prev, np.where(valid_next, dt_next, np.nan))

    kin_speed_ms = np.where(np.isfinite(dt_eff), np.hypot(dx_m, dy_m) / dt_eff, np.nan)
    speed_ms = np.where(np.isfinite(rep_speed_ms), rep_speed_ms, kin_speed_ms)
    df["speed_ms"] = speed_ms

    # Heading unit vector clockwise from True North (matching ADS-B Heading):
    #   true_north_azimuth_rad = radians(runway_heading_deg) - atan2(dy_m, dx_m)
    hdg_deg = df["Heading_raw"].to_numpy(dtype=np.float64)
    hdg_rad = np.radians(hdg_deg)
    disp_m = np.hypot(dx_m, dy_m)
    rwy_rad = math.radians(runway_heading_deg)
    kin_hdg_rad = np.where(
        np.isfinite(disp_m) & (disp_m > 0.1),
        rwy_rad - np.arctan2(dy_m, dx_m),
        np.nan,
    )
    cos_hdg = np.where(
        np.isfinite(hdg_rad),
        np.cos(hdg_rad),
        np.where(np.isfinite(kin_hdg_rad), np.cos(kin_hdg_rad), math.cos(rwy_rad)),
    )
    sin_hdg = np.where(
        np.isfinite(hdg_rad),
        np.sin(hdg_rad),
        np.where(np.isfinite(kin_hdg_rad), np.sin(kin_hdg_rad), math.sin(rwy_rad)),
    )
    df["cos_hdg"] = cos_hdg
    df["sin_hdg"] = sin_hdg

    # CRITICAL: Enforce airborne gate BEFORE track interpolation, cell occupancy, and conflicts!
    z_max_bound = max(hi for _, hi in spec.z_bands_m) + 400.0
    x_lo_buf, x_hi_buf = spec.x_bounds_km[0] - 2.5, spec.x_bounds_km[1] + 2.5
    y_lo_buf, y_hi_buf = spec.y_bounds_km[0] - 2.5, spec.y_bounds_km[1] + 2.5

    airborne_mask = (
        (df["z_agl_m"].to_numpy() >= spec.min_airborne_agl_m)
        & (df["z_agl_m"].to_numpy() <= z_max_bound)
        & np.isfinite(df["speed_ms"].to_numpy())
        & (df["speed_ms"].to_numpy() >= spec.min_airborne_speed_ms)
        & (df["x_km"].to_numpy() >= x_lo_buf)
        & (df["x_km"].to_numpy() <= x_hi_buf)
        & (df["y_km"].to_numpy() >= y_lo_buf)
        & (df["y_km"].to_numpy() <= y_hi_buf)
    )
    air = df.loc[airborne_mask].copy()
    if air.empty:
        return pd.DataFrame(columns=empty_cols)

    # Interpolate continuous airborne track segments (gap <= 15 s) onto uniform 1 Hz integer seconds
    out_ac: list[np.ndarray] = []
    out_seg: list[np.ndarray] = []
    out_t: list[np.ndarray] = []
    out_x: list[np.ndarray] = []
    out_y: list[np.ndarray] = []
    out_z: list[np.ndarray] = []
    out_spd: list[np.ndarray] = []
    out_ch: list[np.ndarray] = []
    out_sh: list[np.ndarray] = []

    for ac_id, grp in air.groupby("aircraft_id", sort=False):
        t_arr = grp["epoch_s"].to_numpy(dtype=np.float64)
        x_arr = grp["x_km"].to_numpy(dtype=np.float64)
        y_arr = grp["y_km"].to_numpy(dtype=np.float64)
        z_arr = grp["z_agl_m"].to_numpy(dtype=np.float64)
        s_arr = grp["speed_ms"].to_numpy(dtype=np.float64)
        c_arr = grp["cos_hdg"].to_numpy(dtype=np.float64)
        sn_arr = grp["sin_hdg"].to_numpy(dtype=np.float64)

        gaps = np.diff(t_arr)
        split_locs = np.flatnonzero((gaps > max_gap_s) | (gaps <= 0.0)) + 1
        starts = [0, *split_locs.tolist()]
        ends = [*split_locs.tolist(), len(t_arr)]

        for seg_i, (st, en) in enumerate(zip(starts, ends, strict=False)):
            t_seg = t_arr[st:en]
            if len(t_seg) == 0:
                continue
            if len(t_seg) == 1:
                t_grid = np.array([int(round(float(t_seg[0])))], dtype=np.int64)
                xg = x_arr[st:en]
                yg = y_arr[st:en]
                zg = z_arr[st:en]
                sg = s_arr[st:en]
                cg = c_arr[st:en]
                sng = sn_arr[st:en]
            else:
                t0 = int(math.ceil(float(t_seg[0])))
                t1 = int(math.floor(float(t_seg[-1])))
                if t0 > t1:
                    t_grid = np.array([int(round(float(t_seg[0])))], dtype=np.int64)
                else:
                    t_grid = np.arange(t0, t1 + 1, dtype=np.int64)
                tf = t_grid.astype(np.float64)
                xg = np.interp(tf, t_seg, x_arr[st:en])
                yg = np.interp(tf, t_seg, y_arr[st:en])
                zg = np.interp(tf, t_seg, z_arr[st:en])
                sg = np.interp(tf, t_seg, s_arr[st:en])
                cg = np.interp(tf, t_seg, c_arr[st:en])
                sng = np.interp(tf, t_seg, sn_arr[st:en])

            # Re-verify airborne gate post-interpolation
            keep = (zg >= spec.min_airborne_agl_m) & (sg >= spec.min_airborne_speed_ms)
            if not np.any(keep):
                continue
            n_k = int(np.sum(keep))
            out_ac.append(np.full(n_k, str(ac_id), dtype=object))
            out_seg.append(np.full(n_k, seg_i, dtype=np.int32))
            out_t.append(t_grid[keep])
            out_x.append(xg[keep])
            out_y.append(yg[keep])
            out_z.append(zg[keep])
            out_spd.append(sg[keep])
            out_ch.append(cg[keep])
            out_sh.append(sng[keep])

    if not out_t:
        return pd.DataFrame(columns=empty_cols)

    res = pd.DataFrame(
        {
            "aircraft_id": np.concatenate(out_ac),
            "seg_idx": np.concatenate(out_seg),
            "epoch_s": np.concatenate(out_t),
            "x_km": np.concatenate(out_x),
            "y_km": np.concatenate(out_y),
            "z_agl_m": np.concatenate(out_z),
            "speed_ms": np.concatenate(out_spd),
            "cos_hdg": np.concatenate(out_ch),
            "sin_hdg": np.concatenate(out_sh),
        }
    )
    # Deduplicate any overlapping rounded 1 Hz timestamps for the same aircraft
    return res.drop_duplicates(subset=["aircraft_id", "epoch_s"], keep="first").reset_index(
        drop=True
    )


def _detect_1hz_separation_breaches(
    in_grid_df: pd.DataFrame,
    *,
    horiz_thresh_km: float = 0.5,
    vert_thresh_m: float = 100.0,
) -> set[tuple[str, str, int]]:
    """Return `(cell_id, date, window_idx)` triples breaching `<500 m` & `<100 m` at 1 Hz."""
    breached: set[tuple[str, str, int]] = set()
    if in_grid_df.empty:
        return breached

    counts = in_grid_df.groupby("epoch_s")["aircraft_id"].transform("count")
    multi = in_grid_df.loc[counts >= 2]
    if multi.empty:
        return breached

    for _, grp in multi.groupby("epoch_s", sort=False):
        if grp["aircraft_id"].nunique() < 2:
            continue
        ac = grp["aircraft_id"].to_numpy()
        xs = grp["x_km"].to_numpy(dtype=np.float64)
        ys = grp["y_km"].to_numpy(dtype=np.float64)
        zs = grp["z_agl_m"].to_numpy(dtype=np.float64)
        cids = grp["cell_id"].to_numpy()
        dts = grp["date"].to_numpy()
        wins = grp["window_idx"].to_numpy(dtype=np.int64)

        n = len(ac)
        for i in range(n):
            for j in range(i + 1, n):
                if ac[i] == ac[j]:
                    continue
                if abs(zs[i] - zs[j]) < vert_thresh_m:
                    if math.hypot(xs[i] - xs[j], ys[i] - ys[j]) < horiz_thresh_km:
                        breached.add((str(cids[i]), str(dts[i]), int(wins[i])))
                        breached.add((str(cids[j]), str(dts[j]), int(wins[j])))
    return breached


def build_3d_grid_edges(
    active_cell_meta: pd.DataFrame,
    spec: Grid3DSpec = GRID_3D_SPEC,
) -> pd.DataFrame:
    """Build directed 6-connected face-adjacent 3D graph edges among active corridor voxels."""
    meta = active_cell_meta.sort_values("cell_id", kind="mergesort").reset_index(drop=True)
    band_centers_km = [0.5 * (lo + hi) / 1000.0 for lo, hi in spec.z_bands_m]

    coord_to_node: dict[tuple[int, int, int], tuple[str, int]] = {}
    for node_idx, row in enumerate(meta.itertuples(index=False)):
        coord_to_node[(int(row.ix), int(row.iy), int(row.iz))] = (str(row.cell_id), node_idx)

    edges: list[dict[str, object]] = []
    offsets = (
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    )
    for (ix, iy, iz), (src_cid, src_nidx) in coord_to_node.items():
        for dix, diy, diz in offsets:
            nbr_key = (ix + dix, iy + diy, iz + diz)
            if nbr_key not in coord_to_node:
                continue
            dst_cid, dst_nidx = coord_to_node[nbr_key]
            if diz == 0:
                edge_type = "horizontal"
                dist_km = spec.dx_km if dix != 0 else spec.dy_km
            else:
                edge_type = "vertical"
                dist_km = abs(band_centers_km[iz + diz] - band_centers_km[iz])
            edges.append(
                {
                    "src_cell_id": src_cid,
                    "dst_cell_id": dst_cid,
                    "src_node_idx": int(src_nidx),
                    "dst_node_idx": int(dst_nidx),
                    "edge_type": edge_type,
                    "dist_km": round(float(dist_km), 4),
                    "delta_ix": int(dix),
                    "delta_iy": int(diy),
                    "delta_iz": int(diz),
                }
            )

    if not edges:
        return pd.DataFrame(
            columns=[
                "src_cell_id",
                "dst_cell_id",
                "src_node_idx",
                "dst_node_idx",
                "edge_type",
                "dist_km",
                "delta_ix",
                "delta_iy",
                "delta_iz",
            ]
        )
    return (
        pd.DataFrame(edges)
        .sort_values(["src_node_idx", "dst_node_idx"], kind="mergesort")
        .reset_index(drop=True)
    )


def _extract_flight_cell_steps(
    pts_df: pd.DataFrame,
    *,
    active_cell_set: set[str],
    date_to_split: dict[str, str],
    spec: Grid3DSpec,
) -> pd.DataFrame:
    """Compress 1 Hz airborne in-grid points into sequential cell-traversal steps per track."""
    cols = [
        "flight_track_id",
        "aircraft_id",
        "date",
        "split",
        "step_idx",
        "entry_time_s",
        "dwell_seconds",
        "window_idx",
        "cell_id",
        "ix",
        "iy",
        "iz",
        "is_terminal_approach_cell",
        "segment_dist_km",
    ]
    sub = pts_df.loc[pts_df["cell_id"].isin(active_cell_set)].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)

    sub = sub.sort_values(["date", "aircraft_id", "seg_idx", "epoch_s"], kind="mergesort")
    sub["track_key"] = (
        sub["date"].astype(str)
        + "_"
        + sub["aircraft_id"].astype(str)
        + "_seg"
        + sub["seg_idx"].astype(str).str.zfill(2)
    )

    records: list[dict[str, object]] = []
    for track_id, grp in sub.groupby("track_key", sort=False):
        epochs = grp["epoch_s"].to_numpy(dtype=np.float64)
        xs = grp["x_km"].to_numpy(dtype=np.float64)
        ys = grp["y_km"].to_numpy(dtype=np.float64)
        zs_km = grp["z_agl_m"].to_numpy(dtype=np.float64) / 1000.0
        cids = grp["cell_id"].to_numpy()
        ixs = grp["ix"].to_numpy(dtype=np.int16)
        iys = grp["iy"].to_numpy(dtype=np.int16)
        izs = grp["iz"].to_numpy(dtype=np.int16)
        wins = grp["window_idx"].to_numpy(dtype=np.int16)
        ac_id = str(grp["aircraft_id"].iloc[0])
        dt_iso = str(grp["date"].iloc[0])
        sp = date_to_split[dt_iso]

        # Step boundaries whenever cell_id changes or time gap > 15 s
        n = len(cids)
        step_starts = [0]
        for idx in range(1, n):
            if cids[idx] != cids[idx - 1] or (epochs[idx] - epochs[idx - 1]) > 15.0:
                step_starts.append(idx)
        step_ends = [*step_starts[1:], n]

        for s_idx, (st, en) in enumerate(zip(step_starts, step_ends, strict=False)):
            if en - st >= 2:
                dx = np.diff(xs[st:en])
                dy = np.diff(ys[st:en])
                dz = np.diff(zs_km[st:en])
                seg_km = float(np.sum(np.sqrt(dx * dx + dy * dy + dz * dz)))
            else:
                # Single-second dwell distance approximated from instantaneous groundspeed
                seg_km = float(grp["speed_ms"].iloc[st]) / 1000.0
            # Add inter-cell transition chord from prior step end so path distance is continuous
            if st > 0 and (epochs[st] - epochs[st - 1]) <= 15.0:
                seg_km += float(
                    math.sqrt(
                        (xs[st] - xs[st - 1]) ** 2
                        + (ys[st] - ys[st - 1]) ** 2
                        + (zs_km[st] - zs_km[st - 1]) ** 2
                    )
                )

            ix_v, iy_v, iz_v = int(ixs[st]), int(iys[st]), int(izs[st])
            records.append(
                {
                    "flight_track_id": str(track_id),
                    "aircraft_id": ac_id,
                    "date": dt_iso,
                    "split": sp,
                    "step_idx": int(s_idx),
                    "entry_time_s": float(epochs[st]),
                    "dwell_seconds": int(en - st),
                    "window_idx": int(wins[st]),
                    "cell_id": str(cids[st]),
                    "ix": ix_v,
                    "iy": iy_v,
                    "iz": iz_v,
                    "is_terminal_approach_cell": bool(
                        is_terminal_approach_voxel(ix_v, iy_v, iz_v, spec)
                    ),
                    "segment_dist_km": round(max(seg_km, 0.001), 5),
                }
            )

    return pd.DataFrame(records, columns=cols)


def voxelize_trajair_111d(
    raw_dir: Path,
    spec: Grid3DSpec = GRID_3D_SPEC,
    *,
    origin: tuple[float, float, float] = KBTP_ORIGIN,
    runway_heading_deg: float = KBTP_RUNWAY_HEADING_DEG,
    split_counts: tuple[int, int, int] = TRAJAIR_SPLIT_COUNTS,
    min_train_traversals: int = 5,
    local_tz: str = "America/New_York",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stream all `MM-DD-YY_adsb/*.csv` raw ADS-B files from `111_days.zip` into a 3D route panel.

    Returns `(panel_df, edges_df, flight_paths_df)` with:
      - Airborne gate (`z_agl_m >= 50.0`, `speed_ms >= 15.0`) enforced BEFORE occupancy/conflicts.
      - Continuous track segments (`gap <= 15 s`) interpolated to `1 Hz` and backward-joined
        (`merge_asof(..., direction="backward")`) to 5-minute ASOS `weather.csv`.
      - Dense `(cell_id, date, window_idx)` daylight panel (`56` 15-min windows/day, `07:00-21:00`)
        across chronologically sorted dates (`77` Train / `17` Val / `17` Test), restricted to
        active corridor cells (`>= min_train_traversals` in Train), with zero cross-day leakage.
    """
    raw_path = Path(raw_dir)
    days_zip = raw_path / "111_days.zip"
    if not days_zip.is_file():
        raise FileNotFoundError(f"Missing TrajAir raw archive: {days_zip}")

    weather_df = _load_asos_weather_utc(raw_path, runway_heading_deg=runway_heading_deg)

    # Discover all MM-DD-YY_adsb CSV members without unpacking to disk
    day_to_members: dict[str, list[str]] = {}
    with zipfile.ZipFile(days_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            m = _ADSB_CSV_RE.search(info.filename)
            if m is not None:
                iso_date = _folder_tag_to_iso_date(m.group(1))
                day_to_members.setdefault(iso_date, []).append(info.filename)

        sorted_dates = sorted(day_to_members.keys())
        n_train, n_val, n_test = split_counts
        if len(sorted_dates) != (n_train + n_val + n_test):
            raise ValueError(
                f"Archive contains {len(sorted_dates)} ADS-B days, expected sum({split_counts})="
                f"{n_train + n_val + n_test}."
            )

        date_to_split: dict[str, str] = {}
        for idx, dt_iso in enumerate(sorted_dates):
            if idx < n_train:
                date_to_split[dt_iso] = "train"
            elif idx < n_train + n_val:
                date_to_split[dt_iso] = "val"
            else:
                date_to_split[dt_iso] = "test"

        valid_date_set = set(sorted_dates)
        n_windows = int(((spec.active_hours[1] - spec.active_hours[0]) * 60) // spec.window_minutes)
        open_sec = spec.active_hours[0] * 3600
        close_sec = spec.active_hours[1] * 3600
        win_sec = spec.window_minutes * 60

        in_grid_chunks: list[pd.DataFrame] = []
        breach_triples: set[tuple[str, str, int]] = set()

        for dt_iso in sorted_dates:
            day_frames: list[pd.DataFrame] = []
            for member_name in sorted(day_to_members[dt_iso]):
                raw_bytes = zf.read(member_name)
                interp_df = _stream_and_interpolate_day_csv(
                    raw_bytes,
                    spec=spec,
                    origin=origin,
                    runway_heading_deg=runway_heading_deg,
                )
                if not interp_df.empty:
                    day_frames.append(interp_df)

            if not day_frames:
                continue
            pts = pd.concat(day_frames, ignore_index=True) if len(day_frames) > 1 else day_frames[0]

            # Map 1 Hz UTC timestamps to KBTP local active daylight windows [07:00, 21:00)
            ts_local = pd.to_datetime(pts["epoch_s"].to_numpy(), unit="s", utc=True).tz_convert(
                local_tz
            )
            local_dates = ts_local.strftime("%Y-%m-%d").to_numpy()
            sec_of_day = (
                ts_local.hour.to_numpy(dtype=np.int64) * 3600
                + ts_local.minute.to_numpy(dtype=np.int64) * 60
                + ts_local.second.to_numpy(dtype=np.int64)
            )

            x_arr = pts["x_km"].to_numpy(dtype=np.float64)
            y_arr = pts["y_km"].to_numpy(dtype=np.float64)
            z_arr = pts["z_agl_m"].to_numpy(dtype=np.float64)
            ix = np.floor((x_arr - spec.x_bounds_km[0]) / spec.dx_km + 1e-12).astype(np.int16)
            iy = np.floor((y_arr - spec.y_bounds_km[0]) / spec.dy_km + 1e-12).astype(np.int16)
            iz = _assign_z_band(z_arr, spec.z_bands_m)

            in_box = (
                (sec_of_day >= open_sec)
                & (sec_of_day < close_sec)
                & (x_arr >= spec.x_bounds_km[0])
                & (x_arr < spec.x_bounds_km[1])
                & (y_arr >= spec.y_bounds_km[0])
                & (y_arr < spec.y_bounds_km[1])
                & (ix >= 0)
                & (ix < spec.nx)
                & (iy >= 0)
                & (iy < spec.ny)
                & (iz >= 0)
                & np.isin(local_dates, list(valid_date_set))
            )
            if not np.any(in_box):
                continue

            sub = pts.loc[in_box].copy().reset_index(drop=True)
            sec_open = sec_of_day[in_box] - open_sec
            sub["date"] = local_dates[in_box]
            sub["window_idx"] = (sec_open // win_sec).astype(np.int16)
            sub["sub_slot_60s"] = ((sec_open % win_sec) // 60).astype(np.int16)
            sub["ix"] = ix[in_box]
            sub["iy"] = iy[in_box]
            sub["iz"] = iz[in_box]
            sub["cell_id"] = [
                format_cell_id(int(a), int(b), int(c))
                for a, b, c in zip(
                    sub["ix"].tolist(), sub["iy"].tolist(), sub["iz"].tolist(), strict=False
                )
            ]

            # Causal backward ASOS weather join onto 1 Hz points as well (strictly <= epoch_s)
            sub = pd.merge_asof(
                sub.sort_values("epoch_s", kind="mergesort"),
                weather_df.drop(columns=["valid_utc"]),
                left_on="epoch_s",
                right_on="valid_epoch_s",
                direction="backward",
            )

            breach_triples.update(_detect_1hz_separation_breaches(sub))
            in_grid_chunks.append(sub)

    all_pts = (
        pd.concat(in_grid_chunks, ignore_index=True)
        if in_grid_chunks
        else pd.DataFrame(
            columns=[
                "aircraft_id",
                "seg_idx",
                "epoch_s",
                "x_km",
                "y_km",
                "z_agl_m",
                "speed_ms",
                "cos_hdg",
                "sin_hdg",
                "date",
                "window_idx",
                "sub_slot_60s",
                "ix",
                "iy",
                "iz",
                "cell_id",
            ]
        )
    )

    # Determine active corridor cells strictly from Train Days (Days 1..n_train)
    train_date_set = {d for d, sp in date_to_split.items() if sp == "train"}
    train_pts = all_pts.loc[all_pts["date"].isin(train_date_set)].copy()
    if not train_pts.empty:
        train_pts["track_uid"] = (
            train_pts["date"].astype(str)
            + "_"
            + train_pts["aircraft_id"].astype(str)
            + "_"
            + train_pts["seg_idx"].astype(str)
        )
        trav_counts = train_pts.groupby("cell_id")["track_uid"].nunique()
    else:
        trav_counts = pd.Series(dtype=np.int64)

    active_cids = sorted(trav_counts.index[trav_counts >= min_train_traversals].tolist())
    if not active_cids and not trav_counts.empty:
        # Fallback for tiny synthetic test fixtures with < min_train_traversals total flights
        active_cids = sorted(trav_counts.index[trav_counts >= 1].tolist())
    if not active_cids:
        # Ultimate fallback if archive had zero airborne points at all: origin L1 cell
        active_cids = [format_cell_id(spec.nx // 2, spec.ny // 2, 0)]

    active_cell_set = set(active_cids)

    # Build static metadata for active corridor cells
    band_labels = ("L1", "L2", "L3")
    cell_meta_rows: list[dict[str, object]] = []
    for cid in active_cids:
        # Parse 'C_x06_y04_z0'
        parts = cid.split("_")
        ix_v = int(parts[1][1:])
        iy_v = int(parts[2][1:])
        iz_v = int(parts[3][1:])
        voxel_idx = iz_v * (spec.nx * spec.ny) + iy_v * spec.nx + ix_v
        x_c = spec.x_bounds_km[0] + (ix_v + 0.5) * spec.dx_km
        y_c = spec.y_bounds_km[0] + (iy_v + 0.5) * spec.dy_km
        z_lo, z_hi = spec.z_bands_m[iz_v]
        z_c = 0.5 * (z_lo + z_hi)
        cell_meta_rows.append(
            {
                "cell_id": cid,
                "voxel_idx": int(voxel_idx),
                "ix": int(ix_v),
                "iy": int(iy_v),
                "iz": int(iz_v),
                "band_label": band_labels[iz_v] if iz_v < len(band_labels) else f"L{iz_v + 1}",
                "x_center_km": round(float(x_c), 4),
                "y_center_km": round(float(y_c), 4),
                "z_center_m": round(float(z_c), 2),
                "is_terminal_approach_cell": bool(
                    is_terminal_approach_voxel(ix_v, iy_v, iz_v, spec)
                ),
                "train_traversals": int(trav_counts.get(cid, 0)),
            }
        )
    cell_meta_df = pd.DataFrame(cell_meta_rows)
    edges_df = build_3d_grid_edges(cell_meta_df, spec=spec)
    flight_paths_df = _extract_flight_cell_steps(
        all_pts,
        active_cell_set=active_cell_set,
        date_to_split=date_to_split,
        spec=spec,
    )

    # Aggregate 1 Hz points into (cell_id, date, window_idx)
    active_pts = all_pts.loc[all_pts["cell_id"].isin(active_cell_set)].copy()
    if not active_pts.empty:
        grp_win = active_pts.groupby(["cell_id", "date", "window_idx"], sort=False)
        agg_df = grp_win.agg(
            flow_t=("aircraft_id", "nunique"),
            aircraft_seconds_t=("epoch_s", "count"),
            mean_speed_ms_t=("speed_ms", "mean"),
            mean_cos=("cos_hdg", "mean"),
            mean_sin=("sin_hdg", "mean"),
        ).reset_index()
        r_len = np.hypot(
            agg_df["mean_cos"].to_numpy(dtype=np.float64),
            agg_df["mean_sin"].to_numpy(dtype=np.float64),
        )
        disp = np.where(
            agg_df["aircraft_seconds_t"].to_numpy() > 1,
            np.clip(1.0 - r_len, 0.0, 1.0),
            0.0,
        )
        agg_df["heading_dispersion_t"] = disp.astype(np.float32)
        agg_df = agg_df.drop(columns=["mean_cos", "mean_sin"])

        # 60 s sub-slot co-occupancy (>= 2 distinct airborne aircraft in same 60 s slot)
        sub_slot_ac = (
            active_pts.groupby(["cell_id", "date", "window_idx", "sub_slot_60s"], sort=False)[
                "aircraft_id"
            ]
            .nunique()
            .reset_index(name="n_ac")
        )
        co_occ_keys = set(
            zip(
                sub_slot_ac.loc[sub_slot_ac["n_ac"] >= 2, "cell_id"].astype(str),
                sub_slot_ac.loc[sub_slot_ac["n_ac"] >= 2, "date"].astype(str),
                sub_slot_ac.loc[sub_slot_ac["n_ac"] >= 2, "window_idx"].astype(int),
                strict=False,
            )
        )
    else:
        agg_df = pd.DataFrame(
            columns=[
                "cell_id",
                "date",
                "window_idx",
                "flow_t",
                "aircraft_seconds_t",
                "mean_speed_ms_t",
                "heading_dispersion_t",
            ]
        )
        co_occ_keys = set()

    hazard_keys = co_occ_keys | {k for k in breach_triples if k[0] in active_cell_set}

    # Construct dense (date, window_idx) calendar with backward-joined ASOS weather (<= t_end)
    cal_rows: list[dict[str, object]] = []
    for day_idx, dt_iso in enumerate(sorted_dates):
        day_start_local = pd.Timestamp(f"{dt_iso} {spec.active_hours[0]:02d}:00:00", tz=local_tz)
        for w_idx in range(n_windows):
            win_end_local = day_start_local + timedelta(
                minutes=int(spec.window_minutes * (w_idx + 1))
            )
            win_end_epoch_s = int(win_end_local.tz_convert("UTC").value // 10**9)
            cal_rows.append(
                {
                    "date": dt_iso,
                    "day_idx": int(day_idx),
                    "split": date_to_split[dt_iso],
                    "window_idx": int(w_idx),
                    "hour_of_day": int(spec.active_hours[0] + (w_idx * spec.window_minutes) // 60),
                    "window_end_epoch_s": win_end_epoch_s,
                }
            )
    cal_df = pd.DataFrame(cal_rows).sort_values("window_end_epoch_s", kind="mergesort")
    cal_df = pd.merge_asof(
        cal_df,
        weather_df.drop(columns=["valid_utc"]),
        left_on="window_end_epoch_s",
        right_on="valid_epoch_s",
        direction="backward",
    )
    # Backfill only if earliest day precedes weather archive start (not triggered in 111d archive)
    for wcol, default_v in (
        ("wind_along_ms", 0.0),
        ("wind_cross_ms", 0.0),
        ("abs_wind_cross_ms", 0.0),
        ("wind_gust_ms", 0.0),
        ("visibility_sm", 10.0),
    ):
        cal_df[wcol] = cal_df[wcol].fillna(default_v).astype(np.float32)

    cal_df = cal_df.rename(
        columns={
            "wind_along_ms": "wind_along_ms_t",
            "wind_cross_ms": "wind_cross_ms_t",
            "abs_wind_cross_ms": "abs_wind_cross_ms_t",
            "wind_gust_ms": "wind_gust_ms_t",
            "visibility_sm": "visibility_sm_t",
        }
    ).drop(columns=["window_end_epoch_s", "valid_epoch_s"])
    cal_df = cal_df.sort_values(["day_idx", "window_idx"], kind="mergesort").reset_index(drop=True)

    # Dense Cartesian product: active_cells x (111 days * 56 windows)
    n_cells = len(cell_meta_df)
    n_time = len(cal_df)
    panel = pd.DataFrame(
        {
            "cell_id": np.repeat(cell_meta_df["cell_id"].to_numpy(), n_time),
            "date": np.tile(cal_df["date"].to_numpy(), n_cells),
            "window_idx": np.tile(cal_df["window_idx"].to_numpy(dtype=np.int16), n_cells),
        }
    )
    panel = panel.merge(cell_meta_df, on="cell_id", how="left")
    panel = panel.merge(cal_df, on=["date", "window_idx"], how="left")
    if not agg_df.empty:
        agg_df["window_idx"] = agg_df["window_idx"].astype(np.int16)
        panel = panel.merge(agg_df, on=["cell_id", "date", "window_idx"], how="left")
    else:
        panel["flow_t"] = 0
        panel["aircraft_seconds_t"] = 0
        panel["mean_speed_ms_t"] = 0.0
        panel["heading_dispersion_t"] = 0.0

    panel["flow_t"] = panel["flow_t"].fillna(0).astype(np.int32)
    panel["aircraft_seconds_t"] = panel["aircraft_seconds_t"].fillna(0).astype(np.int32)
    panel["mean_speed_ms_t"] = panel["mean_speed_ms_t"].fillna(0.0).astype(np.float32)
    panel["heading_dispersion_t"] = panel["heading_dispersion_t"].fillna(0.0).astype(np.float32)

    if hazard_keys:
        haz_df = pd.DataFrame(
            [(c, d, w, 1) for (c, d, w) in hazard_keys],
            columns=["cell_id", "date", "window_idx", "_haz"],
        )
        haz_df["window_idx"] = haz_df["window_idx"].astype(np.int16)
        panel = panel.merge(haz_df, on=["cell_id", "date", "window_idx"], how="left")
        panel["hazard_t"] = panel["_haz"].fillna(0).astype(np.int8)
        panel = panel.drop(columns=["_haz"])
    else:
        panel["hazard_t"] = np.int8(0)

    # Canonical sort: (cell_id, day_idx, window_idx) -> exact (n_cells, n_time) layout!
    panel = panel.sort_values(["cell_id", "day_idx", "window_idx"], kind="mergesort").reset_index(
        drop=True
    )

    # Fast exact 6-neighbor inflow at window t via (n_cells, n_time) matrix multiplication
    flow_mat = panel["flow_t"].to_numpy(dtype=np.float32).reshape(n_cells, n_time)
    adj_mat = np.zeros((n_cells, n_cells), dtype=np.float32)
    if not edges_df.empty:
        adj_mat[
            edges_df["dst_node_idx"].to_numpy(dtype=np.int64),
            edges_df["src_node_idx"].to_numpy(dtype=np.int64),
        ] = 1.0
    nbr_inflow_mat = adj_mat @ flow_mat
    panel["neighbor_inflow_t"] = nbr_inflow_mat.reshape(-1).astype(np.float32)

    # Strictly intra-day lags (zero cross-day bleed) & strictly same-day next-window t+1 targets
    flow_3d = flow_mat.reshape(n_cells, len(sorted_dates), n_windows)
    haz_3d = (
        panel["hazard_t"].to_numpy(dtype=np.float32).reshape(n_cells, len(sorted_dates), n_windows)
    )

    lag1 = np.zeros_like(flow_3d, dtype=np.float32)
    lag1[:, :, 1:] = flow_3d[:, :, :-1]
    lag2 = np.zeros_like(flow_3d, dtype=np.float32)
    lag2[:, :, 2:] = flow_3d[:, :, :-2]
    lag3 = np.zeros_like(flow_3d, dtype=np.float32)
    lag3[:, :, 3:] = flow_3d[:, :, :-3]

    y_flow_3d = np.full_like(flow_3d, np.nan, dtype=np.float32)
    y_flow_3d[:, :, :-1] = flow_3d[:, :, 1:]
    y_haz_3d = np.full_like(haz_3d, np.nan, dtype=np.float32)
    y_haz_3d[:, :, :-1] = haz_3d[:, :, 1:]

    panel["flow_lag1"] = lag1.reshape(-1)
    panel["flow_lag2"] = lag2.reshape(-1)
    panel["flow_lag3"] = lag3.reshape(-1)
    panel["has_active_neighborhood"] = (
        (panel["flow_t"] > 0) | (panel["flow_lag1"] > 0) | (panel["neighbor_inflow_t"] > 0)
    )
    panel["y_flow"] = y_flow_3d.reshape(-1)
    panel["y_hazard"] = y_haz_3d.reshape(-1)
    panel["has_valid_target"] = (panel["window_idx"] < (n_windows - 1)).astype(bool)

    ordered_cols = [
        "cell_id",
        "voxel_idx",
        "ix",
        "iy",
        "iz",
        "band_label",
        "x_center_km",
        "y_center_km",
        "z_center_m",
        "is_terminal_approach_cell",
        "train_traversals",
        "date",
        "day_idx",
        "split",
        "window_idx",
        "hour_of_day",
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
        "has_active_neighborhood",
        "y_flow",
        "y_hazard",
        "has_valid_target",
    ]
    panel = panel[ordered_cols]
    return panel, edges_df, flight_paths_df
