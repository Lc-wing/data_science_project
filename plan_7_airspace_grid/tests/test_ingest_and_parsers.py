"""Task 2 offline unit tests: multi-source downloaders, normalizers & Day-1 completeness audit."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import openpyxl
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box

from airspace_grid.config import ProjectPaths, sha256_file


class _FakeResponse:
    """Minimal deterministic HTTP response stub supporting JSON, text, and byte streaming."""

    def __init__(
        self,
        payload: bytes | str | dict[str, Any],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        url: str = "https://stub.local/resource",
    ) -> None:
        self.status_code = status_code
        self.url = url
        if isinstance(payload, dict):
            self._bytes = json.dumps(payload).encode("utf-8")
            default_ct = "application/json"
        elif isinstance(payload, str):
            self._bytes = payload.encode("utf-8")
            default_ct = "text/html; charset=utf-8"
        else:
            self._bytes = payload
            default_ct = "application/octet-stream"
        self.headers: dict[str, str] = {
            "Content-Type": default_ct,
            "Content-Length": str(len(self._bytes)),
        }
        if headers:
            self.headers.update(headers)

    @property
    def content(self) -> bytes:
        return self._bytes

    @property
    def text(self) -> str:
        return self._bytes.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self._bytes.decode("utf-8"))

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"HTTP {self.status_code} for {self.url}", response=self)

    def iter_content(self, chunk_size: int = 65536) -> Any:
        for idx in range(0, len(self._bytes), chunk_size):
            yield self._bytes[idx : idx + chunk_size]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _build_xlsx_bytes(
    rows: list[tuple[Any, ...]],
    *,
    sheet_title: str = "Sheet1",
) -> bytes:
    """Serialize a list of row tuples into an in-memory `.xlsx` workbook."""
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = sheet_title
    for row in rows:
        ws.append(list(row))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _build_synthetic_trajair_zips(raw_dir: Path, *, day_count: int = 3) -> None:
    """Create synthetic valid `111_days.zip`, `weather_data.zip`, and `README.txt` in `raw_dir`."""
    day_pool = ["09-12-20", "12-05-20", "01-19-21", "04-27-21"]
    days_zip = raw_dir / "111_days.zip"
    with zipfile.ZipFile(days_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx in range(day_count):
            day_tag = day_pool[idx] if idx < len(day_pool) else f"09-{12 + idx:02d}-20"
            mm, dd, yy = day_tag.split("-")
            raw_csv = (
                "ID,Time,Date,Altitude,Speed,Heading,Lat,Lon\n"
                f"11230936,23:10:39.838,{mm}/{dd}/20{yy},1800,45,79,40.7766,-79.9508\n"
                f"11230936,23:10:40.838,{mm}/{dd}/20{yy},1810,46,79,40.7770,-79.9495\n"
            )
            zf.writestr(f"111_days/raw_data/{day_tag}_adsb/1.csv", raw_csv)
            proc_txt = "0 1 0.0 0.0 0.55\n1 1 0.1 0.04 0.56\n"
            zf.writestr(f"111_days/processed_data/train/{idx + 1}.txt", proc_txt)

    weather_zip = raw_dir / "weather_data.zip"
    with zipfile.ZipFile(weather_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        weather_csv = (
            "valid,drct,sknt,gust,p01i\n"
            "2020-09-12 14:00,260,12,18,0.00\n"
            "2020-09-12 14:05,265,13,19,0.00\n"
        )
        zf.writestr("weather_data/weather.csv", weather_csv)

    (raw_dir / "README.txt").write_text(
        "TrajAir synthetic test archive README.\n", encoding="utf-8"
    )


def _build_synthetic_macau_gpkg_zip(target_dir: Path) -> Path:
    """Create a synthetic `macau-latest-free.gpkg.zip` matching Geofabrik Macao layer names."""
    gpkg_tmp = target_dir / "macau.gpkg"
    buildings_gdf = gpd.GeoDataFrame(
        {
            "osm_id": ["1001", "1002"],
            "code": [1500, 1500],
            "fclass": ["building", "building"],
            "name": ["Cotai Tower A", "Macau Ferry Terminal"],
            "type": ["commercial", "transport"],
        },
        geometry=[
            box(113.558, 22.145, 113.560, 22.147),
            box(113.558, 22.195, 113.560, 22.197),
        ],
        crs="EPSG:4326",
    )
    buildings_gdf.to_file(gpkg_tmp, layer="gis_osm_buildings_a_free", driver="GPKG")

    admin_gdf = gpd.GeoDataFrame(
        {
            "osm_id": ["9001"],
            "code": [1100],
            "fclass": ["administrative"],
            "name": ["Macau SAR"],
        },
        geometry=[box(113.530, 22.110, 113.598, 22.218)],
        crs="EPSG:4326",
    )
    admin_gdf.to_file(gpkg_tmp, layer="gis_osm_adminareas_a_free", driver="GPKG")

    pois_gdf = gpd.GeoDataFrame(
        {
            "osm_id": ["5001"],
            "code": [2110],
            "fclass": ["hospital"],
            "name": ["Cotai Medical Center"],
        },
        geometry=[Point(113.565, 22.142)],
        crs="EPSG:4326",
    )
    pois_gdf.to_file(gpkg_tmp, layer="gis_osm_pois_free", driver="GPKG")

    zip_path = target_dir / "macau-latest-free.gpkg.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(gpkg_tmp, arcname="macau.gpkg")
    gpkg_tmp.unlink()
    return zip_path


def test_faa_uasfm_ceiling_cliff_index_math() -> None:
    """Verify `ceiling_cliff_index` & airport morphology summary on synthetic `30"x30"` grids."""
    from airspace_grid.ingest.faa_uasfm import (
        compute_ceiling_cliff_index,
        summarize_uasfm_airports,
    )

    step = 30.0 / 3600.0  # 1/120 deg == 30 arc-seconds
    # Half-cell centroid offset matching real FAA UASFM centroids: (k + 0.5) / 120
    lat0 = (4844 + 0.5) * step
    lon0 = (-9630 + 0.5) * step

    # 2x2 grid:
    # (0,0)=0,   (0,1)=100  -> |0-100| = 100
    # (1,0)=200, (1,1)=400  -> |200-400| = 200
    # Vertical pairs: |0-200|=200, |100-400|=300 -> mean = (100+200+200+300)/4 = 200.0
    lats_2x2 = [lat0, lat0, lat0 + step, lat0 + step]
    lons_2x2 = [lon0, lon0 + step, lon0, lon0 + step]
    ceilings_2x2 = [0, 100, 200, 400]
    assert compute_ceiling_cliff_index(lats_2x2, lons_2x2, ceilings_2x2) == pytest.approx(200.0)

    # Single cell -> 0.0
    assert compute_ceiling_cliff_index([lat0], [lon0], [0]) == 0.0

    # Disconnected non-adjacent cells (separated by 3 * 30" cells) -> 0.0
    assert compute_ceiling_cliff_index([lat0, lat0 + 3 * step], [lon0, lon0], [0, 400]) == 0.0

    # Uniform ceiling -> 0.0
    assert compute_ceiling_cliff_index(lats_2x2, lons_2x2, [300, 300, 300, 300]) == 0.0

    # Airport morphology table schema & values
    cells_df = pd.DataFrame(
        {
            "OBJECTID": [1, 2, 3, 4, 5],
            "APT1_FAAID": ["PIT", "PIT", "PIT", "PIT", "AGC"],
            "APT1_ICAO": ["KPIT", "KPIT", "KPIT", "KPIT", "KAGC"],
            "APT1_NAME": [
                "Pittsburgh Intl",
                "Pittsburgh Intl",
                "Pittsburgh Intl",
                "Pittsburgh Intl",
                "Allegheny County",
            ],
            "REGION": ["Eastern", "Eastern", "Eastern", "Eastern", "Eastern"],
            "AIRSPACE_1": ["B", "B", "B", "C", "D"],
            "CEILING": [0, 100, 200, 400, 0],
            "ARPT_COUNT": [1, 2, 1, 1, 1],
            "LATITUDE": [*lats_2x2, 40.35],
            "LONGITUDE": [*lons_2x2, -79.93],
        }
    )
    summary = summarize_uasfm_airports(cells_df)
    expected_cols = [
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
    assert list(summary.columns) == expected_cols
    assert list(summary["airport_faaid"]) == ["AGC", "PIT"]

    pit = summary.loc[summary["airport_faaid"] == "PIT"].iloc[0]
    assert pit["airport_icao"] == "KPIT"
    assert pit["primary_airspace_class"] == "B"
    assert pit["total_cells"] == 4
    assert pit["pct_zero_ceiling"] == pytest.approx(0.25)
    assert pit["mean_ceiling_ft"] == pytest.approx(175.0)
    assert pit["ceiling_cliff_index"] == pytest.approx(200.0)
    assert pit["multi_airport_overlap_share"] == pytest.approx(0.25)

    agc = summary.loc[summary["airport_faaid"] == "AGC"].iloc[0]
    assert agc["total_cells"] == 1
    assert agc["pct_zero_ceiling"] == pytest.approx(1.0)
    assert agc["ceiling_cliff_index"] == 0.0


def test_fetch_faa_uasfm_summary_and_hubs_paginates_offline(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify multi-page ArcGIS pagination, GeoPackage hub output, and cache idempotency."""
    from airspace_grid.ingest.faa_uasfm import fetch_faa_uasfm_summary_and_hubs

    step = 30.0 / 3600.0
    all_records = [
        {
            "attributes": {
                "OBJECTID": 10,
                "APT1_FAAID": "PIT",
                "APT1_ICAO": "KPIT",
                "APT1_NAME": "Pittsburgh Intl",
                "APT1_LAANC": 1,
                "REGION": "Eastern",
                "AIRSPACE_1": "B",
                "CEILING": 0,
                "ARPT_COUNT": 1,
                "LATITUDE": 40.50,
                "LONGITUDE": -80.20,
            }
        },
        {
            "attributes": {
                "OBJECTID": 11,
                "APT1_FAAID": "PIT",
                "APT1_ICAO": "KPIT",
                "APT1_NAME": "Pittsburgh Intl",
                "APT1_LAANC": 1,
                "REGION": "Eastern",
                "AIRSPACE_1": "B",
                "CEILING": 200,
                "ARPT_COUNT": 2,
                "LATITUDE": 40.50,
                "LONGITUDE": -80.20 + step,
            }
        },
        {
            "attributes": {
                "OBJECTID": 12,
                "APT1_FAAID": "AGC",
                "APT1_ICAO": "KAGC",
                "APT1_NAME": "Allegheny County",
                "APT1_LAANC": 1,
                "REGION": "Eastern",
                "AIRSPACE_1": "D",
                "CEILING": 400,
                "ARPT_COUNT": 1,
                "LATITUDE": 40.35,
                "LONGITUDE": -79.93,
            }
        },
    ]

    class _ArcGISSession:
        def __init__(self) -> None:
            self.calls = 0

        def get(
            self, url: str, params: dict[str, Any] | None = None, **kwargs: Any
        ) -> _FakeResponse:
            self.calls += 1
            p = params or {}
            if str(p.get("returnCountOnly", "")).lower() == "true":
                return _FakeResponse({"count": len(all_records)}, url=url)
            if p.get("f") == "geojson":
                offset = int(p.get("resultOffset", 0))
                limit = int(p.get("resultRecordCount", 2))
                feats = []
                for rec in all_records[offset : offset + limit]:
                    a = rec["attributes"]
                    lat, lon = a["LATITUDE"], a["LONGITUDE"]
                    poly = Polygon(
                        [
                            (lon - step / 2, lat - step / 2),
                            (lon + step / 2, lat - step / 2),
                            (lon + step / 2, lat + step / 2),
                            (lon - step / 2, lat + step / 2),
                            (lon - step / 2, lat - step / 2),
                        ]
                    )
                    feats.append(
                        {
                            "type": "Feature",
                            "properties": dict(a),
                            "geometry": poly.__geo_interface__,
                        }
                    )
                return _FakeResponse({"type": "FeatureCollection", "features": feats}, url=url)

            offset = int(p.get("resultOffset", 0))
            limit = int(p.get("resultRecordCount", 2))
            chunk = all_records[offset : offset + limit]
            return _FakeResponse(
                {"features": chunk, "exceededTransferLimit": (offset + limit) < len(all_records)},
                url=url,
            )

    sess = _ArcGISSession()
    airports_df, hubs_gdf = fetch_faa_uasfm_summary_and_hubs(
        tmp_project_paths.raw_dir,
        ("PIT", "AGC", "JFK"),
        session=sess,  # type: ignore[arg-type]
        page_size=2,
        max_workers=2,
    )
    assert len(airports_df) == 2
    assert len(hubs_gdf) == 3
    assert hubs_gdf.crs is not None and hubs_gdf.crs.to_epsg() == 4326
    assert (tmp_project_paths.raw_dir / "faa_uasfm_airports.parquet").is_file()
    assert (tmp_project_paths.raw_dir / "faa_uasfm_hub_grids.gpkg").is_file()

    prior_calls = sess.calls
    airports_cached, hubs_cached = fetch_faa_uasfm_summary_and_hubs(
        tmp_project_paths.raw_dir,
        ("PIT", "AGC", "JFK"),
        session=sess,  # type: ignore[arg-type]
        page_size=2,
    )
    assert sess.calls == prior_calls
    assert len(airports_cached) == 2
    assert len(hubs_cached) == 3


def test_faa_sightings_header_normalization_and_gap_audit(tmp_path: Path) -> None:
    """Verify `Day of Sighting`/`Date` headers, blank footer drops & `FY22_Q2..FY23_Q3` gap."""
    from airspace_grid.ingest.faa_sightings import (
        detect_missing_fiscal_quarters,
        discover_faa_sightings_xlsx_urls,
        normalize_faa_sightings_workbook,
        parse_fiscal_quarter_label,
    )

    assert parse_fiscal_quarter_label("FY2020_Q1_UAS_Sightings.xlsx") == "FY20_Q1"
    assert parse_fiscal_quarter_label("fy23_q4.xlsx") == "FY23_Q4"
    assert parse_fiscal_quarter_label("FY26_Q4_UAS_Sightings.xlsx") == "FY26_Q4"

    # Workbook 1: "Day of Sighting" header after a banner row + trailing blank & disclaimer rows
    wb1_path = tmp_path / "FY2022_Q1_UAS_Sightings.xlsx"
    wb1_path.write_bytes(
        _build_xlsx_bytes(
            [
                ("FAA UAS Sightings Quarterly Report - FY22 Q1", None, None, None),
                ("Day of Sighting", "State", "City", "Summary"),
                (
                    datetime(2021, 10, 14),
                    "PENNSYLVANIA",
                    "PITTSBURGH",
                    "PRELIM INFO: PIT ATCT REPORTED UAS AT 1,200 FEET_x000D_\nNO EVASIVE ACTION.",
                ),
                (None, None, None, None),
                ("", "   ", "", ""),
                ("*Disclaimer: Preliminary operational reports only.", None, None, None),
            ],
            sheet_title="Sheet1",
        )
    )
    df1 = normalize_faa_sightings_workbook(wb1_path)
    assert len(df1) == 1
    assert list(df1.columns) == [
        "fiscal_quarter",
        "event_date",
        "state",
        "city",
        "summary",
        "source_file",
    ]
    assert pd.api.types.is_datetime64_ns_dtype(df1["event_date"])
    assert df1.loc[0, "fiscal_quarter"] == "FY22_Q1"
    assert df1.loc[0, "event_date"] == pd.Timestamp("2021-10-14")
    assert "_x000D_" not in df1.loc[0, "summary"]
    assert "PIT ATCT REPORTED UAS" in df1.loc[0, "summary"]

    # Workbook 2: "Date" header on sheet 'Export (3)'
    wb2_path = tmp_path / "fy23_q4.xlsx"
    wb2_path.write_bytes(
        _build_xlsx_bytes(
            [
                ("Date", "State", "City", "Summary"),
                ("2023-08-05", "FLORIDA", "MIAMI", "PRELIM INFO: MIA ATCT ADVISED UAS ON FINAL."),
                (None, "FLORIDA", None, None),
            ],
            sheet_title="Export (3)",
        )
    )
    df2 = normalize_faa_sightings_workbook(wb2_path)
    assert len(df2) == 1
    assert df2.loc[0, "fiscal_quarter"] == "FY23_Q4"
    assert df2.loc[0, "event_date"] == pd.Timestamp("2023-08-05")

    # Workbook 3: Real FAA FY2020_Q2 official typo "Date of Sighitng" + mixed US/ISO string dates
    wb3_path = tmp_path / "FY2020_Q2_UAS_Sightings.xlsx"
    wb3_path.write_bytes(
        _build_xlsx_bytes(
            [
                ("Date of Sighitng", "State", "City", "Summary"),
                ("1/2/2020", "CALIFORNIA", "SAN FRANCISCO", "SFO ATCT UAS AT 800 FEET."),
                ("2020-02-14", "NEW YORK", "QUEENS", "JFK ATCT UAS ON 4 MILE FINAL."),
            ],
            sheet_title="UAS Jan 1, 2020 - Mar 31, 2020",
        )
    )
    df3 = normalize_faa_sightings_workbook(wb3_path)
    assert len(df3) == 2
    assert df3["event_date"].notna().all()
    assert df3.loc[0, "event_date"] == pd.Timestamp("2020-01-02")
    assert df3.loc[1, "event_date"] == pd.Timestamp("2020-02-14")

    # Simulate the exact 22 published quarters (FY20_Q1..FY22_Q1 and FY23_Q4..FY26_Q4)
    published_22 = [
        *[f"FY{fy}_Q{q}" for fy in (20, 21) for q in (1, 2, 3, 4)],
        "FY22_Q1",
        "FY23_Q4",
        *[f"FY{fy}_Q{q}" for fy in (24, 25, 26) for q in (1, 2, 3, 4)],
    ]
    assert len(published_22) == 22
    missing = detect_missing_fiscal_quarters(published_22)
    assert missing == ["FY22_Q2", "FY22_Q3", "FY22_Q4", "FY23_Q1", "FY23_Q2", "FY23_Q3"]

    html = """
    <html><body>
      <a href="/uas/resources/public_records/uas_sightings_report/FY26_Q4_UAS_Sightings.xlsx">Q4</a>
      <a href="/uas/resources/public_records/uas_sightings_report/fy23_q4.xlsx">FY23 Q4</a>
      <a href="/sites/faa.gov/files/uas/FY2020_Q1_UAS_Sightings.xlsx">FY20 Q1</a>
    </body></html>
    """
    discovered = discover_faa_sightings_xlsx_urls(html)
    assert list(discovered.keys()) == ["FY20_Q1", "FY23_Q4", "FY26_Q4"]
    assert discovered["FY20_Q1"].startswith("https://www.faa.gov/")


def test_fetch_and_normalize_faa_sightings_offline_scrape_and_cache(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify full sightings scrape, download, Parquet cache & `skip_download` offline path."""
    from airspace_grid.ingest.faa_sightings import fetch_and_normalize_faa_sightings

    q1_bytes = _build_xlsx_bytes(
        [
            ("Date of Sighting", "State", "City", "Summary"),
            (datetime(2019, 10, 2), "MASSACHUSETTS", "BOSTON", "BOS ATCT UAS AT 400 FT."),
        ]
    )
    q4_bytes = _build_xlsx_bytes(
        [
            ("Date", "State", "City", "Summary"),
            (datetime(2026, 7, 15), "CALIFORNIA", "SAN DIEGO", "SAN ATCT UAS ON 2 MILE FINAL."),
            (None, None, None, None),
        ]
    )
    html = (
        '<a href="/uas/FY2020_Q1_UAS_Sightings.xlsx">1</a>'
        '<a href="/uas/FY26_Q4_UAS_Sightings.xlsx">2</a>'
    )

    class _SightingsSession:
        def get(self, url: str, **kwargs: Any) -> _FakeResponse:
            if url.endswith("FY2020_Q1_UAS_Sightings.xlsx"):
                return _FakeResponse(q1_bytes, url=url)
            if url.endswith("FY26_Q4_UAS_Sightings.xlsx"):
                return _FakeResponse(q4_bytes, url=url)
            return _FakeResponse(html, url=url)

    df = fetch_and_normalize_faa_sightings(
        tmp_project_paths.raw_dir,
        session=_SightingsSession(),  # type: ignore[arg-type]
    )
    assert len(df) == 2
    assert set(df["fiscal_quarter"]) == {"FY20_Q1", "FY26_Q4"}
    parquet_path = tmp_project_paths.interim_dir / "faa_sightings_normalized.parquet"
    assert parquet_path.is_file()

    # Offline --skip-download path requires zero HTTP calls
    df_offline = fetch_and_normalize_faa_sightings(
        tmp_project_paths.raw_dir,
        skip_download=True,
    )
    assert len(df_offline) == 2


def test_trajair_resumable_download_and_zip_central_dir_inspection(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify `.part` HTTP 206 resume, 403 mirror failover, idempotency & central-dir check."""
    from airspace_grid.ingest.trajair import (
        fetch_trajair_archive,
        stream_download_with_resume,
    )

    # First build reference archives in a scratch staging dir so we have real zip bytes
    staging = tmp_project_paths.root / "_staging_trajair"
    staging.mkdir(parents=True, exist_ok=True)
    _build_synthetic_trajair_zips(staging, day_count=4)
    days_bytes = (staging / "111_days.zip").read_bytes()
    weather_bytes = (staging / "weather_data.zip").read_bytes()
    readme_bytes = (staging / "README.txt").read_bytes()

    # Pre-seed half of 111_days.zip as a `.part` file to exercise resumable HTTP 206 Range handling
    half = len(days_bytes) // 2
    part_file = tmp_project_paths.raw_dir / "111_days.zip.part"
    part_file.write_bytes(days_bytes[:half])

    class _TrajAirSession:
        def __init__(self) -> None:
            self.range_headers_seen: list[str | None] = []
            self.calls = 0

        def get(
            self, url: str, headers: dict[str, str] | None = None, **kwargs: Any
        ) -> _FakeResponse:
            self.calls += 1
            if "ndownloader.figshare.com" in url:
                return _FakeResponse("<html>403 Forbidden</html>", status_code=403, url=url)
            hdrs = headers or {}
            range_hdr = hdrs.get("Range")
            self.range_headers_seen.append(range_hdr)
            if url.endswith("28625106"):
                if range_hdr == f"bytes={half}-":
                    return _FakeResponse(days_bytes[half:], status_code=206, url=url)
                return _FakeResponse(days_bytes, status_code=200, url=url)
            if url.endswith("28625109"):
                return _FakeResponse(weather_bytes, status_code=200, url=url)
            if url.endswith("28625922"):
                return _FakeResponse(readme_bytes, status_code=200, url=url)
            raise AssertionError(f"Unexpected URL {url}")

    sess = _TrajAirSession()
    # Direct unit test of mirror fallback (ndownloader 403 -> api.figshare.com 206 resume)
    final_path, digest = stream_download_with_resume(
        [
            "https://ndownloader.figshare.com/files/28625106",
            "https://api.figshare.com/v2/file/download/28625106",
        ],
        tmp_project_paths.raw_dir / "111_days.zip",
        session=sess,  # type: ignore[arg-type]
        expected_zip=True,
    )
    assert final_path.is_file()
    assert not part_file.exists()
    assert f"bytes={half}-" in sess.range_headers_seen
    assert digest == hashlib.sha256(days_bytes).hexdigest()

    info = fetch_trajair_archive(
        tmp_project_paths.raw_dir,
        session=sess,  # type: ignore[arg-type]
    )
    assert info["adsb_day_count"] == 4
    assert info["adsb_day_folders"] == [
        "09-12-20_adsb",
        "12-05-20_adsb",
        "01-19-21_adsb",
        "04-27-21_adsb",
    ]
    assert pd.notna(pd.to_datetime(info["sample_adsb_timestamp"], errors="coerce"))
    assert info["has_weather_csv"] is True
    assert info["weather_csv_rows"] == 2
    assert info["files"]["111_days.zip"]["sha256"] == digest

    # Second call must skip valid cached archives with zero HTTP calls
    calls_before = sess.calls
    info_cached = fetch_trajair_archive(
        tmp_project_paths.raw_dir,
        session=sess,  # type: ignore[arg-type]
    )
    assert sess.calls == calls_before
    assert info_cached["adsb_day_count"] == 4


def test_hengqin_macao_layers_reuses_local_gpkg_and_overpass_retry(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify local Macao GPKG reuse, Overpass HTTP-200 error failover & Open-Meteo parsing."""
    from airspace_grid.ingest.hengqin_macao import (
        fetch_hengqin_macao_layers,
        parse_osm_height_m,
    )

    assert parse_osm_height_m({"height": "48.5 m"}) == pytest.approx(48.5)
    assert parse_osm_height_m({"height": "100 ft"}) == pytest.approx(30.48)
    assert parse_osm_height_m({"building:levels": "10"}) == pytest.approx(32.0)
    assert parse_osm_height_m({}) is None

    sibling_raw = tmp_project_paths.root / "sibling_plan5_raw"
    sibling_raw.mkdir(parents=True, exist_ok=True)
    _build_synthetic_macau_gpkg_zip(sibling_raw)

    overpass_payload = {
        "version": 0.6,
        "elements": [
            {
                "type": "way",
                "id": 2001,
                "tags": {"building": "commercial", "name": "Hengqin IFC", "height": "337"},
                "geometry": [
                    {"lon": 113.535, "lat": 22.142},
                    {"lon": 113.537, "lat": 22.142},
                    {"lon": 113.537, "lat": 22.144},
                    {"lon": 113.535, "lat": 22.144},
                    {"lon": 113.535, "lat": 22.142},
                ],
            },
            {
                "type": "way",
                "id": 1001,
                "tags": {
                    "building": "commercial",
                    "name": "Cotai Tower A",
                    "building:levels": "20",
                },
                "geometry": [
                    {"lon": 113.558, "lat": 22.145},
                    {"lon": 113.560, "lat": 22.145},
                    {"lon": 113.560, "lat": 22.147},
                    {"lon": 113.558, "lat": 22.147},
                    {"lon": 113.558, "lat": 22.145},
                ],
            },
            {
                "type": "way",
                "id": 3001,
                "tags": {"natural": "coastline", "name": "Hengqin Coast"},
                "geometry": [
                    {"lon": 113.500, "lat": 22.100},
                    {"lon": 113.545, "lat": 22.138},
                ],
            },
            {
                "type": "node",
                "id": 4001,
                "lat": 22.1390,
                "lon": 113.5460,
                "tags": {"amenity": "ferry_terminal", "name": "Hengqin Checkpoint Hub"},
            },
        ],
    }

    hours = ["2024-01-01T00:00", "2024-01-01T01:00", "2024-01-01T02:00"]
    open_meteo_payload = {
        "hourly": {
            "time": hours,
            "wind_speed_10m": [18.5, 19.0, 20.2],
            "wind_speed_100m": [28.0, 29.1, 30.4],
            "wind_direction_100m": [45.0, 50.0, 52.0],
            "wind_gusts_10m": [31.0, 33.5, 35.0],
            "precipitation": [0.0, 0.0, 0.2],
        }
    }

    class _HengqinSession:
        def get(
            self, url: str, params: dict[str, Any] | None = None, **kwargs: Any
        ) -> _FakeResponse:
            return _FakeResponse(open_meteo_payload, url=url)

        def post(self, url: str, data: Any = None, **kwargs: Any) -> _FakeResponse:
            if "banned.mirror" in url:
                # Simulates overpass-api.de returning HTTP 200 with {"error": "..."}
                return _FakeResponse({"error": "Your queries are permanently banned"}, url=url)
            return _FakeResponse(overpass_payload, url=url)

    layers = fetch_hengqin_macao_layers(
        tmp_project_paths.raw_dir,
        sibling_plan5_raw=sibling_raw,
        session=_HengqinSession(),  # type: ignore[arg-type]
        overpass_urls=(
            "https://banned.mirror.local/api/interpreter",
            "https://healthy.mirror.local/api/interpreter",
        ),
    )
    assert set(layers.keys()) == {
        "weather_hourly",
        "buildings",
        "boundaries",
        "aerodromes",
        "pois",
    }
    for key, path in layers.items():
        assert path.is_file(), f"Missing output layer file for {key}: {path}"

    weather_df = pd.read_parquet(layers["weather_hourly"])
    assert set(weather_df["station_id"]) == {"VMMC", "HENGQIN_PORT"}
    assert len(weather_df) == 6

    buildings_gdf = gpd.read_file(layers["buildings"])
    # osm_id 1001 deduplicated (height 20*3.2=64m) + 1002 from GPKG + 2001 from Overpass
    assert len(buildings_gdf) == 3
    h_map = dict(zip(buildings_gdf["osm_id"].astype(str), buildings_gdf["height_m"], strict=False))
    assert h_map["2001"] == pytest.approx(337.0)
    assert h_map["1001"] == pytest.approx(64.0)

    aerodromes_gdf = gpd.read_file(layers["aerodromes"])
    codes = set(aerodromes_gdf["facility_code"])
    assert "VMMC_RWY_16_34" in codes
    assert "MACAU_OUTER_HARBOUR_HELIPORT" in codes


def test_run_day1_audit_and_cli_skip_download_offline(
    tmp_project_paths: ProjectPaths,
    project_root: Path,
) -> None:
    """Verify `run_day1_audit` and `scripts/01_download_and_audit.py --skip-download` offline."""
    from airspace_grid.ingest.audit import run_day1_audit
    from airspace_grid.ingest.faa_sightings import fetch_and_normalize_faa_sightings
    from airspace_grid.ingest.faa_uasfm import summarize_uasfm_airports
    from airspace_grid.ingest.hengqin_macao import fetch_hengqin_macao_layers

    step = 30.0 / 3600.0
    cells_df = pd.DataFrame(
        {
            "OBJECTID": [1, 2],
            "APT1_FAAID": ["PIT", "AGC"],
            "APT1_ICAO": ["KPIT", "KAGC"],
            "APT1_NAME": ["Pittsburgh Intl", "Allegheny County"],
            "REGION": ["Eastern", "Eastern"],
            "AIRSPACE_1": ["B", "D"],
            "CEILING": [0, 200],
            "ARPT_COUNT": [1, 1],
            "LATITUDE": [40.50, 40.35],
            "LONGITUDE": [-80.20, -79.93],
        }
    )
    summarize_uasfm_airports(cells_df).to_parquet(
        tmp_project_paths.raw_dir / "faa_uasfm_airports.parquet", index=False
    )
    hub_gdf = gpd.GeoDataFrame(
        cells_df,
        geometry=[
            box(-80.20 - step / 2, 40.50 - step / 2, -80.20 + step / 2, 40.50 + step / 2),
            box(-79.93 - step / 2, 40.35 - step / 2, -79.93 + step / 2, 40.35 + step / 2),
        ],
        crs="EPSG:4326",
    )
    hub_gdf.to_file(tmp_project_paths.raw_dir / "faa_uasfm_hub_grids.gpkg", driver="GPKG")

    xlsx_dir = tmp_project_paths.raw_dir / "faa_sightings_xlsx"
    xlsx_dir.mkdir(parents=True, exist_ok=True)
    for q_name, dt_str in [
        ("FY2020_Q1_UAS_Sightings.xlsx", "2019-10-15"),
        ("FY2022_Q1_UAS_Sightings.xlsx", "2021-11-10"),
        ("fy23_q4.xlsx", "2023-08-20"),
        ("FY26_Q4_UAS_Sightings.xlsx", "2026-08-01"),
    ]:
        (xlsx_dir / q_name).write_bytes(
            _build_xlsx_bytes(
                [
                    ("Date", "State", "City", "Summary"),
                    (dt_str, "PENNSYLVANIA", "PITTSBURGH", "PIT ATCT UAS AT 500 FEET."),
                ]
            )
        )
    fetch_and_normalize_faa_sightings(tmp_project_paths.raw_dir, skip_download=True)

    _build_synthetic_trajair_zips(tmp_project_paths.raw_dir, day_count=3)

    sibling_raw = tmp_project_paths.root / "sibling_plan5"
    sibling_raw.mkdir(parents=True, exist_ok=True)
    _build_synthetic_macau_gpkg_zip(sibling_raw)

    class _MinimalOMAndOverpass:
        def get(self, url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                {
                    "hourly": {
                        "time": ["2024-01-01T00:00", "2025-12-31T23:00"],
                        "wind_speed_10m": [15.0, 16.0],
                        "wind_speed_100m": [24.0, 25.0],
                        "wind_direction_100m": [60.0, 65.0],
                        "wind_gusts_10m": [28.0, 30.0],
                        "precipitation": [0.0, 0.0],
                    }
                },
                url=url,
            )

        def post(self, url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse({"elements": []}, url=url)

    fetch_hengqin_macao_layers(
        tmp_project_paths.raw_dir,
        sibling_plan5_raw=sibling_raw,
        session=_MinimalOMAndOverpass(),  # type: ignore[arg-type]
        overpass_urls=("https://local.stub/overpass",),
    )

    audit = run_day1_audit(tmp_project_paths.raw_dir, tmp_project_paths.outputs_dir)
    prov_path = tmp_project_paths.raw_dir / "data_provenance.json"
    audit_path = tmp_project_paths.metrics_dir / "day1_audit.json"
    assert prov_path.is_file()
    assert audit_path.is_file()

    gap = audit["faa_sightings"]["missing_quarters"]
    for missing_q in ("FY22_Q2", "FY22_Q3", "FY22_Q4", "FY23_Q1", "FY23_Q2", "FY23_Q3"):
        assert missing_q in gap

    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["artifacts"]["111_days.zip"]["sha256"] == sha256_file(
        tmp_project_paths.raw_dir / "111_days.zip"
    )

    # Also test CLI entrypoint `scripts/01_download_and_audit.py --skip-download`
    script_path = project_root / "scripts" / "01_download_and_audit.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--project-root",
            str(tmp_project_paths.root),
            "--skip-download",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_parser_disambiguates_uas_altitude_and_masks_outcome() -> None:
    """Verify non-leaky FAA parser disambiguates UAS vs aircraft altitude & masks outcomes."""
    from airspace_grid.grid.faa_text_parser import (
        match_incident_to_uasfm_airport,
        parse_faa_narrative,
    )

    # 1. Relative offset BELOW reporting airliner + explicit evasive action + PD notification
    s_below = (
        "PRELIM INFO FROM FAA OPS: PITTSBURGH, PA/UAS INCIDENT/1425E/"
        "PIT ATCT ADVISED B738 ON 3 MILE FINAL RUNWAY 28R AT 2,600 FEET "
        "REPORTED UAS 500 FEET BELOW. EVASIVE ACTION TAKEN. ALLEGHENY COUNTY PD NOTIFIED."
    )
    r_below = parse_faa_narrative(s_below)
    assert r_below["aircraft_altitude_ft"] == pytest.approx(2600.0)
    assert r_below["uas_altitude_ft"] == pytest.approx(2100.0)
    assert r_below["exceeds_400ft"] is True
    assert r_below["facility_code"] == "PIT"
    assert r_below["is_approach_departure"] is True
    assert r_below["is_close_or_evasive"] is True
    assert "EVASIVE" not in r_below["masked_pre_outcome_text"].upper()
    assert "NOTIFIED" not in r_below["masked_pre_outcome_text"].upper()
    assert "2,600 FEET" in r_below["masked_pre_outcome_text"].upper()

    # 2. Explicit UAS altitude (400 ft) vs aircraft altitude (1,500 ft) -> non-exceedance/non-close
    s_dual = (
        "PRELIM INFO FROM FAA OPS: MIAMI, FL/UAS SIGHTING/1100E/"
        "MIA TRACON ADVISED C172 REPORTED A UAS AT 400 FEET WHILE AT 1,500 FEET "
        "8 W MIA. NO EVASIVE ACTION TAKEN. MIAMI-DADE PD NOTIFIED."
    )
    r_dual = parse_faa_narrative(s_dual)
    assert r_dual["uas_altitude_ft"] == pytest.approx(400.0)
    assert r_dual["aircraft_altitude_ft"] == pytest.approx(1500.0)
    assert r_dual["exceeds_400ft"] is False
    assert r_dual["facility_code"] == "MIA"
    assert r_dual["is_approach_departure"] is False
    assert r_dual["is_close_or_evasive"] is False
    assert "EVASIVE" not in r_dual["masked_pre_outcome_text"].upper()
    assert "NOTIFIED" not in r_dual["masked_pre_outcome_text"].upper()

    # 3. SAME ALTITUDE + ATCT-TRACON facility + approach phase
    s_same = (
        "PRELIM INFO FROM FAA OPS: NEW YORK, NY/UAS INCIDENT/1610E/"
        "JFK ATCT-TRACON ADVISED A320 REPORTED METALLIC UAS AT SAME ALTITUDE "
        "WHILE ON APPROACH AT 3,000 FEET. NO EVASIVE ACTION REPORTED. NYPD AVIATION UNIT NOTIFIED."
    )
    r_same = parse_faa_narrative(s_same)
    assert r_same["uas_altitude_ft"] == pytest.approx(3000.0)
    assert r_same["aircraft_altitude_ft"] == pytest.approx(3000.0)
    assert r_same["exceeds_400ft"] is True
    assert r_same["facility_code"] == "JFK"
    assert r_same["is_approach_departure"] is True
    assert r_same["is_close_or_evasive"] is True
    assert "EVASIVE" not in r_same["masked_pre_outcome_text"].upper()
    assert "NOTIFIED" not in r_same["masked_pre_outcome_text"].upper()

    # 4. FL190 with 1,500 ft below + negated "EVASIVE ACTION AND LEO NOTIFICATION NOT REPORTED"
    s_fl = (
        "PRELIM INFO FROM FAA OPS: SPARTA, NJ/UAS INCIDENT/1742E/"
        "NEW YORK TRACON ADVISED B752 OBSERVED UAS 1,500 FEET BELOW ACFT "
        "WHILE SE BOUND AT FL190. EVASIVE ACTION AND LEO NOTIFICATION NOT REPORTED."
    )
    r_fl = parse_faa_narrative(s_fl)
    assert r_fl["aircraft_altitude_ft"] == pytest.approx(19000.0)
    assert r_fl["uas_altitude_ft"] == pytest.approx(17500.0)
    assert r_fl["exceeds_400ft"] is True
    assert r_fl["is_close_or_evasive"] is False
    assert "EVASIVE" not in r_fl["masked_pre_outcome_text"].upper()

    # 5. Deterministic city+state <= 35 km fallback + JFK -> LGA UASFM governing hub resolution
    synth_airports = pd.DataFrame(
        {
            "airport_faaid": ["PIT", "LGA", "SAN"],
            "airport_icao": ["KPIT", "KLGA", "KSAN"],
            "airport_name": ["Pittsburgh Intl", "LaGuardia", "San Diego Intl"],
            "region": ["Eastern", "Eastern", "Western-Pacific"],
            "primary_airspace_class": ["B", "B", "B"],
            "total_cells": [872, 620, 318],
            "pct_zero_ceiling": [0.22, 0.35, 0.28],
            "mean_ceiling_ft": [210.0, 160.0, 195.0],
            "ceiling_cliff_index": [28.5, 41.0, 33.2],
            "multi_airport_overlap_share": [0.05, 0.40, 0.12],
            "centroid_lat": [40.4915, 40.7769, 32.7338],
            "centroid_lon": [-80.2329, -73.8740, -117.1933],
        }
    )
    faaid_jfk, method_jfk = match_incident_to_uasfm_airport(
        facility_code="JFK",
        city="NEW YORK",
        state="NEW YORK",
        airports_df=synth_airports,
    )
    assert faaid_jfk == "LGA"
    assert method_jfk != "unmatched"

    faaid_city, method_city = match_incident_to_uasfm_airport(
        facility_code=None,
        city="CORAOPOLIS",
        state="PENNSYLVANIA",
        airports_df=synth_airports,
    )
    assert faaid_city == "PIT"
    assert method_city in {"city_state_exact", "city_state_35km"}

    # 6. Real-corpus edge cases: THROUGH/OUT OF altitudes, RWY 26R suffix, NOTIFED typo & gold audit
    from airspace_grid.grid.faa_text_parser import adjudicate_gold_faa_narrative

    s_through = (
        "PRELIM INFO FROM FAA OPS: ATLANTA, GA/UAS SIGHTING/1850E/"
        "ATLANTA ARTCC ADVISED B752 REPORTED UAS 2,000 FEET BELOW "
        "WHILE NW BOUND DESCENDING THROUGH FL180 FOR RWY 26R. "
        "NO EVASIVE ACTION TAKEN. METRO PD NOTIFED."
    )
    r_through = parse_faa_narrative(s_through)
    assert r_through["aircraft_altitude_ft"] == pytest.approx(18000.0)
    assert r_through["uas_altitude_ft"] == pytest.approx(16000.0)
    assert r_through["is_approach_departure"] is True
    assert "NOTIFED" not in r_through["masked_pre_outcome_text"].upper()

    g_far_wing = adjudicate_gold_faa_narrative(
        "PRELIM INFO FROM FAA OPS: FORT MYERS, FL/UAS INCIDENT/1655E/"
        "CIRRUS SR22 REPORTED A UAS OFF THE RIGHT WING 1,000 FEET BELOW ACFT "
        "WHILE S BOUND AT 7,000 FEET. NO EVASIVE ACTION REPORTED."
    )
    assert g_far_wing["gold_is_close_or_evasive"] is False

    g_strike = adjudicate_gold_faa_narrative(
        "PRELIM INFO FROM FAA OPS: SAN FRANCISCO, CA/UAS SIGHTING/1421P/"
        "NORCAL TRACON ADVISED B38M PILOT REPORTED POSSIBLE UAS STRUCK WINDSHIELD "
        "WHILE WNW BOUND AT 600 FEET 1 WNW SFO. NO EVASIVE ACTION TAKEN."
    )
    assert g_strike["gold_is_close_or_evasive"] is True

