"""CMU AirLab TrajAir (Figshare 14866251) resumable downloader & central-directory verifier."""

from __future__ import annotations

import csv
import io
import re
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from airspace_grid.config import sha256_file

TRAJAIR_FIGSHARE_ARTICLE_ID: int = 14866251
_ADSB_DAY_RE = re.compile(r"(?:^|/)(\d{2}-\d{2}-\d{2}_adsb)(?:/|$)")


@dataclass(frozen=True)
class TrajAirFileSpec:
    """Figshare file metadata & mirror URLs for a single TrajAir archive asset."""

    filename: str
    file_id: int
    expected_zip: bool
    urls: tuple[str, ...]


TRAJAIR_FILES: tuple[TrajAirFileSpec, ...] = (
    TrajAirFileSpec(
        filename="111_days.zip",
        file_id=28625106,
        expected_zip=True,
        urls=(
            "https://api.figshare.com/v2/file/download/28625106",
            "https://ndownloader.figshare.com/files/28625106",
        ),
    ),
    TrajAirFileSpec(
        filename="weather_data.zip",
        file_id=28625109,
        expected_zip=True,
        urls=(
            "https://api.figshare.com/v2/file/download/28625109",
            "https://ndownloader.figshare.com/files/28625109",
        ),
    ),
    TrajAirFileSpec(
        filename="README.txt",
        file_id=28625922,
        expected_zip=False,
        urls=(
            "https://api.figshare.com/v2/file/download/28625922",
            "https://ndownloader.figshare.com/files/28625922",
        ),
    ),
)


def _is_valid_cached_file(path: Path, *, expected_zip: bool) -> bool:
    """Return True if `path` exists, is non-empty, and (when `expected_zip`) has a readable TOC."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if not expected_zip:
        return True
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def stream_download_with_resume(
    urls: Sequence[str],
    dest_path: Path,
    *,
    session: requests.Session | None = None,
    expected_zip: bool = False,
    chunk_size: int = 262144,
    retries_per_url: int = 2,
    timeout: float = 120.0,
) -> tuple[Path, str]:
    """Stream-download `urls` into `dest_path.part` with HTTP Range resume & atomic rename."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(target.name + ".part")

    owns_session = session is None
    active_session = session if session is not None else requests.Session()
    if owns_session:
        active_session.headers.update({"User-Agent": "Mozilla/5.0 CS482-AirspaceGrid/0.1"})

    errors: list[str] = []
    try:
        for url in urls:
            for attempt in range(retries_per_url):
                existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
                req_headers: dict[str, str] = {}
                if existing_bytes > 0:
                    req_headers["Range"] = f"bytes={existing_bytes}-"
                try:
                    with active_session.get(
                        url,
                        headers=req_headers if req_headers else None,
                        stream=True,
                        timeout=timeout,
                    ) as resp:
                        if resp.status_code == 416 and part_path.exists():
                            part_path.unlink()
                            continue
                        resp.raise_for_status()
                        mode = "ab" if (existing_bytes > 0 and resp.status_code == 206) else "wb"
                        with part_path.open(mode) as handle:
                            for chunk in resp.iter_content(chunk_size=chunk_size):
                                if chunk:
                                    handle.write(chunk)

                    if not _is_valid_cached_file(part_path, expected_zip=expected_zip):
                        if part_path.exists():
                            part_path.unlink()
                        raise RuntimeError(
                            f"Downloaded payload from {url!r} failed zip/integrity check"
                        )

                    part_path.replace(target)
                    return target, sha256_file(target)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{url} (attempt {attempt + 1}): {exc}")
                    if attempt + 1 < retries_per_url:
                        time.sleep(0.5 * (2**attempt))
    finally:
        if owns_session:
            active_session.close()

    raise RuntimeError(
        f"Exhausted all download mirrors for {target.name}: {'; '.join(errors)}"
    )


def _adsb_folder_sort_key(folder_name: str) -> tuple[int, int, int, str]:
    """Chronologically sort `'MM-DD-YY_adsb'` folder labels across 2020->2021 rollover."""
    prefix = folder_name.split("_", 1)[0]
    parts = prefix.split("-")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        mm, dd, yy = int(parts[0]), int(parts[1]), int(parts[2])
        return (2000 + yy, mm, dd, folder_name)
    return (9999, 99, 99, folder_name)


def _extract_adsb_sample_timestamp(header: list[str], row: list[str]) -> str | None:
    """Extract calendar UTC timestamp from `Date`+`Time` or `Timestamp` columns."""
    if not header or not row:
        return None
    lower_map = {col.strip().lower(): idx for idx, col in enumerate(header)}
    if "timestamp" in lower_map and lower_map["timestamp"] < len(row):
        return row[lower_map["timestamp"]].strip() or None
    date_idx = lower_map.get("date")
    time_idx = lower_map.get("time")
    if date_idx is not None and time_idx is not None and max(date_idx, time_idx) < len(row):
        d_val = row[date_idx].strip()
        t_val = row[time_idx].strip()
        if d_val and t_val:
            return f"{d_val} {t_val} UTC"
    if date_idx is not None and date_idx < len(row):
        return row[date_idx].strip() or None
    return row[0].strip() or None


def inspect_trajair_archives(raw_dir: Path) -> dict[str, Any]:
    """Inspect TrajAir `.zip` central directories & sample CSV headers without unpacking clutter."""
    raw_path = Path(raw_dir)
    days_zip = raw_path / "111_days.zip"
    weather_zip = raw_path / "weather_data.zip"
    readme_txt = raw_path / "README.txt"

    if not _is_valid_cached_file(days_zip, expected_zip=True):
        raise FileNotFoundError(f"Missing or invalid TrajAir archive: {days_zip}")
    if not _is_valid_cached_file(weather_zip, expected_zip=True):
        raise FileNotFoundError(f"Missing or invalid TrajAir weather archive: {weather_zip}")

    adsb_days: set[str] = set()
    raw_csv_members: list[str] = []
    processed_txt_count = 0
    sample_adsb_header: list[str] = []
    sample_timestamp: str | None = None

    with zipfile.ZipFile(days_zip, "r") as zf:
        for member in zf.namelist():
            match = _ADSB_DAY_RE.search(member)
            if match is not None:
                adsb_days.add(match.group(1))
                if member.lower().endswith(".csv") and not member.endswith("/"):
                    raw_csv_members.append(member)
            if "processed_data/" in member and member.lower().endswith(".txt"):
                processed_txt_count += 1

        sorted_days = sorted(adsb_days, key=_adsb_folder_sort_key)
        if raw_csv_members:
            first_day = sorted_days[0] if sorted_days else ""
            day_csvs = [
                m
                for m in raw_csv_members
                if f"/{first_day}/" in m or m.startswith(first_day)
            ]
            first_csv = sorted(day_csvs)[0] if day_csvs else sorted(raw_csv_members)[0]
            with zf.open(first_csv, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace")
                reader = csv.reader(text_stream)
                sample_adsb_header = next(reader, [])
                first_data_row = next(reader, [])
                sample_timestamp = _extract_adsb_sample_timestamp(
                    sample_adsb_header, first_data_row
                )

    has_weather_csv = False
    weather_member_name: str | None = None
    weather_csv_rows = 0
    weather_columns: list[str] = []

    with zipfile.ZipFile(weather_zip, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith("weather.csv") and not member.endswith("/"):
                has_weather_csv = True
                weather_member_name = member
                break
        if weather_member_name is not None:
            with zf.open(weather_member_name, "r") as w_stream:
                text_stream = io.TextIOWrapper(w_stream, encoding="utf-8", errors="replace")
                reader = csv.reader(text_stream)
                weather_columns = next(reader, [])
                weather_csv_rows = sum(1 for row in reader if any(cell.strip() for cell in row))

    files_meta: dict[str, dict[str, Any]] = {}
    for spec in TRAJAIR_FILES:
        fpath = raw_path / spec.filename
        if fpath.is_file():
            files_meta[spec.filename] = {
                "path": fpath,
                "size_bytes": int(fpath.stat().st_size),
                "sha256": sha256_file(fpath),
                "url": spec.urls[0],
                "figshare_file_id": spec.file_id,
            }

    return {
        "figshare_article_id": TRAJAIR_FIGSHARE_ARTICLE_ID,
        "files": files_meta,
        "adsb_day_count": len(sorted_days),
        "adsb_day_folders": sorted_days,
        "raw_adsb_csv_count": len(raw_csv_members),
        "processed_txt_count": processed_txt_count,
        "sample_adsb_header": sample_adsb_header,
        "sample_adsb_timestamp": sample_timestamp,
        "has_weather_csv": has_weather_csv,
        "weather_member": weather_member_name,
        "weather_columns": weather_columns,
        "weather_csv_rows": weather_csv_rows,
        "has_readme": readme_txt.is_file(),
    }


def fetch_trajair_archive(
    raw_dir: Path,
    *,
    session: requests.Session | None = None,
    skip_download: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download Figshare 14866251 TrajAir archives idempotently and verify central directories."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    if not skip_download:
        owns_session = session is None
        active_session = session if session is not None else requests.Session()
        if owns_session:
            active_session.headers.update({"User-Agent": "Mozilla/5.0 CS482-AirspaceGrid/0.1"})
        try:
            for spec in TRAJAIR_FILES:
                dest = raw_path / spec.filename
                if not force and _is_valid_cached_file(dest, expected_zip=spec.expected_zip):
                    continue
                stream_download_with_resume(
                    spec.urls,
                    dest,
                    session=active_session,
                    expected_zip=spec.expected_zip,
                )
        finally:
            if owns_session:
                active_session.close()

    return inspect_trajair_archives(raw_path)


__all__ = [
    "TRAJAIR_FIGSHARE_ARTICLE_ID",
    "TRAJAIR_FILES",
    "TrajAirFileSpec",
    "fetch_trajair_archive",
    "inspect_trajair_archives",
    "stream_download_with_resume",
]
