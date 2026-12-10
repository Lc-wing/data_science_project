"""FAA UAS Sightings quarterly `.xlsx` scraper, header normalizer & publication-gap detector."""

from __future__ import annotations

import re
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import openpyxl
import pandas as pd
import requests

FAA_SIGHTINGS_INDEX_URL: str = (
    "https://www.faa.gov/uas/resources/public_records/uas_sightings_report"
)

NORMALIZED_COLUMNS: list[str] = [
    "fiscal_quarter",
    "event_date",
    "state",
    "city",
    "summary",
    "source_file",
]

_QUARTER_RE = re.compile(r"fy(?:20)?(\d{2})[\s._-]*q([1-4])", flags=re.IGNORECASE)
_HREF_XLSX_RE = re.compile(r"""href\s*=\s*["']([^"']+\.xlsx(?:\?[^"']*)?)["']""", re.IGNORECASE)
_EXCEL_CR_RE = re.compile(r"_x000[dD]_")
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_DATE_HEADERS: frozenset[str] = frozenset(
    {
        "day of sighting",
        "day of sighitng",
        "date of sighting",
        "date of sighitng",
        "sighting date",
        "date of event",
        "event date",
        "date",
        "event_date",
    }
)
_STATE_HEADERS: frozenset[str] = frozenset({"state", "state name", "state_name", "us state"})
_CITY_HEADERS: frozenset[str] = frozenset({"city", "city name", "city_name", "location"})
_SUMMARY_HEADERS: frozenset[str] = frozenset(
    {"summary", "event summary", "narrative", "description", "report", "remarks"}
)


def _is_date_header(tok: str) -> bool:
    return tok in _DATE_HEADERS or tok.startswith("date of ") or tok.startswith("day of ")


def parse_fiscal_quarter_label(text: str) -> str:
    """Extract canonical `'FY20_Q1'..'FY26_Q4'` fiscal quarter label from filename or URL."""
    match = _QUARTER_RE.search(str(text))
    if match is None:
        raise ValueError(f"Cannot extract fiscal quarter (FYxx_Qx) from {text!r}")
    yy, q = int(match.group(1)), int(match.group(2))
    return f"FY{yy:02d}_Q{q}"


def quarter_sort_key(quarter_label: str) -> tuple[int, int]:
    """Return `(fiscal_year_2d, quarter_int)` chronological sort key for `'FYxx_Qx'`."""
    canonical = parse_fiscal_quarter_label(quarter_label)
    return int(canonical[2:4]), int(canonical[-1])


def enumerate_fiscal_quarters(start_quarter: str, end_quarter: str) -> list[str]:
    """Enumerate all consecutive fiscal quarters from `start_quarter` through `end_quarter`."""
    sy, sq = quarter_sort_key(start_quarter)
    ey, eq = quarter_sort_key(end_quarter)
    if (sy, sq) > (ey, eq):
        raise ValueError(f"start_quarter {start_quarter!r} exceeds end_quarter {end_quarter!r}")
    out: list[str] = []
    cy, cq = sy, sq
    while (cy, cq) <= (ey, eq):
        out.append(f"FY{cy:02d}_Q{cq}")
        cq += 1
        if cq > 4:
            cq = 1
            cy += 1
    return out


def detect_missing_fiscal_quarters(
    present_quarters: Iterable[str],
    start_quarter: str | None = None,
    end_quarter: str | None = None,
) -> list[str]:
    """Return ordered missing fiscal quarters across `[start_quarter, end_quarter]`."""
    canonical_present = sorted(
        {parse_fiscal_quarter_label(q) for q in present_quarters},
        key=quarter_sort_key,
    )
    if not canonical_present and (start_quarter is None or end_quarter is None):
        return []
    start_q = (
        parse_fiscal_quarter_label(start_quarter)
        if start_quarter is not None
        else canonical_present[0]
    )
    end_q = (
        parse_fiscal_quarter_label(end_quarter)
        if end_quarter is not None
        else canonical_present[-1]
    )
    present_set = set(canonical_present)
    return [q for q in enumerate_fiscal_quarters(start_q, end_q) if q not in present_set]


def discover_faa_sightings_xlsx_urls(
    html: str,
    base_url: str = FAA_SIGHTINGS_INDEX_URL,
) -> dict[str, str]:
    """Parse FAA UAS Sightings report HTML and return `{fiscal_quarter: absolute_xlsx_url}`."""
    found: dict[str, str] = {}
    for raw_href in _HREF_XLSX_RE.findall(html):
        href = raw_href.strip()
        try:
            fq = parse_fiscal_quarter_label(href)
        except ValueError:
            continue
        abs_url = urljoin(base_url, href)
        found.setdefault(fq, abs_url)
    return dict(sorted(found.items(), key=lambda kv: quarter_sort_key(kv[0])))


def _clean_header_token(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r", " ").replace("\n", " ").strip().lower()
    return _WHITESPACE_RE.sub(" ", text)


def _clean_cell_str(val: Any) -> str | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    text = str(val)
    text = _EXCEL_CR_RE.sub("\n", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines).strip()
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        return None
    return cleaned


def _locate_sheet_and_columns(
    wb: openpyxl.Workbook,
) -> tuple[Any, int, dict[str, int]]:
    """Locate the worksheet, 0-based header row index, and column index mapping."""
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        for row_idx, row in enumerate(ws.iter_rows(max_row=15, values_only=True)):
            col_map: dict[str, int] = {}
            for col_idx, cell_val in enumerate(row):
                tok = _clean_header_token(cell_val)
                if not tok:
                    continue
                if _is_date_header(tok) and "event_date" not in col_map:
                    col_map["event_date"] = col_idx
                elif tok in _STATE_HEADERS and "state" not in col_map:
                    col_map["state"] = col_idx
                elif tok in _CITY_HEADERS and "city" not in col_map:
                    col_map["city"] = col_idx
                elif tok in _SUMMARY_HEADERS and "summary" not in col_map:
                    col_map["summary"] = col_idx
            if "event_date" in col_map and (
                "summary" in col_map or "state" in col_map or "city" in col_map
            ):
                return ws, row_idx, col_map
    raise ValueError(f"No valid FAA UAS Sightings header row found in sheets {wb.sheetnames!r}")


def normalize_faa_sightings_workbook(
    xlsx_path: Path,
    fiscal_quarter: str | None = None,
) -> pd.DataFrame:
    """Normalize a single FAA quarterly sightings `.xlsx` workbook into the canonical schema."""
    path = Path(xlsx_path)
    fq = (
        parse_fiscal_quarter_label(fiscal_quarter)
        if fiscal_quarter is not None
        else parse_fiscal_quarter_label(path.name)
    )

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws, header_row_idx, col_map = _locate_sheet_and_columns(wb)
        raw_rows: list[dict[str, Any]] = []
        date_idx = col_map["event_date"]
        state_idx = col_map.get("state")
        city_idx = col_map.get("city")
        summary_idx = col_map.get("summary")

        for row in ws.iter_rows(min_row=header_row_idx + 2, values_only=True):
            if row is None:
                continue
            row_len = len(row)
            raw_date = row[date_idx] if date_idx < row_len else None
            state_val = (
                _clean_cell_str(row[state_idx])
                if state_idx is not None and state_idx < row_len
                else None
            )
            city_val = (
                _clean_cell_str(row[city_idx])
                if city_idx is not None and city_idx < row_len
                else None
            )
            summary_val = (
                _clean_cell_str(row[summary_idx])
                if summary_idx is not None and summary_idx < row_len
                else None
            )
            raw_rows.append(
                {
                    "fiscal_quarter": fq,
                    "raw_date": raw_date,
                    "state": state_val.upper() if state_val is not None else None,
                    "city": city_val.upper() if city_val is not None else None,
                    "summary": summary_val,
                    "source_file": path.name,
                }
            )
    finally:
        wb.close()

    if not raw_rows:
        empty = pd.DataFrame(columns=NORMALIZED_COLUMNS)
        empty["event_date"] = pd.to_datetime(empty["event_date"]).astype("datetime64[ns]")
        return empty

    df = pd.DataFrame(raw_rows)
    parsed_dt = pd.to_datetime(df["raw_date"], format="mixed", errors="coerce")
    if getattr(parsed_dt.dt, "tz", None) is not None:
        parsed_dt = parsed_dt.dt.tz_convert("UTC").dt.tz_localize(None)
    df["event_date"] = parsed_dt.astype("datetime64[ns]")

    has_date = df["event_date"].notna()
    has_summary = df["summary"].notna() & (df["summary"].astype(str).str.strip() != "")
    has_location = df["state"].notna() | df["city"].notna()

    # Keep rows that either have a valid event_date (with non-empty summary or location)
    # or have a genuine summary accompanied by state/city metadata; drop blank/disclaimer footers.
    keep_mask = (has_date & (has_summary | has_location)) | (has_summary & has_location)
    cleaned = df.loc[keep_mask, NORMALIZED_COLUMNS].reset_index(drop=True)
    cleaned["event_date"] = cleaned["event_date"].astype("datetime64[ns]")
    return cleaned


def _download_xlsx_if_needed(
    session: requests.Session,
    url: str,
    dest_path: Path,
    *,
    force: bool = False,
    retries: int = 3,
) -> Path:
    """Download an `.xlsx` file atomically via `.part` unless a valid cached copy exists."""
    if not force and dest_path.is_file() and zipfile.is_zipfile(dest_path):
        return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=45.0) as resp:
                resp.raise_for_status()
                with part_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            handle.write(chunk)
            if not zipfile.is_zipfile(part_path):
                raise RuntimeError(f"Downloaded workbook {url!r} is not a valid OOXML zip archive")
            part_path.replace(dest_path)
            return dest_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if part_path.exists():
                part_path.unlink()
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed downloading {url!r} after {retries} retries: {last_err}")


def fetch_and_normalize_faa_sightings(
    raw_dir: Path,
    *,
    interim_dir: Path | None = None,
    session: requests.Session | None = None,
    index_url: str = FAA_SIGHTINGS_INDEX_URL,
    skip_download: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Scrape/download all quarterly FAA UAS Sightings `.xlsx` files and normalize to Parquet."""
    raw_path = Path(raw_dir)
    xlsx_dir = raw_path / "faa_sightings_xlsx"
    xlsx_dir.mkdir(parents=True, exist_ok=True)
    resolved_interim = (
        Path(interim_dir) if interim_dir is not None else raw_path.parent / "interim"
    )
    resolved_interim.mkdir(parents=True, exist_ok=True)

    workbook_paths: dict[str, Path] = {}
    if not skip_download:
        owns_session = session is None
        active_session = session if session is not None else requests.Session()
        if owns_session:
            active_session.headers.update({"User-Agent": "Mozilla/5.0 CS482-AirspaceGrid/0.1"})
        try:
            resp = active_session.get(index_url, timeout=45.0)
            resp.raise_for_status()
            discovered = discover_faa_sightings_xlsx_urls(resp.text, base_url=index_url)
            if not discovered:
                raise RuntimeError(f"No .xlsx links discovered on FAA sightings page {index_url!r}")
            for fq, url in discovered.items():
                url_tail = url.split("?", 1)[0].rstrip("/").split("/")[-1]
                filename = url_tail if url_tail.lower().endswith(".xlsx") else f"{fq}.xlsx"
                target = xlsx_dir / filename
                _download_xlsx_if_needed(active_session, url, target, force=force)
                workbook_paths[fq] = target
        finally:
            if owns_session:
                active_session.close()
    else:
        for existing in sorted(xlsx_dir.glob("*.xlsx")):
            try:
                fq = parse_fiscal_quarter_label(existing.name)
            except ValueError:
                continue
            workbook_paths[fq] = existing

    if not workbook_paths:
        raise FileNotFoundError(f"No FAA UAS Sightings .xlsx files found in {xlsx_dir}")

    frames: list[pd.DataFrame] = []
    for fq in sorted(workbook_paths, key=quarter_sort_key):
        frames.append(normalize_faa_sightings_workbook(workbook_paths[fq], fiscal_quarter=fq))

    combined = pd.concat(frames, ignore_index=True)
    combined["event_date"] = pd.to_datetime(combined["event_date"], errors="coerce").astype(
        "datetime64[ns]"
    )
    combined["_q_order"] = [quarter_sort_key(q) for q in combined["fiscal_quarter"]]
    combined = (
        combined.sort_values(["_q_order", "event_date", "source_file"], kind="mergesort")
        .drop(columns=["_q_order"])
        .reset_index(drop=True)
    )

    out_parquet = resolved_interim / "faa_sightings_normalized.parquet"
    tmp_parquet = out_parquet.with_suffix(".parquet.part")
    combined.to_parquet(tmp_parquet, index=False)
    tmp_parquet.replace(out_parquet)
    return combined


__all__ = [
    "FAA_SIGHTINGS_INDEX_URL",
    "NORMALIZED_COLUMNS",
    "detect_missing_fiscal_quarters",
    "discover_faa_sightings_xlsx_urls",
    "enumerate_fiscal_quarters",
    "fetch_and_normalize_faa_sightings",
    "normalize_faa_sightings_workbook",
    "parse_fiscal_quarter_label",
    "quarter_sort_key",
]
