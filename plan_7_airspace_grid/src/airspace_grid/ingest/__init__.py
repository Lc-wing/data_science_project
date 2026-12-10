"""Multi-source data downloaders, normalizers, and Day-1 completeness/provenance auditor."""

from __future__ import annotations

from airspace_grid.ingest.audit import run_day1_audit
from airspace_grid.ingest.faa_sightings import (
    detect_missing_fiscal_quarters,
    discover_faa_sightings_xlsx_urls,
    fetch_and_normalize_faa_sightings,
    normalize_faa_sightings_workbook,
    parse_fiscal_quarter_label,
)
from airspace_grid.ingest.faa_uasfm import (
    compute_ceiling_cliff_index,
    fetch_faa_uasfm_summary_and_hubs,
    summarize_uasfm_airports,
)
from airspace_grid.ingest.hengqin_macao import (
    fetch_hengqin_macao_layers,
    parse_osm_height_m,
)
from airspace_grid.ingest.trajair import (
    fetch_trajair_archive,
    inspect_trajair_archives,
    stream_download_with_resume,
)

__all__ = [
    "compute_ceiling_cliff_index",
    "detect_missing_fiscal_quarters",
    "discover_faa_sightings_xlsx_urls",
    "fetch_and_normalize_faa_sightings",
    "fetch_faa_uasfm_summary_and_hubs",
    "fetch_hengqin_macao_layers",
    "fetch_trajair_archive",
    "inspect_trajair_archives",
    "normalize_faa_sightings_workbook",
    "parse_fiscal_quarter_label",
    "parse_osm_height_m",
    "run_day1_audit",
    "stream_download_with_resume",
    "summarize_uasfm_airports",
]
