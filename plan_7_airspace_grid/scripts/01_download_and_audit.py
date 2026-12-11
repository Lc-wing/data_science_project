#!/usr/bin/env python3
"""Stage 01: Multi-source downloaders & Day-1 completeness audit (`--skip-download` supported)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from airspace_grid.config import FAA_HUB_AIRPORTS, ProjectPaths
from airspace_grid.ingest import (
    fetch_and_normalize_faa_sightings,
    fetch_faa_uasfm_summary_and_hubs,
    fetch_hengqin_macao_layers,
    fetch_trajair_archive,
    run_day1_audit,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live ingestion or offline `--skip-download` Day-1 auditing."""
    parser = argparse.ArgumentParser(
        description="Download Plan 7 multi-source airspace data & run Day-1 completeness audit."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root (defaults to plan_7_airspace_grid/).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        default=False,
        help="Run strictly offline using cached raw archives without outbound network requests.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-download raw sources even if valid cached copies already exist on disk.",
    )
    parser.add_argument(
        "--sibling-plan5-raw",
        type=Path,
        default=None,
        help="Optional path to sibling plan_5_spatial_equity/data/raw Macao GIS cache.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute multi-source ingestion (unless `--skip-download`) followed by Day-1 audit."""
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.project_root)
    paths.ensure_dirs()

    if not args.skip_download:
        print("[01/4] Fetching FAA UAS Facility Maps (LAANC) nationwide morphology & hub grids...")
        airports_df, hubs_gdf = fetch_faa_uasfm_summary_and_hubs(
            paths.raw_dir,
            FAA_HUB_AIRPORTS,
            force=args.force,
        )
        total_cells = int(airports_df["total_cells"].sum())
        print(
            f"       -> {len(airports_df)} airports ({total_cells} cells), "
            f"{len(hubs_gdf)} hub polygons."
        )

        print("[02/4] Fetching & normalizing FAA UAS Sightings quarterly .xlsx reports...")
        sightings_df = fetch_and_normalize_faa_sightings(
            paths.raw_dir,
            interim_dir=paths.interim_dir,
            force=args.force,
        )
        print(
            f"       -> {len(sightings_df)} normalized sightings across "
            f"{sightings_df['fiscal_quarter'].nunique()} published quarters."
        )

        print("[03/4] Fetching & verifying CMU AirLab TrajAir Figshare 14866251 archives...")
        traj_info = fetch_trajair_archive(paths.raw_dir, force=args.force)
        print(
            f"       -> {traj_info['adsb_day_count']} ADS-B day folders, "
            f"{traj_info['weather_csv_rows']} ASOS weather rows."
        )

        print("[04/4] Fetching Hengqin-Macao 2024-2025 hourly wind & OSM/AIP spatial layers...")
        hm_layers = fetch_hengqin_macao_layers(
            paths.raw_dir,
            sibling_plan5_raw=args.sibling_plan5_raw,
            force=args.force,
        )
        print(f"       -> {len(hm_layers)} Hengqin-Macao layers cached.")

    print("[Audit] Running Day-1 completeness, gap & SHA-256 provenance audit...")
    audit = run_day1_audit(
        paths.raw_dir,
        paths.outputs_dir,
        interim_dir=paths.interim_dir,
    )
    print(f"[Audit] all_checks_passed={audit['all_checks_passed']}")
    print(f"        provenance -> {paths.raw_dir / 'data_provenance.json'}")
    print(f"        day1_audit -> {paths.metrics_dir / 'day1_audit.json'}")

    if not audit["all_checks_passed"]:
        failed = [k for k, ok in audit["checks"].items() if not ok]
        print(f"[Audit] FAILED checks: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
