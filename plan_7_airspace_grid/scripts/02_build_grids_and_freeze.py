#!/usr/bin/env python3
"""Build Section 2 non-leaky FAA panels, KBTP 3D route grids, Hengqin H3 grids & SHA-256 freeze."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from airspace_grid.config import ProjectPaths
from airspace_grid.grid.freeze import (
    FREEZE_MANIFEST_FILENAME,
    freeze_all_panels,
    verify_freeze_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `02_build_grids_and_freeze.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Build and cryptographically freeze Plan 7 FAA, KBTP TrajAir 3D, and "
            "Hengqin-Macao H3 panels (--refreeze to rebuild, --check to verify SHA-256 digests)."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root directory (defaults to plan_7_airspace_grid/).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--check",
        action="store_true",
        help="Verify existing data/frozen/FREEZE_MANIFEST.json SHA-256 digests without rebuilding.",
    )
    mode_group.add_argument(
        "--refreeze",
        action="store_true",
        help="Rebuild all data/frozen/* artifacts from raw/interim inputs and update manifest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute freeze build or cryptographic verification check."""
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.project_root)
    manifest_path = paths.frozen_dir / FREEZE_MANIFEST_FILENAME

    if args.check:
        result = verify_freeze_manifest(paths.frozen_dir)
        print(json.dumps(result, indent=2))
        return 0

    if manifest_path.is_file() and not args.refreeze:
        result = verify_freeze_manifest(paths.frozen_dir)
        print(
            json.dumps(
                {
                    "mode": "verified_existing_freeze",
                    **result,
                },
                indent=2,
            )
        )
        return 0

    written_manifest = freeze_all_panels(paths)
    verify_result = verify_freeze_manifest(paths.frozen_dir)
    manifest_data = json.loads(written_manifest.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "mode": "refrozen",
                "manifest_path": str(written_manifest),
                "verification": verify_result,
                "summary": manifest_data.get("summary", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
