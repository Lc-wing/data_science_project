#!/usr/bin/env python3
"""Run Task 5 counterfactual 3D corridor management (H3: P0/P1/P2) & Hengqin-Macao transfer."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from airspace_grid.analysis.hengqin_transfer import run_hengqin_transfer_analysis
from airspace_grid.analysis.management import (
    DEFAULT_VAL_THRESHOLD_GRID,
    run_management_analysis,
)
from airspace_grid.config import RANDOM_SEED, ProjectPaths
from airspace_grid.grid.freeze import verify_freeze_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `04_grid_management_and_hengqin.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify frozen SHA-256 manifest, run KBTP 3D route-grid counterfactual rerouting "
            "and terminal slot-holding Pareto evaluation (P0 vs P1 vs P2-LGBM + optional P2-GPU), "
            "and execute the Hengqin-Macao H3 Res-8 two-tier monsoon capacity stress-test."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root directory (defaults to plan_7_airspace_grid/).",
    )
    parser.add_argument(
        "--max-detour-pct",
        type=float,
        default=15.0,
        help="Val operational budget ceiling on mean flight detour overhead (%%, default: 15.0).",
    )
    parser.add_argument(
        "--max-mean-delay-s",
        type=float,
        default=60.0,
        help="Val operational budget ceiling on mean pre-entry slot delay (s, default: 60).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Day-block bootstrap replicate count for H3 Test 95%% CIs (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Verify frozen manifest and run H3 3D management + Hengqin-Macao transfer pipelines."""
    t0 = time.perf_counter()
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.project_root)
    paths.ensure_dirs()

    freeze_check = verify_freeze_manifest(paths.frozen_dir)

    t_mgt = time.perf_counter()
    mgt = run_management_analysis(
        paths,
        val_threshold_grid=DEFAULT_VAL_THRESHOLD_GRID,
        max_detour_pct=args.max_detour_pct,
        max_mean_delay_s=args.max_mean_delay_s,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    dt_mgt = round(time.perf_counter() - t_mgt, 2)

    t_hq = time.perf_counter()
    hq = run_hengqin_transfer_analysis(paths)
    dt_hq = round(time.perf_counter() - t_hq, 2)

    summary = {
        "freeze_verified": freeze_check["verified"],
        "artifact_count_checked": freeze_check["artifact_count"],
        "runtime_seconds": {
            "h3_grid_management": dt_mgt,
            "hengqin_macao_transfer": dt_hq,
            "total": round(time.perf_counter() - t0, 2),
        },
        "highlights": {
            "arms_evaluated": mgt["arms_evaluated"],
            "gpu_fused_included": mgt["gpu_fused_included"],
            "policies_test": mgt["policies_test"],
            "hengqin_grid_summary": hq["grid_summary"],
            "hengqin_cross_border_corridor_rows": len(hq["cross_border_corridor_stress_test"]),
        },
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
