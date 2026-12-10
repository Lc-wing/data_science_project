#!/usr/bin/env python3
"""Run the complete CPU pipeline end to end and build the watermarked CPU-preview report.

Steps (each a separate subprocess so a failure stops the chain with a clear message):
  01 download & Day-1 audit (skipped with `--skip-download`; uses existing data/raw),
  02 freeze verification (`--check`, SHA-256 manifest),
  03 statistical & ML analysis (H1a, H1b, H2 LightGBM/TreeSHAP),
  04 counterfactual grid management (H3) & Hengqin-Macao transfer,
  06 figures + unified PDF + 9-gate audit (`--cpu-preview`).
The GPU stage (05) runs only on the remote RTX PRO 6000 machine and is never invoked here.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR: Path = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `run_cpu_pipeline.py`."""
    parser = argparse.ArgumentParser(description="Run the Plan 7 CPU pipeline and CPU preview.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip step 01 (network download/audit) and reuse existing raw data and audit.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip steps 03-04 and only verify the freeze and rebuild the report.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root directory (defaults to plan_7_airspace_grid/).",
    )
    return parser.parse_args(argv)


def build_steps(args: argparse.Namespace) -> list[list[str]]:
    """Return the ordered list of step command lines for the requested options."""
    root = ["--project-root", str(args.project_root)] if args.project_root else []
    steps: list[list[str]] = []
    if not args.skip_download:
        steps.append(["01_download_and_audit.py", *root])
    steps.append(["02_build_grids_and_freeze.py", "--check", *root])
    if not args.skip_analysis:
        steps.append(["03_statistical_and_ml_analysis.py", *root])
        steps.append(["04_grid_management_and_hengqin.py", *root])
    steps.append(["06_build_report.py", "--cpu-preview", *root])
    return steps


def main(argv: list[str] | None = None) -> int:
    """Execute each step in order; stop at the first non-zero exit code."""
    args = parse_args(argv)
    t_all = time.perf_counter()
    for step in build_steps(args):
        cmd = [sys.executable, str(SCRIPTS_DIR / step[0]), *step[1:]]
        print(f"[pipeline] >>> {' '.join(step)}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=False)
        print(
            f"[pipeline] <<< {step[0]} exit={proc.returncode} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        if proc.returncode != 0:
            print(f"[pipeline] FAILED at {step[0]}", flush=True)
            return proc.returncode
    print(f"[pipeline] CPU pipeline complete ({time.perf_counter() - t_all:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
