#!/usr/bin/env python3
"""Build Figures 1-2, compile the unified 5-section CS482 PDF, and run the 9-gate audit.

`--cpu-preview` (default when no GPU artifacts exist) watermarks the PDF
"CPU PREVIEW – GPU results pending" and reports GPU rows as pending. `--require-gpu-results`
is the final-submission mode: Gate 9 fails (exit 1) unless a real `gpu_run_metadata.json`
from the remote RTX PRO 6000 run and `table2_gpu_ablation.csv` are present.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from airspace_grid.config import ProjectPaths
from airspace_grid.report import build_and_audit_cs482_pdf


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `06_build_report.py`."""
    parser = argparse.ArgumentParser(
        description="Render, compile and audit the unified CS482 Plan 7 report PDF."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cpu-preview",
        action="store_true",
        help="Watermarked preview; GPU provenance gate reported as PENDING (default).",
    )
    mode.add_argument(
        "--require-gpu-results",
        action="store_true",
        help="Final submission mode: fail unless real RTX PRO 6000 GPU artifacts exist.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root directory (defaults to plan_7_airspace_grid/).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Reuse existing figures in outputs/figures/ instead of re-rendering them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns 0 when the audit verdict passes for the selected mode."""
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.project_root)
    t0 = time.perf_counter()
    res = build_and_audit_cs482_pdf(
        require_gpu_results=bool(args.require_gpu_results),
        paths=paths,
        build_figures=not args.skip_figures,
    )
    print(f"[06] PDF: {res['pdf_path']}")
    print(f"[06] Audit: {res['audit_path']}")
    print(f"[06] Main-text pages: {res['main_text_pages']:.2f}")
    print(f"[06] Claims traced: {res['claims_traced']}/{res['claims_total']}")
    for gid, gate in res["gates"].items():
        print(f"[06] Gate {gid}: {gate['status']} — {gate['detail']}")
    print(f"[06] Verdict: {res['verdict']} ({time.perf_counter() - t0:.1f}s)")
    return 0 if res["verdict"].startswith(("PASS", "CPU PREVIEW PASS")) else 1


if __name__ == "__main__":
    sys.exit(main())
