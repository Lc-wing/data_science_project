#!/usr/bin/env python3
"""Run Task 4 statistical econometrics (H1a, H1b), calibrated LightGBM (H2 CPU) & TreeSHAP."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from airspace_grid.analysis.layer1_faa_static import run_h1a_faa_static_analysis
from airspace_grid.analysis.layer2_econometrics import run_h1b_trajair_panel_econometrics
from airspace_grid.analysis.layer2_lgbm_shap import run_h2_cpu_baselines_and_lgbm
from airspace_grid.config import RANDOM_SEED, ProjectPaths
from airspace_grid.grid.freeze import verify_freeze_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `03_statistical_and_ml_analysis.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify frozen SHA-256 manifest and execute H1a FAA spatial/count GLMs, "
            "H1b KBTP 3D panel econometrics (Bartlett Driscoll-Kraay SEs), and H2 CPU "
            "baselines + Val-OOF calibrated Global LightGBM + TreeSHAP."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root directory (defaults to plan_7_airspace_grid/).",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=999,
        help="Monte Carlo permutation count for Global & Local Moran's I (default: 999).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Day-block bootstrap replicate count for H2 Test 95%% CIs (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Verify frozen manifest and run H1a, H1b, and H2 CPU pipelines end to end."""
    t0 = time.perf_counter()
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.project_root)
    paths.ensure_dirs()

    freeze_check = verify_freeze_manifest(paths.frozen_dir)

    t_h1a = time.perf_counter()
    h1a = run_h1a_faa_static_analysis(paths, permutations=args.permutations, seed=args.seed)
    dt_h1a = round(time.perf_counter() - t_h1a, 2)

    t_h1b = time.perf_counter()
    h1b = run_h1b_trajair_panel_econometrics(paths)
    dt_h1b = round(time.perf_counter() - t_h1b, 2)

    t_h2 = time.perf_counter()
    h2 = run_h2_cpu_baselines_and_lgbm(paths, n_boot=args.n_boot, seed=args.seed)
    dt_h2 = round(time.perf_counter() - t_h2, 2)

    summary = {
        "freeze_verified": freeze_check["verified"],
        "artifact_count_checked": freeze_check["artifact_count"],
        "runtime_seconds": {
            "h1a_faa_static": dt_h1a,
            "h1b_trajair_econometrics": dt_h1b,
            "h2_lgbm_and_treeshap": dt_h2,
            "total": round(time.perf_counter() - t0, 2),
        },
        "highlights": {
            "h1a_pit_moran_I": h1a["morans_i"]["by_hub"]
            .get("PIT", {})
            .get("cell_cliff_max_ft", {})
            .get("moran_I"),
            "h1a_gold_test_macro_f1": h1a["nlp_regex_baseline_gold_240"]
            .get("test", {})
            .get("macro_f1_3task"),
            "h1b_confirmatory_tests": len(h1b["confirmatory_family_holm"]),
            "h2_calibration_winner": h2["val_oof_calibration"]["winner_method"],
            "h2_full_grid_flow_deviance_lgbm": h2["test_metrics"]["full_grid"]["y_flow"][
                "global_lightgbm"
            ]["poisson_deviance"],
            "h2_active_hazard_pr_auc_lgbm_cal": h2["test_metrics"]["active_corridor"]["y_hazard"][
                "global_lightgbm_calibrated"
            ]["pr_auc"],
            "prediction_artifacts": h2["prediction_artifacts"],
            "treeshap_additivity": h2["treeshap_additivity"],
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
