"""Layer 1-3 econometric, LightGBM/TreeSHAP, DL/LLM, 3D management, and Hengqin transfer modules."""

from __future__ import annotations

import importlib
from typing import Any

from airspace_grid.analysis.hengqin_transfer import (
    ISSUE_C5_SYNOPTIC_WIND_CAVEAT,
    compute_vmmc_tiered_ceiling_m,
    run_hengqin_macao_transfer,
    run_hengqin_transfer_analysis,
)
from airspace_grid.analysis.layer1_faa_static import run_h1a_faa_static_analysis
from airspace_grid.analysis.layer2_econometrics import run_h1b_trajair_panel_econometrics
from airspace_grid.analysis.layer2_lgbm_shap import run_h2_cpu_baselines_and_lgbm
from airspace_grid.analysis.management import (
    DEFAULT_VAL_THRESHOLD_GRID,
    discover_prediction_arms,
    evaluate_management_policies,
    run_management_analysis,
)

__all__ = [
    "DEFAULT_VAL_THRESHOLD_GRID",
    "ISSUE_C5_SYNOPTIC_WIND_CAVEAT",
    "compute_vmmc_tiered_ceiling_m",
    "discover_prediction_arms",
    "dl",
    "evaluate_management_policies",
    "run_h1a_faa_static_analysis",
    "run_h1b_trajair_panel_econometrics",
    "run_h2_cpu_baselines_and_lgbm",
    "run_hengqin_macao_transfer",
    "run_hengqin_transfer_analysis",
    "run_management_analysis",
]


def __getattr__(name: str) -> Any:
    if name == "dl":
        return importlib.import_module("airspace_grid.analysis.dl")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
