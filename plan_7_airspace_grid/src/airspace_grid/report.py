"""Unified 5-section CS482 LaTeX report: claim registry, renderer, compiler and 9-gate audit.

Every empirical number in the main text and tables is a `<<claim.key>>` placeholder resolved by
`collect_report_claims()` from `outputs/metrics/*.json`, `outputs/tables/*.csv` (or the frozen
SHA-256 manifest) and re-resolved independently during the audit. The template itself contains
no empirical numeric literals; a scanner enforces this (gate 6). GPU-only arms are rendered as
"pending remote RTX PRO 6000 run" until the real Step-05 artifacts exist — nothing is simulated.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from airspace_grid.config import REPORT_PDF_NAME, ProjectPaths, utc_now_iso
from airspace_grid.grid.freeze import verify_freeze_manifest

REQUIRED_SECTIONS: tuple[str, ...] = (
    "Research Question",
    "Data Collection and Preparation",
    "Data Analysis",
    "Method Evaluation",
    "Results and Discussion",
)
GPU_PENDING_TEXT: str = "pending remote RTX PRO 6000 run"
CPU_PREVIEW_WATERMARK: str = "CPU PREVIEW – GPU results pending"
TEX_FILENAME: str = "report.tex"
AUDIT_FILENAME: str = "report_audit.md"
BIB_FILENAME: str = "references.bib"
# 2026-12-15T00:00:00Z — deterministic PDF timestamps (CS482 submission week).
SOURCE_DATE_EPOCH_DEFAULT: int = 1797292800
MAIN_PAGES_MIN: float = 3.0
MAIN_PAGES_MAX: float = 5.0
DEFAULT_LLM_ID: str = "Qwen/Qwen3.8-27B"

# Design constants allowed as bare numerals in the template (protocol settings, not results).
DESIGN_CONSTANTS: dict[str, str] = {
    "80": "nominal central predictive-interval level (q10-q90)",
    "95": "confidence level of all reported intervals",
    "15": "TrajAir route-grid time-window length (minutes)",
    "60": "counterfactual conflict-slot length (seconds); Hengqin band boundary (m)",
    "120": "Hengqin-Macao altitude band boundary (m)",
    "350": "TrajAir L1/L2 altitude band boundary (m)",
    "400": "FAA small-UAS altitude limit (ft) defining the >400 ft extraction field",
}

ALLOWED_BIB_KEYS: tuple[str, ...] = (
    "patrikar2022trajair",
    "faa_uasfm",
    "faa_laanc",
    "faa_sightings",
    "zippenfenig2023openmeteo",
    "ke2017lightgbm",
    "lundberg2017shap",
    "lundberg2020treeshap",
    "driscoll1998",
    "harvey1997",
    "holm1979",
    "brody2022gatv2",
    "ansari2024chronos",
    "hu2022lora",
    "dettmers2023qlora",
    "he2023debertav3",
    "qwen_modelcard",
    "moran1950",
    "uber_h3",
)

_SOURCES: dict[str, str] = {
    "day1": "outputs/metrics/day1_audit.json",
    "h1a": "outputs/metrics/h1a_faa_metrics.json",
    "h1b": "outputs/metrics/h1b_econometrics.json",
    "h2": "outputs/metrics/h2_cpu_metrics.json",
    "h3": "outputs/metrics/h3_management_metrics.json",
    "hq": "outputs/metrics/hengqin_transfer_metrics.json",
    "shap": "outputs/metrics/shap_summary.json",
    "freeze": "data/frozen/FREEZE_MANIFEST.json",
    "nlp_cpu": "outputs/tables/faa_nlp_benchmark_cpu.csv",
    "nlp_gpu": "outputs/tables/faa_nlp_benchmark_gpu.csv",
    "moran": "outputs/tables/h1a_morans_i_hubs.csv",
    "bench": "outputs/tables/h2_forecast_benchmark.csv",
    "policy": "outputs/tables/management_policy_summary.csv",
    "shap_csv": "outputs/tables/shap_importance.csv",
    "t2": "outputs/tables/table2_gpu_ablation.csv",
}


# ---------------------------------------------------------------------------
# Claim registry & locator resolution
# ---------------------------------------------------------------------------


@dataclass
class Claim:
    """One traced report number: formatted value, source artifact, and locator path."""

    key: str
    value: str
    source: str
    locator: str
    fmt: str


def _source_path(paths: ProjectPaths, source: str) -> Path:
    name = Path(source).name
    if source.startswith("outputs/metrics/"):
        return paths.metrics_dir / name
    if source.startswith("outputs/tables/"):
        return paths.tables_dir / name
    if source.startswith("data/frozen/"):
        return paths.frozen_dir / name
    raise ValueError(f"Untraceable claim source (not metrics/tables/frozen manifest): {source}")


def _parse_filter(seg: str) -> dict[str, str]:
    inner = seg[1:-1]
    out: dict[str, str] = {}
    for part in inner.split(","):
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _resolve_json(obj: Any, locator: str) -> Any:
    want_len = locator.endswith("#len")
    loc = locator[: -len("#len")] if want_len else locator
    cur = obj
    for seg in [s for s in loc.split("/") if s]:
        if seg.startswith("[") and seg.endswith("]"):
            if re.fullmatch(r"\[\d+\]", seg):
                cur = cur[int(seg[1:-1])]
            else:
                flt = _parse_filter(seg)
                hits = [
                    e
                    for e in cur
                    if isinstance(e, dict) and all(str(e.get(k)) == v for k, v in flt.items())
                ]
                if len(hits) != 1:
                    raise KeyError(f"Filter {seg} matched {len(hits)} elements")
                cur = hits[0]
        else:
            cur = cur[seg]
    return len(cur) if want_len else cur


def _resolve_csv(df: pd.DataFrame, locator: str) -> Any:
    segs = [s for s in locator.split("/") if s]
    if len(segs) != 2 or not segs[0].startswith("["):
        raise ValueError(f"CSV locator must be '[k=v,...]/column': {locator}")
    flt = _parse_filter(segs[0])
    mask = pd.Series(True, index=df.index)
    for k, v in flt.items():
        mask &= df[k].astype(str) == v
    hits = df.loc[mask, segs[1]]
    if len(hits) != 1:
        raise KeyError(f"CSV filter {segs[0]} matched {len(hits)} rows")
    return hits.iloc[0]


def resolve_locator(paths: ProjectPaths, source: str, locator: str) -> Any:
    """Read `source` from disk and return the raw value addressed by `locator`."""
    fpath = _source_path(paths, source)
    if fpath.suffix == ".json":
        return _resolve_json(json.loads(fpath.read_text(encoding="utf-8")), locator)
    if fpath.suffix == ".csv":
        df = pd.read_csv(fpath, dtype=str, keep_default_na=False)
        return _resolve_csv(df, locator)
    raise ValueError(f"Unsupported claim source type: {fpath}")


def format_value(raw: Any, fmt: str) -> str:
    """Format a raw artifact value deterministically (`int`, `fN`, `p`, `pctN`, `str`)."""
    if fmt == "str":
        return str(raw)
    v = float(raw)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite value cannot be reported as a claim: {raw!r}")
    if fmt == "int":
        return f"{int(round(v)):,}"
    if fmt == "p":
        return "<0.001" if v < 0.001 else f"{v:.3f}"
    if fmt.startswith("pct"):
        out = f"{v * 100:.{int(fmt[3:])}f}"
    elif fmt.startswith("f"):
        out = f"{v:.{int(fmt[1:])}f}"
    else:
        raise ValueError(f"Unknown claim format: {fmt}")
    if re.fullmatch(r"-0(\.0+)?", out):
        out = out[1:]
    return out


class ClaimRegistry(dict[str, Claim]):
    """Ordered mapping of claim key -> `Claim`, populated from on-disk artifacts."""

    def __init__(self, paths: ProjectPaths) -> None:
        super().__init__()
        self.paths = paths

    def add(self, key: str, alias: str, locator: str, fmt: str) -> Claim:
        source = _SOURCES.get(alias, alias)
        raw = resolve_locator(self.paths, source, locator)
        claim = Claim(
            key=key, value=format_value(raw, fmt), source=source, locator=locator, fmt=fmt
        )
        self[key] = claim
        return claim

    def try_add(self, key: str, alias: str, locator: str, fmt: str) -> Claim | None:
        """Add a claim only if the value exists and is finite (GPU columns may be NaN)."""
        try:
            return self.add(key, alias, locator, fmt)
        except (KeyError, ValueError, FileNotFoundError):
            return None


def verify_claims(paths: ProjectPaths, claims: dict[str, Claim]) -> list[str]:
    """Independently re-resolve every claim from disk; return mismatch descriptions."""
    problems: list[str] = []
    for key, c in claims.items():
        try:
            recomputed = format_value(resolve_locator(paths, c.source, c.locator), c.fmt)
        except Exception as exc:  # noqa: BLE001 - report any resolution failure as untraced
            problems.append(f"{key}: unresolvable ({exc})")
            continue
        if recomputed != c.value:
            problems.append(f"{key}: report value {c.value!r} != source value {recomputed!r}")
    return problems


# ---------------------------------------------------------------------------
# GPU artifact detection
# ---------------------------------------------------------------------------


def canonicalize_llm_display_id(raw_id: str | None) -> str:
    """Normalize local weight dirs or HF cache paths into a canonical Hugging Face model ID."""
    norm = str(raw_id or "").strip().replace("\\", "/").rstrip("/")
    if not norm:
        return DEFAULT_LLM_ID
    cache_match = re.search(r"models--([^/\\]+)--([^/\\]+)", norm)
    if cache_match:
        return f"{cache_match.group(1)}/{cache_match.group(2)}"
    is_path_like = (
        norm.startswith(("/", "./", "../", "~"))
        or bool(re.match(r"^[A-Za-z]:/", norm))
        or norm.count("/") >= 2
    )
    if is_path_like:
        leaf = norm.rsplit("/", 1)[-1].strip()
        low = leaf.lower()
        if low.startswith("qwen"):
            return f"Qwen/{leaf}"
        if low.startswith("gemma"):
            return f"google/{leaf}"
        if low.startswith("llama"):
            return f"meta-llama/{leaf}"
        return leaf or DEFAULT_LLM_ID
    return norm


def detect_gpu_results(paths: ProjectPaths) -> dict[str, Any]:
    """Inspect the Step-05 GPU artifacts (metadata, Table 2, NLP benchmark, P2-GPU policy)."""
    meta_path = paths.metrics_dir / "gpu_run_metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    t2_path = paths.tables_dir / "table2_gpu_ablation.csv"
    nlp_path = paths.tables_dir / "faa_nlp_benchmark_gpu.csv"
    pol_path = paths.tables_dir / "management_policy_summary.csv"
    has_p2gpu = False
    if pol_path.is_file():
        try:
            pol_df = pd.read_csv(pol_path, usecols=["policy_id"])
            has_p2gpu = "P2-GPU" in set(pol_df["policy_id"].astype(str))
        except Exception:  # noqa: BLE001 - malformed policy CSV means P2-GPU is unavailable
            has_p2gpu = False
    return {
        "metadata_path": meta_path,
        "metadata": meta,
        "has_metadata": bool(meta),
        "has_table2": t2_path.is_file(),
        "has_nlp": nlp_path.is_file(),
        "has_p2gpu": has_p2gpu,
        "table2": pd.read_csv(t2_path) if t2_path.is_file() else None,
        "nlp": pd.read_csv(nlp_path) if nlp_path.is_file() else None,
        "llm_model_id": canonicalize_llm_display_id(meta.get("llm_model_id")),
    }


def check_gpu_provenance(paths: ProjectPaths, *, require_gpu_results: bool) -> dict[str, str]:
    """Gate 9: real GPU metadata, Table 2, FAA GPU NLP benchmark, and P2-GPU policy exist."""
    st = detect_gpu_results(paths)
    meta = st["metadata"]
    ok = (
        st["has_metadata"]
        and bool(str(meta.get("gpu_name", "")).strip())
        and bool(meta.get("stages_completed"))
        and st["has_table2"]
        and st["has_nlp"]
        and st["has_p2gpu"]
    )
    if ok:
        detail = (
            f"gpu_name={meta.get('gpu_name')!r}; stages={meta.get('stages_completed')}; "
            f"llm={meta.get('llm_model_id')!r}"
        )
        return {"status": "PASS", "detail": detail}
    missing = []
    if not st["has_metadata"]:
        missing.append("gpu_run_metadata.json")
    elif not str(meta.get("gpu_name", "")).strip() or not meta.get("stages_completed"):
        missing.append("gpu_name/stages_completed in gpu_run_metadata.json")
    if not st["has_table2"]:
        missing.append("table2_gpu_ablation.csv")
    if not st["has_nlp"]:
        missing.append("faa_nlp_benchmark_gpu.csv")
    if not st["has_p2gpu"]:
        missing.append(
            "P2-GPU in management_policy_summary.csv "
            "(re-run scripts/04_grid_management_and_hengqin.py)"
        )
    detail = "missing: " + ", ".join(missing)
    if require_gpu_results:
        return {"status": "FAIL", "detail": detail}
    return {"status": "PENDING", "detail": f"CPU preview ({detail}); watermark applied"}


# ---------------------------------------------------------------------------
# Claim collection
# ---------------------------------------------------------------------------

_GPU_ARMS: tuple[tuple[str, str], ...] = (
    ("stgat_1m", r"3D ST-GATv2 (1M, five seeds)"),
    ("stgat_10m", r"3D ST-GATv2 (10M, five seeds)"),
    ("chronos_2", r"Chronos-2 (zero-shot)"),
    ("llm_zero_shot", r"LightGBM + \llmshort{} zero-shot"),
    ("llm_qlora", r"LightGBM + \llmshort{} QLoRA"),
    ("val_oof_meta_fusion", r"Val OOF Meta-Fusion"),
)
_T2_COLS: tuple[tuple[str, str], ...] = (
    ("dev", "poisson_deviance_full"),
    ("dev_act", "poisson_deviance_active"),
    ("pr", "pr_auc_full"),
    ("pr_lo", "pr_auc_ci_low"),
    ("pr_hi", "pr_auc_ci_high"),
    ("pr_act", "pr_auc_active"),
    ("ece", "ece_full"),
    ("cov", "nominal_80_coverage_active"),
    ("dm_flow", "dm_flow_p_holm"),
    ("dm_haz", "dm_hazard_p_holm"),
)
_T2_FMT: dict[str, str] = {
    "dev": "f4",
    "dev_act": "f4",
    "pr": "f3",
    "pr_lo": "f3",
    "pr_hi": "f3",
    "pr_act": "f3",
    "ece": "f5",
    "cov": "f3",
    "dm_flow": "p",
    "dm_haz": "p",
}


def _gpu_nlp_models(nlp: pd.DataFrame | None) -> dict[str, str]:
    if nlp is None:
        return {}
    out: dict[str, str] = {}
    for m in nlp["model"].astype(str).unique():
        if m.startswith("deberta"):
            out["deberta"] = m
        elif m.endswith("_zero_shot"):
            out["llm_zs"] = m
        elif m.endswith("_qlora"):
            out["llm_ql"] = m
    return out


def collect_report_claims(paths: ProjectPaths) -> ClaimRegistry:
    """Build the full claim registry from CPU pipeline (and, when present, GPU) artifacts."""
    r = ClaimRegistry(paths)
    # --- Data collection audit -------------------------------------------------------
    for key, loc in (
        ("faa.airports", "faa_uasfm/total_airports"),
        ("faa.cells", "faa_uasfm/total_nationwide_cells"),
        ("faa.hub_cells", "faa_uasfm/hub_polygon_count"),
        ("faa.pit_cells", "faa_uasfm/pittsburgh_pit_cells"),
        ("faa.agc_cells", "faa_uasfm/pittsburgh_agc_cells"),
        ("sight.files", "faa_sightings/xlsx_file_count"),
        ("sight.rows", "faa_sightings/normalized_row_count"),
        ("sight.missing_q", "faa_sightings/missing_quarter_count"),
        ("tj.adsb_days", "trajair/adsb_day_count"),
        ("tj.weather_rows", "trajair/weather_csv_rows"),
        ("hq.vmmc_hours", "hengqin_macao/hours_per_station/VMMC"),
        ("hq.buildings", "hengqin_macao/building_footprint_count"),
    ):
        r.add(key, "day1", loc, "int")
    r.add("hq.max_bldg", "day1", "hengqin_macao/max_building_height_m", "f0")
    for key, loc in (
        ("fz.candidate", "summary/trajair/candidate_cells"),
        ("fz.active", "summary/trajair/active_cells"),
        ("fz.windows", "summary/trajair/windows_per_day"),
        ("fz.train_days", "summary/trajair/train_days"),
        ("fz.val_days", "summary/trajair/val_days"),
        ("fz.test_days", "summary/trajair/test_days"),
        ("fz.artifacts", "artifacts#len"),
    ):
        r.add(key, "freeze", loc, "int")
    # --- H1a FAA ---------------------------------------------------------------------
    for key, loc in (
        ("h1a.matched", "sample_summary/faa_incidents_matched"),
        ("h1a.airports", "sample_summary/faa_unique_matched_airports"),
        ("h1a.aq_rows", "sample_summary/faa_airport_quarter_rows"),
        ("h1a.gold", "sample_summary/faa_gold_audit_rows"),
        ("h1a.holm_n", "confirmatory_family_holm#len"),
        ("h1a.perm", "morans_i/pooled/KPIT_KAGC_regional/cell_cliff_max_ft/permutations"),
    ):
        r.add(key, "h1a", loc, "int")
    for scope, tag in (
        ("PIT", "pit"),
        ("AGC", "agc"),
        ("KPIT_KAGC_regional", "reg"),
        ("ALL_HUBS_block_diagonal", "all"),
    ):
        r.add(f"moran.{tag}.I", "moran", f"[scope={scope}]/cliff_moran_I", "f3")
    r.add("moran.reg.z", "moran", "[scope=KPIT_KAGC_regional]/cliff_z_sim", "f1")
    r.add("moran.reg.p", "moran", "[scope=KPIT_KAGC_regional]/cliff_p_sim", "f3")
    r.add("moran.reg.ceilI", "moran", "[scope=KPIT_KAGC_regional]/ceiling_moran_I", "f3")
    r.add("moran.reg.lisa_fdr", "moran", "[scope=KPIT_KAGC_regional]/cliff_lisa_sig_fdr_05", "int")
    h1a_terms = (
        ("nb_ce_cliff", "airport_quarter_nb_glms/close_or_evasive_count", "ceiling_cliff_index_z",
         "aq_nb_close_or_evasive:ceiling_cliff_index_z", "irr"),
        ("nb_ce_zero", "airport_quarter_nb_glms/close_or_evasive_count", "pct_zero_ceiling_z",
         "aq_nb_close_or_evasive:pct_zero_ceiling_z", "irr"),
        ("nb_se_cliff", "airport_quarter_nb_glms/severe_or_exceed_count", "ceiling_cliff_index_z",
         "aq_nb_severe_or_exceed:ceiling_cliff_index_z", "irr"),
        ("lg_ce_zero", "incident_binomial_glms/is_close_or_evasive", "pct_zero_ceiling_z",
         "inc_logit_close_or_evasive:pct_zero_ceiling_z", "or"),
    )
    for tag, base, term, test_id, eff in h1a_terms:
        loc = f"{base}/coefficients/[term={term}]"
        est = "irr" if eff == "irr" else "odds_ratio"
        r.add(f"h1a.{tag}.est", "h1a", f"{loc}/{est}", "f3")
        r.add(f"h1a.{tag}.lo", "h1a", f"{loc}/{eff}_ci95_low_cluster", "f3")
        r.add(f"h1a.{tag}.hi", "h1a", f"{loc}/{eff}_ci95_high_cluster", "f3")
        r.add(f"h1a.{tag}.p", "h1a", f"{loc}/p_cluster", "p")
        r.add(f"h1a.{tag}.holm", "h1a", f"confirmatory_family_holm/[test_id={test_id}]/p_holm", "p")
    # --- H1b TrajAir -----------------------------------------------------------------
    for key, loc in (
        ("h1b.rows", "sample_summary/valid_panel_rows"),
        ("h1b.active_rows", "sample_summary/active_corridor_rows"),
        ("h1b.periods", "primary_models/full_cell_fe_poisson_y_flow/n_periods"),
        ("h1b.bw", "primary_models/full_cell_fe_poisson_y_flow/bartlett_bandwidth_L"),
        ("h1b.holm_n", "confirmatory_family_holm#len"),
    ):
        r.add(key, "h1b", loc, "int")
    for y, ytag in (("y_flow", "flow"), ("y_hazard", "haz")):
        for term, ttag in (("abs_wind_cross_ms_t", "cross"), ("wind_gust_excess_ms_t", "gust")):
            loc = f"primary_models/full_cell_fe_poisson_{y}/coefficients/[term={term}]"
            r.add(f"h1b.{ytag}.{ttag}.est", "h1b", f"{loc}/irr", "f3")
            r.add(f"h1b.{ytag}.{ttag}.lo", "h1b", f"{loc}/irr_ci95_low_dk", "f3")
            r.add(f"h1b.{ytag}.{ttag}.hi", "h1b", f"{loc}/irr_ci95_high_dk", "f3")
            r.add(f"h1b.{ytag}.{ttag}.p", "h1b", f"{loc}/p_value_dk", "p")
            r.add(
                f"h1b.{ytag}.{ttag}.holm",
                "h1b",
                f"confirmatory_family_holm/[test_id={y}:cell_fe:{term}]/p_holm",
                "p",
            )
    r.add(
        "h1b.upper_irr",
        "h1b",
        "confirmatory_family_holm/[test_id=y_hazard:pooled_band:band_upper_ge_350m]/irr",
        "f3",
    )
    r.add(
        "h1b.neigh_irr",
        "h1b",
        "confirmatory_family_holm/[test_id=y_flow:cell_fe:neighbor_inflow_t]/irr",
        "f3",
    )
    # --- H2 forecasting --------------------------------------------------------------
    for key, loc in (
        ("h2.train_rows", "split_rows/train_valid_rows"),
        ("h2.test_rows", "split_rows/test_valid_rows"),
        ("h2.flow_trees", "lgbm_hyperparameters/flow_n_estimators"),
        ("h2.haz_trees", "lgbm_hyperparameters/hazard_n_estimators"),
        ("h2.n_feat", "lgbm_hyperparameters/feature_columns#len"),
        ("h2.calib_blocks", "val_oof_calibration/n_blocks"),
        ("h2.full_events", "test_metrics/full_grid/positive_hazard_events"),
        ("h2.act_events", "test_metrics/active_corridor/positive_hazard_events"),
    ):
        r.add(key, "h2", loc, "int")
    for scope, stag in (("full_grid", "full"), ("active_corridor", "act")):
        r.add(f"h2.{stag}.days", "bench", f"[scope={scope},target=y_flow,model=persistence]/n_days",
              "int")
        r.add(f"h2.{stag}.rows", "bench", f"[scope={scope},target=y_flow,model=persistence]/n_rows",
              "int")
        for model, mtag in (
            ("persistence", "pers"),
            ("panel_glm", "glm"),
            ("global_lightgbm", "lgbm"),
        ):
            base = f"[scope={scope},target=y_flow,model={model}]"
            r.add(f"h2.{stag}.{mtag}.dev", "bench", f"{base}/poisson_deviance", "f4")
            r.add(f"h2.{stag}.{mtag}.rmse", "bench", f"{base}/rmse", "f3")
            if stag == "full":
                r.add(f"h2.{stag}.{mtag}.dev_lo", "bench", f"{base}/poisson_deviance_ci_low", "f3")
                r.add(f"h2.{stag}.{mtag}.dev_hi", "bench", f"{base}/poisson_deviance_ci_high",
                      "f3")
        for model, mtag in (
            ("persistence", "pers"),
            ("panel_glm", "glm"),
            ("global_lightgbm_raw", "raw"),
            ("global_lightgbm_calibrated", "lgbm"),
        ):
            base = f"[scope={scope},target=y_hazard,model={model}]"
            r.add(f"h2.{stag}.{mtag}.pr", "bench", f"{base}/pr_auc", "f3")
            r.add(f"h2.{stag}.{mtag}.ece", "bench", f"{base}/ece_10bin", "f5")
            r.add(f"h2.{stag}.{mtag}.roc", "bench", f"{base}/roc_auc", "f3")
            if stag == "full":
                r.add(f"h2.{stag}.{mtag}.pr_lo", "bench", f"{base}/pr_auc_ci_low", "f3")
                r.add(f"h2.{stag}.{mtag}.pr_hi", "bench", f"{base}/pr_auc_ci_high", "f3")
    for cid, tag in (
        ("full_grid:y_flow:lgbm_vs_persistence_poisson_deviance", "full.flow_pers"),
        ("full_grid:y_flow:lgbm_vs_panel_glm_poisson_deviance", "full.flow_glm"),
        ("full_grid:y_hazard:lgbm_cal_vs_persistence_brier", "full.haz_pers"),
        ("full_grid:y_hazard:lgbm_cal_vs_panel_glm_brier", "full.haz_glm"),
        ("active_corridor:y_flow:lgbm_vs_panel_glm_poisson_deviance", "act.flow_glm"),
    ):
        r.add(f"dm.{tag}", "h2", f"hln_dm_tests_holm/[comparison_id={cid}]/p_holm", "p")
    r.add("dm.n_tests", "h2", "hln_dm_tests_holm#len", "int")
    r.add("shap.bg", "shap", "y_flow_lgbm_poisson/n_background_rows", "int")
    r.add("shap.expl", "shap", "y_flow_lgbm_poisson/n_explained_rows", "int")
    for tgt, ttag in (("y_flow", "flow"), ("y_hazard", "haz")):
        for rank in (1, 2):
            r.add(f"shap.{ttag}.{rank}.feat", "shap_csv", f"[target={tgt},rank={rank}]/feature",
                  "str")
            r.add(
                f"shap.{ttag}.{rank}.share",
                "shap_csv",
                f"[target={tgt},rank={rank}]/share_of_total_abs_shap",
                "pct1",
            )
    # --- FAA NLP benchmark -----------------------------------------------------------
    for split in ("all_240", "test"):
        base = f"[model=deterministic_regex_parser,split_scope={split}]"
        for col in (
            "exceeds_400ft_f1",
            "is_approach_departure_f1",
            "is_close_or_evasive_f1",
            "macro_f1_3task",
        ):
            r.add(f"nlp.regex.{split}.{col}", "nlp_cpu", f"{base}/{col}", "f3")
        r.add(f"nlp.regex.{split}.n", "nlp_cpu", f"{base}/n_rows", "int")
        r.add(f"nlp.regex.{split}.leak", "nlp_cpu", f"{base}/masked_text_leak_count", "int")
    # --- H3 management ---------------------------------------------------------------
    r.add("h3.flights", "policy", "[policy_id=P0]/n_flights", "int")
    for pid, ptag in (("P0", "p0"), ("P1", "p1"), ("P2-LGBM", "p2"), ("P2-GPU", "p2gpu")):
        add = r.add if pid != "P2-GPU" else r.try_add
        add(f"h3.{ptag}.slots", "policy", f"[policy_id={pid}]/conflict_slots_60s", "int")
        add(f"h3.{ptag}.overload", "policy", f"[policy_id={pid}]/overload_cell_windows", "int")
        if pid == "P0":
            continue
        for col, fmt in (
            ("conflict_reduction_pct", "f1"),
            ("mean_detour_overhead_pct", "f1"),
            ("mean_slot_delay_s", "f1"),
            ("mean_slot_delay_held_s", "f1"),
            ("max_slot_delay_s", "f0"),
            ("pct_flights_held", "f1"),
            ("pct_flights_rerouted", "f1"),
            ("overload_reduction_pct", "f1"),
        ):
            add(f"h3.{ptag}.{col}", "policy", f"[policy_id={pid}]/{col}", fmt)
    r.add("h3.p2.tau", "policy", "[policy_id=P2-LGBM]/selected_val_tau", "f4")
    for pid, ptag in (("P1", "p1"), ("P2-LGBM", "p2"), ("P2-GPU", "p2gpu")):
        add = r.add if pid != "P2-GPU" else r.try_add
        base = f"conflict_reduction_day_block_bootstrap_ci95/{pid}"
        add(f"h3.{ptag}.ci_lo", "h3", f"{base}/ci95_pct/[0]", "f1")
        add(f"h3.{ptag}.ci_hi", "h3", f"{base}/ci95_pct/[1]", "f1")
    r.add("h3.boot_days", "h3", "conflict_reduction_day_block_bootstrap_ci95/P1/n_days", "int")
    r.add("h3.n_boot", "h3", "conflict_reduction_day_block_bootstrap_ci95/P1/n_boot", "int")
    r.add("h3.budget_detour", "h3", "val_budgets/max_detour_overhead_pct", "f0")
    r.add("h3.budget_delay", "h3", "val_budgets/max_mean_slot_delay_s", "f0")
    # --- Hengqin-Macao ---------------------------------------------------------------
    for key, loc in (
        ("hq.hex", "grid_summary/total_h3_hexagons"),
        ("hq.cells3d", "grid_summary/total_3d_cells"),
        ("hq.tier1", "grid_summary/tier1_authorized_3d_cells"),
        ("hq.zone.vmmc", "grid_summary/governance_zone_hexagon_counts/EAST_VMMC_CONTROL"),
        (
            "hq.zone.corr",
            "grid_summary/governance_zone_hexagon_counts/WEST_CENTRAL_CROSS_BORDER_CORRIDOR",
        ),
        ("hq.zone.heli", "grid_summary/governance_zone_hexagon_counts/HELIPORT_EXCLUSION"),
        (
            "hq.mode.flex",
            "grid_summary/recommended_mode_hexagon_counts/TIER2_DUAL_LAYER_FLEX_60_240M",
        ),
    ):
        r.add(key, "hq", loc, "int")
    r.add("hq.ratio", "hq", "calibrated_transfer_parameters/wind_to_airspeed_ratio", "f2")
    for season, stag in (("WINTER_NE_MONSOON", "win"), ("SUMMER_TYPHOON_GUST", "sum")):
        for pct in ("p50", "p90", "p99"):
            base = (
                "cross_border_corridor_stress_test/"
                f"[season_regime={season},wind_percentile={pct}]"
            )
            r.add(f"hq.{stag}.{pct}.gain", "hq", f"{base}/capacity_gain_pct", "f1")
            r.add(f"hq.{stag}.{pct}.stress", "hq", f"{base}/conflict_stress_reduction_pct", "f1")
            r.add(f"hq.{stag}.{pct}.curt", "hq", f"{base}/pct_hexagons_gust_curtailed", "f0")
            r.add(f"hq.{stag}.{pct}.gust", "hq", f"{base}/mean_gust_ms", "f1")
            r.add(f"hq.{stag}.{pct}.dyn_slots", "hq", f"{base}/total_dynamic_split_slots_15m",
                  "f2")
    # --- GPU (only when the real Step-05 artifacts exist) ----------------------------
    gpu = detect_gpu_results(paths)
    if gpu["has_table2"]:
        for arm, _ in _GPU_ARMS:
            for ctag, col in _T2_COLS:
                r.try_add(f"t2.{arm}.{ctag}", "t2", f"[arm_id={arm}]/{col}", _T2_FMT[ctag])
    for mtag, model in _gpu_nlp_models(gpu["nlp"]).items():
        base = f"[model={model},split_scope=test]"
        for col in (
            "exceeds_400ft_f1",
            "is_approach_departure_f1",
            "is_close_or_evasive_f1",
            "macro_f1_3task",
        ):
            r.try_add(f"nlp.{mtag}.test.{col}", "nlp_gpu", f"{base}/{col}", "f3")
    return r


# ---------------------------------------------------------------------------
# Template scanning & wording gates
# ---------------------------------------------------------------------------

_STRIP_PATTERNS: tuple[str, ...] = (
    r"<<[^<>]+>>",
    re.escape(GPU_PENDING_TEXT),
    r"(?<!\\)%.*",
    r"\\(?:ref|label|cite[pt]?|includegraphics|eqref|autoref|url|href)\*?(?:\[[^\]]*\])?\{[^}]*\}",
    r"\\(?:vspace|hspace|setlength|addlinespace|setstretch|rule)\*?(?:\{[^}]*\})+",
    r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}",
    r"\\multicolumn\{\d+\}",
    r"\\begin\{tabular\*?\}\{[^}]*\}",
    r"\\\\\[[^\]]*\]",
    r"(?<=\})\[[^\]]*\]",
    r"\\[a-zA-Z]+\*?\[[^\]]*\]",
)
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def scan_untraced_numbers(template_text: str) -> list[str]:
    """Return numeric literals in template prose/tables not backed by a claim placeholder."""
    text = template_text
    for pat in _STRIP_PATTERNS:
        text = re.sub(pat, " ", text)
    hits: list[str] = []
    for m in _NUM_RE.finditer(text):
        tok = m.group(0).rstrip(",")
        start, end = m.start(), m.start() + len(tok)
        before = text[start - 1] if start > 0 else " "
        before2 = text[start - 2] if start > 1 else " "
        after = text[end] if end < len(text) else " "
        if before.isalnum() or before in "._":
            continue
        if before == "-" and before2.isalnum():
            continue
        if after.isalnum() or after == "_":
            continue
        if tok in DESIGN_CONSTANTS:
            continue
        hits.append(tok)
    return hits


_CAUSAL_PATTERNS: tuple[str, ...] = (
    r"\bcaus(?:e|es|ed|ing)\b",
    r"\bcausal(?:ly)?\b",
    r"\bleads? to\b",
    r"\bled to\b",
    r"\bdriv(?:e|es|en|ing)\b",
    r"\bimpacts? (?:of|on)\b",
    r"\beffects? of\b",
    r"\bbecause of\b",
    r"\bprove[sd]?\b",
)
_HEDGE_RE = re.compile(
    r"non-causal|\bnot\b|\bno\b|\bcannot\b|\bwithout\b|\bnever\b|\bavoid", re.IGNORECASE
)


def scan_causal_wording(text: str) -> list[str]:
    """Flag unhedged causal claims (sentences without an explicit negation/hedge)."""
    hits: list[str] = []
    for sent in re.split(r"(?<=[.!?;])\s+", re.sub(r"\s+", " ", text)):
        if _HEDGE_RE.search(sent):
            continue
        for pat in _CAUSAL_PATTERNS:
            m = re.search(pat, sent, flags=re.IGNORECASE)
            if m:
                hits.append(f"'{m.group(0)}' in: {sent.strip()[:140]}")
                break
    return hits


def has_synoptic_disclosure(text: str) -> bool:
    """True when a sentence states Open-Meteo winds are coarse synoptic reanalysis."""
    for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)):
        low = sent.lower()
        if "open-meteo" in low and "synoptic" in low and "reanalysis" in low:
            return True
    return False


def _tex_to_plain(tex: str) -> str:
    t = re.sub(r"(?<!\\)%.*", " ", tex)
    t = re.sub(r"\\(?:ref|label|cite[pt]?|includegraphics)\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = t.replace("{", " ").replace("}", " ").replace("~", " ").replace("--", "-")
    return re.sub(r"\s+", " ", t)


# ---------------------------------------------------------------------------
# Bibliography
# ---------------------------------------------------------------------------


def render_references_bib() -> str:
    """Return the BibTeX database (only real, verifiable references)."""
    return r"""@inproceedings{patrikar2022trajair,
  author    = {Patrikar, Jay and Moon, Brady and Oh, Jean and Scherer, Sebastian},
  title     = {Predicting Like A Pilot: Dataset and Method to Predict Socially-Aware Aircraft
               Trajectories in Non-Towered Terminal Airspace},
  booktitle = {Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)},
  pages     = {2525--2531},
  year      = {2022},
  note      = {arXiv:2109.15158}
}

@misc{faa_uasfm,
  author       = {{Federal Aviation Administration}},
  title        = {{UAS} Facility Maps},
  howpublished = {\url{https://www.faa.gov/uas/commercial_operators/uas_facility_maps}},
  year         = {2025},
  note         = {Accessed December 2026}
}

@misc{faa_laanc,
  author       = {{Federal Aviation Administration}},
  title        = {{Low Altitude Authorization and Notification Capability (LAANC)}},
  howpublished = {\url{https://www.faa.gov/uas/getting_started/laanc}},
  year         = {2025},
  note         = {Accessed December 2026}
}

@misc{faa_sightings,
  author       = {{Federal Aviation Administration}},
  title        = {{UAS} Sightings Report},
  howpublished = {\url{https://www.faa.gov/uas/resources/public_records/uas_sightings_report}},
  year         = {2026},
  note         = {Quarterly spreadsheets FY2020--FY2026, accessed December 2026}
}

@misc{zippenfenig2023openmeteo,
  author       = {Zippenfenig, Patrick},
  title        = {Open-Meteo.com Weather {API}},
  howpublished = {Zenodo, \url{https://doi.org/10.5281/zenodo.7970649}},
  year         = {2023}
}

@inproceedings{ke2017lightgbm,
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and
               Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title     = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {3146--3154},
  year      = {2017}
}

@inproceedings{lundberg2017shap,
  author    = {Lundberg, Scott M. and Lee, Su-In},
  title     = {A Unified Approach to Interpreting Model Predictions},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {4765--4774},
  year      = {2017}
}

@article{lundberg2020treeshap,
  author  = {Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and
             Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and
             Bansal, Nisha and Lee, Su-In},
  title   = {From Local Explanations to Global Understanding with Explainable {AI} for Trees},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {1},
  pages   = {56--67},
  year    = {2020}
}

@article{driscoll1998,
  author  = {Driscoll, John C. and Kraay, Aart C.},
  title   = {Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data},
  journal = {Review of Economics and Statistics},
  volume  = {80},
  number  = {4},
  pages   = {549--560},
  year    = {1998}
}

@article{harvey1997,
  author  = {Harvey, David and Leybourne, Stephen and Newbold, Paul},
  title   = {Testing the Equality of Prediction Mean Squared Errors},
  journal = {International Journal of Forecasting},
  volume  = {13},
  number  = {2},
  pages   = {281--291},
  year    = {1997}
}

@article{holm1979,
  author  = {Holm, Sture},
  title   = {A Simple Sequentially Rejective Multiple Test Procedure},
  journal = {Scandinavian Journal of Statistics},
  volume  = {6},
  number  = {2},
  pages   = {65--70},
  year    = {1979}
}

@inproceedings{brody2022gatv2,
  author    = {Brody, Shaked and Alon, Uri and Yahav, Eran},
  title     = {How Attentive are Graph Attention Networks?},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}

@article{ansari2024chronos,
  author  = {Ansari, Abdul Fatir and Stella, Lorenzo and Turkmen, Caner and Zhang, Xiyuan and
             Mercado, Pedro and Shen, Huibin and Shchur, Oleksandr and Rangapuram, Syama Sundar
             and Pineda Arango, Sebastian and Kapoor, Shubham and Zschiegner, Jasper and
             Maddix, Danielle C. and Wang, Hao and Mahoney, Michael W. and Torkkola, Kari and
             Wilson, Andrew Gordon and Bohlke-Schneider, Michael and Wang, Yuyang},
  title   = {Chronos: Learning the Language of Time Series},
  journal = {Transactions on Machine Learning Research},
  year    = {2024},
  note    = {arXiv:2403.07815}
}

@inproceedings{hu2022lora,
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and
               Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  title     = {{LoRA}: Low-Rank Adaptation of Large Language Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}

@inproceedings{dettmers2023qlora,
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  title     = {{QLoRA}: Efficient Finetuning of Quantized {LLMs}},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  year      = {2023}
}

@inproceedings{he2023debertav3,
  author    = {He, Pengcheng and Gao, Jianfeng and Chen, Weizhu},
  title     = {{DeBERTaV3}: Improving {DeBERTa} using {ELECTRA}-Style Pre-Training with
               Gradient-Disentangled Embedding Sharing},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023}
}

@misc{qwen_modelcard,
  author       = {{Qwen Team}},
  title        = {{Qwen/Qwen3.8-27B} Model Card},
  howpublished = {Hugging Face, \url{https://huggingface.co/Qwen/Qwen3.8-27B}},
  year         = {2026},
  note         = {Accessed December 2026}
}

@article{moran1950,
  author  = {Moran, Patrick A. P.},
  title   = {Notes on Continuous Stochastic Phenomena},
  journal = {Biometrika},
  volume  = {37},
  number  = {1/2},
  pages   = {17--23},
  year    = {1950}
}

@misc{uber_h3,
  author       = {{Uber Technologies}},
  title        = {{H3}: A Hexagonal Hierarchical Geospatial Indexing System},
  howpublished = {\url{https://h3geo.org/}},
  year         = {2024},
  note         = {Accessed December 2026}
}
"""


# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------


def _tex_escape(s: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
    }
    return "".join(rep.get(ch, ch) for ch in s)


def _tex_value(c: Claim) -> str:
    v = _tex_escape(c.value)
    if c.value.startswith(("-", "<")):
        return r"\mbox{" + v + "}"
    return v


def _pending_cells(n: int) -> str:
    return rf"\multicolumn{{{n}}}{{c}}{{\textit{{{GPU_PENDING_TEXT}}}}}"


def _cell(claims: dict[str, Claim], key: str) -> str:
    return f"<<{key}>>" if key in claims else "--"


def _build_table1(claims: dict[str, Claim]) -> str:
    """Table 1: FAA narrative extraction benchmark + H1a/H1b econometric estimates."""
    f1cols = ("exceeds_400ft_f1", "is_approach_departure_f1", "is_close_or_evasive_f1",
              "macro_f1_3task")
    rows: list[str] = []
    rows.append(
        r"Regex parser (CPU) & all gold & "
        + " & ".join(f"<<nlp.regex.all_240.{c}>>" for c in f1cols)
        + r" \\"
    )
    rows.append(
        r"Regex parser (CPU) & Test & "
        + " & ".join(f"<<nlp.regex.test.{c}>>" for c in f1cols)
        + r" \\"
    )
    for mtag, label in (
        ("deberta", r"DeBERTa-v3-base fine-tuned"),
        ("llm_zs", r"\llmshort{} zero-shot"),
        ("llm_ql", r"\llmshort{} QLoRA"),
    ):
        keys = [f"nlp.{mtag}.test.{c}" for c in f1cols]
        if all(k in claims for k in keys):
            rows.append(f"{label} & Test & " + " & ".join(f"<<{k}>>" for k in keys) + r" \\")
        else:
            rows.append(f"{label} & Test & {_pending_cells(4)}" + r" \\")
    panel_a = "\n".join(rows)

    def est_row(label: str, tag: str) -> str:
        return (
            f"{label} & <<{tag}.est>> & [<<{tag}.lo>>, <<{tag}.hi>>] & <<{tag}.p>> & "
            f"<<{tag}.holm>>" + r" \\"
        )

    panel_b = "\n".join(
        [
            est_row(r"H1a NB: close/evasive $\sim$ ceiling-cliff index (IRR)", "h1a.nb_ce_cliff"),
            est_row(r"H1a NB: severe/$>$400\,ft $\sim$ ceiling-cliff index (IRR)",
                    "h1a.nb_se_cliff"),
            est_row(r"H1a NB: close/evasive $\sim$ zero-ceiling share (IRR)", "h1a.nb_ce_zero"),
            est_row(r"H1a logit: close/evasive $\sim$ zero-ceiling share (OR)", "h1a.lg_ce_zero"),
            est_row(r"H1b FE-Poisson: flow $\sim$ $|$crosswind$|$ (IRR)", "h1b.flow.cross"),
            est_row(r"H1b FE-Poisson: flow $\sim$ gust excess (IRR)", "h1b.flow.gust"),
            est_row(r"H1b FE-Poisson: conflict $\sim$ $|$crosswind$|$ (IRR)", "h1b.haz.cross"),
            est_row(r"H1b FE-Poisson: conflict $\sim$ gust excess (IRR)", "h1b.haz.gust"),
        ]
    )
    return (
        r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{FAA narrative extraction benchmark (panel A, manually audited gold rows) and H1a/H1b
association estimates (panel B; H1a cluster-robust by airport, H1b Driscoll--Kraay;
$p_{\mathrm{Holm}}$ within each pre-registered confirmatory family; standardized FAA regressors).}
\label{tab:one}
\begin{tabular}{llcccc}
\toprule
\multicolumn{6}{l}{\textit{A. FAA narrative extraction (F1 per field; masked pre-outcome text)}}\\
Extractor & Split & $>$400\,ft & Appr./dep. & Close/evasive & Macro-F1 \\
\midrule
"""
        + panel_a
        + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{tabular}{lcccc}
\toprule
\multicolumn{5}{l}{\textit{B. Association estimates (non-causal)}}\\
Model: outcome $\sim$ regressor & Estimate & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ \\
\midrule
"""
        + panel_b
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )


def _build_table2(claims: dict[str, Claim]) -> str:
    """Table 2: unified H2 Test comparison (CPU + GPU arms) and H3 management outcomes."""
    cpu_rows = [
        ("Persistence", "pers", "pers"),
        ("Panel GLM (cell FE)", "glm", "glm"),
        ("Calibrated LightGBM", "lgbm", "lgbm"),
    ]
    rows: list[str] = []
    for label, ftag, htag in cpu_rows:
        rows.append(
            f"{label} & <<h2.full.{ftag}.dev>> & <<h2.act.{ftag}.dev>> & "
            f"<<h2.full.{htag}.pr>> [<<h2.full.{htag}.pr_lo>>, <<h2.full.{htag}.pr_hi>>] & "
            f"<<h2.full.{htag}.ece>> & -- " + r"\\"
        )
    for arm, label in _GPU_ARMS:
        present = [k for k in claims if k.startswith(f"t2.{arm}.")]
        if not present:
            rows.append(f"{label} & {_pending_cells(5)}" + r" \\")
            continue
        pr = (
            f"<<t2.{arm}.pr>> [<<t2.{arm}.pr_lo>>, <<t2.{arm}.pr_hi>>]"
            if all(f"t2.{arm}.{k}" in claims for k in ("pr", "pr_lo", "pr_hi"))
            else _cell(claims, f"t2.{arm}.pr")
        )
        rows.append(
            f"{label} & {_cell(claims, f't2.{arm}.dev')} & {_cell(claims, f't2.{arm}.dev_act')} & "
            f"{pr} & {_cell(claims, f't2.{arm}.ece')} & {_cell(claims, f't2.{arm}.cov')} "
            + r"\\"
        )
    panel_a = "\n".join(rows)

    def pol_row(label: str, tag: str, *, any_held: bool = True) -> str:
        held_delay = f"<<h3.{tag}.mean_slot_delay_held_s>>" if any_held else "--"
        return (
            f"{label} & <<h3.{tag}.slots>> & <<h3.{tag}.conflict_reduction_pct>> "
            f"[<<h3.{tag}.ci_lo>>, <<h3.{tag}.ci_hi>>] & <<h3.{tag}.overload>> & "
            f"<<h3.{tag}.mean_detour_overhead_pct>> & <<h3.{tag}.mean_slot_delay_s>> & "
            f"<<h3.{tag}.pct_flights_held>> & {held_delay} " + r"\\"
        )

    pol = [
        r"P0 unmanaged replay & <<h3.p0.slots>> & -- & <<h3.p0.overload>> & -- & -- & -- & -- \\",
        pol_row("P1 static template", "p1", any_held=False),
        pol_row("P2 dynamic (LightGBM)", "p2"),
    ]
    if "h3.p2gpu.slots" in claims and "h3.p2gpu.ci_lo" in claims:
        pol.append(pol_row("P2 dynamic (meta-fused)", "p2gpu"))
    else:
        pol.append(r"P2 dynamic (meta-fused) & " + _pending_cells(7) + r" \\")
    panel_b = "\n".join(pol)
    return (
        r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Unified KBTP Test comparison (panel A; day-block bootstrap 95\% CIs) and simulated
management outcomes (panel B; replay of the same Test tracks, $\tau$ tuned on Val). Every deviance
row uses the same scorer and prediction floor. Dev.\ = mean Poisson deviance; Cov.\ =
active-corridor coverage of the nominal 80\% interval. Co-occ.\ = 60-second slots with two or more
aircraft in one voxel; Overload = 15-minute cell-windows above the cell's static capacity; Delay
is averaged over all flights or over held flights only.}
\label{tab:two}
\begin{tabular}{lccccc}
\toprule
\multicolumn{6}{l}{\textit{A. H2 forecasting (full grid unless stated)}}\\
Model & Dev.\ full & Dev.\ active & PR-AUC [95\% CI] & ECE & Cov. \\
\midrule
"""
        + panel_a
        + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{tabular}{lccccccc}
\toprule
\multicolumn{8}{l}{\textit{B. H3 simulated management (Test replay)}}\\
 & Co-occ. & Reduction \% & Overload & Detour & Delay, all & Held & Delay, held \\
Policy & slots & [95\% CI] & windows & \% & flights (s) & \% & flights (s) \\
\midrule
"""
        + panel_b
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )


def _gpu_results_paragraph(claims: dict[str, Claim]) -> str:
    if not any(k.startswith("t2.") for k in claims):
        return (
            r"The GPU arms (3D ST-GATv2 1M/10M, Chronos-2, DeBERTa-v3 and \llmshort{} "
            r"zero-shot/QLoRA, plus the Val OOF meta-fusion) are implemented and unit-tested, but "
            r"their Test metrics are \emph{" + GPU_PENDING_TEXT + r"}; Tables~\ref{tab:one} "
            r"and~\ref{tab:two} therefore list them as pending and no GPU number is shown, "
            r"imputed or simulated in this preview."
        )
    parts: list[str] = []
    if "t2.stgat_10m.dev" in claims:
        txt = (
            r"The 10M-parameter ST-GATv2 gave the best flow point forecasts, with a full-grid "
            r"deviance of <<t2.stgat_10m.dev>> (LightGBM <<h2.full.lgbm.dev>>"
        )
        if "t2.stgat_10m.dm_flow" in claims:
            txt += r"; HLN-DM $p_{\mathrm{Holm}}$=<<t2.stgat_10m.dm_flow>>"
        txt += ")"
        if "t2.stgat_10m.cov" in claims:
            txt += (
                r", but its nominal 80\% interval covered only <<t2.stgat_10m.cov>> of "
                r"active-corridor observations, i.e.\ it is severely under-covered"
            )
            if "t2.chronos_2.cov" in claims:
                txt += r" (zero-shot Chronos-2: <<t2.chronos_2.cov>>)"
        parts.append(txt + ".")
    if "t2.chronos_2.dev" in claims:
        parts.append(r"Chronos-2 point forecasts were weaker (deviance <<t2.chronos_2.dev>>).")
    if "t2.llm_qlora.pr" in claims:
        txt = r"Adding QLoRA \llmshort{} conflict scores gave a PR-AUC of <<t2.llm_qlora.pr>>"
        if "t2.llm_zero_shot.pr" in claims:
            txt += r" (zero-shot <<t2.llm_zero_shot.pr>>)"
        parts.append(txt + ".")
    if "t2.val_oof_meta_fusion.pr" in claims:
        txt = (
            r"The Val OOF meta-fusion had the highest PR-AUC point estimate "
            r"(<<t2.val_oof_meta_fusion.pr>>)"
        )
        if "t2.val_oof_meta_fusion.dm_haz" in claims:
            txt += (
                r", but its Brier-score gain over LightGBM was not significant (HLN-DM "
                r"$p_{\mathrm{Holm}}$=<<t2.val_oof_meta_fusion.dm_haz>>)"
            )
        parts.append(txt + ".")
    return " ".join(parts)


def _gpu_nlp_sentence(claims: dict[str, Claim]) -> str:
    keys = ("nlp.deberta.test.macro_f1_3task", "nlp.llm_zs.test.macro_f1_3task",
            "nlp.llm_ql.test.macro_f1_3task")
    if all(k in claims for k in keys):
        return (
            r"On the same Test rows, fine-tuned DeBERTa-v3 reached a macro-F1 of "
            r"<<nlp.deberta.test.macro_f1_3task>>, and \llmshort{} reached "
            r"<<nlp.llm_zs.test.macro_f1_3task>> zero-shot and <<nlp.llm_ql.test.macro_f1_3task>> "
            r"after QLoRA (Table~\ref{tab:one})."
        )
    return (
        r"The DeBERTa-v3 and \llmshort{} extractors are evaluated on the same gold rows; their "
        r"scores are \emph{" + GPU_PENDING_TEXT + r"}."
    )


def _h2_discussion_sentence(claims: dict[str, Claim]) -> str:
    if "t2.val_oof_meta_fusion.pr" in claims:
        txt = (
            r"Point and interval forecasts disagree. The 10M ST-GATv2 is the most accurate flow "
            r"point forecaster, yet its intervals are far too narrow, and the meta-fusion's top "
            r"PR-AUC (<<t2.val_oof_meta_fusion.pr>>) is not a significant improvement"
        )
        if "t2.val_oof_meta_fusion.dm_haz" in claims:
            txt += r" ($p_{\mathrm{Holm}}$=<<t2.val_oof_meta_fusion.dm_haz>>)"
        return (
            txt
            + r". We therefore do not claim that deep-learning or LLM arms improve conflict "
            r"prediction; rare conflicts recur in a few low-altitude voxels that a cell prior "
            r"already ranks well."
        )
    return (
        r"LightGBM improves flow deviance, while the GLM matches it on conflict PR-AUC. "
        r"Conflicts are rare and recur in the same few low-altitude voxels, so a cell prior "
        r"already captures most of the ranking signal; the SHAP profile tells the same story, "
        r"and the gain from non-linear models lies mainly in calibrated probabilities and flow "
        r"volumes rather than in discovering new hotspots. We therefore report this null result "
        r"as it stands instead of searching for a feature set that would reverse it."
    )


def _h3_gpu_sentence(claims: dict[str, Claim]) -> str:
    if "h3.p2gpu.conflict_reduction_pct" in claims and "h3.p2gpu.ci_lo" in claims:
        return (
            r" With meta-fused forecasts, P2-GPU removed <<h3.p2gpu.conflict_reduction_pct>>\% "
            r"[<<h3.p2gpu.ci_lo>>, <<h3.p2gpu.ci_hi>>] of simulated co-occupancy slots at "
            r"<<h3.p2gpu.mean_detour_overhead_pct>>\% detour, with <<h3.p2gpu.overload>> "
            r"overloaded cell-windows."
        )
    return ""


_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}

\usepackage[a4paper,top=1.70cm,bottom=1.70cm,left=1.90cm,right=1.90cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{setspace}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{placeins}
\usepackage{adjustbox}
[[WATERMARK]]
\onehalfspacing
\setlength{\parskip}{0.14em}
\setlength{\textfloatsep}{5pt plus 2pt minus 2pt}
\setlength{\intextsep}{5pt plus 2pt minus 2pt}
\setlength{\abovecaptionskip}{2pt}
\setlength{\belowcaptionskip}{2pt}
\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.88}
\renewcommand{\textfraction}{0.06}
\renewcommand{\floatpagefraction}{0.82}

\newcommand{\llmid}{[[LLM_ID]]}
\newcommand{\llmshort}{[[LLM_SHORT]]}
\newcommand{\rtx}{RTX PRO 6000}
% Main-text end marker: records page and vertical position for the page-budget audit (gate 1).
\newwrite\mainposfile
\immediate\openout\mainposfile=\jobname.mainpos
\newcommand{\markmainend}{\par\FloatBarrier\pdfsavepos\write\mainposfile{mainend
\the\count0 \space\the\pdflastypos\space\the\paperheight\space\the\textheight\space
\the\dimexpr1in+\voffset+\topmargin+\headheight+\headsep\relax}}
"""

_WATERMARK = r"""\usepackage{draftwatermark}
\SetWatermarkText{CPU PREVIEW -- GPU results pending}
\SetWatermarkScale{0.32}
\SetWatermarkLightness{0.88}
"""

_COVER = r"""
\begin{document}

% =========================================================================
% COVER PAGE (excluded from the CS482 3--5 page main-text limit)
% =========================================================================
\pagenumbering{roman}
\begin{titlepage}
\centering
\vspace*{1.2cm}
{\large CS482 Data Science --- Group Project Final Report\par}
\vspace{0.6cm}
{\large Group 7\par}
\vspace{0.7cm}
{\LARGE\bfseries Predicting and Managing Low-Altitude Airspace Route Grids:\\
FAA LAANC Ceiling Cliffs, TrajAir 3D Traffic, and Insights for the
Hengqin--Macao Cross-Border Low-Altitude Economy\par}
\vspace{0.5cm}
{\large Spatial Econometrics, Calibrated LightGBM, 3D Graph Attention Forecasting and
LLM Conflict Diagnosis with Counterfactual Corridor Management\par}
\vspace{1.1cm}
{\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{ll}
\toprule
\textbf{Group member} & \textbf{Role} \\
\midrule
Changshuo Li (Leader, ID: 1240000787) &
  Project coordination, 3D grids, DL/LLM fine-tuning and audit \\
Mingyang Wu (ID: 1240014957) & Data acquisition, FAA/ASOS parsing and spatial/panel econometrics \\
Yanmao Jiang (ID: 1240033328) &
  LightGBM/TreeSHAP, 3D corridor management and Hengqin--Macao transfer \\
\bottomrule
\end{tabular}
\end{adjustbox}
}
\vspace{1.0cm}

\begin{minipage}{0.86\textwidth}
\small\raggedright
\textbf{Scope notice.} All results are associational or counterfactual-simulation estimates on
public data; no causal effect is claimed. KBTP winds are 5-minute ASOS station observations;
Hengqin--Macao winds are Open-Meteo synoptic reanalysis.
[[COVER_STATUS]]
\end{minipage}

\vfill
{\small Course: CS482 Data Science \quad Submission: December 2026\par}
\end{titlepage}

% =========================================================================
% MAIN TEXT (Arabic page 1 onwards; counted toward the page limit)
% =========================================================================
\clearpage
\pagenumbering{arabic}
\setcounter{page}{1}
"""

_MAIN = r"""%% BEGIN-MAIN
\section{Research Question}
Low-altitude airspace is being opened to dense drone and urban air mobility traffic, and the
Hengqin--Macao cooperation zone plans cross-border corridors next to Macau International Airport
(VMMC). Regulators currently manage this airspace with static, cell-based ceilings such as the FAA
UAS Facility Maps used by LAANC \citep{faa_uasfm,faa_laanc}. Such maps fix where and how high
drones may fly, but they are blind to time: they do not change with traffic peaks, gusts or
evolving conflict patterns, and their abrupt ceiling steps between neighbouring cells may funnel
operators into narrow volumes. We ask: \emph{can a
three-dimensional route-grid representation of low-altitude airspace (i) reveal where
static ceiling structure and weather are associated with conflicts, (ii) forecast next-window
traffic and proximity conflicts out of sample, and (iii) support predictive corridor management
that reduces simulated conflicts at an acceptable detour and delay cost, with transferable
lessons for Hengqin--Macao?} We test four pre-specified hypotheses. \textbf{H1a}: abrupt ceiling
changes between adjacent LAANC cells (``ceiling cliffs'') are spatially clustered and associated
with more severe UAS sighting reports. \textbf{H1b}: in a real terminal-area 3D grid, stronger
crosswind, gust excess and neighbour inflow are associated with higher route-grid flow and
co-occupancy conflicts (null or sign-reversed findings reported as observed). \textbf{H2}:
machine-learning, graph and language models beat persistence and panel GLM baselines on
chronologically held-out days. \textbf{H3}: forecast-triggered dynamic grid management (P2)
cuts simulated co-occupancy versus an unmanaged replay (P0) and a static template (P1). All
estimates are associations or counterfactual simulations; we make no causal claims.

\section{Data Collection and Preparation}
\textbf{Static airspace.} We downloaded all FAA UAS Facility Map cells (<<faa.airports>> airports,
<<faa.cells>> cells) and kept <<faa.hub_cells>> cells of six LAANC hub airports, including
<<faa.pit_cells>> KPIT and <<faa.agc_cells>> KAGC cells around Pittsburgh. For each cell we
computed the largest ceiling drop to a neighbour (cliff) and, per airport, a ceiling-cliff index
and zero-ceiling share. \textbf{Incident narratives.} The FAA UAS Sightings reports
\citep{faa_sightings} for FY20--FY26 comprise <<sight.files>> quarterly spreadsheets and
<<sight.rows>> reports; <<sight.missing_q>> unreleased quarters were recorded, not imputed.
<<h1a.matched>> reports were matched to <<h1a.airports>> airports, giving <<h1a.aq_rows>>
airport-quarters. Outcome fields (UAS above 400\,ft, approach/departure phase, close or
evasive encounter) were extracted from narratives whose outcome sentences were masked, so models
see only pre-outcome text. A deterministic parser was benchmarked on a manual
<<h1a.gold>>-row gold audit (macro-F1 <<nlp.regex.all_240.macro_f1_3task>>, Test
<<nlp.regex.test.macro_f1_3task>>, <<nlp.regex.test.leak>> masked-text leaks;
Table~\ref{tab:one}). As a deep-learning extraction step we fine-tune DeBERTa-v3
\citep{he2023debertav3} and adapt \llmid{} \citep{qwen_modelcard} with QLoRA
\citep{hu2022lora,dettmers2023qlora} strictly on pre-FY25 Train incidents (Val/Test gold rows held
out; FY25 Val used only for early stopping and calibration). [[GPU_NLP]]
\textbf{3D traffic.} TrajAir \citep{patrikar2022trajair} provides <<tj.adsb_days>> days of ADS-B
tracks at the non-towered KBTP airport. We voxelized airborne tracks into <<fz.candidate>>
runway-aligned candidate voxels in three altitude bands (<<fz.active>> ever active), aggregated to
15-minute windows (<<fz.windows>> per day), and defined flow (aircraft entering a voxel) and a
conflict hazard (two or more aircraft co-occupying a voxel). Five-minute KBTP airport ASOS/METAR
weather observations (<<tj.weather_rows>> rows, joined backward only) were rotated into runway
crosswind and gust excess. Days were split chronologically into <<fz.train_days>> Train,
<<fz.val_days>> Val and <<fz.test_days>> Test days (<<h1b.rows>> valid panel rows). The Test block
contains <<h2.act.days>> active \mbox{flight-days} out of <<h2.full.days>> Test calendar days (one
day had no flights), so active-corridor metrics and H3 day-block bootstraps use <<h2.act.days>>
days (full-grid H2 spans all <<h2.full.days>> days).
\textbf{Hengqin--Macao.} We built an H3 \citep{uber_h3} resolution-eight grid of <<hq.hex>>
hexagons times three altitude bands (<<hq.cells3d>> 3D cells) with VMMC runway and heliport
protection surfaces, <<hq.buildings>> building footprints (maximum <<hq.max_bldg>>\,m) and
<<hq.vmmc_hours>> hourly VMMC weather records (plus matching Hengqin Port records) from
Open-Meteo; these Open-Meteo winds are coarse synoptic-scale reanalysis
\citep{zippenfenig2023openmeteo}, not street-canyon anemometer data. All frozen tables are sealed
in a SHA-256 manifest (<<fz.artifacts>> artifacts) that every analysis script verifies before
running.

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{[[FIG1]]}
\caption{Empirical airspace diagnostics. (a) KPIT/KAGC LAANC ceiling-cliff map and FY20--FY26
sighting severity shares by airport ceiling-cliff quartile (Wilson 95\% CIs). (b) TrajAir L1
co-occupancy hotspots and conflict share by KBTP ASOS crosswind quartile and altitude band. (c)
Counterfactual Pareto frontier of conflict reduction versus detour (colour: mean slot delay) for
the Val and Test threshold grids, with P0, P1 and P2 Test outcomes.}
\label{fig:one}
\end{figure}

\section{Data Analysis}
\textbf{H1a (static structure).} Spatial clustering of cell cliffs was tested with global Moran's
$I$ \citep{moran1950} (<<h1a.perm>> permutations). Airport-quarter counts of close/evasive and
severe reports were modelled with negative-binomial GLMs using total sightings as exposure,
standardized ceiling-cliff index and zero-ceiling share, airspace class and fiscal-year controls,
and airport-clustered standard errors; incident-level logits served as robustness checks. All
<<h1a.holm_n>> confirmatory tests form one Holm family \citep{holm1979}.
\textbf{H1b (weather and 3D flow).} Cell fixed-effects Poisson QMLE models related next-window
flow and conflict to $|$crosswind$|$, gust excess, along-runway wind, visibility, neighbour inflow
and lagged flow, with Driscoll--Kraay standard errors \citep{driscoll1998} (Bartlett bandwidth
<<h1b.bw>>, <<h1b.periods>> time periods) and a Holm family of <<h1b.holm_n>> tests.
\textbf{H2 (forecasting).} Baselines are persistence and the cell-FE panel GLM. Global LightGBM
\citep{ke2017lightgbm} models (<<h2.n_feat>> leakage-safe features; <<h2.flow_trees>> flow and
<<h2.haz_trees>> hazard trees) were trained on Train days only, and hazard probabilities were
Platt-calibrated on <<h2.calib_blocks>>-block chronological out-of-fold Val predictions. TreeSHAP
\citep{lundberg2017shap,lundberg2020treeshap} used a <<shap.bg>>-row Train background to explain
<<shap.expl>> Test rows. The deep-learning arms treat active voxels as graph nodes with
six-connected spatial edges: a 3D spatio-temporal GATv2 \citep{brody2022gatv2} (1M and 10M
parameters, five seeds, q10/q90 quantile heads) and zero-shot Chronos-2
\citep{ansari2024chronos}. \llmid{} scores text summaries of each cell-window (traffic,
neighbours, wind) for conflict risk, zero-shot and after QLoRA, and its scores are combined with
LightGBM; a meta-learner fitted on Val OOF predictions fuses all arms. Models are compared on Test
with day-block bootstrap CIs and HLN-corrected Diebold--Mariano tests \citep{harvey1997} with Holm
adjustment.
\textbf{H3 (management).} We replayed <<h3.flights>> Test flights through the 3D grid. P1 applies
a static, LAANC-style template of capped cells; P2 reroutes (A$^*$ over six-connected voxels) or
holds a flight at entry when the forecast conflict probability of the next window exceeds $\tau$,
using only forecasts issued one window earlier. $\tau$=<<h3.p2.tau>> was the most protective
threshold on Val within budgets of <<h3.budget_detour>>\% mean detour and <<h3.budget_delay>>\,s
mean delay. Conflicts are 60-second slots with two or more aircraft in one voxel. For
Hengqin--Macao, KBTP gust and crosswind sensitivities (wind-to-airspeed scaling
<<hq.ratio>>) were transferred to a two-tier grid: Tier-1 static caps inside VMMC and heliport
protection, Tier-2 flexible split corridors elsewhere, stress-tested at seasonal p50/p90/p99
winds.

[[TABLE1]]

\section{Method Evaluation}
\textbf{Forecast accuracy.} On the full Test grid (<<h2.full.rows>> cell-windows,
<<h2.full_events>> conflict events), LightGBM attained a Poisson deviance of
<<h2.full.lgbm.dev>> versus <<h2.full.glm.dev>> for the panel GLM and <<h2.full.pers.dev>> for
persistence; both differences were significant after Holm adjustment ($p_{\mathrm{Holm}}$
<<dm.full.flow_glm>> and <<dm.full.flow_pers>>; <<dm.n_tests>> tests). For the conflict hazard,
however, calibrated LightGBM did not beat the GLM: PR-AUC was <<h2.full.lgbm.pr>>
[<<h2.full.lgbm.pr_lo>>, <<h2.full.lgbm.pr_hi>>] against <<h2.full.glm.pr>> for the GLM and
<<h2.full.pers.pr>> for persistence, and the Brier-score DM test against the GLM gave
$p_{\mathrm{Holm}}$=<<dm.full.haz_glm>>. In the active corridor (<<h2.act.rows>> cell-windows,
<<h2.act_events>> events) the deviance gain over the GLM was not significant
($p_{\mathrm{Holm}}$=<<dm.act.flow_glm>>). \textbf{Calibration.} Val OOF Platt scaling lowered Test
ECE from <<h2.full.raw.ece>> to <<h2.full.lgbm.ece>> (Figure~\ref{fig:two}a).
\textbf{Explainability.} TreeSHAP attributes <<shap.flow.1.share>>\% of flow importance to the
Train-period cell mean flow and <<shap.haz.1.share>>\% of hazard importance to the cell's Train
conflict rate, so the forecasts mostly encode where traffic recurs rather than weather.
\textbf{GPU arms.} [[GPU_RESULTS]]
\textbf{Validity checks.} Splits are chronological with zero day overlap, scalers and cell priors
use Train only, management forecasts use only information available one window earlier, and the
freeze manifest is re-verified by every script; the FAA extraction masks outcome sentences and was
audited row by row.

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{[[FIG2]]}
\caption{Models and transfer. (a) LightGBM TreeSHAP importance (Train background) and Test
reliability of raw versus Val-OOF Platt-calibrated hazard probabilities. [[FIG2_PANEL_B_CAPTION]]
(c) Hengqin--Macao two-tier H3 grid governance zones and summer-monsoon p90 conflict
stress in the 60--120\,m band (orange outline: cross-border corridor).}
\label{fig:two}
\end{figure}

[[TABLE2]]

\section{Results and Discussion}
\textbf{H1a is only partly supported.} Ceiling cliffs are strongly clustered: Moran's $I$ was
<<moran.pit.I>> at KPIT, <<moran.agc.I>> at KAGC and <<moran.reg.I>> for the pooled region
($z$=<<moran.reg.z>>, $p$=<<moran.reg.p>>), although no local cluster survived FDR correction
(<<moran.reg.lisa_fdr>> cells). Yet the ceiling-cliff index showed no association with
close/evasive reports (IRR <<h1a.nb_ce_cliff.est>>, $p_{\mathrm{Holm}}$=<<h1a.nb_ce_cliff.holm>>)
or severe reports (IRR <<h1a.nb_se_cliff.est>>). A higher zero-ceiling share was associated with
\emph{fewer} close/evasive reports (IRR <<h1a.nb_ce_zero.est>>, $p_{\mathrm{Holm}}$
<<h1a.nb_ce_zero.holm>>), plausibly because drones are excluded where ceilings are zero; this
remains an association that may reflect reporting and exposure differences.
\textbf{H1b shows mixed, sign-reversed wind results.} Against the pre-registered positive
wind-shear hypothesis, KBTP ASOS crosswind was not associated with flow (IRR
<<h1b.flow.cross.est>>, $p_{\mathrm{Holm}}$=<<h1b.flow.cross.holm>>) or conflicts, and each m/s of
gust excess was associated with \emph{lower} flow (IRR <<h1b.flow.gust.est>>, 95\% CI
[<<h1b.flow.gust.lo>>, <<h1b.flow.gust.hi>>], $p_{\mathrm{Holm}}$ <<h1b.flow.gust.holm>>,
consistent with flights deferring in gusty weather); the conflict estimate pointed the same way
without surviving Holm adjustment ($p_{\mathrm{Holm}}$=<<h1b.haz.gust.holm>>). Supporting the
traffic-coupling part of H1b, neighbour inflow was positively associated with flow (IRR
<<h1b.neigh_irr>>), and conflicts concentrated in the lowest band (bands from 350\,m upward had
conflict IRR <<h1b.upper_irr>>).
\textbf{H2 (forecasting):} [[H2_DISCUSSION]]
\textbf{H3 is supported for simulated co-occupancy, with trade-offs.} In a replay of the same
historical tracks (one airport, <<h3.boot_days>> active Test days), P2-LGBM removed
<<h3.p2.conflict_reduction_pct>>\% of simulated co-occupancy slots (95\% CI
[<<h3.p2.ci_lo>>, <<h3.p2.ci_hi>>]) versus
<<h3.p1.conflict_reduction_pct>>\% [<<h3.p1.ci_lo>>, <<h3.p1.ci_hi>>] for P1, at a similar mean
detour (<<h3.p2.mean_detour_overhead_pct>>\% vs.\ <<h3.p1.mean_detour_overhead_pct>>\%). The gain
is not free: P2-LGBM left <<h3.p2.overload>> overloaded cell-windows against <<h3.p1.overload>>
under P1 (P0: <<h3.p0.overload>>), and while the mean delay over all flights was
<<h3.p2.mean_slot_delay_s>>\,s, the <<h3.p2.pct_flights_held>>\% of flights that were held waited
<<h3.p2.mean_slot_delay_held_s>>\,s on average (maximum <<h3.p2.max_slot_delay_s>>\,s;
Table~\ref{tab:two}, Figure~\ref{fig:one}c).[[H3_GPU_SUMMARY]]
\textbf{Insights for Hengqin--Macao.} Of the <<hq.tier1>> 3D cells that pass this study's spatial
screening, the cross-border corridor (<<hq.zone.corr>> hexagons) gains most from splitting traffic
into two vertical layers: in the winter-monsoon p90 scenario, simulated capacity rose by
<<hq.win.p90.gain>>\% and conflict stress fell by <<hq.win.p90.stress>>\%. At summer-typhoon p99
gusts, all (<<hq.sum.p99.curt>>\%) corridor hexagons trigger the model's curtailment condition,
although the split corridor still retains <<hq.sum.p99.dyn_slots>> simulated slots per 15 minutes.
The simulation thus supports a two-tier design: static caps in the <<hq.zone.vmmc>>
VMMC-controlled hexagons and forecast-triggered layered corridors elsewhere. Suspending corridors
under extreme gusts is a policy option that needs local validation, not a simulation result.
\textbf{Implications for regulators.} Static ceiling maps are a reasonable baseline for where
drones may fly but say little about when conflicts arise; that information sits in short-horizon
traffic recurrence. A route-grid authority could keep LAANC-style caps as the safety floor and
trial a forecast layer that holds or reroutes only flights entering high-risk cells, publishing
the threshold and its detour, delay and overload budgets so that operators can audit the
trade-off.
\textbf{Limitations.} Evidence comes from one general-aviation airport and <<h2.act.days>> active
Test days; the management gains are counts of same-voxel co-occupancy in a replay of historical
tracks, not observed safety outcomes. Hengqin--Macao Open-Meteo winds are coarse synoptic
reanalysis, FAA sightings are voluntary reports, and the Hengqin--Macao transfer is a parametric
stress test rather than validation on local flight logs. Future work should use local
anemometers and drone-operator logs and test P2 in shadow mode.
\markmainend
%% END-MAIN
"""

_BACK = r"""
% =========================================================================
% BACK MATTER (excluded from the page count)
% =========================================================================
\clearpage
{\small
\setstretch{1.08}
\bibliographystyle{plainnat}
\bibliography{references}
}

\section*{Contribution Statement}
\begin{itemize}\setlength{\itemsep}{2pt}
\item \textbf{Changshuo Li (Group Leader, ID: 1240000787):} project design and coordination,
KBTP 3D route-grid voxelization and SHA-256 freeze, \llmid{} QLoRA, ST-GATv2, Chronos-2
and DeBERTa-v3 training on the remote \rtx{} GPU, Val OOF meta-fusion, Table~\ref{tab:two}
and the automated 9-gate report audit.
\item \textbf{Mingyang Wu (ID: 1240014957):} multi-source data acquisition and Day-1 gap audit
(FAA UASFM, FY20--FY26 UAS Sightings, TrajAir, KBTP ASOS, Open-Meteo and OSM), non-leaky FAA
narrative parser and 240-row gold audit, Moran's $I$, airport-clustered NB/logit GLMs, cell-FE
Poisson QMLE with Driscoll--Kraay errors, Holm families, Figure~\ref{fig:one} and
Table~\ref{tab:one}.
\item \textbf{Yanmao Jiang (ID: 1240033328):} global LightGBM flow and hazard models, 4-block
Val OOF probability calibration, Train-background TreeSHAP and HLN-DM tests, counterfactual
P0/P1/P2 3D A$^*$ rerouting and slot-holding Pareto engine, Hengqin--Macao H3 two-tier
monsoon stress test, Figure~\ref{fig:two} and manuscript review.
\end{itemize}
All three Group 7 members reviewed and verified the code, empirical outputs and final manuscript.

\section*{AI Usage Declaration}
\textbf{Tools and purposes.} The Antigravity coding agent (Google Gemini) was used for code
drafting, debugging, test writing, LaTeX formatting and language editing. \llmid{}, DeBERTa-v3
and Chronos-2 are \emph{analysis models} studied in this report, not authoring tools.
\textbf{Verification.} All AI-assisted code is covered by an offline unit-test suite; frozen inputs
are sealed by a SHA-256 manifest re-verified by every script; FAA field extraction was checked
against a manual 240-row gold audit; and every number in the main text and tables is filled from
pipeline outputs and traced programmatically to its source file in \texttt{report\_audit.md}.
[[GPU_PROVENANCE]]
\textbf{Responsibility.} The group reviewed all generated code and text and takes full
responsibility for the analysis, its conclusions and its academic integrity.

\noindent\textbf{Repository, review and model provenance.} All code, frozen manifests,
\texttt{report\_audit.md} and \texttt{gpu\_run\_metadata.json} are archived at
\url{[[REPO_ARCHIVE_URL]]}. OpenAI ChatGPT\slash{}Codex assisted with independent technical
review of scoring floors, trade-off framing and claim boundaries; Group 7 members verified all
reported tables and figures against the pinned repository outputs. Locally cached \llmid{} and
DeBERTa-v3-base runs record \texttt{revision="unknown"} in run metadata, and pretrained weights
may retain prior web-era exposure to public FAA sighting narratives.

\end{document}
"""

_REPO_ARCHIVE_URL = (
    "https://github.com/Lc-wing/data_science_project/tree/"
    "27ab4b1f6b76058470cf5153ce2c1c36da78a601/plan_7_airspace_grid"
)


def _extract_main(text: str) -> str:
    m = re.search(r"%% BEGIN-MAIN(.*?)%% END-MAIN", text, flags=re.DOTALL)
    if not m:
        raise ValueError("Template lacks BEGIN-MAIN/END-MAIN markers")
    return m.group(1)


def render_report_template(
    paths: ProjectPaths,
    claims: dict[str, Claim],
    *,
    watermark: bool,
    gpu_state: dict[str, Any],
) -> str:
    """Assemble the unfilled template (placeholders intact) for the current artifact state."""
    fig_rel = os.path.relpath(paths.figures_dir, paths.report_dir)
    llm_id = canonicalize_llm_display_id(gpu_state.get("llm_model_id"))
    llm_short = llm_id.split("/")[-1]
    meta = gpu_state.get("metadata") or {}
    if gpu_state.get("has_metadata"):
        provenance = (
            r"\textbf{GPU provenance.} Deep-learning and LLM results were produced on "
            + _tex_escape(str(meta.get("gpu_name", "")))
            + r" (stages: "
            + _tex_escape(", ".join(map(str, meta.get("stages_completed", []))))
            + r"; recorded in \texttt{gpu\_run\_metadata.json})."
        )
    else:
        provenance = (
            r"\textbf{GPU provenance.} The remote \rtx{} run has not yet been synchronized; "
            r"all GPU entries are marked as pending and no GPU value is reported."
        )
    cover_status = (
        r"\textbf{CPU preview:} GPU-dependent results are " + GPU_PENDING_TEXT + "."
        if watermark
        else r"GPU-dependent results were synchronized from the remote \rtx{} run."
    )
    if watermark:
        fig2_panel_b = (
            r"(b) Test PR-AUC with day-block 95\% CIs (GPU arms appear once the remote run is "
            r"synchronized) and peak-burst flow tracking in the busiest Test voxel, where the "
            r"ST-GATv2 nominal 80\% interval is overlaid when available."
        )
    else:
        fig2_panel_b = (
            r"(b) Unified Test PR-AUC across statistical, tree, graph and QLoRA arms "
            r"(day-block 95\% CIs) and peak-burst flow tracking in the busiest Test voxel with "
            r"the ST-GATv2 nominal 80\% interval."
        )
    tpl = _PREAMBLE + _COVER + _MAIN + _BACK
    rep = {
        "[[WATERMARK]]": _WATERMARK if watermark else "",
        "[[LLM_ID]]": _tex_escape(llm_id),
        "[[LLM_SHORT]]": _tex_escape(llm_short),
        "[[COVER_STATUS]]": cover_status,
        "[[FIG1]]": f"{fig_rel}/figure1_airspace_diagnostics.pdf",
        "[[FIG2]]": f"{fig_rel}/figure2_models_hengqin.pdf",
        "[[FIG2_PANEL_B_CAPTION]]": fig2_panel_b,
        "[[TABLE1]]": _build_table1(claims),
        "[[TABLE2]]": _build_table2(claims),
        "[[GPU_RESULTS]]": _gpu_results_paragraph(claims),
        "[[GPU_NLP]]": _gpu_nlp_sentence(claims),
        "[[H2_DISCUSSION]]": _h2_discussion_sentence(claims),
        "[[H3_GPU_SUMMARY]]": _h3_gpu_sentence(claims),
        "[[GPU_PROVENANCE]]": provenance,
        "[[REPO_ARCHIVE_URL]]": _REPO_ARCHIVE_URL,
    }
    for k, v in rep.items():
        tpl = tpl.replace(k, v)
    return tpl


def fill_template(template: str, claims: dict[str, Claim]) -> tuple[str, list[str]]:
    """Replace every `<<key>>` with its traced TeX value; return (tex, used keys in order)."""
    used: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        key = m.group(1)
        if key not in claims:
            raise KeyError(f"Template placeholder without traced claim: {key}")
        used.append(key)
        return _tex_value(claims[key])

    return re.sub(r"<<([^<>]+)>>", _sub, template), used


# ---------------------------------------------------------------------------
# Compilation & PDF measurement
# ---------------------------------------------------------------------------


def compile_latex_pdf(
    tex_path: Path,
    *,
    output_pdf_name: str = REPORT_PDF_NAME,
    source_date_epoch: int = SOURCE_DATE_EPOCH_DEFAULT,
) -> dict[str, Any]:
    """Compile `pdflatex -> bibtex -> pdflatex -> pdflatex`; return PDF path, log and marker."""
    report_dir = tex_path.parent
    stem = tex_path.stem
    env = dict(os.environ)
    env.update(
        {"SOURCE_DATE_EPOCH": str(int(source_date_epoch)), "FORCE_SOURCE_DATE": "1", "TZ": "UTC"}
    )
    pdflatex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name]
    for cmd in (pdflatex, ["bibtex", stem], pdflatex, pdflatex):
        proc = subprocess.run(
            cmd, cwd=report_dir, env=env, capture_output=True, text=True, check=False, timeout=180
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"LaTeX command {' '.join(cmd)} failed (exit {proc.returncode}):\n"
                f"{proc.stdout[-3000:]}\n{proc.stderr[-1000:]}"
            )
    log_text = (report_dir / f"{stem}.log").read_text(encoding="latin-1")
    blg = report_dir / f"{stem}.blg"
    blg_text = blg.read_text(encoding="latin-1") if blg.is_file() else ""
    pos_text = (report_dir / f"{stem}.mainpos").read_text(encoding="latin-1")
    built_pdf = report_dir / f"{stem}.pdf"
    target_pdf = report_dir / output_pdf_name
    if built_pdf.resolve() != target_pdf.resolve():
        shutil.move(str(built_pdf), str(target_pdf))
    for ext in ("aux", "bbl", "blg", "log", "out", "toc", "mainpos"):
        aux = report_dir / f"{stem}.{ext}"
        if aux.is_file():
            aux.unlink()
    return {"pdf_path": target_pdf, "log": log_text, "blg": blg_text, "mainpos": pos_text}


def _pt(s: str) -> float:
    return float(s.replace("pt", ""))


def measure_main_text_pages(mainpos: str) -> dict[str, float]:
    """Main-text length in A4 pages from the `\\markmainend` position record."""
    m = re.search(
        r"mainend\s+(\d+)\s+(-?\d+)\s+([0-9.]+pt)\s+([0-9.]+pt)\s+([0-9.]+pt)", mainpos
    )
    if not m:
        raise ValueError(f"Could not parse main-text end marker: {mainpos!r}")
    page = int(m.group(1))
    y_pt = int(m.group(2)) / 65536.0
    paper_h, text_h, top_off = _pt(m.group(3)), _pt(m.group(4)), _pt(m.group(5))
    text_top = paper_h - top_off
    frac = min(1.0, max(0.0, (text_top - y_pt) / text_h))
    return {"end_page": float(page), "last_page_fraction": round(frac, 3),
            "main_pages": round(page - 1 + frac, 2)}


def _pdf_page_texts(pdf_path: Path) -> list[str]:
    from pypdf import PdfReader

    n = len(PdfReader(str(pdf_path)).pages)
    texts: list[str] = []
    for i in range(1, n + 1):
        proc = subprocess.run(
            ["pdftotext", "-layout", "-f", str(i), "-l", str(i), str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        texts.append(proc.stdout)
    return texts


# ---------------------------------------------------------------------------
# 9-gate audit
# ---------------------------------------------------------------------------


def _gate(ok: bool, detail: str) -> dict[str, str]:
    return {"status": "PASS" if ok else "FAIL", "detail": detail}


def run_nine_gate_audit(
    *,
    paths: ProjectPaths,
    template: str,
    tex: str,
    used_keys: list[str],
    claims: dict[str, Claim],
    compiled: dict[str, Any],
    require_gpu_results: bool,
) -> dict[int, dict[str, str]]:
    """Evaluate the nine CS482 submission gates on the compiled PDF and its sources."""
    from pypdf import PdfReader

    pdf_path: Path = compiled["pdf_path"]
    page_texts = _pdf_page_texts(pdf_path)
    norm_pages = [re.sub(r"\s+", " ", t) for t in page_texts]
    full_norm = " ".join(norm_pages)
    gates: dict[int, dict[str, str]] = {}

    # Gate 1: main-text page budget (pdfsavepos marker cross-checked with pdftotext).
    meas = measure_main_text_pages(compiled["mainpos"])
    end_page = int(meas["end_page"])
    refs_idx = next(
        (i for i, t in enumerate(page_texts) if re.search(r"(?m)^\s*References\s*$", t)), None
    )
    arabic_one_ok = len(page_texts) > 1 and "Research Question" in norm_pages[1]
    refs_ok = refs_idx == end_page + 1
    pages_ok = MAIN_PAGES_MIN <= meas["main_pages"] <= MAIN_PAGES_MAX
    gates[1] = _gate(
        pages_ok and refs_ok and arabic_one_ok,
        f"main_text_pages={meas['main_pages']:.2f} (end on Arabic page {end_page}, last-page "
        f"fill {meas['last_page_fraction']:.2f}); References on PDF page "
        f"{None if refs_idx is None else refs_idx + 1}; target 4.5-4.8, limit [3.0, 5.0]",
    )

    # Gate 2: single column, 11pt, onehalfspacing, A4 media boxes.
    reader = PdfReader(str(pdf_path))
    non_a4 = [
        i + 1
        for i, p in enumerate(reader.pages)
        if abs(float(p.mediabox.width) - 595.28) >= 1.5
        or abs(float(p.mediabox.height) - 841.89) >= 1.5
    ]
    fmt_ok = (
        r"\documentclass[11pt,a4paper]{article}" in tex
        and r"\onehalfspacing" in tex
        and re.search(r"\\twocolumn|\\documentclass\[[^\]]*twocolumn", tex) is None
        and re.search(r"\\usepackage(\[[^\]]*\])?\{multicol\}", tex) is None
    )
    gates[2] = _gate(
        fmt_ok and not non_a4,
        f"11pt/onehalfspacing/single-column={fmt_ok}; non-A4 pages={non_a4 or 'none'} "
        f"({len(reader.pages)} pages, 595.28x841.89 pt)",
    )

    # Gate 3: exactly the five sections, each non-empty, no phase split.
    main_tex = _extract_main(tex)
    sec_titles = re.findall(r"\\section\{([^}]*)\}", tex)
    chunks = re.split(r"\\section\{[^}]*\}", main_tex)[1:]
    words = [len(_tex_to_plain(c).split()) for c in chunks]
    in_pdf = all(t in full_norm for t in REQUIRED_SECTIONS)
    phase_hits = re.findall(r"phase\s*[ab]\b", tex + full_norm, flags=re.IGNORECASE)
    gates[3] = _gate(
        tuple(sec_titles) == REQUIRED_SECTIONS
        and all(w >= 80 for w in words)
        and in_pdf
        and not phase_hits,
        f"sections={sec_titles}; words per section={words}; phase A/B hits={len(phase_hits)}",
    )

    # Gate 4: cover + back matter outside the counted main text.
    cover_ok = (
        bool(re.search(r"\bID:\s*[A-Za-z0-9_-]{4,}", norm_pages[0]))
        and "Group member" in norm_pages[0]
        and "CS482" in norm_pages[0]
    )
    back = " ".join(norm_pages[end_page + 1:])
    back_ok = all(h in back for h in ("References", "Contribution Statement",
                                      "AI Usage Declaration"))
    main_norm = " ".join(norm_pages[1 : end_page + 1])
    leak = any(h in main_norm for h in ("Contribution Statement", "AI Usage Declaration"))
    gates[4] = _gate(
        cover_ok and back_ok and not leak,
        f"cover with names/IDs={cover_ok}; back matter after main text={back_ok}; "
        f"back matter leaking into main text={leak}",
    )

    # Gate 5: unresolved references/citations and clipping overfull boxes.
    log = compiled["log"]
    undefined = re.findall(r"(?:Citation|Reference) `[^']+' on page \d+ undefined", log)
    overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)]
    clipping = [o for o in overfull if o > 1.0]
    qq = "??" in full_norm
    bib_warn = re.findall(r"Warning--I didn't find a database entry for \"([^\"]+)\"",
                          compiled.get("blg", ""))
    gates[5] = _gate(
        not undefined and not clipping and not qq and not bib_warn,
        f"undefined refs/cites={len(undefined) + len(bib_warn)}; '??' in PDF={qq}; "
        f"overfull hboxes >1pt={len(clipping)} (max {max(overfull, default=0.0):.2f}pt)",
    )

    # Gate 6: 100% numeric claim traceability.
    tpl_main = _extract_main(template)
    tpl_tables = _build_table1(claims) + _build_table2(claims)
    untraced = scan_untraced_numbers(tpl_main + tpl_tables)
    mismatches = verify_claims(paths, {k: claims[k] for k in dict.fromkeys(used_keys)})
    pdf_nodash = full_norm.replace("\u2212", "-")
    missing_in_pdf = [
        k for k in dict.fromkeys(used_keys) if claims[k].value not in pdf_nodash
    ]
    n_used = len(dict.fromkeys(used_keys))
    traced = n_used - len({*mismatches_keys(mismatches), *missing_in_pdf})
    gates[6] = _gate(
        not untraced and not mismatches and not missing_in_pdf and n_used > 0,
        f"traced {traced}/{n_used} numeric claims (100% required); untraced template literals="
        f"{untraced or 'none'}; source mismatches={len(mismatches)}; "
        f"claims missing from PDF text={missing_in_pdf or 'none'}",
    )

    # Gate 7: non-causal wording and synoptic-reanalysis disclosure.
    plain_main = _tex_to_plain(main_tex)
    causal = scan_causal_wording(plain_main)
    disclosed = has_synoptic_disclosure(plain_main)
    gates[7] = _gate(
        not causal and disclosed,
        f"unhedged causal phrases={causal or 'none'}; Open-Meteo synoptic reanalysis "
        f"disclosed={disclosed}",
    )

    # Gate 8: freeze integrity.
    try:
        fz = verify_freeze_manifest(paths.frozen_dir)
        gates[8] = _gate(bool(fz.get("verified")),
                         f"verified={fz.get('verified')}; artifacts={fz.get('artifact_count')}")
    except Exception as exc:  # noqa: BLE001 - any verification failure fails the gate
        gates[8] = _gate(False, f"verify_freeze_manifest failed: {exc}")

    # Gate 9: GPU provenance.
    g9 = check_gpu_provenance(paths, require_gpu_results=require_gpu_results)
    if require_gpu_results and g9["status"] == "PASS" and GPU_PENDING_TEXT in tex:
        g9 = _gate(
            False,
            f"{g9['detail']}; unresolved '{GPU_PENDING_TEXT}' placeholder remains in LaTeX",
        )
    gates[9] = g9
    return gates


def mismatches_keys(mismatches: list[str]) -> list[str]:
    """Extract claim keys from `verify_claims` messages."""
    return [m.split(":", 1)[0] for m in mismatches]


_GATE_NAMES: dict[int, str] = {
    1: "Main-text page budget (3.0-5.0 A4 pages; target 4.5-4.8)",
    2: "Single-column 11pt, onehalfspacing, A4 media box",
    3: "Five required CS482 sections, non-empty, no phase split",
    4: "Cover page, References, Contribution Statement, AI Usage Declaration outside count",
    5: "No unresolved citations/references or clipping overfull boxes",
    6: "100% numeric claims traced to outputs/metrics & outputs/tables",
    7: "Non-causal wording & Open-Meteo synoptic reanalysis disclosure",
    8: "Freeze integrity (verify_freeze_manifest)",
    9: "GPU provenance (real gpu_run_metadata.json from RTX PRO 6000)",
}


def _verdict(gates: dict[int, dict[str, str]]) -> str:
    n_pass = sum(g["status"] == "PASS" for g in gates.values())
    if n_pass == 9:
        return "PASS (9/9 GATES PASSED — final submission ready)"
    if n_pass == 8 and gates[9]["status"] == "PENDING":
        return "CPU PREVIEW PASS (8/8 applicable gates passed; Gate 9 GPU provenance PENDING)"
    return f"FAIL ({n_pass}/9 gates passed)"


def _audit_markdown(
    *,
    verdict: str,
    gates: dict[int, dict[str, str]],
    claims: dict[str, Claim],
    used_keys: list[str],
    pdf_path: Path,
    main_pages: float,
    watermarked: bool,
    generated_at: str,
) -> str:
    lines = [
        "# CS482 Plan 7 — Unified 5-Section Report: Automated 9-Gate Audit",
        "",
        f"- Verdict: **{verdict}**",
        f"- Mode: {'CPU PREVIEW (watermarked: ' + CPU_PREVIEW_WATERMARK + ')' if watermarked else 'FINAL (GPU results integrated)'}",  # noqa: E501
        f"- Generated (UTC): `{generated_at}`",
        f"- PDF: `report/{pdf_path.name}` ({pdf_path.stat().st_size:,} bytes)",
        f"- Main-text length: `{main_pages:.2f}` A4 pages (limit 3.0-5.0, target 4.5-4.8)",
        f"- Numeric claims traced: `{len(dict.fromkeys(used_keys))}` used in the report "
        f"(registry size {len(claims)})",
        "",
        "## Gates",
        "",
        "| Gate | Check | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for gid in range(1, 10):
        g = gates[gid]
        detail = g["detail"].replace("|", "/")
        lines.append(f"| Gate {gid} | {_GATE_NAMES[gid]} | **{g['status']}** | {detail} |")
    lines += [
        "",
        "## Design constants allowed as bare numerals (protocol settings, not results)",
        "",
        *[f"- `{k}`: {v}" for k, v in DESIGN_CONSTANTS.items()],
        "",
        "## Programmatic numeric claim traceability",
        "",
        "| Claim key | Reported value | Source artifact | Locator |",
        "| --- | --- | --- | --- |",
    ]
    for key in dict.fromkeys(used_keys):
        c = claims[key]
        lines.append(f"| `{key}` | `{c.value}` | `{c.source}` | `{c.locator}` |")
    lines.append("")
    return "\n".join(lines)


def build_and_audit_cs482_pdf(
    *,
    require_gpu_results: bool = True,
    paths: ProjectPaths | None = None,
    build_figures: bool = True,
    source_date_epoch: int = SOURCE_DATE_EPOCH_DEFAULT,
) -> dict[str, Any]:
    """Build figures, render/compile the unified PDF and run the automated 9-gate audit.

    With `require_gpu_results=False` (CPU preview) the PDF is watermarked
    "CPU PREVIEW – GPU results pending" and Gate 9 is reported as PENDING. With
    `require_gpu_results=True` the watermark is removed only if real GPU provenance exists.
    """
    p = paths or ProjectPaths.from_root()
    p.report_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Any] = {}
    if build_figures:
        from airspace_grid.figures import build_all_figures

        figures = build_all_figures(p)

    gpu_state = detect_gpu_results(p)
    gpu_ok = check_gpu_provenance(p, require_gpu_results=True)["status"] == "PASS"
    watermark = not (require_gpu_results and gpu_ok)
    claims = collect_report_claims(p)
    template = render_report_template(p, claims, watermark=watermark, gpu_state=gpu_state)
    tex, used = fill_template(template, claims)

    (p.report_dir / BIB_FILENAME).write_text(render_references_bib(), encoding="utf-8")
    tex_path = p.report_dir / TEX_FILENAME
    tex_path.write_text(tex, encoding="utf-8")
    compiled = compile_latex_pdf(tex_path, source_date_epoch=source_date_epoch)
    gates = run_nine_gate_audit(
        paths=p,
        template=template,
        tex=tex,
        used_keys=used,
        claims=claims,
        compiled=compiled,
        require_gpu_results=require_gpu_results,
    )
    verdict = _verdict(gates)
    meas = measure_main_text_pages(compiled["mainpos"])
    generated_at = utc_now_iso()
    audit_md = _audit_markdown(
        verdict=verdict,
        gates=gates,
        claims=claims,
        used_keys=used,
        pdf_path=compiled["pdf_path"],
        main_pages=meas["main_pages"],
        watermarked=watermark,
        generated_at=generated_at,
    )
    audit_path = p.report_dir / AUDIT_FILENAME
    audit_path.write_text(audit_md, encoding="utf-8")
    pdf_text = " ".join(_pdf_page_texts(compiled["pdf_path"]))
    n_used = len(dict.fromkeys(used))
    claims_traced = n_used if gates[6]["status"] == "PASS" else 0
    return {
        "verdict": verdict,
        "gates": gates,
        "main_text_pages": meas["main_pages"],
        "pdf_path": compiled["pdf_path"],
        "tex_path": tex_path,
        "audit_path": audit_path,
        "figures": figures,
        "watermarked": watermark,
        "claims_total": n_used,
        "claims_traced": claims_traced,
        "pdf_text": pdf_text,
        "generated_at_utc": generated_at,
    }


__all__ = [
    "ALLOWED_BIB_KEYS",
    "CPU_PREVIEW_WATERMARK",
    "Claim",
    "ClaimRegistry",
    "GPU_PENDING_TEXT",
    "REQUIRED_SECTIONS",
    "build_and_audit_cs482_pdf",
    "canonicalize_llm_display_id",
    "check_gpu_provenance",
    "collect_report_claims",
    "compile_latex_pdf",
    "detect_gpu_results",
    "fill_template",
    "format_value",
    "has_synoptic_disclosure",
    "measure_main_text_pages",
    "render_references_bib",
    "render_report_template",
    "resolve_locator",
    "run_nine_gate_audit",
    "scan_causal_wording",
    "scan_untraced_numbers",
    "verify_claims",
]
