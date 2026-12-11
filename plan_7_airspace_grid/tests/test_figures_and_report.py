"""Task 7 tests: 300-DPI figures, unified 5-section LaTeX report, and the 9-gate PDF audit.

The heavy fixtures copy the real (git-tracked, < 25 MB) Task 1-5 artifacts into an isolated
`tmp_path` project tree so that figure generation, LaTeX compilation and the audit run fully
offline without touching the committed `outputs/` or `report/` directories. The GPU fixture adds
clearly-labelled *synthetic* RTX PRO 6000 artifacts (never written to the real project tree) to
exercise the final-submission `--require-gpu-results` path.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from airspace_grid.config import REPORT_PDF_NAME, ProjectPaths

pytestmark = pytest.mark.usefixtures("block_network")

REAL_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell (SYNTHETIC TEST FIXTURE)"


def _copy_real_project(dst_root: Path) -> ProjectPaths:
    paths = ProjectPaths.from_root(dst_root)
    paths.ensure_dirs()
    gpu_prefixes = ("table2_", "stgat_", "chronos_", "deberta_", "llm_")
    for sub in ("metrics", "tables", "predictions"):
        src_dir = REAL_ROOT / "outputs" / sub
        for f in src_dir.iterdir():
            is_gpu_artifact = "gpu" in f.name or f.name.startswith(gpu_prefixes)
            if f.is_file() and not is_gpu_artifact:
                shutil.copy2(f, dst_root / "outputs" / sub / f.name)
    for tbl_name in ("management_policy_summary.csv", "management_pareto.csv"):
        tbl_p = dst_root / "outputs" / "tables" / tbl_name
        if tbl_p.is_file():
            df_t = pd.read_csv(tbl_p)
            if "policy_id" in df_t.columns:
                df_t = df_t[df_t["policy_id"].astype(str) != "P2-GPU"]
                df_t.to_csv(tbl_p, index=False)
    h3_p = dst_root / "outputs" / "metrics" / "h3_management_metrics.json"
    if h3_p.is_file():
        h3_m = json.loads(h3_p.read_text(encoding="utf-8"))
        h3_m["gpu_fused_included"] = False
        boot = h3_m.get("conflict_reduction_day_block_bootstrap_ci95")
        if isinstance(boot, dict):
            boot.pop("P2-GPU", None)
        h3_p.write_text(json.dumps(h3_m, indent=2), encoding="utf-8")
    for f in (REAL_ROOT / "data" / "frozen").iterdir():
        if f.is_file():
            shutil.copy2(f, paths.frozen_dir / f.name)
    return paths


def _write_synthetic_gpu_outputs(paths: ProjectPaths) -> None:
    """Write clearly-labelled synthetic GPU artifacts with the exact Step-05 schemas."""
    meta = {
        "schema_version": "1.0",
        "generated_at_utc": "2026-12-12T00:00:00+00:00",
        "freeze_manifest_verified": True,
        "gpu_name": SYNTHETIC_GPU_NAME,
        "gpu_vram_gb": 95.59,
        "llm_model_id": "Qwen/Qwen3.8-27B",
        "llm_precision_mode": "bf16_lora",
        "deberta_model_id": "microsoft/deberta-v3-base",
        "stages_completed": ["chronos_2", "deberta_faa", "llm_qwen4", "stgat_10m", "stgat_1m"],
    }
    (paths.metrics_dir / "gpu_run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    arms = [
        ("persistence", "Persistence Baseline", 0.8643, 0.0970, np.nan),
        ("panel_glm", "3D Panel GLM (FE)", 0.2139, 0.1388, np.nan),
        ("global_lightgbm", "Calibrated Global LightGBM", 0.2074, 0.1334, np.nan),
        ("stgat_1m", "3D ST-GATv2 (1M, 5-seed)", 0.2111, 0.1201, np.nan),
        ("stgat_10m", "3D ST-GATv2 (10M, 5-seed)", 0.2047, 0.1299, 0.8123),
        ("chronos_2", "Chronos-2 (120M, Zero-Shot)", 0.2456, np.nan, 0.7311),
        ("llm_zero_shot", "LightGBM + Qwen3.8-27B (Zero-Shot)", np.nan, 0.1312, np.nan),
        ("llm_qlora", "LightGBM + Qwen3.8-27B (QLoRA)", np.nan, 0.1377, np.nan),
        ("val_oof_meta_fusion", "Val OOF Meta-Fusion", 0.2031, 0.1419, 0.8077),
    ]
    rows = []
    for arm_id, label, dev, pr, cov in arms:
        rows.append(
            {
                "arm_id": arm_id,
                "model_label": label,
                "poisson_deviance_full": dev,
                "poisson_deviance_ci_low": dev * 0.8 if dev == dev else np.nan,
                "poisson_deviance_ci_high": dev * 1.2 if dev == dev else np.nan,
                "poisson_deviance_active": dev * 3 if dev == dev else np.nan,
                "rmse_full": 0.26 if dev == dev else np.nan,
                "rmse_active": 0.61 if dev == dev else np.nan,
                "pr_auc_full": pr,
                "pr_auc_ci_low": pr * 0.7 if pr == pr else np.nan,
                "pr_auc_ci_high": pr * 1.3 if pr == pr else np.nan,
                "pr_auc_active": pr * 1.5 if pr == pr else np.nan,
                "roc_auc_full": 0.9 if pr == pr else np.nan,
                "brier_full": 0.0016 if pr == pr else np.nan,
                "ece_full": 0.0004 if pr == pr else np.nan,
                "nominal_80_coverage_full": cov,
                "nominal_80_coverage_active": cov - 0.05 if cov == cov else np.nan,
                "dm_flow_p_holm": 0.0123 if arm_id != "global_lightgbm" and dev == dev else np.nan,
                "dm_hazard_p_holm": 0.4567 if arm_id != "global_lightgbm" and pr == pr else np.nan,
            }
        )
    pd.DataFrame(rows).to_csv(paths.tables_dir / "table2_gpu_ablation.csv", index=False)

    cpu_bench = pd.read_csv(paths.tables_dir / "faa_nlp_benchmark_cpu.csv")
    gpu_rows = []
    for model, f1 in (
        ("deberta_v3_base", 0.9111),
        ("qwen3_8_27b_zero_shot", 0.8222),
        ("qwen3_8_27b_qlora", 0.9333),
    ):
        for _, r in cpu_bench.iterrows():
            rec = r.to_dict()
            rec["model"] = model
            rec["macro_f1_3task"] = f1
            gpu_rows.append(rec)
    pd.DataFrame(gpu_rows).to_csv(paths.tables_dir / "faa_nlp_benchmark_gpu.csv", index=False)

    test_preds = pd.read_parquet(paths.predictions_dir / "lgbm_test_predictions.parquet")
    rng = np.random.default_rng(0)
    fused = test_preds[["cell_id", "date", "window_idx", "y_flow", "y_hazard"]].copy()
    base = test_preds["y_flow_hat_lgbm"].to_numpy(dtype=float)
    fused["y_flow_hat_stgat_10m"] = base * rng.uniform(0.9, 1.1, len(base))
    fused["q10_flow_stgat_10m"] = np.maximum(base * 0.3, 0.0)
    fused["q90_flow_stgat_10m"] = base * 2.2 + 0.5
    fused["y_flow_hat_fused"] = base
    fused["p_hazard_fused_cal"] = test_preds["p_hazard_lgbm_cal"].to_numpy()
    fused.to_parquet(paths.predictions_dir / "gpu_fused_test_predictions.parquet", index=False)

    pol_path = paths.tables_dir / "management_policy_summary.csv"
    pol_df = pd.read_csv(pol_path)
    p2_row = pol_df[pol_df["policy_id"] == "P2-LGBM"].iloc[0].to_dict()
    p2_row["policy_id"] = "P2-GPU"
    p2_row["policy_label"] = "P2-GPU (Meta-Fused Synthetic Test Fixture)"
    p2_row["arm_name"] = "gpu_fused"
    p2_row["conflict_slots_60s"] = 74
    p2_row["conflict_reduction_pct"] = 88.9552
    pol_df = pd.concat([pol_df[pol_df["policy_id"] != "P2-GPU"], pd.DataFrame([p2_row])],
                       ignore_index=True)
    pol_df.to_csv(pol_path, index=False)

    h3_path = paths.metrics_dir / "h3_management_metrics.json"
    h3_meta = json.loads(h3_path.read_text(encoding="utf-8"))
    h3_meta["gpu_fused_included"] = True
    h3_meta["conflict_reduction_day_block_bootstrap_ci95"]["P2-GPU"] = {
        "estimate_pct": 88.9552,
        "ci95_pct": [83.5, 95.4],
        "n_days": 16,
        "n_boot": 1000,
    }
    h3_path.write_text(json.dumps(h3_meta), encoding="utf-8")


@pytest.fixture(scope="module")
def cpu_preview_build(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from airspace_grid.report import build_and_audit_cs482_pdf

    root = tmp_path_factory.mktemp("plan7_cpu_preview")
    paths = _copy_real_project(root)
    result = build_and_audit_cs482_pdf(require_gpu_results=False, paths=paths)
    result["paths"] = paths
    return result


@pytest.fixture(scope="module")
def gpu_final_build(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from airspace_grid.report import build_and_audit_cs482_pdf

    root = tmp_path_factory.mktemp("plan7_gpu_final")
    paths = _copy_real_project(root)
    _write_synthetic_gpu_outputs(paths)
    result = build_and_audit_cs482_pdf(require_gpu_results=True, paths=paths)
    result["paths"] = paths
    return result


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def test_figures_are_300_dpi_png_and_vector_pdf(cpu_preview_build: dict) -> None:
    figs = cpu_preview_build["figures"]
    assert set(figs) == {"figure1", "figure2"}
    for name, art in figs.items():
        png, pdf = Path(art["png"]), Path(art["pdf"])
        assert png.is_file() and pdf.is_file(), name
        assert png.parent == cpu_preview_build["paths"].figures_dir
        with Image.open(png) as im:
            dpi = im.info.get("dpi")
            assert dpi is not None and round(dpi[0]) == 300 and round(dpi[1]) == 300
            w_px, h_px = im.size
        # Full-width double-column figures: >= 6.5 in wide at 300 DPI, landscape aspect.
        assert w_px >= int(6.5 * 300)
        assert 0.35 <= h_px / w_px <= 0.8
        assert pdf.read_bytes()[:5] == b"%PDF-"


# ---------------------------------------------------------------------------
# Rendered LaTeX structure
# ---------------------------------------------------------------------------


def test_tex_has_exactly_five_required_sections_and_no_phase_split(
    cpu_preview_build: dict,
) -> None:
    from airspace_grid.report import REQUIRED_SECTIONS

    tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    numbered = re.findall(r"\\section\{([^}]*)\}", tex)
    assert tuple(numbered) == REQUIRED_SECTIONS
    assert REQUIRED_SECTIONS == (
        "Research Question",
        "Data Collection and Preparation",
        "Data Analysis",
        "Method Evaluation",
        "Results and Discussion",
    )
    assert not re.search(r"phase\s*[ab]\b", tex, flags=re.IGNORECASE)
    pdf_text = cpu_preview_build["pdf_text"]
    assert not re.search(r"phase\s*[ab]\b", pdf_text, flags=re.IGNORECASE)
    # Mirrors plan_6 LaTeX conventions.
    assert r"\documentclass[11pt,a4paper]{article}" in tex
    assert r"\onehalfspacing" in tex
    assert r"\pagenumbering{roman}" in tex and r"\pagenumbering{arabic}" in tex
    assert "twocolumn" not in tex


def test_cpu_preview_is_watermarked_and_marks_gpu_rows_pending(cpu_preview_build: dict) -> None:
    from airspace_grid.report import GPU_PENDING_TEXT

    tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    assert GPU_PENDING_TEXT == "pending remote RTX PRO 6000 run"
    assert cpu_preview_build["watermarked"] is True
    assert "draftwatermark" in tex
    assert "CPU PREVIEW" in tex and "GPU results pending" in tex
    assert tex.count(GPU_PENDING_TEXT) >= 6  # ST-GATv2 x2, Chronos-2, Qwen x2, fusion (+NLP)
    assert "ST-GATv2" in tex and "Chronos-2" in tex and "DeBERTa-v3" in tex
    assert "QLoRA" in tex and "Meta-Fusion" in tex


def test_cover_back_matter_and_explicit_test_day_disclosure(cpu_preview_build: dict) -> None:
    tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    for token in (
        "Group 7",
        "Changshuo Li",
        "1240000787",
        "Mingyang Wu",
        "1240014957",
        "Yanmao Jiang",
        "1240033328",
    ):
        assert token in tex
    assert "XXXXXXX" not in tex
    assert "Group [X]" not in tex
    assert "CS482" in tex
    assert r"\bibliography{references}" in tex
    for heading in ("Contribution Statement", "AI Usage Declaration"):
        assert heading in tex
    # Deferred ledger minor: 16 active flight-days out of 17 Test calendar days.
    norm = re.sub(r"\s+", " ", cpu_preview_build["pdf_text"])
    for heading in ("References", "Contribution Statement", "AI Usage Declaration"):
        assert heading in norm
    assert re.search(r"16 active flight-days (out )?of (the )?17 Test calendar days", norm)
    # AI usage declaration content.
    assert "Antigravity" in tex and "240-row" in tex and "SHA-256" in tex


def test_references_bib_contains_only_allowed_real_entries(cpu_preview_build: dict) -> None:
    from airspace_grid.report import ALLOWED_BIB_KEYS

    bib = (cpu_preview_build["paths"].report_dir / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\{([^,]+),", bib)
    assert set(keys) == set(ALLOWED_BIB_KEYS)
    assert "2109.15158" in bib  # TrajAir
    tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    cited = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]*)\}", tex):
        cited.update(k.strip() for k in grp.split(","))
    assert cited and cited <= set(ALLOWED_BIB_KEYS)


# ---------------------------------------------------------------------------
# 9-gate audit (CPU preview)
# ---------------------------------------------------------------------------


def test_cpu_preview_passes_eight_gates_and_marks_gpu_gate_pending(
    cpu_preview_build: dict,
) -> None:
    gates = cpu_preview_build["gates"]
    assert len(gates) == 9
    for gid in range(1, 9):
        assert gates[gid]["status"] == "PASS", (gid, gates[gid])
    assert gates[9]["status"] == "PENDING"
    assert 3.0 <= cpu_preview_build["main_text_pages"] <= 5.0
    assert cpu_preview_build["claims_total"] > 80
    assert cpu_preview_build["claims_traced"] == cpu_preview_build["claims_total"]
    audit = Path(cpu_preview_build["audit_path"]).read_text(encoding="utf-8")
    assert "CPU PREVIEW" in audit and "Gate 9" in audit
    pdf = cpu_preview_build["paths"].report_dir / REPORT_PDF_NAME
    assert pdf.is_file()


def test_pdf_is_a4_single_column_and_has_no_unresolved_refs(cpu_preview_build: dict) -> None:
    from pypdf import PdfReader

    reader = PdfReader(str(cpu_preview_build["pdf_path"]))
    for page in reader.pages:
        assert abs(float(page.mediabox.width) - 595.28) < 1.5
        assert abs(float(page.mediabox.height) - 841.89) < 1.5
    assert "??" not in cpu_preview_build["pdf_text"]


# ---------------------------------------------------------------------------
# 9-gate audit (synthetic GPU fixture, final submission mode)
# ---------------------------------------------------------------------------


def test_gpu_fixture_fills_table2_and_passes_all_nine_gates(gpu_final_build: dict) -> None:
    from airspace_grid.report import GPU_PENDING_TEXT

    tex = Path(gpu_final_build["tex_path"]).read_text(encoding="utf-8")
    assert gpu_final_build["watermarked"] is False
    assert "draftwatermark" not in tex
    assert GPU_PENDING_TEXT not in tex
    # Synthetic values are pulled from the GPU artifacts, not invented by the template.
    assert "0.2047" in tex  # ST-GATv2 10M deviance
    assert "0.762" in tex  # ST-GATv2 active-corridor nominal-80% coverage
    assert "0.933" in tex  # Qwen QLoRA FAA macro-F1
    gates = gpu_final_build["gates"]
    failing = {gid: g for gid, g in gates.items() if g["status"] != "PASS"}
    assert not failing, failing
    assert gpu_final_build["verdict"].startswith("PASS")
    audit = Path(gpu_final_build["audit_path"]).read_text(encoding="utf-8")
    assert "9/9 GATES PASSED" in audit


def test_gpu_provenance_gate_fails_without_metadata(tmp_path: Path) -> None:
    from airspace_grid.report import check_gpu_provenance

    paths = ProjectPaths.from_root(tmp_path)
    paths.ensure_dirs()
    res = check_gpu_provenance(paths, require_gpu_results=True)
    assert res["status"] == "FAIL"
    res_preview = check_gpu_provenance(paths, require_gpu_results=False)
    assert res_preview["status"] == "PENDING"
    (paths.metrics_dir / "gpu_run_metadata.json").write_text(
        json.dumps({"gpu_name": "", "stages_completed": []}), encoding="utf-8"
    )
    assert check_gpu_provenance(paths, require_gpu_results=True)["status"] == "FAIL"
    # Valid metadata + Table 2 alone is still incomplete without FAA GPU NLP & P2-GPU management.
    (paths.metrics_dir / "gpu_run_metadata.json").write_text(
        json.dumps({"gpu_name": SYNTHETIC_GPU_NAME, "stages_completed": ["stgat_10m"]}),
        encoding="utf-8",
    )
    (paths.tables_dir / "table2_gpu_ablation.csv").write_text("arm_id\nstgat_10m\n",
                                                              encoding="utf-8")
    partial = check_gpu_provenance(paths, require_gpu_results=True)
    assert partial["status"] == "FAIL"
    assert "faa_nlp_benchmark_gpu.csv" in partial["detail"]
    assert "P2-GPU" in partial["detail"]


# ---------------------------------------------------------------------------
# Unit-level helpers: claim tracing, numeric scanner, wording gates
# ---------------------------------------------------------------------------


def test_claim_registry_traces_and_detects_tampering(cpu_preview_build: dict) -> None:
    from airspace_grid.report import collect_report_claims, verify_claims

    paths = cpu_preview_build["paths"]
    claims = collect_report_claims(paths)
    assert verify_claims(paths, claims) == []
    key = next(iter(claims))
    claims[key].value = claims[key].value + "9"
    problems = verify_claims(paths, claims)
    assert len(problems) == 1 and key in problems[0]


def test_untraced_numeric_literal_scanner() -> None:
    from airspace_grid.report import scan_untraced_numbers

    clean = r"The ST-GATv2 and Qwen4-35B-A3B arms (H1a, P2) reached <<h2.dev>> on FY26 data."
    assert scan_untraced_numbers(clean) == []
    dirty = r"LightGBM reached a PR-AUC of 0.42 in \ref{tab:two} with 1,234 rows."
    hits = scan_untraced_numbers(dirty)
    assert "0.42" in hits and "1,234" in hits


def test_causal_wording_scanner_and_synoptic_disclosure() -> None:
    from airspace_grid.report import has_synoptic_disclosure, scan_causal_wording

    assert scan_causal_wording("Gusts cause fewer flights and crosswind leads to conflicts.")
    assert scan_causal_wording("Ceiling cliffs drive incident severity.")
    ok = "Associations are non-causal; we do not claim causal effects of wind on flow."
    assert scan_causal_wording(ok) == []
    assert has_synoptic_disclosure(
        "Open-Meteo winds are coarse synoptic-scale reanalysis rather than street-canyon data."
    )
    assert not has_synoptic_disclosure("Open-Meteo winds were used.")


# ---------------------------------------------------------------------------
# Final review regression tests (Critical #1, #2; Important #2, #5)
# ---------------------------------------------------------------------------


def test_report_distinguishes_trajair_asos_from_hengqin_openmeteo(
    cpu_preview_build: dict,
) -> None:
    """Critical #1: TrajAir weather is 5-min KBTP ASOS/METAR; Open-Meteo is Hengqin-Macao only."""
    tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    assert "Hourly weather from Open-Meteo" not in tex
    assert "ASOS" in tex and "68,386" in tex
    # Open-Meteo synoptic disclosure remains present (for Hengqin-Macao) and passes Gate 7.
    assert "Open-Meteo" in tex and "synoptic" in tex
    figs_src = (REAL_ROOT / "src" / "airspace_grid" / "figures.py").read_text(encoding="utf-8")
    assert "synoptic |crosswind| quartile (Open-Meteo)" not in figs_src
    assert "ASOS" in figs_src


def test_report_preserves_preregistered_h1b_and_train_only_faa_nlp(
    cpu_preview_build: dict,
) -> None:
    """Critical #2: Pre-registered H1b direction (no HARKing) and Train-only FAA NLP split."""
    tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    sec1 = tex.split(r"\section{Data Collection and Preparation}")[0]
    assert "lower route-grid flow" not in sec1
    assert "train/validation gold rows" not in tex
    # Neighbor inflow IRR (1.232) must be cited in Results & Discussion.
    assert "1.232" in tex


def test_pareto_separates_p2_lgbm_and_p2_gpu_curves(tmp_path: Path) -> None:
    """Important #2a: _panel_pareto must plot P2-LGBM and P2-GPU as distinct curves (no zigzag)."""
    import matplotlib.pyplot as plt

    from airspace_grid.figures import _panel_pareto

    paths = _copy_real_project(tmp_path)
    par_path = paths.tables_dir / "management_pareto.csv"
    par = pd.read_csv(par_path)
    gpu_rows = par[par["policy_id"] == "P2-LGBM"].copy()
    gpu_rows["policy_id"] = "P2-GPU"
    gpu_rows["conflict_reduction_pct"] = np.clip(gpu_rows["conflict_reduction_pct"] + 2.0, 0, 100)
    pd.concat([par, gpu_rows], ignore_index=True).to_csv(par_path, index=False)

    fig, ax = plt.subplots()
    _panel_pareto(ax, paths)
    labels = [ln.get_label() for ln in ax.get_lines()]
    plt.close(fig)
    assert any("P2-GPU" in lab for lab in labels), f"P2-GPU curve not separated: {labels}"
    assert any("P2-LGBM" in lab for lab in labels), f"P2-LGBM curve not separated: {labels}"


def test_gpu_final_build_updates_section5_and_uses_active_coverage(
    gpu_final_build: dict,
) -> None:
    """Important #2b,c: Section 5 reflects Pass-2 GPU fusion/P2-GPU; Table 2A uses active cov."""
    tex = Path(gpu_final_build["tex_path"]).read_text(encoding="utf-8")
    sec5 = tex.split(r"\section{Results and Discussion}")[1]
    assert "P2-GPU" in sec5 or "89.0" in sec5
    assert "Meta-Fusion" in sec5 or "meta-fusion" in sec5
    # Synthetic fixture has nominal_80_coverage_full=0.8123, nominal_80_coverage_active=0.7623.
    assert "0.762" in tex
    assert "0.812" not in tex


def test_gate4_passes_with_real_student_names_replacing_placeholders(
    cpu_preview_build: dict,
) -> None:
    """Important #2d: Gate 4 must pass when real student names/IDs replace placeholder text."""
    from airspace_grid.report import compile_latex_pdf, run_nine_gate_audit

    paths = cpu_preview_build["paths"]
    orig_tex = Path(cpu_preview_build["tex_path"]).read_text(encoding="utf-8")
    real_tex = (
        orig_tex.replace("Group 7", "Group 9")
        .replace("Changshuo Li", "Alice Chan")
        .replace("1240000787", "20231001")
        .replace("Mingyang Wu", "Bob Li")
        .replace("1240014957", "20231002")
        .replace("Yanmao Jiang", "Carol Wong")
        .replace("1240033328", "20231003")
    )
    alt_tex_path = paths.report_dir / "report_real_names.tex"
    alt_tex_path.write_text(real_tex, encoding="utf-8")
    compiled = compile_latex_pdf(alt_tex_path, output_pdf_name="real_names_check.pdf")
    from airspace_grid.report import (
        collect_report_claims,
        detect_gpu_results,
        render_report_template,
    )

    claims = collect_report_claims(paths)
    tpl = render_report_template(
        paths, claims, watermark=True, gpu_state=detect_gpu_results(paths)
    )
    gates = run_nine_gate_audit(
        paths=paths,
        template=tpl,
        tex=real_tex,
        used_keys=[],
        claims=claims,
        compiled=compiled,
        require_gpu_results=False,
    )
    assert gates[4]["status"] == "PASS", gates[4]


def test_docs_consistent_with_qwen4_and_priority_device_map() -> None:
    """Important #5: Root/plan READMEs and REMOTE_GPU_SSH_GUIDE match Qwen3.8-27B contract."""
    root_readme = (REAL_ROOT.parent / "README.md").read_text(encoding="utf-8")
    assert "Qwen/Qwen3.8-27B" in root_readme
    assert "Qwen/Qwen4-35B-A3B" not in root_readme
    assert "Qwen/Qwen3-32B" not in root_readme
    assert (REAL_ROOT / "README.md").is_file()
    guide = (REAL_ROOT / "REMOTE_GPU_SSH_GUIDE.md").read_text(encoding="utf-8")
    assert "build_qwen4_priority_device_map" in guide
    assert "Qwen/Qwen3.8-27B" in guide


def test_canonicalize_llm_display_id_handles_local_weights_dir(tmp_path: Path) -> None:
    """Ensure local weights paths and HF cache dirs normalize to canonical HF IDs."""
    from airspace_grid.report import (
        canonicalize_llm_display_id,
        collect_report_claims,
        render_report_template,
    )

    assert canonicalize_llm_display_id("/root/autodl-tmp/models/Qwen3.8-27B") == "Qwen/Qwen3.8-27B"
    assert (
        canonicalize_llm_display_id("/cache/models--Qwen--Qwen3.8-27B/snapshots/123")
        == "Qwen/Qwen3.8-27B"
    )
    assert canonicalize_llm_display_id("Qwen/Qwen3.8-27B") == "Qwen/Qwen3.8-27B"
    assert canonicalize_llm_display_id(None) == "Qwen/Qwen3.8-27B"
    assert canonicalize_llm_display_id("") == "Qwen/Qwen3.8-27B"

    paths = _copy_real_project(tmp_path)
    _write_synthetic_gpu_outputs(paths)
    claims = collect_report_claims(paths)
    gpu_state = {
        "has_metadata": True,
        "llm_model_id": "/root/autodl-tmp/models/Qwen3.8-27B",
        "metadata": {
            "gpu_name": "RTX PRO 6000",
            "stages_completed": ["llm_qwen4"],
        },
    }
    tpl = render_report_template(paths, claims, watermark=False, gpu_state=gpu_state)
    assert r"\newcommand{\llmid}{Qwen/Qwen3.8-27B}" in tpl
    assert r"\newcommand{\llmshort}{Qwen3.8-27B}" in tpl
    assert "/root/autodl-tmp" not in tpl
    assert "(GPU arms appear once the remote run is synchronized)" not in tpl


def test_committed_pass2_final_report_passes_all_nine_gates() -> None:
    """Verify the built Pass-2 submission PDF/TeX/audit exist and pass all 9 gates cleanly."""
    from airspace_grid.report import GPU_PENDING_TEXT

    assert REPORT_PDF_NAME == "CS482_Group7_LowAltitudeAirspaceGrid.pdf"
    pdf_path = REAL_ROOT / "report" / REPORT_PDF_NAME
    audit_path = REAL_ROOT / "report" / "report_audit.md"
    tex_path = REAL_ROOT / "report" / "report.tex"

    assert pdf_path.is_file()
    assert not (REAL_ROOT / "report" / "CS482_GroupX_LowAltitudeAirspaceGrid.pdf").exists()
    audit_txt = audit_path.read_text(encoding="utf-8")
    tex_txt = tex_path.read_text(encoding="utf-8")

    assert "PASS (9/9 GATES PASSED — final submission ready)" in audit_txt
    assert "FINAL (GPU results integrated)" in audit_txt
    assert r"\newcommand{\llmid}{Qwen/Qwen3.8-27B}" in tex_txt
    assert "draftwatermark" not in tex_txt
    assert GPU_PENDING_TEXT not in tex_txt
    assert "/root/autodl-tmp" not in tex_txt
    for token in (
        "Group 7",
        "Changshuo Li",
        "1240000787",
        "Mingyang Wu",
        "1240014957",
        "Yanmao Jiang",
        "1240033328",
    ):
        assert token in tex_txt
    assert "XXXXXXX" not in tex_txt
    assert "Group [X]" not in tex_txt
    assert not (REAL_ROOT / "report" / "CS482_Group6_LowAltitudeAirspaceGrid.pdf").exists()


def test_cpu_benchmark_and_gpu_table_share_one_deviance_floor() -> None:
    """Review fix: persistence predicts zero flow, so its deviance depends on the prediction floor.

    The CPU benchmark (h2_forecast_benchmark.csv) and the GPU ablation table must score it with
    the same floor, otherwise Table 2 mixes two conventions in one model comparison.
    """
    import numpy as np

    from airspace_grid.evaluation import POISSON_MU_FLOOR, poisson_deviance

    assert POISSON_MU_FLOOR == 1e-6
    y = np.array([0.0, 1.0, 2.0])
    zero_fc = np.zeros(3)
    assert poisson_deviance(y, zero_fc) == pytest.approx(
        poisson_deviance(y, np.maximum(zero_fc, POISSON_MU_FLOOR))
    )

    bench = pd.read_csv(REAL_ROOT / "outputs" / "tables" / "h2_forecast_benchmark.csv")
    t2 = pd.read_csv(REAL_ROOT / "outputs" / "tables" / "table2_gpu_ablation.csv")
    t2_pers = t2.loc[t2["arm_id"] == "persistence"].iloc[0]
    for scope, col in (("full_grid", "poisson_deviance_full"),
                       ("active_corridor", "poisson_deviance_active")):
        cpu = bench.loc[
            (bench["scope"] == scope)
            & (bench["target"] == "y_flow")
            & (bench["model"] == "persistence"),
            "poisson_deviance",
        ].iloc[0]
        assert cpu == pytest.approx(float(t2_pers[col]), abs=5e-4)


