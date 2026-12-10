#!/usr/bin/env python3
"""Step 05 Remote RTX PRO 6000 (96 GB) GPU Runner: 3D ST-GATv2, Chronos-2, DeBERTa-v3 & Qwen4 QLoRA.

Hard-gated: refuses to download multi-GB Hugging Face weights or invoke CUDA unless BOTH
`--allow-weight-download` is passed AND `torch.cuda.is_available()` is True.
Verifies `data/frozen/FREEZE_MANIFEST.json` SHA-256 hashes before training and writes aligned
predictions (`gpu_fused_{val,test}_predictions.parquet`), `gpu_run_metadata.json`, and Table 2.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from airspace_grid.analysis.dl.chronos_runner import (
    DEFAULT_CHRONOS_MODELS,
    run_chronos_occupancy_forecasts,
)
from airspace_grid.analysis.dl.datasets import (
    build_active_traffic_briefing_splits,
    build_stgat_graph_tensors,
    load_frozen_dl_inputs,
)
from airspace_grid.analysis.dl.deberta_faa import (
    DEFAULT_DEBERTA_MODEL,
    run_deberta_faa_benchmark,
)
from airspace_grid.analysis.dl.fusion import (
    evaluate_gpu_ablation_and_table2,
    fit_val_oof_meta_fusion,
)
from airspace_grid.analysis.dl.qlora_llm import (
    DEFAULT_FLAGSHIP_LLM_MODEL,
    cuda_total_memory_gib,
    require_cuda_and_download_flag,
    run_qwen4_dual_benchmarks,
    select_default_llm_for_vram,
)
from airspace_grid.analysis.dl.st_gat import (
    STGAT_1M_CONFIG,
    STGAT_10M_CONFIG,
    train_and_predict_stgat,
)
from airspace_grid.config import PROJECT_ROOT, RANDOM_SEED, ProjectPaths, utc_now_iso


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for remote RTX PRO 6000 (96 GB) / CUDA execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Step 05 Remote GPU Runner: 3D ST-GATv2 (1M & 10M, 5 seeds), Chronos-2 & "
            "Chronos-Bolt-Base, DeBERTa-v3-base FAA audit, Qwen/Qwen4-35B-A3B Zero-Shot & "
            "QLoRA, and 4-block chronological Val OOF Meta-Fusion."
        )
    )
    parser.add_argument(
        "--allow-weight-download",
        action="store_true",
        help="Explicitly authorize Hugging Face weight downloads and CUDA execution.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Override Plan 7 project root (defaults to plan_7_airspace_grid/).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Override outputs directory containing predictions/, metrics/, tables/.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="auto",
        help=(
            f"Hugging Face LLM ID or 'auto' (>=42 GB VRAM -> {DEFAULT_FLAGSHIP_LLM_MODEL}; "
            ">=20 GB -> Qwen/Qwen3-14B; <20 GB -> Qwen/Qwen3-8B)."
        ),
    )
    parser.add_argument(
        "--deberta-model",
        type=str,
        default=DEFAULT_DEBERTA_MODEL,
        help=f"Masked FAA narrative encoder model ID (default: {DEFAULT_DEBERTA_MODEL}).",
    )
    parser.add_argument(
        "--routes",
        nargs="+",
        choices=("all", "stgat", "chronos", "deberta", "llm", "fusion"),
        default=["all"],
        help="Subsets of GPU stages to execute (default: all).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse already-saved per-stage checkpoints under outputs/ instead of recomputing.",
    )
    parser.add_argument(
        "--stgat-seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds for 3D ST-GATv2 ensemble (default: 42 43 44 45 46).",
    )
    parser.add_argument(
        "--stgat-epochs",
        type=int,
        default=22,
        help="Maximum training epochs per ST-GATv2 seed (Val early stopping enabled).",
    )
    parser.add_argument(
        "--llm-epochs",
        type=int,
        default=1,
        help="QLoRA fine-tuning epochs per benchmark task (default: 1).",
    )
    parser.add_argument(
        "--llm-train-batch-size",
        type=int,
        default=4,
        help="Micro-batch size for QLoRA training (default: 4; grad_accum scales to eff. 16).",
    )
    parser.add_argument(
        "--max-train-briefings",
        type=int,
        default=12000,
        help="Max Train active-traffic UTM briefings for QLoRA (100%% positives kept).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Day-block bootstrap replicates for Table 2 95%% CIs (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Master deterministic seed (default: 42).",
    )
    return parser.parse_args(argv)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean_json(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hydrate_saved_gpu_state(
    *,
    outputs_root: Path,
    run_set: set[str],
) -> dict[str, Any]:
    """Load saved per-stage predictions and metadata for `--resume` or partial `--routes` runs."""
    preds_dir = Path(outputs_root) / "predictions"
    metrics_dir = Path(outputs_root) / "metrics"
    tables_dir = Path(outputs_root) / "tables"

    meta_path = metrics_dir / "gpu_run_metadata.json"
    saved_meta: dict[str, Any] = {}
    if meta_path.is_file():
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    stage_preds: dict[str, dict[str, pd.DataFrame]] = {}
    stage_metrics: dict[str, dict[str, Any]] = {}

    for slug in ("stgat_1m", "stgat_10m", "chronos_2", "chronos_bolt_base"):
        vp = preds_dir / f"{slug}_val_predictions.parquet"
        tp = preds_dir / f"{slug}_test_predictions.parquet"
        mp = metrics_dir / f"{slug}_metrics.json"
        if vp.is_file() and tp.is_file():
            stage_preds[slug] = {
                "val": pd.read_parquet(vp),
                "test": pd.read_parquet(tp),
            }
        if mp.is_file():
            stage_metrics[slug] = json.loads(mp.read_text(encoding="utf-8"))

    llm_vp = preds_dir / "llm_utm_val_scores.parquet"
    llm_tp = preds_dir / "llm_utm_test_scores.parquet"
    llm_mp = metrics_dir / "llm_qwen4_metrics.json"
    if llm_vp.is_file() and llm_tp.is_file():
        stage_preds["llm_utm"] = {
            "val": pd.read_parquet(llm_vp),
            "test": pd.read_parquet(llm_tp),
        }
    if llm_mp.is_file():
        stage_metrics["llm_qwen4"] = json.loads(llm_mp.read_text(encoding="utf-8"))

    deb_mp = metrics_dir / "deberta_faa_metrics.json"
    if deb_mp.is_file():
        stage_metrics["deberta_faa"] = json.loads(deb_mp.read_text(encoding="utf-8"))

    faa_gpu_tbl = tables_dir / "faa_nlp_benchmark_gpu.csv"
    deb_gold_tbl = preds_dir / "deberta_gold240_table.csv"
    llm_gold_tbl = preds_dir / "llm_gold240_table.csv"
    saved_faa_tables: list[pd.DataFrame] = []
    if "all" not in run_set:
        for tbl_path in (faa_gpu_tbl, deb_gold_tbl, llm_gold_tbl):
            if tbl_path.is_file():
                saved_faa_tables.append(pd.read_csv(tbl_path))

    return {
        "metadata": saved_meta,
        "stage_predictions": stage_preds,
        "stage_metrics": stage_metrics,
        "saved_faa_tables": saved_faa_tables,
    }


def main(argv: list[str] | None = None) -> int:
    """Execute remote GPU training, 4-block Val OOF fusion, and Table 2 export."""
    args = parse_args(argv)
    require_cuda_and_download_flag(
        allow_weight_download=args.allow_weight_download,
        component="05_dl_and_llm_gpu",
    )

    t0 = time.perf_counter()
    gpu_name = str(torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    vram_gb = cuda_total_memory_gib(props.total_memory)
    sm_arch = f"sm_{props.major}{props.minor}"
    resolved_llm = (
        select_default_llm_for_vram(vram_gb) if args.llm_model == "auto" else args.llm_model
    )

    paths = ProjectPaths.from_root(args.project_root or PROJECT_ROOT)
    outputs_root = args.outputs_dir.resolve() if args.outputs_dir is not None else paths.outputs_dir
    preds_dir = outputs_root / "predictions"
    metrics_dir = outputs_root / "metrics"
    tables_dir = outputs_root / "tables"
    for directory in (preds_dir, metrics_dir, tables_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print(
        f"[Plan7-GPU] GPU={gpu_name} ({vram_gb:.1f} GiB, {sm_arch}, torch={torch.__version__}) "
        f"| LLM={resolved_llm} | routes={args.routes} | resume={args.resume}",
        flush=True,
    )

    bundle = load_frozen_dl_inputs(paths.root)
    panel_df = bundle["trajair_panel_df"]
    edges_df = bundle["trajair_edges_df"]
    faa_df = bundle["faa_incidents_df"]
    gold_df = bundle["faa_gold_df"]
    feat_m = bundle["feature_manifest"]

    lgbm_val_p = (
        preds_dir / "lgbm_val_predictions.parquet"
        if (preds_dir / "lgbm_val_predictions.parquet").is_file()
        else paths.predictions_dir / "lgbm_val_predictions.parquet"
    )
    lgbm_test_p = (
        preds_dir / "lgbm_test_predictions.parquet"
        if (preds_dir / "lgbm_test_predictions.parquet").is_file()
        else paths.predictions_dir / "lgbm_test_predictions.parquet"
    )
    lgbm_val_df = pd.read_parquet(lgbm_val_p)
    lgbm_test_df = pd.read_parquet(lgbm_test_p)

    run_set = set(args.routes)
    run_all = "all" in run_set
    hydrated = hydrate_saved_gpu_state(outputs_root=outputs_root, run_set=run_set)
    stage_preds = hydrated["stage_predictions"]
    stage_metrics = hydrated["stage_metrics"]

    faa_gold_parts: list[pd.DataFrame] = []
    cpu_faa_path = (
        tables_dir / "faa_nlp_benchmark_cpu.csv"
        if (tables_dir / "faa_nlp_benchmark_cpu.csv").is_file()
        else paths.tables_dir / "faa_nlp_benchmark_cpu.csv"
    )
    if cpu_faa_path.is_file():
        faa_gold_parts.append(pd.read_csv(cpu_faa_path))
    faa_gold_parts.extend(hydrated["saved_faa_tables"])

    # 1. Stage 1: 3D SpatioTemporalGATv2 (1M & 10M presets, 5 seeds)
    if run_all or "stgat" in run_set:
        graph_data: dict[str, Any] | None = None
        for cfg_obj, slug in (
            (STGAT_1M_CONFIG, "stgat_1m"),
            (STGAT_10M_CONFIG, "stgat_10m"),
        ):
            if args.resume and slug in stage_preds and slug in stage_metrics:
                print(f"[Plan7-GPU] Resumed {slug} from saved Parquet/JSON.", flush=True)
                continue
            if graph_data is None:
                print("[Plan7-GPU] Building intra-day L=8 3D corridor graph tensors...", flush=True)
                graph_data = build_stgat_graph_tensors(panel_df, edges_df, feat_m, lookback=8)
            res_st = train_and_predict_stgat(
                graph_data=graph_data,
                cfg=cfg_obj,
                seeds=args.stgat_seeds,
                epochs=args.stgat_epochs,
                batch_size=16,
                device="cuda",
            )
            res_st["val_pred_df"].to_parquet(
                preds_dir / f"{slug}_val_predictions.parquet", index=False, compression="zstd"
            )
            res_st["test_pred_df"].to_parquet(
                preds_dir / f"{slug}_test_predictions.parquet", index=False, compression="zstd"
            )
            meta_st = {k: v for k, v in res_st.items() if not k.endswith("_df")}
            _write_json(metrics_dir / f"{slug}_metrics.json", meta_st)
            stage_preds[slug] = {"val": res_st["val_pred_df"], "test": res_st["test_pred_df"]}
            stage_metrics[slug] = meta_st
            _free_cuda()

    # 2. Stage 2: Chronos-2 (120M) & Chronos-Bolt-Base Foundation Occupancy Quantiles
    if run_all or "chronos" in run_set:
        for ch_model in DEFAULT_CHRONOS_MODELS:
            slug = ch_model.split("/")[-1].replace("-", "_")
            if args.resume and slug in stage_preds and slug in stage_metrics:
                print(f"[Plan7-GPU] Resumed {slug} from saved Parquet/JSON.", flush=True)
                continue
            res_ch = run_chronos_occupancy_forecasts(
                panel_df=panel_df,
                model_id=ch_model,
                allow_weight_download=args.allow_weight_download,
            )
            res_ch["val_pred_df"].to_parquet(
                preds_dir / f"{slug}_val_predictions.parquet", index=False, compression="zstd"
            )
            res_ch["test_pred_df"].to_parquet(
                preds_dir / f"{slug}_test_predictions.parquet", index=False, compression="zstd"
            )
            meta_ch = {k: v for k, v in res_ch.items() if not k.endswith("_df")}
            _write_json(metrics_dir / f"{slug}_metrics.json", meta_ch)
            stage_preds[slug] = {"val": res_ch["val_pred_df"], "test": res_ch["test_pred_df"]}
            stage_metrics[slug] = meta_ch
            _free_cuda()

    # 3. Stage 3: DeBERTa-v3-base (184M) Masked FAA Fine-Tuning (<= FY24 -> FY26 + 240-Gold)
    if run_all or "deberta" in run_set:
        deb_gold_p = preds_dir / "deberta_gold240_table.csv"
        if args.resume and "deberta_faa" in stage_metrics and deb_gold_p.is_file():
            print("[Plan7-GPU] Resumed DeBERTa-v3-base from saved checkpoint.", flush=True)
            faa_gold_parts.append(pd.read_csv(deb_gold_p))
        else:
            res_deb = run_deberta_faa_benchmark(
                faa_incidents_df=faa_df,
                faa_gold_df=gold_df,
                model_id=args.deberta_model,
                allow_weight_download=args.allow_weight_download,
                seed=args.seed,
            )
            res_deb["fy26_scores_df"].to_parquet(
                preds_dir / "deberta_fy26_scores.parquet", index=False, compression="zstd"
            )
            res_deb["gold_pred_df"].to_parquet(
                preds_dir / "deberta_gold240_predictions.parquet", index=False, compression="zstd"
            )
            res_deb["gold_table_df"].to_csv(deb_gold_p, index=False)
            faa_gold_parts.append(res_deb["gold_table_df"])
            meta_deb = {k: v for k, v in res_deb.items() if not k.endswith("_df")}
            _write_json(metrics_dir / "deberta_faa_metrics.json", meta_deb)
            stage_metrics["deberta_faa"] = meta_deb
            _free_cuda()

    # 4. Stage 4: Qwen/Qwen4-35B-A3B Zero-Shot & QLoRA (Section 2 FAA + Section 3.2 3D UTM)
    if run_all or "llm" in run_set:
        llm_gold_p = preds_dir / "llm_gold240_table.csv"
        if (
            args.resume
            and "llm_utm" in stage_preds
            and "llm_qwen4" in stage_metrics
            and stage_metrics["llm_qwen4"].get("model_id") == resolved_llm
            and llm_gold_p.is_file()
        ):
            print(f"[Plan7-GPU] Resumed {resolved_llm} from saved checkpoint.", flush=True)
            faa_gold_parts.append(pd.read_csv(llm_gold_p))
        else:
            utm_splits = build_active_traffic_briefing_splits(panel_df, feat_m)
            train_bs = max(1, int(args.llm_train_batch_size))
            grad_accum = max(1, (16 + train_bs - 1) // train_bs)
            res_llm = run_qwen4_dual_benchmarks(
                faa_incidents_df=faa_df,
                faa_gold_df=gold_df,
                utm_briefing_splits=utm_splits,
                model_id=resolved_llm,
                allow_weight_download=args.allow_weight_download,
                epochs=args.llm_epochs,
                train_batch_size=train_bs,
                grad_accum_steps=grad_accum,
                eval_batch_size=max(16, train_bs * 2),
                max_train_briefings=args.max_train_briefings,
                seed=args.seed,
            )
            res_llm["utm_val_scores_df"].to_parquet(
                preds_dir / "llm_utm_val_scores.parquet", index=False, compression="zstd"
            )
            res_llm["utm_test_scores_df"].to_parquet(
                preds_dir / "llm_utm_test_scores.parquet", index=False, compression="zstd"
            )
            res_llm["faa_fy26_scores_df"].to_parquet(
                preds_dir / "llm_faa_fy26_scores.parquet", index=False, compression="zstd"
            )
            res_llm["faa_gold_table_df"].to_csv(llm_gold_p, index=False)
            faa_gold_parts.append(res_llm["faa_gold_table_df"])
            meta_llm = {k: v for k, v in res_llm.items() if not k.endswith("_df")}
            _write_json(metrics_dir / "llm_qwen4_metrics.json", meta_llm)
            stage_preds["llm_utm"] = {
                "val": res_llm["utm_val_scores_df"],
                "test": res_llm["utm_test_scores_df"],
            }
            stage_metrics["llm_qwen4"] = meta_llm
            _free_cuda()

    if faa_gold_parts:
        combined_faa_gold = (
            pd.concat(faa_gold_parts, ignore_index=True)
            .drop_duplicates(subset=["model", "split_scope"], keep="last")
            .reset_index(drop=True)
        )
        combined_faa_gold.to_csv(tables_dir / "faa_nlp_benchmark_gpu.csv", index=False)

    # 5. Stage 5: 4-Block Chronological Val OOF Meta-Fusion & Unified Table 2 Export
    fusion_res = fit_val_oof_meta_fusion(
        val_lgbm_df=lgbm_val_df,
        test_lgbm_df=lgbm_test_df,
        stgat_1m_val_df=stage_preds.get("stgat_1m", {}).get("val"),
        stgat_1m_test_df=stage_preds.get("stgat_1m", {}).get("test"),
        stgat_10m_val_df=stage_preds.get("stgat_10m", {}).get("val"),
        stgat_10m_test_df=stage_preds.get("stgat_10m", {}).get("test"),
        chronos2_val_df=stage_preds.get("chronos_2", {}).get("val"),
        chronos2_test_df=stage_preds.get("chronos_2", {}).get("test"),
        llm_val_scores_df=stage_preds.get("llm_utm", {}).get("val"),
        llm_test_scores_df=stage_preds.get("llm_utm", {}).get("test"),
        n_blocks=4,
        seed=args.seed,
    )
    fused_val_df = fusion_res["gpu_fused_val_df"]
    fused_test_df = fusion_res["gpu_fused_test_df"]
    fused_val_df.to_parquet(
        preds_dir / "gpu_fused_val_predictions.parquet", index=False, compression="zstd"
    )
    fused_test_df.to_parquet(
        preds_dir / "gpu_fused_test_predictions.parquet", index=False, compression="zstd"
    )

    llm_id_for_tbl = str(stage_metrics.get("llm_qwen4", {}).get("model_id", resolved_llm))
    ablation = evaluate_gpu_ablation_and_table2(
        lgbm_test_df=lgbm_test_df,
        gpu_fused_test_df=fused_test_df,
        llm_model_id=llm_id_for_tbl,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    ablation["table2_df"].to_csv(tables_dir / "table2_gpu_ablation.csv", index=False)
    (tables_dir / "table2_gpu_ablation.md").write_text(
        ablation["markdown_table"], encoding="utf-8"
    )
    (tables_dir / "table2_gpu_ablation.tex").write_text(ablation["latex_table"], encoding="utf-8")

    llm_meta = stage_metrics.get("llm_qwen4", {})
    gpu_metadata = {
        "schema_version": "1.0",
        "generated_at_utc": utc_now_iso(),
        "freeze_manifest_verified": True,
        "gpu_name": gpu_name,
        "gpu_vram_gb": round(vram_gb, 2),
        "gpu_sm_arch": sm_arch,
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "llm_model_id": llm_id_for_tbl,
        "llm_revision": llm_meta.get("revision", "unknown"),
        "llm_precision_mode": llm_meta.get("precision_mode", "not_run"),
        "llm_fallback_reason": llm_meta.get("fallback_reason"),
        "llm_max_memory": llm_meta.get("max_memory"),
        "llm_lora_target_count": llm_meta.get("lora_target_count"),
        "llm_trainable_params": llm_meta.get("trainable_params"),
        "llm_peak_vram_gb": llm_meta.get("peak_vram_gb"),
        "deberta_model_id": args.deberta_model,
        "stages_completed": sorted(stage_metrics.keys()),
        "fusion_summary": {k: v for k, v in fusion_res.items() if not k.endswith("_df")},
        "stage_metrics": stage_metrics,
        "total_elapsed_sec": round(float(time.perf_counter() - t0), 2),
    }
    _write_json(metrics_dir / "gpu_run_metadata.json", gpu_metadata)
    _write_json(
        metrics_dir / "h2_gpu_metrics.json",
        {
            "schema_version": "1.0",
            "hypothesis": "H2_GPU",
            "generated_at_utc": utc_now_iso(),
            "gpu_name": gpu_name,
            "llm_model_id": llm_id_for_tbl,
            "llm_precision_mode": llm_meta.get("precision_mode", "not_run"),
            "table2_rows": ablation["table2_df"].to_dict(orient="records"),
        },
    )

    print(ablation["markdown_table"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
