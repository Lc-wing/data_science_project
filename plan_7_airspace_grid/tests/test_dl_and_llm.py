"""Offline CPU unit test suite for Task 6: 3D ST-GATv2, Chronos-2, DeBERTa-v3, Qwen4 & SSH."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from airspace_grid.analysis.management import _resolve_prediction_columns, discover_prediction_arms
from airspace_grid.config import PROJECT_ROOT


def test_dl_datasets_intraday_stgat_windows_and_zero_leakage_prompts(
    block_network: None,
) -> None:
    """Verify frozen manifest check, intra-day L=8 ST-GATv2 windows, and zero-leakage prompts."""
    import airspace_grid.analysis as analysis_pkg
    import airspace_grid.analysis.dl as dl_pkg
    from airspace_grid.analysis.dl.datasets import (
        STGAT_CONT_FEATURES,
        build_active_traffic_briefing_splits,
        build_faa_conflict_yes_no_prompt,
        build_faa_structured_extraction_prompt,
        build_stgat_graph_tensors,
        build_utm_tactical_briefing_prompt,
        estimate_token_budget,
        load_frozen_dl_inputs,
        parse_faa_llm_json_output,
    )

    assert hasattr(analysis_pkg, "dl")
    for submod in ("datasets", "st_gat", "chronos_runner", "deberta_faa", "qlora_llm", "fusion"):
        assert hasattr(dl_pkg, submod), f"Missing dl submodule {submod}"
    with pytest.raises(AttributeError):
        _ = dl_pkg.nonexistent_dl_module_xyz

    bundle = load_frozen_dl_inputs(PROJECT_ROOT)
    panel_df = bundle["trajair_panel_df"]
    edges_df = bundle["trajair_edges_df"]
    faa_df = bundle["faa_incidents_df"]
    gold_df = bundle["faa_gold_df"]
    feat_m = bundle["feature_manifest"]

    assert len(panel_df) == 2_138_304
    assert len(edges_df) == 1_680
    assert len(faa_df) == 10_405
    assert len(gold_df) == 240
    assert len(STGAT_CONT_FEATURES) >= 15

    # Build L=8 graph tensors on 2 days per split (6 days total) and verify zero cross-day bleed
    picked_dates: list[str] = []
    for sp in ("train", "val", "test"):
        sp_dates = sorted(panel_df.loc[panel_df["split"] == sp, "date"].unique().tolist())[:2]
        picked_dates.extend(sp_dates)
    sub_panel = panel_df.loc[panel_df["date"].isin(picked_dates)].copy()

    # Inject a huge sentinel flow_t at window_idx=55 on day 0 of each split to prove day 1 window 0
    # never reads across the calendar day boundary.
    first_days = [
        sorted(sub_panel.loc[sub_panel["split"] == sp, "date"].unique().tolist())[0]
        for sp in ("train", "val", "test")
    ]
    sub_panel.loc[
        sub_panel["date"].isin(first_days) & (sub_panel["window_idx"] == 55), "flow_t"
    ] = 9999.0

    graph_data = build_stgat_graph_tensors(sub_panel, edges_df, feat_m, lookback=8)
    assert graph_data["num_nodes"] == 344
    assert graph_data["edge_index"].shape == (2, 1680)
    assert graph_data["edge_attr"].shape[0] == 1680

    for sp in ("train", "val", "test"):
        sp_pack = graph_data["splits"][sp]
        # 2 days * 55 valid target windows = 110 snapshots of 344 nodes
        assert sp_pack["x_seq"].shape[:3] == (110, 8, 344)
        assert np.isfinite(sp_pack["x_seq"]).all()
        assert len(sp_pack["meta_df"]) == 110 * 344

        # Snapshot index 55 is window_idx == 0 of the second day in this split:
        # lag steps 0..6 MUST be padded zeros with lag_valid == 0.0 (zero bleed from day 0 win 55!)
        win0_day2 = sp_pack["x_seq"][55]  # shape (8, 344, F_total)
        np.testing.assert_allclose(win0_day2[:7, :, :], 0.0, atol=1e-7)
        # Final channel is lag_valid mask: 0.0 for steps 0..6, 1.0 for step 7
        np.testing.assert_allclose(win0_day2[:7, :, -1], 0.0, atol=1e-7)
        np.testing.assert_allclose(win0_day2[7, :, -1], 1.0, atol=1e-7)

    # Active-traffic-anchored UTM tactical briefing splits & strict zero t+1 leakage check
    utm_splits = build_active_traffic_briefing_splits(sub_panel, feat_m)
    assert set(utm_splits.keys()) == {"train", "val", "test"}
    for sp_name, df_sp in utm_splits.items():
        assert not df_sp.empty, f"Expected active traffic rows in {sp_name}"
        assert df_sp["has_valid_target"].all()
        assert ((df_sp["flow_t"] > 0) | (df_sp["hazard_t"] > 0)).all()

    utm_row = utm_splits["train"].iloc[0].to_dict()
    utm_row["y_flow"] = 876.5432
    utm_row["y_hazard"] = 1
    utm_row["future_secret_t_plus_1"] = "SENTINEL_FUTURE_LEAK_99"
    utm_prompt = build_utm_tactical_briefing_prompt(utm_row)
    assert utm_prompt.endswith("Answer YES or NO:")
    assert estimate_token_budget(utm_prompt) <= 320
    for forbidden in ("876.543", "y_flow", "y_hazard", "SENTINEL_FUTURE_LEAK_99"):
        assert forbidden not in utm_prompt, f"Forward t+1 leak {forbidden!r} in UTM prompt!"

    # FAA prompts must use ONLY masked_pre_outcome_text and never leak raw post-outcome summary
    faa_row = gold_df.iloc[0].to_dict()
    faa_row["summary"] = (
        str(faa_row["masked_pre_outcome_text"])
        + " PILOT TOOK EVASIVE ACTION. COUNTY SHERIFF NOTIFIED. NMAC REPORTED."
    )
    faa_row["gold_uas_altitude_ft"] = 7654.0
    faa_row["gold_is_close_or_evasive"] = 1
    faa_yn_prompt = build_faa_conflict_yes_no_prompt(faa_row)
    faa_json_prompt = build_faa_structured_extraction_prompt(faa_row)
    assert faa_yn_prompt.endswith("Answer YES or NO:")
    for p_txt in (faa_yn_prompt, faa_json_prompt):
        for leak_phrase in (
            "EVASIVE ACTION",
            "SHERIFF NOTIFIED",
            "NMAC REPORTED",
            "7654",
            "gold_uas_altitude_ft",
            "gold_is_close_or_evasive",
        ):
            assert leak_phrase not in p_txt, f"Outcome leak {leak_phrase!r} in FAA prompt!"

    parsed_json = parse_faa_llm_json_output(
        '```json\n{"uas_altitude_ft": 1800, "exceeds_400ft": 1, '
        '"is_approach_departure": 1, "is_close_or_evasive": 0}\n```'
    )
    assert parsed_json == {
        "uas_altitude_ft": 1800.0,
        "exceeds_400ft": 1,
        "is_approach_departure": 1,
        "is_close_or_evasive": 0,
    }


def test_stgat_1m_and_10m_param_counts_non_crossing_quantiles_and_cpu_training(
    block_network: None,
) -> None:
    """Verify ST-GATv2 1M/10M exact parameter bands, joint loss backward grads, and CPU training."""
    from airspace_grid.analysis.dl.st_gat import (
        STGAT_1M_CONFIG,
        STGAT_10M_CONFIG,
        SpatioTemporalGATv2,
        count_trainable_parameters,
        nominal_interval_coverage,
        pinball_loss,
        stgat_joint_loss,
        train_and_predict_stgat,
    )

    m_1m = SpatioTemporalGATv2(STGAT_1M_CONFIG)
    m_10m = SpatioTemporalGATv2(STGAT_10M_CONFIG)
    n_1m = count_trainable_parameters(m_1m)
    n_10m = count_trainable_parameters(m_10m)
    assert 900_000 <= n_1m <= 1_500_000, f"STGAT-1M params out of [0.9M, 1.5M] band: {n_1m:,}"
    assert 9_000_000 <= n_10m <= 13_000_000, f"STGAT-10M params out of [9M, 13M] band: {n_10m:,}"

    # Verify forward shapes, non-crossing quantiles, and backward gradients on a 12-node 3D graph
    n_nodes = 12
    n_feat = STGAT_1M_CONFIG.in_channels
    tiny_cfg = STGAT_1M_CONFIG.with_overrides(
        num_nodes=n_nodes,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
    )
    tiny_model = SpatioTemporalGATv2(tiny_cfg)
    x_seq = torch.randn(3, 8, n_nodes, n_feat)
    src = torch.tensor([i for i in range(n_nodes - 1)] + [i + 1 for i in range(n_nodes - 1)])
    dst = torch.tensor([i + 1 for i in range(n_nodes - 1)] + [i for i in range(n_nodes - 1)])
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.randn(edge_index.size(1), tiny_cfg.edge_dim)
    band_ids = torch.arange(n_nodes) % 3

    out = tiny_model(x_seq, edge_index=edge_index, edge_attr=edge_attr, band_ids=band_ids)
    assert out["y_flow_hat"].shape == (3, n_nodes)
    assert out["quantiles"].shape == (3, n_nodes, 3)
    assert out["hazard_logit"].shape == (3, n_nodes)
    assert (out["y_flow_hat"] > 0.0).all()
    assert (out["quantiles"][..., 0] >= -1e-7).all()
    assert (out["quantiles"][..., 0] <= out["quantiles"][..., 1] + 1e-6).all()
    assert (out["quantiles"][..., 1] <= out["quantiles"][..., 2] + 1e-6).all()

    y_flow = torch.poisson(torch.full((3, n_nodes), 0.4))
    y_haz = (y_flow >= 2.0).float()
    loss_q = pinball_loss(out["quantiles"], y_flow)
    assert torch.isfinite(loss_q)
    loss_total = stgat_joint_loss(out, y_flow=y_flow, y_hazard=y_haz, pos_weight=4.0)
    assert torch.isfinite(loss_total)
    loss_total.backward()
    grad_sum = sum(
        float(p.grad.abs().sum().item()) for p in tiny_model.parameters() if p.grad is not None
    )
    assert grad_sum > 0.0

    assert nominal_interval_coverage(
        np.array([0.0, 1.0, 2.0, 5.0]),
        np.array([0.0, 0.5, 1.0, 1.0]),
        np.array([0.5, 1.5, 3.0, 4.0]),
    ) == pytest.approx(0.75)

    # Mini end-to-end 2-seed CPU training & Val early stopping verification
    rng = np.random.default_rng(42)

    def _mk_graph_split(n_snaps: int, split_name: str, day_offset: int) -> dict[str, Any]:
        xs = rng.normal(0.0, 1.0, size=(n_snaps, 8, n_nodes, n_feat)).astype(np.float32)
        yf = rng.poisson(0.25, size=(n_snaps, n_nodes)).astype(np.float32)
        yh = (yf >= 2.0).astype(np.int64)
        # Ensure at least 2 positive and 2 negative hazard events for temperature scaling
        yh[0, 0] = 1
        yh[1, 1] = 1
        yh[0, 2] = 0
        rows = []
        for s_i in range(n_snaps):
            d_idx = day_offset + (s_i // 4)
            w_idx = s_i % 4
            for n_i in range(n_nodes):
                rows.append(
                    {
                        "cell_id": f"C_x00_y{n_i // 3:02d}_z{n_i % 3}",
                        "date": f"2021-03-{d_idx + 1:02d}",
                        "day_idx": d_idx,
                        "window_idx": w_idx,
                        "iz": n_i % 3,
                        "has_active_neighborhood": bool(n_i % 2 == 0),
                        "split": split_name,
                        "y_flow": float(yf[s_i, n_i]),
                        "y_hazard": int(yh[s_i, n_i]),
                    }
                )
        return {
            "x_seq": xs,
            "y_flow": yf,
            "y_hazard": yh,
            "meta_df": pd.DataFrame(rows),
        }

    synth_graph = {
        "num_nodes": n_nodes,
        "in_channels": n_feat,
        "edge_dim": tiny_cfg.edge_dim,
        "edge_index": edge_index.numpy(),
        "edge_attr": edge_attr.numpy().astype(np.float32),
        "band_ids": band_ids.numpy().astype(np.int64),
        "splits": {
            "train": _mk_graph_split(8, "train", 0),
            "val": _mk_graph_split(8, "val", 10),
            "test": _mk_graph_split(8, "test", 20),
        },
    }
    res_stgat = train_and_predict_stgat(
        graph_data=synth_graph,
        cfg=tiny_cfg,
        seeds=(42, 43),
        epochs=2,
        batch_size=4,
        device="cpu",
    )
    assert res_stgat["param_count"] == count_trainable_parameters(tiny_model)
    assert len(res_stgat["seed_summaries"]) == 2
    assert len(res_stgat["val_pred_df"]) == 8 * n_nodes
    assert len(res_stgat["test_pred_df"]) == 8 * n_nodes
    assert (res_stgat["test_pred_df"]["y_flow_hat"] > 0.0).all()
    assert res_stgat["test_pred_df"]["p_hazard_cal"].between(0.0, 1.0).all()
    assert 0.0 <= res_stgat["test_nominal_80_coverage_full"] <= 1.0


def test_chronos_intraday_causal_contexts_and_deberta_multitask_gold_eval(
    block_network: None,
) -> None:
    """Verify Chronos intra-day causal context builder & DeBERTa multi-task FAA gold evaluation."""
    from airspace_grid.analysis.dl.chronos_runner import (
        DEFAULT_CHRONOS_MODELS,
        assemble_full_chronos_predictions,
        build_intraday_chronos_contexts,
        run_chronos_occupancy_forecasts,
    )
    from airspace_grid.analysis.dl.deberta_faa import (
        DEFAULT_DEBERTA_MODEL,
        DebertaMultiTaskModel,
        evaluate_faa_predictions_on_gold_240,
        run_deberta_faa_benchmark,
    )

    assert "amazon/chronos-2" in DEFAULT_CHRONOS_MODELS
    assert "amazon/chronos-bolt-base" in DEFAULT_CHRONOS_MODELS
    assert DEFAULT_DEBERTA_MODEL == "microsoft/deberta-v3-base"

    with pytest.raises(RuntimeError, match="allow-weight-download"):
        run_chronos_occupancy_forecasts(
            panel_df=pd.DataFrame(),
            model_id="amazon/chronos-2",
            allow_weight_download=False,
        )
    with pytest.raises(RuntimeError, match="allow-weight-download"):
        run_deberta_faa_benchmark(
            faa_incidents_df=pd.DataFrame(),
            faa_gold_df=pd.DataFrame(),
            allow_weight_download=False,
        )

    # Synthetic 2-cell x 3-day panel (train/val/test) testing strict intra-day boundary purge
    rows = []
    for d_i, (dt, sp) in enumerate(
        [("2021-03-10", "train"), ("2021-03-18", "val"), ("2021-04-04", "test")]
    ):
        for cid, iz in [("C_x06_y04_z0", 0), ("C_x01_y01_z2", 2)]:
            for w in range(6):
                # Inject huge sentinel 555.0 on window 5 of prior day to verify zero cross-day bleed
                fl = 555.0 if w == 5 else float((w + 1) if cid == "C_x06_y04_z0" else 0.0)
                rows.append(
                    {
                        "cell_id": cid,
                        "date": dt,
                        "day_idx": d_i,
                        "split": sp,
                        "window_idx": w,
                        "iz": iz,
                        "flow_t": fl,
                        "has_active_neighborhood": cid == "C_x06_y04_z0",
                        "has_valid_target": w < 5,
                        "y_flow": 1.0 if cid == "C_x06_y04_z0" else 0.0,
                        "y_hazard": 0,
                    }
                )
    mini_panel = pd.DataFrame(rows)
    ctx_bundle = build_intraday_chronos_contexts(mini_panel, split="test", min_context_len=4)
    # Only active-neighborhood valid-target rows (5 windows for C_x06_y04_z0) are queued for GPU
    assert len(ctx_bundle["contexts"]) == 5
    for seq in ctx_bundle["contexts"]:
        assert len(seq) >= 4
        # Must NEVER contain prior day's window-5 sentinel 555.0!
        assert 555.0 not in seq.tolist()

    q_active = np.tile(np.array([[0.1, 0.8, 1.9]], dtype=np.float32), (5, 1))
    mean_active = np.full(5, 0.95, dtype=np.float32)
    full_pred = assemble_full_chronos_predictions(
        mini_panel,
        split="test",
        ctx_bundle=ctx_bundle,
        active_quantiles=q_active,
        active_mean=mean_active,
    )
    assert len(full_pred) == 10  # All 2 cells * 5 valid-target windows covered!
    assert (full_pred["y_flow_hat"] > 0.0).all()
    assert (full_pred["q10_flow"] <= full_pred["q50_flow"] + 1e-6).all()
    assert (full_pred["q50_flow"] <= full_pred["q90_flow"] + 1e-6).all()

    # Verify DebertaMultiTaskModel CPU forward/backward with a tiny mock encoder
    class _TinyEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16)
            self.emb = nn.Embedding(64, 16)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            h = self.emb(input_ids) * attention_mask.unsqueeze(-1).float()
            return SimpleNamespace(last_hidden_state=h)

    deb_model = DebertaMultiTaskModel(_TinyEncoder(), dropout=0.1)
    ids = torch.randint(1, 50, (4, 10))
    mask = torch.ones((4, 10), dtype=torch.long)
    deb_out = deb_model(ids, mask)
    assert deb_out["task_logits"].shape == (4, 3)
    assert deb_out["alt_known_logit"].shape == (4,)
    assert deb_out["log_alt_pred"].shape == (4,)
    loss_deb = deb_out["task_logits"].pow(2).mean() + deb_out["log_alt_pred"].pow(2).mean()
    loss_deb.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in deb_model.parameters())

    # Verify 240-row gold evaluator matches exact 19-column schema of faa_nlp_benchmark_cpu.csv
    gold_df = pd.read_csv(PROJECT_ROOT / "data" / "frozen" / "faa_gold_audit_240.csv")
    cpu_bench = pd.read_csv(PROJECT_ROOT / "outputs" / "tables" / "faa_nlp_benchmark_cpu.csv")
    pred_gold = pd.DataFrame(
        {
            "incident_id": gold_df["incident_id"],
            "pred_uas_altitude_ft": gold_df["parser_uas_altitude_ft"],
            "pred_exceeds_400ft": gold_df["parser_exceeds_400ft"],
            "pred_is_approach_departure": gold_df["parser_is_approach_departure"],
            "pred_is_close_or_evasive": gold_df["parser_is_close_or_evasive"],
        }
    )
    _, table_df = evaluate_faa_predictions_on_gold_240(
        gold_df,
        pred_gold,
        model_name="deberta_v3_base",
    )
    assert list(table_df.columns) == list(cpu_bench.columns)
    assert set(table_df["split_scope"].tolist()) == {"all_240", "train_80", "val_80", "test"}
    assert (table_df["masked_text_leak_count"] == 0).all()


def test_qwen4_moe_lora_filter_non_thinking_and_bf16_fallback(
    block_network: None,
) -> None:
    """Verify Qwen4-35B-A3B loader, strict text LoRA targets, non-thinking chat & bf16 fallback."""
    from airspace_grid.analysis.dl.qlora_llm import (
        LLM_INT8_SKIP_MODULES,
        build_max_memory_map,
        compute_yes_no_log_odds,
        detect_model_loader_kind,
        format_non_thinking_prompt,
        load_quantized_or_bf16_lora_model,
        require_cuda_and_download_flag,
        select_default_llm_for_vram,
        select_qwen4_text_lora_targets,
    )

    # 1. VRAM-aware flagship model selection
    assert select_default_llm_for_vram(96.0) == "Qwen/Qwen3.8-27B"
    assert select_default_llm_for_vram(42.0) == "Qwen/Qwen3.8-27B"
    assert select_default_llm_for_vram(36.0) == "Qwen/Qwen3.8-27B"
    assert select_default_llm_for_vram(24.0) == "Qwen/Qwen3-14B"
    assert select_default_llm_for_vram(16.0) == "Qwen/Qwen3-8B"

    # 2. Loader dispatch for Qwen4MoeForConditionalGeneration vs dense CausalLM
    assert (
        detect_model_loader_kind("qwen4_moe", ["Qwen4MoeForConditionalGeneration"])
        == "image_text_to_text"
    )
    assert (
        detect_model_loader_kind("qwen3_5", ["Qwen3_5ForConditionalGeneration"])
        == "image_text_to_text"
    )
    assert detect_model_loader_kind("qwen3", ["Qwen3ForCausalLM"]) == "causal_lm"

    # 3. Real PyTorch Qwen4MoeForConditionalGeneration-shaped hierarchy for LoRA target verification
    class _MockLinearAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkv = nn.Linear(8, 24, bias=False)
            self.in_proj_z = nn.Linear(8, 8, bias=False)
            self.in_proj_a = nn.Linear(8, 4, bias=False)
            self.in_proj_b = nn.Linear(8, 4, bias=False)
            self.out_proj = nn.Linear(8, 8, bias=False)

    class _MockSparseSelfAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.k_proj = nn.Linear(8, 4, bias=False)
            self.v_proj = nn.Linear(8, 4, bias=False)
            self.o_proj = nn.Linear(8, 8, bias=False)
            self.indexer = nn.ModuleDict(
                {
                    "q_proj": nn.Linear(8, 4, bias=False),
                    "k_proj": nn.Linear(8, 4, bias=False),
                }
            )

    class _MockPackedRoutedExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Real Qwen4 MoE stores 256 routed experts as 3D packed nn.Parameters
            self.gate_up_proj = nn.Parameter(torch.randn(4, 8, 16))
            self.down_proj = nn.Parameter(torch.randn(4, 8, 8))
            # Also include an nn.Linear under .experts. to guarantee path exclusion catches it too
            self.up_proj = nn.Linear(8, 8, bias=False)

    class _MockSharedExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)
            self.down_proj = nn.Linear(16, 8, bias=False)

    class _MockMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(8, 4, bias=False)
            self.shared_expert_gate = nn.Linear(8, 1, bias=False)
            self.experts = _MockPackedRoutedExperts()
            self.shared_expert = _MockSharedExpert()

    class _MockQwen4MoeForConditionalGeneration(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer0 = nn.Module()
            layer0.linear_attn = _MockLinearAttn()
            layer0.attn_hyper_connection = nn.ModuleDict({"out_proj": nn.Linear(8, 8, bias=False)})
            layer0.mlp = _MockMoeBlock()
            layer0.mlp_hyper_connection = nn.ModuleDict({"down_proj": nn.Linear(8, 8, bias=False)})

            layer2 = nn.Module()
            layer2.ple_ngram_embed = nn.Embedding(32, 8)
            layer2.linear_attn = _MockLinearAttn()
            layer2.mlp = _MockMoeBlock()

            layer3 = nn.Module()
            layer3.self_attn = _MockSparseSelfAttn()
            layer3.mlp = _MockMoeBlock()

            lang = nn.Module()
            lang.layers = nn.ModuleList([layer0, nn.Module(), layer2, layer3])

            visual = nn.Module()
            vis_blk = nn.Module()
            vis_blk.attn = nn.ModuleDict(
                {"q_proj": nn.Linear(8, 8, bias=False), "o_proj": nn.Linear(8, 8, bias=False)}
            )
            visual.blocks = nn.ModuleList([vis_blk])
            visual.merger = nn.ModuleDict({"gate_proj": nn.Linear(8, 8, bias=False)})

            self.model = nn.Module()
            self.model.language_model = lang
            self.model.visual = visual

            mtp_layer = nn.Module()
            mtp_layer.self_attn = _MockSparseSelfAttn()
            mtp_layer.mlp = _MockSharedExpert()
            self.mtp = nn.Module()
            self.mtp.layers = nn.ModuleList([mtp_layer])
            self.lm_head = nn.Linear(8, 64, bias=False)

    mock_qwen4 = _MockQwen4MoeForConditionalGeneration()
    targets = select_qwen4_text_lora_targets(mock_qwen4)
    expected_targets = sorted(
        [
            # Layer 0 Gated DeltaNet + shared_expert
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.0.linear_attn.in_proj_z",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.language_model.layers.0.linear_attn.in_proj_b",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj",
            "model.language_model.layers.0.mlp.shared_expert.up_proj",
            "model.language_model.layers.0.mlp.shared_expert.down_proj",
            # Layer 2 Gated DeltaNet + shared_expert (PLE n-gram table excluded)
            "model.language_model.layers.2.linear_attn.in_proj_qkv",
            "model.language_model.layers.2.linear_attn.in_proj_z",
            "model.language_model.layers.2.linear_attn.in_proj_a",
            "model.language_model.layers.2.linear_attn.in_proj_b",
            "model.language_model.layers.2.linear_attn.out_proj",
            "model.language_model.layers.2.mlp.shared_expert.gate_proj",
            "model.language_model.layers.2.mlp.shared_expert.up_proj",
            "model.language_model.layers.2.mlp.shared_expert.down_proj",
            # Layer 3 Qwen Sparse Attention + shared_expert (indexer excluded)
            "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.3.self_attn.k_proj",
            "model.language_model.layers.3.self_attn.v_proj",
            "model.language_model.layers.3.self_attn.o_proj",
            "model.language_model.layers.3.mlp.shared_expert.gate_proj",
            "model.language_model.layers.3.mlp.shared_expert.up_proj",
            "model.language_model.layers.3.mlp.shared_expert.down_proj",
        ]
    )
    assert targets == expected_targets
    for bad_sub in (
        "visual",
        "mtp",
        "experts.",
        "indexer",
        "hyper_connection",
        "lm_head",
        "shared_expert_gate",
    ):
        assert all(bad_sub not in t for t in targets)
    assert all(not t.endswith(".gate") for t in targets)

    # 4. Non-thinking prompt formatting for Qwen4 encoding_qwen4.py AND Qwen3 Jinja templates
    class _MockQwen4TiktokenTokenizer:
        def __init__(self) -> None:
            self.last_kwargs: dict[str, Any] = {}

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            reasoning_effort: str = "high",
            preserve_thinking: bool = True,
        ) -> str:
            self.last_kwargs = {
                "reasoning_effort": reasoning_effort,
                "preserve_thinking": preserve_thinking,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
            user_txt = messages[-1]["content"]
            if reasoning_effort != "off":
                return f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            return f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n"

    q4_tok = _MockQwen4TiktokenTokenizer()
    rendered_q4 = format_non_thinking_prompt(q4_tok, "Will conflict occur?\nAnswer YES or NO:")
    assert q4_tok.last_kwargs["reasoning_effort"] == "off"
    assert q4_tok.last_kwargs["preserve_thinking"] is False
    assert "<think>" not in rendered_q4
    assert rendered_q4.endswith("<|im_start|>assistant\n")

    class _MockQwen3JinjaTokenizer:
        def __init__(self) -> None:
            self.seen_enable_thinking: bool | None = None

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            self.seen_enable_thinking = enable_thinking
            user_txt = messages[-1]["content"]
            if enable_thinking:
                return f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            return (
                f"<|im_start|>user\n{user_txt}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )

    q3_tok = _MockQwen3JinjaTokenizer()
    rendered_q3 = format_non_thinking_prompt(q3_tok, "Answer YES or NO:")
    assert q3_tok.seen_enable_thinking is False
    assert not rendered_q3.rstrip().endswith("<think>")

    # 5. 96 GB RTX PRO 6000 max_memory protection & 4-bit -> bf16 LoRA fallback on sm_120
    mem_96 = build_max_memory_map(96.0)
    assert mem_96 == {0: "81GiB", "cpu": "140GiB"}
    for skip_mod in (
        "visual",
        "mtp",
        "lm_head",
        "gate",
        "shared_expert_gate",
        "indexer",
        "attn_hyper_connection",
        "mlp_hyper_connection",
    ):
        assert skip_mod in LLM_INT8_SKIP_MODULES

    load_calls: list[dict[str, Any]] = []

    def _fake_config_loader(model_id: str, **kwargs: Any) -> Any:
        assert kwargs.get("trust_remote_code") is True
        return SimpleNamespace(
            model_type="qwen4_moe",
            architectures=["Qwen4MoeForConditionalGeneration"],
            _commit_hash="c93e56b88723",
            use_cache=True,
        )

    def _fake_model_loader(
        loader_kind: str,
        model_id: str,
        **kwargs: Any,
    ) -> nn.Module:
        load_calls.append({"loader_kind": loader_kind, "model_id": model_id, **kwargs})
        if kwargs.get("quantization_config") is not None:
            raise RuntimeError("CUDA error: no kernel image is available for execution on sm_120")
        m = _MockQwen4MoeForConditionalGeneration()
        m.config = SimpleNamespace(_commit_hash="c93e56b88723", use_cache=True, text_config=None)
        return m

    def _fake_peft_attach(
        model: nn.Module,
        target_modules: list[str],
        *,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        is_quantized: bool,
    ) -> nn.Module:
        assert target_modules == expected_targets
        assert (lora_r, lora_alpha, lora_dropout) == (16, 32, 0.05)
        assert is_quantized is False
        return model

    loaded_res = load_quantized_or_bf16_lora_model(
        "Qwen/Qwen4-35B-A3B",
        vram_gb=96.0,
        allow_weight_download=True,
        require_cuda=False,
        _config_loader=_fake_config_loader,
        _model_loader=_fake_model_loader,
        _peft_attacher=_fake_peft_attach,
    )
    assert len(load_calls) == 2
    assert load_calls[0]["loader_kind"] == "image_text_to_text"
    assert load_calls[0]["trust_remote_code"] is True
    assert isinstance(load_calls[0]["device_map"], dict)
    assert load_calls[0]["device_map"]["model.visual"] == "cpu"
    assert load_calls[0]["device_map"]["mtp"] == "cpu"
    assert load_calls[0]["max_memory"] == {0: "81GiB", "cpu": "140GiB"}
    assert load_calls[0]["quantization_config"] is not None
    assert load_calls[1]["quantization_config"] is None
    assert isinstance(load_calls[1]["device_map"], dict)
    assert load_calls[1]["max_memory"] == {0: "81GiB", "cpu": "140GiB"}
    assert loaded_res["precision_mode"] == "bf16_lora_fallback"
    assert loaded_res["revision"] == "c93e56b88723"
    assert loaded_res["lora_target_count"] == len(expected_targets)

    # On a 24 GB GPU (< 76 GB), a 4-bit failure must raise RuntimeError rather than OOM in bf16
    with pytest.raises(RuntimeError, match="sm_120"):
        load_quantized_or_bf16_lora_model(
            "Qwen/Qwen3-14B",
            vram_gb=24.0,
            allow_weight_download=True,
            require_cuda=False,
            _config_loader=_fake_config_loader,
            _model_loader=_fake_model_loader,
            _peft_attacher=_fake_peft_attach,
        )

    logits = torch.tensor([[0.5, 3.0, -1.0], [1.0, -0.5, 2.5]], dtype=torch.float32)
    z_odds = compute_yes_no_log_odds(logits, yes_token_id=1, no_token_id=2)
    np.testing.assert_allclose(z_odds.numpy(), np.array([4.0, -3.0]), atol=1e-6)

    with pytest.raises(RuntimeError, match="allow-weight-download"):
        require_cuda_and_download_flag(allow_weight_download=False, component="qwen4_35b_a3b")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            require_cuda_and_download_flag(allow_weight_download=True, component="qwen4_35b_a3b")


def test_val_oof_meta_fusion_sklearn_compat_and_p2_gpu_contract(
    tmp_path: Path,
    block_network: None,
) -> None:
    """Verify sklearn 1.5-1.10+ LogisticRegression compat, 4-block Val OOF fusion & P2-GPU arm."""
    from airspace_grid.analysis.dl.fusion import (
        _make_l2_logistic_regression,
        apply_temperature_scaling,
        evaluate_gpu_ablation_and_table2,
        fit_temperature_scaler,
        fit_val_oof_meta_fusion,
    )

    # 1. Test both current sklearn (alpha=...) and legacy sklearn 1.5-1.8 (C=... only) signatures
    rng = np.random.default_rng(42)
    x_toy = rng.normal(size=(80, 3))
    y_toy = (x_toy[:, 0] - 0.5 * x_toy[:, 1] > 0.2).astype(int)
    clf_native = _make_l2_logistic_regression(l2_alpha=2.0, seed=42)
    clf_native.fit(x_toy, y_toy)
    assert clf_native.predict_proba(x_toy).shape == (80, 2)

    class _LegacySklearn18Logistic:
        def __init__(
            self,
            *,
            C: float = 1.0,
            max_iter: int = 100,
            random_state: int | None = None,
            solver: str = "lbfgs",
        ) -> None:
            self.C = C
            self.max_iter = max_iter
            self.random_state = random_state
            self.solver = solver

    assert "alpha" not in inspect.signature(_LegacySklearn18Logistic).parameters
    legacy_inst = _make_l2_logistic_regression(
        l2_alpha=4.0, seed=42, _cls=_LegacySklearn18Logistic
    )
    assert legacy_inst.C == pytest.approx(0.25)

    # 2. Temperature scaling check
    z_lat = rng.normal(-2.2, 1.0, size=600)
    y_lat = rng.binomial(1, 1.0 / (1.0 + np.exp(-z_lat)))
    t_hat = fit_temperature_scaler(z_lat * 2.8, y_lat)
    assert t_hat > 1.4
    p_scaled = apply_temperature_scaling(z_lat * 2.8, t_hat)
    assert np.all((p_scaled > 0.0) & (p_scaled < 1.0))

    # 3. 4-block chronological Val OOF fusion on multi-day slices + management P2-GPU discovery
    lgbm_val_full = pd.read_parquet(
        PROJECT_ROOT / "outputs" / "predictions" / "lgbm_val_predictions.parquet"
    )
    lgbm_test_full = pd.read_parquet(
        PROJECT_ROOT / "outputs" / "predictions" / "lgbm_test_predictions.parquet"
    )
    assert len(lgbm_val_full) == 321_640
    assert len(lgbm_test_full) == 321_640

    # Take 8 Val days (>= 4 chronological blocks) and 6 Test days for fast offline OOF test
    val_days_sub = sorted(lgbm_val_full["date"].unique().tolist())[:8]
    test_days_sub = sorted(lgbm_test_full["date"].unique().tolist())[:6]
    val_base = lgbm_val_full.loc[lgbm_val_full["date"].isin(val_days_sub)].copy().reset_index(
        drop=True
    )
    test_base = lgbm_test_full.loc[lgbm_test_full["date"].isin(test_days_sub)].copy().reset_index(
        drop=True
    )

    def _synth_gpu_components(base_df: pd.DataFrame, seed_i: int) -> dict[str, pd.DataFrame]:
        r = np.random.default_rng(seed_i)
        n = len(base_df)
        keys = base_df[["cell_id", "date", "window_idx"]].copy()
        yf = base_df["y_flow"].to_numpy(dtype=np.float64)
        yh = base_df["y_hazard"].to_numpy(dtype=np.float64)
        base_f = base_df["y_flow_hat_lgbm"].to_numpy(dtype=np.float64)
        base_logit = np.log(
            np.clip(base_df["p_hazard_lgbm_cal"].to_numpy(), 1e-6, 1.0 - 1e-6)
            / (1.0 - np.clip(base_df["p_hazard_lgbm_cal"].to_numpy(), 1e-6, 1.0 - 1e-6))
        )

        st1 = keys.copy()
        st1["y_flow_hat"] = np.maximum(0.85 * base_f + 0.15 * yf + 0.01, 1e-4)
        st1["q10_flow"] = st1["y_flow_hat"] * 0.4
        st1["q50_flow"] = st1["y_flow_hat"] * 0.9
        st1["q90_flow"] = st1["y_flow_hat"] * 1.8 + 0.1
        st1["hazard_logit"] = base_logit + 0.3 * (yh - 0.01) + r.normal(0.0, 0.2, n)

        st10 = keys.copy()
        st10["y_flow_hat"] = np.maximum(0.80 * base_f + 0.20 * yf + 0.008, 1e-4)
        st10["q10_flow"] = np.maximum(0.0, st10["y_flow_hat"] * 0.3)
        st10["q50_flow"] = st10["y_flow_hat"] * 0.95
        st10["q90_flow"] = st10["y_flow_hat"] * 2.1 + 0.15
        st10["hazard_logit"] = base_logit + 0.55 * (yh - 0.01) + r.normal(0.0, 0.18, n)

        ch2 = keys.copy()
        ch2["y_flow_hat"] = np.maximum(0.9 * base_f + 0.015, 1e-4)
        ch2["q10_flow"] = np.zeros(n, dtype=np.float64)
        ch2["q50_flow"] = ch2["y_flow_hat"] * 0.8
        ch2["q90_flow"] = ch2["y_flow_hat"] * 2.0 + 0.1

        act_idx = np.flatnonzero(base_df["has_active_neighborhood"].to_numpy())[:400]
        llm_sub = keys.iloc[act_idx].copy().reset_index(drop=True)
        yh_act = yh[act_idx]
        llm_sub["llm_zs_logit"] = -2.5 + 0.8 * yh_act + r.normal(0.0, 0.3, len(act_idx))
        llm_sub["llm_qlora_logit"] = -2.5 + 1.4 * yh_act + r.normal(0.0, 0.25, len(act_idx))
        return {"stgat_1m": st1, "stgat_10m": st10, "chronos_2": ch2, "llm": llm_sub}

    val_comp = _synth_gpu_components(val_base, 11)
    test_comp = _synth_gpu_components(test_base, 22)

    fusion_res = fit_val_oof_meta_fusion(
        val_lgbm_df=val_base,
        test_lgbm_df=test_base,
        stgat_1m_val_df=val_comp["stgat_1m"],
        stgat_1m_test_df=test_comp["stgat_1m"],
        stgat_10m_val_df=val_comp["stgat_10m"],
        stgat_10m_test_df=test_comp["stgat_10m"],
        chronos2_val_df=val_comp["chronos_2"],
        chronos2_test_df=test_comp["chronos_2"],
        llm_val_scores_df=val_comp["llm"],
        llm_test_scores_df=test_comp["llm"],
        n_blocks=4,
        seed=42,
    )
    fused_val = fusion_res["gpu_fused_val_df"]
    fused_test = fusion_res["gpu_fused_test_df"]
    assert len(fused_val) == len(val_base)
    assert len(fused_test) == len(test_base)

    required_cols = {
        "cell_id",
        "date",
        "day_idx",
        "window_idx",
        "iz",
        "has_active_neighborhood",
        "y_flow",
        "y_hazard",
        "p_hazard_fused_cal",
        "y_flow_hat_fused",
        "y_flow_hat_stgat_1m",
        "y_flow_hat_stgat_10m",
        "q10_flow_stgat_10m",
        "q50_flow_stgat_10m",
        "q90_flow_stgat_10m",
        "p_hazard_stgat_10m_cal",
        "y_flow_hat_chronos2",
        "p_hazard_llm_zs_cal",
        "p_hazard_llm_qlora_cal",
    }
    assert required_cols.issubset(set(fused_val.columns))
    assert required_cols.issubset(set(fused_test.columns))
    assert fused_test["p_hazard_fused_cal"].between(0.0, 1.0).all()
    assert (fused_test["y_flow_hat_fused"] > 0.0).all()

    # Verify Task 5 management.py discover_prediction_arms无缝 recognizes P2-GPU
    pdir = tmp_path / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    val_base.to_parquet(pdir / "lgbm_val_predictions.parquet", index=False)
    test_base.to_parquet(pdir / "lgbm_test_predictions.parquet", index=False)
    fused_val.to_parquet(pdir / "gpu_fused_val_predictions.parquet", index=False)
    fused_test.to_parquet(pdir / "gpu_fused_test_predictions.parquet", index=False)

    arms = discover_prediction_arms(pdir)
    assert "P2-LGBM" in arms and "P2-GPU" in arms
    p_col, f_col = _resolve_prediction_columns(arms["P2-GPU"]["test"])
    assert (p_col, f_col) == ("p_hazard_fused_cal", "y_flow_hat_fused")

    ablation = evaluate_gpu_ablation_and_table2(
        lgbm_test_df=test_base,
        gpu_fused_test_df=fused_test,
        llm_model_id="Qwen/Qwen3.8-27B",
        n_boot=100,
        seed=42,
    )
    table2_df = ablation["table2_df"]
    assert len(table2_df) >= 7
    assert {"poisson_deviance_full", "pr_auc_active", "ece_full", "dm_flow_p_holm"}.issubset(
        set(table2_df.columns)
    )
    assert r"\begin{tabular}" in ablation["latex_table"]
    assert "Qwen3.8-27B" in ablation["markdown_table"]


def test_gpu_cli_safety_gate_resume_hydration_colab_ssh_scripts_and_notebook(
    tmp_path: Path,
) -> None:
    """Verify 05 CLI safety gate, --resume hydration, bash -n scripts, notebook JSON & spec docs."""
    cli_path = PROJECT_ROOT / "scripts" / "05_dl_and_llm_gpu.py"
    sh_colab = PROJECT_ROOT / "scripts" / "start_colab_ssh_runtime.sh"
    sh_remote = PROJECT_ROOT / "scripts" / "run_remote_gpu.sh"
    nb_path = PROJECT_ROOT / "notebooks" / "dl_llm_rtx_pro6000_colab_ssh.ipynb"
    guide_path = PROJECT_ROOT / "REMOTE_GPU_SSH_GUIDE.md"

    for fp in (cli_path, sh_colab, sh_remote, nb_path, guide_path):
        assert fp.is_file(), f"Missing Task 6 deliverable: {fp}"

    # 1. --help must succeed on CPU; missing --allow-weight-download must exit non-zero
    hp = subprocess.run(
        [sys.executable, str(cli_path), "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert hp.returncode == 0, hp.stderr
    assert "--allow-weight-download" in hp.stdout
    assert "--resume" in hp.stdout

    blocked = subprocess.run(
        [sys.executable, str(cli_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert blocked.returncode != 0
    assert "allow-weight-download" in (blocked.stdout + blocked.stderr)

    # 2. Verify --resume / subset --routes state hydration preserves previously saved stage outputs
    spec = importlib.util.spec_from_file_location("plan7_gpu_cli_mod", cli_path)
    assert spec is not None and spec.loader is not None
    gpu_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_cli)

    out_tmp = tmp_path / "outputs"
    (out_tmp / "predictions").mkdir(parents=True)
    (out_tmp / "metrics").mkdir(parents=True)
    dummy_df = pd.DataFrame(
        {
            "cell_id": ["C_x00_y00_z0"],
            "date": ["2021-04-04"],
            "window_idx": [0],
            "y_flow_hat": [0.2],
            "q10_flow": [0.0],
            "q50_flow": [0.1],
            "q90_flow": [0.6],
            "hazard_logit": [-3.0],
            "p_hazard_cal": [0.04],
        }
    )
    dummy_df.to_parquet(out_tmp / "predictions" / "stgat_10m_val_predictions.parquet", index=False)
    dummy_df.to_parquet(out_tmp / "predictions" / "stgat_10m_test_predictions.parquet", index=False)
    (out_tmp / "metrics" / "stgat_10m_metrics.json").write_text(
        json.dumps({"param_count": 10_500_000, "test_nominal_80_coverage_full": 0.84}),
        encoding="utf-8",
    )
    (out_tmp / "metrics" / "gpu_run_metadata.json").write_text(
        json.dumps({"gpu_name": "NVIDIA RTX PRO 6000", "llm_model_id": "Qwen/Qwen3.8-27B"}),
        encoding="utf-8",
    )

    state = gpu_cli.hydrate_saved_gpu_state(outputs_root=out_tmp, run_set={"llm"})
    assert "stgat_10m" in state["stage_predictions"]
    assert state["metadata"]["gpu_name"] == "NVIDIA RTX PRO 6000"

    # 3. Validate shell scripts with bash -n and verify Blackwell/Qwen3.8/Colab-SSH requirements
    bash_chk = subprocess.run(
        ["bash", "-n", str(sh_colab), str(sh_remote)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert bash_chk.returncode == 0, f"bash -n failed: {bash_chk.stderr}"

    colab_txt = sh_colab.read_text(encoding="utf-8")
    remote_txt = sh_remote.read_text(encoding="utf-8")
    for tok in (
        "cu128",
        "tiktoken",
        "qwen3_5",
        "git+https://github.com/huggingface/transformers.git",
        "bitsandbytes",
        "chronos-forecasting",
        "jupyter_http_over_ws",
        "https://colab.research.google.com",
        "8888",
    ):
        assert tok in colab_txt, f"Missing {tok!r} in start_colab_ssh_runtime.sh"
    for tok in (
        "cu128",
        "tiktoken",
        "qwen3_5",
        "05_dl_and_llm_gpu.py",
        "--allow-weight-download",
        "--resume",
        "tmux",
        "plan7_rtx_pro6000_outputs.tar.gz",
    ):
        assert tok in remote_txt, f"Missing {tok!r} in run_remote_gpu.sh"

    # 4. Validate Colab-SSH notebook JSON structure & zero hard google.colab dependency
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_src = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "from google.colab import" not in code_src
    assert "import google.colab" not in code_src
    for tok in (
        "05_dl_and_llm_gpu.py",
        "--allow-weight-download",
        "--resume",
        "Qwen/Qwen3.8-27B",
        "Mode A",
        "Mode B",
    ):
        assert tok in all_src, f"Missing {tok!r} in dl_llm_rtx_pro6000_colab_ssh.ipynb"

    # 5. Validate REMOTE_GPU_SSH_GUIDE.md & spec docs updated to Qwen/Qwen3.8-27B & 240 gold set
    guide_txt = guide_path.read_text(encoding="utf-8")
    for tok in (
        "Qwen/Qwen3.8-27B",
        "start_colab_ssh_runtime.sh",
        "run_remote_gpu.sh",
        "plan7_rtx_pro6000_outputs.tar.gz",
        "8888:127.0.0.1:8888",
    ):
        assert tok in guide_txt

    ws_spec = (
        PROJECT_ROOT / "docs" / "superpowers" / "specs" / "2026-12-10-plan7-airspace-grid-design.md"
    )
    master_spec = PROJECT_ROOT.parent / "plans" / "plan_7_low_altitude_airspace_grid_llm.md"
    for sp_doc in (ws_spec, master_spec):
        txt = sp_doc.read_text(encoding="utf-8")
        assert "Qwen/Qwen3.8-27B" in txt
        assert "Qwen3-32B" not in txt
        assert "240" in txt
    ws_txt = ws_spec.read_text(encoding="utf-8")
    for rel_target in (
        "../../../../plans/00_project_requirements.md",
        "../../../../plans/00_review_report.md",
    ):
        assert rel_target in ws_txt
        assert (ws_spec.parent / rel_target).resolve().is_file()

    # 6. Verify .gitignore ignores tar.gz GPU export bundle while tracking scripts/notebook/guide
    repo_root = PROJECT_ROOT.parent
    ign_tar = subprocess.run(
        [
            "git",
            "check-ignore",
            "-q",
            "--no-index",
            "plan_7_airspace_grid/plan7_rtx_pro6000_outputs.tar.gz",
        ],
        cwd=repo_root,
        check=False,
        timeout=10,
    )
    assert ign_tar.returncode == 0
    for tracked_rel in (
        "plan_7_airspace_grid/notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb",
        "plan_7_airspace_grid/REMOTE_GPU_SSH_GUIDE.md",
        "plan_7_airspace_grid/scripts/05_dl_and_llm_gpu.py",
    ):
        chk = subprocess.run(
            ["git", "check-ignore", "-v", "--no-index", tracked_rel],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert chk.returncode == 1, f"Deliverable unexpectedly gitignored: {tracked_rel}"


def test_peft_attacher_preserves_bf16_experts_and_ple_without_fp32_upcast(
    monkeypatch: pytest.MonkeyPatch,
    block_network: None,
) -> None:
    """Critical 1: PEFT attacher must never upcast bf16 3D MoE experts or PLE table to float32."""
    from airspace_grid.analysis.dl.qlora_llm import (
        _default_peft_attacher,
        select_qwen4_text_lora_targets,
    )

    class _Bf16Qwen4Mini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer0 = nn.Module()
            layer0.self_attn = nn.ModuleDict(
                {"q_proj": nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)}
            )
            mlp = nn.Module()
            mlp.experts = nn.Module()
            mlp.experts.gate_up_proj = nn.Parameter(torch.randn(4, 8, 16, dtype=torch.bfloat16))
            mlp.experts.down_proj = nn.Parameter(torch.randn(4, 8, 8, dtype=torch.bfloat16))
            mlp.shared_expert = nn.ModuleDict(
                {"gate_proj": nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)}
            )
            layer0.mlp = mlp

            layer2 = nn.Module()
            layer2.ple_ngram_embed = nn.Embedding(32, 8, dtype=torch.bfloat16)
            layer2.self_attn = nn.ModuleDict(
                {"q_proj": nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)}
            )

            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([layer0, nn.Module(), layer2])
            self.enable_grads_called = False
            self.grad_ckpt_kwargs: dict[str, Any] | None = None

        def enable_input_require_grads(self) -> None:
            self.enable_grads_called = True

        def gradient_checkpointing_enable(
            self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
        ) -> None:
            self.grad_ckpt_kwargs = gradient_checkpointing_kwargs

    def _poison_prepare_model_for_kbit_training(model: nn.Module, **kwargs: Any) -> nn.Module:
        for param in model.parameters():
            if param.dtype in (torch.float16, torch.bfloat16):
                param.data = param.data.to(torch.float32)
        return model

    class _FakeLoraConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    def _fake_get_peft_model(model: nn.Module, lora_cfg: _FakeLoraConfig) -> nn.Module:
        # Attach a trainable LoRA adapter parameter without altering base parameter dtypes
        model.register_parameter(
            "lora_A_adapter",
            nn.Parameter(torch.randn(2, 8, dtype=torch.float32), requires_grad=True),
        )
        return model

    fake_peft = SimpleNamespace(
        LoraConfig=_FakeLoraConfig,
        get_peft_model=_fake_get_peft_model,
        prepare_model_for_kbit_training=_poison_prepare_model_for_kbit_training,
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    mini = _Bf16Qwen4Mini()
    targets = select_qwen4_text_lora_targets(mini)
    wrapped = _default_peft_attacher(
        mini,
        targets,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        is_quantized=True,
    )

    experts_mod = wrapped.model.language_model.layers[0].mlp.experts
    ple_mod = wrapped.model.language_model.layers[2].ple_ngram_embed
    assert experts_mod.gate_up_proj.dtype == torch.bfloat16
    assert experts_mod.down_proj.dtype == torch.bfloat16
    assert ple_mod.weight.dtype == torch.bfloat16
    assert not experts_mod.gate_up_proj.requires_grad
    assert not ple_mod.weight.requires_grad
    assert wrapped.lora_A_adapter.requires_grad
    assert mini.enable_grads_called is True
    assert mini.grad_ckpt_kwargs == {"use_reentrant": False}


def test_remote_shell_scripts_split_transformers_from_pypi_transaction() -> None:
    """Critical 2: PyPI pip install must not bundle transformers>=5.8.0 or swallow failures."""
    for rel_script in ("scripts/start_colab_ssh_runtime.sh", "scripts/run_remote_gpu.sh"):
        txt = (PROJECT_ROOT / rel_script).read_text(encoding="utf-8")
        # Normalize backslash line continuations into single logical commands
        logical_lines = [
            ln.strip() for ln in txt.replace("\\\n", " ").splitlines() if ln.strip()
        ]
        tiktoken_pip_lines = [
            ln for ln in logical_lines if "pip install" in ln and "tiktoken" in ln
        ]
        assert len(tiktoken_pip_lines) == 1, f"Expected 1 tiktoken pip cmd in {rel_script}"
        main_pip = tiktoken_pip_lines[0]
        assert "transformers" not in main_pip, (
            f"transformers must be split out of main PyPI transaction in {rel_script}"
        )
        assert "|| true" not in main_pip, (
            f"Main PyPI pip install must not hide errors behind '|| true' in {rel_script}"
        )
        for pkg in ("peft", "bitsandbytes>=0.45.5", "accelerate", "chronos-forecasting"):
            assert pkg in main_pip

        git_tf_lines = [
            ln
            for ln in logical_lines
            if "pip install" in ln and "git+https://github.com/huggingface/transformers.git" in ln
        ]
        assert len(git_tf_lines) == 1
        assert "|| true" not in git_tf_lines[0]


def test_qwen4_priority_device_map_binary_gib_and_paged_adamw_cpu_guard(
    monkeypatch: pytest.MonkeyPatch,
    block_network: None,
) -> None:
    """Important 1: Offload visual/mtp/ple to CPU, keep 40 layers on GPU 0, guard PagedAdamW8bit."""
    from airspace_grid.analysis.dl.qlora_llm import (
        _select_lora_optimizer,
        build_qwen4_priority_device_map,
        cuda_total_memory_gib,
    )

    # 1. Binary GiB calculation (96 GiB = 96 * 1024**3 bytes -> 96.0, not 103.08 decimal GB)
    assert cuda_total_memory_gib(96 * (1024**3)) == pytest.approx(96.0)

    # 2. Priority device_map for 40-layer Qwen4MoeForConditionalGeneration with layer-2 PLE table
    weight_keys = [
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.merger.fc1.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
    ]
    for layer_idx in range(40):
        weight_keys.append(
            f"model.language_model.layers.{layer_idx}.input_layernorm.weight"
        )
        if layer_idx % 4 == 3:
            weight_keys.append(
                f"model.language_model.layers.{layer_idx}.self_attn.q_proj.weight"
            )
        else:
            weight_keys.append(
                f"model.language_model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight"
            )
        weight_keys.append(
            f"model.language_model.layers.{layer_idx}.mlp.shared_expert.gate_proj.weight"
        )
        weight_keys.append(
            f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        )
    # Layer 2 hosts the 41 GB sparse 20B PLE n-gram embedding table
    weight_keys.append("model.language_model.layers.2.ple_ngram_embed.weight")

    hf_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=SimpleNamespace(num_hidden_layers=40),
    )
    dmap = build_qwen4_priority_device_map(hf_cfg, vram_gb=96.0, weight_keys=weight_keys)
    assert isinstance(dmap, dict)
    assert dmap["model.visual"] == "cpu"
    assert dmap["mtp"] == "cpu"
    assert dmap["model.language_model.layers.2.ple_ngram_embed"] == "cpu"
    assert dmap["model.language_model.embed_tokens"] == 0
    assert dmap["model.language_model.norm"] == 0
    assert dmap["lm_head"] == 0

    # Every non-PLE decoder layer 0..39 (and layer 2's active attention/MoE children) MUST be on 0
    for layer_idx in range(40):
        if layer_idx == 2:
            assert dmap["model.language_model.layers.2.linear_attn"] == 0
            assert dmap["model.language_model.layers.2.mlp"] == 0
            assert dmap["model.language_model.layers.2.input_layernorm"] == 0
            assert "model.language_model.layers.2" not in dmap  # no overlapping parent prefix!
        else:
            assert dmap[f"model.language_model.layers.{layer_idx}"] == 0

    # Verify every single weight key resolves to exactly one prefix in dmap
    for wk in weight_keys:
        matches = [
            pfx for pfx in dmap if wk == pfx or wk.startswith(f"{pfx}.")
        ]
        assert len(matches) == 1, f"Weight key {wk!r} matched {matches} in device_map!"

    # 3. PagedAdamW8bit guard when any trainable parameter lives on CPU
    paged_called = False

    class _FakePagedAdamW8bit(torch.optim.AdamW):
        def __init__(self, params: Any, **kwargs: Any) -> None:
            nonlocal paged_called
            paged_called = True
            super().__init__(params, **kwargs)

    fake_bnb = SimpleNamespace(optim=SimpleNamespace(PagedAdamW8bit=_FakePagedAdamW8bit))
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)

    cpu_param = nn.Parameter(torch.randn(4, 4, device="cpu"), requires_grad=True)
    opt = _select_lora_optimizer([cpu_param], lr=1e-4)
    assert isinstance(opt, torch.optim.AdamW)
    assert not isinstance(opt, _FakePagedAdamW8bit)
    assert paged_called is False


def test_faa_causal_json_sft_loss_masks_prompt_and_backpropagates(
    block_network: None,
) -> None:
    """Important 2: Causal JSON SFT masks prompt/pad tokens to -100 and backpropagates cleanly."""
    from airspace_grid.analysis.dl.datasets import parse_faa_llm_json_output
    from airspace_grid.analysis.dl.qlora_llm import (
        build_causal_json_sft_batch,
        compute_causal_sft_loss,
        format_faa_target_json,
    )

    gold_row = {
        "uas_altitude_ft": 1500.0,
        "exceeds_400ft": 1,
        "is_approach_departure": 0,
        "is_close_or_evasive": 0,
        "gold_uas_altitude_ft": 1800.0,
        "gold_exceeds_400ft": 1,
        "gold_is_approach_departure": 1,
        "gold_is_close_or_evasive": 1,
    }
    json_gold = format_faa_target_json(gold_row, prefer_gold=True)
    assert parse_faa_llm_json_output(json_gold) == {
        "uas_altitude_ft": 1800.0,
        "exceeds_400ft": 1,
        "is_approach_departure": 1,
        "is_close_or_evasive": 1,
    }
    json_unk = format_faa_target_json(
        {
            "uas_altitude_ft": float("nan"),
            "altitude_known": False,
            "exceeds_400ft": 0,
            "is_approach_departure": 1,
            "is_close_or_evasive": 0,
        },
        prefer_gold=False,
    )
    assert parse_faa_llm_json_output(json_unk)["uas_altitude_ft"] is None

    class _CharByteTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        eos_token = "<eos>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [min(255, max(3, ord(ch))) for ch in text]

    tok = _CharByteTokenizer()
    prompts = [
        "Extract JSON:\nNarrative: short\nJSON:",
        "Extract JSON:\nNarrative: a longer text\nJSON:",
    ]
    targets = [json_gold, json_unk]
    batch = build_causal_json_sft_batch(
        tok,
        prompts,
        targets,
        max_seq_len=320,
        device=torch.device("cpu"),
    )
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    # Left-padded prompt tokens & pad tokens must all be masked to -100
    pad_positions = batch["attention_mask"] == 0
    assert (batch["labels"][pad_positions] == -100).all()
    for row_i, p_txt in enumerate(prompts):
        p_len = len(tok.encode(p_txt))
        non_pad_idx = torch.nonzero(batch["attention_mask"][row_i] == 1, as_tuple=False).squeeze(-1)
        prompt_pos = non_pad_idx[:p_len]
        comp_pos = non_pad_idx[p_len:]
        assert (batch["labels"][row_i, prompt_pos] == -100).all()
        assert (batch["labels"][row_i, comp_pos] >= 0).all()

    class _TinyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(260, 16)
            self.head = nn.Linear(16, 260)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    lm = _TinyCausalLM()
    sft_loss = compute_causal_sft_loss(lm, batch)
    assert torch.isfinite(sft_loss) and float(sft_loss.item()) > 0.0
    sft_loss.backward()
    grad_total = sum(
        float(p.grad.abs().sum().item()) for p in lm.parameters() if p.grad is not None
    )
    assert grad_total > 0.0


def test_cli_05_routes_fusion_resume_preserves_deberta_and_llm_faa_gold_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block_network: None,
) -> None:
    """Important 3: --routes fusion --resume must preserve saved deberta & llm FAA gold tables."""
    cli_path = PROJECT_ROOT / "scripts" / "05_dl_and_llm_gpu.py"
    spec = importlib.util.spec_from_file_location("plan7_gpu_cli_fusion_test", cli_path)
    assert spec is not None and spec.loader is not None
    gpu_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_cli)

    tmp_proj = tmp_path / "plan7_tmp_proj"
    (tmp_proj / "data").mkdir(parents=True)
    (tmp_proj / "data" / "frozen").symlink_to(PROJECT_ROOT / "data" / "frozen")
    preds_dir = tmp_proj / "outputs" / "predictions"
    metrics_dir = tmp_proj / "outputs" / "metrics"
    tables_dir = tmp_proj / "outputs" / "tables"
    for d in (preds_dir, metrics_dir, tables_dir):
        d.mkdir(parents=True)

    cpu_faa = pd.read_csv(PROJECT_ROOT / "outputs" / "tables" / "faa_nlp_benchmark_cpu.csv")
    cpu_faa.to_csv(tables_dir / "faa_nlp_benchmark_cpu.csv", index=False)

    deb_tbl = cpu_faa.copy()
    deb_tbl["model"] = "deberta_v3_base"
    deb_tbl.to_csv(preds_dir / "deberta_gold240_table.csv", index=False)

    llm_zs = cpu_faa.copy()
    llm_zs["model"] = "qwen3_8_27b_zero_shot"
    llm_ql = cpu_faa.copy()
    llm_ql["model"] = "qwen3_8_27b_qlora"
    pd.concat([llm_zs, llm_ql], ignore_index=True).to_csv(
        preds_dir / "llm_gold240_table.csv", index=False
    )

    # Use 4 Val days and 4 Test days for fast end-to-end main() execution
    val_src = pd.read_parquet(
        PROJECT_ROOT / "outputs" / "predictions" / "lgbm_val_predictions.parquet"
    )
    test_src = pd.read_parquet(
        PROJECT_ROOT / "outputs" / "predictions" / "lgbm_test_predictions.parquet"
    )
    v_days = sorted(val_src["date"].unique().tolist())[:4]
    t_days = sorted(test_src["date"].unique().tolist())[:4]
    val_src.loc[val_src["date"].isin(v_days)].to_parquet(
        preds_dir / "lgbm_val_predictions.parquet", index=False
    )
    test_src.loc[test_src["date"].isin(t_days)].to_parquet(
        preds_dir / "lgbm_test_predictions.parquet", index=False
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA RTX PRO 6000")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(total_memory=96 * (1024**3), major=12, minor=0),
    )

    rc = gpu_cli.main(
        [
            "--allow-weight-download",
            "--routes",
            "fusion",
            "--resume",
            "--project-root",
            str(tmp_proj),
            "--n-boot",
            "20",
        ]
    )
    assert rc == 0

    gpu_faa_out = pd.read_csv(tables_dir / "faa_nlp_benchmark_gpu.csv")
    assert set(gpu_faa_out["model"].unique().tolist()) == {
        "deterministic_regex_parser",
        "deberta_v3_base",
        "qwen3_8_27b_zero_shot",
        "qwen3_8_27b_qlora",
    }
    assert len(gpu_faa_out) == 16

    meta_out = json.loads((metrics_dir / "gpu_run_metadata.json").read_text(encoding="utf-8"))
    assert meta_out["gpu_vram_gb"] == pytest.approx(96.0)


def test_qwen4_sft_completion_slicing_kv_cache_and_bnb_cpu_offload() -> None:
    """Critical #3: bnb CPU offload, sliced SFT logits, KV-cached decode, and fallback probe."""
    from airspace_grid.analysis.dl.qlora_llm import (
        _build_bnb_4bit_config,
        _generate_json_extractions,
        compute_causal_sft_loss,
        load_quantized_or_bf16_lora_model,
    )

    bnb_cfg = _build_bnb_4bit_config()
    assert getattr(bnb_cfg, "llm_int8_enable_fp32_cpu_offload", False) is True
    assert "ple_ngram_embed" in list(getattr(bnb_cfg, "llm_int8_skip_modules", []))

    # 1. compute_causal_sft_loss must pass logits_to_keep (when supported) and match exact CE
    vocab = 32
    torch.manual_seed(0)
    full_logits = torch.randn(2, 10, vocab, requires_grad=True)

    class _SpyCausalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_logits_to_keep: int | None = None
            self.w = nn.Parameter(torch.ones(1))

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            logits_to_keep: int = 0,
        ) -> SimpleNamespace:
            self.seen_logits_to_keep = logits_to_keep
            logits = full_logits * self.w
            if logits_to_keep > 0:
                logits = logits[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=logits)

    labels = torch.full((2, 10), -100, dtype=torch.long)
    labels[0, 7:10] = torch.tensor([3, 5, 7])
    labels[1, 8:10] = torch.tensor([2, 4])
    batch = {
        "input_ids": torch.ones((2, 10), dtype=torch.long),
        "attention_mask": torch.ones((2, 10), dtype=torch.long),
        "labels": labels,
    }
    spy_model = _SpyCausalModel()
    loss_sliced = compute_causal_sft_loss(spy_model, batch)
    assert spy_model.seen_logits_to_keep is not None and 0 < spy_model.seen_logits_to_keep < 10
    ref_loss = torch.nn.functional.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, vocab),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert float(loss_sliced.item()) == pytest.approx(float(ref_loss.item()), rel=1e-5, abs=1e-5)

    # 2. _generate_json_extractions must explicitly enable KV cache even when config.use_cache=False
    class _SpyGenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)
            self.p = nn.Parameter(torch.zeros(1))
            self.generate_kwargs: list[dict[str, Any]] = []

        def generate(self, **kwargs: Any) -> torch.Tensor:
            self.generate_kwargs.append(dict(kwargs))
            in_ids = kwargs["input_ids"]
            return torch.cat([in_ids, torch.full((in_ids.size(0), 2), 1, dtype=torch.long)], dim=1)

    class _BatchEnc(dict):
        def to(self, dev: Any) -> _BatchEnc:
            return self

    class _SpyTok:
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, texts: list[str], **kwargs: Any) -> Any:
            return _BatchEnc(
                {
                    "input_ids": torch.ones((len(texts), 4), dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 4), dtype=torch.long),
                }
            )

        def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
            return [
                '{"exceeds_400ft": 1, "is_approach_departure": 0, "is_close_or_evasive": 0}'
                for _ in range(ids.size(0))
            ]

    gen_model = _SpyGenModel()
    _generate_json_extractions(
        gen_model, _SpyTok(), ["prompt 1"], batch_size=1, max_new_tokens=16
    )
    assert gen_model.generate_kwargs and gen_model.generate_kwargs[0].get("use_cache") is True

    # 3. bf16_lora_fallback branch must also run probe_token_ids forward check
    class _BrokenFallbackModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, **kwargs: Any) -> Any:
            raise RuntimeError("bf16_fallback_probe_failed")

    def _fake_cfg(model_id: str, **kwargs: Any) -> Any:
        return SimpleNamespace(
            model_type="qwen4_moe",
            architectures=["Qwen4MoeForConditionalGeneration"],
            text_config=SimpleNamespace(num_hidden_layers=2),
        )

    calls = {"n": 0}

    def _fake_loader(loader_kind: str, model_id: str, **kwargs: Any) -> nn.Module:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("4bit_kernel_sm120_missing")
        return _BrokenFallbackModel()

    with pytest.raises(RuntimeError, match="bf16_fallback_probe_failed"):
        load_quantized_or_bf16_lora_model(
            "Qwen/Qwen4-35B-A3B",
            vram_gb=96.0,
            allow_weight_download=True,
            require_cuda=False,
            attach_lora=False,
            probe_token_ids=torch.tensor([[1, 2]], dtype=torch.long),
            _config_loader=_fake_cfg,
            _model_loader=_fake_loader,
        )


def test_chronos2_uses_2d_context_with_1d_fallback_and_notebook_has_deberta_deps() -> None:
    """Important #1: Chronos-2 2D (1, T) context with 1D fallback + Notebook DeBERTa deps."""
    from airspace_grid.analysis.dl.chronos_runner import _predict_active_contexts

    class _Strict2DChronos2:
        def predict_quantiles(
            self,
            contexts: list[torch.Tensor],
            *,
            prediction_length: int,
            quantile_levels: list[float],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            for ctx in contexts:
                if ctx.ndim != 2 or ctx.shape[0] != 1:
                    raise ValueError(f"Chronos2 requires 2D (1, T) tensor, got {tuple(ctx.shape)}")
            b = len(contexts)
            return torch.full((b, 1, 3), 0.5), torch.full((b, 1), 0.5)

    class _Strict1DChronosBolt:
        def predict_quantiles(
            self,
            contexts: list[torch.Tensor],
            *,
            prediction_length: int,
            quantile_levels: list[float],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            for ctx in contexts:
                if ctx.ndim != 1:
                    raise ValueError(f"1D pipeline rejects ndim={ctx.ndim}")
            b = len(contexts)
            return torch.full((b, 1, 3), 0.25), torch.full((b, 1), 0.25)

    ctxs = [np.array([1.0, 2.0, 3.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
    q2, m2 = _predict_active_contexts(
        _Strict2DChronos2(), "chronos2", ctxs, batch_size=2, num_samples=8
    )
    assert q2.shape == (2, 3) and m2.shape == (2,)
    q1, m1 = _predict_active_contexts(
        _Strict1DChronosBolt(), "chronos2", ctxs, batch_size=2, num_samples=8
    )
    assert q1.shape == (2, 3) and m1.shape == (2,)

    nb_text = (
        PROJECT_ROOT / "notebooks" / "dl_llm_rtx_pro6000_colab_ssh.ipynb"
    ).read_text(encoding="utf-8")
    assert "sentencepiece" in nb_text and "protobuf" in nb_text


def test_stgat_early_stopping_subtracts_prior_shift() -> None:
    """Important #3: Val early-stopping Brier must subtract log(pos_weight) before sigmoid."""
    from airspace_grid.analysis.dl.st_gat import _compute_val_brier_with_prior_shift

    pos_weight = 25.0
    true_p = np.array([0.002, 0.002, 0.002, 0.5], dtype=np.float64)
    y = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    # Logits trained with pos_weight are shifted upward by +log(pos_weight).
    raw_logits = np.log(true_p / (1.0 - true_p)) + math.log(pos_weight)
    expected_brier = float(np.mean((y - true_p) ** 2))
    actual_brier = _compute_val_brier_with_prior_shift(raw_logits, y, pos_weight=pos_weight)
    assert actual_brier == pytest.approx(expected_brier, rel=1e-6, abs=1e-9)


def test_qwen38_27b_dense_lora_targets_jinja_template_device_map_and_oom_backoff() -> None:
    """Verify Qwen/Qwen3.8-27B dense targets, Jinja template safety, mtp filter, and OOM backoff."""
    from airspace_grid.analysis.dl.qlora_llm import (
        _score_rendered_prompts_log_odds,
        build_qwen4_priority_device_map,
        format_non_thinking_prompt,
        select_qwen4_text_lora_targets,
    )

    # 1. Dense Qwen3_5ForConditionalGeneration hierarchy (no mtp module on instance)
    class _MockQwen38LinearAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1d = nn.Conv1d(8, 8, kernel_size=4)
            self.in_proj_qkv = nn.Linear(8, 24, bias=False)
            self.in_proj_z = nn.Linear(8, 8, bias=False)
            self.in_proj_a = nn.Linear(8, 4, bias=False)
            self.in_proj_b = nn.Linear(8, 4, bias=False)
            self.out_proj = nn.Linear(8, 8, bias=False)

    class _MockQwen38SelfAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.k_proj = nn.Linear(8, 4, bias=False)
            self.v_proj = nn.Linear(8, 4, bias=False)
            self.o_proj = nn.Linear(8, 8, bias=False)
            self.q_norm = nn.LayerNorm(8)
            self.k_norm = nn.LayerNorm(4)

    class _MockQwen38DenseMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)
            self.down_proj = nn.Linear(16, 8, bias=False)

    class _MockQwen38Dense27BForConditionalGeneration(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer0 = nn.Module()
            layer0.linear_attn = _MockQwen38LinearAttn()
            layer0.mlp = _MockQwen38DenseMLP()

            layer3 = nn.Module()
            layer3.self_attn = _MockQwen38SelfAttn()
            layer3.mlp = _MockQwen38DenseMLP()

            lang = nn.Module()
            lang.layers = nn.ModuleList([layer0, nn.Module(), nn.Module(), layer3])

            visual = nn.Module()
            vis_blk = nn.Module()
            vis_blk.attn = nn.ModuleDict({"q_proj": nn.Linear(8, 8, bias=False)})
            visual.blocks = nn.ModuleList([vis_blk])

            self.model = nn.Module()
            self.model.language_model = lang
            self.model.visual = visual
            self.lm_head = nn.Linear(8, 64, bias=False)

    mock_qwen38 = _MockQwen38Dense27BForConditionalGeneration()
    targets = select_qwen4_text_lora_targets(mock_qwen38)
    expected_targets = sorted(
        [
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.0.linear_attn.in_proj_z",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.language_model.layers.0.linear_attn.in_proj_b",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.up_proj",
            "model.language_model.layers.0.mlp.down_proj",
            "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.3.self_attn.k_proj",
            "model.language_model.layers.3.self_attn.v_proj",
            "model.language_model.layers.3.self_attn.o_proj",
            "model.language_model.layers.3.mlp.gate_proj",
            "model.language_model.layers.3.mlp.up_proj",
            "model.language_model.layers.3.mlp.down_proj",
        ]
    )
    assert targets == expected_targets
    assert len(targets) == 15

    # 2. Priority device_map for qwen3_5 filters ignored mtp.* tensors from safetensors index
    qwen38_cfg = SimpleNamespace(
        model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=SimpleNamespace(num_hidden_layers=4),
    )
    qwen38_weight_keys = [
        "model.visual.blocks.0.attn.q_proj.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
    ]
    dmap = build_qwen4_priority_device_map(
        qwen38_cfg, vram_gb=96.0, weight_keys=qwen38_weight_keys
    )
    assert isinstance(dmap, dict)
    assert dmap["model.visual"] == "cpu"
    assert dmap["model.language_model.embed_tokens"] == 0
    assert dmap["model.language_model.layers.0"] == 0
    assert dmap["model.language_model.layers.3"] == 0
    assert dmap["model.language_model.norm"] == 0
    assert dmap["lm_head"] == 0
    assert "mtp" not in dmap
    assert not any(k.startswith("mtp.") for k in dmap)
    for wk in qwen38_weight_keys:
        if wk.startswith("mtp."):
            continue
        matches = [pfx for pfx in dmap if wk == pfx or wk.startswith(f"{pfx}.")]
        assert len(matches) == 1, f"Weight key {wk!r} matched {matches} in device_map!"

    # 3. Jinja chat_template safety: reject reasoning_effort='off', accept enable_thinking=False
    class _MockQwen38JinjaTokenizer:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            **kwargs: Any,
        ) -> str:
            self.calls.append(dict(kwargs))
            if "reasoning_effort" in kwargs and kwargs["reasoning_effort"] not in (
                "xhigh",
                "medium",
                "low",
            ):
                raise RuntimeError(
                    f"Unexpected reasoning effort {kwargs['reasoning_effort']}. "
                    "Supported types are xhigh (default), medium, and low."
                )
            user_txt = messages[-1]["content"]
            if kwargs.get("enable_thinking", True) is False:
                return (
                    f"<|im_start|>user\n{user_txt}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            return f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n"

    q38_tok = _MockQwen38JinjaTokenizer()
    rendered_q38 = format_non_thinking_prompt(q38_tok, "Answer YES or NO:")
    assert q38_tok.calls[0].get("enable_thinking") is False
    assert "reasoning_effort" not in q38_tok.calls[0]
    assert rendered_q38.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # 4. OOM micro-batch halving backoff in _score_rendered_prompts_log_odds
    class _OomBatchTok:
        def __call__(self, texts: list[str], **kwargs: Any) -> Any:
            return SimpleNamespace(
                to=lambda dev: {
                    "input_ids": torch.ones((len(texts), 3), dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 3), dtype=torch.long),
                }
            )

    class _OomAboveTwoModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.seen_batch_sizes: list[int] = []

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            logits_to_keep: int = 1,
        ) -> SimpleNamespace:
            bs = int(input_ids.size(0))
            self.seen_batch_sizes.append(bs)
            if bs > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            logits = torch.zeros((bs, 1, 8), dtype=torch.float32)
            logits[:, 0, 1] = 2.5
            logits[:, 0, 2] = -0.5
            return SimpleNamespace(logits=logits)

    oom_mdl = _OomAboveTwoModel()
    scores = _score_rendered_prompts_log_odds(
        oom_mdl,
        _OomBatchTok(),
        [f"prompt {i}" for i in range(5)],
        yes_id=1,
        no_id=2,
        max_seq_len=32,
        batch_size=8,
    )
    assert scores.shape == (5,)
    np.testing.assert_allclose(scores, np.full(5, 3.0, dtype=np.float32), atol=1e-6)
    assert oom_mdl.seen_batch_sizes == [5, 4, 2, 2, 1]



