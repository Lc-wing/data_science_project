"""Qwen/Qwen3.8-27B (27.8B Dense Gated-DeltaNet) Zero-Shot & QLoRA Engine for FAA & 3D UTM."""

from __future__ import annotations

import gc
import inspect
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from airspace_grid.analysis.dl.datasets import (
    build_faa_conflict_yes_no_prompt,
    build_faa_structured_extraction_prompt,
    build_utm_tactical_briefing_prompt,
    parse_faa_llm_json_output,
)
from airspace_grid.analysis.dl.deberta_faa import evaluate_faa_predictions_on_gold_240
from airspace_grid.config import RANDOM_SEED
from airspace_grid.evaluation import compute_ece

DEFAULT_FLAGSHIP_LLM_MODEL: str = "Qwen/Qwen3.8-27B"
DEFAULT_MID_LLM_MODEL: str = "Qwen/Qwen3-14B"
DEFAULT_SMALL_LLM_MODEL: str = "Qwen/Qwen3-8B"

QWEN4_TEXT_LORA_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)

EXCLUDED_LORA_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "visual",
        "vision",
        "vision_tower",
        "vision_embedder",
        "embed_vision",
        "audio",
        "audio_tower",
        "embed_audio",
        "merger",
        "multi_modal_projector",
        "mtp",
        "experts",
        "indexer",
        "attn_hyper_connection",
        "mlp_hyper_connection",
        "ple_ngram_embed",
        "lm_head",
        "gate",
        "shared_expert_gate",
    }
)

LLM_INT8_SKIP_MODULES: tuple[str, ...] = (
    "visual",
    "mtp",
    "ple_ngram_embed",
    "lm_head",
    "gate",
    "shared_expert_gate",
    "indexer",
    "attn_hyper_connection",
    "mlp_hyper_connection",
)


def cuda_total_memory_gib(total_bytes: int | float) -> float:
    """Convert raw CUDA byte counts (`total_memory` / `max_memory_allocated`) to binary GiB."""
    return float(total_bytes) / float(1024**3)


def select_default_llm_for_vram(vram_gb: float) -> str:
    """Select flagship `Qwen/Qwen3.8-27B` on >=36 GB GPUs (RTX PRO 6000 96 GB / A100 / L40S)."""
    v = float(vram_gb)
    if v >= 36.0:
        return DEFAULT_FLAGSHIP_LLM_MODEL
    if v >= 20.0:
        return DEFAULT_MID_LLM_MODEL
    return DEFAULT_SMALL_LLM_MODEL


def require_cuda_and_download_flag(
    *,
    allow_weight_download: bool,
    component: str,
) -> None:
    """Hard safety gate preventing multi-GB HF weight downloads or CUDA calls on CPU devboxes."""
    if not allow_weight_download:
        raise RuntimeError(
            f"Refusing to download or run GPU weights for {component!r}: "
            "pass --allow-weight-download explicitly on a CUDA GPU runtime."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA GPU required for {component!r}, but torch.cuda.is_available() is False. "
            "Run via scripts/start_colab_ssh_runtime.sh or scripts/run_remote_gpu.sh on the "
            "remote NVIDIA RTX PRO 6000 (96 GB)."
        )


def resolve_hf_model_revision(model_id: str, *objs: Any) -> str:
    """Extract Hugging Face commit SHA from loaded config/model or local HF cache snapshot path."""
    for obj in objs:
        if obj is None:
            continue
        for cand in (obj, getattr(obj, "config", None)):
            if cand is None:
                continue
            sha = getattr(cand, "_commit_hash", None)
            if isinstance(sha, str) and sha.strip() and sha.strip().lower() != "unknown":
                return sha.strip()
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached_cfg, str):
            m = re.search(r"/snapshots/([0-9a-f]{7,40})/", cached_cfg.replace("\\", "/"))
            if m:
                return m.group(1)
    except Exception:
        pass
    return "unknown"


def detect_model_loader_kind(
    model_type: str,
    architectures: Sequence[str],
) -> Literal["image_text_to_text", "causal_lm"]:
    """Dispatch `AutoModelForImageTextToText` for `Qwen4MoeForConditionalGeneration`."""
    mt = str(model_type or "").strip().lower()
    archs = [str(a).strip() for a in (architectures or ())]
    if mt in {
        "qwen4_moe",
        "qwen3_5",
        "qwen2_5_vl",
        "qwen3_vl",
        "gemma3",
        "gemma4",
        "gemma4_unified",
    }:
        return "image_text_to_text"
    if any(
        a.endswith("ForConditionalGeneration") and not a.lower().startswith("t5")
        for a in archs
    ):
        return "image_text_to_text"
    return "causal_lm"


def format_non_thinking_prompt(
    tokenizer: Any,
    user_prompt: str,
    *,
    system_prompt: str | None = None,
) -> str:
    """Format chat prompt with thinking off (`enable_thinking=False` / `reasoning_effort='off'`).

    Prioritizes `enable_thinking=False, preserve_thinking=False` (without passing unsupported
    `reasoning_effort='off'`) for `Qwen/Qwen3.8-27B` / `Qwen3.5` Jinja templates (accepting only
    `xhigh|medium|low` if `reasoning_effort` is checked), while preserving `reasoning_effort='off'`
    first when a tokenizer explicitly exposes `reasoning_effort` without `enable_thinking`.
    """
    if not hasattr(tokenizer, "apply_chat_template"):
        return f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    fn = tokenizer.apply_chat_template
    has_var_kw = False
    param_names: set[str] = set()
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        param_names = set(sig.parameters)
    except (TypeError, ValueError):
        has_var_kw = True

    attempts: list[dict[str, Any]] = []
    if has_var_kw or "enable_thinking" in param_names:
        if has_var_kw or "preserve_thinking" in param_names:
            attempts.append(
                {
                    "tokenize": False,
                    "add_generation_prompt": True,
                    "enable_thinking": False,
                    "preserve_thinking": False,
                }
            )
        attempts.append(
            {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
        )
    if has_var_kw or "reasoning_effort" in param_names:
        re_kw: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "reasoning_effort": "off",
        }
        if has_var_kw or "preserve_thinking" in param_names:
            re_kw["preserve_thinking"] = False
        attempts.append(re_kw)
        if has_var_kw or "enable_thinking" in param_names:
            both_kw = dict(re_kw)
            both_kw["enable_thinking"] = False
            attempts.append(both_kw)
    attempts.append({"tokenize": False, "add_generation_prompt": True})

    best_rendered: str | None = None
    for kw in attempts:
        try:
            rendered = fn(messages, **kw)
        except Exception:
            continue
        if rendered is None:
            continue
        cand = str(rendered)
        best_rendered = cand
        if not cand.rstrip().endswith("<think>"):
            return cand

    if best_rendered is None:
        return user_prompt

    # Safety guard: if a template still left an unclosed trailing `<think>`, close it cleanly
    stripped = best_rendered.rstrip()
    if stripped.endswith("<think>") and "</think>" not in stripped.split("<think>")[-1]:
        return f"{stripped}\n\n</think>\n\n"
    return best_rendered


def select_qwen4_text_lora_targets(model: nn.Module) -> list[str]:
    """Return exact full qualified `nn.Linear` projection names inside main text decoder layers.

    Strictly targets `model.language_model.layers.*` (or dense `model.layers.*`) text projections
    (`linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`,
    `self_attn.{q_proj,k_proj,v_proj,o_proj}`, `mlp.shared_expert.{gate_proj,up_proj,down_proj}`)
    while excluding `model.visual.*`, `mtp.*`, 3D packed `mlp.experts.*`, routers (`gate`,
    `shared_expert_gate`), `self_attn.indexer.*`, `*hyper_connection*`, PLE n-gram embeddings,
    and `lm_head`.
    """
    selected: list[str] = []
    for raw_name, mod in model.named_modules():
        name = str(raw_name).strip()
        if not name:
            continue
        is_linear = isinstance(mod, nn.Linear) or mod.__class__.__name__.startswith(
            ("Linear4bit", "Linear8bitLt")
        )
        if not is_linear:
            continue

        dotted = f".{name}."
        in_main_text_layers = (
            ".language_model.layers." in dotted
            or name.startswith("model.layers.")
            or name.startswith("layers.")
        )
        if not in_main_text_layers:
            continue

        parts = name.split(".")
        leaf = parts[-1]
        if leaf not in QWEN4_TEXT_LORA_LEAF_NAMES:
            continue

        if any(seg in EXCLUDED_LORA_PATH_SEGMENTS for seg in parts):
            continue
        if any(
            bad in name
            for bad in (
                "visual",
                "mtp",
                "experts.",
                "indexer",
                "hyper_connection",
                "lm_head",
            )
        ):
            continue

        selected.append(name)
    return sorted(set(selected))


def build_max_memory_map(vram_gb: float, *, cpu_gib: int = 140) -> dict[int | str, str]:
    """Cap GPU allocation (`81GiB` on `96 GB` RTX PRO 6000) with host RAM spill (`140GiB`).

    Protects `96 GB` VRAM during `Qwen/Qwen3.8-27B` QLoRA/bf16 LoRA (`55.6 GB` raw `bf16`,
    ~`18 GiB` in 4-bit NF4 with `model.visual` offloaded to CPU) as well as larger MoE models.
    """
    gpu_gib = max(16, int(min(float(vram_gb) * 0.85, float(vram_gb) - 10.0)))
    return {0: f"{gpu_gib}GiB", "cpu": f"{int(cpu_gib)}GiB"}


def _build_bnb_4bit_config() -> Any:
    try:
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True,
            llm_int8_skip_modules=list(LLM_INT8_SKIP_MODULES),
        )
    except ImportError:
        return SimpleNamespace(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True,
            llm_int8_skip_modules=list(LLM_INT8_SKIP_MODULES),
        )


def _default_hf_config_loader(model_id: str, **kwargs: Any) -> Any:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_id, **kwargs)


def _default_hf_model_loader(loader_kind: str, model_id: str, **kwargs: Any) -> nn.Module:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cls = (
        AutoModelForImageTextToText
        if loader_kind == "image_text_to_text"
        else AutoModelForCausalLM
    )
    try:
        return cls.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        return cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)


_PARAM_LEAF_ATTRS: frozenset[str] = frozenset(
    {
        "weight",
        "bias",
        "inv_freq",
        "cos_cached",
        "sin_cached",
        "A_log",
        "dt_bias",
        "D",
    }
)

_EXPERT_PACKED_PARAM_ATTRS: frozenset[str] = frozenset(
    {
        "gate_up_proj",
        "down_proj",
        "gate_proj",
        "up_proj",
    }
)

_STRUCTURAL_CONTAINERS: frozenset[str] = frozenset(
    {
        "",
        "model",
        "model.language_model",
        "model.language_model.layers",
        "language_model",
        "language_model.layers",
        "model.layers",
        "layers",
    }
)

_CPU_OFFLOAD_SEGMENTS: frozenset[str] = frozenset(
    {
        "visual",
        "vision_tower",
        "vision_model",
        "audio_tower",
        "audio_model",
        "mtp",
    }
)


def _strip_tensor_key_to_module_path(raw_key: str) -> tuple[str, bool]:
    """Map a checkpoint parameter/buffer key to its owning `nn.Module` path."""
    parts = [p for p in str(raw_key).strip().split(".") if p]
    if len(parts) <= 1:
        return str(raw_key).strip(), False
    leaf = parts[-1]
    parent = parts[-2]
    if leaf in _PARAM_LEAF_ATTRS or (
        parent == "experts" and leaf in _EXPERT_PACKED_PARAM_ATTRS
    ):
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _is_cpu_offload_module(module_prefix: str, *, offload_ple: bool) -> bool:
    """Identify unused multimodal/MTP subtrees and 41 GB PLE n-gram tables for CPU offload."""
    segs = [s.lower() for s in module_prefix.split(".") if s]
    if any(s in _CPU_OFFLOAD_SEGMENTS for s in segs):
        return True
    if offload_ple and any(
        s == "ple" or s.startswith("ple_") or s.endswith("_ple") or "ngram" in s
        for s in segs
    ):
        return True
    return False


def _model_ignores_mtp_on_load(hf_cfg: Any) -> bool:
    """True for `qwen3_5` / VL classes whose `_keys_to_ignore_on_load_unexpected` omits `mtp.*`."""
    mt = str(getattr(hf_cfg, "model_type", "") or "").strip().lower()
    if mt in {"qwen3_5", "qwen2_5_vl", "qwen3_vl"}:
        return True
    archs = [str(a).strip() for a in (getattr(hf_cfg, "architectures", []) or ())]
    return any(a.startswith("Qwen3_5") for a in archs)


def _resolve_qwen4_tensor_keys(
    hf_cfg: Any,
    *,
    model_id: str | None,
    allow_hub_index: bool,
) -> list[str]:
    """Inspect meta-initialized module hierarchy or safetensors index without loading weights."""
    ignore_mtp = _model_ignores_mtp_on_load(hf_cfg)
    if hasattr(hf_cfg, "to_dict"):
        try:
            from accelerate import init_empty_weights
            from transformers import AutoModelForImageTextToText

            with init_empty_weights():
                meta_mdl = AutoModelForImageTextToText.from_config(
                    hf_cfg, trust_remote_code=True
                )
            discovered = sorted(
                {name for name, _ in meta_mdl.named_parameters()}
                | {name for name, _ in meta_mdl.named_buffers()}
            )
            del meta_mdl
            if discovered:
                return (
                    [k for k in discovered if not k.startswith("mtp.")]
                    if ignore_mtp
                    else discovered
                )
        except Exception:
            pass

    if model_id:
        idx_path: str | None = None
        try:
            from huggingface_hub import hf_hub_download, try_to_load_from_cache

            cached = try_to_load_from_cache(model_id, "model.safetensors.index.json")
            if isinstance(cached, str):
                idx_path = cached
            elif allow_hub_index:
                idx_path = hf_hub_download(model_id, "model.safetensors.index.json")
        except Exception:
            idx_path = None
        if idx_path:
            try:
                with open(idx_path, encoding="utf-8") as fh:
                    weight_map = json.load(fh).get("weight_map", {})
                if isinstance(weight_map, dict) and weight_map:
                    keys = sorted(str(k) for k in weight_map)
                    return [k for k in keys if not k.startswith("mtp.")] if ignore_mtp else keys
            except Exception:
                pass

    text_cfg = getattr(hf_cfg, "text_config", None)
    num_layers = int(
        getattr(text_cfg, "num_hidden_layers", None)
        or getattr(hf_cfg, "num_hidden_layers", None)
        or 64
    )
    mt = str(getattr(hf_cfg, "model_type", "") or "").strip().lower()
    synth = [
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ]
    if not ignore_mtp:
        synth.append("mtp.layers.0.self_attn.q_proj.weight")
    for layer_idx in range(num_layers):
        synth.append(f"model.language_model.layers.{layer_idx}.input_layernorm.weight")
        synth.append(
            f"model.language_model.layers.{layer_idx}.post_attention_layernorm.weight"
        )
        attn_kind = "self_attn" if layer_idx % 4 == 3 else "linear_attn"
        attn_leaf = "o_proj" if attn_kind == "self_attn" else "out_proj"
        synth.append(f"model.language_model.layers.{layer_idx}.{attn_kind}.{attn_leaf}.weight")
        if mt == "qwen4_moe":
            synth.append(
                f"model.language_model.layers.{layer_idx}.mlp.shared_expert.gate_proj.weight"
            )
            synth.append(f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj")
            if layer_idx == 2:
                synth.append("model.language_model.layers.2.ple_ngram_embed.weight")
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                synth.append(f"model.language_model.layers.{layer_idx}.mlp.{proj}.weight")
    return synth


def build_qwen4_priority_device_map(
    hf_cfg: Any,
    *,
    vram_gb: float,
    model_id: str | None = None,
    weight_keys: Sequence[str] | None = None,
    allow_hub_index: bool = False,
) -> dict[str, int | str] | str:
    """Build a disjoint `accelerate` `device_map` offloading `visual`, `mtp`, and `ple` to CPU.

    Prevents sequential `device_map='auto'` from placing `model.visual` (and optional `mtp`/`ple`
    subtrees) on GPU `0` ahead of active `model.language_model.layers.*` blocks, keeping text
    decoder layers, `embed_tokens`, `norm`, and `lm_head` on GPU `0`. Filters `mtp.*` keys for
    models such as `Qwen/Qwen3.8-27B` (`qwen3_5`) where `mtp.*` is ignored on load.
    """
    loader_kind = detect_model_loader_kind(
        getattr(hf_cfg, "model_type", ""),
        getattr(hf_cfg, "architectures", []) or [],
    )
    if loader_kind == "causal_lm" and weight_keys is None:
        return "auto"

    raw_keys = (
        [str(k) for k in weight_keys]
        if weight_keys is not None
        else _resolve_qwen4_tensor_keys(
            hf_cfg, model_id=model_id, allow_hub_index=allow_hub_index
        )
    )
    if _model_ignores_mtp_on_load(hf_cfg):
        raw_keys = [k for k in raw_keys if not str(k).strip().startswith("mtp.")]
    if not raw_keys:
        return "auto"

    offload_ple = float(vram_gb) < 140.0
    children: dict[str, set[str]] = {"": set()}
    direct_params_by_module: dict[str, set[str]] = {}

    for rk in raw_keys:
        mod_path, was_stripped = _strip_tensor_key_to_module_path(rk)
        if not mod_path:
            continue
        if was_stripped:
            direct_params_by_module.setdefault(mod_path, set()).add(rk)
        cur = ""
        for seg in mod_path.split("."):
            nxt = seg if not cur else f"{cur}.{seg}"
            children.setdefault(cur, set()).add(nxt)
            cur = nxt
            children.setdefault(cur, set())

    memo_devs: dict[str, set[int | str]] = {}

    def _subtree_devices(node: str) -> set[int | str]:
        if node in memo_devs:
            return memo_devs[node]
        if node and _is_cpu_offload_module(node, offload_ple=offload_ple):
            res: set[int | str] = {"cpu"}
        elif not children.get(node):
            res = {0}
        else:
            res = set()
            if node in direct_params_by_module:
                res.add(0)
            for ch in children[node]:
                res.update(_subtree_devices(ch))
        memo_devs[node] = res
        return res

    dmap: dict[str, int | str] = {}

    def _visit(node: str) -> None:
        if node and _is_cpu_offload_module(node, offload_ple=offload_ple):
            dmap[node] = "cpu"
            return
        devs = _subtree_devices(node)
        if node not in _STRUCTURAL_CONTAINERS and len(devs) == 1:
            dmap[node] = next(iter(devs))
            return
        chs = sorted(children.get(node, ()))
        if not chs:
            if node:
                dmap[node] = 0
            return
        if node in direct_params_by_module:
            for rk in sorted(direct_params_by_module[node]):
                dmap[rk] = 0
        for ch in chs:
            _visit(ch)

    _visit("")
    return dmap or "auto"


def _default_peft_attacher(
    base_model: nn.Module,
    target_modules: list[str],
    *,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    is_quantized: bool,
) -> nn.Module:
    """Freeze base weights in-place without `prepare_model_for_kbit_training` fp32 upcasting."""
    del is_quantized
    from peft import LoraConfig, get_peft_model

    work_model = base_model
    for param in work_model.parameters():
        param.requires_grad = False
    if hasattr(work_model, "enable_input_require_grads"):
        work_model.enable_input_require_grads()
    if hasattr(work_model, "gradient_checkpointing_enable"):
        work_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    return get_peft_model(work_model, lora_cfg)


def _call_model_loader_with_device_map(
    mdl_loader: Callable[..., nn.Module],
    loader_kind: str,
    model_id: str,
    *,
    quantization_config: Any,
    device_map: dict[str, int | str] | str,
    max_memory: dict[int | str, str],
) -> nn.Module:
    try:
        return mdl_loader(
            loader_kind,
            model_id,
            quantization_config=quantization_config,
            device_map=device_map,
            max_memory=max_memory,
            trust_remote_code=True,
        )
    except ValueError as exc_dm:
        if isinstance(device_map, dict) and "device_map" in str(exc_dm):
            print(
                f"[LLM] WARNING: Priority device_map rejected for {model_id} ({exc_dm}); "
                "falling back to device_map='auto'.",
                flush=True,
            )
            return mdl_loader(
                loader_kind,
                model_id,
                quantization_config=quantization_config,
                device_map="auto",
                max_memory=max_memory,
                trust_remote_code=True,
            )
        raise


def load_quantized_or_bf16_lora_model(
    model_id: str,
    vram_gb: float,
    *,
    allow_weight_download: bool = False,
    require_cuda: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    attach_lora: bool = True,
    probe_token_ids: torch.Tensor | None = None,
    _config_loader: Callable[..., Any] | None = None,
    _model_loader: Callable[..., nn.Module] | None = None,
    _peft_attacher: Callable[..., nn.Module] | None = None,
) -> dict[str, Any]:
    """Load `Qwen/Qwen3.8-27B` in 4-bit NF4 with `model.visual` CPU offload & bf16 fallback.

    Offloads unused `model.visual` (and optional `mtp`/`ple` subtrees) to CPU while keeping all
    active text layers on GPU `0` under `max_memory={0: '81GiB', 'cpu': '140GiB'}`. If Blackwell
    `sm_120` 4-bit kernels fail, falls back cleanly to native `torch.bfloat16` LoRA on GPUs
    meeting the size threshold (`>= 64 GiB` for 27B; `>= 76 GiB` for >=35B models).
    """
    if require_cuda:
        require_cuda_and_download_flag(
            allow_weight_download=allow_weight_download, component=f"qlora_llm:{model_id}"
        )
    elif not allow_weight_download:
        raise RuntimeError(
            f"Refusing to load weights for {model_id!r} without allow_weight_download=True."
        )

    cfg_loader = _config_loader or _default_hf_config_loader
    mdl_loader = _model_loader or _default_hf_model_loader
    peft_fn = _peft_attacher or _default_peft_attacher

    hf_cfg = cfg_loader(model_id, trust_remote_code=True)
    loader_kind = detect_model_loader_kind(
        getattr(hf_cfg, "model_type", ""),
        getattr(hf_cfg, "architectures", []) or [],
    )
    max_memory = build_max_memory_map(vram_gb)
    device_map = build_qwen4_priority_device_map(
        hf_cfg,
        vram_gb=vram_gb,
        model_id=model_id,
        allow_hub_index=bool(require_cuda and allow_weight_download),
    )
    bnb_cfg = _build_bnb_4bit_config()

    precision_mode = "bnb_nf4_bf16"
    fallback_reason: str | None = None
    base_model: nn.Module | None = None
    is_quantized = True

    try:
        base_model = _call_model_loader_with_device_map(
            mdl_loader,
            loader_kind,
            model_id,
            quantization_config=bnb_cfg,
            device_map=device_map,
            max_memory=max_memory,
        )
        if probe_token_ids is not None:
            dev0 = _model_input_device(base_model)
            with torch.no_grad():
                p_ids = probe_token_ids.to(dev0)
                _ = base_model(input_ids=p_ids, attention_mask=torch.ones_like(p_ids))
    except Exception as exc_4bit:
        base_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        low_id = model_id.lower()
        min_bf16_vram = 76.0 if ("35b" in low_id or "70b" in low_id) else 64.0
        if float(vram_gb) < min_bf16_vram:
            raise RuntimeError(
                f"4-bit NF4 load failed for {model_id} on {vram_gb:.1f} GiB GPU "
                f"(< {min_bf16_vram:.1f} GiB bf16 fallback threshold): {exc_4bit}"
            ) from exc_4bit

        precision_mode = "bf16_lora_fallback"
        fallback_reason = f"{type(exc_4bit).__name__}: {exc_4bit}"
        is_quantized = False
        print(
            f"[LLM] 4-bit kernel probe failed on {vram_gb:.1f} GiB GPU ({fallback_reason}); "
            f"falling back to native bf16 LoRA with max_memory={max_memory}",
            flush=True,
        )
        base_model = _call_model_loader_with_device_map(
            mdl_loader,
            loader_kind,
            model_id,
            quantization_config=None,
            device_map=device_map,
            max_memory=max_memory,
        )
        if probe_token_ids is not None:
            dev0 = _model_input_device(base_model)
            with torch.no_grad():
                p_ids = probe_token_ids.to(dev0)
                _ = base_model(input_ids=p_ids, attention_mask=torch.ones_like(p_ids))

    assert base_model is not None
    if hasattr(base_model, "config") and base_model.config is not None:
        base_model.config.use_cache = False
        text_cfg = getattr(base_model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False

    target_modules = select_qwen4_text_lora_targets(base_model)
    if not target_modules:
        raise RuntimeError(f"select_qwen4_text_lora_targets matched 0 linear modules on {model_id}")

    revision = resolve_hf_model_revision(model_id, hf_cfg, base_model)
    final_model = (
        peft_fn(
            base_model,
            target_modules,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            is_quantized=is_quantized,
        )
        if attach_lora
        else base_model
    )
    trainable_params = int(sum(p.numel() for p in final_model.parameters() if p.requires_grad))
    total_params = int(sum(p.numel() for p in final_model.parameters()))

    return {
        "model": final_model,
        "model_id": model_id,
        "revision": revision,
        "loader_kind": loader_kind,
        "precision_mode": precision_mode,
        "fallback_reason": fallback_reason,
        "device_map": device_map,
        "max_memory": {str(k): v for k, v in max_memory.items()},
        "lora_targets": target_modules,
        "lora_target_count": len(target_modules),
        "trainable_params": trainable_params,
        "total_loaded_params": total_params,
    }


def compute_yes_no_log_odds(
    last_token_logits: torch.Tensor,
    *,
    yes_token_id: int,
    no_token_id: int,
) -> torch.Tensor:
    """Compute exact next-token log-odds `logit(YES) - logit(NO)`."""
    return last_token_logits[:, int(yes_token_id)] - last_token_logits[:, int(no_token_id)]


def _resolve_single_token_id(tokenizer: Any, token_text: str) -> int:
    for cand in (token_text, f" {token_text}"):
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    ids = tokenizer.encode(token_text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Tokenizer returned empty IDs for {token_text!r}")
    return int(ids[0])


def _model_input_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    return next(model.parameters()).device


def _forward_last_token_logits(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    use_logits_to_keep: bool,
) -> tuple[torch.Tensor, bool]:
    dev_type = "cuda" if input_ids.device.type == "cuda" else "cpu"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dev_type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    with ctx:
        if use_logits_to_keep:
            try:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    logits_to_keep=1,
                )
            except TypeError:
                use_logits_to_keep = False
                out = model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask)
    return out.logits[:, -1, :].float(), use_logits_to_keep


def _is_oom_exception(exc: BaseException) -> bool:
    """Return True when an exception signals GPU/CPU out-of-memory."""
    oom_cls = getattr(torch, "OutOfMemoryError", ())
    if oom_cls and isinstance(exc, oom_cls):
        return True
    cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
    if cuda_oom and isinstance(exc, cuda_oom):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _clear_cuda_cache() -> None:
    """Best-effort cache cleanup after OOM or large stage transitions."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _score_rendered_prompts_log_odds(
    model: Any,
    tokenizer: Any,
    rendered_prompts: Sequence[str],
    *,
    yes_id: int,
    no_id: int,
    max_seq_len: int,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    dev = _model_input_device(model)
    chunks: list[np.ndarray] = []
    use_ltk = True
    n_total = len(rendered_prompts)
    cur_bs = max(1, int(batch_size))
    st = 0
    with torch.no_grad():
        while st < n_total:
            batch_txt = list(rendered_prompts[st : st + cur_bs])
            enc = None
            last_logits = None
            z = None
            try:
                enc = tokenizer(
                    batch_txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                ).to(dev)
                last_logits, use_ltk = _forward_last_token_logits(
                    model,
                    enc["input_ids"],
                    enc["attention_mask"],
                    use_logits_to_keep=use_ltk,
                )
                z = compute_yes_no_log_odds(last_logits, yes_token_id=yes_id, no_token_id=no_id)
                chunks.append(z.detach().cpu().numpy())
                st += len(batch_txt)
            except RuntimeError as exc:
                if cur_bs <= 1 or not _is_oom_exception(exc):
                    raise
                enc = None
                last_logits = None
                z = None
                _clear_cuda_cache()
                cur_bs = max(1, cur_bs // 2)
            finally:
                del enc, last_logits, z
    if not chunks:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _generate_json_extractions(
    model: Any,
    tokenizer: Any,
    rendered_prompts: Sequence[str],
    *,
    max_seq_len: int = 640,
    max_new_tokens: int = 96,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    model.eval()
    dev = _model_input_device(model)
    results: list[dict[str, Any]] = []
    n_total = len(rendered_prompts)
    cur_bs = max(1, int(batch_size))
    st = 0
    with torch.no_grad():
        while st < n_total:
            batch_txt = list(rendered_prompts[st : st + cur_bs])
            enc = None
            gen_ids = None
            new_tokens = None
            try:
                enc = tokenizer(
                    batch_txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                ).to(dev)
                in_len = enc["input_ids"].size(1)
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                new_tokens = gen_ids[:, in_len:].detach().cpu()
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for txt in decoded:
                    results.append(parse_faa_llm_json_output(txt))
                st += len(batch_txt)
            except RuntimeError as exc:
                if cur_bs <= 1 or not _is_oom_exception(exc):
                    raise
                enc = None
                gen_ids = None
                new_tokens = None
                _clear_cuda_cache()
                cur_bs = max(1, cur_bs // 2)
            finally:
                del enc, gen_ids, new_tokens
    return results


def _select_lora_optimizer(
    trainable: Sequence[nn.Parameter],
    *,
    lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Use `PagedAdamW8bit` only when all trainable LoRA parameters reside on CUDA."""
    params_list = list(trainable)
    all_cuda = bool(params_list) and all(p.device.type == "cuda" for p in params_list)
    if all_cuda:
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(params_list, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    return torch.optim.AdamW(params_list, lr=lr, weight_decay=weight_decay)


def _coerce_optional_altitude(
    raw_val: Any,
    *,
    known_flag: Any = True,
) -> float | None:
    if known_flag is False or known_flag == 0 and isinstance(known_flag, bool):
        return None
    if raw_val is None or pd.isna(raw_val):
        return None
    try:
        alt = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(alt) or alt < 0.0 or alt > 60000.0:
        return None
    return round(alt, 1)


def format_faa_target_json(
    row: Mapping[str, Any],
    *,
    prefer_gold: bool = False,
) -> str:
    """Serialize target 4-field JSON completion for causal LM SFT on `<= FY24_Q4` Train rows."""
    has_gold = prefer_gold and (
        "gold_exceeds_400ft" in row or "gold_is_close_or_evasive" in row
    )
    if has_gold:
        alt_val = _coerce_optional_altitude(
            row.get("gold_uas_altitude_ft"),
            known_flag=row.get("gold_altitude_known", True),
        )
        exc_raw = row.get("gold_exceeds_400ft", row.get("exceeds_400ft", 0))
        app_raw = row.get("gold_is_approach_departure", row.get("is_approach_departure", 0))
        cls_raw = row.get("gold_is_close_or_evasive", row.get("is_close_or_evasive", 0))
    else:
        alt_val = _coerce_optional_altitude(
            row.get("uas_altitude_ft"),
            known_flag=row.get("altitude_known", True),
        )
        exc_raw = row.get("exceeds_400ft", 0)
        app_raw = row.get("is_approach_departure", 0)
        cls_raw = row.get("is_close_or_evasive", 0)

    payload = {
        "uas_altitude_ft": alt_val,
        "exceeds_400ft": 1 if int(exc_raw or 0) > 0 else 0,
        "is_approach_departure": 1 if int(app_raw or 0) > 0 else 0,
        "is_close_or_evasive": 1 if int(cls_raw or 0) > 0 else 0,
    }
    return json.dumps(payload, separators=(", ", ": "))


def build_causal_json_sft_batch(
    tokenizer: Any,
    rendered_prompts: Sequence[str],
    target_jsons: Sequence[str],
    *,
    max_seq_len: int = 512,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Build left-padded causal SFT tensors with `-100` label masking on all pad & prompt tokens."""
    if len(rendered_prompts) != len(target_jsons):
        raise ValueError("rendered_prompts and target_jsons must have identical lengths")

    pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = int(eos_raw) if eos_raw is not None else None

    seq_ids_list: list[list[int]] = []
    seq_labels_list: list[list[int]] = []
    for p_txt, c_txt in zip(rendered_prompts, target_jsons, strict=True):
        p_ids = [int(t) for t in tokenizer.encode(str(p_txt), add_special_tokens=False)]
        c_ids = [int(t) for t in tokenizer.encode(str(c_txt), add_special_tokens=False)]
        if eos_id is not None and (not c_ids or c_ids[-1] != eos_id):
            c_ids.append(eos_id)
        if not c_ids:
            c_ids = [eos_id if eos_id is not None else pad_id]
        if len(c_ids) >= max_seq_len:
            c_ids = c_ids[: max_seq_len - 1]
        max_prompt_tokens = max(1, int(max_seq_len) - len(c_ids))
        if len(p_ids) > max_prompt_tokens:
            p_ids = p_ids[-max_prompt_tokens:]

        seq_ids_list.append(p_ids + c_ids)
        seq_labels_list.append(([-100] * len(p_ids)) + c_ids)

    batch_len = max((len(s) for s in seq_ids_list), default=1)
    in_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    lbl_rows: list[list[int]] = []
    for s_ids, s_lbls in zip(seq_ids_list, seq_labels_list, strict=True):
        pad_n = batch_len - len(s_ids)
        in_rows.append(([pad_id] * pad_n) + s_ids)
        mask_rows.append(([0] * pad_n) + ([1] * len(s_ids)))
        lbl_rows.append(([-100] * pad_n) + s_lbls)

    dev = torch.device(device)
    return {
        "input_ids": torch.tensor(in_rows, dtype=torch.long, device=dev),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long, device=dev),
        "labels": torch.tensor(lbl_rows, dtype=torch.long, device=dev),
    }


def _model_supports_logits_to_keep(model: Any) -> bool:
    """Return True if `model.forward` (or underlying PEFT base model) accepts `logits_to_keep`."""
    candidates = [model]
    base = getattr(model, "base_model", None)
    if base is not None:
        candidates.append(base)
        inner = getattr(base, "model", None)
        if inner is not None:
            candidates.append(inner)
    for obj in candidates:
        fwd = getattr(obj, "forward", None)
        if fwd is None:
            continue
        try:
            sig = inspect.signature(fwd)
        except (TypeError, ValueError):
            continue
        if "logits_to_keep" in sig.parameters:
            return True
    return False


def compute_causal_sft_loss(
    model: Any,
    batch: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Compute shifted causal CE strictly on completion tokens without full-vocab fp32 upcast."""
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    seq_len = int(input_ids.size(1))
    shift_labels = labels[:, 1:]
    valid_pos = (shift_labels != -100).any(dim=0).nonzero(as_tuple=False)
    first_valid = int(valid_pos[0].item()) if valid_pos.numel() > 0 else max(0, seq_len - 2)
    keep_k = max(2, seq_len - first_valid)

    dev_type = "cuda" if input_ids.device.type == "cuda" else "cpu"
    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dev_type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    use_keep = keep_k < seq_len and _model_supports_logits_to_keep(model)
    with ctx:
        if use_keep:
            try:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    logits_to_keep=keep_k,
                )
            except TypeError:
                use_keep = False
                out = model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask)

    logits = out.logits
    if use_keep and int(logits.size(1)) == keep_k:
        sub_logits = logits[:, :-1, :]
        sub_labels = shift_labels[:, first_valid:]
    else:
        sub_logits = logits[:, first_valid:-1, :]
        sub_labels = shift_labels[:, first_valid:]

    valid_mask = sub_labels != -100
    if not bool(valid_mask.any().item()):
        return logits[:, -1, :].float().sum() * 0.0
    valid_logits = sub_logits[valid_mask].float()
    valid_targets = sub_labels[valid_mask]
    return F.cross_entropy(valid_logits, valid_targets)


def _train_yes_no_qlora_adapter(
    peft_model: Any,
    tokenizer: Any,
    rendered_train_prompts: Sequence[str],
    y_train: np.ndarray,
    *,
    yes_id: int,
    no_id: int,
    max_seq_len: int,
    epochs: int,
    train_batch_size: int,
    grad_accum_steps: int,
    lr: float,
    seed: int,
    tag: str,
) -> list[float]:
    dev = _model_input_device(peft_model)
    pos_cnt = max(float(np.sum(y_train == 1)), 1.0)
    neg_cnt = max(float(np.sum(y_train == 0)), 1.0)
    pos_w_scalar = float(min(30.0, max(1.0, math.sqrt(neg_cnt / pos_cnt))))
    pos_w_t = torch.tensor([pos_w_scalar], dtype=torch.float32, device=dev)

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = _select_lora_optimizer(trainable, lr=lr, weight_decay=0.01)

    n_tr = len(rendered_train_prompts)
    n_batches = max(1, math.ceil(n_tr / train_batch_size))
    opt_steps = max(1, math.ceil((n_batches * epochs) / grad_accum_steps))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt_steps)
    rng = np.random.default_rng(seed)

    epoch_losses: list[float] = []
    use_ltk = True
    peft_model.train()
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        order = rng.permutation(n_tr)
        run_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for b_i, st in enumerate(range(0, n_tr, train_batch_size), start=1):
            idx = order[st : st + train_batch_size]
            batch_txt = [rendered_train_prompts[int(i)] for i in idx]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            ).to(dev)
            last_logits, use_ltk = _forward_last_token_logits(
                peft_model,
                enc["input_ids"],
                enc["attention_mask"],
                use_logits_to_keep=use_ltk,
            )
            z = compute_yes_no_log_odds(last_logits, yes_token_id=yes_id, no_token_id=no_id)
            yt = torch.tensor(y_train[idx], dtype=torch.float32, device=dev)
            loss = F.binary_cross_entropy_with_logits(z, yt, pos_weight=pos_w_t)
            (loss / grad_accum_steps).backward()

            bs = len(idx)
            run_loss += float(loss.detach().cpu().item()) * bs
            seen += bs
            del enc, last_logits, z, yt, loss

            if b_i % grad_accum_steps == 0 or b_i == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if b_i == 1 or b_i % 40 == 0 or b_i == n_batches:
                vram_cur = (
                    cuda_total_memory_gib(torch.cuda.max_memory_allocated())
                    if torch.cuda.is_available()
                    else 0.0
                )
                print(
                    f"[{tag}] Epoch {ep}/{epochs} batch {b_i}/{n_batches} ({seen}/{n_tr}) "
                    f"| loss={run_loss / max(seen, 1):.4f} | peak_vram={vram_cur:.2f} GiB "
                    f"| {time.perf_counter() - t_ep:.0f}s",
                    flush=True,
                )
        epoch_losses.append(run_loss / max(seen, 1))
    return epoch_losses


def _train_faa_joint_qlora_adapter(
    peft_model: Any,
    tokenizer: Any,
    rendered_yn_prompts: Sequence[str],
    y_train: np.ndarray,
    rendered_json_prompts: Sequence[str],
    target_jsons: Sequence[str],
    *,
    yes_id: int,
    no_id: int,
    yn_max_seq_len: int,
    json_max_seq_len: int,
    epochs: int,
    train_batch_size: int,
    grad_accum_steps: int,
    lr: float,
    sft_weight: float = 1.0,
    seed: int,
    tag: str,
) -> tuple[list[float], list[float]]:
    """Interleave FAA `YES`/`NO` conflict BCE with masked causal JSON extraction SFT."""
    dev = _model_input_device(peft_model)
    pos_cnt = max(float(np.sum(y_train == 1)), 1.0)
    neg_cnt = max(float(np.sum(y_train == 0)), 1.0)
    pos_w_scalar = float(min(30.0, max(1.0, math.sqrt(neg_cnt / pos_cnt))))
    pos_w_t = torch.tensor([pos_w_scalar], dtype=torch.float32, device=dev)

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = _select_lora_optimizer(trainable, lr=lr, weight_decay=0.01)

    n_tr = len(rendered_yn_prompts)
    n_sft = len(rendered_json_prompts)
    n_batches = max(1, math.ceil(n_tr / train_batch_size))
    opt_steps = max(1, math.ceil((n_batches * epochs) / grad_accum_steps))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt_steps)
    rng = np.random.default_rng(seed)

    bce_epoch_losses: list[float] = []
    sft_epoch_losses: list[float] = []
    use_ltk = True
    peft_model.train()
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        order = rng.permutation(n_tr)
        sft_order = rng.permutation(n_sft) if n_sft > 0 else np.empty((0,), dtype=int)
        run_bce = 0.0
        run_sft = 0.0
        seen = 0
        sft_seen = 0
        optimizer.zero_grad(set_to_none=True)
        for b_i, st in enumerate(range(0, n_tr, train_batch_size), start=1):
            idx = order[st : st + train_batch_size]
            batch_txt = [rendered_yn_prompts[int(i)] for i in idx]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=yn_max_seq_len,
            ).to(dev)
            last_logits, use_ltk = _forward_last_token_logits(
                peft_model,
                enc["input_ids"],
                enc["attention_mask"],
                use_logits_to_keep=use_ltk,
            )
            z = compute_yes_no_log_odds(last_logits, yes_token_id=yes_id, no_token_id=no_id)
            yt = torch.tensor(y_train[idx], dtype=torch.float32, device=dev)
            bce_loss = F.binary_cross_entropy_with_logits(z, yt, pos_weight=pos_w_t)
            (bce_loss / grad_accum_steps).backward()

            bs = len(idx)
            run_bce += float(bce_loss.detach().cpu().item()) * bs
            seen += bs
            del enc, last_logits, z, yt, bce_loss

            if n_sft > 0:
                sft_idx = [
                    int(sft_order[(st + offset) % n_sft]) for offset in range(bs)
                ]
                sft_batch = build_causal_json_sft_batch(
                    tokenizer,
                    [rendered_json_prompts[i] for i in sft_idx],
                    [target_jsons[i] for i in sft_idx],
                    max_seq_len=json_max_seq_len,
                    device=dev,
                )
                sft_loss = compute_causal_sft_loss(peft_model, sft_batch)
                if torch.isfinite(sft_loss):
                    ((float(sft_weight) * sft_loss) / grad_accum_steps).backward()
                    run_sft += float(sft_loss.detach().cpu().item()) * bs
                    sft_seen += bs
                del sft_batch, sft_loss

            if b_i % grad_accum_steps == 0 or b_i == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if b_i == 1 or b_i % 40 == 0 or b_i == n_batches:
                vram_cur = (
                    cuda_total_memory_gib(torch.cuda.max_memory_allocated())
                    if torch.cuda.is_available()
                    else 0.0
                )
                print(
                    f"[{tag}] Epoch {ep}/{epochs} batch {b_i}/{n_batches} ({seen}/{n_tr}) "
                    f"| bce={run_bce / max(seen, 1):.4f} "
                    f"| json_sft={run_sft / max(sft_seen, 1):.4f} "
                    f"| peak_vram={vram_cur:.2f} GiB | {time.perf_counter() - t_ep:.0f}s",
                    flush=True,
                )
        bce_epoch_losses.append(run_bce / max(seen, 1))
        sft_epoch_losses.append(run_sft / max(sft_seen, 1))
    return bce_epoch_losses, sft_epoch_losses


def _fit_temp_and_bias(logits_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    z = np.asarray(logits_val, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    if z.size < 10 or np.unique(y).size < 2:
        return 1.0, 0.0
    base_rate = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
    target_logit_mean = math.log(base_rate / (1.0 - base_rate))
    bias = float(np.mean(z)) - target_logit_mean
    z_centered = z - bias

    def _nll(temp: float) -> float:
        p = np.clip(expit(z_centered / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.15, 20.0), method="bounded")
    return (float(res.x) if res.success else 1.0), bias


def _stratified_subsample_active_train(
    train_df: pd.DataFrame,
    *,
    y_col: str,
    max_rows: int | None,
    seed: int,
) -> pd.DataFrame:
    if max_rows is None or len(train_df) <= max_rows:
        return train_df.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    pos_df = train_df.loc[train_df[y_col] == 1]
    neg_df = train_df.loc[train_df[y_col] == 0]
    n_neg_keep = max(1, int(max_rows) - len(pos_df))
    if len(neg_df) > n_neg_keep:
        neg_df = neg_df.iloc[np.sort(rng.choice(len(neg_df), size=n_neg_keep, replace=False))]
    combined = pd.concat([pos_df, neg_df], ignore_index=True)
    sort_cols = [
        c for c in ("date", "window_idx", "cell_id", "incident_id") if c in combined.columns
    ]
    if sort_cols:
        combined = combined.sort_values(sort_cols, kind="mergesort")
    return combined.reset_index(drop=True)


def run_qwen4_dual_benchmarks(
    *,
    faa_incidents_df: pd.DataFrame,
    faa_gold_df: pd.DataFrame,
    utm_briefing_splits: dict[str, pd.DataFrame],
    model_id: str = DEFAULT_FLAGSHIP_LLM_MODEL,
    allow_weight_download: bool = False,
    epochs: int = 1,
    train_batch_size: int = 4,
    grad_accum_steps: int = 4,
    eval_batch_size: int = 8,
    lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_train_briefings: int | None = 12000,
    max_train_faa: int | None = 6684,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run Section 2 FAA (240-Gold + FY26) and Section 3.2 3D UTM Briefing Zero-Shot & QLoRA."""
    require_cuda_and_download_flag(
        allow_weight_download=allow_weight_download, component=f"qwen4_dual:{model_id}"
    )

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    vram_gb = cuda_total_memory_gib(torch.cuda.get_device_properties(0).total_memory)
    gpu_name = str(torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    yes_id = _resolve_single_token_id(tokenizer, "YES")
    no_id = _resolve_single_token_id(tokenizer, "NO")
    probe_ids = tokenizer(
        [format_non_thinking_prompt(tokenizer, "Answer YES or NO:")],
        return_tensors="pt",
    )["input_ids"]

    loaded = load_quantized_or_bf16_lora_model(
        model_id=model_id,
        vram_gb=vram_gb,
        allow_weight_download=allow_weight_download,
        require_cuda=True,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        attach_lora=True,
        probe_token_ids=probe_ids,
    )
    peft_model = loaded["model"]

    # Toggle LoRA adapters off for exact Zero-Shot base evaluation without reloading 113 GB
    def _disable_lora_ctx(mdl: Any) -> Any:
        if hasattr(mdl, "disable_adapter"):
            return mdl.disable_adapter()
        return SimpleNamespace(__enter__=lambda: None, __exit__=lambda *a: None)

    # -------------------------------------------------------------------------
    # Part (i): Section 2 FAA 240-Gold Structured Extraction & FY26 Conflict Benchmark
    # -------------------------------------------------------------------------
    holdout_gold_ids = set(
        faa_gold_df.loc[faa_gold_df["split"].isin(["val", "test"]), "incident_id"].astype(str)
    )
    gold_tr_df = faa_gold_df.loc[faa_gold_df["split"] == "train"].reset_index(drop=True)
    train_gold_by_id = {
        str(r["incident_id"]): r for r in gold_tr_df.to_dict(orient="records")
    }
    faa_tr_all = faa_incidents_df.loc[
        (faa_incidents_df["split"] == "train")
        & (~faa_incidents_df["incident_id"].astype(str).isin(holdout_gold_ids))
    ].reset_index(drop=True)
    faa_tr = _stratified_subsample_active_train(
        faa_tr_all, y_col="is_close_or_evasive", max_rows=max_train_faa, seed=seed
    )
    faa_va = faa_incidents_df.loc[faa_incidents_df["split"] == "val"].reset_index(drop=True)
    faa_te = faa_incidents_df.loc[faa_incidents_df["split"] == "test"].reset_index(drop=True)

    faa_tr_records = faa_tr.to_dict(orient="records")
    faa_tr_prompts = [
        format_non_thinking_prompt(tokenizer, build_faa_conflict_yes_no_prompt(r))
        for r in faa_tr_records
    ]
    # Build <= FY24_Q4 Train causal JSON SFT pairs (preferring verified gold_* on train-split gold)
    faa_tr_json_prompts: list[str] = []
    faa_tr_json_targets: list[str] = []
    for r in faa_tr_records:
        inc_id = str(r.get("incident_id", ""))
        assert inc_id not in holdout_gold_ids, f"Holdout gold row {inc_id} leaked into FAA train!"
        src_row = train_gold_by_id.get(inc_id, r)
        faa_tr_json_prompts.append(
            format_non_thinking_prompt(tokenizer, build_faa_structured_extraction_prompt(src_row))
        )
        faa_tr_json_targets.append(
            format_faa_target_json(src_row, prefer_gold=(inc_id in train_gold_by_id))
        )
    # Upweight the 80 verified train-split gold narratives (4x) while keeping val/test strictly out
    for g_row in gold_tr_df.to_dict(orient="records"):
        assert g_row.get("split") == "train"
        g_prompt = format_non_thinking_prompt(
            tokenizer, build_faa_structured_extraction_prompt(g_row)
        )
        g_target = format_faa_target_json(g_row, prefer_gold=True)
        for _ in range(4):
            faa_tr_json_prompts.append(g_prompt)
            faa_tr_json_targets.append(g_target)

    faa_va_prompts = [
        format_non_thinking_prompt(tokenizer, build_faa_conflict_yes_no_prompt(r))
        for r in faa_va.to_dict(orient="records")
    ]
    faa_te_prompts = [
        format_non_thinking_prompt(tokenizer, build_faa_conflict_yes_no_prompt(r))
        for r in faa_te.to_dict(orient="records")
    ]
    gold_yn_prompts = [
        format_non_thinking_prompt(tokenizer, build_faa_conflict_yes_no_prompt(r))
        for r in faa_gold_df.to_dict(orient="records")
    ]
    gold_json_prompts = [
        format_non_thinking_prompt(tokenizer, build_faa_structured_extraction_prompt(r))
        for r in faa_gold_df.to_dict(orient="records")
    ]

    short_slug = model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    with _disable_lora_ctx(peft_model):
        print(f"[LLM-FAA] Zero-Shot scoring FY25/FY26 + 240-Gold ({model_id})...", flush=True)
        faa_zs_va = _score_rendered_prompts_log_odds(
            peft_model,
            tokenizer,
            faa_va_prompts,
            yes_id=yes_id,
            no_id=no_id,
            max_seq_len=384,
            batch_size=eval_batch_size,
        )
        faa_zs_te = _score_rendered_prompts_log_odds(
            peft_model,
            tokenizer,
            faa_te_prompts,
            yes_id=yes_id,
            no_id=no_id,
            max_seq_len=384,
            batch_size=eval_batch_size,
        )
        gold_zs_yn = _score_rendered_prompts_log_odds(
            peft_model,
            tokenizer,
            gold_yn_prompts,
            yes_id=yes_id,
            no_id=no_id,
            max_seq_len=384,
            batch_size=eval_batch_size,
        )
        gold_zs_json = _generate_json_extractions(
            peft_model, tokenizer, gold_json_prompts, batch_size=max(2, eval_batch_size // 2)
        )

    # Also evaluate Zero-Shot UTM Tactical Briefings BEFORE QLoRA updates adapter weights!
    utm_tr_all = utm_briefing_splits["train"]
    utm_tr = _stratified_subsample_active_train(
        utm_tr_all, y_col="y_hazard", max_rows=max_train_briefings, seed=seed
    )
    utm_va = utm_briefing_splits["val"]
    utm_te = utm_briefing_splits["test"]

    utm_tr_prompts = [
        format_non_thinking_prompt(tokenizer, build_utm_tactical_briefing_prompt(r))
        for r in utm_tr.to_dict(orient="records")
    ]
    utm_va_prompts = [
        format_non_thinking_prompt(tokenizer, build_utm_tactical_briefing_prompt(r))
        for r in utm_va.to_dict(orient="records")
    ]
    utm_te_prompts = [
        format_non_thinking_prompt(tokenizer, build_utm_tactical_briefing_prompt(r))
        for r in utm_te.to_dict(orient="records")
    ]

    with _disable_lora_ctx(peft_model):
        print(
            f"[LLM-UTM] Zero-Shot scoring Val={len(utm_va_prompts):,}, "
            f"Test={len(utm_te_prompts):,} briefings...",
            flush=True,
        )
        utm_zs_va = _score_rendered_prompts_log_odds(
            peft_model,
            tokenizer,
            utm_va_prompts,
            yes_id=yes_id,
            no_id=no_id,
            max_seq_len=352,
            batch_size=eval_batch_size,
        )
        utm_zs_te = _score_rendered_prompts_log_odds(
            peft_model,
            tokenizer,
            utm_te_prompts,
            yes_id=yes_id,
            no_id=no_id,
            max_seq_len=352,
            batch_size=eval_batch_size,
        )

    # Save initial zero-initialized LoRA state so FAA QLoRA and UTM QLoRA never cross-contaminate!
    init_lora_state = {
        k: v.detach().cpu().clone()
        for k, v in peft_model.named_parameters()
        if v.requires_grad
    }

    # Fine-tune Adapter Run A: Section 2 FAA Conflict BCE + Structured JSON SFT (<= FY24_Q4 Train)
    faa_losses, faa_sft_losses = _train_faa_joint_qlora_adapter(
        peft_model,
        tokenizer,
        faa_tr_prompts,
        faa_tr["is_close_or_evasive"].to_numpy(dtype=np.float32),
        faa_tr_json_prompts,
        faa_tr_json_targets,
        yes_id=yes_id,
        no_id=no_id,
        yn_max_seq_len=384,
        json_max_seq_len=512,
        epochs=epochs,
        train_batch_size=train_batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        sft_weight=1.0,
        seed=seed,
        tag="LLM-FAA-QLoRA",
    )
    faa_ql_va = _score_rendered_prompts_log_odds(
        peft_model,
        tokenizer,
        faa_va_prompts,
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=384,
        batch_size=eval_batch_size,
    )
    faa_ql_te = _score_rendered_prompts_log_odds(
        peft_model,
        tokenizer,
        faa_te_prompts,
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=384,
        batch_size=eval_batch_size,
    )
    gold_ql_yn = _score_rendered_prompts_log_odds(
        peft_model,
        tokenizer,
        gold_yn_prompts,
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=384,
        batch_size=eval_batch_size,
    )
    gold_ql_json = _generate_json_extractions(
        peft_model, tokenizer, gold_json_prompts, batch_size=max(2, eval_batch_size // 2)
    )

    # Reset LoRA weights cleanly to initial state before Adapter Run B: Section 3.2 UTM QLoRA!
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if name in init_lora_state:
                param.copy_(init_lora_state[name].to(param.device, dtype=param.dtype))

    utm_losses = _train_yes_no_qlora_adapter(
        peft_model,
        tokenizer,
        utm_tr_prompts,
        utm_tr["y_hazard"].to_numpy(dtype=np.float32),
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=352,
        epochs=epochs,
        train_batch_size=train_batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        seed=seed + 100,
        tag="LLM-UTM-QLoRA",
    )
    utm_ql_va = _score_rendered_prompts_log_odds(
        peft_model,
        tokenizer,
        utm_va_prompts,
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=352,
        batch_size=eval_batch_size,
    )
    utm_ql_te = _score_rendered_prompts_log_odds(
        peft_model,
        tokenizer,
        utm_te_prompts,
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=352,
        batch_size=eval_batch_size,
    )

    peak_vram_gb = cuda_total_memory_gib(torch.cuda.max_memory_allocated())
    del peft_model, init_lora_state
    gc.collect()
    torch.cuda.empty_cache()

    # Calibrate FAA FY26 conflict scores strictly on FY25 Val
    y_faa_va = faa_va["is_close_or_evasive"].to_numpy(dtype=int)
    y_faa_te = faa_te["is_close_or_evasive"].to_numpy(dtype=int)
    t_faa_zs, b_faa_zs = _fit_temp_and_bias(faa_zs_va, y_faa_va)
    t_faa_ql, b_faa_ql = _fit_temp_and_bias(faa_ql_va, y_faa_va)
    p_faa_zs_te = np.clip(expit((faa_zs_te - b_faa_zs) / t_faa_zs), 1e-7, 1.0 - 1e-7)
    p_faa_ql_te = np.clip(expit((faa_ql_te - b_faa_ql) / t_faa_ql), 1e-7, 1.0 - 1e-7)
    p_gold_zs_close = np.clip(expit((gold_zs_yn - b_faa_zs) / t_faa_zs), 1e-7, 1.0 - 1e-7)
    p_gold_ql_close = np.clip(expit((gold_ql_yn - b_faa_ql) / t_faa_ql), 1e-7, 1.0 - 1e-7)

    zs_pred_bin = (p_faa_zs_te >= 0.5).astype(int)
    ql_pred_bin = (p_faa_ql_te >= 0.5).astype(int)
    faa_fy26_metrics = {
        "zero_shot": {
            "pr_auc": float(average_precision_score(y_faa_te, p_faa_zs_te)),
            "roc_auc": float(roc_auc_score(y_faa_te, p_faa_zs_te)),
            "brier": float(np.mean((y_faa_te.astype(float) - p_faa_zs_te) ** 2)),
            "ece_10bin": compute_ece(y_faa_te, p_faa_zs_te, n_bins=10),
            "f1_at_05": float(f1_score(y_faa_te, zs_pred_bin, zero_division=0)),
        },
        "qlora": {
            "pr_auc": float(average_precision_score(y_faa_te, p_faa_ql_te)),
            "roc_auc": float(roc_auc_score(y_faa_te, p_faa_ql_te)),
            "brier": float(np.mean((y_faa_te.astype(float) - p_faa_ql_te) ** 2)),
            "ece_10bin": compute_ece(y_faa_te, p_faa_ql_te, n_bins=10),
            "f1_at_05": float(f1_score(y_faa_te, ql_pred_bin, zero_division=0)),
        },
    }

    def _build_gold_df_from_json(
        parsed_rows: list[dict[str, Any]],
        override_close_prob: np.ndarray | None = None,
    ) -> pd.DataFrame:
        out_g = pd.DataFrame(parsed_rows)
        out_g["incident_id"] = faa_gold_df["incident_id"].astype(str).to_numpy()
        out_g = out_g.rename(
            columns={
                "uas_altitude_ft": "pred_uas_altitude_ft",
                "exceeds_400ft": "pred_exceeds_400ft",
                "is_approach_departure": "pred_is_approach_departure",
                "is_close_or_evasive": "pred_is_close_or_evasive",
            }
        )
        if override_close_prob is not None:
            out_g["pred_is_close_or_evasive"] = (override_close_prob >= 0.5).astype(int)
        return out_g

    gold_zs_df = _build_gold_df_from_json(gold_zs_json, override_close_prob=p_gold_zs_close)
    gold_ql_df = _build_gold_df_from_json(gold_ql_json, override_close_prob=p_gold_ql_close)
    gold_zs_sum, gold_zs_tbl = evaluate_faa_predictions_on_gold_240(
        faa_gold_df, gold_zs_df, model_name=f"{short_slug}_zero_shot"
    )
    gold_ql_sum, gold_ql_tbl = evaluate_faa_predictions_on_gold_240(
        faa_gold_df, gold_ql_df, model_name=f"{short_slug}_qlora"
    )

    utm_val_scores_df = utm_va[["cell_id", "date", "window_idx"]].copy()
    utm_val_scores_df["llm_zs_logit"] = utm_zs_va
    utm_val_scores_df["llm_qlora_logit"] = utm_ql_va

    utm_test_scores_df = utm_te[["cell_id", "date", "window_idx"]].copy()
    utm_test_scores_df["llm_zs_logit"] = utm_zs_te
    utm_test_scores_df["llm_qlora_logit"] = utm_ql_te

    faa_fy26_scores_df = faa_te[["incident_id", "fiscal_quarter", "is_close_or_evasive"]].copy()
    faa_fy26_scores_df["llm_zs_logit"] = faa_zs_te
    faa_fy26_scores_df["llm_qlora_logit"] = faa_ql_te
    faa_fy26_scores_df["p_close_llm_zs_cal"] = p_faa_zs_te
    faa_fy26_scores_df["p_close_llm_qlora_cal"] = p_faa_ql_te

    return {
        "model_id": model_id,
        "revision": loaded["revision"],
        "loader_kind": loaded["loader_kind"],
        "precision_mode": loaded["precision_mode"],
        "fallback_reason": loaded["fallback_reason"],
        "max_memory": loaded["max_memory"],
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_target_count": loaded["lora_target_count"],
        "trainable_params": loaded["trainable_params"],
        "total_loaded_params": loaded["total_loaded_params"],
        "gpu_name": gpu_name,
        "gpu_vram_gb": round(vram_gb, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "faa_train_rows_used": len(faa_tr),
        "faa_json_sft_rows_used": len(faa_tr_json_prompts),
        "faa_epoch_losses": faa_losses,
        "faa_sft_epoch_losses": faa_sft_losses,
        "faa_fy26_holdout_metrics": faa_fy26_metrics,
        "faa_gold_240_zero_shot": gold_zs_sum,
        "faa_gold_240_qlora": gold_ql_sum,
        "utm_train_rows_used": len(utm_tr),
        "utm_train_rows_total": len(utm_tr_all),
        "utm_val_active_rows": len(utm_va),
        "utm_test_active_rows": len(utm_te),
        "utm_epoch_losses": utm_losses,
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
        "utm_val_scores_df": utm_val_scores_df,
        "utm_test_scores_df": utm_test_scores_df,
        "faa_fy26_scores_df": faa_fy26_scores_df,
        "faa_gold_table_df": pd.concat([gold_zs_tbl, gold_ql_tbl], ignore_index=True),
    }


QWEN_TEXT_LORA_LEAF_NAMES = QWEN4_TEXT_LORA_LEAF_NAMES
select_qwen_text_lora_targets = select_qwen4_text_lora_targets
build_qwen_priority_device_map = build_qwen4_priority_device_map
run_qwen_dual_benchmarks = run_qwen4_dual_benchmarks


__all__ = [
    "DEFAULT_FLAGSHIP_LLM_MODEL",
    "DEFAULT_MID_LLM_MODEL",
    "DEFAULT_SMALL_LLM_MODEL",
    "LLM_INT8_SKIP_MODULES",
    "QWEN4_TEXT_LORA_LEAF_NAMES",
    "QWEN_TEXT_LORA_LEAF_NAMES",
    "build_causal_json_sft_batch",
    "build_max_memory_map",
    "build_qwen4_priority_device_map",
    "build_qwen_priority_device_map",
    "compute_causal_sft_loss",
    "compute_yes_no_log_odds",
    "cuda_total_memory_gib",
    "detect_model_loader_kind",
    "format_faa_target_json",
    "format_non_thinking_prompt",
    "load_quantized_or_bf16_lora_model",
    "require_cuda_and_download_flag",
    "resolve_hf_model_revision",
    "run_qwen4_dual_benchmarks",
    "run_qwen_dual_benchmarks",
    "select_default_llm_for_vram",
    "select_qwen4_text_lora_targets",
    "select_qwen_text_lora_targets",
]
