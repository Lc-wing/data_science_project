"""Qwen/Qwen4-35B-A3B (35B MoE / 3B Active) Zero-Shot & QLoRA Engine for FAA & 3D UTM Briefings."""

from __future__ import annotations

import gc
import inspect
import math
import re
import time
from collections.abc import Callable, Sequence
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

DEFAULT_FLAGSHIP_LLM_MODEL: str = "Qwen/Qwen4-35B-A3B"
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
    "lm_head",
    "gate",
    "shared_expert_gate",
    "indexer",
    "attn_hyper_connection",
    "mlp_hyper_connection",
)


def select_default_llm_for_vram(vram_gb: float) -> str:
    """Select flagship `Qwen/Qwen4-35B-A3B` on >=42 GB GPUs (RTX PRO 6000 96 GB / A100 80 GB)."""
    v = float(vram_gb)
    if v >= 42.0:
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
    """Format chat prompt with thinking off (`reasoning_effort='off'`, `enable_thinking=False`).

    Prevents `Qwen4`'s `encoding_qwen4.py` (`tiktoken`-backed, default `reasoning_effort='high'`)
    or `Qwen3` Jinja chat templates from emitting token `248068` (`'<think>'`) first, preserving
    direct next-token `YES`/`NO` log-odds and deterministic JSON generation.
    """
    if not hasattr(tokenizer, "apply_chat_template"):
        return f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    fn = tokenizer.apply_chat_template
    desired_non_thinking = {
        "reasoning_effort": "off",
        "enable_thinking": False,
        "preserve_thinking": False,
    }
    call_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for k, v in desired_non_thinking.items():
            if has_var_kw or k in sig.parameters:
                call_kwargs[k] = v
    except (TypeError, ValueError):
        call_kwargs.update(desired_non_thinking)

    rendered: Any = None
    fallback_attempts = [
        call_kwargs,
        {
            "tokenize": False,
            "add_generation_prompt": True,
            "reasoning_effort": "off",
            "preserve_thinking": False,
        },
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
        {"tokenize": False, "add_generation_prompt": True},
    ]
    for kw in fallback_attempts:
        try:
            rendered = fn(messages, **kw)
            break
        except TypeError:
            continue

    if rendered is None:
        return user_prompt

    out_str = str(rendered)
    # Safety guard: if an older template still left an unclosed trailing `<think>`, close it cleanly
    stripped = out_str.rstrip()
    if stripped.endswith("<think>") and "</think>" not in stripped.split("<think>")[-1]:
        out_str = f"{stripped}\n\n</think>\n\n"
    return out_str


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

    Protects `96 GB` VRAM against `Qwen/Qwen4-35B-A3B`'s `113.65 GB` raw `bf16` footprint (`35B`
    MoE + `41 GB` sparse `20B` PLE n-gram table at layer 2 + `2B` `mtp.*` + `model.visual.*`).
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
            llm_int8_skip_modules=list(LLM_INT8_SKIP_MODULES),
        )
    except ImportError:
        return SimpleNamespace(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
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


def _default_peft_attacher(
    base_model: nn.Module,
    target_modules: list[str],
    *,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    is_quantized: bool,
) -> nn.Module:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    work_model = base_model
    if is_quantized:
        work_model = prepare_model_for_kbit_training(
            work_model, use_gradient_checkpointing=False
        )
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
    """Load `Qwen/Qwen4-35B-A3B` in 4-bit NF4 with `max_memory` protection & `sm_120` bf16 fallback.

    Attempts 4-bit NF4 double-quant `BitsAndBytesConfig` (`llm_int8_skip_modules` protecting
    `visual`, `mtp`, routers, `indexer`, and `hyper_connection`) with `device_map='auto'` and
    `max_memory={0: '81GiB', 'cpu': '140GiB'}`. If Blackwell `sm_120` 4-bit kernels fail on a
    `>= 76.0 GB` GPU (e.g., `96 GB` RTX PRO 6000), seamlessly falls back to native `torch.bfloat16`
    LoRA under the exact same `max_memory` budget so the `113.65 GB` checkpoint never OOMs VRAM.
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
    bnb_cfg = _build_bnb_4bit_config()

    precision_mode = "bnb_nf4_bf16"
    fallback_reason: str | None = None
    base_model: nn.Module | None = None
    is_quantized = True

    try:
        base_model = mdl_loader(
            loader_kind,
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
        )
        if probe_token_ids is not None:
            dev0 = next(base_model.parameters()).device
            with torch.no_grad():
                p_ids = probe_token_ids.to(dev0)
                _ = base_model(input_ids=p_ids, attention_mask=torch.ones_like(p_ids))
    except Exception as exc_4bit:
        base_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if float(vram_gb) < 76.0:
            raise RuntimeError(
                f"4-bit NF4 load failed for {model_id} on {vram_gb:.1f} GB GPU (< 76.0 GB bf16 "
                f"fallback threshold): {exc_4bit}"
            ) from exc_4bit

        precision_mode = "bf16_lora_fallback"
        fallback_reason = f"{type(exc_4bit).__name__}: {exc_4bit}"
        is_quantized = False
        print(
            f"[LLM] 4-bit kernel probe failed on {vram_gb:.1f} GB GPU ({fallback_reason}); "
            f"falling back to native bf16 LoRA with max_memory={max_memory}",
            flush=True,
        )
        base_model = mdl_loader(
            loader_kind,
            model_id,
            quantization_config=None,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
        )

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
    with torch.no_grad():
        for st in range(0, len(rendered_prompts), batch_size):
            batch_txt = list(rendered_prompts[st : st + batch_size])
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
            chunks.append(z.cpu().numpy())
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
    with torch.no_grad():
        for st in range(0, len(rendered_prompts), batch_size):
            batch_txt = list(rendered_prompts[st : st + batch_size])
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
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[:, in_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for txt in decoded:
                results.append(parse_faa_llm_json_output(txt))
    return results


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
    try:
        import bitsandbytes as bnb

        optimizer: torch.optim.Optimizer = bnb.optim.PagedAdamW8bit(
            trainable, lr=lr, weight_decay=0.01
        )
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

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

            if b_i % grad_accum_steps == 0 or b_i == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if b_i == 1 or b_i % 40 == 0 or b_i == n_batches:
                vram_cur = (
                    torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                )
                print(
                    f"[{tag}] Epoch {ep}/{epochs} batch {b_i}/{n_batches} ({seen}/{n_tr}) "
                    f"| loss={run_loss / max(seen, 1):.4f} | peak_vram={vram_cur:.2f} GB "
                    f"| {time.perf_counter() - t_ep:.0f}s",
                    flush=True,
                )
        epoch_losses.append(run_loss / max(seen, 1))
    return epoch_losses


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
    train_batch_size: int = 8,
    grad_accum_steps: int = 2,
    eval_batch_size: int = 24,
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

    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / 1e9)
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
    faa_tr_all = faa_incidents_df.loc[
        (faa_incidents_df["split"] == "train")
        & (~faa_incidents_df["incident_id"].astype(str).isin(holdout_gold_ids))
    ].reset_index(drop=True)
    faa_tr = _stratified_subsample_active_train(
        faa_tr_all, y_col="is_close_or_evasive", max_rows=max_train_faa, seed=seed
    )
    faa_va = faa_incidents_df.loc[faa_incidents_df["split"] == "val"].reset_index(drop=True)
    faa_te = faa_incidents_df.loc[faa_incidents_df["split"] == "test"].reset_index(drop=True)

    faa_tr_prompts = [
        format_non_thinking_prompt(tokenizer, build_faa_conflict_yes_no_prompt(r))
        for r in faa_tr.to_dict(orient="records")
    ]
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
            peft_model, tokenizer, gold_json_prompts, batch_size=max(4, eval_batch_size // 2)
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

    # Fine-tune Adapter Run A: Section 2 FAA Conflict Risk QLoRA (<= FY24_Q4 Train only)
    faa_losses = _train_yes_no_qlora_adapter(
        peft_model,
        tokenizer,
        faa_tr_prompts,
        faa_tr["is_close_or_evasive"].to_numpy(dtype=np.float32),
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=384,
        epochs=epochs,
        train_batch_size=train_batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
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
        peft_model, tokenizer, gold_json_prompts, batch_size=max(4, eval_batch_size // 2)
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

    peak_vram_gb = float(torch.cuda.max_memory_allocated() / 1e9)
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
        "faa_epoch_losses": faa_losses,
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


__all__ = [
    "DEFAULT_FLAGSHIP_LLM_MODEL",
    "DEFAULT_MID_LLM_MODEL",
    "DEFAULT_SMALL_LLM_MODEL",
    "LLM_INT8_SKIP_MODULES",
    "QWEN4_TEXT_LORA_LEAF_NAMES",
    "build_max_memory_map",
    "compute_yes_no_log_odds",
    "detect_model_loader_kind",
    "format_non_thinking_prompt",
    "load_quantized_or_bf16_lora_model",
    "require_cuda_and_download_flag",
    "resolve_hf_model_revision",
    "run_qwen4_dual_benchmarks",
    "select_default_llm_for_vram",
    "select_qwen4_text_lora_targets",
]
