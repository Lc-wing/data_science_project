"""Deep learning & LLM modules: 3D ST-GATv2, Chronos-2, DeBERTa-v3, Qwen4-35B-A3B QLoRA & fusion."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES: frozenset[str] = frozenset(
    {
        "chronos_runner",
        "datasets",
        "deberta_faa",
        "fusion",
        "qlora_llm",
        "st_gat",
    }
)

__all__ = sorted(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
