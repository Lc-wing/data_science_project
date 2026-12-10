"""Plan 7: Two-tier low-altitude airspace 3D route-grid prediction, LLM diagnosis & management."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_torch = sys.modules.get("torch")
if _torch is not None and hasattr(_torch, "set_num_threads"):
    _torch.set_num_threads(1)

__version__ = "0.1.0"
__all__ = ["__version__"]
