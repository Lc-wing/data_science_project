#!/usr/bin/env bash
# Launch a Colab-compatible Jupyter Local Runtime over SSH on a rented NVIDIA RTX PRO 6000 (96 GB).
# Automatically detects Blackwell sm_120 / CUDA < 12.8, installs cu128 PyTorch + tiktoken +
# transformers with qwen4_moe support + peft + bitsandbytes + chronos-forecasting +
# jupyter_http_over_ws, and prints the exact laptop SSH tunnel command & Colab token URL.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PLAN_ROOT}"

PORT="${COLAB_SSH_PORT:-8888}"
SSH_EXTERNAL_PORT="${REMOTE_SSH_PORT:-22}"
REMOTE_USER="$(whoami)"
REMOTE_HOST="${REMOTE_PUBLIC_HOST:-$(hostname -I 2>/dev/null | awk '{print $1}' || echo '<REMOTE_GPU_IP>')}"

echo "========================================================================"
echo "[Plan 7 Colab-SSH] Bootstrapping NVIDIA RTX PRO 6000 (96 GB) Environment"
echo "Working directory: ${PLAN_ROOT}"
echo "========================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
else
    echo "ERROR: nvidia-smi not found. Run this script on the remote NVIDIA GPU server." >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"

# 1. Detect Blackwell sm_120 or CUDA < 12.8 and install PyTorch cu128 wheels when required
NEED_CU128="$("${PYTHON_BIN}" - <<'PY'
import sys
try:
    import torch
    if not torch.cuda.is_available():
        print("1")
        sys.exit(0)
    major, minor = torch.cuda.get_device_capability(0)
    cuda_ver = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
    arch_list = getattr(torch.cuda, "get_arch_list", lambda: [])()
    if (major, minor) >= (12, 0) and ("sm_120" not in " ".join(arch_list) or cuda_ver < (12, 8)):
        print("1")
    elif cuda_ver < (12, 8):
        print("1")
    else:
        print("0")
except Exception:
    print("1")
PY
)"

if [[ "${NEED_CU128}" == "1" ]]; then
    echo "[Plan 7 Colab-SSH] Installing PyTorch with CUDA 12.8 (Blackwell sm_120 support)..."
    "${PYTHON_BIN}" -m pip install --upgrade torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu128
fi

# 2. Install tiktoken (required by Qwen4 encoding_qwen4.py), DL/QLoRA stack, and Colab WebSocket
echo "[Plan 7 Colab-SSH] Installing tiktoken, QLoRA, Chronos-2, and Jupyter Colab WebSocket stack..."
"${PYTHON_BIN}" -m pip install -U \
    tiktoken \
    peft \
    "bitsandbytes>=0.45.5" \
    accelerate \
    huggingface_hub \
    safetensors \
    sentencepiece \
    protobuf \
    chronos-forecasting \
    jupyterlab \
    notebook \
    jupyter_http_over_ws \
    psutil

# Separately attempt PyPI transformers>=5.26.0; auto-upgrade from Hugging Face git if 5.26.0.dev0
"${PYTHON_BIN}" -m pip install -U "transformers>=5.26.0" >/dev/null 2>&1 || true
if ! "${PYTHON_BIN}" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" >/dev/null 2>&1; then
    echo "[Plan 7 Colab-SSH] PyPI transformers lacks 'qwen4_moe'; upgrading from huggingface/transformers git..."
    "${PYTHON_BIN}" -m pip install -U "git+https://github.com/huggingface/transformers.git"
fi

# Install core tabular/spatial runtime dependencies and editable airspace_grid package
"${PYTHON_BIN}" -m pip install -U \
    "pandas>=2.2,<3.0" "numpy>=2.0" "scipy>=1.14" "statsmodels>=0.14" \
    "scikit-learn>=1.5" "lightgbm>=4.5" "shap>=0.46" "pyarrow>=18.0" \
    "geopandas>=1.0" "shapely>=2.0" "pyproj>=3.6" "pyogrio>=0.10" \
    "h3>=4.0" "libpysal>=4.12" "esda>=2.6" "networkx>=3.3" \
    "matplotlib>=3.9" "seaborn>=0.13" "pypdf>=5.0"
"${PYTHON_BIN}" -m pip install -e "${PLAN_ROOT}" --no-deps

# Enable jupyter_http_over_ws extension when using classic jupyter server hooks
jupyter server extension enable --py jupyter_http_over_ws >/dev/null 2>&1 || true

if [[ -z "${JUPYTER_TOKEN:-}" ]]; then
    JUPYTER_TOKEN="$("${PYTHON_BIN}" -c 'import secrets; print(secrets.token_hex(20))')"
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MPLBACKEND="Agg"

echo ""
echo "========================================================================"
echo "STEP 1 (Run on your LOCAL laptop terminal to open the SSH tunnel):"
echo "  ssh -N -L ${PORT}:127.0.0.1:${PORT} -p ${SSH_EXTERNAL_PORT} ${REMOTE_USER}@${REMOTE_HOST}"
echo ""
echo "STEP 2 (Paste into Google Colab -> 'Connect to a local runtime' Backend URL):"
echo "  http://127.0.0.1:${PORT}/?token=${JUPYTER_TOKEN}"
echo ""
echo "STEP 3 (Open notebook in Colab):"
echo "  plan_7_airspace_grid/notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb"
echo "========================================================================"
echo ""

exec "${PYTHON_BIN}" -m jupyter lab \
    --ServerApp.allow_origin='https://colab.research.google.com' \
    --ServerApp.allow_remote_access=True \
    --ServerApp.port_retries=0 \
    --ServerApp.token="${JUPYTER_TOKEN}" \
    --ip=127.0.0.1 \
    --port="${PORT}" \
    --no-browser
