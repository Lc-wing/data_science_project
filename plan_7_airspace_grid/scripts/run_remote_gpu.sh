#!/usr/bin/env bash
# Disconnect-proof Direct SSH / tmux launcher for Plan 7 on NVIDIA RTX PRO 6000 (96 GB).
# Bootstraps CUDA 12.8 (sm_120) + Qwen/Qwen4-35B-A3B dependencies, executes
# `scripts/05_dl_and_llm_gpu.py --allow-weight-download --resume` + `04_grid_management_and_hengqin.py`
# inside tmux, and bundles `plan7_rtx_pro6000_outputs.tar.gz` for `scp` transfer back.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PLAN_ROOT}"

FOREGROUND=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "${arg}" == "--foreground" ]]; then
        FOREGROUND=1
    else
        EXTRA_ARGS+=("${arg}")
    fi
done

TMUX_SESSION="${PLAN7_TMUX_SESSION:-plan7_rtx_pro6000}"
ARCHIVE_NAME="plan7_rtx_pro6000_outputs.tar.gz"
LOG_FILE="${PLAN_ROOT}/outputs/metrics/gpu_remote_run.log"
mkdir -p "${PLAN_ROOT}/outputs/metrics" "${PLAN_ROOT}/outputs/predictions" "${PLAN_ROOT}/outputs/tables"

if [[ "${FOREGROUND}" == "0" ]] && [[ -z "${TMUX:-}" ]] && command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
        echo "[Plan 7 Remote GPU] tmux session '${TMUX_SESSION}' is already running."
        echo "Attach with: tmux attach -t ${TMUX_SESSION}"
        echo "Tail logs  : tail -f ${LOG_FILE}"
        exit 0
    fi
    CMD_STR="bash '${SCRIPT_DIR}/run_remote_gpu.sh' --foreground"
    for a in "${EXTRA_ARGS[@]}"; do
        CMD_STR+=" $(printf '%q' "${a}")"
    done
    tmux new-session -d -s "${TMUX_SESSION}" "${CMD_STR}"
    echo "========================================================================"
    echo "[Plan 7 Remote GPU] Launched detached tmux session: ${TMUX_SESSION}"
    echo "  Monitor live : tmux attach -t ${TMUX_SESSION}"
    echo "  Stream log   : tail -f ${LOG_FILE}"
    echo "  Output bundle: ${PLAN_ROOT}/${ARCHIVE_NAME}"
    echo "========================================================================"
    exit 0
fi

{
    echo "========================================================================"
    echo "[Plan 7 Remote GPU] Starting RTX PRO 6000 Pipeline at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "========================================================================"

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "ERROR: nvidia-smi not found. Run on a CUDA GPU server." >&2
        exit 1
    fi
    nvidia-smi

    PYTHON_BIN="${PYTHON_BIN:-python3}"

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
        echo "[Plan 7 Remote GPU] Upgrading PyTorch to cu128 for Blackwell sm_120..."
        "${PYTHON_BIN}" -m pip install --upgrade torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cu128
    fi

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
        jupyter_http_over_ws \
        psutil

    "${PYTHON_BIN}" -m pip install -U "transformers>=5.26.0" >/dev/null 2>&1 || true
    if ! "${PYTHON_BIN}" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" >/dev/null 2>&1; then
        echo "[Plan 7 Remote GPU] Upgrading transformers from GitHub main for qwen4_moe support..."
        "${PYTHON_BIN}" -m pip install -U "git+https://github.com/huggingface/transformers.git"
    fi

    "${PYTHON_BIN}" -m pip install -U \
        "pandas>=2.2,<3.0" "numpy>=2.0" "scipy>=1.14" "statsmodels>=0.14" \
        "scikit-learn>=1.5" "lightgbm>=4.5" "shap>=0.46" "pyarrow>=18.0" \
        "geopandas>=1.0" "shapely>=2.0" "pyproj>=3.6" "pyogrio>=0.10" \
        "h3>=4.0" "libpysal>=4.12" "esda>=2.6" "networkx>=3.3" \
        "matplotlib>=3.9" "seaborn>=0.13" "pypdf>=5.0"
    "${PYTHON_BIN}" -m pip install -e "${PLAN_ROOT}" --no-deps

    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
    export MPLBACKEND="Agg"
    export OMP_NUM_THREADS="1"
    export OPENBLAS_NUM_THREADS="1"
    export MKL_NUM_THREADS="1"

    echo "[Plan 7 Remote GPU] Running 05_dl_and_llm_gpu.py --allow-weight-download --resume..."
    "${PYTHON_BIN}" scripts/05_dl_and_llm_gpu.py --allow-weight-download --resume "${EXTRA_ARGS[@]}"

    echo "[Plan 7 Remote GPU] Updating P2-GPU counterfactual 3D corridor management Pareto results..."
    "${PYTHON_BIN}" scripts/04_grid_management_and_hengqin.py

    echo "[Plan 7 Remote GPU] Packaging ${ARCHIVE_NAME}..."
    tar -czf "${PLAN_ROOT}/${ARCHIVE_NAME}" \
        outputs/predictions \
        outputs/metrics \
        outputs/tables

    echo "========================================================================"
    echo "[Plan 7 Remote GPU] COMPLETE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Download archive to local workspace with:"
    echo "  scp -P <SSH_PORT> $(whoami)@<REMOTE_HOST>:${PLAN_ROOT}/${ARCHIVE_NAME} ."
    echo "Then extract inside plan_7_airspace_grid/:"
    echo "  tar -xzf ${ARCHIVE_NAME} && uv run python scripts/06_build_report.py --require-gpu-results"
    echo "========================================================================"
} 2>&1 | tee -a "${LOG_FILE}"
