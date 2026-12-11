# Remote NVIDIA RTX PRO 6000 (96 GB) Execution & Colab-SSH Operational Guide (`Plan 7`)

This guide covers all three disconnect-proof workflows for running Step `05` (`3D ST-GATv2` `1M` & `10M` 5-seed ensembles, `Chronos-2` & `Chronos-Bolt-Base`, `microsoft/deberta-v3-base`, and flagship **`Qwen/Qwen3.8-27B`** Zero-Shot + QLoRA + 4-block `Val` OOF Meta-Fusion) on a rented **NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, `sm_120`, CUDA `12.8+`)**.

---

## 1. Architecture & Memory Safeguards on RTX PRO 6000 (`96 GB`)

1. **Blackwell `sm_120` & `qwen3_5` Auto-Bootstrap**:
   - Both [`scripts/start_colab_ssh_runtime.sh`](scripts/start_colab_ssh_runtime.sh) and [`scripts/run_remote_gpu.sh`](scripts/run_remote_gpu.sh) detect Blackwell `sm_120` / CUDA `< 12.8` and automatically install PyTorch `cu128` wheels (`https://download.pytorch.org/whl/cu128`), `tiktoken`, `bitsandbytes>=0.45.5`, `peft`, `accelerate`, and `chronos-forecasting`.
   - Both scripts verify `assert 'qwen3_5' in CONFIG_MAPPING` and automatically upgrade `transformers` from `git+https://github.com/huggingface/transformers.git` whenever the PyPI release lacks native `qwen3_5` (`transformers>=5.8.0`).
2. **`Qwen/Qwen3.8-27B` (`27B` Dense Hybrid Attention) `max_memory` & VRAM Protection**:
   - `Qwen/Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`, `model_type="qwen3_5"`) stacks `64` dense text layers (`3 × Gated DeltaNet linear_attention` + `1 × Qwen3.5 full_attention`, `55.56 GB` BF16 across 18 shards) plus `model.visual` blocks and ignored `mtp.*` keys. Under 4-bit NF4 double quantization, static weights occupy ~`18–19 GiB` VRAM with large headroom on an RTX PRO 6000 (`96 GB`), and `OOM` micro-batch halving guards evaluation/generation.
   - `load_quantized_or_bf16_lora_model` builds an explicit `build_qwen4_priority_device_map` (`build_qwen_priority_device_map`, pinning `model.visual` to `"cpu"`, filtering loader-ignored `mtp.*` weights, and placing all `64` `model.language_model.layers.*` on GPU `0`) paired with `max_memory={0: "81GiB", "cpu": "140GiB"}`, `llm_int8_enable_fp32_cpu_offload=True`, and `llm_int8_skip_modules=["visual", "mtp", "ple_ngram_embed", "lm_head", "gate", "shared_expert_gate", "indexer", "attn_hyper_connection", "mlp_hyper_connection"]` (using `eval_batch_size=8`, completion-only sliced SFT loss with `logits_to_keep`, and `use_cache=True` JSON decoding).
   - `format_non_thinking_prompt` passes `enable_thinking=False` and `preserve_thinking=False` (skipping `reasoning_effort` on Jinja templates like `Qwen3.5/Qwen3.8` that reject `"off"`, while retaining `reasoning_effort="off"` for `Qwen4`) so `<think>` never hijacks single-token `YES`/`NO` log-odds.
   - `select_qwen4_text_lora_targets` (`select_qwen_text_lora_targets`) attaches LoRA (`r=16, lora_alpha=32, lora_dropout=0.05`) strictly to text `nn.Linear` projections inside `model.language_model.layers.*`, excluding `visual`, `mtp`, 3D packed weights, and `lm_head`.

---

## 2. Mode A — Google Colab *Connect to a Local Runtime* over SSH Tunnel

Use **Mode A** if you want interactive Google Colab notebook cells backed directly by your rented RTX PRO 6000 (`96 GB`):

1. **On the remote RTX PRO 6000 server**:
   ```bash
   git clone --branch feat/plan-7-airspace-grid https://github.com/Lc-wing/data_science_project.git
   cd data_science_project/plan_7_airspace_grid
   bash scripts/start_colab_ssh_runtime.sh
   ```
2. **On your local laptop terminal**, run the exact SSH port-forwarding command printed by the script:
   ```bash
   ssh -N -L 8888:127.0.0.1:8888 -p <SSH_PORT> <USER>@<REMOTE_GPU_IP>
   ```
3. **In Google Colab**:
   - Open [`notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb`](notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb).
   - Click the top-right runtime selector -> **Connect to a local runtime** -> paste the printed `http://127.0.0.1:8888/?token=...` URL -> click **Connect**.
   - Run **Cells 1–4** (`Mode A`). All checkpoints stream immediately to `outputs/` with `--resume` support.

---

## 3. Mode B — Disconnect-Proof Direct SSH + `tmux` One-Command Batch Run (Fastest)

Use **Mode B** to run completely headless on the rented RTX PRO 6000 without keeping any browser tab open:

1. **SSH into the remote RTX PRO 6000 and launch `run_remote_gpu.sh`**:
   ```bash
   cd ~/data_science_project/plan_7_airspace_grid
   git pull origin feat/plan-7-airspace-grid
   bash scripts/run_remote_gpu.sh
   ```
   - Automatically starts detached `tmux` session `plan7_rtx_pro6000` (monitor anytime via `tmux attach -t plan7_rtx_pro6000` or `tail -f outputs/metrics/gpu_remote_run.log`).
   - Runs `scripts/05_dl_and_llm_gpu.py --allow-weight-download --resume`, updates `P2-GPU` management Pareto results (`scripts/04_grid_management_and_hengqin.py`), and creates **`plan7_rtx_pro6000_outputs.tar.gz`**.

2. **Pull `plan7_rtx_pro6000_outputs.tar.gz` back to your local workspace and compile the final audited PDF**:
   ```bash
   # From plan_7_airspace_grid/ on your local machine:
   scp -P <SSH_PORT> <USER>@<REMOTE_GPU_IP>:~/data_science_project/plan_7_airspace_grid/plan7_rtx_pro6000_outputs.tar.gz .
   tar -xzf plan7_rtx_pro6000_outputs.tar.gz
   uv run python scripts/04_grid_management_and_hengqin.py
   uv run python scripts/06_build_report.py --require-gpu-results
   uv run pytest -v
   ```

---

## 4. Mode C — Hosted CPU Colab SSH Bridge

If you only have a CPU-only hosted Colab browser session open, configure `PLAN7_SSH_HOST` and `PLAN7_SSH_PORT` in **Cell 5 (`Mode B`)** of [`notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb`](notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb) to dispatch `run_remote_gpu.sh` over SSH and retrieve `plan7_rtx_pro6000_outputs.tar.gz`.
