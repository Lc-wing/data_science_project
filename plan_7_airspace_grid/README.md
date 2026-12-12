# Low-Altitude Airspace 3D Route-Grid Prediction & Corridor Management (`airspace_grid`)

Core implementation and reproducible artifacts for the CS482 Group 7 final project, integrating:
1. **Static airspace & sightings (Layer 1)**: FAA UAS Facility Maps (LAANC, 925 airports, 380,999 cells) and FY20–FY26 FAA UAS Sightings (10,405 incidents, with a non-leaky pre-outcome parser and a manually audited 240-row gold benchmark).
2. **Terminal 3D traffic & weather (Layer 2)**: CMU TrajAir 111-day 3D ADS-B trajectories at KBTP paired with 5-minute KBTP ASOS/METAR observations, voxelized into a 3D route grid (`321,640` Test cell-windows across 16 active days).
3. **Cross-border transfer (Layer 3)**: Hengqin–Macao H3 resolution-8 two-tier governance grid (`VMMC` control zone + Cotai–Hengqin Port cross-border corridor) stress-tested under Open-Meteo synoptic hourly wind reanalysis and OSM building footprints.

## Directory Layout

- `src/airspace_grid/`
  - `ingest/`: Multi-source downloaders, gap audit, and provenance tracking (`FAA`, `TrajAir`, `ASOS`, `OSM`, `Open-Meteo`).
  - `grid/`: Non-leaky FAA narrative parser, 3D airborne voxelizer, Hengqin–Macao H3 grid builder, and SHA-256 freeze manifest verifier.
  - `analysis/`: Spatial Moran's *I* and airport-clustered NB/logit GLMs (`H1a`), cell-FE Poisson QMLE with Driscoll–Kraay SEs (`H1b`), calibrated LightGBM + TreeSHAP + HLN-DM tests (`H2`), counterfactual 3D A* rerouting and slot-holding Pareto engine (`H3`), and Hengqin–Macao stress-test transfer.
  - `analysis/dl/`: GPU modeling suite — `3D ST-GATv2` (`1M`/`10M`, 5 seeds), `Chronos-2` & `Chronos-Bolt-Base`, `microsoft/deberta-v3-base`, `Qwen/Qwen3.8-27B` 4-bit QLoRA, and 4-block Val OOF Meta-Fusion.
  - `evaluation.py`, `figures.py`, `report.py`: Unified Poisson deviance floor (`1e-6`), 300-DPI figure generators, LaTeX compiler, and automated 9-gate audit.
- `data/frozen/`: SHA-256-locked Parquet/GPKG/CSV inputs, [`FREEZE_MANIFEST.json`](data/frozen/FREEZE_MANIFEST.json), and [`data_dictionary.md`](data/frozen/data_dictionary.md).
- `outputs/`: Committed empirical metrics (`outputs/metrics/`), summary tables (`outputs/tables/`), publication figures (`outputs/figures/`), and out-of-sample predictions (`outputs/predictions/`).
- `report/`: [`CS482_Group7_LowAltitudeAirspaceGrid.pdf`](report/CS482_Group7_LowAltitudeAirspaceGrid.pdf), [`report.tex`](report/report.tex), [`references.bib`](report/references.bib), and [`report_audit.md`](report/report_audit.md).
- `scripts/` & `notebooks/`: Numbered pipeline scripts (`01`–`06`), `run_cpu_pipeline.py`, GPU shell launchers, and `notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb`.
- `tests/`: Offline unit and regression test suite (`pytest`).

## Quick Verification

```bash
uv sync --all-groups
export MPLBACKEND=Agg

# Verify frozen data checksums (12 SHA-256-locked artifacts)
uv run python scripts/02_build_grids_and_freeze.py --check

# Run linter and offline test suite
uv run ruff check .
uv run pytest -v
```

## Reproducing the Analysis & Report

### 1. Re-run statistical, ML, management, and report stages on frozen data (CPU)

```bash
export MPLBACKEND=Agg
uv run python scripts/03_statistical_and_ml_analysis.py
uv run python scripts/04_grid_management_and_hengqin.py
uv run python scripts/06_build_report.py --require-gpu-results
```

Building the PDF requires `pdflatex`, `bibtex`, and Poppler (`pdfinfo`, `pdftotext`). Script `06_build_report.py` regenerates Figures 1–2, compiles `report/CS482_Group7_LowAltitudeAirspaceGrid.pdf`, and writes `report/report_audit.md` verifying all 9 submission gates (layout, page budget, zero overfull boxes, 100% programmatic claim traceability, non-causal wording, freeze integrity, and GPU provenance).

To run the full CPU pipeline from cached raw data (without GPU outputs, producing a watermarked CPU preview):

```bash
uv run python scripts/run_cpu_pipeline.py --skip-download
```

### 2. Re-running Deep Learning & LLM Stages (Optional, CUDA GPU)

The committed GPU predictions and metrics (`outputs/metrics/gpu_run_metadata.json`, `outputs/tables/table2_gpu_ablation.csv`, `outputs/tables/faa_nlp_benchmark_gpu.csv`, `outputs/predictions/gpu_fused_*.parquet`) were generated on an **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)** running `3D ST-GATv2 (1M/10M)`, `Chronos-2`, `Chronos-Bolt-Base`, `DeBERTa-v3-base`, `Qwen/Qwen3.8-27B` (Zero-Shot & 4-bit QLoRA), and Val OOF Meta-Fusion.

To reproduce on a CUDA GPU with sufficient VRAM (requires explicit weight-download consent):

```bash
# Direct CLI (supports --resume and --routes to select individual stages)
uv run python scripts/05_dl_and_llm_gpu.py --allow-weight-download --resume

# Or detached tmux wrapper on a remote Linux GPU server
bash scripts/run_remote_gpu.sh
```

After Stage 05 finishes, re-run Stages `04` and `06` above to refresh `P2-GPU` management metrics and the final audited PDF.
