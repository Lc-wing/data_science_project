# Plan 7 — Low-Altitude Airspace 3D Route-Grid Prediction, LLM Diagnosis & Corridor Management (`airspace_grid`)

Unified 5-section CS482 Data Science project combining **FAA UASFM / LAANC** ceiling grids and **FY20–FY26 FAA UAS Sightings** with **CMU TrajAir** 111-day 3D ADS-B trajectories + 5-minute KBTP ASOS/METAR weather, plus a two-tier **Hengqin–Macao (`VMMC` + Cotai–Hengqin Port)** cross-border low-altitude corridor transfer stress test using **Open-Meteo** synoptic hourly reanalysis and OSM buildings.

## Directory Layout

- `src/airspace_grid/ingest/`: FAA UASFM, FAA UAS Sightings (gap audit), CMU TrajAir + KBTP ASOS, Hengqin–Macao OSM/Open-Meteo ingest.
- `src/airspace_grid/grid/`: Non-leaky FAA narrative parser + manually audited 240-row gold set, airborne 3D voxelizer, H3 resolution-8 Hengqin–Macao grid, and SHA-256 freeze manifest (`data/frozen/FREEZE_MANIFEST.json`).
- `src/airspace_grid/analysis/`: `H1a` Moran's $I$ / NB & logit GLMs, `H1b` cell-FE Poisson QMLE + Driscoll–Kraay, `H2` calibrated LightGBM + TreeSHAP + HLN-DM tests, `H3` counterfactual 3D A* rerouting + slot-holding Pareto engine, Hengqin–Macao transfer, and `analysis/dl/` (`3D ST-GATv2 1M/10M`, `Chronos-2`, `DeBERTa-v3-base`, `Qwen/Qwen3.8-27B` QLoRA/bf16-LoRA, Val OOF Meta-Fusion).
- `src/airspace_grid/{figures.py,report.py}`: 300-DPI PNG + vector PDF figures, unified 5-section CS482 LaTeX compiler (`report/CS482_Group6_LowAltitudeAirspaceGrid.pdf`), and automated 9-gate audit (`report/report_audit.md`).
- `scripts/`: Numbered pipeline scripts `01`–`06`, `run_cpu_pipeline.py`, `start_colab_ssh_runtime.sh`, and `run_remote_gpu.sh`.
- `notebooks/dl_llm_rtx_pro6000_colab_ssh.ipynb` & `REMOTE_GPU_SSH_GUIDE.md`: Turnkey remote NVIDIA RTX PRO 6000 (96 GB) execution over Colab SSH Local Runtime or SSH `tmux`.

## Pass 1 — Local CPU Pipeline & Offline Tests

```bash
cd plan_7_airspace_grid
uv sync --all-groups
export MPLBACKEND=Agg
uv run ruff check .
uv run pytest -v
uv run python scripts/run_cpu_pipeline.py --skip-download
```

## Pass 2 — Remote RTX PRO 6000 (`96 GB`) GPU Run & Final Submission PDF

See [`REMOTE_GPU_SSH_GUIDE.md`](REMOTE_GPU_SSH_GUIDE.md) for Mode A (Colab SSH Local Runtime) and Mode B (Direct SSH `tmux` via `bash scripts/run_remote_gpu.sh`). After syncing remote GPU outputs (`outputs/metrics/gpu_*`, `outputs/tables/table2_gpu_ablation.csv`, `outputs/tables/faa_nlp_benchmark_gpu.csv`, `outputs/predictions/gpu_fused_*`) back to this folder:

```bash
uv run python scripts/04_grid_management_and_hengqin.py
uv run python scripts/06_build_report.py --require-gpu-results
uv run pytest -v
```

Confirm `report/report_audit.md` reports **`PASS (9/9 GATES PASSED — final submission ready)`** with Group 6 members (`Changshuo Li 1240000787`, `Mingyang Wu 1240014957`, `Yanmao Jiang 1240033328`) populated on the cover and Contribution Statement, and upload `CS482_Group6_LowAltitudeAirspaceGrid.pdf` to Moodle before **Tuesday, 15 December 2026, 11:59 PM (UTC+8)**.
