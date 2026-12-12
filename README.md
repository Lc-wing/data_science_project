# Predicting and Managing Low-Altitude Airspace Route Grids

**CS482 Data Science — Group 7 Final Project**

This repository contains the reproducible code, frozen datasets, empirical outputs, automated test suite, and LaTeX report for our study on low-altitude airspace 3D route-grid prediction, conflict diagnosis, and dynamic corridor management, with a parametric stress-test transfer to the Hengqin–Macao cross-border corridor.

## Final Report & Verification Artifacts

- **Final PDF report**: [`plan_7_airspace_grid/report/CS482_Group7_LowAltitudeAirspaceGrid.pdf`](plan_7_airspace_grid/report/CS482_Group7_LowAltitudeAirspaceGrid.pdf)
- **Automated 9-gate audit**: [`plan_7_airspace_grid/report/report_audit.md`](plan_7_airspace_grid/report/report_audit.md) (`PASS — 9/9 GATES PASSED`, 100% numeric claims traced)
- **Frozen dataset manifest (SHA-256)**: [`plan_7_airspace_grid/data/frozen/FREEZE_MANIFEST.json`](plan_7_airspace_grid/data/frozen/FREEZE_MANIFEST.json) & [`data_dictionary.md`](plan_7_airspace_grid/data/frozen/data_dictionary.md)
- **GPU provenance metadata**: [`plan_7_airspace_grid/outputs/metrics/gpu_run_metadata.json`](plan_7_airspace_grid/outputs/metrics/gpu_run_metadata.json)

## Repository Structure

```text
.
├── README.md
└── plan_7_airspace_grid/
    ├── README.md                     # Detailed pipeline & reproduction instructions
    ├── pyproject.toml / uv.lock      # Locked Python 3.11+ environment
    ├── data/
    │   ├── frozen/                   # SHA-256-sealed grids, panels & 240-row gold audit set
    │   └── raw/data_provenance.json  # Raw data source URLs & checksums
    ├── src/airspace_grid/            # Core library (ingest, grid, econometrics, ML/DL/LLM, management, report)
    ├── scripts/                      # Numbered pipeline scripts (01–06) & GPU launchers
    ├── notebooks/                    # Remote GPU execution notebook
    ├── outputs/
    │   ├── figures/                  # Publication figures (300-DPI PNG & vector PDF)
    │   ├── metrics/                  # JSON metrics, statistical tests & GPU run metadata
    │   ├── predictions/              # Out-of-sample Val/Test prediction parquets
    │   └── tables/                   # Benchmark, management Pareto & Hengqin summary tables
    ├── report/                       # LaTeX source, bibliography, compiled PDF & 9-gate audit
    └── tests/                        # Offline unit & regression test suite
```

## Summary of Key Results

All predictive models use a unified Poisson deviance floor (`1e-6`), chronological Train/Val/Test splits, day-block bootstrap 95% confidence intervals, and Holm-adjusted Harvey–Leybourne–Newbold Diebold–Mariano tests.

| Study component | Main empirical / simulation finding |
| --- | --- |
| **Static airspace (H1a)** | FAA LAANC ceiling cliffs are spatially clustered (pooled Moran's *I* = 0.624, *p* = 0.001), yet the ceiling-cliff index shows no association with severe or close/evasive sighting counts (`p_Holm = 1.000`). Higher zero-ceiling share is associated with fewer close/evasive reports (IRR 0.889, `p_Holm < 0.001`). |
| **Weather & traffic coupling (H1b)** | In the KBTP 3D terminal grid (TrajAir + 5-min ASOS), neighbour inflow is positively associated with traffic flow (IRR 1.232), while gust excess is associated with *lower* flow (IRR 0.822, `p_Holm < 0.001`, consistent with flight deferral). |
| **Forecasting benchmark (H2)** | On the full KBTP Test grid, `3D ST-GATv2 (10M)` achieves the lowest flow Poisson deviance (`0.1850` vs. LightGBM `0.2074`, Panel GLM `0.2139`, Persistence `0.8643`; `p_Holm < 0.001`), but its nominal 80% interval severely under-covers active corridors (`0.113` vs. zero-shot `Chronos-2` `0.858`). Val OOF Meta-Fusion (combining LightGBM, ST-GATv2, and `Qwen/Qwen3.8-27B` QLoRA) attains the highest hazard PR-AUC point estimate (`0.186`), though its Brier improvement over LightGBM is not statistically significant (`p_Holm = 0.107`). |
| **Simulated management (H3)** | Replaying 1,610 historical KBTP Test tracks (16 active days), forecast-triggered dynamic management reduces *simulated* 60-second same-voxel co-occupancy by **88.1%** (`P2-LGBM`: 80 vs. 670 slots) and **90.6%** (`P2-GPU`: 63 slots), versus **22.2%** for static caps (`P1`: 521 slots), with explicit trade-offs: `P2-LGBM` / `P2-GPU` leave 778 / 579 overloaded cell-windows (vs. 405 under `P1`), ~10% detour, and 14.0 s mean delay across all flights (the 14.3% of held flights wait 98.3 s on average, max 180 s). |
| **Hengqin–Macao transfer** | Parametric stress testing of 477 spatially screened 3D H3 cells shows vertical corridor splitting increases simulated winter-monsoon p90 capacity by **126.6%** and reduces conflict stress by **73.0%** in the 15-hexagon cross-border corridor. At summer-typhoon p99 gusts, 100% of corridor hexagons trigger the model's curtailment condition (retaining 4.31 simulated slots per 15 min); operational suspension remains a policy option requiring local validation. |

## Environment Setup & Quick Verification

All Python dependencies are locked inside `plan_7_airspace_grid/` via `uv`:

```bash
cd plan_7_airspace_grid
uv sync --all-groups
export MPLBACKEND=Agg

# 1. Verify cryptographic integrity of frozen datasets (SHA-256)
uv run python scripts/02_build_grids_and_freeze.py --check

# 2. Run code quality checks & full offline test suite
uv run ruff check .
uv run pytest -v

# 3. Rebuild figures, compile the LaTeX PDF, and re-run the 9-gate audit
#    (requires pdflatex, bibtex, pdfinfo, pdftotext)
uv run python scripts/06_build_report.py --require-gpu-results
```

See [`plan_7_airspace_grid/README.md`](plan_7_airspace_grid/README.md) for full end-to-end CPU and optional GPU reproduction commands.

## Team & Declarations

**CS482 Group 7**:
- **Changshuo Li** (Leader, `1240000787`) — project coordination, 3D grids & SHA-256 freeze, DL/LLM GPU pipeline, Val OOF meta-fusion, and automated 9-gate audit
- **Mingyang Wu** (`1240014957`) — multi-source data acquisition, FAA narrative parser & 240-row gold audit, spatial/panel econometrics, Figure 1, and Table 1
- **Yanmao Jiang** (`1240033328`) — LightGBM/TreeSHAP & calibration, counterfactual 3D corridor management engine, Hengqin–Macao transfer, Figure 2, and manuscript review

**AI Usage & Provenance Statement**: Consistent with Page 8 of the final report, the Antigravity coding agent (Google Gemini) assisted with code drafting, debugging, unit tests, LaTeX formatting, and language editing, and OpenAI ChatGPT/Codex assisted with independent technical review of scoring floors, trade-off framing, and claim boundaries. `Qwen/Qwen3.8-27B`, `DeBERTa-v3-base`, and `Chronos-2` are evaluated *analysis models* studied in the experiments, not authoring tools. Deep-learning and LLM stages ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition (logged in `outputs/metrics/gpu_run_metadata.json`). Group 7 members reviewed and verified all code, outputs, tables, and claims, and take full responsibility for academic integrity.
