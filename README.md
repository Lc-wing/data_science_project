# data_science_project

CS482 data science project. Four plans are implemented here, each in its own folder with its own code, data, outputs, tests, notebooks, report, and `uv` environment.

| Folder | Plan | Status |
| --- | --- | --- |
| [`plan_5_spatial_equity/`](plan_5_spatial_equity/README.md) | [Plan 5](plans/plan_5_macao_facilities_ev_graph_dl.md): spatial equity of Macao public facilities and EV charging (`macao_equity`) | Phase A frozen, Phase B run, CS482 report built |
| [`plan_2_tourism_hotel/`](plan_2_tourism_hotel/README.md) | [Plan 2](plans/plan_2_macao_tourism_hotel_multivariate_dl.md): post-pandemic visitor mix and hotel occupancy by star tier (`macao_tourism`) | Phase A frozen, backtest complete, CS482 Phase A draft built |
| [`plan_6_stock_volatility/`](plan_6_stock_volatility/README.md) | [Plan 6](plans/plan_6_stock_volatility_news_llm.md): US equity volatility and downside tail-risk forecasting with corporate events and LLM (`stock_volatility`) | Unified 5-section architecture (`ingest/`, `panel/`, `analysis/` + `analysis/dl/`, `evaluation.py`, `report.py`), Colab L4 GPU DL/LLM run (`PatchTST`, `Chronos`, `FinBERT`, `google/gemma-4-12B-it` 4-bit QLoRA), final CS482 report built & audited ([`CS482_GroupX_StockVolatilityLLM.pdf`](plan_6_stock_volatility/report/CS482_GroupX_StockVolatilityLLM.pdf) & [milestone docs](plan_6_stock_volatility/docs/milestones/README.md)) |
| [`plan_7_airspace_grid/`](plan_7_airspace_grid/README.md) | [Plan 7](plans/plan_7_low_altitude_airspace_grid_llm.md): two-tier low-altitude airspace 3D route-grid prediction, LLM conflict diagnosis, and dynamic corridor management with Hengqin–Macao transfer (`airspace_grid`) | Unified 5-section architecture (`ingest/`, `grid/`, `analysis/` + `analysis/dl/`, `evaluation.py`, `figures.py`, `report.py`), RTX PRO 6000 (`96 GB`) Pass-2 GPU run complete (`3D ST-GATv2 1M/10M`, `Chronos-2`, `DeBERTa-v3-base`, `Qwen/Qwen3.8-27B` 4-bit QLoRA, Val OOF Meta-Fusion, `P2-GPU`), final CS482 report built & audited ([`CS482_GroupX_LowAltitudeAirspaceGrid.pdf`](plan_7_airspace_grid/report/CS482_GroupX_LowAltitudeAirspaceGrid.pdf), `9/9 GATES PASSED`) |

Shared material stays at the repository root:

- `plans/` holds the four implemented plans (`plan_2`, `plan_5`, `plan_6`, `plan_7`), the master CS482 requirements (`plans/00_project_requirements.md`), and the review report (`plans/00_review_report.md`) whose constraints all implementations follow.
- `.gitignore` covers all plan folders (each plan folder also keeps its own `.gitignore` for plan-specific caches and local build artifacts).

## Working in one plan

Each plan folder is a separate `uv` project. Change into the folder first; every command and every relative path in that folder's documents starts there.

```bash
cd plan_5_spatial_equity      # or plan_2_tourism_hotel, plan_6_stock_volatility, plan_7_airspace_grid
uv sync --all-groups
export MPLBACKEND=Agg
uv run pytest
uv run ruff check .
```

Plans 2, 5, 6, and 7 also need `pdflatex`, `bibtex` (Plans 5, 6, and 7), and Poppler (`pdfinfo`, `pdftotext`) to build and audit their CS482 PDF reports. See `plan_5_spatial_equity/TEST_READY.md` for Plan 5's report-check toolchain.
