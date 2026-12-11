# CS482 Plan 7 — Unified 5-Section Report: Automated 9-Gate Audit

- Verdict: **PASS (9/9 GATES PASSED — final submission ready)**
- Mode: FINAL (GPU results integrated)
- Generated (UTC): `2026-12-11T13:43:58+00:00`
- PDF: `report/CS482_GroupX_LowAltitudeAirspaceGrid.pdf` (497,515 bytes)
- Main-text length: `4.70` A4 pages (limit 3.0-5.0, target 4.5-4.8)
- Numeric claims traced: `217` used in the report (registry size 294)

## Gates

| Gate | Check | Status | Detail |
| --- | --- | --- | --- |
| Gate 1 | Main-text page budget (3.0-5.0 A4 pages; target 4.5-4.8) | **PASS** | main_text_pages=4.70 (end on Arabic page 5, last-page fill 0.70); References on PDF page 7; target 4.5-4.8, limit [3.0, 5.0] |
| Gate 2 | Single-column 11pt, onehalfspacing, A4 media box | **PASS** | 11pt/onehalfspacing/single-column=True; non-A4 pages=none (8 pages, 595.28x841.89 pt) |
| Gate 3 | Five required CS482 sections, non-empty, no phase split | **PASS** | sections=['Research Question', 'Data Collection and Preparation', 'Data Analysis', 'Method Evaluation', 'Results and Discussion']; words per section=[247, 449, 660, 685, 535]; phase A/B hits=0 |
| Gate 4 | Cover page, References, Contribution Statement, AI Usage Declaration outside count | **PASS** | cover with names/IDs=True; back matter after main text=True; back matter leaking into main text=False |
| Gate 5 | No unresolved citations/references or clipping overfull boxes | **PASS** | undefined refs/cites=0; '??' in PDF=False; overfull hboxes >1pt=0 (max 0.00pt) |
| Gate 6 | 100% numeric claims traced to outputs/metrics & outputs/tables | **PASS** | traced 217/217 numeric claims (100% required); untraced template literals=none; source mismatches=0; claims missing from PDF text=none |
| Gate 7 | Non-causal wording & Open-Meteo synoptic reanalysis disclosure | **PASS** | unhedged causal phrases=none; Open-Meteo synoptic reanalysis disclosed=True |
| Gate 8 | Freeze integrity (verify_freeze_manifest) | **PASS** | verified=True; artifacts=12 |
| Gate 9 | GPU provenance (real gpu_run_metadata.json from RTX PRO 6000) | **PASS** | gpu_name='NVIDIA RTX PRO 6000 Blackwell Server Edition'; stages=['chronos_2', 'chronos_bolt_base', 'deberta_faa', 'llm_qwen4', 'stgat_10m', 'stgat_1m']; llm='/root/autodl-tmp/models/Qwen3.8-27B' |

## Design constants allowed as bare numerals (protocol settings, not results)

- `80`: nominal central predictive-interval level (q10-q90)
- `95`: confidence level of all reported intervals
- `15`: TrajAir route-grid time-window length (minutes)
- `60`: counterfactual conflict-slot length (seconds); Hengqin band boundary (m)
- `120`: Hengqin-Macao altitude band boundary (m)
- `350`: TrajAir L1/L2 altitude band boundary (m)
- `400`: FAA small-UAS altitude limit (ft) defining the >400 ft extraction field

## Programmatic numeric claim traceability

| Claim key | Reported value | Source artifact | Locator |
| --- | --- | --- | --- |
| `faa.airports` | `925` | `outputs/metrics/day1_audit.json` | `faa_uasfm/total_airports` |
| `faa.cells` | `380,999` | `outputs/metrics/day1_audit.json` | `faa_uasfm/total_nationwide_cells` |
| `faa.hub_cells` | `3,781` | `outputs/metrics/day1_audit.json` | `faa_uasfm/hub_polygon_count` |
| `faa.pit_cells` | `872` | `outputs/metrics/day1_audit.json` | `faa_uasfm/pittsburgh_pit_cells` |
| `faa.agc_cells` | `317` | `outputs/metrics/day1_audit.json` | `faa_uasfm/pittsburgh_agc_cells` |
| `sight.files` | `22` | `outputs/metrics/day1_audit.json` | `faa_sightings/xlsx_file_count` |
| `sight.rows` | `10,405` | `outputs/metrics/day1_audit.json` | `faa_sightings/normalized_row_count` |
| `sight.missing_q` | `6` | `outputs/metrics/day1_audit.json` | `faa_sightings/missing_quarter_count` |
| `h1a.matched` | `9,334` | `outputs/metrics/h1a_faa_metrics.json` | `sample_summary/faa_incidents_matched` |
| `h1a.airports` | `584` | `outputs/metrics/h1a_faa_metrics.json` | `sample_summary/faa_unique_matched_airports` |
| `h1a.aq_rows` | `3,582` | `outputs/metrics/h1a_faa_metrics.json` | `sample_summary/faa_airport_quarter_rows` |
| `h1a.gold` | `240` | `outputs/metrics/h1a_faa_metrics.json` | `sample_summary/faa_gold_audit_rows` |
| `nlp.regex.all_240.macro_f1_3task` | `0.908` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=all_240]/macro_f1_3task` |
| `nlp.regex.test.macro_f1_3task` | `0.938` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=test]/macro_f1_3task` |
| `nlp.regex.test.leak` | `0` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=test]/masked_text_leak_count` |
| `nlp.deberta.test.macro_f1_3task` | `0.841` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=deberta_v3_base,split_scope=test]/macro_f1_3task` |
| `nlp.llm_zs.test.macro_f1_3task` | `0.695` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_zero_shot,split_scope=test]/macro_f1_3task` |
| `nlp.llm_ql.test.macro_f1_3task` | `0.879` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_qlora,split_scope=test]/macro_f1_3task` |
| `tj.adsb_days` | `111` | `outputs/metrics/day1_audit.json` | `trajair/adsb_day_count` |
| `fz.candidate` | `351` | `data/frozen/FREEZE_MANIFEST.json` | `summary/trajair/candidate_cells` |
| `fz.active` | `344` | `data/frozen/FREEZE_MANIFEST.json` | `summary/trajair/active_cells` |
| `fz.windows` | `56` | `data/frozen/FREEZE_MANIFEST.json` | `summary/trajair/windows_per_day` |
| `tj.weather_rows` | `68,386` | `outputs/metrics/day1_audit.json` | `trajair/weather_csv_rows` |
| `fz.train_days` | `77` | `data/frozen/FREEZE_MANIFEST.json` | `summary/trajair/train_days` |
| `fz.val_days` | `17` | `data/frozen/FREEZE_MANIFEST.json` | `summary/trajair/val_days` |
| `fz.test_days` | `17` | `data/frozen/FREEZE_MANIFEST.json` | `summary/trajair/test_days` |
| `h1b.rows` | `2,100,120` | `outputs/metrics/h1b_econometrics.json` | `sample_summary/valid_panel_rows` |
| `h2.act.days` | `16` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_flow,model=persistence]/n_days` |
| `h2.full.days` | `17` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_flow,model=persistence]/n_days` |
| `hq.hex` | `224` | `outputs/metrics/hengqin_transfer_metrics.json` | `grid_summary/total_h3_hexagons` |
| `hq.cells3d` | `672` | `outputs/metrics/hengqin_transfer_metrics.json` | `grid_summary/total_3d_cells` |
| `hq.buildings` | `13,397` | `outputs/metrics/day1_audit.json` | `hengqin_macao/building_footprint_count` |
| `hq.max_bldg` | `339` | `outputs/metrics/day1_audit.json` | `hengqin_macao/max_building_height_m` |
| `hq.vmmc_hours` | `17,544` | `outputs/metrics/day1_audit.json` | `hengqin_macao/hours_per_station/VMMC` |
| `fz.artifacts` | `12` | `data/frozen/FREEZE_MANIFEST.json` | `artifacts#len` |
| `h1a.perm` | `999` | `outputs/metrics/h1a_faa_metrics.json` | `morans_i/pooled/KPIT_KAGC_regional/cell_cliff_max_ft/permutations` |
| `h1a.holm_n` | `8` | `outputs/metrics/h1a_faa_metrics.json` | `confirmatory_family_holm#len` |
| `h1b.bw` | `9` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/bartlett_bandwidth_L` |
| `h1b.periods` | `6,105` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/n_periods` |
| `h1b.holm_n` | `9` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm#len` |
| `h2.n_feat` | `27` | `outputs/metrics/h2_cpu_metrics.json` | `lgbm_hyperparameters/feature_columns#len` |
| `h2.flow_trees` | `346` | `outputs/metrics/h2_cpu_metrics.json` | `lgbm_hyperparameters/flow_n_estimators` |
| `h2.haz_trees` | `73` | `outputs/metrics/h2_cpu_metrics.json` | `lgbm_hyperparameters/hazard_n_estimators` |
| `h2.calib_blocks` | `4` | `outputs/metrics/h2_cpu_metrics.json` | `val_oof_calibration/n_blocks` |
| `shap.bg` | `512` | `outputs/metrics/shap_summary.json` | `y_flow_lgbm_poisson/n_background_rows` |
| `shap.expl` | `1,024` | `outputs/metrics/shap_summary.json` | `y_flow_lgbm_poisson/n_explained_rows` |
| `h3.flights` | `1,610` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P0]/n_flights` |
| `h3.p2.tau` | `0.0005` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/selected_val_tau` |
| `h3.budget_detour` | `15` | `outputs/metrics/h3_management_metrics.json` | `val_budgets/max_detour_overhead_pct` |
| `h3.budget_delay` | `60` | `outputs/metrics/h3_management_metrics.json` | `val_budgets/max_mean_slot_delay_s` |
| `hq.ratio` | `2.33` | `outputs/metrics/hengqin_transfer_metrics.json` | `calibrated_transfer_parameters/wind_to_airspeed_ratio` |
| `nlp.regex.all_240.exceeds_400ft_f1` | `1.000` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=all_240]/exceeds_400ft_f1` |
| `nlp.regex.all_240.is_approach_departure_f1` | `0.750` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=all_240]/is_approach_departure_f1` |
| `nlp.regex.all_240.is_close_or_evasive_f1` | `0.974` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=all_240]/is_close_or_evasive_f1` |
| `nlp.regex.test.exceeds_400ft_f1` | `1.000` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=test]/exceeds_400ft_f1` |
| `nlp.regex.test.is_approach_departure_f1` | `0.857` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=test]/is_approach_departure_f1` |
| `nlp.regex.test.is_close_or_evasive_f1` | `0.957` | `outputs/tables/faa_nlp_benchmark_cpu.csv` | `[model=deterministic_regex_parser,split_scope=test]/is_close_or_evasive_f1` |
| `nlp.deberta.test.exceeds_400ft_f1` | `0.992` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=deberta_v3_base,split_scope=test]/exceeds_400ft_f1` |
| `nlp.deberta.test.is_approach_departure_f1` | `0.750` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=deberta_v3_base,split_scope=test]/is_approach_departure_f1` |
| `nlp.deberta.test.is_close_or_evasive_f1` | `0.780` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=deberta_v3_base,split_scope=test]/is_close_or_evasive_f1` |
| `nlp.llm_zs.test.exceeds_400ft_f1` | `0.822` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_zero_shot,split_scope=test]/exceeds_400ft_f1` |
| `nlp.llm_zs.test.is_approach_departure_f1` | `0.500` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_zero_shot,split_scope=test]/is_approach_departure_f1` |
| `nlp.llm_zs.test.is_close_or_evasive_f1` | `0.762` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_zero_shot,split_scope=test]/is_close_or_evasive_f1` |
| `nlp.llm_ql.test.exceeds_400ft_f1` | `1.000` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_qlora,split_scope=test]/exceeds_400ft_f1` |
| `nlp.llm_ql.test.is_approach_departure_f1` | `0.857` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_qlora,split_scope=test]/is_approach_departure_f1` |
| `nlp.llm_ql.test.is_close_or_evasive_f1` | `0.780` | `outputs/tables/faa_nlp_benchmark_gpu.csv` | `[model=qwen3_8_27b_qlora,split_scope=test]/is_close_or_evasive_f1` |
| `h1a.nb_ce_cliff.est` | `1.014` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=ceiling_cliff_index_z]/irr` |
| `h1a.nb_ce_cliff.lo` | `0.964` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=ceiling_cliff_index_z]/irr_ci95_low_cluster` |
| `h1a.nb_ce_cliff.hi` | `1.067` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=ceiling_cliff_index_z]/irr_ci95_high_cluster` |
| `h1a.nb_ce_cliff.p` | `0.595` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=ceiling_cliff_index_z]/p_cluster` |
| `h1a.nb_ce_cliff.holm` | `1.000` | `outputs/metrics/h1a_faa_metrics.json` | `confirmatory_family_holm/[test_id=aq_nb_close_or_evasive:ceiling_cliff_index_z]/p_holm` |
| `h1a.nb_se_cliff.est` | `1.004` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/severe_or_exceed_count/coefficients/[term=ceiling_cliff_index_z]/irr` |
| `h1a.nb_se_cliff.lo` | `0.992` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/severe_or_exceed_count/coefficients/[term=ceiling_cliff_index_z]/irr_ci95_low_cluster` |
| `h1a.nb_se_cliff.hi` | `1.015` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/severe_or_exceed_count/coefficients/[term=ceiling_cliff_index_z]/irr_ci95_high_cluster` |
| `h1a.nb_se_cliff.p` | `0.517` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/severe_or_exceed_count/coefficients/[term=ceiling_cliff_index_z]/p_cluster` |
| `h1a.nb_se_cliff.holm` | `1.000` | `outputs/metrics/h1a_faa_metrics.json` | `confirmatory_family_holm/[test_id=aq_nb_severe_or_exceed:ceiling_cliff_index_z]/p_holm` |
| `h1a.nb_ce_zero.est` | `0.889` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=pct_zero_ceiling_z]/irr` |
| `h1a.nb_ce_zero.lo` | `0.844` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=pct_zero_ceiling_z]/irr_ci95_low_cluster` |
| `h1a.nb_ce_zero.hi` | `0.937` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=pct_zero_ceiling_z]/irr_ci95_high_cluster` |
| `h1a.nb_ce_zero.p` | `<0.001` | `outputs/metrics/h1a_faa_metrics.json` | `airport_quarter_nb_glms/close_or_evasive_count/coefficients/[term=pct_zero_ceiling_z]/p_cluster` |
| `h1a.nb_ce_zero.holm` | `<0.001` | `outputs/metrics/h1a_faa_metrics.json` | `confirmatory_family_holm/[test_id=aq_nb_close_or_evasive:pct_zero_ceiling_z]/p_holm` |
| `h1a.lg_ce_zero.est` | `0.871` | `outputs/metrics/h1a_faa_metrics.json` | `incident_binomial_glms/is_close_or_evasive/coefficients/[term=pct_zero_ceiling_z]/odds_ratio` |
| `h1a.lg_ce_zero.lo` | `0.818` | `outputs/metrics/h1a_faa_metrics.json` | `incident_binomial_glms/is_close_or_evasive/coefficients/[term=pct_zero_ceiling_z]/or_ci95_low_cluster` |
| `h1a.lg_ce_zero.hi` | `0.928` | `outputs/metrics/h1a_faa_metrics.json` | `incident_binomial_glms/is_close_or_evasive/coefficients/[term=pct_zero_ceiling_z]/or_ci95_high_cluster` |
| `h1a.lg_ce_zero.p` | `<0.001` | `outputs/metrics/h1a_faa_metrics.json` | `incident_binomial_glms/is_close_or_evasive/coefficients/[term=pct_zero_ceiling_z]/p_cluster` |
| `h1a.lg_ce_zero.holm` | `<0.001` | `outputs/metrics/h1a_faa_metrics.json` | `confirmatory_family_holm/[test_id=inc_logit_close_or_evasive:pct_zero_ceiling_z]/p_holm` |
| `h1b.flow.cross.est` | `0.978` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=abs_wind_cross_ms_t]/irr` |
| `h1b.flow.cross.lo` | `0.938` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=abs_wind_cross_ms_t]/irr_ci95_low_dk` |
| `h1b.flow.cross.hi` | `1.019` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=abs_wind_cross_ms_t]/irr_ci95_high_dk` |
| `h1b.flow.cross.p` | `0.292` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=abs_wind_cross_ms_t]/p_value_dk` |
| `h1b.flow.cross.holm` | `0.584` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm/[test_id=y_flow:cell_fe:abs_wind_cross_ms_t]/p_holm` |
| `h1b.flow.gust.est` | `0.822` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=wind_gust_excess_ms_t]/irr` |
| `h1b.flow.gust.lo` | `0.752` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=wind_gust_excess_ms_t]/irr_ci95_low_dk` |
| `h1b.flow.gust.hi` | `0.900` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=wind_gust_excess_ms_t]/irr_ci95_high_dk` |
| `h1b.flow.gust.p` | `<0.001` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_flow/coefficients/[term=wind_gust_excess_ms_t]/p_value_dk` |
| `h1b.flow.gust.holm` | `<0.001` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm/[test_id=y_flow:cell_fe:wind_gust_excess_ms_t]/p_holm` |
| `h1b.haz.cross.est` | `0.989` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=abs_wind_cross_ms_t]/irr` |
| `h1b.haz.cross.lo` | `0.889` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=abs_wind_cross_ms_t]/irr_ci95_low_dk` |
| `h1b.haz.cross.hi` | `1.099` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=abs_wind_cross_ms_t]/irr_ci95_high_dk` |
| `h1b.haz.cross.p` | `0.832` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=abs_wind_cross_ms_t]/p_value_dk` |
| `h1b.haz.cross.holm` | `0.832` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm/[test_id=y_hazard:cell_fe:abs_wind_cross_ms_t]/p_holm` |
| `h1b.haz.gust.est` | `0.804` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=wind_gust_excess_ms_t]/irr` |
| `h1b.haz.gust.lo` | `0.658` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=wind_gust_excess_ms_t]/irr_ci95_low_dk` |
| `h1b.haz.gust.hi` | `0.983` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=wind_gust_excess_ms_t]/irr_ci95_high_dk` |
| `h1b.haz.gust.p` | `0.034` | `outputs/metrics/h1b_econometrics.json` | `primary_models/full_cell_fe_poisson_y_hazard/coefficients/[term=wind_gust_excess_ms_t]/p_value_dk` |
| `h1b.haz.gust.holm` | `0.101` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm/[test_id=y_hazard:cell_fe:wind_gust_excess_ms_t]/p_holm` |
| `h2.full.rows` | `321,640` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_flow,model=persistence]/n_rows` |
| `h2.full_events` | `540` | `outputs/metrics/h2_cpu_metrics.json` | `test_metrics/full_grid/positive_hazard_events` |
| `h2.full.lgbm.dev` | `0.2074` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_flow,model=global_lightgbm]/poisson_deviance` |
| `h2.full.glm.dev` | `0.2139` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_flow,model=panel_glm]/poisson_deviance` |
| `h2.full.pers.dev` | `1.2854` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_flow,model=persistence]/poisson_deviance` |
| `dm.full.flow_glm` | `<0.001` | `outputs/metrics/h2_cpu_metrics.json` | `hln_dm_tests_holm/[comparison_id=full_grid:y_flow:lgbm_vs_panel_glm_poisson_deviance]/p_holm` |
| `dm.full.flow_pers` | `<0.001` | `outputs/metrics/h2_cpu_metrics.json` | `hln_dm_tests_holm/[comparison_id=full_grid:y_flow:lgbm_vs_persistence_poisson_deviance]/p_holm` |
| `dm.n_tests` | `8` | `outputs/metrics/h2_cpu_metrics.json` | `hln_dm_tests_holm#len` |
| `h2.full.lgbm.pr` | `0.133` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=global_lightgbm_calibrated]/pr_auc` |
| `h2.full.lgbm.pr_lo` | `0.079` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=global_lightgbm_calibrated]/pr_auc_ci_low` |
| `h2.full.lgbm.pr_hi` | `0.180` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=global_lightgbm_calibrated]/pr_auc_ci_high` |
| `h2.full.glm.pr` | `0.139` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=panel_glm]/pr_auc` |
| `h2.full.pers.pr` | `0.097` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=persistence]/pr_auc` |
| `dm.full.haz_glm` | `1.000` | `outputs/metrics/h2_cpu_metrics.json` | `hln_dm_tests_holm/[comparison_id=full_grid:y_hazard:lgbm_cal_vs_panel_glm_brier]/p_holm` |
| `h2.act.rows` | `49,127` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_flow,model=persistence]/n_rows` |
| `h2.act_events` | `511` | `outputs/metrics/h2_cpu_metrics.json` | `test_metrics/active_corridor/positive_hazard_events` |
| `dm.act.flow_glm` | `0.099` | `outputs/metrics/h2_cpu_metrics.json` | `hln_dm_tests_holm/[comparison_id=active_corridor:y_flow:lgbm_vs_panel_glm_poisson_deviance]/p_holm` |
| `h2.full.raw.ece` | `0.00062` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=global_lightgbm_raw]/ece_10bin` |
| `h2.full.lgbm.ece` | `0.00040` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=global_lightgbm_calibrated]/ece_10bin` |
| `shap.flow.1.share` | `29.2` | `outputs/tables/shap_importance.csv` | `[target=y_flow,rank=1]/share_of_total_abs_shap` |
| `shap.haz.1.share` | `52.9` | `outputs/tables/shap_importance.csv` | `[target=y_hazard,rank=1]/share_of_total_abs_shap` |
| `t2.stgat_10m.dev` | `0.1850` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/poisson_deviance_full` |
| `t2.stgat_10m.dm_flow` | `<0.001` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/dm_flow_p_holm` |
| `t2.stgat_10m.cov` | `0.113` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/nominal_80_coverage_active` |
| `t2.chronos_2.dev` | `0.3477` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=chronos_2]/poisson_deviance_full` |
| `t2.llm_qlora.pr` | `0.138` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_qlora]/pr_auc_full` |
| `t2.llm_zero_shot.pr` | `0.131` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_zero_shot]/pr_auc_full` |
| `t2.val_oof_meta_fusion.pr` | `0.186` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/pr_auc_full` |
| `t2.val_oof_meta_fusion.dm_haz` | `0.107` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/dm_hazard_p_holm` |
| `h2.act.pers.dev` | `4.3091` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_flow,model=persistence]/poisson_deviance` |
| `h2.full.pers.pr_lo` | `0.046` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=persistence]/pr_auc_ci_low` |
| `h2.full.pers.pr_hi` | `0.161` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=persistence]/pr_auc_ci_high` |
| `h2.act.pers.pr` | `0.103` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_hazard,model=persistence]/pr_auc` |
| `h2.full.pers.ece` | `0.00066` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=persistence]/ece_10bin` |
| `h2.act.glm.dev` | `0.6400` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_flow,model=panel_glm]/poisson_deviance` |
| `h2.full.glm.pr_lo` | `0.068` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=panel_glm]/pr_auc_ci_low` |
| `h2.full.glm.pr_hi` | `0.215` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=panel_glm]/pr_auc_ci_high` |
| `h2.act.glm.pr` | `0.146` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_hazard,model=panel_glm]/pr_auc` |
| `h2.full.glm.ece` | `0.00044` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=full_grid,target=y_hazard,model=panel_glm]/ece_10bin` |
| `h2.act.lgbm.dev` | `0.6278` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_flow,model=global_lightgbm]/poisson_deviance` |
| `h2.act.lgbm.pr` | `0.140` | `outputs/tables/h2_forecast_benchmark.csv` | `[scope=active_corridor,target=y_hazard,model=global_lightgbm_calibrated]/pr_auc` |
| `t2.stgat_1m.dev` | `0.1864` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/poisson_deviance_full` |
| `t2.stgat_1m.dev_act` | `0.5914` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/poisson_deviance_active` |
| `t2.stgat_1m.pr` | `0.171` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/pr_auc_full` |
| `t2.stgat_1m.pr_lo` | `0.079` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/pr_auc_ci_low` |
| `t2.stgat_1m.pr_hi` | `0.279` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/pr_auc_ci_high` |
| `t2.stgat_1m.pr_act` | `0.179` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/pr_auc_active` |
| `t2.stgat_1m.ece` | `0.00017` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_1m]/ece_full` |
| `t2.stgat_10m.dev_act` | `0.5894` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/poisson_deviance_active` |
| `t2.stgat_10m.pr` | `0.184` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/pr_auc_full` |
| `t2.stgat_10m.pr_lo` | `0.086` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/pr_auc_ci_low` |
| `t2.stgat_10m.pr_hi` | `0.292` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/pr_auc_ci_high` |
| `t2.stgat_10m.pr_act` | `0.194` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/pr_auc_active` |
| `t2.stgat_10m.ece` | `0.00017` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=stgat_10m]/ece_full` |
| `t2.chronos_2.dev_act` | `1.5002` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=chronos_2]/poisson_deviance_active` |
| `t2.chronos_2.cov` | `0.858` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=chronos_2]/nominal_80_coverage_active` |
| `t2.llm_zero_shot.pr_lo` | `0.079` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_zero_shot]/pr_auc_ci_low` |
| `t2.llm_zero_shot.pr_hi` | `0.176` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_zero_shot]/pr_auc_ci_high` |
| `t2.llm_zero_shot.pr_act` | `0.137` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_zero_shot]/pr_auc_active` |
| `t2.llm_zero_shot.ece` | `0.00030` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_zero_shot]/ece_full` |
| `t2.llm_qlora.pr_lo` | `0.080` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_qlora]/pr_auc_ci_low` |
| `t2.llm_qlora.pr_hi` | `0.187` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_qlora]/pr_auc_ci_high` |
| `t2.llm_qlora.pr_act` | `0.144` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_qlora]/pr_auc_active` |
| `t2.llm_qlora.ece` | `0.00034` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=llm_qlora]/ece_full` |
| `t2.val_oof_meta_fusion.dev` | `0.1873` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/poisson_deviance_full` |
| `t2.val_oof_meta_fusion.dev_act` | `0.5887` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/poisson_deviance_active` |
| `t2.val_oof_meta_fusion.pr_lo` | `0.089` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/pr_auc_ci_low` |
| `t2.val_oof_meta_fusion.pr_hi` | `0.289` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/pr_auc_ci_high` |
| `t2.val_oof_meta_fusion.pr_act` | `0.195` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/pr_auc_active` |
| `t2.val_oof_meta_fusion.ece` | `0.00014` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/ece_full` |
| `t2.val_oof_meta_fusion.cov` | `0.113` | `outputs/tables/table2_gpu_ablation.csv` | `[arm_id=val_oof_meta_fusion]/nominal_80_coverage_active` |
| `h3.p0.slots` | `670` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P0]/conflict_slots_60s` |
| `h3.p1.slots` | `521` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P1]/conflict_slots_60s` |
| `h3.p1.conflict_reduction_pct` | `22.2` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P1]/conflict_reduction_pct` |
| `h3.p1.ci_lo` | `10.4` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P1/ci95_pct/[0]` |
| `h3.p1.ci_hi` | `31.7` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P1/ci95_pct/[1]` |
| `h3.p1.mean_detour_overhead_pct` | `9.2` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P1]/mean_detour_overhead_pct` |
| `h3.p1.mean_slot_delay_s` | `0.0` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P1]/mean_slot_delay_s` |
| `h3.p1.pct_flights_held` | `0.0` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P1]/pct_flights_held` |
| `h3.p1.pct_flights_rerouted` | `76.0` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P1]/pct_flights_rerouted` |
| `h3.p2.slots` | `80` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/conflict_slots_60s` |
| `h3.p2.conflict_reduction_pct` | `88.1` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/conflict_reduction_pct` |
| `h3.p2.ci_lo` | `82.5` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P2-LGBM/ci95_pct/[0]` |
| `h3.p2.ci_hi` | `95.0` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P2-LGBM/ci95_pct/[1]` |
| `h3.p2.mean_detour_overhead_pct` | `10.2` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/mean_detour_overhead_pct` |
| `h3.p2.mean_slot_delay_s` | `14.0` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/mean_slot_delay_s` |
| `h3.p2.pct_flights_held` | `14.3` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/pct_flights_held` |
| `h3.p2.pct_flights_rerouted` | `87.9` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-LGBM]/pct_flights_rerouted` |
| `h3.p2gpu.slots` | `63` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-GPU]/conflict_slots_60s` |
| `h3.p2gpu.conflict_reduction_pct` | `90.6` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-GPU]/conflict_reduction_pct` |
| `h3.p2gpu.ci_lo` | `84.4` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P2-GPU/ci95_pct/[0]` |
| `h3.p2gpu.ci_hi` | `97.4` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P2-GPU/ci95_pct/[1]` |
| `h3.p2gpu.mean_detour_overhead_pct` | `9.8` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-GPU]/mean_detour_overhead_pct` |
| `h3.p2gpu.mean_slot_delay_s` | `14.0` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-GPU]/mean_slot_delay_s` |
| `h3.p2gpu.pct_flights_held` | `14.3` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-GPU]/pct_flights_held` |
| `h3.p2gpu.pct_flights_rerouted` | `89.9` | `outputs/tables/management_policy_summary.csv` | `[policy_id=P2-GPU]/pct_flights_rerouted` |
| `moran.pit.I` | `0.734` | `outputs/tables/h1a_morans_i_hubs.csv` | `[scope=PIT]/cliff_moran_I` |
| `moran.agc.I` | `0.514` | `outputs/tables/h1a_morans_i_hubs.csv` | `[scope=AGC]/cliff_moran_I` |
| `moran.reg.I` | `0.624` | `outputs/tables/h1a_morans_i_hubs.csv` | `[scope=KPIT_KAGC_regional]/cliff_moran_I` |
| `moran.reg.z` | `41.7` | `outputs/tables/h1a_morans_i_hubs.csv` | `[scope=KPIT_KAGC_regional]/cliff_z_sim` |
| `moran.reg.p` | `0.001` | `outputs/tables/h1a_morans_i_hubs.csv` | `[scope=KPIT_KAGC_regional]/cliff_p_sim` |
| `moran.reg.lisa_fdr` | `0` | `outputs/tables/h1a_morans_i_hubs.csv` | `[scope=KPIT_KAGC_regional]/cliff_lisa_sig_fdr_05` |
| `h1b.neigh_irr` | `1.232` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm/[test_id=y_flow:cell_fe:neighbor_inflow_t]/irr` |
| `h1b.upper_irr` | `0.043` | `outputs/metrics/h1b_econometrics.json` | `confirmatory_family_holm/[test_id=y_hazard:pooled_band:band_upper_ge_350m]/irr` |
| `h3.boot_days` | `16` | `outputs/metrics/h3_management_metrics.json` | `conflict_reduction_day_block_bootstrap_ci95/P1/n_days` |
| `hq.tier1` | `477` | `outputs/metrics/hengqin_transfer_metrics.json` | `grid_summary/tier1_authorized_3d_cells` |
| `hq.zone.corr` | `15` | `outputs/metrics/hengqin_transfer_metrics.json` | `grid_summary/governance_zone_hexagon_counts/WEST_CENTRAL_CROSS_BORDER_CORRIDOR` |
| `hq.win.p90.gain` | `126.6` | `outputs/metrics/hengqin_transfer_metrics.json` | `cross_border_corridor_stress_test/[season_regime=WINTER_NE_MONSOON,wind_percentile=p90]/capacity_gain_pct` |
| `hq.win.p90.stress` | `73.0` | `outputs/metrics/hengqin_transfer_metrics.json` | `cross_border_corridor_stress_test/[season_regime=WINTER_NE_MONSOON,wind_percentile=p90]/conflict_stress_reduction_pct` |
| `hq.sum.p99.curt` | `100` | `outputs/metrics/hengqin_transfer_metrics.json` | `cross_border_corridor_stress_test/[season_regime=SUMMER_TYPHOON_GUST,wind_percentile=p99]/pct_hexagons_gust_curtailed` |
| `hq.zone.vmmc` | `61` | `outputs/metrics/hengqin_transfer_metrics.json` | `grid_summary/governance_zone_hexagon_counts/EAST_VMMC_CONTROL` |
