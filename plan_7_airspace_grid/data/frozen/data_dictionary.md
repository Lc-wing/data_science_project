# Plan 7 Frozen Data Dictionary (`data/frozen/`)

All tables in `data/frozen/` are cryptographically locked via `FREEZE_MANIFEST.json`
(`SHA-256`) and serialized with `zstd` Parquet compression. Every feature scaler and
active-corridor filter is fit **strictly on `split == "train"`**.

---

## 1. Layer 1 — FAA LAANC Static Grids & Non-Leaky UAS Sightings

### `faa_incidents.parquet` (`10405` rows)
- **Chronological split**: `train` (`<= FY24_Q4`, `6684` rows),
  `val` (`FY25`, `1931` rows), `test` (`FY26`, `1790` rows).
- **Key columns**:
  - `incident_id`: Unique deterministic identifier (`FAA_00001`..).
  - `fiscal_quarter`, `fiscal_year`, `split`, `event_date`, `state`, `city`,
    `source_file`.
  - `facility_code`: Reporting ATC facility/airport code extracted from narrative.
  - `airport_faaid`, `match_method`: Linked FAA UASFM LAANC airport (`explicit_facility`,
    `governing_hub_35km` such as `KJFK -> LGA`, `city_state_exact`, `city_state_35km`,
    or `unmatched`).
  - `aircraft_altitude_ft`, `uas_altitude_ft`, `altitude_known`,
    `exceeds_400ft` (`1` iff `uas_altitude_ft > 400.0`).
  - `is_approach_departure` (`1` iff terminal final/approach/runway/departure/climbout).
  - `is_close_or_evasive` (`1` iff explicit non-negated evasive maneuver,
    `NMAC`/`NEAR MISS`/`OVERHEAD`/`SAME ALTITUDE`, or `<= 500 ft` proximity).
  - `masked_pre_outcome_text`: Pre-outcome narrative stripped of `[NO ]EVASIVE ACTION`
    and law-enforcement `NOTIFIED` sentences (zero tautological target leakage).
  - `airport_icao`, `airport_name`, `region`, `primary_airspace_class`, `total_cells`,
    `pct_zero_ceiling`, `mean_ceiling_ft`, `ceiling_cliff_index`,
    `multi_airport_overlap_share`, `centroid_lat`, `centroid_lon`.

### `faa_airport_quarter.parquet` (`3582` rows)
- Aggregated `airport_faaid x fiscal_quarter` count panel with `total_sightings`,
  `close_or_evasive_count`, `exceeds_400ft_count`, `approach_departure_count`,
  `severe_or_exceed_count`, and LAANC static grid morphology covariates.

### `faa_hub_grids.gpkg` (`3781` polygons, `EPSG:4326`)
- `30"x30"` FAA UASFM terminal polygons for core hubs enriched with `ceiling_ft`,
  `is_zero_ceiling`, `cell_cliff_max_ft`, and `cell_cliff_mean_ft`.

### `faa_gold_audit_240.csv` (`240` rows: 80 train / 80 val / 80 test)
- Stratified real FAA sighting benchmark independently adjudicated across multi-section
  `PRELIM INFO` + `MOR Alert` clauses, relative altitude offsets, flight levels,
  implicit cockpit/wingtip proximity phrases, and routine negatives.

---

## 2. Layer 2 — KBTP (`TrajAir`) Dynamic 3D Route-Grid Panel

### `trajair_3d_panel.parquet` (`2138304` rows = `344` cells x `111`d x `56`w)
- **Coordinate frame**: `KBTP_ORIGIN = (40.7766N, -79.9508W, 380.4 m)`,
  Runway `08/26` heading `79.0 deg`, candidate grid `13 x 9 x 3 = 351` voxels
  (`0.8 km x 0.8 km`, bands `L1: 50-350 m`, `L2: 350-650 m`, `L3: 650-1200 m` AGL).
- **Airborne gate**: Raw ADS-B states filtered strictly to `z_agl_m >= 50.0` AND
  `speed_ms >= 15.0` (converting raw FlightBox ADS-B knots via `0.514444`) BEFORE
  1 Hz track interpolation, cell occupancy, and conflict detection.
- **Chronological day split**: `train` (`77` days: `2020-09-12..2021-03-17`), `val` (`17` days: `2021-03-18..2021-04-03`), `test` (`17` days: `2021-04-04..2021-04-27`).
- **Causal `<= t` features** (`07:00-21:00 America/New_York`, 15-min windows `0..55`):
  `flow_t`, `flow_lag1`, `flow_lag2`, `flow_lag3` (intra-day only), `aircraft_seconds_t`,
  `mean_speed_ms_t`, `heading_dispersion_t`, `hazard_t`, `neighbor_inflow_t`,
  `wind_along_ms_t`, `wind_cross_ms_t`, `abs_wind_cross_ms_t`, `wind_gust_ms_t`,
  `visibility_sm_t`, `has_active_neighborhood`.
- **Same-day `t+1` targets**: `y_flow`, `y_hazard`,
  `has_valid_target = (window_idx < 55)` (`NaN` at `55` so day `d` never leaks `d+1`).

### `trajair_graph_edges.csv` (`1680` directed edges)
- 6-connected face-adjacent 3D corridor graph (`src_cell_id`, `dst_cell_id`,
  `src_node_idx`, `dst_node_idx`, `edge_type`, `dist_km`,
  `delta_ix`, `delta_iy`, `delta_iz`).

### `trajair_val_flight_paths.parquet` (`20067` steps) & `trajair_test_flight_paths.parquet` (`22365` steps)
- Observed airborne cell-traversal sequences (`flight_track_id`, `aircraft_id`, `date`,
  `split`, `step_idx`, `entry_time_s`, `dwell_seconds`, `window_idx`, `cell_id`,
  `ix`, `iy`, `iz`, `is_terminal_approach_cell`, `segment_dist_km`).

---

## 3. Layer 3 — Hengqin-Macao Cross-Border Transfer Grid

### `hengqin_macao_h3_grid.gpkg` (`672` 3D cells = `224` H3 Res-8 hexagons x `3` bands, `EPSG:32649`)
- Altitude bands `0-60 m`, `60-120 m`, `120-300 m` with `VMMC` Runway `16/34` tiered
  approach ceilings (`0 / 60 / 120 / 300 m`), Outer Harbour Heliport exclusion buffer,
  OSM building count/height/roughness, and East (`VMMC`) vs West/Central corridor tags.

### `hengqin_macao_wind_hourly.parquet` (`35088` hourly station records)
- 2024-2025 Open-Meteo `10 m` & `100 m` wind speeds converted from `km/h` to `m/s`
  (`wind_speed_10m_ms`, `wind_speed_100m_ms`, `wind_gusts_10m_ms`,
  `vertical_wind_shear_ms`, `vmmc_crosswind_100m_ms`, `corridor_crosswind_100m_ms`,
  `season_regime`).
