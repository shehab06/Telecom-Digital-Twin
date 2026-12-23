# Telecom-Digital-Twin Codebase Index

Compact navigation map for `code/Telecom-Digital-Twin` with exact symbol and section line numbers. Read this first (~2K tokens) to jump straight to relevant files and line ranges without scanning the full repo.

---

## Core Pipeline (`src/`)

1. **`src/config.py` (206 lines)** — YAML config loader, named-run isolation (`VDT_RUN_NAME`/`VDT_CONFIG`), canonical path resolver.
   - `PHASE2_INPUTS` `L15` | `sanitize_run_name()` `L24` | `_build_paths()` `L36` | **`load_config()` `L96`** | `save_config_snapshot()` `L133` | `_summarize_run_dir()` `L143` | `list_saved_runs()` `L183` | `ensure_dirs()` `L202`
2. **`src/area_crop.py` (375 lines)** — Dynamic windowed GeoTIFF cropping (1 m exact) and city-wide Vienna Operator A overview.
   - `inspect_geotiff_meta()` `L26` | `validate_domain_in_tif_bounds()` `L76` | `crop_geotiff_exact_1m()` `L99` | `crop_area_rasters()` `L178` | `load_active_rasters()` `L233` | `resolve_center_from_enb()` `L252` | `resolve_center_from_latlon()` `L265` | `build_vienna_overview()` `L272`
3. **`src/prepare_data.py` (440 lines)** — Operator A cell/tower cleaning, scanner/phone projection & filtering, outdoor mask.
   - `sample_raster_local()` `L40` | `project_and_filter()` `L54` | `prepare_cells()` `L93` | `prepare_towers()` `L194` | `_prepare_measurements()` `L236` | `prepare_scanner()` `L277` | `prepare_phone()` `L298` | `build_outdoor_mask()` `L319` | **`run_prepare()` `L341`**
4. **`src/build_scene.py` (408 lines)** — 3D terrain, extruded buildings, and measurement surface meshes + Mitsuba `scene.xml` & TX clearance check.
   - `_build_regular_surface_mesh()` `L26` | `build_terrain_mesh()` `L80` | `build_measurement_surface()` `L97` | `build_buildings_mesh()` `L116` | `write_scene_xml()` `L225` | `check_scene_and_tx_clearance()` `L256` | **`run_build_scene()` `L329`**
5. **`src/rf_model.py` (145 lines)** — 3GPP LTE EARFCN-to-band mapping, antenna orientation, sub-1 GHz ITU material callback, scattering, link budget.
   - `earfcn_to_band_info()` `L25` | `sector_orientation_rad()` `L37` | `extend_itu_materials()` `L49` | `_build_planar_array()` `L76` | `apply_scattering_coefficients()` `L90` | **`configure_scene_rf()` `L102`** | `path_gain_to_rsrp_dbm()` `L124` | `fspl_db()` `L140`
6. **`src/simulator.py` (640 lines)** — Shared multi-band Sionna RT ray-tracing engine with auto-batching and subprocess EARFCN isolation.
   - `SimulationContext` `L35` | `load_simulation_context` `L45` | `auto_batch_size_for_grid` `L76` | `trace_cells_for_earfcn` `L114` | `build_worker_env` `L229` | `_trace_earfcn_in_subprocess` `L268` | `run_simulation` `L399` | `_load_worker_config` `L595`
7. **`src/kpi_engine.py` (196 lines)** — Per-EARFCN co-channel SINR, composite best-server RSRP/SINR maps, outdoor KPI stats, cache loader.
   - `local_xy_to_grid_rc()` `L12` | **`compute_earfcn_kpis()` `L27`** | `summarize_outdoor_kpis()` `L75` | **`compute_composite_kpis()` `L125`** | `load_simulation_cache()` `L186`
8. **`src/validate.py` (397 lines)** — Tier-1 (per-`cell_id`) and Tier-2 (best-server) validation against scanner & phone drive-tests.
   - `compute_error_metrics()` `L28` | **`evaluate_per_cell_id()` `L62`** | **`evaluate_best_server()` `L179`** | **`run_validation()` `L261`** | `_print_validation_report()` `L342` | `_parse_args()` `L388`
9. **`src/calibrate.py` (813 lines)** — Mentor-bounded coordinate calibration (`±2 m`, `±25°`, `±2°`, `±2 dBm`) with 70/30 spatial train/holdout split.
   - `assign_spatial_train_mask` `L29` | `_score_sector_candidates` `L41` | `_pick_best_candidate` `L81` | `_trace_and_score_stage` `L95` | `_eval_split_per_cell` `L161` | `run_calibration` `L372`
10. **`src/whatif.py` (796 lines)** — Stateful multi-band What-If engine: instant power/outage edits, selective single-sector GPU re-trace, neighbor impact, scenario export.
    - `_select_edit_mask()` `L40` | **`apply_scenario_edits()` `L84`** | `_compute_stats_deltas()` `L246` | `_compute_neighbor_impact()` `L255` | `_kill_process_tree()` `L302` | **`class WhatIfEngine` `L312`** (`_get_ctx`, `_retrace_via_subprocess`, `evaluate`, `export_scenario`, `_plot_3panel`, `_plot_cdf_dashboard`) | `_demo_scenario()` `L747`
11. **`src/retrace_worker.py` (68 lines)** — Isolated main-thread GPU worker for selective What-If Sionna/Dr.Jit re-tracing.
    - `run_retrace_worker()` `L21` | `_parse_args()` `L47`
12. **`src/plots.py` (447 lines)** — 2D Matplotlib maps: coverage, SINR, per-EARFCN, difference maps, and validation dashboards.
    - `draw_sectors()` `L29` | `_overlay_buildings_and_towers()` `L133` | `_finish_map()` `L181` | **`generate_all_plots()` `L201`**
13. **`src/run_setup.py` (239 lines)** — CLI helper to create named runs, resolve area centers, and freeze YAML snapshots.
    - `_auto_run_name()` `L30` | **`configure_named_run()` `L43`** | `_print_runs_table()` `L162` | `_parse_args()` `L179`
14. **`src/app.py` (1,573 lines)** — FastAPI server for the interactive 3D WebGL & What-If GUI, pipeline studio, area picker, and results dashboard.
    - Helpers & rasterization: `_sanitize_json()` `L137` | `_collect_run_metrics_entry()` `L209` | `_build_measured_grids()` `L303` | `build_web_geometry()` `L368` | `render_heatmap_png()` `L418`
    - Pydantic models: `EditItem` `L470` | `ScenarioRequest` `L493` | `RunAreaRequest` `L507` | `SaveConfigRequest` `L517` | `RunPipelineRequest` `L523` | `ExportRequest` `L531`
    - State & App: **`class AppState` `L535`** (`switch_base`, `switch_run`, `get_measured_grids`, `get_source_kpis`, `build_state_payload`, `compute_comparison`) | **`create_app()` `L1158`** | `_parse_args()` `L1554`

---

## Frontend (`web/`)

- **`web/index.html` (839 lines)** — Interactive 3D viewport shell, What-If sidebar, KPI telemetry panel, and 3 modals (Area Picker, Pipeline & Config Studio, Results Dashboard).
- **`web/app.js` (2,969 lines)** — Three.js 3D WebGL client & UI controller:
  - Three.js scene & camera: `initThree()` `L206` | `buildGeometryMeshes()` `L272` | `rebuildNetworkActors()` `L348` | `handleSceneClick()` `L598` | `animateCameraTo()` `L678`
  - Heatmaps & comparison: `getActiveHeatmapStyle()` `L792` | `refreshHeatmap()` `L928` | `refreshComparison()` `L967`
  - What-If & telemetry: `populateSelectors()` `L1023` | `renderTelemetry()` `L1171` | `addCurrentEdit()` `L1380` | `runWhatIf()` `L1460` | `switchRun()` `L1569`
  - Pipeline Studio modal: `fillStudioFormFromConfig()` `L1604` | `openPipelineModal()` `L1756` | `runPipelineFromStudio()` `L1843` | `pollPipelineJob()` `L1889`
  - Results Dashboard modal: `renderResultsLeaderboard()` `L1966` | `renderResultsErrorTab()` `L2013` | `renderResultsKpisTab()` `L2131` | `openResultsModal()` `L2274`
  - Vienna Area Picker modal: `openAreaModal()` `L2290` | `drawViennaMap()` `L2441` | `startAreaJob()` `L2591` | `pollAreaJob()` `L2632`
  - Event wiring & startup: **`bindEvents()` `L2665`** | **`bootstrap()` `L2945`**
- **`web/styles.css` (1,027 lines)** — Dark-mode layout, sidebars, KPI cards, and modal styling.

---

## Tests (`tests/`)

- **`tests/test_material_pipeline.py`** — Worker scheduling, Bash dispatch, full-scene fitting, paired comparisons and resuming on synthetic data.

- **`tests/test_physics.py` (160 lines)** — EARFCN mapping `L29`, orientation boresight `L48`, FSPL & array gain `L72`, sub-1 GHz ITU materials `L143`, auto batch size `L152`.
- **`tests/test_runs_and_area.py` (97 lines)** — Westbahnhof GeoTIFF crop `L24`, second area & OOB bounds `L44`, center resolution & run snapshot `L64`.
- **`tests/test_whatif.py` (193 lines)** — No-op identity `L25`, band isolation `L39`, sector outage `L65`, mentor bounds `L90`, selective GPU re-trace `L120`, azimuth/tilt rules `L154`.
- **`tests/test_app.py` (405 lines)** — FastAPI E2E: `test_index_and_state()` `L112`, `test_geometry_and_heatmap()` `L148`, `test_whatif_instant_selective_export_and_reset()` `L275`.

---

## Configuration, Runners & Plans

- Colab persistence: `run.sh --save-results` → `src/save_results.py` — `destination` L14, `files` L25, `export` L39.

- **Colab:** `run.ps1` forwards pipeline arguments through Ubuntu WSL to `colab.sh` (session management, data transfer, remote `run.sh`, report download and private GUI). See [Google Colab from PowerShell](README.md#google-colab-from-powershell).

- **Configs:** `config/default.yaml` (Westbahnhof 4 km sim / 2 km eval, 4 LTE EARFCNs, Sionna RT, mentor bounds) | `config/test1.yaml` (experiment config) | `requirements.txt`
- **Runners:** `run.sh` (Linux bash runner) | `run.ps1` (Windows PowerShell runner) | `setup.sh` (Colab/Linux environment, uv, dataset download, cloudflared)
- **`tools/colab_wsl_keyring.py`** - Windows DPAPI keyring adapter for the WSL Colab CLI.
- **`tools/drive_cache.sh`** - Colab-side verified Google Drive input cache, restore and upload.
- **`README.md`** - Overview L1, layout L15, Linux and Colab over SSH L46, Colab from PowerShell, named runs and accuracy.
- **`docs/roadmap/plan.md` (489 lines)** (+ rendered `roadmap.pdf` & 8 `figures/*.svg`) — Full engineering roadmap: Deliverables `L31` | Vienna Data Support `L46` | Five Material Optimizers `L134` | Ray-Tracer Calibration `L174` | Uncertain Inputs `L206` | Joint Calibration & Validation `L229` | Coverage Planning `L264` | Interference & SINR `L306` | Platform Architecture `L342`.
- **`materials/plan.md` (448 lines)** — Colab material optimization plan · Experiment Design `L11` | Pipeline `L49` | Measurement Contract `L60` | Building Partitions `L93` | Bayesian Optimization `L105` | Adam `L138` | L-BFGS-B `L166` | PSO `L210` | Hybrid PSO → Adam `L260` | Colab Execution `L313` | Pipeline/GUI Integration `L384` | Comparison `L416` | Acceptance Tests `L434`
- **Raw Dataset Docs:** `data/raw/README.md`, `data/raw/cell_info/README.md`, `data/raw/city_model/README.md` (+ `raster_meta.json`), `data/raw/phone/README.md`, `data/raw/scanner/README.md`.

## Material Optimization (`src/materials/`)

- **`src/materials/joint.py`** — `run()` alternates fit-only coarse/fine TX calibration and tied global → regional PSO. `panel()` refreshes TX power, `sweep()` compares matched physics profiles. `src/materials/scene.py::cluster_buildings()` groups all buildings using geometry and fit proximity. `tests/test_joint_materials.py` covers clustering, warm starts and feedback. Colab entry point `run.ps1 -All -Joint`.

- **`src/workers.py`** — `run_jobs` schedules isolated subprocesses, preserves order and retries failed concurrent jobs serially.
- **`src/materials/pipeline.py`** — `run_pipeline` runs fit-only calibration, parallel optimizers, matched production traces, validation and resume checks for `run.sh --materials`.
- **`src/materials/prepare.py`** — `prepare_inputs` builds shared observations, partitions, control states and frozen transmitter metadata.

- **`src/materials/observations.py`** — 56/14/30 block split (`assign_three_way_spatial_split`), `prepare_observations()`, linear two-face gain averaging, `-135 dBm` floor, `F` and `J` losses.
- **`src/materials/state.py`** — Portable `state.json` schema & checksums, latent `(u, v, w)` transforms, 4- and 9-category ITU libraries (`validate_material_library()`).
- **`src/materials/scene.py`** — `building_index.parquet` loader, `PathSolver` attribution + proximity fallback, full-scene `group_all_buildings()`, configurable group selection, PLY partition export (`export_partitioned_scene()`).
- **`src/materials/forward.py`** — Dr.Jit `loop_mode="evaluated"` forward/AD path, pre-flight gradient probe (`run_gradient_probe()`), matched-seed `*_fd` fallback.
- **Optimizers:** `bayes.py` (`run_continuous_bo`, `run_categorical_bo`), `adam.py` (`run_adam`), `lbfgsb.py` (`run_lbfgsb`), `pso.py` (`run_pso`), `pso_adam.py` (`run_pso_adam`).
- **`src/materials/report.py`** — `paired_block_bootstrap()`, `evaluate_acceptance_gate()`, `write_comparison_artifacts()`.
- **`src/materials/__main__.py`** — CLI (`prepare`, `ablation`, `smoke`, `fit --resume`, `finalize --score-production`). Colab `-All` runs six fits in `run.sh` after calibration. `_score_production()` scores control and finalists on matched inner-validation seeds. `src/save_results.py` exports comparisons, states and histories.
- **`tests/test_materials_core.py`** — CPU unit tests across Milestones 1–7.

## Experiments and results

- [Summary](results/SUMMARY.md) · [Commands](docs/implementation/PHASE_2.md) · [Archive](results/archive/README.md)
- `src/experiments/phase2.py` — `prepare` L21, `validate` L204, `search` L233, `main` L360 · `src/experiments/gradient_probe.py` — `worker` L31, `probe` L138
- `src/experiments/reports.py` — `audit_run` L35, `solver_tables` L57, `material_tables` L80, `publish` L205, `publish_run` L237, `publish_comparison` L274, `rebuild_archive` L287 · `tests/experiments/test_reports.py`
- Studio `web/index.html` L510 and `web/phase2.js` · Results `web/experiment-results.js` and `web/results.html` · `src/experiments/phase2_gui.py` — `Phase2Request` L22, `saved_settings` L64, `catalog` L100, `reports` L121, `view_results` L166 · `src/app.py` routes L1304
- [Solver profiles](docs/implementation/MASTER_PLAN.md#phase-2-solver-profiles) · `src/experiments/solver_matrix.py` — `factorial_profiles` L15 · [Full matrix](docs/implementation/PHASE_2_PROFILES.csv)

## Phase 1 experiments

- `src/experiments/preflight.py` — `inspect_host` `L423` | `write_inventory` `L546` | `build_reference_replay_report` `L597` · `tests/experiments/test_preflight.py`
- `src/experiments/splits.py` — `make_splits` `L232` | `audit_spatial_splits` `L306` | `make_dev_views` `L433` | `make_road_segment_splits` `L805` | `select_independent_region` `L1221` | `save_split_artifacts` `L1564` · `tests/experiments/test_splits.py`
- `src/experiments/runs.py` — `TrialSpec` `L602` | `TrialContext` `L636` | `create_trial` `L838` · `tests/experiments/test_runs.py`
- `src/experiments/metrics.py` — `compute_smooth_monotonic_loss` `L230` | `build_predictions_table` `L319` | `aggregate_link_tiles` `L622` | `bootstrap_paired_diff` `L754` | `score` `L1472` · `tests/experiments/test_metrics.py`
- `src/experiments/development.py` — `run_development` `L288` · `tests/experiments/test_development.py`
- [Phase 1 report](docs/implementation/reviews/phase-1/PHASE_SUMMARY.md) · [Progress](docs/implementation/PROGRESS.md) · [Validation](docs/implementation/VALIDATION_MATRIX.md)
- Raw and calibrated split comparison in `src/experiments/compare_splits.py` — `local_splits` L67, `score_area` L95, `run_baselines` L124, `fit_models` L153, `compare` L177, `main` L200 · `tests/experiments/test_compare_splits.py`.
