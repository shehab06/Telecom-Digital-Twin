# Graph Report - Telecom-Digital-Twin  (2026-12-15)

## Corpus Check
- 39 files · ~60,539 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 2 file(s) not represented in the graph (top: (none) 2)

## Summary
- 815 nodes · 2041 edges · 44 communities (43 shown, 1 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 182 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2a8a3834`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Three.js WebGL Frontend
- test_app.py
- 3D Scene & Geometry Builder
- area_crop.py
- Roadmap & Material Calibration Plans
- Project Docs & Vienna Dataset
- Calibration & Validation Pipeline
- What-If Scenario Edits & Deltas
- RF Link Budget & Physics
- FastAPI Server & Schemas
- FastAPI Routes & Run Lifecycle
- Multi-Band Sionna RT Simulator
- Spatial Calibration Optimization
- Colab & Environment Setup Script
- GUI AppState & Metric Caching
- 2D Coverage & Dashboard Plots
- whatif.py
- test_runs_and_area.py
- What-If Async API Endpoints
- load_config
- Default Scene Config (YAML)
- Test1 Scene Config (YAML)
- Linux Pipeline Runner (run.sh)
- Sionna Scene RF & Materials
- run_build_scene
- Default Ray-Tracing Config
- Test1 Ray-Tracing Config
- .mcp.json
- Default Project & GUI Config
- Test1 Project & GUI Config
- Default Domain Grid Config
- Default RX Antenna Array Config
- Default TX Antenna Array Config
- Test1 Domain Grid Config
- Test1 RX Antenna Array Config
- Test1 TX Antenna Array Config
- Default Calibration Bounds
- Default RF Parameters
- Test1 Calibration Bounds
- Test1 RF Parameters
- Default Validation Thresholds
- Test1 Validation Thresholds
- Windows Pipeline Runner (run.ps1)

## God Nodes (most connected - your core abstractions)
1. `Core Pipeline (`src/`)` - 88 edges
2. `bindEvents()` - 48 edges
3. `create_app()` - 38 edges
4. `load_config()` - 38 edges
5. `Frontend (`web/`)` - 28 edges
6. `WhatIfEngine` - 25 edges
7. `AppState` - 24 edges
8. `run_calibration()` - 21 edges
9. `_sanitize_json()` - 20 edges
10. `run_simulation()` - 20 edges

## Surprising Connections (you probably didn't know these)
- `Smart Lookup Routing (Minimize Tokens & Latency)` --references--> `load_config()`  [INFERRED]
  AGENTS.md → src/config.py
- `Smart Lookup Routing (Minimize Tokens & Latency)` --references--> `load_config()`  [INFERRED]
  CLAUDE.md → src/config.py
- `Core Pipeline (`src/`)` --references--> `_build_measured_grids()`  [INFERRED]
  INDEX.md → src/app.py
- `Core Pipeline (`src/`)` --references--> `_collect_run_metrics_entry()`  [INFERRED]
  INDEX.md → src/app.py
- `Core Pipeline (`src/`)` --references--> `create_app()`  [INFERRED]
  INDEX.md → src/app.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Five-Way Continuous Material Calibration Optimizer Suite** — docs_roadmap_plan_adam_optimizer, docs_roadmap_plan_continuous_bo_optimizer, docs_roadmap_plan_lbfgsb_optimizer, docs_roadmap_plan_pso_optimizer, docs_roadmap_plan_pso_adam_hybrid [EXTRACTED 1.00]
- **Interactive 3D & What-If Web GUI Architecture** — web_index_gui_shell, web_index_whatif_edit_builder, web_index_3d_webgl_viewport, web_index_kpi_telemetry_panel, web_index_vienna_area_picker_modal, web_index_pipeline_config_studio_modal, web_index_run_results_dashboard_modal [EXTRACTED 1.00]
- **Joint Ray-Tracer, Input and Material Calibration Loop** — docs_roadmap_plan_ray_tracer_calibration, docs_roadmap_plan_uncertain_input_calibration, docs_roadmap_plan_material_calibration_benchmark, docs_roadmap_plan_joint_calibration_protocol [EXTRACTED 1.00]
- **LTE cell_id Join & Validation Ecosystem** — data_raw_cell_info_readme_lte_cell_schema, data_raw_scanner_readme_lte_scanner_schema, data_raw_phone_readme_lte_ue_schema, readme_two_tier_validation_and_calibration [EXTRACTED 1.00]
- **End-to-End Vienna Building Material Calibration Pipeline** — materials_plan_measurement_contract, materials_plan_building_partition_pipeline, materials_plan_categorical_bo, materials_plan_differentiable_adam, materials_plan_portable_state_integration [EXTRACTED 1.00]
- **Vienna 4G/5G Drive-Test Dataset Components** — data_raw_readme_vienna_drive_test_dataset, data_raw_cell_info_readme_estimated_cell_deployment, data_raw_city_model_readme_vienna_city_model, data_raw_phone_readme_ue_drive_test, data_raw_scanner_readme_scanner_measurements [EXTRACTED 1.00]

## Communities (44 total, 1 thin omitted)

### Community 0 - "Three.js WebGL Frontend"
Cohesion: 0.08
Nodes (91): Frontend (`web/`), addCurrentEdit(), animateCameraTo(), applyAreaPreset(), applyColorPreset(), applySceneColors(), b64ToFloat32(), b64ToUint32() (+83 more)

### Community 1 - "test_app.py"
Cohesion: 0.11
Nodes (11): Configuration, Runners & Plans, Telecom-Digital-Twin Codebase Index, Tests (`tests/`), _find_free_port(), _get_json(), gui_base_url(), _post_json(), _terminate_process_tree() (+3 more)

### Community 2 - "3D Scene & Geometry Builder"
Cohesion: 0.13
Nodes (12): ensure_dirs(), _attach_terrain_and_building(), build_outdoor_mask(), _join_sorted_unique(), prepare_cells(), _prepare_measurements(), prepare_phone(), prepare_scanner() (+4 more)

### Community 3 - "area_crop.py"
Cohesion: 0.13
Nodes (9): get_vienna_overview(), build_vienna_overview(), crop_area_rasters(), crop_geotiff_exact_1m(), inspect_geotiff_meta(), load_active_rasters(), _meta_matches(), validate_domain_in_tif_bounds() (+1 more)

### Community 4 - "Roadmap & Material Calibration Plans"
Cohesion: 0.12
Nodes (30): Adam Differentiable Material Optimizer, Agentic AI-Assisted Digital Twin Workflow, Hoydis et al., Learning Radio Environments (arXiv:2311.18558v1), Zhang et al., oneTwin (arXiv:2601.03216v1), Aït Aoudia et al., Sionna RT Technical Report (arXiv:2504.21719v3), Beyraghi et al., Site-Specific RIS Deployment (arXiv:2510.09478v1), Colab Budget, Reliability Drills and Release Controls, Continuous Bayesian Optimization (GP-EI) (+22 more)

### Community 5 - "Project Docs & Vienna Dataset"
Cohesion: 0.10
Nodes (33): 5G NR Cell Info Table Schema (NSA Auxiliary IDs), Estimated Cell Deployment Information (Inferred Metadata), LTE Cell Info Table Schema, Baukörpermodell Building Height Raster (bkm_complete_31287.tif), Geländemodell Terrain Elevation Raster (glm_complete_31287.tif), Stadtvermessung Wien Open Government Data (CC BY 4.0), Vienna Building and Terrain Model (BKM & GLM), 5G NR NSA UE Measurement Schema (+25 more)

### Community 6 - "Calibration & Validation Pipeline"
Cohesion: 0.12
Nodes (11): compute_composite_kpis(), compute_earfcn_kpis(), load_simulation_cache(), local_xy_to_grid_rc(), summarize_outdoor_kpis(), compute_error_metrics(), evaluate_best_server(), evaluate_per_cell_id() (+3 more)

### Community 7 - "What-If Scenario Edits & Deltas"
Cohesion: 0.07
Nodes (20): Smart Lookup Routing (Minimize Tokens & Latency), Telecom-Digital-Twin Codebase Navigation Rules, Updating the Graph, Smart Lookup Routing (Minimize Tokens & Latency), Telecom-Digital-Twin Codebase Navigation Rules, Updating the Graph, apply_scenario_edits(), _as_int_set() (+12 more)

### Community 8 - "RF Link Budget & Physics"
Cohesion: 0.11
Nodes (8): fspl_db(), sector_orientation_rad(), _boresight_vec(), test_auto_batch_size_ray_budget(), test_earfcn_mapping(), test_free_space_link_budget_and_array_gain(), test_itu_material_sub_1ghz(), test_orientation_boresight_vectors()

### Community 9 - "FastAPI Server & Schemas"
Cohesion: 0.10
Nodes (12): Core Pipeline (`src/`), build_web_geometry(), get_geometry(), EditItem, ExportRequest, _parse_args(), RunAreaRequest, RunPipelineRequest (+4 more)

### Community 10 - "FastAPI Routes & Run Lifecycle"
Cohesion: 0.11
Nodes (18): _clean_config_dict(), create_app(), delete_run(), get_area_job_status(), get_configs(), get_results(), get_results_plot(), get_runs() (+10 more)

### Community 11 - "Multi-Band Sionna RT Simulator"
Cohesion: 0.15
Nodes (8): auto_batch_size_for_grid(), load_simulation_context(), _run_earfcn_worker_in_process(), run_simulation(), SimulationContext, trace_cells_for_earfcn(), _trace_earfcn_in_subprocess(), _run_chunk_subprocess()

### Community 12 - "Spatial Calibration Optimization"
Cohesion: 0.14
Nodes (7): assign_spatial_train_mask(), _eval_split_per_cell(), _pick_best_candidate(), run_calibration(), _score_sector_candidates(), _trace_and_score_stage(), path_gain_to_rsrp_dbm()

### Community 13 - "Colab & Environment Setup Script"
Cohesion: 0.28
Nodes (19): dataset_ready(), download_from_gdrive(), extract_drive_id(), install_cloudflared(), install_system_packages(), install_uv_if_missing(), PATH, place_geotiff() (+11 more)

### Community 14 - "GUI AppState & Metric Caching"
Cohesion: 0.15
Nodes (6): AppState, _worker(), _build_measured_grids(), _collect_run_metrics_entry(), _read_json_safe(), _summarize_validation_blob()

### Community 15 - "2D Coverage & Dashboard Plots"
Cohesion: 0.19
Nodes (5): draw_sectors(), _finish_map(), generate_all_plots(), _overlay_buildings_and_towers(), _save_fig()

### Community 16 - "whatif.py"
Cohesion: 0.09
Nodes (6): _parse_args(), run_retrace_worker(), earfcn_to_band_info(), _parse_args(), _parse_args(), _parse_args()

### Community 17 - "test_runs_and_area.py"
Cohesion: 0.18
Nodes (6): resolve_center_from_enb(), resolve_center_from_latlon(), _auto_run_name(), configure_named_run(), test_center_resolution_and_named_run_snapshot(), test_westbahnhof_geotiff_crop()

### Community 18 - "What-If Async API Endpoints"
Cohesion: 0.11
Nodes (14): get_compare(), get_heatmap(), _work(), get_state(), _work(), post_export(), post_reset(), post_switch_base() (+6 more)

### Community 19 - "load_config"
Cohesion: 0.17
Nodes (7): _build_paths(), list_saved_runs(), load_config(), save_config_snapshot(), _summarize_run_dir(), _parse_args(), _print_runs_table()

### Community 20 - "Default Scene Config (YAML)"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 21 - "Test1 Scene Config (YAML)"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 22 - "Linux Pipeline Runner (run.sh)"
Cohesion: 0.27
Nodes (10): invoke_py_step(), PYTHONIOENCODING, PYTHONUNBUFFERED, require_val(), run.sh script, initialize_venv(), write_step(), usage() (+2 more)

### Community 23 - "Sionna Scene RF & Materials"
Cohesion: 0.25
Nodes (4): apply_scattering_coefficients(), _build_planar_array(), configure_scene_rf(), extend_itu_materials()

### Community 24 - "run_build_scene"
Cohesion: 0.19
Nodes (7): build_buildings_mesh(), build_measurement_surface(), _build_regular_surface_mesh(), build_terrain_mesh(), check_scene_and_tx_clearance(), run_build_scene(), write_scene_xml()

### Community 25 - "Default Ray-Tracing Config"
Cohesion: 0.20
Nodes (10): ray_tracing, diffraction, diffuse_reflection, edge_diffraction, los, max_depth, refraction, samples_per_tx (+2 more)

### Community 26 - "Test1 Ray-Tracing Config"
Cohesion: 0.20
Nodes (10): ray_tracing, diffraction, diffuse_reflection, edge_diffraction, los, max_depth, refraction, samples_per_tx (+2 more)

### Community 27 - ".mcp.json"
Cohesion: 0.67
Nodes (3): /home/ahmad/miniforge3/envs/colab/bin/python, graphify-code, graphify-papers

### Community 28 - "Default Project & GUI Config"
Cohesion: 0.25
Nodes (7): gui, host, port, project, crs, name, operator

### Community 29 - "Test1 Project & GUI Config"
Cohesion: 0.25
Nodes (7): gui, host, port, project, crs, name, operator

### Community 30 - "Default Domain Grid Config"
Cohesion: 0.29
Nodes (7): domain, cell_size_m, center_x, center_y, eval_half_m, rx_height_m, sim_half_m

### Community 31 - "Default RX Antenna Array Config"
Cohesion: 0.29
Nodes (7): rx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 32 - "Default TX Antenna Array Config"
Cohesion: 0.29
Nodes (7): tx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 33 - "Test1 Domain Grid Config"
Cohesion: 0.29
Nodes (7): domain, cell_size_m, center_x, center_y, eval_half_m, rx_height_m, sim_half_m

### Community 34 - "Test1 RX Antenna Array Config"
Cohesion: 0.29
Nodes (7): rx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 35 - "Test1 TX Antenna Array Config"
Cohesion: 0.29
Nodes (7): tx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 37 - "Default Calibration Bounds"
Cohesion: 0.40
Nodes (5): calibration_bounds, azimuth_deg, electrical_tilt_deg, height_m, rs_power_dbm

### Community 38 - "Default RF Parameters"
Cohesion: 0.40
Nodes (5): rf, earfcns, feeder_loss_db, noise_floor_dbm, vehicle_loss_db

### Community 39 - "Test1 Calibration Bounds"
Cohesion: 0.40
Nodes (5): calibration_bounds, azimuth_deg, electrical_tilt_deg, height_m, rs_power_dbm

### Community 40 - "Test1 RF Parameters"
Cohesion: 0.40
Nodes (5): rf, earfcns, feeder_loss_db, noise_floor_dbm, vehicle_loss_db

### Community 41 - "Default Validation Thresholds"
Cohesion: 0.50
Nodes (4): validation, exclude_indoor_gnss, min_measured_rsrp_dbm, min_simulated_rsrp_dbm

### Community 42 - "Test1 Validation Thresholds"
Cohesion: 0.50
Nodes (4): validation, exclude_indoor_gnss, min_measured_rsrp_dbm, min_simulated_rsrp_dbm

### Community 43 - "Windows Pipeline Runner (run.ps1)"
Cohesion: 0.83
Nodes (3): Invoke-PyStep(), Initialize-Venv(), Write-Step()

## Knowledge Gaps
- **13 isolated node(s):** `PATH`, `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `VDT_CONFIG`, `VDT_RUN_NAME` (+8 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 327 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Core Pipeline (`src/`)` connect `FastAPI Server & Schemas` to `test_app.py`, `3D Scene & Geometry Builder`, `area_crop.py`, `Calibration & Validation Pipeline`, `What-If Scenario Edits & Deltas`, `RF Link Budget & Physics`, `FastAPI Routes & Run Lifecycle`, `Multi-Band Sionna RT Simulator`, `Spatial Calibration Optimization`, `GUI AppState & Metric Caching`, `2D Coverage & Dashboard Plots`, `whatif.py`, `test_runs_and_area.py`, `What-If Async API Endpoints`, `load_config`, `Sionna Scene RF & Materials`, `run_build_scene`?**
  _High betweenness centrality (0.224) - this node is a cross-community bridge._
- **Are the 87 inferred relationships involving `Core Pipeline (`src/`)` (e.g. with `_build_measured_grids()` and `build_web_geometry()`) actually correct?**
  _`Core Pipeline (`src/`)` has 87 INFERRED edges - model-reasoned connections that need verification._
- **What connects `PATH`, `PYTHONIOENCODING`, `PYTHONUNBUFFERED` to the rest of the system?**
  _13 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Three.js WebGL Frontend` be split into smaller, more focused modules?**
  _Cohesion score 0.07915808739418898 - nodes in this community are weakly interconnected._
- **Why does `Telecom-Digital-Twin Codebase Index` connect `test_app.py` to `Three.js WebGL Frontend`, `FastAPI Server & Schemas`?**
  _High betweenness centrality (0.139) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `bindEvents()` (e.g. with `Frontend (`web/`)` and `addCurrentEdit()`) actually correct?**
  _`bindEvents()` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `test_app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10826210826210826 - nodes in this community are weakly interconnected._