# Graph Report - Telecom-Digital-Twin  (2026-12-16)

## Corpus Check
- 79 files · ~121,204 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 3)

## Summary
- 1511 nodes · 3839 edges · 86 communities (71 shown, 15 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 274 edges (avg confidence: 0.93)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `89d31e9e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Three.js WebGL Frontend
- test_app.py
- 3D Scene & Geometry Builder
- area_crop.py
- Roadmap & Material Calibration Plans
- Project Docs & Vienna Dataset
- Core Pipeline (`src/`)
- What-If Scenario Edits & Deltas
- test_development.py
- FastAPI Server & Schemas
- FastAPI Routes & Run Lifecycle
- test_physics.py
- calibrate.py
- Colab & Environment Setup Script
- GUI AppState & Metric Caching
- 2D Coverage & Dashboard Plots
- pandas
- .start_pipeline_job
- What-If Async API Endpoints
- load_config
- Default Scene Config (YAML)
- Test1 Scene Config (YAML)
- Linux Pipeline Runner (run.sh)
- preflight.py
- _trace_earfcn_in_subprocess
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
- render_heatmap_png
- Default Calibration Bounds
- Default RF Parameters
- Test1 Calibration Bounds
- Test1 RF Parameters
- Default Validation Thresholds
- Test1 Validation Thresholds
- Windows Pipeline Runner (run.ps1)
- test_runs.py
- runs.py
- test_splits.py
- test_preflight.py
- phase-1/ISSUE_RESOLUTION.md
- test_metrics.py
- TrialContext
- run_development
- splits.py
- make_splits
- make_road_segment_splits
- score
- build_predictions_table
- metrics.py
- Numbered Findings
- Numbered Findings
- Numbered Findings
- Numbered Findings
- assign_stable_row_ids
- compute_smooth_monotonic_loss
- hash_cell_table
- assign_spatial_train_mask
- 2. Shared Data, Subprocess, Persistence & Physics Contracts
- Master Execution Plan — Week 1 & Week 2 (Revision 4 — Full Phase Calibration & Optimization Technique Suite)
- Phase 0 Issue Resolution Log
- Project Context — Vienna Operator A Digital Network Twin
- Agent Assignments — Implementation & Independent Review Organization
- Completed Audit & Planning Artifacts
- bootstrap_paired_diff
- test_metrics_imports_without_gpu_libraries
- test_cpu_only_import_without_gpu_libs
- Dependency Graph — All 25 Implementation Tickets (Revision 2 — Cycle-Free Exact `dispatch.json` Parity)
- Experiment Results Ledger
- Exclusive File Ownership Matrix (Revision 4 — Strict Single-Agent Ownership)
- Phase 0 Summary — Project Audit & Implementation Plan (Revision 4b)
- Automated Test Results Log
- _collect_run_metrics_entry
- APPROVAL_HISTORY.md
- BLOCKERS.md
- WEEK_1_REPORT.md
- WEEK_2_REPORT.md

## God Nodes (most connected - your core abstractions)
1. `Core Pipeline (`src/`)` - 88 edges
2. `bindEvents()` - 48 edges
3. `load_config()` - 47 edges
4. `create_trial()` - 38 edges
5. `create_app()` - 38 edges
6. `run_development()` - 34 edges
7. `make_splits()` - 34 edges
8. `run_calibration()` - 33 edges
9. `make_road_segment_splits()` - 33 edges
10. `score()` - 31 edges

## Surprising Connections (you probably didn't know these)
- `1. Phase-to-Ticket Mapping (25/25 Intact Tickets — Zero Splits, Zero DAG Cycles)` --references--> `TrialContext`  [INFERRED]
  docs/implementation/MASTER_PLAN.md → src/experiments/runs.py
- `1. Existing vs. Proposed Modular Architecture` --references--> `WhatIfEngine`  [INFERRED]
  docs/implementation/ARCHITECTURE.md → src/whatif.py
- `1. Existing System Capabilities (Verified at `89d31e9`)` --references--> `extend_itu_materials()`  [INFERRED]
  docs/implementation/PROJECT_CONTEXT.md → src/rf_model.py
- `4. [HIGH] Experiment trial directories under `outputs/runs/<unique-id>/` pollute `list_saved_runs()` and expose GUI/`-ListRuns` to crash on non-atomic YAML writes` --references--> `list_saved_runs()`  [INFERRED]
  docs/implementation/reviews/phase-0/ENGINEERING_REVIEW.md → src/config.py
- `6. [HIGH] Scoped edits for `src/calibrate.py`, `src/build_scene.py`, and `src/rf_model.py` omit critical safety/correctness seams` --references--> `check_scene_and_tx_clearance()`  [INFERRED]
  docs/implementation/reviews/phase-0/ENGINEERING_REVIEW.md → src/build_scene.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Five-Way Continuous Material Calibration Optimizer Suite** — docs_roadmap_plan_adam_optimizer, docs_roadmap_plan_continuous_bo_optimizer, docs_roadmap_plan_lbfgsb_optimizer, docs_roadmap_plan_pso_optimizer, docs_roadmap_plan_pso_adam_hybrid [EXTRACTED 1.00]
- **Interactive 3D & What-If Web GUI Architecture** — web_index_gui_shell, web_index_whatif_edit_builder, web_index_3d_webgl_viewport, web_index_kpi_telemetry_panel, web_index_vienna_area_picker_modal, web_index_pipeline_config_studio_modal, web_index_run_results_dashboard_modal [EXTRACTED 1.00]
- **Joint Ray-Tracer, Input and Material Calibration Loop** — docs_roadmap_plan_ray_tracer_calibration, docs_roadmap_plan_uncertain_input_calibration, docs_roadmap_plan_material_calibration_benchmark, docs_roadmap_plan_joint_calibration_protocol [EXTRACTED 1.00]
- **LTE cell_id Join & Validation Ecosystem** — data_raw_cell_info_readme_lte_cell_schema, data_raw_scanner_readme_lte_scanner_schema, data_raw_phone_readme_lte_ue_schema, readme_two_tier_validation_and_calibration [EXTRACTED 1.00]
- **End-to-End Vienna Building Material Calibration Pipeline** — materials_plan_measurement_contract, materials_plan_building_partition_pipeline, materials_plan_categorical_bo, materials_plan_differentiable_adam, materials_plan_portable_state_integration, materials_plan_continuous_bo, materials_plan_lbfgsb, materials_plan_pso, materials_plan_pso_adam [EXTRACTED 1.00]
- **Vienna 4G/5G Drive-Test Dataset Components** — data_raw_readme_vienna_drive_test_dataset, data_raw_cell_info_readme_estimated_cell_deployment, data_raw_city_model_readme_vienna_city_model, data_raw_phone_readme_ue_drive_test, data_raw_scanner_readme_scanner_measurements [EXTRACTED 1.00]

## Communities (86 total, 15 thin omitted)

### Community 0 - "Three.js WebGL Frontend"
Cohesion: 0.08
Nodes (91): Frontend (`web/`), addCurrentEdit(), animateCameraTo(), applyAreaPreset(), applyColorPreset(), applySceneColors(), b64ToFloat32(), b64ToUint32() (+83 more)

### Community 1 - "test_app.py"
Cohesion: 0.12
Nodes (10): Tests (`tests/`), _find_free_port(), _get_json(), gui_base_url(), _post_json(), _terminate_process_tree(), test_geometry_and_heatmap(), test_index_and_state() (+2 more)

### Community 2 - "3D Scene & Geometry Builder"
Cohesion: 0.09
Nodes (17): build_buildings_mesh(), build_measurement_surface(), _build_regular_surface_mesh(), build_terrain_mesh(), run_build_scene(), write_scene_xml(), _attach_terrain_and_building(), build_outdoor_mask() (+9 more)

### Community 3 - "area_crop.py"
Cohesion: 0.09
Nodes (18): Architecture & Methodology Decisions Log (Revision 4 — Full Phase Technique Suite), delete_run(), build_vienna_overview(), crop_area_rasters(), crop_geotiff_exact_1m(), inspect_geotiff_meta(), load_active_rasters(), _meta_matches() (+10 more)

### Community 4 - "Roadmap & Material Calibration Plans"
Cohesion: 0.11
Nodes (34): Adam Differentiable Material Optimizer, Agentic AI-Assisted Digital Twin Workflow, Hoydis et al., Learning Radio Environments (arXiv:2311.18558v1), Zhang et al., oneTwin (arXiv:2601.03216v1), Aït Aoudia et al., Sionna RT Technical Report (arXiv:2504.21719v3), Beyraghi et al., Site-Specific RIS Deployment (arXiv:2510.09478v1), Colab Budget, Reliability Drills and Release Controls, Continuous Bayesian Optimization (GP-EI) (+26 more)

### Community 5 - "Project Docs & Vienna Dataset"
Cohesion: 0.10
Nodes (33): 5G NR Cell Info Table Schema (NSA Auxiliary IDs), Estimated Cell Deployment Information (Inferred Metadata), LTE Cell Info Table Schema, Baukörpermodell Building Height Raster (bkm_complete_31287.tif), Geländemodell Terrain Elevation Raster (glm_complete_31287.tif), Stadtvermessung Wien Open Government Data (CC BY 4.0), Vienna Building and Terrain Model (BKM & GLM), 5G NR NSA UE Measurement Schema (+25 more)

### Community 6 - "Core Pipeline (`src/`)"
Cohesion: 0.10
Nodes (14): Core Pipeline (`src/`), _build_measured_grids(), compute_composite_kpis(), compute_earfcn_kpis(), load_simulation_cache(), local_xy_to_grid_rc(), summarize_outdoor_kpis(), compute_error_metrics() (+6 more)

### Community 7 - "What-If Scenario Edits & Deltas"
Cohesion: 0.10
Nodes (13): apply_scenario_edits(), _as_int_set(), _compute_neighbor_impact(), _compute_stats_deltas(), _select_edit_mask(), WhatIfEngine, engine(), test_instant_power_edit_band_isolation() (+5 more)

### Community 8 - "test_development.py"
Cohesion: 0.08
Nodes (22): Exclusively Owned Changes, make_dev_views(), _build_synthetic_cells(), _make_base_cfg(), _make_fake_hooks(), full_simulator(), stage_tracer(), _make_synthetic_dataset() (+14 more)

### Community 9 - "FastAPI Server & Schemas"
Cohesion: 0.09
Nodes (9): build_web_geometry(), get_geometry(), EditItem, ExportRequest, _parse_args(), SaveConfigRequest, ScenarioRequest, SwitchBaseRequest (+1 more)

### Community 10 - "FastAPI Routes & Run Lifecycle"
Cohesion: 0.11
Nodes (16): _clean_config_dict(), create_app(), get_area_job_status(), get_configs(), get_results_plot(), get_runs(), get_single_config(), get_vienna_overview() (+8 more)

### Community 11 - "test_physics.py"
Cohesion: 0.08
Nodes (14): 3. Minimal Targeted Edits to Existing Modules (Strictly Opt-In), 3. Verified Codebase Defects & Technical Gaps (Inspected at Source), check_scene_and_tx_clearance(), apply_scattering_coefficients(), _build_planar_array(), configure_scene_rf(), extend_itu_materials(), fspl_db() (+6 more)

### Community 12 - "calibrate.py"
Cohesion: 0.12
Nodes (13): assign_spatial_train_mask(), _atomic_write_csv(), _atomic_write_json(), _atomic_write_parquet(), _eval_split_per_cell(), _lookup_roof_z(), _pick_best_candidate(), _recompute_post_power_kpis() (+5 more)

### Community 13 - "Colab & Environment Setup Script"
Cohesion: 0.28
Nodes (19): dataset_ready(), download_from_gdrive(), extract_drive_id(), install_cloudflared(), install_system_packages(), install_uv_if_missing(), PATH, place_geotiff() (+11 more)

### Community 15 - "2D Coverage & Dashboard Plots"
Cohesion: 0.14
Nodes (6): draw_sectors(), _finish_map(), generate_all_plots(), _overlay_buildings_and_towers(), _save_fig(), earfcn_to_band_info()

### Community 16 - "pandas"
Cohesion: 0.12
Nodes (7): _parse_args(), run_retrace_worker(), load_simulation_context(), _parse_args(), SimulationContext, _parse_args(), _parse_args()

### Community 17 - ".start_pipeline_job"
Cohesion: 0.29
Nodes (3): _worker(), RunAreaRequest, RunPipelineRequest

### Community 18 - "What-If Async API Endpoints"
Cohesion: 0.15
Nodes (12): get_compare(), get_heatmap(), _work(), get_state(), _work(), post_export(), post_reset(), post_switch_base() (+4 more)

### Community 19 - "load_config"
Cohesion: 0.11
Nodes (14): Smart Lookup Routing (Minimize Tokens & Latency), Telecom-Digital-Twin Codebase Navigation Rules, Updating the Graph, Smart Lookup Routing (Minimize Tokens & Latency), Telecom-Digital-Twin Codebase Navigation Rules, Updating the Graph, 2.1 Trial Isolation, Subprocess Boundary, Atomic I/O & Manifest v1 (`W1-03`), Risk Register — Scientific, Engineering & Compute Risks (Revision 4) (+6 more)

### Community 20 - "Default Scene Config (YAML)"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 21 - "Test1 Scene Config (YAML)"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 22 - "Linux Pipeline Runner (run.sh)"
Cohesion: 0.27
Nodes (10): invoke_py_step(), PYTHONIOENCODING, PYTHONUNBUFFERED, require_val(), run.sh script, initialize_venv(), write_step(), usage() (+2 more)

### Community 23 - "preflight.py"
Cohesion: 0.08
Nodes (20): _assert_inventory_redacted(), _atomic_write_text(), _build_arg_parser(), build_reference_replay_report(), _collect_git_info(), _collect_host_info(), _collect_package_versions(), _fingerprint_raw_file() (+12 more)

### Community 24 - "_trace_earfcn_in_subprocess"
Cohesion: 0.18
Nodes (9): 1. [CRITICAL] Subprocess worker boundary breaks custom scenes (`W1-22`), 20 m grids (`W2-09`), and material overrides (`W2-10`), and misses stale `VDT_RUN_NAME`/`VDT_BATCH_SIZE` leaks, Remaining Risks, ensure_dirs(), auto_batch_size_for_grid(), _run_earfcn_worker_in_process(), run_simulation(), trace_cells_for_earfcn(), _trace_earfcn_in_subprocess() (+1 more)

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

### Community 44 - "test_runs.py"
Cohesion: 0.10
Nodes (26): can_reuse_completed(), create_trial(), TrialSpec, verify_build_paths_consistency(), build_worker_env(), _load_worker_config(), _make_fake_scene_and_processed(), _make_sample_cells_df() (+18 more)

### Community 46 - "runs.py"
Cohesion: 0.10
Nodes (22): atomic_save_config_snapshot(), atomic_save_npy(), _atomic_tmp_path(), atomic_write_bytes(), atomic_write_parquet(), atomic_write_text(), atomic_write_yaml(), _build_trial_paths() (+14 more)

### Community 47 - "test_splits.py"
Cohesion: 0.10
Nodes (20): select_independent_region(), _build_track_rows(), _default_cfg(), _make_city_cluster(), _min_dist_between(), test_independent_region_accepts_valid_chebyshev_and_enforces_all_gates(), test_independent_region_automatic_grid_search_without_explicit_candidates(), test_independent_region_rejects_diagonal_2830_2830() (+12 more)

### Community 48 - "test_preflight.py"
Cohesion: 0.12
Nodes (12): block_gpu_imports(), _BlockGpuImportsFinder, _make_synthetic_cfg(), test_broken_symlink_directory_and_invalid_sample_size(), test_cli_writes_inventory_and_report_without_gpu(), test_cpu_import_and_probe_with_gpu_libs_blocked(), test_missing_raw_files_exact_blockers_and_zero_gpu_launches(), test_nvidia_smi_ready_and_failure_handling() (+4 more)

### Community 49 - "phase-1/ISSUE_RESOLUTION.md"
Cohesion: 0.06
Nodes (23): 25-Ticket Tracker (All 25 Intact IDs Preserved), Implementation Progress Tracker (Revision 4 — Dual-Axis Code/Fixture vs. GPU Evidence Tracking), Phase Status Summary, Independent recheck on 16 December 2026, Phase 1 engineering review, Explicitly Blocked Physical / GPU Checks (`BLK-001`), Phase 1 Implementation Report — Baseline & Scientific Validation, Real Vienna Data Audits (`outputs/runs/phase1_cpu_audit/experiment/`) (+15 more)

### Community 50 - "test_metrics.py"
Cohesion: 0.10
Nodes (15): _default_cfg(), _make_pred_df(), test_active_splits_filter_never_includes_buffer_excluded(), test_dec004_noise_calibrated_support_guard_and_artifacts(), test_duplicate_row_id_and_channel_mismatch_raise(), test_equal_four_carrier_weighting_with_unequal_counts(), test_feeder_loss_applied_once_and_path_gain_validation(), test_link_tile_aggregation_and_min_samples_diagnostics() (+7 more)

### Community 51 - "TrialContext"
Cohesion: 0.10
Nodes (7): append_event(), atomic_write_json(), _json_default(), read_events(), TrialContext, _utc_now_iso(), test_atomic_io_and_npy_no_double_extension_and_torn_events()

### Community 52 - "run_development"
Cohesion: 0.12
Nodes (12): Independent recheck on 2026-12-16, Phase 1 scientific and RF review, Supporting evidence, _circular_angle_diff_deg(), FrozenCells, _guard_fit_rows(), _guard_val_rows(), _resolve_development_run_dir() (+4 more)

### Community 53 - "splits.py"
Cohesion: 0.14
Nodes (12): _atomic_write_json(), _atomic_write_parquet(), _canonical_json_sha256(), _circular_heading_diff_deg(), compute_split_hash(), _format_buffer_tag(), _grid_axis(), _in_tif_bounds() (+4 more)

### Community 54 - "make_splits"
Cohesion: 0.15
Nodes (12): Phase 1 experiments, _align_split_and_scanner(), audit_spatial_splits(), _block_ids(), make_region_split_table(), make_splits(), _resolve_earfcn_series(), _resolve_row_ids() (+4 more)

### Community 55 - "make_road_segment_splits"
Cohesion: 0.13
Nodes (10): _apply_symmetric_buffer(), _axial_angle_diff_deg(), _count_unique_tiles(), _extract_unique_snapshots(), make_road_segment_splits(), _merge_corridors_non_transitive(), _pairwise_min_dists(), _segment_principal_axis_deg() (+2 more)

### Community 56 - "score"
Cohesion: 0.14
Nodes (9): _align_predictions_to_eligible(), _compute_paired_error_stats(), _equal_weighted_summary(), _repeat_std_for_carrier(), _resolve_policy(), _sanitize_json_value(), score(), _score_single_unit() (+1 more)

### Community 57 - "build_predictions_table"
Cohesion: 0.20
Nodes (8): aggregate_link_tiles(), _block_50m_ids(), build_predictions_table(), _check_not_tier2_or_phone(), _count_buffer_excluded(), _infer_effective_path_gain(), _normalize_prediction_frame(), _resolve_earfcn_array()

### Community 58 - "metrics.py"
Cohesion: 0.23
Nodes (8): _atomic_write_csv(), _atomic_write_json(), _atomic_write_parquet(), _band_name_safe(), build_support_table(), _has_tile_columns(), save_scoring_artifacts(), _sha256_file()

### Community 59 - "Numbered Findings"
Cohesion: 0.13
Nodes (14): 1. [CRITICAL] `DEC-003` Hard `-135 dBm` Cutoff + Fixed `30 dB` Penalty Introduces an Inverted Incentive, Breaks $C^1$ Smoothness for L-BFGS-B/Adam, and Falsely Fails `W1-07` Gradient Verification, 2. [HIGH] Unresolved Observation-Population Contradiction (Raw Rows vs. 10 m Link Tiles), 3. [HIGH] GPU Compute Budget Arithmetic Contradiction & Missing Search-Panel Specification, 4. [HIGH] Statistical Power & Support-Guard Traps: EARFCN 2850 Single-Tile Cliff and Tiny 200 m Validation Cluster Count, 5. [HIGH] `DEC-001` (2 Global Groups) × `DEC-004` (`>= 0.5 dB`) Collision, `S_ground = 0.0` Parameterization Singularity, and Literature Misalignment, 6. [HIGH] Optimizer Fairness Gaps: Budget Clock Definition, Checkpoint Selection Bias, `DEC-005` Hyperparameters, and `NUMERICAL_ONLY` Fallback, 7. [MEDIUM] Missing Controls & Ablation Ambiguities, 8. [LOW / SUGGESTION] Explicit Monte Carlo Seed-Transfer Check & Quantitative Freeze Threshold in `W2-10` (+6 more)

### Community 60 - "Numbered Findings"
Cohesion: 0.14
Nodes (13): 10. [LOW] Graphify `affected` impact claims in `ARCHITECTURE.md` §3 omit verified callers, 2. [HIGH] Missed top-level GPU imports in `src/simulator.py`, `src/build_scene.py`, and `src/calibrate.py` block the local CPU `.venv` test strategy, 3. [HIGH] Legacy `run.ps1 -Test`, `run.sh --test`, and `app.py` Pipeline Studio `test` stage will break if `tests/experiments/` requires `requirements-experiments.txt` packages, 4. [HIGH] Experiment trial directories under `outputs/runs/<unique-id>/` pollute `list_saved_runs()` and expose GUI/`-ListRuns` to crash on non-atomic YAML writes, 5. [HIGH] `DEPENDENCIES.md` introduces a DAG inversion (`W2-11 -> W1-08[4B]`), runs `W2-24` before final protocol freeze, and miscomputes the critical path, 6. [HIGH] Scoped edits for `src/calibrate.py`, `src/build_scene.py`, and `src/rf_model.py` omit critical safety/correctness seams, 7. [MEDIUM] Checkpoint recovery, cross-VM monotonic `Budget` clock, `L-BFGS-B` non-resumability, and NumPy `.npy` atomic-write pitfall are underspecified, 8. [MEDIUM] Cache identity omits `rt_overrides`, `outdoor_mask_npy`, RF/array settings, library versions, and batching; doc-edit invalidation hazard unaddressed (+5 more)

### Community 61 - "Numbered Findings"
Cohesion: 0.14
Nodes (13): 1. [CRITICAL] Perverse Support-Dropping Incentive and Non-Smooth Discontinuity in the `-135 dBm` + `30.0 dB` Penalized Objective, 2. [HIGH] Unspecified Material Schema, Lossless `very_dry_ground` Conductivity Dead-Zone, and `0.5 m` Ground Slab Fabry-Pérot Resonance, 3. [HIGH] Boundary Stationary Trap at `S_ground = 0.0` (Invalid Centered FD) and Derivative Singularity at `S = 1.0`, 4. [HIGH] Differentiable `RadioMapSolver(loop_mode="evaluated")` Unreconciled with `extend_scene_with_mesh`, `diffraction=True` Multi-Call Crashes, AD Tape VRAM OOM, and Dr.Jit `log(0)` NaN Poisoning, 5. [HIGH] Cross-Layer Identifiability and `+3.35 dB` Systematic Bias Compensation Across RT Screening (`W2-09`), Inputs (`W1-23`), and Materials (`W2-18`/`W2-25`), 6. [MEDIUM] Multi-Carrier Roof Clearance, Negative Tilt, RET Scope, and L2-vs-L1 Stage C Power Bugs in Calibration Design, 7. [MEDIUM] Row-Level vs. Tile-Level Weighting Inconsistency, Sparse EARFCN `2850` 200 m Cluster Variance, and `20 m` Grid Straddling `50 m` Holdout Blocks, 8. [LOW] Fragile Substring Material Matching and Unstated Fixed RF Assumptions (+5 more)

### Community 62 - "Numbered Findings"
Cohesion: 0.14
Nodes (13): Finding 1 — [CRITICAL] Splitting `W1-07` and `W1-08` Across Phases 2 and 4 Introduces a Canonical DAG Cycle and Violates the Protocol-Freeze Gate, Finding 2 — [CRITICAL] Unrunnable Legacy Regression Gate & Unaddressed Top-Level GPU Imports on CPU-Only Local Track, Finding 3 — [HIGH] Missing Acceptance-Test, Edge-Case, Failure/Timeout/Recovery, and Label-Poisoning Specifications in `docs/implementation/`, Finding 4 — [HIGH] Incomplete `BLK-001` Ticket Scope & Missing Dual-Axis Status Tracking (`FIXTURE_VERIFIED` vs `GPU_MEASURED`), Finding 5 — [MEDIUM] GPU Compute Budget Arithmetic Contradiction (`MASTER_PLAN.md:51-57`), Finding 6 — [MEDIUM] Exclusive File Ownership Violations & Phase 1 Package Initializer Ordering (`FILE_OWNERSHIP.md`), Finding 7 — [LOW] Critical-Path Hop Count Error (`DEPENDENCIES.md:83`) & Incomplete Manifest v1 Field List (`ARCHITECTURE.md:71-74`), Finding 8 — [SUGGESTION] Standardize Pytest Markers (`fixture_only`, `gpu_rf`) & Offline Manifest/Leakage Checks (+5 more)

### Community 63 - "assign_stable_row_ids"
Cohesion: 0.21
Nodes (6): assign_stable_row_ids(), _make_grid_scanner(), test_make_dev_views_strictly_excludes_outer_holdout_and_buffers(), test_review_authoritative_split_and_invalid_road_parent(), test_save_split_artifacts_atomic_and_deterministic_hash(), test_spatial_block_order_invariance_with_persisted_row_id()

### Community 64 - "compute_smooth_monotonic_loss"
Cohesion: 0.18
Nodes (5): compute_legacy_penalized_loss(), compute_smooth_monotonic_loss(), _deterministic_mode_str(), test_smooth_monotonic_loss_never_rewards_support_drop(), test_start_here_example_fixture_exact_values()

### Community 65 - "hash_cell_table"
Cohesion: 0.25
Nodes (4): _canonicalize_for_json(), compute_cache_identity(), hash_cell_table(), sha256_json()

### Community 66 - "assign_spatial_train_mask"
Cohesion: 0.25
Nodes (4): assign_spatial_train_mask(), test_assign_spatial_train_mask_parity_with_splits(), _legacy_mask_formula(), test_assign_spatial_train_mask_exact_parity_negative_coords()

### Community 67 - "2. Shared Data, Subprocess, Persistence & Physics Contracts"
Cohesion: 0.29
Nodes (6): 1. Existing vs. Proposed Modular Architecture, 2.2 Three-Strategy Spatial Split & Leakage Prevention (`W1-02`, `W1-05`), 2.3 Phase-Specific Calibration & Optimization Methods (`DEC-012`), 2.4 Material Parameterization & Differentiable Forward Path (`W1-07`, `W2-10`, `W2-11`), 2. Shared Data, Subprocess, Persistence & Physics Contracts, System Architecture — Week 1 & Week 2 Calibration Framework (Revision 4)

### Community 68 - "Master Execution Plan — Week 1 & Week 2 (Revision 4 — Full Phase Calibration & Optimization Technique Suite)"
Cohesion: 0.29
Nodes (6): 1. Phase-to-Ticket Mapping (25/25 Intact Tickets — Zero Splits, Zero DAG Cycles), 2. Proposed Experimental Protocol & Decision Thresholds (For Phase 0 Sign-Off), 3. Reconciled Computational Budget & Dual-Track Execution, Master Execution Plan — Week 1 & Week 2 (Revision 4 — Full Phase Calibration & Optimization Technique Suite), Track 1 — Local CPU Workstation (AMD Ryzen 7 5700, 15 GiB RAM, AMD RX 6800/6900 XT — No CUDA), Track 2 — External NVIDIA CUDA Host (Google Colab T4/L4/A100 or Authorized NVIDIA Workstation)

### Community 69 - "Phase 0 Issue Resolution Log"
Cohesion: 0.29
Nodes (6): Phase 0 Issue Resolution Log, Remaining Unresolved / Open Decisions Requiring User Sign-Off, Resolution Matrix (All CRITICAL & HIGH Findings), Round 2 Independent Re-Verification Results (2026-12-15T20:16Z), Round 3 / 3b Independent Verification — Three-Strategy Splitting Modification (2026-12-15T20:53Z), Round 4 Independent Verification — Expanded Phase Technique Suite (`DEC-012`, 2026-12-15T21:30Z)

### Community 70 - "Project Context — Vienna Operator A Digital Network Twin"
Cohesion: 0.40
Nodes (4): 1. Existing System Capabilities (Verified at `89d31e9`), 2. Historical Reference Metrics (Unreproduced — Treated as Reference Only), 4. Local Hardware, Environment & Dataset Audit, Project Context — Vienna Operator A Digital Network Twin

### Community 71 - "Agent Assignments — Implementation & Independent Review Organization"
Cohesion: 0.50
Nodes (3): 1. Implementation Agents, 2. Independent Review Team (Genuine Separate Subagents), Agent Assignments — Implementation & Independent Review Organization

### Community 72 - "Completed Audit & Planning Artifacts"
Cohesion: 0.50
Nodes (3): Completed Audit & Planning Artifacts, Phase 0 Implementation Report (Audit & Planning Package), Submitted For Independent Multi-Agent Review

### Community 81 - "_collect_run_metrics_entry"
Cohesion: 0.67
Nodes (3): _collect_run_metrics_entry(), get_results(), _summarize_validation_blob()

## Knowledge Gaps
- **11 isolated node(s):** `PATH`, `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `VDT_CONFIG`, `VDT_RUN_NAME` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 648 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Core Pipeline (`src/`)` connect `Core Pipeline (`src/`)` to `3D Scene & Geometry Builder`, `area_crop.py`, `render_heatmap_png`, `What-If Scenario Edits & Deltas`, `FastAPI Server & Schemas`, `FastAPI Routes & Run Lifecycle`, `test_physics.py`, `calibrate.py`, `test_runs.py`, `2D Coverage & Dashboard Plots`, `pandas`, `_collect_run_metrics_entry`, `.start_pipeline_job`, `load_config`, `phase-1/ISSUE_RESOLUTION.md`, `_trace_earfcn_in_subprocess`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._
- **Are the 87 inferred relationships involving `Core Pipeline (`src/`)` (e.g. with `_build_measured_grids()` and `build_web_geometry()`) actually correct?**
  _`Core Pipeline (`src/`)` has 87 INFERRED edges - model-reasoned connections that need verification._
- **What connects `PATH`, `PYTHONIOENCODING`, `PYTHONUNBUFFERED` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Three.js WebGL Frontend` be split into smaller, more focused modules?**
  _Cohesion score 0.07915808739418898 - nodes in this community are weakly interconnected._
- **Why does `Telecom-Digital-Twin Codebase Index` connect `phase-1/ISSUE_RESOLUTION.md` to `Three.js WebGL Frontend`, `make_splits`, `Core Pipeline (`src/`)`, `test_app.py`?**
  _High betweenness centrality (0.075) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `bindEvents()` (e.g. with `Frontend (`web/`)` and `addCurrentEdit()`) actually correct?**
  _`bindEvents()` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `test_app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1225071225071225 - nodes in this community are weakly interconnected._