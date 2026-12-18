# Graph Report - Telecom-Digital-Twin  (2026-12-18)

## Corpus Check
- 112 files · ~147,938 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 18 file(s) not represented in the graph (top: .csv 12, (none) 4, .ipynb 1)

## Summary
- 1996 nodes · 4771 edges · 125 communities (108 shown, 17 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 404 edges (avg confidence: 0.93)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `96af2161`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Three.js WebGL Frontend
- test_app.py
- run_prepare
- load_config
- Roadmap & Material Calibration Plans
- Project Docs & Vienna Dataset
- numpy
- WhatIfEngine
- test_development.py
- Core Pipeline (`src/`)
- create_app
- Project Context — Vienna Operator A Digital Network Twin
- _trace_earfcn_in_subprocess
- Colab & Environment Setup Script
- phase2.py
- simulator.py
- reports.py
- 2. Shared Data, Subprocess, Persistence & Physics Contracts
- AppState
- test_reports.py
- Default Scene Config (YAML)
- Test1 Scene Config (YAML)
- Linux Pipeline Runner (run.sh)
- preflight.py
- test_splits.py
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
- build_scene.py
- Default Calibration Bounds
- Default RF Parameters
- Test1 Calibration Bounds
- Test1 RF Parameters
- Default Validation Thresholds
- Test1 Validation Thresholds
- Windows Pipeline Runner (run.ps1)
- test_runs.py
- runs.py
- _kill_process_tree
- test_preflight.py
- phase-1/ISSUE_RESOLUTION.md
- test_metrics.py
- TrialContext
- test_development.py
- splits.py
- Completed Audit & Planning Artifacts
- bootstrap_paired_diff
- metrics.py
- pandas
- generate_all_plots
- Numbered Findings
- Numbered Findings
- Numbered Findings
- Numbered Findings
- Telecom-Digital-Twin Codebase Navigation Rules
- phase-2/PHASE_SUMMARY.md
- phase2_gui.py
- phase2_fit_earfcn6250_mae8_88.yaml
- Telecom-Digital-Twin Codebase Navigation Rules
- create_app
- 03_solver/report.md
- Vienna experiment results
- Agent Assignments — Implementation & Independent Review Organization
- test_metrics_imports_without_gpu_libraries
- Dependency Graph — All 25 Implementation Tickets (Revision 2 — Cycle-Free Exact `dispatch.json` Parity)
- SUMMARY.md
- Exclusive File Ownership Matrix (Revision 4 — Strict Single-Agent Ownership)
- Phase 0 Summary — Project Audit & Implementation Plan (Revision 4b)
- Automated Test Results Log
- test_cpu_only_import_without_gpu_libs
- APPROVAL_HISTORY.md
- BLOCKERS.md
- WEEK_1_REPORT.md
- WEEK_2_REPORT.md
- Phase 0 Issue Resolution Log
- build_predictions_table
- argparse
- scene
- scene
- scene
- scene
- rf
- 02_calibration/configs/source.yaml
- phase2.js
- 03_solver/configs/source.yaml
- 04_materials/configs/source.yaml
- phase2_diagnostic
- 01_validation/configs/source.yaml
- ray_tracing
- ray_tracing
- ray_tracing
- ray_tracing
- compute_smooth_monotonic_loss
- Master Execution Plan — Week 1 & Week 2 (Revision 4 — Full Phase Calibration & Optimization Technique Suite)
- domain
- rx_array
- tx_array
- domain
- rx_array
- tx_array
- domain
- rx_array
- tx_array
- domain
- validation.yaml
- calibration_bounds
- rf
- calibration_bounds
- rf
- calibration_bounds
- rf
- validation
- validation
- validation
- _score_single_unit
- experiment-results.js

## God Nodes (most connected - your core abstractions)
1. `Core Pipeline (`src/`)` - 88 edges
2. `load_config()` - 58 edges
3. `bindEvents()` - 48 edges
4. `create_app()` - 43 edges
5. `run_development()` - 41 edges
6. `create_trial()` - 41 edges
7. `make_splits()` - 40 edges
8. `score()` - 36 edges
9. `make_road_segment_splits()` - 35 edges
10. `run_calibration()` - 34 edges

## Surprising Connections (you probably didn't know these)
- `GPU-pending (not executed in this review)` --references--> `TrialContext`  [INFERRED]
  docs/implementation/reviews/phase-2/ENGINEERING_REVIEW.md → src/experiments/runs.py
- `1. Existing vs. Proposed Modular Architecture` --references--> `WhatIfEngine`  [INFERRED]
  docs/implementation/ARCHITECTURE.md → src/whatif.py
- `Track 1 — Local CPU Verification (Executed 2026-12-18)` --references--> `factorial_profiles()`  [INFERRED]
  docs/implementation/reviews/phase-2/IMPLEMENTATION_REPORT.md → src/experiments/solver_matrix.py
- `1. Existing System Capabilities (Verified at `89d31e9`)` --references--> `extend_itu_materials()`  [INFERRED]
  docs/implementation/PROJECT_CONTEXT.md → src/rf_model.py
- `6. [HIGH] Scoped edits for `src/calibrate.py`, `src/build_scene.py`, and `src/rf_model.py` omit critical safety/correctness seams` --references--> `check_scene_and_tx_clearance()`  [INFERRED]
  docs/implementation/reviews/phase-0/ENGINEERING_REVIEW.md → src/build_scene.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Five-Way Continuous Material Calibration Optimizer Suite** — docs_roadmap_plan_adam_optimizer, docs_roadmap_plan_continuous_bo_optimizer, docs_roadmap_plan_lbfgsb_optimizer, docs_roadmap_plan_pso_optimizer, docs_roadmap_plan_pso_adam_hybrid [EXTRACTED 1.00]
- **Interactive 3D & What-If Web GUI Architecture** — web_index_gui_shell, web_index_whatif_edit_builder, web_index_3d_webgl_viewport, web_index_kpi_telemetry_panel, web_index_vienna_area_picker_modal, web_index_pipeline_config_studio_modal, web_index_run_results_dashboard_modal [EXTRACTED 1.00]
- **Joint Ray-Tracer, Input and Material Calibration Loop** — docs_roadmap_plan_ray_tracer_calibration, docs_roadmap_plan_uncertain_input_calibration, docs_roadmap_plan_material_calibration_benchmark, docs_roadmap_plan_joint_calibration_protocol [EXTRACTED 1.00]
- **End-to-End Vienna Building Material Calibration Pipeline** — materials_plan_measurement_contract, materials_plan_building_partition_pipeline, materials_plan_categorical_bo, materials_plan_differentiable_adam, materials_plan_portable_state_integration, materials_plan_continuous_bo, materials_plan_lbfgsb, materials_plan_pso, materials_plan_pso_adam [EXTRACTED 1.00]

## Communities (125 total, 17 thin omitted)

### Community 0 - "Three.js WebGL Frontend"
Cohesion: 0.08
Nodes (91): Frontend (`web/`), addCurrentEdit(), animateCameraTo(), applyAreaPreset(), applyColorPreset(), applySceneColors(), b64ToFloat32(), b64ToUint32() (+83 more)

### Community 1 - "test_app.py"
Cohesion: 0.09
Nodes (14): Configuration, Runners & Plans, Telecom-Digital-Twin Codebase Index, Tests (`tests/`), destination(), export(), files(), _find_free_port(), _get_json() (+6 more)

### Community 2 - "run_prepare"
Cohesion: 0.14
Nodes (11): _attach_terrain_and_building(), build_outdoor_mask(), _join_sorted_unique(), prepare_cells(), _prepare_measurements(), prepare_phone(), prepare_scanner(), prepare_towers() (+3 more)

### Community 3 - "load_config"
Cohesion: 0.08
Nodes (23): Architecture & Methodology Decisions Log (Revision 4 — Full Phase Technique Suite), Core Pipeline (`src/`), find_input(), main(), RunPipelineRequest, build_vienna_overview(), crop_area_rasters(), crop_geotiff_exact_1m() (+15 more)

### Community 4 - "Roadmap & Material Calibration Plans"
Cohesion: 0.11
Nodes (34): Adam Differentiable Material Optimizer, Agentic AI-Assisted Digital Twin Workflow, Hoydis et al., Learning Radio Environments (arXiv:2311.18558v1), Zhang et al., oneTwin (arXiv:2601.03216v1), Aït Aoudia et al., Sionna RT Technical Report (arXiv:2504.21719v3), Beyraghi et al., Site-Specific RIS Deployment (arXiv:2510.09478v1), Colab Budget, Reliability Drills and Release Controls, Continuous Bayesian Optimization (GP-EI) (+26 more)

### Community 5 - "Project Docs & Vienna Dataset"
Cohesion: 0.11
Nodes (26): 5G NR NSA UE Measurement Schema, LTE UE Measurement Schema, UE-Based Drive-Test Measurements (Phone Logs), Vienna 4G/5G Drive-Test Dataset, Vienna 4G/5G Drive-Test Dataset Zenodo Record (DOI 10.5281/zenodo.18322065), 5G NR Scanner SSB Measurement Schema, LTE Scanner CRS Measurement Schema, RF Scanner Drive-Test Measurements (LTE & 5G) (+18 more)

### Community 6 - "numpy"
Cohesion: 0.07
Nodes (27): 3. Verified Codebase Defects & Technical Gaps (Inspected at Source), 25-Ticket Validation & Acceptance Matrix, assign_spatial_train_mask(), _atomic_write_csv(), _atomic_write_json(), _atomic_write_parquet(), _eval_split_per_cell(), _lookup_roof_z() (+19 more)

### Community 7 - "WhatIfEngine"
Cohesion: 0.08
Nodes (16): Smart Lookup Routing (Minimize Tokens & Latency), Smart Lookup Routing (Minimize Tokens & Latency), Remaining Risks, auto_batch_size_for_grid(), apply_scenario_edits(), _as_int_set(), _compute_neighbor_impact(), _compute_stats_deltas() (+8 more)

### Community 8 - "test_development.py"
Cohesion: 0.08
Nodes (23): Exclusively Owned Changes, make_dev_views(), make_splits(), _build_synthetic_cells(), _make_base_cfg(), _make_fake_hooks(), full_simulator(), stage_tracer() (+15 more)

### Community 9 - "Core Pipeline (`src/`)"
Cohesion: 0.08
Nodes (15): build_web_geometry(), get_geometry(), get_heatmap(), _work(), _dilate_sparse_outdoor_grid(), EditItem, ExportRequest, _parse_args() (+7 more)

### Community 10 - "create_app"
Cohesion: 0.19
Nodes (9): get_compare(), get_state(), _work(), post_export(), post_reset(), post_switch_base(), post_switch_run(), post_whatif() (+1 more)

### Community 11 - "Project Context — Vienna Operator A Digital Network Twin"
Cohesion: 0.40
Nodes (4): 1. Existing System Capabilities (Verified at `89d31e9`), 2. Historical Reference Metrics (Unreproduced — Treated as Reference Only), 4. Local Hardware, Environment & Dataset Audit, Project Context — Vienna Operator A Digital Network Twin

### Community 12 - "_trace_earfcn_in_subprocess"
Cohesion: 0.11
Nodes (14): 2.1 Trial Isolation, Subprocess Boundary, Atomic I/O & Manifest v1 (`W1-03`), 1. [CRITICAL] Subprocess worker boundary breaks custom scenes (`W1-22`), 20 m grids (`W2-09`), and material overrides (`W2-10`), and misses stale `VDT_RUN_NAME`/`VDT_BATCH_SIZE` leaks, Resolution Matrix (All CRITICAL & HIGH Findings), Risk Register — Scientific, Engineering & Compute Risks (Revision 4), _build_paths(), run_retrace_worker(), load_simulation_context(), _load_worker_config() (+6 more)

### Community 13 - "Colab & Environment Setup Script"
Cohesion: 0.28
Nodes (19): dataset_ready(), download_from_gdrive(), extract_drive_id(), install_cloudflared(), install_system_packages(), install_uv_if_missing(), PATH, place_geotiff() (+11 more)

### Community 14 - "phase2.py"
Cohesion: 0.09
Nodes (38): GPU-pending (not executed in this review), Phase 2 engineering review, Verified clean on CPU / static checks, 2. Graphify Structural & Impact Audit (`graphify-code` MCP), Deduplicated Master Findings Ledger, Phase 2 Consolidated Issue Ledger & Remediation Plan, Recommended Fix Order (Before Round 2 Re-Review), 2. Why `C_111100` Promotion & Phase 2 Sign-Off Are Blocked (+30 more)

### Community 15 - "simulator.py"
Cohesion: 0.08
Nodes (13): apply_scattering_coefficients(), _build_planar_array(), configure_scene_rf(), earfcn_to_band_info(), extend_itu_materials(), fspl_db(), sector_orientation_rad(), test_earfcn_mapping() (+5 more)

### Community 16 - "reports.py"
Cohesion: 0.15
Nodes (14): Experiments and results, audit_row(), chart(), material_tables(), preview(), publish(), publish_comparison(), publish_run() (+6 more)

### Community 17 - "2. Shared Data, Subprocess, Persistence & Physics Contracts"
Cohesion: 0.29
Nodes (6): 1. Existing vs. Proposed Modular Architecture, 2.2 Three-Strategy Spatial Split & Leakage Prevention (`W1-02`, `W1-05`), 2.3 Phase-Specific Calibration & Optimization Methods (`DEC-012`), 2.4 Material Parameterization & Differentiable Forward Path (`W1-07`, `W2-10`, `W2-11`), 2. Shared Data, Subprocess, Persistence & Physics Contracts, System Architecture — Week 1 & Week 2 Calibration Framework (Revision 4)

### Community 18 - "AppState"
Cohesion: 0.19
Nodes (3): AppState, _build_measured_grids(), _read_json_safe()

### Community 19 - "test_reports.py"
Cohesion: 0.11
Nodes (10): `C6` · Medium · `W1-06` · `phase2_gui.reports()` raises uncaught exceptions (HTTP 500) on missing/malformed study files and lets one corrupt study poison the listing, Independent Verification Evidence (Passing Checks), Phase 2 Independent Testing & Validation Review, `VALIDATION_MATRIX.md` Compliance Audit (`W1-06` & `W1-07`), Phase2Request, request(), test_archive_rebuild_is_independent_of_ignored_outputs(), test_gui_cli_round_trip_without_gpu() (+2 more)

### Community 20 - "Default Scene Config (YAML)"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 21 - "Test1 Scene Config (YAML)"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 22 - "Linux Pipeline Runner (run.sh)"
Cohesion: 0.22
Nodes (18): check_doh_dns_ready(), check_public_url_http200(), cleanup(), invoke_py_step(), PYTHONIOENCODING, PYTHONUNBUFFERED, require_val(), save_results() (+10 more)

### Community 23 - "preflight.py"
Cohesion: 0.08
Nodes (20): _assert_inventory_redacted(), _atomic_write_text(), _build_arg_parser(), build_reference_replay_report(), _collect_git_info(), _collect_host_info(), _collect_package_versions(), _fingerprint_raw_file() (+12 more)

### Community 24 - "test_splits.py"
Cohesion: 0.07
Nodes (30): assign_stable_row_ids(), _build_track_rows(), _default_cfg(), _legacy_mask_formula(), _make_city_cluster(), _make_grid_scanner(), _min_dist_between(), test_assign_spatial_train_mask_exact_parity_negative_coords() (+22 more)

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

### Community 36 - "build_scene.py"
Cohesion: 0.12
Nodes (11): 3. Minimal Targeted Edits to Existing Modules (Strictly Opt-In), build_buildings_mesh(), build_measurement_surface(), _build_regular_surface_mesh(), build_terrain_mesh(), check_scene_and_tx_clearance(), run_build_scene(), write_scene_xml() (+3 more)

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
Nodes (25): can_reuse_completed(), create_trial(), TrialSpec, verify_build_paths_consistency(), build_worker_env(), _make_fake_scene_and_processed(), _make_sample_cells_df(), test_atomic_write_failure_preserves_existing_file_and_cleans_tmp() (+17 more)

### Community 46 - "runs.py"
Cohesion: 0.09
Nodes (22): atomic_save_config_snapshot(), atomic_save_npy(), _atomic_tmp_path(), atomic_write_bytes(), atomic_write_parquet(), _build_trial_paths(), _canonicalize_for_json(), _collect_input_hashes() (+14 more)

### Community 47 - "_kill_process_tree"
Cohesion: 0.40
Nodes (4): _worker(), _run_stage_once(), lifespan(), _kill_process_tree()

### Community 48 - "test_preflight.py"
Cohesion: 0.12
Nodes (12): block_gpu_imports(), _BlockGpuImportsFinder, _make_synthetic_cfg(), test_broken_symlink_directory_and_invalid_sample_size(), test_cli_writes_inventory_and_report_without_gpu(), test_cpu_import_and_probe_with_gpu_libs_blocked(), test_missing_raw_files_exact_blockers_and_zero_gpu_launches(), test_nvidia_smi_ready_and_failure_handling() (+4 more)

### Community 49 - "phase-1/ISSUE_RESOLUTION.md"
Cohesion: 0.11
Nodes (13): Independent recheck on 16 December 2026, Phase 1 engineering review, Explicitly Blocked Physical / GPU Checks (`BLK-001`), Phase 1 Implementation Report — Baseline & Scientific Validation, Real Vienna Data Audits (`outputs/runs/phase1_cpu_audit/experiment/`), Phase 1 review corrections, Independent recheck · PASS for Phase 1 CPU scoring, Phase 1 independent research and optimization review (+5 more)

### Community 50 - "test_metrics.py"
Cohesion: 0.10
Nodes (15): _default_cfg(), _make_pred_df(), test_active_splits_filter_never_includes_buffer_excluded(), test_dec004_noise_calibrated_support_guard_and_artifacts(), test_duplicate_row_id_and_channel_mismatch_raise(), test_equal_four_carrier_weighting_with_unequal_counts(), test_feeder_loss_applied_once_and_path_gain_validation(), test_link_tile_aggregation_and_min_samples_diagnostics() (+7 more)

### Community 51 - "TrialContext"
Cohesion: 0.09
Nodes (9): append_event(), atomic_write_json(), atomic_write_text(), atomic_write_yaml(), _json_default(), read_events(), TrialContext, _utc_now_iso() (+1 more)

### Community 52 - "test_development.py"
Cohesion: 0.11
Nodes (13): Independent recheck on 2026-12-16, Phase 1 scientific and RF review, Supporting evidence, _circular_angle_diff_deg(), FrozenCells, _guard_fit_rows(), _guard_val_rows(), _resolve_development_run_dir() (+5 more)

### Community 53 - "splits.py"
Cohesion: 0.07
Nodes (31): audit_run(), _align_split_and_scanner(), _apply_symmetric_buffer(), assign_spatial_train_mask(), _atomic_write_json(), _atomic_write_parquet(), audit_spatial_splits(), _axial_angle_diff_deg() (+23 more)

### Community 54 - "Completed Audit & Planning Artifacts"
Cohesion: 0.50
Nodes (3): Completed Audit & Planning Artifacts, Phase 0 Implementation Report (Audit & Planning Package), Submitted For Independent Multi-Agent Review

### Community 56 - "metrics.py"
Cohesion: 0.19
Nodes (9): _atomic_write_csv(), _atomic_write_json(), _atomic_write_parquet(), _band_name_safe(), build_support_table(), _has_tile_columns(), _infer_effective_path_gain(), save_scoring_artifacts() (+1 more)

### Community 57 - "pandas"
Cohesion: 0.19
Nodes (18): Phase 1 experiments, area_config(), compare(), external_config(), fit_models(), full_trace(), local_splits(), main() (+10 more)

### Community 58 - "generate_all_plots"
Cohesion: 0.15
Nodes (5): draw_sectors(), _finish_map(), generate_all_plots(), _overlay_buildings_and_towers(), _save_fig()

### Community 59 - "Numbered Findings"
Cohesion: 0.13
Nodes (14): 1. [CRITICAL] `DEC-003` Hard `-135 dBm` Cutoff + Fixed `30 dB` Penalty Introduces an Inverted Incentive, Breaks $C^1$ Smoothness for L-BFGS-B/Adam, and Falsely Fails `W1-07` Gradient Verification, 2. [HIGH] Unresolved Observation-Population Contradiction (Raw Rows vs. 10 m Link Tiles), 3. [HIGH] GPU Compute Budget Arithmetic Contradiction & Missing Search-Panel Specification, 4. [HIGH] Statistical Power & Support-Guard Traps: EARFCN 2850 Single-Tile Cliff and Tiny 200 m Validation Cluster Count, 5. [HIGH] `DEC-001` (2 Global Groups) × `DEC-004` (`>= 0.5 dB`) Collision, `S_ground = 0.0` Parameterization Singularity, and Literature Misalignment, 6. [HIGH] Optimizer Fairness Gaps: Budget Clock Definition, Checkpoint Selection Bias, `DEC-005` Hyperparameters, and `NUMERICAL_ONLY` Fallback, 7. [MEDIUM] Missing Controls & Ablation Ambiguities, 8. [LOW / SUGGESTION] Explicit Monte Carlo Seed-Transfer Check & Quantitative Freeze Threshold in `W2-10` (+6 more)

### Community 60 - "Numbered Findings"
Cohesion: 0.15
Nodes (12): 10. [LOW] Graphify `affected` impact claims in `ARCHITECTURE.md` §3 omit verified callers, 2. [HIGH] Missed top-level GPU imports in `src/simulator.py`, `src/build_scene.py`, and `src/calibrate.py` block the local CPU `.venv` test strategy, 3. [HIGH] Legacy `run.ps1 -Test`, `run.sh --test`, and `app.py` Pipeline Studio `test` stage will break if `tests/experiments/` requires `requirements-experiments.txt` packages, 5. [HIGH] `DEPENDENCIES.md` introduces a DAG inversion (`W2-11 -> W1-08[4B]`), runs `W2-24` before final protocol freeze, and miscomputes the critical path, 6. [HIGH] Scoped edits for `src/calibrate.py`, `src/build_scene.py`, and `src/rf_model.py` omit critical safety/correctness seams, 7. [MEDIUM] Checkpoint recovery, cross-VM monotonic `Budget` clock, `L-BFGS-B` non-resumability, and NumPy `.npy` atomic-write pitfall are underspecified, 8. [MEDIUM] Cache identity omits `rt_overrides`, `outdoor_mask_npy`, RF/array settings, library versions, and batching; doc-edit invalidation hazard unaddressed, 9. [MEDIUM] File ownership exclusivity violations and Phase 1 package-initialization gap in `FILE_OWNERSHIP.md` (+4 more)

### Community 61 - "Numbered Findings"
Cohesion: 0.14
Nodes (13): 1. [CRITICAL] Perverse Support-Dropping Incentive and Non-Smooth Discontinuity in the `-135 dBm` + `30.0 dB` Penalized Objective, 2. [HIGH] Unspecified Material Schema, Lossless `very_dry_ground` Conductivity Dead-Zone, and `0.5 m` Ground Slab Fabry-Pérot Resonance, 3. [HIGH] Boundary Stationary Trap at `S_ground = 0.0` (Invalid Centered FD) and Derivative Singularity at `S = 1.0`, 4. [HIGH] Differentiable `RadioMapSolver(loop_mode="evaluated")` Unreconciled with `extend_scene_with_mesh`, `diffraction=True` Multi-Call Crashes, AD Tape VRAM OOM, and Dr.Jit `log(0)` NaN Poisoning, 5. [HIGH] Cross-Layer Identifiability and `+3.35 dB` Systematic Bias Compensation Across RT Screening (`W2-09`), Inputs (`W1-23`), and Materials (`W2-18`/`W2-25`), 6. [MEDIUM] Multi-Carrier Roof Clearance, Negative Tilt, RET Scope, and L2-vs-L1 Stage C Power Bugs in Calibration Design, 7. [MEDIUM] Row-Level vs. Tile-Level Weighting Inconsistency, Sparse EARFCN `2850` 200 m Cluster Variance, and `20 m` Grid Straddling `50 m` Holdout Blocks, 8. [LOW] Fragile Substring Material Matching and Unstated Fixed RF Assumptions (+5 more)

### Community 62 - "Numbered Findings"
Cohesion: 0.14
Nodes (13): Finding 1 — [CRITICAL] Splitting `W1-07` and `W1-08` Across Phases 2 and 4 Introduces a Canonical DAG Cycle and Violates the Protocol-Freeze Gate, Finding 2 — [CRITICAL] Unrunnable Legacy Regression Gate & Unaddressed Top-Level GPU Imports on CPU-Only Local Track, Finding 3 — [HIGH] Missing Acceptance-Test, Edge-Case, Failure/Timeout/Recovery, and Label-Poisoning Specifications in `docs/implementation/`, Finding 4 — [HIGH] Incomplete `BLK-001` Ticket Scope & Missing Dual-Axis Status Tracking (`FIXTURE_VERIFIED` vs `GPU_MEASURED`), Finding 5 — [MEDIUM] GPU Compute Budget Arithmetic Contradiction (`MASTER_PLAN.md:51-57`), Finding 6 — [MEDIUM] Exclusive File Ownership Violations & Phase 1 Package Initializer Ordering (`FILE_OWNERSHIP.md`), Finding 7 — [LOW] Critical-Path Hop Count Error (`DEPENDENCIES.md:83`) & Incomplete Manifest v1 Field List (`ARCHITECTURE.md:71-74`), Finding 8 — [SUGGESTION] Standardize Pytest Markers (`fixture_only`, `gpu_rf`) & Offline Manifest/Leakage Checks (+5 more)

### Community 64 - "phase-2/PHASE_SUMMARY.md"
Cohesion: 0.10
Nodes (17): 1. Delivered Changes Audited, 3. Dual-Axis Verification Summary, Modifications to Existing / Protected Files, New Phase 2 Modules & Assets, Phase 2 Implementation Report — Sionna RT Calibration & Initial Gradient Probe, Track 1 — Local CPU Verification (Executed 2026-12-18), Track 2 — Saved Local-GPU Evidence (`outputs/phase2/testnew/41523926ca1979ae/`, GTX 1650 Ti), 1. Independent 4-Reviewer Verdicts (+9 more)

### Community 65 - "phase2_gui.py"
Cohesion: 0.13
Nodes (10): catalog(), download_experiment(), get_phase2(), report_file(), reports(), saved_settings(), view_results(), main() (+2 more)

### Community 66 - "phase2_fit_earfcn6250_mae8_88.yaml"
Cohesion: 0.12
Nodes (16): calibration_bounds, azimuth_deg, electrical_tilt_deg, height_m, rs_power_dbm, gui, host, port (+8 more)

### Community 68 - "create_app"
Cohesion: 0.12
Nodes (21): 4. [HIGH] Experiment trial directories under `outputs/runs/<unique-id>/` pollute `list_saved_runs()` and expose GUI/`-ListRuns` to crash on non-atomic YAML writes, _clean_config_dict(), _collect_run_metrics_entry(), create_app(), delete_run(), get_area_job_status(), get_configs(), get_results() (+13 more)

### Community 70 - "Vienna experiment results"
Cohesion: 0.67
Nodes (3): Open the viewer, Reading the tables, Vienna experiment results

### Community 71 - "Agent Assignments — Implementation & Independent Review Organization"
Cohesion: 0.50
Nodes (3): 1. Implementation Agents, 2. Independent Review Team (Genuine Separate Subagents), Agent Assignments — Implementation & Independent Review Organization

### Community 77 - "SUMMARY.md"
Cohesion: 0.11
Nodes (13): Experiment Results Ledger, Historical Unreproduced Reference Values (From `README.md` — Reference Only), Experiments and reports, Files and interpretation, Run from the repository root, 25-Ticket Tracker (All 25 Intact IDs Preserved), Implementation Progress Tracker (Revision 4 — Dual-Axis Code/Fixture vs. GPU Evidence Tracking), Phase Status Summary (+5 more)

### Community 87 - "Phase 0 Issue Resolution Log"
Cohesion: 0.33
Nodes (5): Phase 0 Issue Resolution Log, Remaining Unresolved / Open Decisions Requiring User Sign-Off, Round 2 Independent Re-Verification Results (2026-12-15T20:16Z), Round 3 / 3b Independent Verification — Three-Strategy Splitting Modification (2026-12-15T20:53Z), Round 4 Independent Verification — Expanded Phase Technique Suite (`DEC-012`, 2026-12-15T21:30Z)

### Community 143 - "build_predictions_table"
Cohesion: 0.20
Nodes (8): aggregate_link_tiles(), _align_predictions_to_eligible(), _block_50m_ids(), build_predictions_table(), _check_not_tier2_or_phone(), _count_buffer_excluded(), _normalize_prediction_frame(), _resolve_earfcn_array()

### Community 144 - "argparse"
Cohesion: 0.18
Nodes (5): _parse_args(), _parse_args(), _parse_args(), _parse_args(), _parse_args()

### Community 145 - "scene"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 146 - "scene"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 291 - "scene"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 292 - "scene"
Cohesion: 0.15
Nodes (13): scene, building_height_percentile, building_material, building_min_area_m2, building_min_height_m, building_scattering_coefficient, building_thickness_m, contour_approx_eps_m (+5 more)

### Community 509 - "rf"
Cohesion: 0.11
Nodes (19): rf, earfcns, feeder_loss_db, noise_floor_dbm, rx_array, tx_array, vehicle_loss_db, horizontal_spacing (+11 more)

### Community 510 - "02_calibration/configs/source.yaml"
Cohesion: 0.18
Nodes (9): gui, host, port, project, crs, name, operator, Calibration · testnew (+1 more)

### Community 728 - "03_solver/configs/source.yaml"
Cohesion: 0.25
Nodes (7): gui, host, port, project, crs, name, operator

### Community 729 - "04_materials/configs/source.yaml"
Cohesion: 0.18
Nodes (9): gui, host, port, project, crs, name, operator, Materials · testnew · Fit (+1 more)

### Community 730 - "phase2_diagnostic"
Cohesion: 0.18
Nodes (11): phase2_diagnostic, carrier_earfcn, cells_sha256, experiment, extra_loss_db, fit_split_samples, reported_mae_db, residual_bias_db (+3 more)

### Community 731 - "01_validation/configs/source.yaml"
Cohesion: 0.20
Nodes (8): candidate_150m_split_hash, inner_blocks_m, outer_blocks_m, road_buffers_m, seed, source, Tables, Validation · Phase 1 audit

### Community 732 - "ray_tracing"
Cohesion: 0.20
Nodes (10): ray_tracing, diffraction, diffuse_reflection, edge_diffraction, los, max_depth, refraction, samples_per_tx (+2 more)

### Community 733 - "ray_tracing"
Cohesion: 0.20
Nodes (10): ray_tracing, diffraction, diffuse_reflection, edge_diffraction, los, max_depth, refraction, samples_per_tx (+2 more)

### Community 734 - "ray_tracing"
Cohesion: 0.20
Nodes (10): ray_tracing, diffraction, diffuse_reflection, edge_diffraction, los, max_depth, refraction, samples_per_tx (+2 more)

### Community 735 - "ray_tracing"
Cohesion: 0.20
Nodes (10): ray_tracing, diffraction, diffuse_reflection, edge_diffraction, los, max_depth, refraction, samples_per_tx (+2 more)

### Community 736 - "compute_smooth_monotonic_loss"
Cohesion: 0.18
Nodes (5): compute_legacy_penalized_loss(), compute_smooth_monotonic_loss(), _deterministic_mode_str(), test_smooth_monotonic_loss_never_rewards_support_drop(), test_start_here_example_fixture_exact_values()

### Community 737 - "Master Execution Plan — Week 1 & Week 2 (Revision 4 — Full Phase Calibration & Optimization Technique Suite)"
Cohesion: 0.25
Nodes (7): 1. Phase-to-Ticket Mapping (25/25 Intact Tickets — Zero Splits, Zero DAG Cycles), 2. Proposed Experimental Protocol & Decision Thresholds (For Phase 0 Sign-Off), 3. Reconciled Computational Budget & Dual-Track Execution, Master Execution Plan — Week 1 & Week 2 (Revision 4 — Full Phase Calibration & Optimization Technique Suite), Phase 2 solver profiles, Track 1 — Local CPU Workstation (AMD Ryzen 7 5700, 15 GiB RAM, AMD RX 6800/6900 XT — No CUDA), Track 2 — External NVIDIA CUDA Host (Google Colab T4/L4/A100 or Authorized NVIDIA Workstation)

### Community 738 - "domain"
Cohesion: 0.29
Nodes (7): domain, cell_size_m, center_x, center_y, eval_half_m, rx_height_m, sim_half_m

### Community 739 - "rx_array"
Cohesion: 0.29
Nodes (7): rx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 740 - "tx_array"
Cohesion: 0.29
Nodes (7): tx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 741 - "domain"
Cohesion: 0.29
Nodes (7): domain, cell_size_m, center_x, center_y, eval_half_m, rx_height_m, sim_half_m

### Community 742 - "rx_array"
Cohesion: 0.29
Nodes (7): rx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 743 - "tx_array"
Cohesion: 0.29
Nodes (7): tx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 744 - "domain"
Cohesion: 0.29
Nodes (7): domain, cell_size_m, center_x, center_y, eval_half_m, rx_height_m, sim_half_m

### Community 745 - "rx_array"
Cohesion: 0.29
Nodes (7): rx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 746 - "tx_array"
Cohesion: 0.29
Nodes (7): tx_array, horizontal_spacing, num_cols, num_rows, pattern, polarization, vertical_spacing

### Community 747 - "domain"
Cohesion: 0.29
Nodes (7): domain, cell_size_m, center_x, center_y, eval_half_m, rx_height_m, sim_half_m

### Community 749 - "validation.yaml"
Cohesion: 0.29
Nodes (6): candidate_150m_split_hash, inner_blocks_m, outer_blocks_m, road_buffers_m, seed, source

### Community 751 - "calibration_bounds"
Cohesion: 0.40
Nodes (5): calibration_bounds, azimuth_deg, electrical_tilt_deg, height_m, rs_power_dbm

### Community 752 - "rf"
Cohesion: 0.40
Nodes (5): rf, earfcns, feeder_loss_db, noise_floor_dbm, vehicle_loss_db

### Community 753 - "calibration_bounds"
Cohesion: 0.40
Nodes (5): calibration_bounds, azimuth_deg, electrical_tilt_deg, height_m, rs_power_dbm

### Community 754 - "rf"
Cohesion: 0.40
Nodes (5): rf, earfcns, feeder_loss_db, noise_floor_dbm, vehicle_loss_db

### Community 755 - "calibration_bounds"
Cohesion: 0.40
Nodes (5): calibration_bounds, azimuth_deg, electrical_tilt_deg, height_m, rs_power_dbm

### Community 756 - "rf"
Cohesion: 0.40
Nodes (5): rf, earfcns, feeder_loss_db, noise_floor_dbm, vehicle_loss_db

### Community 758 - "validation"
Cohesion: 0.50
Nodes (4): validation, exclude_indoor_gnss, min_measured_rsrp_dbm, min_simulated_rsrp_dbm

### Community 759 - "validation"
Cohesion: 0.50
Nodes (4): validation, exclude_indoor_gnss, min_measured_rsrp_dbm, min_simulated_rsrp_dbm

### Community 760 - "validation"
Cohesion: 0.50
Nodes (4): validation, exclude_indoor_gnss, min_measured_rsrp_dbm, min_simulated_rsrp_dbm

### Community 761 - "_score_single_unit"
Cohesion: 0.16
Nodes (8): _compute_paired_error_stats(), _equal_weighted_summary(), _repeat_std_for_carrier(), _resolve_policy(), _sanitize_json_value(), score(), _score_single_unit(), test_pearson_r_edge_cases_and_minimal_nonspatial_fixture()

## Knowledge Gaps
- **10 isolated node(s):** `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `VDT_RUN_NAME`, `VDT_CONFIG`, `PATH` (+5 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 940 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Telecom-Digital-Twin Codebase Index` connect `test_app.py` to `Three.js WebGL Frontend`, `load_config`, `SUMMARY.md`, `reports.py`, `pandas`?**
  _High betweenness centrality (0.271) - this node is a cross-community bridge._
- **Are the 87 inferred relationships involving `Core Pipeline (`src/`)` (e.g. with `_build_measured_grids()` and `build_web_geometry()`) actually correct?**
  _`Core Pipeline (`src/`)` has 87 INFERRED edges - model-reasoned connections that need verification._
- **What connects `PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `VDT_RUN_NAME` to the rest of the system?**
  _10 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Three.js WebGL Frontend` be split into smaller, more focused modules?**
  _Cohesion score 0.07915808739418898 - nodes in this community are weakly interconnected._
- **Why does `Core Pipeline (`src/`)` connect `load_config` to `test_app.py`, `run_prepare`, `create_app`, `build_scene.py`, `numpy`, `WhatIfEngine`, `Core Pipeline (`src/`)`, `_trace_earfcn_in_subprocess`, `simulator.py`, `_kill_process_tree`, `AppState`, `generate_all_plots`?**
  _High betweenness centrality (0.144) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `load_config()` (e.g. with `Smart Lookup Routing (Minimize Tokens & Latency)` and `Smart Lookup Routing (Minimize Tokens & Latency)`) actually correct?**
  _`load_config()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `test_app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09032258064516129 - nodes in this community are weakly interconnected._