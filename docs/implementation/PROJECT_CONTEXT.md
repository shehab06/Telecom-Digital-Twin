# Project Context — Vienna Operator A Digital Network Twin

**Audit Date:** 2026-12-15  
**Repository:** `https://github.com/shehab06/Telecom-Digital-Twin`  
**Local Checkout:** `/home/ahmad/Projects/Gp/code/Telecom-Digital-Twin`  
**Git HEAD:** `89d31e9e31671c5be4b40cc38cd2acfaa892e7d0` (matches `START_HERE.md` pinned revision `89d31e9`)  
**Graphify Code Graph:** `graphify-out/graph.json` — 819 nodes, 2,049 edges, 46 communities, built at `2a8a3834`; `git diff 2a8a3834 HEAD -- src config tests` is empty (100% fresh for code, configs, and tests).  
**Graphify Papers Graph:** `/home/ahmad/Projects/Gp/Papers/graphify-out/graph.json` (accessible via `graphify-papers` MCP).  
**Handoff Package Located:** `/home/ahmad/Downloads/hand/` (`START_HERE.md`, `TASKS.csv`, `dispatch.json`, `Week_1_Agent_Plan.md`, `Week_2_Agent_Plan.md`, 25 ticket briefs in `week-1/` and `week-2/`).

---

## 1. Existing System Capabilities (Verified at `89d31e9`)

| Layer | Existing Modules | Status & Key Details |
|---|---|---|
| Config & Runs | `src/config.py`, `src/run_setup.py`, `config/default.yaml`, `config/test1.yaml` | Named runs under `outputs/runs/<name>/`, YAML snapshot isolation (`VDT_RUN_NAME`/`VDT_CONFIG`). `test1.yaml` differs from `default.yaml` only in `samples_per_tx=3,000,000` and `max_depth=3`. |
| Data & Area Crop | `src/area_crop.py`, `src/prepare_data.py` | 1 m windowed GeoTIFF cropping (`EPSG:31287`), Operator A cell/tower cleaning, scanner/phone projection & indoor GNSS filtering, 2 km outdoor mask. |
| 3D Scene | `src/build_scene.py` | Triangulated GLM terrain (`10 m` step), single concatenated `buildings.ply` extruded at BKM 90th percentile (`2,244` footprints), `meas_2km.ply` (`200 × 200` = `80,000` triangles, 1.5 m above terrain), Mitsuba `scene.xml` with BSDFs `buildings_mat` (`concrete`, thickness `0.25 m`, scattering `0.40`) and `terrain_mat` (`very_dry_ground`, thickness `0.5 m`, scattering `0.0`), and TX rooftop clearance check (`1.5 m` min). |
| RF Modeling | `src/rf_model.py` | 4 Operator A LTE EARFCNs (`6250`: 801.0 MHz, `1700`: 1855.0 MHz, `1871`: 1872.1 MHz, `2850`: 2630.0 MHz), `4×1` `tr38901` V-pol TX array, `1×1` `iso` V-pol RX array, `+pitch` downward orientation, sub-1 GHz ITU-R P.2040 extrapolation callback (`extend_itu_materials`), linear path gain to RSRP link budget. |
| Ray Tracing | `src/simulator.py`, `src/retrace_worker.py` | Multi-band Sionna RT 2.2.0 `RadioMapSolver`, auto-batching, subprocess per-EARFCN isolation with adaptive batch halving on worker crash. |
| KPIs & Validation | `src/kpi_engine.py`, `src/validate.py`, `src/plots.py` | Per-EARFCN co-channel SINR, best-server RSRP/SINR, Tier-1 per-`cell_id` and Tier-2 best-server validation against outdoor scanner & phone drive tests (`-125 dBm` measured / `-135 dBm` simulated cutoffs). |
| Calibration | `src/calibrate.py` | Mentor-bounded per-sector search (`±2.0 m` height, `±25.0°` azimuth, `±2.0°` electrical tilt at 500k proxy rays) + Stage C per-cell RS power (`±2.0 dBm`), using deterministic 50 m 70/30 spatial hash `assign_spatial_train_mask()`. |
| What-If & Web GUI | `src/whatif.py`, `src/app.py`, `web/*` | FastAPI + Three.js 3D WebGL client, instant power/outage edits, selective single-sector GPU re-tracing, neighbor impact tracking, scenario export. |
| Automated Tests | `tests/test_physics.py`, `test_runs_and_area.py`, `test_whatif.py`, `test_app.py` | 4 existing test suites (physics/FSPL/ITU, GeoTIFF crop/runs, What-If/bounds, FastAPI endpoints). |

---

## 2. Historical Reference Metrics (Unreproduced — Treated as Reference Only)

From `README.md` (must be independently reproduced in Phase 1 / `W1-01` before being treated as verified):
- Tier-1 per-`cell_id` scanner MAE: `12.15 dB` (raw) -> `10.84 dB` (calibrated)
- 30% unseen spatial holdout MAE: `11.87 dB` (raw) -> `10.72 dB` (calibrated)
- Tier-1 scanner bias: `+3.35 dB` (raw) -> `+1.86 dB` (calibrated)
- Tier-1 scanner Pearson `R`: `0.634` (raw) -> `0.667` (calibrated); holdout `R`: `0.654` -> `0.669`
- Outdoor 2 km hit-rate: `86.5%` (raw) -> `86.6%` (calibrated)

---

## 3. Verified Codebase Defects & Technical Gaps (Inspected at Source)

1. **`src/simulator.py:235-238` (Subprocess Snapshot Bug — W1-03):**
   - `if not child_env.get("VDT_CONFIG"):` retains any stale parent `VDT_CONFIG` instead of passing the trial's resolved `config_snapshot.yaml`.
   - `cfg["paths"].get("run_dir", pg_path.parent) / "config_snapshot.yaml"` looks up nonexistent key `"run_dir"` (`src/config.py` defines `"outputs_dir"` and `"config_snapshot_yaml"`), falling back to `baseline/config_snapshot.yaml` which does not exist.
2. **`src/simulator.py:179` (Autodiff Detachment — W1-07 / W2-11):**
   - `pg_faces = rm.path_gain.numpy()` immediately detaches Dr.Jit arrays before triangle averaging and RSRP loss computation. `RadioMapSolver.loop_mode` also defaults to symbolic rather than `"evaluated"`.
3. **`src/calibrate.py:11, 208-518` (Top-Level Mitsuba Import & Validation Leakage — W1-02 / W1-05):**
   - Top-level `import mitsuba as mi` blocks importing pure `assign_spatial_train_mask()` on CPU/fixture hosts.
   - `run_calibration()` fits on the entire 70% outer-train split and automatically runs `run_validation()` / `_eval_split_per_cell()` on holdout, leaking inner-validation labels if reused as a benchmark baseline.
4. **`src/rf_model.py:113-116` (Material Frequency Callback Override Order — W2-10):**
   - `apply_scattering_coefficients()` runs before `scene.frequency = float(freq_hz)`, and `extend_itu_materials()` resets `relative_permittivity` and `conductivity` whenever frequency changes. Material parameter overrides must be applied *after* frequency assignment from pristine ITU baselines without compounding.
5. **`src/build_scene.py:116-222` (No Per-Building Identity or Roof Height Override Hook — W1-22):**
   - All `2,244` extruded contours are concatenated into a single `buildings.ply` with no persistent footprint ID mapping or bounded roof-group height override mechanism.
6. **`src/whatif.py` & `src/simulator.py:157` (Electrical/Mechanical Tilt Non-Identifiability — W1-21 / W1-23):**
   - `total_tilt_deg` sums electrical and mechanical tilt into a single pitch rotation, making them non-identifiable; mechanical tilt must stay locked until separate panel rotation vs. array phase steering is physically implemented.

---

## 4. Local Hardware, Environment & Dataset Audit

| Resource | Status | Measured Details |
|---|---|---|
| CPU | Available | AMD Ryzen 7 5700 (16 logical cores) |
| RAM / Swap | Available | 15 GiB RAM (6.0 GiB available) + 39 GiB swap |
| GPU (CUDA) | **BLOCKED LOCALLY** | Local GPU is AMD Radeon RX 6800/6800 XT/6900 XT (Navi 21); `nvidia-smi` absent. Sionna RT 2.2.0 CUDA/OptiX GPU ray tracing requires an external NVIDIA CUDA host (e.g., Google Colab T4/L4/A100 or NVIDIA workstation). |
| Python Environments | **NEEDS PROVISIONING** | No `.venv` in repo. System `python3`, `miniforge3/envs/colab`, and `miniforge3/envs/ai` all lack `sionna`, `mitsuba`, `drjit`, `scipy`, `pandas`, `pytest`, `geopandas`, `fastapi`. A local CPU `.venv` can run all unit/fixture/data-integrity tests; GPU runs require the CUDA host. |
| Raw Vienna Dataset | **AVAILABLE (UNSTAGED)** | All 5 required files exist locally in `/home/ahmad/Projects/Gp/code/Vienna-full-4G-dataset-main/` (`cell_info_final_lte.xlsx` 145K, `scanner_data_lte.parquet` 11M, `phone_data_lte.parquet` 18M, `bkm_complete_31287.tif` 2.6G, `glm_complete_31287.tif` 2.8G). `data/raw/` in repo currently contains README stubs only (must be linked/staged without modifying originals). |
| Surveyed Roof Bounds | **ABSENT** | No surveyed building-height uncertainty approval table exists in the repository; all real roof groups stay locked until approved evidence is supplied. |
| Installed Skills | Verified | Antigravity active: `agent-engineering`, `agy-customizations`, `antigravity-guide`, `conversations`, `graphify`, `run-workflow`, `swarm_monitor`, `swarm_pane`. External skills from Master Prompt §4 (`sionna-rt-calibration`, `test-driven-development`, etc.) are not installed; their engineering methodologies are applied directly via the plans. |
