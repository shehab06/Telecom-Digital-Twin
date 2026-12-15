# Phase 0 Senior Software Engineering Review (Reviewer A)

**Verdict:** `NEEDS_REVISION`

Phase 0 provides a well-structured high-level plan, captures all 25 tickets from `/home/ahmad/Downloads/hand/dispatch.json`, reconciles major methodology conflicts in `DECISIONS.md`, and correctly identifies key defects such as the `src/simulator.py:235-238` snapshot bug and `src/calibrate.py` validation leakage. However, direct verification against the actual repository source files, legacy runners/tests, and `graphify-code` MCP `affected` queries uncovered **1 CRITICAL** and **5 HIGH** engineering/architecture gaps (plus **3 MEDIUM** and **1 LOW** findings) that will break Phase 1–4 CPU testing, subprocess GPU workers, or backward compatibility with `run.ps1`/`run.sh`/`app.py` if not corrected in the Phase 0 contracts before Phase 1 begins.

---

## Numbered Findings

### 1. [CRITICAL] Subprocess worker boundary breaks custom scenes (`W1-22`), 20 m grids (`W2-09`), and material overrides (`W2-10`), and misses stale `VDT_RUN_NAME`/`VDT_BATCH_SIZE` leaks
- **Evidence:** `src/simulator.py:80-87, 230-239, 524-534`, `src/config.py:44-60, 128-135`, `ARCHITECTURE.md:71-74, 101-104`
- **Relevant Symbols:** `_trace_earfcn_in_subprocess`, `_run_earfcn_worker_in_process`, `auto_batch_size_for_grid`, `_build_paths`, `save_config_snapshot`, `configure_scene_rf`
- **Analysis:**
  1. **Custom scene & 20 m grid fallback trap:** `_trace_earfcn_in_subprocess` spawns `src/simulator.py --worker-earfcn ...`, which calls `load_config()` -> `_build_paths()`. Because `save_config_snapshot()` strips `cfg["paths"]`, the child worker reconstructs `scene_dir` and `processed_dir` solely from `VDT_RUN_NAME` using `_build_paths()`'s existence checks:
     - `has_run_proc` checks **only** `opA_cells_4km.parquet` or `raster_meta.json` (`src/config.py:49-51`). If `W2-09` writes only a regenerated 20 m `outdoor_mask_2km.npy` into `run_dir/processed/`, `has_run_proc` is `False` and the worker silently loads global 10 m `data/processed/outdoor_mask_2km.npy`.
     - `has_run_scene` checks **only** `scene.xml` (`src/config.py:52`). If `W2-09` writes only `meas_2km.ply` (20 m) or `W1-22` writes a candidate `buildings.ply` to an arbitrary candidate scene directory without `scene.xml`, `terrain.ply`, and `meas_2km.ply`, the worker silently traces baseline `data/scene/scene.xml` or crashes.
  2. **Unspecified material-override wire contract:** `W2-10` requires isolated-worker parity, yet `ARCHITECTURE.md` never specifies how material overrides cross `_trace_earfcn_in_subprocess` into `trace_cells_for_earfcn()` -> `configure_scene_rf()`.
  3. **Unaddressed env leaks in `src/simulator.py:230-239`:** When `cfg.get("run_name")` is `None`, `if cfg.get("run_name"):` does **not** clear an inherited stale `VDT_RUN_NAME` from `child_env`, silently redirecting the worker to a stale named run. Likewise `VDT_BATCH_SIZE` (`src/simulator.py:80`) is inherited via `os.environ.copy()` without being cleared or recorded.
- **Recommended Correction:**
  - In `W1-03`, `_trace_earfcn_in_subprocess` explicitly sets OR deletes `VDT_RUN_NAME`, `VDT_CONFIG`, and `VDT_BATCH_SIZE` in `child_env`, and enforces self-contained `run_dir/scene/` + `run_dir/processed/` (via read-only symlinks for unchanged files) or explicit opt-in path propagation so parent and child resolve identically.
  - In `W2-10`, store material override specs under `cfg["scene"]["material_overrides"]` in `config_snapshot.yaml`, which `configure_scene_rf(..., scene_cfg=ctx.cfg.get("scene"))` already receives in both direct and subprocess worker runs.

### 2. [HIGH] Missed top-level GPU imports in `src/simulator.py`, `src/build_scene.py`, and `src/calibrate.py` block the local CPU `.venv` test strategy
- **Evidence:** `src/simulator.py:15-19`, `src/build_scene.py:12-15`, `src/calibrate.py:11, 21`, `PROJECT_CONTEXT.md:47-48`, `MASTER_PLAN.md:50`, `BLOCKERS.md:5-6`.
- **Recommended Correction:** Explicitly add lazy GPU import refactoring (`TYPE_CHECKING` + function-scoped imports for `mitsuba`/`sionna.rt`) to the scoped opt-in edits for `src/simulator.py` (`W1-03`), `src/calibrate.py` (`W1-05`), and `src/build_scene.py` (`W1-22`) in `ARCHITECTURE.md` §3.

### 3. [HIGH] Legacy `run.ps1 -Test`, `run.sh --test`, and `app.py` Pipeline Studio `test` stage will break if `tests/experiments/` requires `requirements-experiments.txt` packages
- **Evidence:** `run.ps1:78, 171-182`, `run.sh:187, 209, 333-340`, `src/app.py:133`, `requirements.txt:1-29`.
- **Recommended Correction:** Mandate lazy imports of optional `requirements-experiments.txt` packages (e.g., `scikit-learn`) inside `src/experiments/` solver entrypoints and guard optional-dependency test cases in `tests/experiments/` with `pytest.importorskip(...)` while still testing missing-backend error/status reporting on bare `requirements.txt`.

### 4. [HIGH] Experiment trial directories under `outputs/runs/<unique-id>/` pollute `list_saved_runs()` and expose GUI/`-ListRuns` to crash on non-atomic YAML writes
- **Evidence:** `src/config.py:128-141, 175-191`, `src/app.py:209-260, 1314-1331`, `ARCHITECTURE.md:71-74`.
- **Recommended Correction:** Require `runs.py` (`W1-03`) to write `config_snapshot.yaml` atomically (`tmp + fsync + os.replace`), and store inner optimizer iterations/probes under `<campaign-id>/experiment/evals/` instead of spawning hundreds of top-level `outputs/runs/*` entries.

### 5. [HIGH] `DEPENDENCIES.md` introduces a DAG inversion (`W2-11 -> W1-08[4B]`), runs `W2-24` before final protocol freeze, and miscomputes the critical path
- **Evidence:** `DEPENDENCIES.md:60-71, 83`, `dispatch.json:177-287`, `DECISIONS.md:10`.
- **Recommended Correction:** Remove the `W2-11 -> W1-08[4B]` inversion; align phase boundaries cleanly with `dispatch.json`'s `W1-08` freeze boundary and fix the critical path hop count.

### 6. [HIGH] Scoped edits for `src/calibrate.py`, `src/build_scene.py`, and `src/rf_model.py` omit critical safety/correctness seams
- **Evidence:** `src/calibrate.py:171, 229, 249, 266-284, 354-366, 434-476`, `src/build_scene.py:130, 256-326`, `src/rf_model.py:49-122`.
- **Recommended Correction:**
  - `src/calibrate.py` (`W1-05`): accept pre-filtered `fit_scanner_df`, opt-in `save_dir` (protecting `outputs/calibrated/`), injectable `roof_z_override` / tracer callable for CPU fixture label-poisoning tests, and verify `channel_number == earfcn` join cardinality.
  - `src/build_scene.py` (`W1-22`): also add `cells_df_override` to `check_scene_and_tx_clearance()`, and derive stable footprint IDs from quantized polygon geometry rather than `cv2.findContours()` index.
  - `src/rf_model.py` (`W2-10`): compute pristine `(eps_ITU, sigma_ITU)` analytically from the ITU table (never reading back mutable `RadioMaterial` attributes — prevents same-frequency compounding!), preserve Dr.Jit tensors in scattering/dielectric updates, and match exact XML BSDF IDs (`buildings_mat`, `terrain_mat`).

### 7. [MEDIUM] Checkpoint recovery, cross-VM monotonic `Budget` clock, `L-BFGS-B` non-resumability, and NumPy `.npy` atomic-write pitfall are underspecified
- **Recommended Correction:** Persist cumulative `elapsed_s_persisted` + `total_budget_s` (not raw `time.monotonic()` deadline), add `min_needed_s` to `can_start()`, use custom `_BudgetExhausted` exception inside L-BFGS-B objective wrapper with `WARM_RESTART` tagging, write `.npy` atomically via binary file handle (`with open(tmp, "wb") as f: np.save(f, arr); fsync; os.replace`), and tolerate a torn trailing line in `events.jsonl`.

### 8. [MEDIUM] Cache identity omits `rt_overrides`, `outdoor_mask_npy`, RF/array settings, library versions, and batching; doc-edit invalidation hazard unaddressed
- **Recommended Correction:** Include merged effective `ray_tracing`, `outdoor_mask_npy` hash, RF/array/feeder settings, library versions/device/`loop_mode`, `batch_size`, and validation cutoffs/penalty in the cache key; scope cache-key `dirty_diff_hash` to `src/` + `config/` while logging full-repo `git_sha` + `dirty_diff_hash` in `manifest.json`.

### 9. [MEDIUM] File ownership exclusivity violations and Phase 1 package-initialization gap in `FILE_OWNERSHIP.md`
- **Recommended Correction:** Assign exactly one owning agent per row in `FILE_OWNERSHIP.md`, and explicitly document PEP 420 implicit namespace package behavior for `src/experiments/` during Phase 1 until `W1-08` creates `src/experiments/__init__.py`.

### 10. [LOW] Graphify `affected` impact claims in `ARCHITECTURE.md` §3 omit verified callers
- **Recommended Correction:** Add `app.py`, `run.ps1`, `run.sh` for `src/simulator.py`, `retrace_worker.py` for `src/rf_model.py`, and `run.sh` for `src/calibrate.py`/`src/build_scene.py`.

---

## Missing Tests / Verification Gaps
1. Subprocess worker config & scene/material isolation test under poisoned `VDT_CONFIG`/`VDT_RUN_NAME`/`VDT_BATCH_SIZE`.
2. Legacy runner & GUI non-regression test under bare `requirements.txt` (without `scikit-learn`) + `list_saved_runs()` resilience to killed trials.
3. Same-frequency material override non-compounding test (`1855 MHz -> 1855 MHz -> 1855 MHz`).
4. Atomic `.npy` + torn `events.jsonl` + cross-restart `Budget` clock reset test.
5. CPU-only import smoke test blocking `mitsuba`/`sionna`/`drjit` via `sys.meta_path`.
6. Join-cardinality & `channel_number == earfcn` consistency test.

## Remaining Risks
- Pin drift between `requirements.txt` (`numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `opencv-python==5.1.0.95`) and local CPU `.venv` / Colab.
- Sionna RT 2.2.0 `extend_scene_with_mesh` (`modified_scene`) interaction with Dr.Jit autodiff parameter updates.
- Hidden coupling in `WhatIfEngine` importing `auto_batch_size_for_grid` from `src/simulator.py` (resolved as side benefit of lazy imports in `W1-03`).
- Single-GPU budget sensitivity on Colab if 4-carrier warm trace time exceeds 2–3 min.


---

# Round 2 Verification (2026-12-15) — Verdict: `PASS`

All 10 Round 1 findings (1 CRITICAL, 5 HIGH, 3 MEDIUM, 1 LOW) are concretely resolved in Revision 2 with **zero regressions**.

**Residual Non-Blocking Implementation Notes (Tracked for Phase 1+):**
1. For inner eval subprocesses under `<campaign-id>/experiment/evals/<eval-id>/`, point `cfg["paths"]["config_snapshot_yaml"]` to that eval's own atomic snapshot.
2. Add an explicit `list_saved_runs()` resilience test in `W1-03` after simulating a killed trial and nested `experiment/evals/`.
3. Keep `W1-03` GPU-parity status aligned with `W1-05`/`W1-06`/`W2-10` CUDA execution.
