# System Architecture — Week 1 & Week 2 Calibration Framework (Revision 4)

## 1. Existing vs. Proposed Modular Architecture

All new Week 1 & Week 2 capabilities live under an opt-in package `src/experiments/`. Every module in `src/experiments/` must:
- Import cleanly from the repository root on CPU-only hosts without triggering a GPU run (lazy imports for `mitsuba`, `sionna.rt`, `drjit`).
- Lazily import optional `requirements-experiments.txt` packages (e.g., `scikit-learn` in `bayesian.py`, `optuna` for TPE in `solver_matrix.py`/`screen.py`) so legacy `run.ps1 -Test`, `run.sh --test`, and `app.py` (`pytest tests -v`) never fail on bare `requirements.txt` installs.
- Preserve existing PowerShell/Bash runners, `config/default.yaml`, `config/test1.yaml`, `WhatIfEngine`, and FastAPI/Three.js GUI behavior unchanged.

```mermaid
flowchart TB
    subgraph Existing["Existing Verified Pipeline (Preserved & Backward-Compatible)"]
        CFG["src/config.py\n(load_config, _build_paths)"]
        PREP["src/prepare_data.py\n(Op A cleaning, mask)"]
        SCENE["src/build_scene.py\n[+opt-in roof hook, cells_df_override,\nlazy GPU imports — W1-22]"]
        RF["src/rf_model.py\n[+opt-in analytical ITU override hook,\nexact BSDF IDs — W2-10]"]
        SIM["src/simulator.py\n[+clean env/snapshot propagation,\nlazy GPU imports — W1-03]"]
        CAL["src/calibrate.py\n[+fit_scanner_df, save_dir, injectable\nroof/tracer, lazy GPU imports — W1-05]"]
        VAL["src/validate.py & kpi_engine.py"]
        GUI["src/whatif.py & src/app.py & web/"]
    end

    subgraph P1["Phase 1: Baseline & Validation"]
        PRE["preflight.py (W1-01)"]
        SPL["splits.py (W1-02)"]
        RUN["runs.py (W1-03)\nTrialContext + Atomic Manifest v1"]
        MET["metrics.py (W1-04)\nMatched Support + Bootstrap"]
        DEV["development.py (W1-05)\nFit-Only Reference"]
    end

    subgraph P23["Phases 2–3: Week 1 RT, Inputs & Freeze"]
        SMAT["solver_matrix.py (W1-06)"]
        GPR["gradient_probe.py (W1-07)"]
        BND["input_bounds.py (W1-21)"]
        ROOF["roof_fit.py (W1-22)"]
        RAD["radio_fit.py (W1-23)"]
        PRO["protocol.py (W1-08)\nWeek 1 Freeze"]
    end

    subgraph P4["Phase 4: Week 2 Screen, Combined Inputs & Materials"]
        SCR["screen.py (W2-09)"]
        IREF["input_refit.py (W2-24)"]
        MAT["materials.py (W2-10)"]
        OBJ["objective.py (W2-11)\nevaluate(theta01, ctx, need_grad)"]
    end

    subgraph P567["Phases 5–7: Optimizers, Joint Calibration & Release"]
        BMK["benchmark.py (W2-12)\nBudget + Result + Checkpoints"]
        OPT["gd.py | adam.py | lbfgsb.py | bayesian.py | pso.py | hybrid.py\n(W2-13..W2-17)"]
        CMP["campaign.py (W2-18)\n6 Optimizers + LHS"]
        VER["verification.py (W2-19)\nFull Replay + S2/S3 Transfer"]
        IREV["input_review.py (W2-25)\nAlternating Joint + Ablations"]
        REL["release.py (W2-20)"]
    end

    CFG --> PRE & RUN
    PREP --> SPL
    RUN --> SIM
    SPL --> MET & DEV
    DEV --> CAL
    RUN --> SMAT & GPR & ROOF
    SMAT & GPR & ROOF & RAD --> PRO
    BND --> ROOF & RAD
    ROOF --> SCENE
    PRO --> SCR & MAT & BMK
    SCR & ROOF & RAD --> IREF
    MAT --> RF
    SCR & MAT --> OBJ
    OBJ & BMK --> OPT --> CMP --> VER --> IREV --> REL
    IREF --> IREV
```

---

## 2. Shared Data, Subprocess, Persistence & Physics Contracts

### 2.1 Trial Isolation, Subprocess Boundary, Atomic I/O & Manifest v1 (`W1-03`)
- **Directory Layout & GUI Non-Pollution:**
  - Top-level trials live at `outputs/runs/<unique-id>/experiment/{manifest.json, metrics.json, predictions.parquet, events.jsonl}` with `config_snapshot.yaml` at `outputs/runs/<unique-id>/config_snapshot.yaml`.
  - Inner optimizer iterations/probes within a campaign store per-step artifacts inside `outputs/runs/<campaign-id>/experiment/evals/` so they never flood `list_saved_runs()` / `/api/results` with hundreds of top-level run directories.
- **Atomic Persistence Invariants:**
  - All JSON, YAML (`config_snapshot.yaml` — never calling non-atomic `save_config_snapshot` directly on the final path), Parquet, and `.npy` files use temporary file + `fsync` + `os.replace()`.
  - **NumPy `.npy` Pitfall Guard:** Always write `.npy` through an open binary file handle (`with open(tmp_path, "wb") as f: np.save(f, arr); f.flush(); os.fsync(f.fileno())`) before `os.replace(tmp_path, final_path)` so NumPy cannot auto-append `.npy` to `.tmp`.
  - **`events.jsonl` Crash Tolerance:** Resume readers ignore a truncated/corrupt trailing line after a hard worker crash. A killed worker leaves `status="INCOMPLETE"` and cannot publish metrics or populate cache.
- **Subprocess Worker Boundary Contract (`_trace_earfcn_in_subprocess`):**
  - Explicitly set OR `pop()` `VDT_RUN_NAME`, `VDT_CONFIG`, and `VDT_BATCH_SIZE` in `child_env` (never inheriting stale parent env vars when `run_name` is `None` or a snapshot exists).
  - Resolve snapshot path via `cfg["paths"]["config_snapshot_yaml"]` (fixing the broken `cfg["paths"].get("run_dir", pg_path.parent)` lookup in `src/simulator.py:236`).
  - Trials using custom geometry (`W1-22`) or custom grids (`W2-09`) populate a self-contained `run_dir/scene/` (`scene.xml`, `terrain.ply`, `buildings.ply`, `meas_2km.ply` via read-only symlinks for unchanged files) and `run_dir/processed/` (`opA_cells_4km.parquet`, `outdoor_mask_2km.npy`, etc.) so `_build_paths()` resolves identically in parent and child workers.
  - Material overrides (`W2-10`) travel in `cfg["scene"]["material_overrides"]` inside the atomic `config_snapshot.yaml`, reaching `configure_scene_rf(..., scene_cfg=ctx.cfg.get("scene"))` identically in direct and subprocess workers.
- **Complete Manifest v1 Schema (All 22 Required Fields + Chunk Retries):**
  `schema_version`, `run_id`, `parent_id`, `git_sha`, `dirty_diff_hash`, `input_hashes`, `scene_hashes`, `split_hash`, `config_hash`, `resolved_settings`, `material_vector`, `cell_table_hash`, `rt_seed`, `optimizer_seed`, `device`, `versions`, `start_utc`, `duration_s`, `trace_calls`, `peak_vram_mib` (`null` when unknown), `status`, `reason`, plus `chunk_retries`.
- **Canonical Cache-Identity Key:** Hashes all effective numerical inputs: `src/` + `config/`-scoped code digest (so editing `docs/` does not invalidate GPU caches, while full-repo `git_sha` + `dirty_diff_hash` stay in `manifest.json`), `input_hashes`, `scene_hashes`, `outdoor_mask_hash`, `split_hash`, merged effective `ray_tracing` dict (including `rt_overrides`), RF/array/feeder config (`tx_array`, `rx_array`, `feeder_loss_db`), `material_vector`, `cell_table_hash` (preserving TX order), carrier, grid resolution, `batch_size`, `rt_seed`, `loop_mode`, library versions (`sionna-rt`, `mitsuba`, `drjit`), `device`, and validation cutoffs/penalty (for cached loss values).

### 2.2 Three-Strategy Spatial Split & Leakage Prevention (`W1-02`, `W1-05`)
- Pure NumPy `assign_spatial_train_mask()` in `src/experiments/splits.py` (zero GPU imports) verified bit-for-bit identical to `src/calibrate.py:25-34` including negative coordinates.
- Stable `row_id` computed from source digest + original row ordinal *before* any joins or filtering. Join checks enforce `channel_number == earfcn` and fail on duplicate `row_id` (within any per-strategy table) or duplicate `(earfcn, cell_id)` manifest keys.
- `src/experiments/splits.py` uses one **unified column schema** (`row_id`, `strategy`, `split`, `group_id`, `buffer_m`) with standardized enum `split ∈ {"fit", "val", "outer_holdout", "buffer_excluded", "external_region"}` persisted in **separate per-strategy files** (so `split.parquet` stays strictly 1:1 with Westbahnhof `row_id` with zero regression; Manifest v1 `split_hash` hashes active strategy artifact(s) and logs `strategy` in `resolved_settings`):
  1. **`spatial_block` -> `split.parquet` (Primary Benchmark):** Exact legacy `50 m` 70/30 `outer_holdout` + `200 m × 200 m` (`4×4` exact multiple -> zero `50 m` straddling) inner ~80/20 neighborhoods; audits occupied inner-val cluster count $G$ per carrier.
  2. **`road_segment` -> `split_road_segment_{buffer_m}m.parquet` (Buffered Drive-Test Split):** Collapses to unique chronological snapshots `(measurement_id, time, local_x, local_y)` sorted by `(time, measurement_id)` before segmentation (`Δt > 10 s`, `Δs > 50 m`, `|Δheading| > 45°` with heading suppressed when `Δs < 5 m`, or `L >= 250 m`) and propagates IDs to all cells of each `measurement_id`; applies non-transitive, heading-aware corridor merging (`min(|Δθ|, |180° - |Δθ||) <= 25°` + `>= 50%` interior overlap within `25 m`, excluding sequential endpoint touches and `90°` intersections); applies symmetric `buffer_m` (`50 m` default, `100 m` sensitivity) exclusion on both raw points and `10 m` tile centers, asserting `min_dist >= buffer_m` across all 3 active split pairs `(fit, val)`, `(fit, outer_holdout)`, `(val, outer_holdout)`. Enforces non-leaking **Mode 2A** (buffered unseen corridors strictly inside `S1 == "val"` with zero rows in `S1 == "fit"` and zero `S1.outer_holdout` exposure for S1-fitted models in `W2-19`/`W2-25`) vs. **Mode 2B** (standalone `road_segment` split nested inside `S1 != "outer_holdout"` in Week 2 / full 3-way in Week 3, for S2-fitted models only).
  3. **`independent_region` -> `region_split.json` + isolated region parquet (External Vienna Generalization):** Deterministic selection across `tif_bounds` verifying exact **Chebyshev ($L_\infty$) separation `max(|Δx|, |Δy|) > 2 * sim_half_m` (`> 4000.0 m`)** from Westbahnhof `(622408, 482129)`, `validate_domain_in_tif_bounds()` on BKM/GLM, programmatic `cells_A ∩ cells_B = ∅` and `rows_A ∩ rows_B = ∅`, and 4-EARFCN support + clutter/TX count audit. Runs inside an isolated `TrialContext` (`outputs/runs/<region_transfer>/`) for one-shot paired 3-point transfer evaluation of **global RT + material parameters only** (zero Westbahnhof TX offsets; never overwriting Westbahnhof `data/processed/` or `data/scene/`).
- `outer_holdout`, `buffer_excluded`, and `external_region` observations/labels are strictly excluded from all development fitting callbacks.

### 2.3 Phase-Specific Calibration & Optimization Methods (`DEC-012`)
- **Phase 2 / 4 Sionna RT Calibration (`solver_matrix.py`, `screen.py`):**
  - **Factorial Design:** Exact 2×2 core matrix (`{2M, 3M} × {depth 3, depth 5}`) + structured flag/grid interaction factorial screening.
  - **Multi-Fidelity Optimization:** Staged promotion from fast low-ray / stratified-TX proxies (`250k`/`500k`/`1M`) to full `2M`/`3M` 237-TX fidelity, gated by frozen Spearman rank-correlation threshold (`W1-08`).
  - **Bayesian Optimization (TPE):** Lazy-imported Optuna `TPESampler` (seeded, deduplicated over the expanded discrete/boolean RT space, rejecting illegal combinations like `edge_diffraction=True` with `diffraction=False`) searching strictly on `S1.fit` with fixed paired `rt_seed` (CRN) and an explicit accuracy-vs-runtime scalarization/cap (using `S1.val` + de-biased MAE/$R$/support guards strictly for final selection).
- **Phase 3 / 4 Physical Input Calibration (`radio_fit.py`, `roof_fit.py`, `input_refit.py`):**
  - **Sensitivity Analysis:** Paired perturbations across antenna height, azimuth, electrical tilt, RS power, and synthetic roof height locking sub-threshold insensitive parameters (`delta == 0`).
  - **Profiled Power Optimization:** Inner 1D exact solver over `[-2, +2] dB` minimizing the **monotonic `DEC-003` miss-penalized loss** (never unpenalized L1 MAE) analytically on cached path gains (zero extra ray traces), re-evaluating `-135 dBm` validity post-shift so downward shifts cannot game support.
  - **Block Coordinate Optimization:** Coupled physical blocks — `(shared-mount azimuth + height)` -> `(per-cell RET electrical tilt)` -> `(profiled RS power)` -> `(approved roof groups)`.
  - **MADS (Mesh Adaptive Direct Search):** Pure-NumPy derivative-free direct search operating in **normalized cumulative-delta coordinates (`[-1, 1]^d` mapped linearly to raw-inventory intervals, avoiding `0°/360°` wrap and scale distortion)** with orthogonal positive spanning poll directions, $\Delta_k^m = \min(\Delta_k^p, (\Delta_k^p)^2)$, fixed CRN `rt_seed`, per-block eval cap, and a deterministic **Phase-1 feasibility lift** (minimum upward delta within `+2.0 m` achieving `>= 1.5 m` clearance across all co-located cells) *before* extreme-barrier polling so raw-trapped TXs never deadlock.
  - **Iterative Refinement:** Multi-pass coarse-to-fine bounded search shrinking step sizes across passes, anchored cumulatively to original raw inventory.
- **Phase 5 Material Optimization & Recovery Interface (`W2-11`, `W2-12`, `W2-13..W2-17`):**
  - All **6 material optimizers** (`gd.py` [projected Gradient Descent baseline under `W2-13`], `adam.py`, `lbfgsb.py`, `bayesian.py`, `pso.py`, `hybrid.py`) implement `solve(objective, x0, budget, seed) -> Result(best_x, loss_db, calls, wall_s, gpu_s, status, history_path, resume_mode)`.
  - `objective(theta01, context, need_grad=False) -> Evaluation(loss_db, per_band, support, grad01, calls, elapsed_s, status)` maps normalized `[0, 1]^d` coordinates into frozen physical ranges via `materials.py` (applying exact chain rule to `grad01`). Validation data is strictly inaccessible inside the callback.
  - **Cross-VM `Budget` Contract:** Persists `elapsed_s_persisted` + `total_budget_s` (never raw `time.monotonic()` deadlines, which reset on VM restart); adds `time.monotonic() - session_start_mono` upon resume; exposes `remaining_s()`, `can_start(min_needed_s=0.0)`, `charge_trace()`.
  - **L-BFGS-B Interruption & Resume:** Objective wrapper raises `_BudgetExhausted` on deadline expiry inside SciPy line searches so `lbfgsb.py` catches it cleanly, returns the last feasible incumbent, and labels restarts without Fortran Hessian history as `WARM_RESTART` (distinct from exact `CHECKPOINT_RESUME`).
- **Phase 6 Joint Calibration (`input_review.py`, `verification.py`):**
  - **Alternating Optimization:** Bounded 2–3 cycle outer loop (warm-started from Phase 4/6 incumbents on the fast search panel with explicit per-cycle input/material GPU-minute sub-caps inside the `2.25`/`2.85 GPU-h` slice so full-fidelity replays are never starved), deterministic cycle order `(Inputs | fixed materials) -> (Materials | fixed inputs)`, strictly fitting every inner subproblem on `S1.fit` under cumulative raw-inventory bounds, stopping early when `S1.fit` gain `< 0.05 dB` under fixed CRN `rt_seed=42`, using `S1.val` strictly as a post-cycle rollback gate, logging per-cycle `fit`-vs-`val` gap + material drift/bound-pinning + signed `bias_db`, and verifying the accepted final cycle at full fidelity on fresh paired seeds (`101`, `202`) + Mode 2A unseen corridors. Strategy 3 Region 2 global transfer attributes `Material-Only` global materials cleanly (flagging any drift if Alternating Joint shifted global materials via Westbahnhof TX compensation).
  - **Ablation Studies:** Controlled 9-row attribution table separating Baseline, Mentor Fit-Only, RT-Only, Input-Only, Material-Only (6 optimizers + LHS), RT+Material, RT+Input, Independent Input+Material, and Alternating Joint RT+Input+Material.

### 2.4 Material Parameterization & Differentiable Forward Path (`W1-07`, `W2-10`, `W2-11`)
- **Two Initial Groups (Exact Mitsuba XML BSDF IDs):** `"buildings_mat"` and `"terrain_mat"` (validated strictly against `scene.radio_materials.keys()`; extensible to arbitrary named groups later).
- **Exact Parameterization & ITU-R P.2040 Bounds (`DEC-010`):**
  - `buildings_mat`: $\varepsilon_r \in [2.5, 9.0]$ (log-scaled $\varepsilon_r - 1$ anchored to concrete), frequency-preserving $\sigma(f) = \sigma_{1\text{GHz}} f_{\text{GHz}}^{0.7822}$ parameterized in $\log_{10}\sigma_{1\text{GHz}}$ over $[0.005, 0.5]\text{ S/m}$, direct bounded linear scattering $S \in [0.0, 0.85]$ (strictly `< 1.0` to avoid $1/\sqrt{1-S^2}$ singularity; avoiding `logit(0)`).
  - `terrain_mat`: $\varepsilon_r \in [2.5, 20.0]$, $\log_{10}\sigma_{1\text{GHz}} \in [-4.0, -0.5]\text{ S/m}$ (frozen if `W2-10` sensitivity `< 0.05 dB` peak-to-peak), $S \in [0.0, 0.85]$ (frozen if `< 0.05 dB`, or interior-initialized `0.05` for gradient optimizers while evaluating baseline at `0.0` to avoid the $d(S^2)/dS|_{S=0} = 0$ trap).
  - **Analytical Pristine ITU Lookup:** Compute pristine `(eps_ITU, sigma_ITU)` directly from `ITU_MATERIALS_PROPERTIES` / frequency formula rather than reading back mutable `RadioMaterial` attributes -> guarantees zero compounding across repeated same-frequency or A/B/A calls.
- **Differentiable Forward Path:**
  - `RadioMapSolver.loop_mode = "evaluated"`, attaching Dr.Jit material leaf tensors *after* `scene.frequency = float(freq_hz)` and *before* `extend_scene_with_mesh` (or testing `modified_scene=None` if `extend_scene_with_mesh` detaches gradients in `W1-07`).
  - Double-safe log in Dr.Jit (`safe_pg = dr.select(valid_pg, pg, 1.0)` before `dr.log(safe_pg)`, computed in log-domain RSRP) to prevent `0 * Inf = NaN` backward gradients.
  - Per-carrier / small-TX-batch gradient accumulation (`dr.backward(loss_batch / n_carriers)` + `dr.flush_malloc_cache()`, or worker-isolated `(loss_c, grad_c)` per carrier if `diffraction=True` crashes on multi-call in-process execution).

---

## 3. Minimal Targeted Edits to Existing Modules (Strictly Opt-In)

Only 4 existing `src/` files have planned, strictly opt-in modifications across all 25 tickets (each owned by a single ticket & single agent):

| Existing File | Owner Ticket / Agent | Phase | Exact Scoped Change | Impacted Callers (Verified via Graphify `affected` + Runners) |
|---|---|---|---|---|
| `src/simulator.py` | `W1-03` / Agent 1 | Phase 1 | (1) Lazy `mitsuba`/`sionna.rt` imports (`TYPE_CHECKING` + function-scoped) for CPU testability; (2) fix `_trace_earfcn_in_subprocess` to resolve `cfg["paths"]["config_snapshot_yaml"]` and explicitly set/clear `VDT_RUN_NAME`, `VDT_CONFIG`, `VDT_BATCH_SIZE` in `child_env`; leave default path unchanged. | `calibrate.py`, `whatif.py`, `retrace_worker.py`, `app.py` (via `whatif.py` + `_PIPELINE_STAGE_MAP`), `run.ps1`, `run.sh`, `test_physics.py`, `test_whatif.py` |
| `src/calibrate.py` | `W1-05` / Agent 2 | Phase 1 | (1) Lazy `mitsuba` / simulator GPU imports; (2) add opt-in `fit_scanner_df`, `save_dir` (protecting `outputs/calibrated/`), `suppress_validation`, and injectable `roof_z_override` / tracer callable for CPU label-poisoning tests; check `channel_number == earfcn` join integrity. | `run.ps1`, `run.sh`, `app.py` (`_PIPELINE_STAGE_MAP`), `INDEX.md` |
| `src/build_scene.py` | `W1-22` / Agent 4 | Phase 3 | (1) Lazy `mitsuba`/`sionna.rt` imports (enabling pure-CPU `build_buildings_mesh` tests); (2) add opt-in geometry-hashed stable footprint ID sidecar & bounded roof-group height overrides writing to a unique candidate scene dir; (3) add opt-in `cells_df_override` to `check_scene_and_tx_clearance()`. | `run.ps1`, `run.sh`, `app.py` (`_PIPELINE_STAGE_MAP`), `INDEX.md` |
| `src/rf_model.py` | `W2-10` / Agent 5 | Phase 4 | Add opt-in post-frequency material override hook in `configure_scene_rf()` reading `scene_cfg.get("material_overrides")` with analytical pristine ITU baseline lookup, exact XML BSDF ID matching (`buildings_mat`, `terrain_mat`), and Dr.Jit tensor preservation (no Python `float()` cast on AD tensors). | `simulator.py`, `retrace_worker.py`, `calibrate.py`, `validate.py`, `whatif.py`, `plots.py`, `app.py`, `test_physics.py` |
