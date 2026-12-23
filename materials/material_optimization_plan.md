# Material Optimization Implementation Plan

> [!NOTE]
> Primary blueprint: [materials/plan.md](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/materials/plan.md). This plan locks in every milestone, file touchpoint, acceptance gate, and the explicit decisions from `/grill-me`.

---

## Locked Design Decisions

| Decision | Choice | Notes / Impact |
|---|---|---|
| **Baseline physics** | Current [config/default.yaml](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/config/default.yaml) as-is | `refraction: true`, `samples_per_tx: 3000000`, `max_depth: 3`, `diffraction: true`, `edge_diffraction: true`, `diffuse_reflection: true`, `feeder_loss_db: 4.0`. |
| **Implementation order & scope** | 1. Five continuous optimizers (`bo`, `adam`, `lbfgsb`, `pso`, `pso_adam`) & fair benchmark<br>2. 9-category material-library ablation<br>3. `bo_categorical` (`concrete`, `brick`, `glass`, `marble`) isolated optional mode | All three are in scope; execute and verify strictly in this order. |
| **Gradient policy** | Automatic pre-flight gradient probe | In [gradients.csv](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/results/04_materials/gradients.csv), diffraction broke all full-loss AD checks and diffuse `scattering_coefficient` was discontinuous. On AD failure, keep `bo`/`pso` on full physics and fall back to matched-seed finite differences (`*_fd`) or mark `adam`/`lbfgsb`/`pso_adam` as blocked. |
| **Building group selection** | `PathSolver` attribution + automatic proximity-residual fallback | Configurable `max_groups` (default `4`) and `radius_m` (default `100 m`, `null`/unlimited for oneTwin-style ablation). Remainder stays frozen at the concrete prior. |
| **TX deployment state** | Support both raw `cells_4km.parquet` and fit-only calibrated TXs | Add an optional fit-mask argument to [calibrate.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/calibrate.py) so calibrated TXs never leak inner-validation blocks. |
| **Scoring & acceptance gate** | Search on $F$ ($\delta=1\text{ dB}$, $\lambda=0.01\text{ dB}$, `-135 dBm` floor); select on inner-val $J$ | Outer holdout stays sealed until choices are locked. Require **≥ 0.2 dB lower validation `J`** than concrete partition control on **both** production seeds and **≤ 1 pp drop in hit rate**. |
| **Integration scope** | Full stack in this pass | Core `src/materials/` library, CLI, tests, reports, Pipeline Studio, Results viewer, WebGL source switching, and What-If compatibility. |

> [!WARNING]
> Because `config/default.yaml` currently keeps `refraction: true`, `diffraction: true`, and `diffuse_reflection: true` enabled, expect the pre-flight AD probe to flag discontinuities on full-loss derivatives until isolated or switched to `*_fd`.

---

## Target Architecture & File Layout

```mermaid
flowchart TD
    CFG["config.py + run_setup.py + config/default.yaml"] --> OBS["src/materials/observations.py<br/>splits, dedup tiles, F & J loss"]
    CFG --> SCENE["src/materials/scene.py + build_scene.py<br/>building_index.parquet, groups, PLY partition"]
    OBS --> FWD["src/materials/forward.py + state.py<br/>Dr.Jit path, per-band bindings, state.json"]
    SCENE --> FWD
    FWD --> PROBE["Pre-flight AD / FD probe"]
    PROBE --> OPT["Optimizers<br/>bo · adam · lbfgsb · pso · pso_adam<br/>+ 9-cat ablation + bo_categorical"]
    OPT --> FIN["finalize & paired bootstrap report"]
    FIN --> APP["simulator.py · whatif.py · retrace_worker.py<br/>app.py · web/app.js · web/index.html"]
```

New files to create:
- `materials/requirements.txt` (adds `scikit-learn==1.8.0` candidate pin for GP/BO)
- `src/materials/__init__.py` (lightweight imports for CPU tests)
- `src/materials/__main__.py` (CLI: `prepare`, `smoke`, `fit`, `finalize`)
- `src/materials/observations.py` (data contract, 56/14/30 block split, tile aggregation, `F` and `J` loss)
- `src/materials/state.py` (portable `state.json` schema, latent transforms, checksums, checkpoints)
- `src/materials/scene.py` (`PathSolver` attribution, proximity fallback, configurable grouping, partition export & parity check)
- `src/materials/forward.py` (Dr.Jit differentiable forward pass, pre-flight AD/FD probe, matched-seed `*_fd` fallback)
- `src/materials/bayes.py` (continuous `bo` + separate `bo_categorical` + 9-category material-library validator/ablation)
- `src/materials/adam.py` (bounded Adam with moment persistence & `adam_fd` fallback)
- `src/materials/lbfgsb.py` (SciPy `L-BFGS-B` on full fixed fit panel with curvature/warm-restart tracking)
- `src/materials/pso.py` (synchronous PSO with velocity clamping, boundary repair, mid-generation resume)
- `src/materials/pso_adam.py` (60/40 hybrid coordinator with parity check, moment reset, handoff retention)
- `src/materials/report.py` (paired spatial bootstrap report, hit-rate/support guard, convergence/cost tables)
- `tests/test_materials_*.py` (CPU unit fixtures + gated GPU integration tests)

Existing files to modify:
- [src/config.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/config.py) & [src/run_setup.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/run_setup.py)
- [src/build_scene.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/build_scene.py)
- [src/rf_model.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/rf_model.py)
- [src/simulator.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/simulator.py)
- [src/calibrate.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/calibrate.py) (optional fit-mask parameter)
- [src/whatif.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/whatif.py) & [src/retrace_worker.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/retrace_worker.py)
- [src/app.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/app.py), [web/app.js](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/web/app.js), [web/index.html](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/web/index.html), [run.sh](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/run.sh), [run.ps1](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/run.ps1)

---

## Execution Milestones & Exit Criteria

### Milestone 1 — Config, Data Contract, Calibrate Fit-Mask & Scoring
- Add optional `material_optimization` block handling in [config.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/config.py) and `run_setup.py` (resolve `materials/` dir, expose completed methods in run summaries, preserve snapshot on resume).
- Add optional `fit_mask` to [calibrate.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/calibrate.py) (sector search + Stage C power fit) without changing default behavior. Write fit-only calibrated TX tables under a separate path with matching split hash.
- Implement `src/materials/observations.py`: strict scanner schema validation, `assign_spatial_train_mask` + second seeded 80/20 split inside dev (~56/14/30 overall), aggregation by `(split, cell_id, earfcn, grid_row, grid_col)`, linear two-face gain averaging, `-135 dBm` floor, `F` and `J` loss functions, plus `min_samples` sensitivity counts (`[3, 20]`).
- **Exit test (`tests/test_materials_observations.py`):** zero block leakage, no ambiguous PCI joins, missed rays retained at floor, exact agreement with analytic two-face/dBm/loss fixtures, and `calibrate.py` fit-mask exclusion verified.

### Milestone 2 — Scene Identity, Partitioning & Portable State
- Extend `build_buildings_mesh` in [build_scene.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/build_scene.py) to persist `building_index.parquet` (stable footprint ID, polygon, vertex/face ranges, roof height, scene hash).
- Implement `src/materials/state.py`: latent parameterization (`u`, `v`, `w` transforms, ordered bounds, frozen parameter flags), portable `state.json` schema, checksums, and atomic checkpoint I/O.
- Extend `configure_scene_rf` in [rf_model.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/rf_model.py) with optional explicit material state binding by exact ID after every frequency reset (`6250 → 1700 → 1871 → 2850 → 6250`, including 801 MHz extrapolation).
- Implement `src/materials/scene.py`: `PathSolver` path attribution with automatic proximity-residual fallback, configurable `max_groups` (default `4`) and `radius_m` (default `100 m`, `null` for unlimited), deterministic merging, single PLY partition export (`merge_shapes=False`), and control-parity check.
- Propagate optional read-only state/scene paths through [simulator.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/simulator.py) (including isolated EARFCN worker subprocesses and adaptive retries).
- **Exit test (`tests/test_materials_scene.py`):** face conservation, roof clearance preserved, no cross-group/cross-carrier bleed, 801 MHz round trip, identical parent/worker state hashes.

### Milestone 3 — Forward Path & Pre-Flight Gradient Probe
- Implement `src/materials/forward.py`: Dr.Jit differentiable forward pass (`loop_mode="evaluated"`), two-face gather, link budget and loss in Dr.Jit prior to `dr.backward()`.
- Add automatic pre-flight AD-vs-FD gradient probe (`specular` / `diffuse` / `diffraction`, interior & full loss) returning verified/discontinuous status per parameter.
- Wire automatic fallback policy: keep `bo`/`pso` on full physics; for gradient methods, fall back to matched-seed centered `*_fd` (clearly labeled with `2 × active_dims` cost) or mark blocked with reason.
- **Exit test (`tests/test_materials_forward.py`):** forward parity ≤ `0.001 dB` vs NumPy on identical gains; synthetic one-wall specular gradient test passes (same sign, ≤ 10% error); LOS control insensitive; fallback status cleanly triggered on discontinuous probe.

### Milestone 4 — Five Continuous Optimizers (Priority 1)
- `src/materials/bayes.py` (continuous `bo`): Matérn (ν=2.5) GP + EI minimizing `F`, 10 LHS warm starts + 15 guided trials, duplicate rejection, seeded pool, checkpoint/resume.
- `src/materials/adam.py`: lr `0.01`, bias-corrected moments, global-norm clip `1.0`, projection, patience/early stop, `adam_fd` mode, resumable moments & sampler state.
- `src/materials/lbfgsb.py`: SciPy `L-BFGS-B` (`jac=True`, unclipped gradients, `maxcor=5`, `maxls=10`, `gtol=1e-4`), fixed full fit panel, accepted-only checkpoints, active-bound logging, warm-restart tracking.
- `src/materials/pso.py`: 8 particles (incl. prior), `w=0.7, c1=c2=1.4, vmax=0.20`, boundary clamping & outward velocity zeroing, synchronous updates, mid-generation resume.
- `src/materials/pso_adam.py`: 60% PSO / 40% Adam budget split, handoff parity check, fresh Adam moments, keep PSO handoff if Adam regresses or parity fails.
- Equal-budget & checkpoint scheduler in `src/materials/__main__.py` (`prepare`, `smoke`, `fit --resume`, `finalize`) validating at `[0, 20, 40, 60, 80, 100]%` GPU budget.
- **Exit tests (`tests/test_materials_optimizers.py`):** toy optimum recovery, boundary saturation behavior, monotonic best-fit tracking, deterministic checkpoint/resume parity across all 5 methods.

### Milestone 5 — 9-Category Material-Library Ablation (Priority 2)
- Validate the 9-category ITU material library (`concrete`, `brick`, `glass`, `marble`, `wood`, `metal`, `plasterboard`, `chipboard`, `plywood`) at all four Vienna EARFCNs (`6250`, `1700`, `1871`, `2850`), including 801 MHz extrapolation.
- Wire ablation CLI mode into `src/materials/__main__.py` and record unsupported/extrapolated entries explicitly in artifacts.
- **Exit test:** all valid categories produce finite, frequency-resolved `(εr, σ)` across all four carriers.

### Milestone 6 — Isolated `bo_categorical` Mode (Priority 3)
- Implement `bo_categorical` in `src/materials/bayes.py`: one-hot encoded K×B inputs, Matérn (ν=2.5) default (RBF option), `J` fit scoring with fixed scattering, 4-category default `{concrete, brick, glass, marble}` (256 discrete assignments), exhaustive mode for 1-group smoke test, 10 random warm starts + 15 EI trials (without replacement), separate output folder `materials/bo_categorical/`.
- **Exit test:** exhaustive 1-group optimum recovered; no duplicate assignments; resume reproduces next suggestion.

### Milestone 7 — Finalization, Acceptance Gate & Reports
- Implement `src/materials/report.py`: production-fidelity reruns (using active snapshot physics) on two fixed seeds, paired bootstrap over 50 m blocks, whole-area and active-area (`≤ 100 m`) breakdowns, per-carrier support/hit-rate/MAE/RMSE/bias/P90, cost/efficiency metrics, and automatic enforcement of the acceptance rule (`≥ 0.2 dB` lower mean val `J`, improved on both seeds, `≤ 1 pp` hit-rate drop).
- Keep outer holdout strictly gated behind locked finalization.
- Write `comparison.json` / `comparison.csv` under `outputs/runs/<run>/materials/`.

### Milestone 8 — Full Pipeline, What-If & GUI Integration
- [src/whatif.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/whatif.py) & [src/retrace_worker.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/retrace_worker.py): load selected base's `state.json` for in-process and subprocess retracing; power/outage edits stay instant; geometry edits re-trace with frozen materials; material changes invalidate full gain cache; tag exports with state hash/source and isolate scenarios by source.
- [src/app.py](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/src/app.py): expose completed `materials_<method>` sources (`bo`, `adam`, `lbfgsb`, `pso`, `pso_adam`, optional `bo_categorical`) in discovery, selection, results, heatmap, compare, and plot endpoints; refuse silent fallback if a requested source is missing; clear KPI/scenario caches on source switch.
- [web/app.js](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/web/app.js) & [web/index.html](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/web/index.html): dynamic API-driven source selector, Pipeline Studio opt-in stage controls (preserving `material_optimization` YAML block), Results viewer tables (method, TX source, hit rate, held-out MAE, run cost), keep aggregate display mesh.
- [run.sh](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/run.sh) & [run.ps1](file:///C:/Users/Lenovo/Desktop/Graduation%20Project/Repo/Telecom-Digital-Twin/run.ps1): opt-in material stages (never auto-run in existing `--all`).

### Milestone 9 — End-to-End Verification & Colab Smoke Readiness
- Run full CPU test suite (`pytest tests/test_materials_*.py` plus existing `test_physics.py`, `test_runs_and_area.py`, `test_whatif.py`, `test_app.py`).
- Verify `python -m src.materials --help` and dry-run CLI commands.
- Document exact Colab GPU execution & resume commands (and add notebook stub if needed).
- Update `INDEX.md` with new `src/materials/` modules and test files.

---

## Verification & Open Notes
- **Local vs GPU:** CPU unit tests and API/GUI wiring can be validated locally; full Sionna RT GPU ray-tracing (`smoke`, `fit`, `finalize`) requires a CUDA/Dr.Jit GPU runtime (e.g., Colab).
- **No regressions to baseline:** Existing `baseline/` outputs remain immutable, and existing `--all` runs stay unchanged.
