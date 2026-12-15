# Phase 0 Issue Resolution Log

**Date:** 2026-12-15  
**Reviewers Audited:** Reviewer A (Engineering), Reviewer B (Telecom RF & Scientific), Reviewer C (Testing & Validation), Reviewer D (Research & Optimization)  
**Initial Verdicts:** All 4 reviewers independently returned `NEEDS_REVISION`, surfacing **4 distinct CRITICAL** findings and **15 HIGH** findings (plus MEDIUM/LOW items). Every CRITICAL and HIGH finding has been resolved in Revision 2 of `docs/implementation/`.

---

## Resolution Matrix (All CRITICAL & HIGH Findings)

| Unified ID | Severity | Raised By | Root Cause | Concrete Resolution Applied | Verified In |
|---|---|---|---|---|---|
| **RES-001** | **CRITICAL** | B (#1), D (#1) | Flat `30.0 dB` penalty at hard `-135 dBm` cutoff created a perverse reward for dropping links with `meas > -105 dBm`, broke $C^1$ smoothness for L-BFGS-B, and falsely failed `W1-07` AD-vs-FD checks. | Replaced training objective with a continuous $C^1$-smooth soft-floor (`tau=1 dB`) pseudo-Huber loss for `pg > 0` + monotonic miss penalty `max(30.0, |-135.0 - m|)` for `pg == 0` + `lambda=0.01 dB` prior anchor; retained unpenalized paired MAE + archival `+30 dB` diagnostic in `W1-04`; split `W1-07` AD check into frozen-mask interior + full smooth objective; added mandatory monotonicity-under-support-drop test. | `MASTER_PLAN.md`, `DECISIONS.md` (`DEC-003`), `RISKS.md` (`RSK-005`), `VALIDATION_MATRIX.md` |
| **RES-002** | **CRITICAL** | A (#5), C (#1) | Splitting `W1-07` and `W1-08` across Phases 2 & 4 introduced a canonical DAG cycle (`W1-08 -> W2-10 -> W1-07 -> W2-11 -> W1-08`), ran `W2-09`/`W2-24` before `protocol.json` freeze, and miscounted the critical path (`10` vs actual `12` edges). | Eliminated all cross-phase splits; mapped all 25 intact tickets edge-for-edge matching `dispatch.json` (`P1: W1-01..05`, `P2: W1-06, W1-07`, `P3: W1-21..23, W1-08`, `P4: W2-09, W2-24, W2-10, W2-11`, `P5: W2-12..17`, `P6: W2-18, W2-19, W2-25`, `P7: W2-20`); programmatically verified `0` cycles, `0` phase inversions, exact 13-node (12-edge) critical path. | `MASTER_PLAN.md`, `DEPENDENCIES.md`, `DECISIONS.md` (`DEC-006`), `PROGRESS.md` |
| **RES-003** | **CRITICAL** | A (#1) | Subprocess worker `_trace_earfcn_in_subprocess` leaked stale `VDT_RUN_NAME`/`VDT_BATCH_SIZE`, failed `_build_paths` fallback checks on custom scenes (`W1-22`) & 20 m grids (`W2-09`), and lacked a wire contract for `W2-10` material overrides. | Specified explicit `VDT_RUN_NAME`/`VDT_CONFIG`/`VDT_BATCH_SIZE` set-or-clear + `config_snapshot_yaml` fix in `W1-03`, self-contained `run_dir/{scene,processed}` staging for custom geometry/grids, and `cfg["scene"]["material_overrides"]` transport via atomic `config_snapshot.yaml`. | `ARCHITECTURE.md` (§2.1, §3), `RISKS.md` (`RSK-002`), `VALIDATION_MATRIX.md` |
| **RES-004** | **CRITICAL** | A (#2, #3), C (#2) | 3 of 4 modified `src/` files had unconditional top-level `mitsuba`/`sionna.rt` imports; 3 of 4 legacy test suites require CUDA/Sionna; CPU `.venv` omitted `pillow`/`uvicorn`; bare `requirements.txt` legacy `pytest tests` would fail on `scikit-learn`. | Added `pillow` & `uvicorn[standard]` to CPU `.venv`; scoped lazy GPU imports into `W1-03`, `W1-05`, `W1-22`; mandated lazy optional package imports + `pytest.importorskip` in `tests/experiments/`; split legacy regression gates cleanly into CPU-runnable (`test_runs_and_area.py`) vs. CUDA-host-only (`test_physics`, `test_whatif`, `test_app`). | `MASTER_PLAN.md`, `ARCHITECTURE.md` (§1, §3), `BLOCKERS.md` (`BLK-001`, `BLK-002`), `RISKS.md` (`RSK-009`) |
| **RES-005** | **HIGH** | B (#2, #3, #4), D (#5) | Missing exact material parameterization/bounds; lossless `very_dry_ground` dead-zone; `0.5 m` ground slab Fabry-Pérot resonance; `S_ground=0.0` zero-gradient trap & `S=1.0` singularity; Dr.Jit `log(0)` NaN, AD VRAM OOM & `extend_scene_with_mesh` AD risk. | Froze ITU-R P.2040 bounds (`DEC-010`), capped $S \le 0.85$, mandated analytical pristine ITU lookup + exact BSDF IDs, added Fabry-Pérot sweep + `< 0.05 dB` freeze rule + interior init (`S_ground=0.05`) if unfrozen, double-safe `dr.select` log, per-carrier/small-batch gradient accumulation, and `extend_scene_with_mesh` AD check in `W1-07`. | `ARCHITECTURE.md` (§2.4), `DECISIONS.md` (`DEC-010`), `RISKS.md` (`RSK-003`, `RSK-004`), `VALIDATION_MATRIX.md` |
| **RES-006** | **HIGH** | B (#7), D (#2, #4, #5) | Raw-row vs. 10 m link-tile contradiction; EARFCN `2850` 1-tile disqualification cliff (`0.5 pp = 0.70 tiles`); tiny ~15–20 cluster count under 200 m inner split; `DEC-001` (2 global groups) × `DEC-004` (`>= 0.5 dB`) tension & unspecified TX base for `W2-18`. | Added `DEC-009` (deduplicated 10 m link tiles `min_samples=1` primary + `3, 20` & raw-row diagnostics); updated `DEC-004` (noise-calibrated support guard `max(0.5pp, 2/N_carrier, 2*repeat_std)` + two-tier `0.2 dB` verified / `0.5 dB` promotion); added `W1-02` cluster-count audit (`G_val < 30` or `G_val,2850 < 12` -> stratify or 100 m blocks); pinned `W2-18` on `frozen_cells.parquet` and narrowed Week 2 claim explicitly (`DEC-001`, `DEC-011`). | `MASTER_PLAN.md`, `DECISIONS.md` (`DEC-001`, `DEC-002`, `DEC-004`, `DEC-009`, `DEC-011`), `RISKS.md` (`RSK-007`) |
| **RES-007** | **HIGH** | C (#5), D (#3, #6) | GPU budget arithmetic error (`36 min × 5 × 3 + 25% = 12 GPU-h` alone vs `12 GPU-h` total); missing search-panel sizing & sub-2M screening; ambiguous clock/JIT tax, missing matched validation checkpoints, Hybrid mid-gen waste, and missing optimizer defaults. | Fixed budget math with explicit Envelope A (`12 GPU-h` dynamic per-method cap) vs. Envelope B (`18 GPU-h` if user-authorized); separated search vs. verification fidelity with rank-correlation check; froze full hyperparameters, synchronized GPU-s primary cap (excl. JIT warmup/I/O), matched `[0,20,40,60,80,100]%` validation checkpoints, complete-generation Hybrid rollover, `adam_fd`/`lbfgsb_fd` labels, and LHS/random floor. | `MASTER_PLAN.md` (§3), `DECISIONS.md` (`DEC-005`), `VALIDATION_MATRIX.md` |
| **RES-008** | **HIGH** | A (#4, #6, #7, #8) | `outputs/runs/` GUI pollution & non-atomic YAML crash; missing safety seams in `calibrate.py`/`build_scene.py`/`rf_model.py`; cross-VM `time.monotonic()` reset; NumPy `.npy` atomic pitfall; incomplete cache key & Manifest v1 fields. | Atomic `config_snapshot.yaml` + binary-handle `.npy` + torn `events.jsonl` tolerance; inner evals under `<campaign>/experiment/evals/`; `fit_scanner_df`/`save_dir`/injectable seams in `calibrate.py`; `cells_df_override` + geometry-hashed IDs in `build_scene.py`; cross-VM cumulative `Budget` + `_BudgetExhausted`/`WARM_RESTART` for L-BFGS-B; complete 22-field Manifest v1 & canonical cache-key schema. | `ARCHITECTURE.md` (§2.1, §2.3, §3), `VALIDATION_MATRIX.md` |
| **RES-009** | **HIGH** | B (#5, #6) | `+3.35 dB` systematic bias compensation in `W2-09` & double-counting in `W2-25`; multi-carrier clearance/negative-tilt bug on non-`rep_row` cells; unspecified RET scope & Stage C L2-vs-L1 power fit. | Required de-biased MAE, $R$, support, and deep-NLOS strata in `W2-09`; SVD Jacobian + bound-pinning & signed `bias_db` audits in `W2-10`/`W2-25`; multi-carrier clearance (`>= 1.5 m`) & `electrical_tilt_deg >= 0` across all co-located cells + upward-only trapped-TX rule + per-cell RET scope freeze in `W1-21`/`W1-23`; L1/penalized power fit in `W1-23`. | `MASTER_PLAN.md`, `DECISIONS.md` (`DEC-007`), `RISKS.md` (`RSK-004`), `VALIDATION_MATRIX.md` |
| **RES-010** | **HIGH** | A (#9, #10), C (#3, #4, #6, #7) | Missing 25-ticket `VALIDATION_MATRIX.md`; `BLK-001` listed only 8/15 GPU tickets; single-axis `PROGRESS.md`; dual-agent ownership rows in `FILE_OWNERSHIP.md`; incomplete Graphify `affected` callers. | Created `VALIDATION_MATRIX.md` covering all 25 tickets; expanded `BLK-001` to all 15 GPU-dependent tickets; split `PROGRESS.md` into `Code & Fixture Status` + `Physical / GPU Evidence`; assigned strictly 1 primary agent per row + PEP 420 rule in `FILE_OWNERSHIP.md`; updated `ARCHITECTURE.md` §3 Graphify callers. | `VALIDATION_MATRIX.md`, `BLOCKERS.md`, `PROGRESS.md`, `FILE_OWNERSHIP.md`, `ARCHITECTURE.md` |

## Remaining Unresolved / Open Decisions Requiring User Sign-Off
1. **Protocol & Threshold Sign-Off (`DEC-003`, `DEC-004`, `DEC-009`, `DEC-010`):** Confirm the continuous $C^1$ monotonic training objective, 10 m link-tile primary unit, two-tier `0.2 dB` verified / `0.5 dB` promotion gate with noise-calibrated EARFCN `2850` support guard, and ITU-R P.2040 material bounds.
2. **GPU Compute Envelope (`BLK-001`):** Confirm whether external NVIDIA CUDA execution will target **Envelope A (12 GPU-h)** or **Envelope B (18 GPU-h)** once local CPU implementation is approved.
3. **Unsurveyed Roof Heights (`BLK-004`):** Confirm keeping real building roof heights **locked at `0.0 m`** (synthetic sensitivity only) unless surveyed Vienna roof-height uncertainty intervals are supplied.


---

## Round 2 Independent Re-Verification Results (2026-12-15T20:16Z)

All four independent reviewers re-audited Revision 2 independently and returned unanimous **`PASS`** with **zero regressions**:

| Reviewer | Round 1 Verdict | Findings (Crit/High/Med/Low) | Resolved | Round 2 Verdict |
|---|---|---|---|---|
| **Reviewer A — Engineering** | `NEEDS_REVISION` | 10 (1C / 5H / 3M / 1L) | 10 / 10 | **`PASS`** |
| **Reviewer B — Telecom RF & Scientific** | `NEEDS_REVISION` | 8 (1C / 4H / 2M / 1L) | 8 / 8 | **`PASS`** |
| **Reviewer C — Testing & Validation** | `NEEDS_REVISION` | 8 (2C / 2H / 2M / 1L / 1S) | 8 / 8 | **`PASS`** |
| **Reviewer D — Research & Optimization** | `NEEDS_REVISION` | 8 (1C / 5H / 1M / 1L) | 8 / 8 | **`PASS`** |

**Non-Blocking Implementation Guardrails Carried into Phases 1–4:**
- `W1-03`: Dedicated atomic snapshot inside `<campaign>/experiment/evals/<eval-id>/` + explicit `list_saved_runs()` crash-resilience test.
- `W1-04` / `W1-08`: Lock within-tile RSRP aggregation rule (median dBm vs. linear-mW mean vs. arithmetic dBm mean), register `fixture_only`/`gpu_rf` pytest markers cleanly, and account for the 6th LHS/random floor inside `W1-08` per-method cap division.
- `W2-10` / `W2-11`: Use overflow-safe `float32` `softplus(z) = dr.maximum(z, 0.0) + dr.log(1.0 + dr.exp(-dr.abs(z)))`, apply $\lambda \|\theta_{01} - \theta_{01,0}\|_2^2$ strictly in normalized `[0,1]` coordinates, and cap `terrain_mat` $\sigma(f) \le 1.0\text{ S/m}$ if unfrozen.


---

## Round 3 / 3b Independent Verification — Three-Strategy Splitting Modification (2026-12-15T20:53Z)

Following the project owner's request to incorporate **three splitting strategies** (`spatial_block`, buffered `road_segment`, and `independent_region`), all four independent reviewers audited Revision 3 and caught 5 concrete defects (cross-split leakage / outer-holdout seal breach on Strategy 2, Euclidean vs. Chebyshev `L_∞ > 4000 m` guard-band overlap on Strategy 3, naive `25 m` intersection chaining & multi-row/stationary trajectory jitter, per-strategy file vs. duplicate `row_id` schema clash, and `W1-04`/`W1-08`/`W2-25` sync). All 5 were resolved in **Revision 3b**, achieving **unanimous 4/4 `PASS`**:

| Reviewer | Round 3 Verdict | Issues Found | Resolved | Round 3b Verdict |
|---|---|---:|---:|---|
| **Reviewer A — Engineering** | `NEEDS_REVISION` | 5 (1C / 1H / 2M / 1L) | 5 / 5 | **`PASS`** |
| **Reviewer B — Telecom RF & Scientific** | `NEEDS_REVISION` | 5 (1C / 2H / 1M / 1L) | 5 / 5 | **`PASS`** |
| **Reviewer C — Testing & Validation** | `NEEDS_REVISION` | 4 (2C / 1H / 1M) | 4 / 4 | **`PASS`** |
| **Reviewer D — Research & Optimization** | `NEEDS_REVISION` | 4 (1C / 2H / 1M) | 4 / 4 | **`PASS`** |


---

## Round 4 Independent Verification — Expanded Phase Technique Suite (`DEC-012`, 2026-12-15T21:30Z)

Following the project owner's request to incorporate the full phase-by-phase calibration & optimization technique suite (Phase 2: Factorial Design, Multi-Fidelity, TPE; Phase 3: Sensitivity Analysis, Profiled Power, Block Coordinate, MADS, Iterative Refinement; Phase 4–5: GD + Adam + L-BFGS-B + BO + PSO + Hybrid PSO+Adam; Phase 6: Alternating Optimization + Ablation Studies), all four independent reviewers audited Revision 4 and returned **unanimous 4/4 `PASS_WITH_CONDITIONS`** (zero blockers; exact `12.00` & `18.00 GPU-h` arithmetic verified):

| Reviewer | Round 4 Verdict | Conditions Raised | Resolved in Rev 4b |
|---|---|---|---|
| **Reviewer A — Engineering** | `PASS_WITH_CONDITIONS` | Stale `5->6/7` counts, `gd.py` defaults, `optuna` in CPU `.venv`, 26 test files | **All Resolved** |
| **Reviewer B — Telecom RF & Scientific** | `PASS_WITH_CONDITIONS` | MADS `[-1,1]^d` normalization + Phase-1 feasibility lift + CRN, monotonic Profiled RS Power, TPE `S1.fit`/runtime scalarization, Alternating `S1.fit` early stop + Region 2 attribution | **All Resolved** |
| **Reviewer C — Testing & Validation** | `PASS_WITH_CONDITIONS` | Stale counts & `gd_fd`/`optuna` sync, 4 concrete assertions in `VALIDATION_MATRIX.md` | **All Resolved** |
| **Reviewer D — Research & Optimization** | `PASS_WITH_CONDITIONS` | `gd.py` defaults + `LHS` $x_0$, Alternating per-cycle sub-caps + CRN seed `42`, TPE deduplication + Spearman $\rho$ | **All Resolved** |
