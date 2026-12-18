# Phase 2 Decision & Review Summary

**Date:** 2026-12-18 · **Reviewed Revision:** `f087892` (with `96af216` noted)  
**Overall Phase 2 Gate Verdict:** **`NO-GO / NEEDS_CORRECTION`**  
**Solver Promotion Disposition:** **BLOCKED — Retain Reference `A` (`config/default.yaml`). Do NOT promote `C_111100` or `config/phase2_fit_earfcn6250_mae8_88.yaml`.**

---

## 1. Independent 4-Reviewer Verdicts

All four independent reviews ran without modifying source or test code, combining `graphify-code` MCP structural analysis, read-only audits of saved GTX 1650 Ti artifacts, and reproducible CPU/ASGI/Node.js probes:

| Reviewer | Domain | Verdict | Findings | Detailed Report |
|---|---|---|---|---|
| **Reviewer A** | Engineering & Architecture | **`NEEDS_CORRECTION`** | `0` Crit · `6` High · `3` Med · `2` Low (`A1`–`A11`) | [ENGINEERING_REVIEW.md](ENGINEERING_REVIEW.md) |
| **Reviewer B** | Telecom RF & Scientific | **`NEEDS_REVISION`** *(Promotion BLOCKED)* | `1` Crit · `4` High · `1` Med · `1` Low (`B1`–`B7`) | [SCIENTIFIC_REVIEW.md](SCIENTIFIC_REVIEW.md) |
| **Reviewer C** | Testing & Validation | **`NEEDS_CORRECTION`** | `1` Crit · `3` High · `3` Med · `1` Low (`C1`–`C8`) | [TESTING_REVIEW.md](TESTING_REVIEW.md) |
| **Reviewer D** | Research & Optimization | **`NEEDS_CORRECTION`** *(Promotion BLOCKED)* | `2` Crit · `3` High · `2` Med · `0` Low (`D1`–`D7`) | [RESEARCH_REVIEW.md](RESEARCH_REVIEW.md) |

See [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) for the full code/Graphify/evidence inventory and [ISSUE_RESOLUTION.md](ISSUE_RESOLUTION.md) for the **15 deduplicated open defects (`P2-01`–`P2-15`)** and ordered fix plan.

---

## 2. Why `C_111100` Promotion & Phase 2 Sign-Off Are Blocked

1. **`DEC-009` Unit Mismatch Flips the Promotion Result (`P2-01` · Critical):** `phase2.py` leaves `score()` on `"raw_row"` instead of deduplicated `10 m` link tiles and feeds raw-row repeat-seed support std (`0.6188 pp` on EARFCN `1700` — **3.84×** inflated over true link-tile std `0.1611 pp`) into the support guard. Under true link-tile noise (`0.500 pp` limit), `C_111100` loses `0.6512 pp` (`7/1,075` tiles) on seed `42` EARFCN `1700` and **fails**, flipping `provisional_profile.yaml` back to `A`.
2. **Confounded `testnew` Refit Baseline & Hollow-Prism Physics (`P2-02` · Critical):** `frozen_cells.parquet` was calibrated with `testnew`'s **`refraction=true, depth=3, 3M`** config, slamming **80/103 (`77.7%`)** power-tuned cells to **`-2.0 dB`**. Comparing `A` (`refraction=false, 2M`) vs. `C_111100` (`refraction=true, 3M, diffraction=false`) on those depressed TX powers handicaps `A`, lets `2M -> 3M` mask `refraction=true`'s matched-ray support drop (`-1.7` to `-3.6 pp`), and exploits hollow `0.25 m` concrete prisms (`16.29 dB` 2-wall loss at `801 MHz`, driving a `+3.3` to `+3.95 dB` B20 bias jump). Disabling diffraction (`C_111110 -> C_111100`) actually degraded *every* fit accuracy metric and won only via a misapplied `0.2` speed tie-breaker on smooth fit loss instead of `DEC-004` validation MAE.
3. **Zero Automated Phase 2 Tests (`P2-03` · Critical):** Both required test suites (`tests/experiments/test_solver_matrix.py`, `tests/experiments/test_gradient_probe.py`) and `W1-07`'s analytic-quadratic FD pre-check are missing (`0%` automated test coverage confirmed by Graphify `affected`).
4. **High-Severity Engineering, Proxy, & Gradient Probe Defects (`P2-04`–`P2-10`):**
   - **Engineering/Orchestration Hygiene:** Bypasses `W1-03` `TrialContext`/Manifest v1 (`A1`); ambient `VDT_CONFIG` hijacks named run snapshots (`A1`, `C3`); `trace()` commits cache metadata before validating `pg` (permanent `NaN` cache poison) and `KeyboardInterrupt` bricks `solver_matrix.csv` (`A4`); force-committed `outputs/phase2/` without `.parquet` files crashes `prepare()` on clean checkouts (`A3`); Linux `cancel_job()` orphans GPU grandchildren and races with `/api/phase2/pause` (`A5`); protected files (`src/app.py`, `web/**`, `run.sh`) edited without a `DECISIONS.md` amendment (`A6`). *(Note: local skill file `agent-engineering/SKILL.md` was unreadable due to a sandbox permission boundary; standard agent/orchestration reliability, provenance, guardrail, and fail-closed checks were applied directly.)*
   - **Multi-Fidelity & TPE (`W1-06`):** `250k` proxy drops to `ρ = 0.7455` out-of-anchor (inverting `A_111100` #1 -> #5), wastes 2/8 anchors on inert `edge_diffraction`, discards `1M` (`ρ = 1.000`, faster than `250k`), uses startup-corrupted proxy runtime (`ρ = -0.345`), and Optuna TPE wastes `5/12` trials re-visiting cached anchors (`D3`, `D4`, `D6`). Neither `tpe` nor `factorial` ran on GPU.
   - **Gradient Probe (`W1-07`):** Only 1 TX / 1 band (`1871`, `refraction=False` hardcoded); `classify()` masks discontinuous/flat FD as `"numerical_only"` when AD is `None`/`NaN` (`C2`); `0` rows hit the `DEC-003` soft-floor (`B4`).

---

## 3. Valuable Scientific Insights Retained from the Local GPU Pilot

Even though `958523be554d` cannot promote a solver, the saved GTX 1650 Ti data surfaced three critical discoveries for Phases 2–5:
1. **`edge_diffraction` is empirically inert on closed 2.5D building prisms** (`|ΔMAE| <= 6×10^-5 dB`, `0.000000 pp` support change across all pairs) — it can be pruned from discrete solver screens.
2. **`terrain_mat` `0.50 m` lossless slab exhibits real Fabry-Pérot resonance** (`-25.67 dB` TM notch at `75°` vs. `-10.50 dB` half-space earth; `0.086` full-loss / `~0.59 dB` interior-loss ripple over `1 cm` at `1872.1 MHz`) — confirming `DEC-010` and requiring slab resolution or freezing `terrain_mat.ε_r` before Phase 4–5 material optimization.
3. **Dr.Jit AD validity boundaries are sharp:** Reliable (`<= 1.4%`) for `buildings_mat` `ε_r, σ` in smooth specular/interior regimes, but **broken** for `buildings_mat.S` under `diffuse=True` (`12–26×` AD-vs-FD mismatch from discrete diffuse ray branching) and for all 6 variables on full-loss `diffraction` (`0/6` verified due to `pg==0` flips at `100k` rays). Phase 4–5 must gate unverified subspaces to `*_fd` fallbacks (`DEC-005`) or derivative-free `BO`/`PSO`.

---

## 4. Required Decisions & Next Steps

Before proceeding to Phase 3 (`W1-21..W1-23`, `W1-08`):
1. **Owner Approval of Phase 1 Gate & Split:** Confirm `150 m` vs. `200 m` inner spatial blocks (and align `phase2.py` to the canonical filtered `split.parquet` so split hashes match Phase 1).
2. **Owner Approval of `DECISIONS.md` Amendment:** Decide whether to formally ratify the Phase 2 Studio GUI integration (`src/app.py`, `web/phase2.js`, `phase2_gui.py`) and `run.sh` changes in `DECISIONS.md` + `FILE_OWNERSHIP.md`.
3. **Execute Remediation Pass (`P2-01`–`P2-15`):** Patch code, untrack `outputs/phase2/`, relocate `config/phase2_fit_earfcn6250_mae8_88.yaml`, add `test_solver_matrix.py` & `test_gradient_probe.py`, pass Round 2 independent CPU re-review, and then run an unconfounded `config/default.yaml` (`refraction=false`) Phase 2 GPU sweep (`matrix`, `tpe`, multi-band `gradient`) on Colab L4.

---

## 5. Post-Review Remediation Status (2026-12-19)

- **Code, Governance & CPU Test Remediation (`P2-01`, `P2-03`–`P2-15`):** Fixed across `src/experiments/{phase2,reports,solver_matrix,gradient_probe,splits}.py`, `src/{app,whatif}.py`, `web/phase2.js`, new test suites `tests/experiments/{test_solver_matrix,test_gradient_probe}.py`, and owner approvals `DEC-002` (`150 m` + `50 m` buffer) & `DEC-013` (Phase 2 Studio GUI / protected paths). See [ISSUE_RESOLUTION.md](ISSUE_RESOLUTION.md).
- **Remaining Before Final Phase 2 Sign-Off:** Clean `config/default.yaml` (`refraction=false`) CUDA GPU rerun on Colab L4 (`P2-02` / `P2-04`) and CUDA legacy suites (`test_physics.py`, `test_whatif.py`, `test_app.py`).
