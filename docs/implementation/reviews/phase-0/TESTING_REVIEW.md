# Independent Phase 0 Testing & Validation Review (Reviewer C)

**Verdict: `NEEDS_REVISION`**

All 25 ticket IDs (`W1-01..W1-08`, `W1-21..W1-23`, `W2-09..W2-20`, `W2-24..W2-25`), their primary owned files, and their `python -m pytest -q tests/experiments/test_*.py` test commands are preserved in `PROGRESS.md` and `FILE_OWNERSHIP.md`, and the Phase 0 plan takes an honest baseline posture on hardware constraints (`BLK-001`/`BLK-002`) and unexecuted Phase 0 tests (`TEST_RESULTS.md`). However, Phase 0 requires revision before human approval and Phase 1 implementation due to **two CRITICAL structural/testability defects**:
1. Splitting `W1-07` and `W1-08` across Phases 2 and 4 introduces a **canonical DAG cycle and protocol-freeze violation** relative to `/home/ahmad/Downloads/hand/dispatch.json` and `TASKS.csv`.
2. Direct inspection of existing `tests/*.py` and modified `src/*.py` modules shows that **the local CPU testing and legacy regression plan (`RSK-009`, `BLK-002`, `MASTER_PLAN.md`) will immediately fail on CPU-only hardware** due to unconditional top-level `mitsuba`/`sionna.rt` imports in 3 of 4 modified `src/` files, GPU/cache requirements in 3 of 4 legacy test suites, and missing `pillow`/`uvicorn` packages in the proposed CPU `.venv`.

---

## Ticket Fidelity Audit Summary (25/25 Tickets Cross-Checked)
- **Ticket IDs (25/25):** Exact match.
- **Owned Files (25/25):** Exact match in `FILE_OWNERSHIP.md`.
- **Test Commands (25/25):** Exact match in `PROGRESS.md`.
- **Dependencies:** 19/25 exact match; 6 diverge due to splitting `W1-07` and `W1-08` (Finding #1).
- **Acceptance Criteria & Mandatory Tests:** Substantially under-specified in `docs/implementation/` compared to the 25 briefs (Finding #3).

---

## Numbered Findings

### Finding 1 — [CRITICAL] Splitting `W1-07` and `W1-08` Across Phases 2 and 4 Introduces a Canonical DAG Cycle and Violates the Protocol-Freeze Gate
- **Evidence:** `dispatch.json:177-287`, `TASKS.csv:12-17`, `DEPENDENCIES.md:60-71`.
- Collapsing `[2A]/[4A]` -> `W1-07` and `[2B]/[4B]` -> `W1-08` creates a cycle `W1-08 -> W2-10 -> W1-07 -> W2-11 -> W1-08`, and executes `W2-09`/`W2-24` before `protocol.json` is frozen.
- **Recommended Correction:** Do not split `W1-07` or `W1-08` across phases. Align phases cleanly to `dispatch.json`'s Week 1 -> Week 2 freeze boundary (`W1-08` freezes Week 1 before any `W2-*` ticket executes; post-material gradient re-check lives naturally in `W2-11` and `W2-19` as designed in the handoff).

### Finding 2 — [CRITICAL] Unrunnable Legacy Regression Gate & Unaddressed Top-Level GPU Imports on CPU-Only Local Track
- **Evidence:**
  - `tests/test_physics.py:8, 11-12, 94-149`, `tests/test_whatif.py:19-22, 120-169`, `tests/test_app.py:226-360` require `mitsuba`/`sionna.rt` or simulated caches/GPU re-traces (only `tests/test_runs_and_area.py` is CPU-runnable locally).
  - `src/simulator.py:15, 18-19`, `src/calibrate.py:11, 21`, `src/build_scene.py:12, 15` have unconditional top-level GPU imports.
  - `BLOCKERS.md` (`BLK-002`) and `MASTER_PLAN.md:50` omit `pillow` (required by `src/area_crop.py:14`) and `uvicorn[standard]`.
- **Recommended Correction:** Add `pillow` and `uvicorn[standard]` to CPU `.venv`; split legacy regression gate explicitly into CPU-runnable (`test_runs_and_area.py` + opt-in unit tests) vs. CUDA-host-only (`test_physics.py`, `test_whatif.py`, `test_app.py`, tagged `BLOCKED_BY_BLK-001` locally); scope lazy GPU import guards into `W1-03`, `W1-05`, and `W1-22`.

### Finding 3 — [HIGH] Missing Acceptance-Test, Edge-Case, Failure/Timeout/Recovery, and Label-Poisoning Specifications in `docs/implementation/`
- **Evidence:** `BLOCKERS.md:9` (`BLK-005`) claims all 25 ticket specs are captured, but no ticket-level acceptance/test matrix exists yet.
- **Recommended Correction:** Create `docs/implementation/VALIDATION_MATRIX.md` enumerating all 25 tickets' acceptance bullets, exact edge-case/failure/timeout/checkpoint/poisoning tests, CPU fixture commands, and GPU physical verification criteria.

### Finding 4 — [HIGH] Incomplete `BLK-001` Ticket Scope & Missing Dual-Axis Status Tracking (`FIXTURE_VERIFIED` vs `GPU_MEASURED`)
- **Evidence:** `BLOCKERS.md:5` lists only 8 of 15 GPU-evidence-dependent tickets (omitting `W1-08, W1-22, W1-23, W2-24, W2-10, W2-11, W2-20`); `PROGRESS.md` uses a single `Status` column.
- **Recommended Correction:** Expand `BLK-001` to all 15 GPU-dependent tickets (plus Phase 5 smoke tests) and split `PROGRESS.md` into two columns: `Code & Fixture Status` and `Physical / GPU Evidence Status`.

### Finding 5 — [MEDIUM] GPU Compute Budget Arithmetic Contradiction (`MASTER_PLAN.md:51-57`)
- **Recommended Correction:** Reconcile `36 min × 5 methods × 3 seeds + 25% reserve = 12 GPU-h` against the `12 GPU-h` total budget; explicitly state that actual per-method deadlines are computed in `W1-08` from *remaining* GPU minutes after Week 1 + `W2-09` + `W2-24`.

### Finding 6 — [MEDIUM] Exclusive File Ownership Violations & Phase 1 Package Initializer Ordering (`FILE_OWNERSHIP.md`)
- **Recommended Correction:** Assign one single primary owning agent per row and explicitly document PEP 420 namespace package behavior in Phase 1 until `W1-08` creates `src/experiments/__init__.py`.

### Finding 7 — [LOW] Critical-Path Hop Count Error (`DEPENDENCIES.md:83`) & Incomplete Manifest v1 Field List (`ARCHITECTURE.md:71-74`)
- **Recommended Correction:** Recompute critical path after Fixing #1 and enumerate all 22 Manifest v1 fields + chunk-retry logging + `peak_vram_mib=null` rule in `ARCHITECTURE.md` §2.1.

### Finding 8 — [SUGGESTION] Standardize Pytest Markers (`fixture_only`, `gpu_rf`) & Offline Manifest/Leakage Checks

---

## Remaining Validation Risks
1. Deferred GPU RF reality (`BLK-001`).
2. Colab hardware drift & preemption (`RSK-006`).
3. Locked real roof heights (`BLK-004`).
4. EARFCN 2850 sample sparsity (`RSK-007`).
5. Version drift between local CPU `.venv` and CUDA host (`numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`).


---

# Round 2 Verification (2026-12-15) — Verdict: `PASS`

All 8 Round 1 findings (`#1–#2 CRITICAL`, `#3–#4 HIGH`, `#5–#6 MEDIUM`, `#7 LOW`, `#8 SUGGESTION`) are concretely resolved in Revision 2 with **zero regressions** and **100% parity** against `dispatch.json` across all 25 tickets.

**Residual Non-Blocking Notes (Tracked for Phase 1):**
1. Clarify in Phase 1 that `W1-03` CUDA subprocess worker parity is exercised during `W1-01`/`W1-05` CUDA execution.
2. Avoid `--strict-markers` in Phases 1–2 (or register `fixture_only`/`gpu_rf` markers early under Agent 0) until `W1-08` lands shared pytest config.
