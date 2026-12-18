# Implementation Progress Tracker (Revision 4 — Dual-Axis Code/Fixture vs. GPU Evidence Tracking)

**Phase 1** — Baseline and scientific validation. [CPU evidence and review](reviews/phase-1/PHASE_SUMMARY.md).
**Phase 2** — [Experiment reports and run guide](PHASE_2.md). The **`150 m` inner split + `50 m` road buffer** (`DEC-002`) and Phase 2 Studio GUI / protected-path edits (`DEC-013`) were approved by the owner on 2026-12-19.

## Phase Status Summary

| Phase | Name | Code & Fixture Status | Physical / GPU Evidence Status | Human Approval |
|---|---|---|---|---|
| Phase 0 | Project Audit & Implementation Plan | `VERIFIED` (Reviews Complete & Resolved) | `NOT_REQUIRED` | `APPROVED` |
| Phase 1 | Baseline and scientific validation | `FIXTURE_VERIFIED` (`150 m` + `50 m` buffer approved via `DEC-002`) | `BLOCKED_BY_BLK-001` for archival replay and physical refit | `SPLIT_APPROVED` (GPU replay pending) |
| Phase 2 | Week 1 Sionna RT Calibration & Initial Gradient Probe | `FIXTURE_VERIFIED` (`test_solver_matrix.py`, `test_gradient_probe.py`, `test_reports.py`; all CPU defects & `P2-10` closed via `DEC-013`) | Historical `testnew` promotion blocked; clean `config/default.yaml` GPU rerun pending (`BLK-001`) | `DEC-013_APPROVED` (GPU rerun pending) |
| Phase 3 | Physical Input Calibration & Week 1 Freeze | `PENDING` | `PENDING` (`BLK-001`, `BLK-004`) | Not yet requested |
| Phase 4 | Week 2 RT Screen, Combined Inputs & Materials | `PENDING` | `PENDING` (`BLK-001`, `BLK-004`) | Not yet requested |
| Phase 5 | Material Optimization Algorithms (6 Optimizers) | `PENDING` | `PENDING` (`BLK-001` smoke) | Not yet requested |
| Phase 6 | Joint Calibration, Benchmarking & Ablations | `PENDING` | `PENDING` (`BLK-001`, `BLK-004`) | Not yet requested |
| Phase 7 | Final Integration & Handoff | `PENDING` | `PENDING` (`BLK-001`) | Not yet requested |

## 25-Ticket Tracker (All 25 Intact IDs Preserved)

Allowed states: `PENDING`, `READY`, `IN_PROGRESS`, `UNDER_REVIEW`, `NEEDS_CORRECTION`, `BLOCKED`, `FIXTURE_VERIFIED`, `VERIFIED`, `AWAITING_HUMAN_APPROVAL`, `APPROVED`, `COMPLETED`.  
Physical / GPU Evidence states: `NOT_REQUIRED`, `BLOCKED_BY_BLK-001`, `BLOCKED_BY_BLK-004`, `MEASURED_VERIFIED`.

| Ticket | Phase | Agent | Code & Fixture Status | Physical / GPU Evidence | Owned Primary Module | Test Command |
|---|---|---|---|---|---|---|
| `W1-01` | 1 | Agent 2 | `FIXTURE_VERIFIED` | `BLOCKED_BY_BLK-001` (replay) | `src/experiments/preflight.py` | `python -m pytest -q tests/experiments/test_preflight.py` |
| `W1-02` | 1 | Agent 2 | `FIXTURE_VERIFIED` | `NOT_REQUIRED` (real CPU data) | `src/experiments/splits.py` | `python -m pytest -q tests/experiments/test_splits.py` |
| `W1-03` | 1 | Agent 1 | `FIXTURE_VERIFIED` | `NOT_REQUIRED` (CPU + worker) | `src/experiments/runs.py` | `python -m pytest -q tests/experiments/test_runs.py` |
| `W1-04` | 1 | Agent 2 | `FIXTURE_VERIFIED` | `NOT_REQUIRED` (CPU scoring) | `src/experiments/metrics.py` | `python -m pytest -q tests/experiments/test_metrics.py` |
| `W1-05` | 1 | Agent 2 | `FIXTURE_VERIFIED` | `BLOCKED_BY_BLK-001` | `src/experiments/development.py` | `python -m pytest -q tests/experiments/test_development.py` |
| `W1-06` | 2 | Agent 3 | `FIXTURE_VERIFIED` | `BLOCKED_BY_BLK-001` (clean rerun pending) | `src/experiments/solver_matrix.py` | `python -m pytest -q tests/experiments/test_solver_matrix.py tests/experiments/test_reports.py` |
| `W1-07` | 2 | Agent 5 | `FIXTURE_VERIFIED` | `BLOCKED_BY_BLK-001` (clean rerun pending) | `src/experiments/gradient_probe.py` | `python -m pytest -q tests/experiments/test_gradient_probe.py` |
| `W1-21` | 3 | Agent 4 | `PENDING` | `BLOCKED_BY_BLK-004` (roofs locked) | `src/experiments/input_bounds.py` | `python -m pytest -q tests/experiments/test_input_bounds.py` |
| `W1-22` | 3 | Agent 4 | `PENDING` | `BLOCKED_BY_BLK-001` & `BLK-004` | `src/experiments/roof_fit.py` | `python -m pytest -q tests/experiments/test_roof_fit.py` |
| `W1-23` | 3 | Agent 4 | `PENDING` | `BLOCKED_BY_BLK-001` | `src/experiments/radio_fit.py` | `python -m pytest -q tests/experiments/test_radio_fit.py` |
| `W1-08` | 3 | Agent 0 | `PENDING` | `BLOCKED_BY_BLK-001` (`FIXTURE_ONLY` proto) | `src/experiments/protocol.py` | `python -m pytest -q tests/experiments/test_protocol.py` |
| `W2-09` | 4 | Agent 3 | `PENDING` | `BLOCKED_BY_BLK-001` | `src/experiments/screen.py` | `python -m pytest -q tests/experiments/test_screen.py` |
| `W2-24` | 4 | Agent 4 | `PENDING` | `BLOCKED_BY_BLK-001` & `BLK-004` | `src/experiments/input_refit.py` | `python -m pytest -q tests/experiments/test_input_refit.py` |
| `W2-10` | 4 | Agent 5 | `PENDING` | `BLOCKED_BY_BLK-001` | `src/experiments/materials.py` | `python -m pytest -q tests/experiments/test_materials.py` |
| `W2-11` | 4 | Agent 5 | `PENDING` | `BLOCKED_BY_BLK-001` | `src/experiments/objective.py` | `python -m pytest -q tests/experiments/test_objective.py` |
| `W2-12` | 5 | Agent 1 | `PENDING` | `NOT_REQUIRED` (CPU harness) | `src/experiments/benchmark.py` | `python -m pytest -q tests/experiments/test_benchmark.py` |
| `W2-13` | 5 | Agent 6A | `PENDING` | `BLOCKED_BY_BLK-001` (GPU smoke) | `src/experiments/gd.py`, `src/experiments/adam.py` | `python -m pytest -q tests/experiments/test_gd.py tests/experiments/test_adam.py` |
| `W2-14` | 5 | Agent 6B | `PENDING` | `BLOCKED_BY_BLK-001` (GPU smoke) | `src/experiments/lbfgsb.py` | `python -m pytest -q tests/experiments/test_lbfgsb.py` |
| `W2-15` | 5 | Agent 6C | `PENDING` | `BLOCKED_BY_BLK-001` (GPU smoke) | `src/experiments/bayesian.py` | `python -m pytest -q tests/experiments/test_bayesian.py` |
| `W2-16` | 5 | Agent 6D | `PENDING` | `BLOCKED_BY_BLK-001` (GPU smoke) | `src/experiments/pso.py` | `python -m pytest -q tests/experiments/test_pso.py` |
| `W2-17` | 5 | Agent 6E | `PENDING` | `BLOCKED_BY_BLK-001` (GPU smoke) | `src/experiments/hybrid.py` | `python -m pytest -q tests/experiments/test_hybrid.py` |
| `W2-18` | 6 | Agent 7 | `PENDING` | `BLOCKED_BY_BLK-001` | `src/experiments/campaign.py` | `python -m pytest -q tests/experiments/test_campaign.py` |
| `W2-19` | 6 | Agent 7 | `PENDING` | `BLOCKED_BY_BLK-001` | `src/experiments/verification.py` | `python -m pytest -q tests/experiments/test_verification.py` |
| `W2-25` | 6 | Agent 7 | `PENDING` | `BLOCKED_BY_BLK-001` & `BLK-004` | `src/experiments/input_review.py` | `python -m pytest -q tests/experiments/test_input_review.py` |
| `W2-20` | 7 | Agent 8 | `PENDING` | `BLOCKED_BY_BLK-001` (`PENDING` release) | `src/experiments/release.py` | `python -m pytest -q tests/experiments/test_release.py` |
