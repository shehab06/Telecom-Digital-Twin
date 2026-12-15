# Phase 1 engineering review

**Initial verdict — NEEDS_CORRECTION.** Reviewer A, 16 December 2026. Scope covers W1-01 and W1-03, including child configuration, provenance and crash recovery. Locations refer to the incoming code before corrections.

The focused CPU run of `.venv/bin/python -m pytest -q tests/experiments/test_{runs,preflight}.py` passed 22 tests in 1.67 seconds. The inventory has five full SHA-256 fingerprints. Archive replay remains blocked by the missing CUDA and RT stack. No scanner records were exported.

| ID | Severity | Evidence and requested regression |
|---|---|---|
| A1 | High | In `src/experiments/runs.py` lines 725–739, the completed manifest precedes the requested metrics write. A temporary trial with an unserializable metrics value raised TypeError, had no metrics file and still passed `can_reuse_completed`. Write supplied metrics before marking completion and prove failed writes remain ineligible for reuse. |
| A2 | High | In `runs.py` lines 999–1018, the trial key omits the optimizer seed. A temporary trial with seed 1 was returned for a resume requesting seed 9. Require seed parity when resuming trial results. |
| A3 | High | In `runs.py` lines 177–182 and 915–921, custom paths bypass the config consistency check and are excluded from snapshots. Loading a temporary trial snapshot with its run name through `src/config.py` produced a different scene XML path from the parent. Bind the exact scene and processed assets in the experiment child or reject inconsistent inputs before tracing. Verify actual child paths in addition to settings. |
| A4 | Medium | In `src/simulator.py` lines 255–262 and 439–444, a missing implicit experiment snapshot permits default fallback, while stale parent VDT_BATCH_SIZE affects automatic chunking despite its removal in the child. Fail closed on missing snapshots and ignore the batch environment in experiment mode. Preserve legacy overrides. |
| A5 | Medium | In `runs.py` lines 1020–1044, an existence check followed by nonexclusive directory creation lets two concurrent creators claim one ID. Reserve the experiment directory exclusively and ensure exactly one winner. |
| A6 | Low | The local reference replay report marks the area suite blocked, while the implementation report records three passes. Record the CPU result and keep the three unavailable suites explicitly blocked. |

The first three findings were reproduced in temporary directories on CPU. A4 and A5 follow from code inspection. This review covers the initial state. Corrections and retest evidence belong in the phase issue log.

## Independent recheck on 16 December 2026

**PASS for A1–A5 on CPU.** All 25 focused preflight and trial tests passed in 1.72 seconds. A separate temporary trial reproduced the original serialization error and confirmed the failed result cannot be reused. After successful publication the same trial ID refused a resume with optimizer seed 9 in place of 1. I checked the custom asset forwarding and worker loader, fail-closed snapshot lookup, experiment-only batch isolation, and exclusive directory reservation against the revised code and regression tests. The new asset test exercises the worker loader through an intercepted process launch. CUDA ray tracing remains unverified. A6 is a separate report refresh assigned to the parent.
