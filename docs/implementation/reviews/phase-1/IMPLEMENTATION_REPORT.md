# Phase 1 Implementation Report — Baseline & Scientific Validation

**Prepared by:** Agent 0 (Master Orchestrator)  
**Date:** 2026-12-16  
**Tickets Completed (Code & CPU Verification):** `W1-01`, `W1-02`, `W1-03`, `W1-04`, `W1-05`  
**Repository Base Revision:** `89d31e9e31671c5be4b40cc38cd2acfaa892e7d0`

## Exclusively Owned Changes
- **New `src/experiments/` modules (zero GPU imports, PEP 420 namespace — no `__init__.py`):**
  - `src/experiments/preflight.py` (`W1-01`, Agent 2)
  - `src/experiments/splits.py` (`W1-02`, Agent 2)
  - `src/experiments/runs.py` (`W1-03`, Agent 1)
  - `src/experiments/metrics.py` (`W1-04`, Agent 2)
  - `src/experiments/development.py` (`W1-05`, Agent 2)
- **Minimal strictly opt-in edits to existing `src/` modules:**
  - `src/simulator.py` (`W1-03`, Agent 1): lazy `mitsuba`/`sionna.rt` imports, `build_worker_env` fixing stale `VDT_CONFIG`/`VDT_RUN_NAME`/`VDT_BATCH_SIZE` and nonexistent `run_dir` snapshot key, `--worker-config` CLI flag, `retry_counter`, atomic binary-handle `.npy` persistence.
  - `src/calibrate.py` (`W1-05`, Agent 2): lazy `mitsuba` import, opt-in `fit_scanner_df`, `save_dir`, `suppress_validation`, `roof_z_override`, `stage_tracer`, `full_simulator`, `channel_number == earfcn` join validation, post-Stage-C manifest RS-power parity + KPI recomputation.
- **New test suites (`85` tests passing, zero warnings):**
  - `tests/experiments/test_preflight.py` (`9` passed)
  - `tests/experiments/test_splits.py` (`23` passed)
  - `tests/experiments/test_runs.py` (`16` passed)
  - `tests/experiments/test_metrics.py` (`18` passed)
  - `tests/experiments/test_development.py` (`19` passed, incl. mandatory `+999/-999 dB` label-poisoning proof)
- **CPU legacy regression check:** `tests/test_runs_and_area.py` (`3` passed against staged real Vienna GeoTIFFs). Total CPU run: **`88 passed in 8.93s`**.

## Real Vienna Data Audits (`outputs/runs/phase1_cpu_audit/experiment/`)
- **Staged raw datasets (read-only symlinks, full SHA-256 verified):** all 5 files present (`5.4 GB`), `237` valid Operator A cells across `68` sectors (`6250:56, 1700:64, 1871:65, 2850:52`), `32,897` eligible outdoor scanner rows in 2 km window.
- **Strategy 1 (`spatial_block`):**
  - `200 m` inner: `16,610` fit (`77` clusters) / `5,953` val (`19` clusters overall, `17` on `2850` -> `cluster_warning=True` as designed!) / `10,334` sealed `outer_holdout` (`322` blocks), `0` shared `50 m` blocks.
  - `100 m` inner (`2×2` exact multiple of `50 m`): `18,320` fit (`274` clusters) / `4,243` val (**`69` clusters overall, `47` on `2850` -> `cluster_warning=False`**) / `10,334` sealed `outer_holdout`, `0` shared `50 m` blocks.
- **Strategy 2 (`road_segment`):**
  - Mode 2A (`50 m` buffer): `status=OK`, `adequacy=ADEQUATE` (`1,220` val rows, `261` tiles, `66` corridors; `39` tiles / `33` corridors on `2850`; `min_dist(fit, val) = 50.20 m`, `0` shared corridors).
  - Mode 2B (`50 m` buffer): `status=OK`, `adequacy=UNDERPOWERED` (`3` tiles on `2850` in `val`); Mode 2B (`100 m`): `status=BLOCKED` / `UNDERPOWERED` (proving `50 m` Mode 2A is the statistically viable anti-leakage cross-check).
- **Strategy 3 (`independent_region`):**
  - Corrected city-wide search requires a matching transmitter and EARFCN per observation. The selected window is centered at (618000, 482000) in EPSG:31287, 4,408 m away in the Chebyshev metric, with 131 transmitters and no shared cells or rows. The standard preparation pipeline reproduced 2,587 matched observations, with 2,583 remaining after the outdoor and signal filters.
  - The prior 21,433-row estimate counted geographically present measurements without checking serving cells. Discard that estimate and its candidate. Recheck the 0.75 GPU-hour allowance for 131 transmitters before freezing the protocol.

See the [review corrections](ISSUE_RESOLUTION.md) and [split comparison](PHASE_SUMMARY.md). The original 200 m split remains the default pending the owner’s decision.

## Explicitly Blocked Physical / GPU Checks (`BLK-001`)
- No NVIDIA CUDA GPU (`nvidia-smi` absent; AMD RX 6800/6900 XT local workstation).
- Blocked until CUDA host execution: `vienna_archive_001` archival GPU replay (`W1-01`), real GPU fit-only mentor refit (`W1-05`), and CUDA legacy suites (`tests/test_physics.py`, `test_whatif.py`, `test_app.py`).
