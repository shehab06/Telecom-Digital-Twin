# Phase 1 scientific and RF review

**Initial verdict — NEEDS_REVISION.** Reviewer B examined W1-05 against the ticket, its acceptance matrix, the calibration implementation and the named Vienna CPU audit on 2026-12-16. This records the state before corrections.

| ID | Severity | Finding and required regression |
|---|---|---|
| B1 | High | The optional column checks in `_guard_fit_rows` and `_guard_val_rows` accepted the entire unlabeled scanner table as both inputs in a direct CPU probe. This would include the sealed rows in fitting. Require explicit split labels and stable unique identifiers on both development views, reject overlap and reject unlabeled opt-in calibration before tracing. Test dropping each column separately. |
| B2 | High | Calling `run_calibration` directly with only `fit_scanner_df` selects the ordinary calibrated directory and invokes full validation. Require an isolated destination and validation suppression together with the fit view. Reject partial combinations before I/O. Keep ordinary legacy runs unchanged. |
| B3 | High | A one-cell manifest copied from the 237-cell audit passed `_verify_manifest_power_parity` against the entire inventory. The inner join tests only matching manifest rows. Require a complete, unique inventory and matching carrier IDs before fitting power, then verify post-shift power parity across that full inventory. Test missing, empty and repeated manifest entries. |

## Supporting evidence

- The independent CPU command `.venv/bin/python -m pytest -q tests/experiments/test_development.py` returned 18 passes in 3.88 seconds. The labeled fixture preserved identical frozen cell and offset files under validation and holdout label poisoning. The clean path shares fit data between geometry and power and freezes the result before validation.
- The 237 cells in the named run have zero sectors with heterogeneous electrical tilt, TX elevation, antenna height or XY among the 68 groups keyed by eNB and azimuth. Representative-cell checks apply to this inventory. Check all affected cells if the grouping changes in a later deployment.
- The probe used schema and inventory consistency checks only. No holdout accuracy was calculated. The physical replay, actual roof intersections and fit-only full-fidelity RF results still require the CUDA host under BLK-001.

## Independent recheck on 2026-12-16

**PASS for B1–B3 on CPU.** The revised development suite passed all 19 tests in 3.99 seconds. Additional independent probes verified rejection when either column was absent on either view and when labeled views shared row IDs. The fit-only entry point now requires validation suppression and an isolated destination, with the legacy regression still passing. Stage C checks cell identity, carrier and starting power before fitting. The final parity check rejected missing manifests and manifests containing 0, 1 or 236 cells from the 237-cell inventory. Physical evidence remains pending under BLK-001.
