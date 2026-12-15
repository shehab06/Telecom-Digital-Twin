# Phase 1 independent testing and validation review

Reviewer C · 2026-12-16 · Initial verdict **NEEDS_CORRECTION**

I independently ran `.venv/bin/python -m pytest tests/experiments tests/test_runs_and_area.py -q`. All 80 tests passed in 8.43 seconds before review corrections. Three split integrity cases below require additional tests. Line numbers refer to the reviewed version.

## Findings

1. **Critical · W1-02 · scanner metadata can override the sealed assignment.** In `src/experiments/splits.py` lines 171–215 and 422–436, the merge keeps the scanner’s unsuffixed split column. I passed a three-row split table with IDs f, v and h assigned to fit, validation and outer holdout, then passed the same scanner IDs with a stale fit label on each. The fit view contained all three IDs. Enforce authoritative split metadata or reject the conflict. The positional fallback for scanners without IDs is also vulnerable to reordering. Require persisted IDs for training or verify the source order. Test both cases with a shuffled split table.
2. **High · W1-02 · road membership must fail closed.** At lines 863–875, the Strategy 1 lookup collapses duplicate IDs before checking cardinality. A second assignment for an outer row can replace its sealed label. Week 2 Mode 2B also treats any unknown label as development. Require unique non-null IDs, matching ID sets and only spatial fit, validation or outer labels before building the lookup. Test duplicate holdout reassignments and unknown labels in both modes.
3. **High · W1-02 · external support can be overstated.** At lines 1299–1327, regional support counts scanner rows and guard transmitters independently by band. I shifted all scanner cell IDs by 10,000 in the four-band test cluster and received OK with zero matching links. Require guard membership by cell ID and carrier for each scored observation. Test a wrong serving cell and a channel mismatch. Recount selected region support before treating its rows as scorable.

## Independent evidence

- W1-01 covers missing raw inputs, redacted fingerprints, atomic reports and simulated GPU probes. W1-03 covers subprocess configuration, cache invalidation, torn events and incomplete trials. W1-04 covers paired metrics, missing carriers and corridor bootstrap. W1-05 tests poisoning, legacy thresholds, power consistency and protected output paths with fixture simulators.
- I joined the saved spatial and Mode 2A tables one-to-one. All 16,610 fit and 10,334 sealed IDs retained their original assignments. The 5,953 spatial validation rows yielded 1,220 road validation rows and 4,733 exclusions. Fit and validation shared no corridor IDs.
- I reselected the 32,897 eligible scanner rows from the processed Vienna parquet and checked channel order. The nearest fit-to-validation distance was 50.205 m on raw positions and 50.0 m on tile centers. Every measurement ID received one assignment. This check uses geometry and metadata only.
- Real CUDA replay and the fit-only physical recalibration remain pending. The CPU tests provide no evidence of GPU runtime or measured RSRP improvement.

## Recheck · 2026-12-16 · PASS for reviewed CPU corrections

All 23 split tests passed independently in 0.73 seconds. Persisted assignments now take precedence over stale scanner labels. Anonymous joins verify ordinal order and spatial blocks. Persist row IDs before any reordering within a block, as block membership alone cannot prove within-block order. The two parent-dependent road modes now reject duplicate IDs and invalid spatial labels. External support requires a guard transmitter matching both cell ID and carrier.

The corrected region at (618000, 482000) has 131 guard transmitters, 2,587 matched rows and 2,583 eligible rows. The saved external table contains only external rows and its four carrier counts match the support report. The separation is 4,408 m by the Chebyshev metric. The initial region counts are superseded.

The 150 m candidate has 37 validation neighborhoods. I verified the 50 m road check keeps 690 of 4,941 validation rows, leaves all 17,622 fit and 10,334 sealed rows intact and assigns every measurement ID once. The recomputed minimum distances are 50.130 m for raw points and 50.0 m for tile centers. The 100 m road sensitivity remains blocked. No CUDA results or final protocol selection are implied by this verdict.
