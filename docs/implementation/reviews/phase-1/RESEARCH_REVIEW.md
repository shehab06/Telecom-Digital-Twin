# Phase 1 independent research and optimization review

**Reviewer D · 2026-12-16 · Initial verdict NEEDS_CORRECTION**

I checked the initial Phase 1 scoring implementation against W1-04, DEC-003 and DEC-004. The focused CPU suite passed all 16 tests in 1.85 seconds. Three additional two-row probes exposed weaknesses at the public scoring boundary. Line numbers refer to the incoming implementation.

| ID | Severity | Evidence and required correction |
|---|---|---|
| D1 | High | In `src/experiments/metrics.py` lines 1422–1440, alignment drops the candidate carrier and cell before joining. A reference on carrier 6250 with cells 1 and 2 accepted a candidate on 1700 with cell 3 using the same two row IDs. The result was 0 dB candidate MAE on carrier 6250 and a passing support guard. Verify shared EARFCN and cell ID on each matched row, reject mismatches and keep unmatched rows as misses. |
| D2 | High | Around line 1497, requesting only validation via `active_splits=["val"]` with no split column on the eligible table silently scored both rows. Require explicit split metadata when a filter is requested. Preserve the standalone unsplit scoring fixture when no filter is requested. |
| D3 | Medium | Lines 1087–1099 accepted finite predictions at −160 dBm with stale `valid=True` as 100% supported. Enforce the configured simulated threshold when forming validation hit masks on both sides. Preserve finite positive-gain values for the smooth training diagnostic. |

## Scientific assessment

- The smooth diagnostic uses a numerically stable soft floor, pseudo-Huber residual and the specified zero-gain penalty. The flat 30 dB diagnostic remains separate.
- The bootstrap counts repeated cluster draws, resamples paired differences and averages across carriers. A missing carrier or one available cluster cannot establish a confidence interval. Validation needs both adequate support and a defined interval before promotion.
- The real 200 m split has 19 occupied validation neighborhoods, below the planned 30-cluster warning threshold. The proposed 100 m split should remain an explicit protocol choice before selection. Smaller neighborhoods increase the group count but can leave nearby groups correlated. Preserve the buffered road check and retain the original 50 m outer holdout.
- No GPU measurements or optimizer rankings follow from these checks. The parent integration report should record regression results and disposition for D1–D3.

## Independent recheck · PASS for Phase 1 CPU scoring

All 18 metric tests passed in 2.14 seconds. I reran the two-row probes independently. Mismatched carriers and cell IDs now raise separate errors (D1), filtering without split metadata raises an error (D2), and both −160 dBm predictions count as misses while the smooth loss remains defined (D3). All three findings are resolved.

The proposed 150 m neighborhoods retain the exact original set of 10,334 outer row IDs. I verified this directly against the 200 m and buffered 50 m parquets and confirmed that every buffered validation row belongs to the new inner validation set. There are 37 validation clusters overall and 29 on 2850. The 50 m road check retains 690 rows in 161 tiles across 50 corridors, with 31 tiles and 25 corridors on 2850. Both checks clear their count thresholds. The 100 m road sensitivity remains blocked with zero eligible validation rows on 2850.

I support proposing 150 m neighborhoods and the 50 m road check for approval based on data coverage alone. Freeze the choice before comparing model errors. The 150 m grouping preserves the 50 m block boundaries, but adjacency can still induce correlation. No RF performance evidence is implied.
