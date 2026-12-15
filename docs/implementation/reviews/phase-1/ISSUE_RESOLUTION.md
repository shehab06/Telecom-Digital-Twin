# Phase 1 review corrections

The initial 80 passing tests missed the following failure modes. Five new regression tests failed against the incoming implementation. After correcting the defects and adding three more checks, 85 experiment tests and three legacy area tests passed. Independent reviewers rechecked the corrected code. This evidence covers CPU behavior only.

| Review | Correction | Verification |
|---|---|---|
| [Engineering](ENGINEERING_REVIEW.md) A1–A2 | Persist supplied metrics before committing the terminal manifest. Include optimizer seed in cache identity. | A serialization failure leaves the on-disk trial ineligible for reuse. Different optimizer seeds produce distinct identities. |
| A3–A5 | Pass trial assets to the child, require an experiment snapshot, isolate automatic batching and reserve each trial directory exclusively. | Custom path round-trip, missing snapshot rejection, poisoned environment and concurrent reservation tests. |
| A6 | Regenerate the local replay report with the actual area suite result. | The orchestrator verified three passing area tests in the report. The other three suites remain blocked. |
| [Scientific](SCIENTIFIC_REVIEW.md) B1–B3 | Require labeled unique development IDs and separate outputs with validation suppressed. Verify the complete TX inventory and carrier and power parity before and after Stage C. | Independent guard probes, missing and duplicate manifest cases and unchanged frozen outputs after label poisoning. |
| [Testing](TESTING_REVIEW.md) C1–C2 | Make persisted split metadata authoritative. Check spatial parent IDs and labels before allocating road rows. | Stale metadata, shuffled ordinals and duplicate or unknown parent assignments. Persist IDs before any reorder because spatial blocks cannot detect every within-block permutation. |
| C3 | Require matching guard TX and carrier when counting external support. | A four-band fixture with unrelated cells is blocked. Repeated the city search and prepared the selected area independently. |
| [Research](RESEARCH_REVIEW.md) D1–D3 | Check prediction identity on matched rows, require requested split metadata and apply the simulated signal threshold to both hit masks. | Rejected mismatched cells, carriers and unsplit filtered data. A −160 dBm prediction counts as a miss while preserving the finite training diagnostic. |

Run from the project root with the staged dataset.

```bash
.venv/bin/python -m pytest tests/experiments tests/test_runs_and_area.py -q
```
