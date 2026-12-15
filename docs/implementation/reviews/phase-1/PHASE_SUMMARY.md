# Phase 1 decision report

**16 December 2026 · CPU and fixture checks passed · GPU evidence pending · Awaiting owner approval**

All five tickets W1-01 through W1-05 have CPU implementations. The [four reviews and correction log](ISSUE_RESOLUTION.md) cover 15 findings. The final local suite passed 88 tests. [Implementation details](IMPLEMENTATION_REPORT.md) separate data audits from simulated fixtures.

## Recommended validation split

Use **150 m inner neighborhoods with the 50 m buffered road check**. This additional candidate was tested because the planned 200 m and 100 m options each failed a different support check. Selection used counts and geometry only. No model errors were compared. The current default remains 200 m pending approval.

| Inner side | Fit rows | Inner validation rows | Validation neighborhoods | Neighborhoods on 2850 | Buffered validation rows | Buffered tiles on 2850 |
|---|---:|---:|---:|---:|---:|---:|
| 200 m | 16,610 | 5,953 | 19 | 17 | 1,220 | 39 |
| 150 m | 17,622 | 4,941 | 37 | 29 | 690 | 31 |
| 100 m | 18,320 | 4,243 | 69 | 47 | 438 | 17 |

All three use seed 42 and preserve the same 10,334 sealed test rows. Each inner side is an exact multiple of 50 m. The 200 m case falls below the 30-neighborhood target. The 100 m case falls below 20 buffered tiles on the sparsest carrier. Only 150 m clears both checks among the options tested. Neighboring blocks may still be correlated.

The 150 m candidate has zero shared 50 m blocks. Its buffered validation subset covers 161 tiles across 50 corridors. Minimum separation from training is 50.13 m at raw points and 50 m at tile centers. A wider 100 m buffer leaves no validation support on 2850, so this sensitivity check is blocked. Never include sealed rows to recover support.

The candidate spatial split hash is `287058a95065b5257502226d9e83f796e597cf8e0aab2ff46a5d6654595532b6`. Local comparison files are in `outputs/runs/phase1_cpu_audit/experiment/check_{100,150,200}m/`. Use persisted row IDs and the same split hash throughout a fit, validation and paired comparison.

## External generalization

The corrected city search selected (618000, 482000) in EPSG:31287. Its guard domain is disjoint from Westbahnhof, with no shared cell or observation IDs. Both terrain rasters cover it. Of 2,587 carrier-matched observations, 2,583 pass the outdoor and signal filters, including 504 on 2850. All four carriers are represented. The earlier geographic-only count is invalid. Use the isolated external table and remeasure the replay budget for 131 transmitters before protocol freeze.

## Release limits and next decision

No NVIDIA CUDA device was available. The archival replay, real fit-only calibration, physical accuracy metrics and three CUDA-dependent legacy suites remain outstanding on Colab. No outer holdout score was computed. No change to default material or transmitter settings is authorized by this evidence.

The project owner must approve Phase 2 separately. It covers the Sionna RT solver matrix and initial gradient probe. The proposed split requires approval before the protocol freeze.
