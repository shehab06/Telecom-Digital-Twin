# Validation · Phase 1 audit

The 150 m split has 37 validation clusters. With a 50 m road buffer, 161 validation tiles remain. The independent region has 2,583 eligible observations. No new split was approved.

Counts describe data availability. A blocked or underpowered partition needs review before use.

| Strategy | Block (m) | Buffer (m) | Val Rows | Validation tiles | Adequacy | Status |
|---|---|---|---|---|---|---|
| spatial_block | 100 | 0.00 | 4243 | 811 | — | OK |
| road_segment | 100 | 50.00 | 438 | 103 | UNDERPOWERED | OK |
| road_segment | 100 | 100.00 | 53 | 15 | UNDERPOWERED | OK |
| spatial_block | 150 | 0.00 | 4941 | 905 | — | OK |
| road_segment | 150 | 50.00 | 690 | 161 | ADEQUATE | OK |
| road_segment | 150 | 100.00 | 6 | 4 | UNDERPOWERED | BLOCKED |
| spatial_block | 200 | 0.00 | 5953 | 976 | LOW CLUSTERS | OK |
| road_segment | 200 | 50.00 | 1220 | 261 | ADEQUATE | OK |
| road_segment | 200 | 100.00 | 363 | 77 | UNDERPOWERED | OK |

## Tables

| Download | Rows |
|---|---:|
| [Results](results.csv) | 9 |

![Overview](plots/overview.png)

[Source configuration](configs/source.yaml) · [Study settings](configs/settings.json)
