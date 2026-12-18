# Solver · testnew · Validation

**Reference A retained. C_111100 failed review.** The refit used refraction and the original support check used the wrong unit. The table shows historical raw-row scores. The pilot repeats two screening rows and is counted once.

Exploratory only. Compare matching splits, panels, ray budgets and seeds. MAE uses valid rows and can improve when support falls. No solver is approved here.

| Profile | Seed | Rays | Depth | MAE (dB) | RMSE (dB) | Bias (dB) | Support (%) | Seconds | Execution | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 42 | 2000000 | 5 | 12.23 | 14.89 | 2.29 | 73.22 | 106.05 | OK | Reference |
| C_111100 | 42 | 3000000 | 5 | 11.11 | 13.61 | 3.85 | 73.80 | 91.14 | OK | Rejected |
| A | 101 | 2000000 | 5 | 12.34 | 15.06 | 2.24 | 73.23 | 106.81 | OK | Reference |
| C_111100 | 101 | 3000000 | 5 | 11.14 | 13.66 | 3.22 | 76.09 | 90.36 | OK | Rejected |
| A | 202 | 2000000 | 5 | 11.90 | 14.61 | 2.35 | 72.94 | 105.94 | OK | Reference |
| C_111100 | 202 | 3000000 | 5 | 11.15 | 13.60 | 3.51 | 75.84 | 90.03 | OK | Rejected |

## Tables

| Download | Rows |
|---|---:|
| [Results](results.csv) | 6 |
| [Fit](fit.csv) | 15 |
| [Screening](screening.csv) | 44 |
| [Per Carrier](per_carrier.csv) | 260 |

![Overview](plots/overview.png)

[Source configuration](configs/source.yaml) · [Study settings](configs/settings.json)
