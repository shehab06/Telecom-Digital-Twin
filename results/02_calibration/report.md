# Calibration · testnew

The 8.88 dB figure applies only to EARFCN 6250 with 4 dB extra loss on fit rows.

Fit rows only. Extra loss is hypothetical. MAE uses the fixed valid rows before the extra loss.

| EARFCN | Extra loss (dB) | MAE (dB) | Bias (dB) |
|---|---|---|---|
| 1700 | 0 | 10.52 | 4.05 |
| 1700 | 1 | 10.25 | 3.05 |
| 1700 | 2 | 10.04 | 2.05 |
| 1700 | 3 | 9.88 | 1.05 |
| 1700 | 4 | 9.80 | 0.05 |
| 1871 | 0 | 10.00 | 3.30 |
| 1871 | 1 | 9.77 | 2.30 |
| 1871 | 2 | 9.59 | 1.30 |
| 1871 | 3 | 9.49 | 0.30 |
| 1871 | 4 | 9.46 | -0.70 |
| 2850 | 0 | 10.32 | 4.47 |
| 2850 | 1 | 10.07 | 3.47 |
| 2850 | 2 | 9.87 | 2.47 |
| 2850 | 3 | 9.73 | 1.47 |
| 2850 | 4 | 9.64 | 0.47 |
| 6250 | 0 | 9.37 | 2.93 |
| 6250 | 1 | 9.15 | 1.93 |
| 6250 | 2 | 8.98 | 0.93 |
| 6250 | 3 | 8.89 | -0.07 |
| 6250 | 4 | 8.88 | -1.07 |

## Tables

| Download | Rows |
|---|---:|
| [Results](results.csv) | 20 |
| [Offsets](offsets.csv) | 237 |

![Overview](plots/overview.png)

[Source configuration](configs/source.yaml) · [Study settings](configs/settings.json)
