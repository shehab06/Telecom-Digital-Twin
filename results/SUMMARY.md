# Vienna experiment results

**Keep reference A.** The historical solver candidate failed the per-carrier support check on review. These results document earlier work. No new simulation or solver promotion is recorded here.

| Experiment | Main result | Data |
|---|---|---|
| [01 · Validation](01_validation/report.md) | The 150 m partition has 37 validation clusters and retains 161 tiles with a 50 m road buffer. Approval is pending. | [Split counts](01_validation/results.csv) |
| [02 · Calibration](02_calibration/report.md) | The 8.88 dB MAE describes one carrier on training data with 4 dB hypothetical loss. | [Bias sweep](02_calibration/results.csv) · [Cell offsets](02_calibration/offsets.csv) |
| [03 · Solver](03_solver/report.md) | Six validation records compare A and C_111100 over three seeds. C_111100 is rejected for promotion. | [Validation](03_solver/results.csv) · [Training](03_solver/fit.csv) · [Screening](03_solver/screening.csv) · [Carriers](03_solver/per_carrier.csv) |
| [04 · Materials](04_materials/report.md) | Eight scattering settings and a single-transmitter derivative check remain exploratory. | [Scattering](04_materials/results.csv) · [Gradients](04_materials/gradients.csv) · [Ground thickness](04_materials/slab.csv) · [Carriers](04_materials/per_carrier.csv) |

## Reading the tables

- Each row marked **OK** completed execution. Check the decision separately. The displayed historical MAEs summarize valid rows, so read support alongside error.
- Keep fit, reduced-panel screening and inner validation separate. In the carrier table, use the split, TX count, ray count and seed to select comparable rows. Carrier data use the same reference trace for both screening and scattering.
- The historical audit filtered scanner eligibility before partitioning. The solver partitioned before filtering. A shared block size alone does not establish a common test set.
- The outer holdout remains sealed. See the [run guide](../docs/implementation/PHASE_2.md) for the review findings and reproduction commands.

## Open the viewer

From the repository root, run `python -m uvicorn src.experiments.phase2_gui:viewer` and open [the local viewer](http://127.0.0.1:8000/). It reads the saved reports without requiring a baseline or a GPU. The full GUI also has a **Results** tab in Pipeline Studio.

Completed experiments write their own reports under each category’s `runs/` folder. This page covers the checked-in historical reports. The viewer lists local reports first.

[Archive and provenance](archive/README.md)
