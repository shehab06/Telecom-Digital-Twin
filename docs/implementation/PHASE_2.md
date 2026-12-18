# Experiments and reports

Start with the [results summary](../../results/SUMMARY.md). Use **Pipeline & Config → Run Experiment** to select a prepared named run. **Results** lists completed reports, including the four historical studies. Select a table, filter by profile or carrier, and click a column heading to sort. Missing values stay last. The download links provide the full CSV, Markdown, PNG and settings. The overview chart always describes the primary table.

## Run from the repository root

Replace `demo` with your prepared run. Validation needs a saved snapshot and processed scanner table. Other workflows need a complete scene and the GPU runtime. The first GPU workflow fits and freezes the transmitters if needed.

| Task | Command |
|---|---|
| Audit eligible scanner splits on CPU | `python -m src.experiments.phase2 demo validation --side 150` |
| Fit transmitters and inspect bias | `python -m src.experiments.phase2 demo calibration` |
| Screen solver settings and compare finalists | `python -m src.experiments.phase2 demo solver --minutes 60` |
| Compare selected profiles on fit data | `python -m src.experiments.phase2 demo solver --sweep --profiles A B C D` |
| Test scattering sensitivity | `python -m src.experiments.phase2 demo materials` |
| Check derivatives and ground thickness | `python -m src.experiments.phase2 demo materials --gradient` |

Solver and scattering jobs check time limits between profiles. The budget excludes initial fitting. Resume with identical arguments or load the saved settings in the studio. Calibration and gradient checks restart incomplete stages. The standard solver set contains 56 profiles. Use `--full` for 188 including diagnostics. The standalone pilot was folded into screening. Bayesian search is deferred. The [profile list](PHASE_2_PROFILES.csv) remains available.

The separate historical comparison now has one entry point, `python -m src.experiments.compare_splits`. It rescores existing raw baselines for four strategies. Add `--simulate` to build them and `--calibrated` for paired raw and calibrated results. It deliberately uses the [archived diagnostic preset](../../results/archive/phase2_fit_earfcn6250_mae8_88.yaml). Calibration cannot transfer cell-specific settings to the independent region.

## Files and interpretation

- Local reports live in `results/<category>/runs/<source>/<study>/`. Each contains a Markdown report, sorted CSV files, settings and an overview plot. The studio uses the saved settings and CSVs. Generated run folders stay out of Git.
- Working files and resumable traces remain in `outputs/phase2/`. Do not copy archived reports into working caches.
- The [read-only viewer](../../results/SUMMARY.md#open-the-viewer) works without 3D scene data or an existing baseline. Rebuild historical reports with `python -m src.experiments.reports`.
- Both the validation audit and `phase2.prepare()` now filter to the same canonical eligible 2 km scanner rows before splitting, and solver validation scores on deduplicated `10 m` link tiles (`DEC-009`) with `DEC-004` speed tie-breaking on paired validation MAE. Always verify split hash, TX count, ray count, seed, and support before comparing against historical runs.
- The historical `testnew` refit used refraction and raw-row scoring; **keep reference A** until a clean `config/default.yaml` (`refraction: false`) GPU rerun passes all link-tile gates. The outer holdout remains sealed.
