# Phase 2 solver experiments

## Pipeline & Config Studio

Start `.\run.ps1 -gui`, open **Pipeline & Config → Phase 2 Optimization**, and select a prepared named run. Use **Pilot** for the short comparison. The runner reads the saved snapshot, so save and prepare a separate named run first if you want different scene inputs.

Choose **Factorial sweep** for all 56 recommended profiles, the full 188, or a custom selection. Hover over a profile for its enabled propagation flags. Pause takes effect before the next profile. Stop interrupts the job. Resume reuses completed carrier traces and can repeat the interrupted work. After restarting the server, select a saved solver study and load its settings to continue. Fit and gradient jobs restart their incomplete stages.

Select a saved result to review it. Click a column heading to sort. A completed matrix or Bayesian search can load its selected solver into the YAML editor. Review the suggested name and click **Save YAML** to keep a copy.

Run from the repository root with a prepared named run (scene, processed cells and scanner data). Install the optional search dependency with `.venv\Scripts\python.exe -m pip install -r requirements-experiments.txt`. The experiment uses isolated folders under `outputs/phase2/<source>/<input digest>/`. Use one GPU job at a time.

```powershell
$python = ".venv\Scripts\python.exe"
& $python -m src.experiments.phase2 testnew fit
& $python -m src.experiments.phase2 testnew pilot
& $python -m src.experiments.phase2 testnew sensitivity
& $python -m src.experiments.phase2 testnew gradient
& $python -m src.experiments.phase2 testnew matrix --minutes 60
& $python -m src.experiments.phase2 testnew tpe --trials 12 --minutes 60
```

Each stage prepares the same frozen transmitters if needed. The first fit uses the source snapshot, raw inventory and fit observations only. It uses 150 m inner groups by default (`--side 200` restores the Phase 1 default), seed 42 and the original 50 m outer split. Use the local split hash for all comparisons. The saved GUI calibration is unsuitable as a substitute. Fit diagnostics include offsets of 0–4 dB applied on fixed support, retained counts, and residuals by sector, signal and distance. Offsets are hypothetical link budget changes.

## Solver choices

- `pilot` compares depths 5 and 3 at 500k rays using the two most observed fit transmitters per carrier. Change the per-carrier count with `--panel`. The panel favors well-observed cells.
- `sensitivity` uses the depth 5 pilot and changes one scattering coefficient at a time. The proposed levels assume the original building and ground values of 0.4 and 0.
- `factorial` executes the [56 profiles](MASTER_PLAN.md#phase-2-solver-profiles) at native ray counts with all transmitters. Add `--full` for 188. This stage produces fit measurements only. Disabled LOS or specular reflection is diagnostic.
- `matrix` and `tpe` use eight full-size anchors covering both depths and changes to diffraction, diffuse reflection and refraction at 2M rays. They also run C and D at 3M. Compare profile rankings at 250k, 500k and 1M to the eight 2M anchors. Use the cheapest proxy reaching Spearman ρ ≥ 0.8 (`--rho`, provisional). Incomplete or constant rankings cannot pass. Otherwise use native fidelity. At fixed proxy ray counts A/C and B/D coincide. Recheck both native counts for finalists.
- Matrix screens all distinct settings. TPE uses seeded Optuna over legal combinations, pruning duplicates and collecting failed trials. Both shortlist by equal-carrier smooth loss plus 0.1 times runtime relative to the reference (`--cost`). Time includes process startup. Compare at most three shortlisted designs plus A–D at native fidelity, preferring faster profiles within 0.2 loss units. TPE can finish below its trial cap when proposals repeat.
- Final comparison uses the original A and one fit-selected challenger on inner validation, with seeds 42, 101 and 202. Retain A unless all seeds show at least 0.5 dB paired MAE improvement, negative upper 95% bootstrap bound, adequate per-carrier support, and no degradation in average centered MAE or correlation. If A wins on fit, only reference repeat noise is needed. The outer holdout is excluded.

The study directory contains settings, solver_matrix.csv, and, after the corresponding stages finish, rank.json, tpe_trials.csv, repeat_noise.json, paired reports and provisional_profile.yaml. Trace directories hold configuration snapshots, cached gains, timing, retry counts, sampled device-wide peak VRAM when available, and per-carrier scores. Study time caps apply between profiles after fitting. Repeat the command to resume. Cached timings are reused. Use fresh output directories after runtime or hardware changes. A time cap is per invocation and a full profile may overrun it.

## Initial local GPU evidence

The GTX 1650 Ti completed a fresh 237-cell refit using testnew (refraction on). The split hash is `e2de3ab6c2a5a9f2d5e92f1a53160814451c696e01a90979450079411bf8fdf2`. These measurements come from this local dataset and split, distinct from the archived Phase 1 audit.

| Eight-transmitter fit panel | Mean carrier support | Mean valid MAE | Smooth loss including misses |
|---|---:|---:|---:|
| Depth 5, 500k | 37.50% | 11.97 dB | 28.89 |
| Depth 3, 500k | 30.45% | 11.06 dB | 31.13 |
| Depth 5, building scattering 0.8 | 41.04% | 12.29 dB | 27.93 |

The small panel has low support. The change in valid rows makes direct MAE rankings unreliable. No promotion follows from these fit results.

The gradient probe used 801 fit observations from cell 306709 on EARFCN 1871, 100k rays, depth 3, seed 42. It differentiates through the extended scene, then compares each derivative to finite differences at 0.01 and 0.005 on a frozen interior mask and on all eligible observations. Permittivity and conductivity steps are relative to their initial values. Scattering steps are absolute, with forward differences at zero. The tolerance is 5% relative to the larger of the finite difference magnitude and a same-seed repeat noise floor. The specular slab sweep covers 0.48–0.52 m.

Four of six full-loss derivatives agreed in specular mode. None agreed with diffraction enabled. Step disagreement is a warning about numerical stability, not proof of a physical discontinuity. Use the local gradient_report.json to inspect individual results. Repeat over additional transmitters and frequencies before allowing gradient-based calibration.

The full factorial, rank study, TPE search and paired validation are pending. The initial pilot does not establish a new default.
