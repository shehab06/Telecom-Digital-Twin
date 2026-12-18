# Exclusive File Ownership Matrix (Revision 4 — Strict Single-Agent Ownership)

Rule: Exactly **one ticket and one primary owning agent** owns each path. Coordinator/independent reviews are strictly separate from file ownership. Any cross-ticket interface change requires an approved contract amendment logged in `DECISIONS.md`.

**Phase 1 Package Initializer Rule:** During Phase 1–2, `src/experiments/` operates as a Python 3.11+ PEP 420 implicit namespace package (no agent creates `src/experiments/__init__.py` early) until `W1-08` (Phase 3, Agent 0) lands the official `src/experiments/__init__.py`. Shared pytest configuration/fixtures (if needed) are owned by Agent 0 under `W1-08`.

| Ticket | Phase | Primary Owning Agent | Exclusively Owned Files | Existing Repo Files Touched |
|---|---|---|---|---|
| `W1-01` | 1 | **Agent 2** | `src/experiments/preflight.py`, `tests/experiments/test_preflight.py` | None |
| `W1-02` | 1 | **Agent 2** | `src/experiments/splits.py`, `tests/experiments/test_splits.py` | None |
| `W1-03` | 1 | **Agent 1** | `src/experiments/runs.py`, `tests/experiments/test_runs.py` | `src/simulator.py` |
| `W1-04` | 1 | **Agent 2** | `src/experiments/metrics.py`, `tests/experiments/test_metrics.py` | None |
| `W1-05` | 1 | **Agent 2** | `src/experiments/development.py`, `tests/experiments/test_development.py` | `src/calibrate.py` |
| `W1-06` | 2 | **Agent 3** | `src/experiments/solver_matrix.py`, `src/experiments/phase2.py`, `src/experiments/reports.py`, `src/experiments/phase2_gui.py`, `src/save_results.py`, `tests/experiments/test_solver_matrix.py`, `tests/experiments/test_reports.py` | `src/app.py`, `src/whatif.py`, `web/**`, `run.sh` *(approved via `DEC-013`)* |
| `W1-07` | 2 | **Agent 5** | `src/experiments/gradient_probe.py`, `tests/experiments/test_gradient_probe.py` | None |
| `W1-21` | 3 | **Agent 4** | `src/experiments/input_bounds.py`, `tests/experiments/test_input_bounds.py` | None |
| `W1-22` | 3 | **Agent 4** | `src/experiments/roof_fit.py`, `tests/experiments/test_roof_fit.py` | `src/build_scene.py` |
| `W1-23` | 3 | **Agent 4** | `src/experiments/radio_fit.py`, `tests/experiments/test_radio_fit.py` | None |
| `W1-08` | 3 | **Agent 0** | `src/experiments/protocol.py`, `tests/experiments/test_protocol.py`, `requirements-experiments.txt`, `src/experiments/__init__.py` | None |
| `W2-09` | 4 | **Agent 3** | `src/experiments/screen.py`, `tests/experiments/test_screen.py` | None |
| `W2-24` | 4 | **Agent 4** | `src/experiments/input_refit.py`, `tests/experiments/test_input_refit.py` | None |
| `W2-10` | 4 | **Agent 5** | `src/experiments/materials.py`, `tests/experiments/test_materials.py` | `src/rf_model.py` |
| `W2-11` | 4 | **Agent 5** | `src/experiments/objective.py`, `tests/experiments/test_objective.py` | None |
| `W2-12` | 5 | **Agent 1** | `src/experiments/benchmark.py`, `tests/experiments/test_benchmark.py` | None |
| `W2-13` | 5 | **Agent 6A** | `src/experiments/gd.py`, `tests/experiments/test_gd.py`, `src/experiments/adam.py`, `tests/experiments/test_adam.py` | None |
| `W2-14` | 5 | **Agent 6B** | `src/experiments/lbfgsb.py`, `tests/experiments/test_lbfgsb.py` | None |
| `W2-15` | 5 | **Agent 6C** | `src/experiments/bayesian.py`, `tests/experiments/test_bayesian.py` | None |
| `W2-16` | 5 | **Agent 6D** | `src/experiments/pso.py`, `tests/experiments/test_pso.py` | None |
| `W2-17` | 5 | **Agent 6E** | `src/experiments/hybrid.py`, `tests/experiments/test_hybrid.py` | None |
| `W2-18` | 6 | **Agent 7** | `src/experiments/campaign.py`, `tests/experiments/test_campaign.py` | None |
| `W2-19` | 6 | **Agent 7** | `src/experiments/verification.py`, `tests/experiments/test_verification.py` | None |
| `W2-25` | 6 | **Agent 7** | `src/experiments/input_review.py`, `tests/experiments/test_input_review.py` | None |
| `W2-20` | 7 | **Agent 8** | `src/experiments/release.py`, `tests/experiments/test_release.py` | `INDEX.md`, `graphify-out/` |
| — | All | **Agent 0** | `docs/implementation/**` | None |

## Protected / Read-Only Paths (Never Overwritten)
- `/home/ahmad/Projects/Gp/code/Vienna-full-4G-dataset-main/**` (original raw datasets)
- `config/default.yaml` and `config/test1.yaml` (preserved unmodified)
- `outputs/baseline/` and `outputs/calibrated/` (immutable reference artifacts)
- `src/kpi_engine.py`, `src/validate.py`, `src/prepare_data.py`, `src/area_crop.py`, `src/plots.py`, `src/config.py`, `run.ps1` (preserved unmodified unless an explicit contract amendment is approved)
- `src/app.py`, `src/whatif.py`, `web/**`, `run.sh` (Phase 2 Studio GUI, `--save-results`, POSIX process-group cancellation, and circular `360°` azimuth edits ratified under **`DEC-013`**; preserve baseline/calibrated simulation behavior unchanged)
