# Phase 2 Implementation Report — Sionna RT Calibration & Initial Gradient Probe

**Prepared by:** Agent 0 (Master Orchestrator)  
**Date:** 2026-12-18  
**Tickets in Scope:** `W1-06` (Sionna RT Solver Matrix / Multi-Fidelity / TPE), `W1-07` (Initial Dr.Jit AD vs. FD Gradient Probe)  
**Reviewed Commits:** `a97f174`, `cfefaca`, `0db8360`, `f087892` (Base Phase 1 commit: `b62423b`; note commit `96af216` landed during review on split-comparison scripts and shifted `phase2_gui.py` by `-2` lines)

---

## 1. Delivered Changes Audited

### New Phase 2 Modules & Assets
- `src/experiments/solver_matrix.py` (`70` lines): Enumerates `188` ray-tracing profiles (`4` reference `A–D`, `44` factorial, `8` diagnostic, `132` extended; `56` recommended default), writes per-profile YAMLs and `profiles.csv`.
- `src/experiments/phase2.py` (`432` lines): End-to-end CLI orchestrator for stages `fit`, `pilot`, `sensitivity`, `factorial`, `matrix`, `tpe`, and `gradient`, writing under `outputs/phase2/<source>/<digest>/`.
- `src/experiments/gradient_probe.py` (`166` lines): Subprocess-isolated Dr.Jit automatic differentiation vs. finite-difference derivative check (`specular`, `diffuse`, `diffraction`) and ground-slab thickness sweep (`slab`: `0.48–0.52 m`) on one fit transmitter.
- `src/experiments/phase2_gui.py` (`104` lines at `f087892`) & `web/phase2.js` (`245` lines): FastAPI Pydantic request/report adapter and browser Studio tab for launching, pausing, stopping, resuming, and exporting Phase 2 runs.
- `docs/implementation/PHASE_2.md` (`52` lines), `docs/implementation/PHASE_2_PROFILES.csv` (`189` lines), and `requirements-experiments.txt` (`-r requirements.txt` + `optuna==5.1.0`).
- `config/phase2_fit_earfcn6250_mae8_88.yaml` (`82` lines): Diagnostic reproduction YAML for one EARFCN-6250 `fit`-split row (`feeder_loss_db: 4.0`, `3M` rays, `depth=3`, `refraction=true`).

### Modifications to Existing / Protected Files
- `src/app.py` (`+48/-4`): Top-level import of `src.experiments.phase2_gui`, `/api/phase2` (`GET`/`POST`) and `/api/phase2/pause` (`POST`) endpoints, pause-file handling (`VDT_PHASE2_PAUSE`, exit codes `75`/`76`), and altered `cancel_job()` state transition.
- `web/index.html` (`+54/-4`), `web/app.js` (`+2`), `web/styles.css` (`+18`): Phase 2 Optimization tab inside Pipeline & Config Studio.
- `run.sh` (`+307/-9` in `cfefaca`): Tunnel and runner updates.
- `src/calibrate.py`, `src/experiments/metrics.py`, `src/experiments/splits.py` (`a97f174`): Windows `fsync` writable-handle fix (`open("r+b")`).
- `outputs/phase2/testnew/41523926ca1979ae/**` (`450` tracked files in `f087892`, overriding `.gitignore:9`): Committed local GPU run summaries, CSVs, JSONs, and `422` trace metadata files (without gitignored `.parquet`/`.npy` payloads).

---

## 2. Graphify Structural & Impact Audit (`graphify-code` MCP)

- **Graph freshness:** Built at `f087892` (`6,409` nodes, `8,812` edges, `728` communities; `97%` EXTRACTED, `3%` INFERRED, `0%` AMBIGUOUS).
- **Circular imports:** `import_cycles` confirmed **`0` circular import dependencies**.
- **Test coverage gap (structural proof):** `affected` queries on `src/experiments/phase2.py`, `src/experiments/solver_matrix.py`, `src/experiments/gradient_probe.py`, and `src/experiments/phase2_gui.py` return **zero test files** — confirming `0%` automated test coverage for all Phase 2 modules (`tests/experiments/test_solver_matrix.py` and `tests/experiments/test_gradient_probe.py` are absent).
- **Isolation & provenance coupling:**
  - `src/app.py:56` introduces a direct top-level import from core GUI (`create_app`, God Node #4 with `43` edges) into `src/experiments/phase2_gui.py`, weakening the opt-in boundary in `ARCHITECTURE.md:5-8`.
  - `src/experiments/phase2.py` and `src/experiments/gradient_probe.py` have **zero edges** to `TrialContext`, `create_trial`, `compute_cache_identity`, or `compute_code_digest` in `src/experiments/runs.py`, bypassing `W1-03` Manifest v1 provenance.

---

## 3. Dual-Axis Verification Summary

### Track 1 — Local CPU Verification (Executed 2026-12-18)
- **Existing CPU suites:** `.venv/bin/python -m pytest tests/experiments tests/test_runs_and_area.py -q` -> **`88 passed` in `10.33 s`** at `f087892` (`92 passed` after `96af216` added `test_compare_splits.py`).
- **Phase 2 CPU suites:** **MISSING (`0` tests)** — neither `tests/experiments/test_solver_matrix.py` nor `tests/experiments/test_gradient_probe.py` exists.
- **CPU-only lazy imports:** Confirmed clean when blocking `mitsuba`, `sionna`, `drjit`, and `optuna`.
- **Static & cross-file consistency:** `188/188` exact parity between `solver_matrix.factorial_profiles()` and `PHASE_2_PROFILES.csv`; `config/default.yaml` and `config/test1.yaml` unchanged; `70/70` trace folders and saved CSV/JSON metrics in `outputs/phase2/testnew/41523926ca1979ae/` reconcile to `< 1e-9`; `10,334` sealed `outer_holdout` rows verified bit-identical and excluded from `fit`/`val`.

### Track 2 — Saved Local-GPU Evidence (`outputs/phase2/testnew/41523926ca1979ae/`, GTX 1650 Ti)
- **Executed previously on external GTX 1650 Ti (not re-executed locally due to `BLK-001`):**
  - Fit-only 237-TX refit under `testnew` snapshot (`3M rays, max_depth=3, refraction=true`, `150 m` inner split on unfiltered 4 km scanner table -> split hash `e2de3ab6...`).
  - `pilot` (`5797999aa568`, 2 OK rows, 8 TX, `500k` rays).
  - `sensitivity` (`c1cc44cffbf1`, 8 OK rows, 8 TX, `500k` rays, building/ground scattering).
  - `matrix` (`958523be554d`, 65 OK rows, `rank.json`, `repeat_noise.json`, `paired_C_111100_{42,101,202}.json`, `provisional_profile.yaml` -> `C_111100`). **Scientifically invalidated by `B1`, `B2`, `D1`, `D2`.**
  - `gradient` (`gradient_report.json`, 1 TX `cell 306709`, EARFCN `1871`, `801` raw fit obs, `100k` rays, `max_depth=3`, `refraction=false`): `specular` `4/6` full verified, `diffuse` `2/6` full verified, `diffraction` `0/6` full verified (`2/6` interior verified), `slab` (`0.48–0.52 m`) confirmed Fabry-Pérot ripple (`0.086` full-loss / `~0.59 dB` interior swing).
- **Not yet executed on GPU:** Clean `config/default.yaml` (`refraction=false`) fit-only refit, matched-ray inner validation (`C`, `C_111110`), `factorial` sweep (`56`/`188`), Optuna `tpe` search, multi-TX / multi-band (`801`/`2630 MHz`) + `refraction=true` + interior-`S_ground` gradient probes, and CUDA legacy suites (`test_physics.py`, `test_whatif.py`, `test_app.py`) against updated `src/app.py`.
