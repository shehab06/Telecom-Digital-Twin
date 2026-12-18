# Phase 2 Independent Testing & Validation Review

Reviewer C (Testing & Validation) · 2026-12-18 · Git HEAD `f087892` · Verdict: **NEEDS_CORRECTION**

I independently executed `.venv/bin/python -m pytest tests/experiments tests/test_runs_and_area.py -q` (88 passed in 10.33 s — Phase 1 + legacy CPU suites only), audited every mandatory requirement for `W1-06` and `W1-07` in `docs/implementation/VALIDATION_MATRIX.md`, ran adversarial CPU probes in isolated temporary directories against `src/experiments/solver_matrix.py`, `src/experiments/phase2.py`, `src/experiments/gradient_probe.py`, and `src/experiments/phase2_gui.py`, and verified cross-file consistency across `outputs/phase2/testnew/41523926ca1979ae/`, `docs/implementation/PHASE_2_PROFILES.csv`, and `config/phase2_fit_earfcn6250_mae8_88.yaml`. Line numbers refer to git HEAD `f087892`.

Phase 2 cannot pass the CPU/fixture validation gate: both mandatory Phase 2 test suites are absent, `W1-07`'s analytic-quadratic FD pre-check is unimplemented, and adversarial probes exposed reproducible classification, crash, resume-hashing, and environment-isolation defects.

---

## Severity-Ranked Findings

### `C1` · Critical · `W1-06`, `W1-07` · Mandatory Phase 2 automated test suites are completely missing (0% test coverage of Phase 2)

- **Evidence:** `docs/implementation/VALIDATION_MATRIX.md:12-13` mandates `tests/experiments/test_solver_matrix.py` (`W1-06`) and `tests/experiments/test_gradient_probe.py` (`W1-07`). Neither file exists; `tests/experiments/` contains only the 5 Phase 1 modules (`test_preflight.py`, `test_splits.py`, `test_runs.py`, `test_metrics.py`, `test_development.py`), and `tests/test_app.py` has zero tests for `/api/phase2`, `/api/phase2/pause`, `phase2_gui.py`, or `web/phase2.js`. In addition, `W1-07`'s required **"Validate central FD on analytic quadratic first"** check is absent from both `src/experiments/gradient_probe.py` and the test tree.
- **Required regression tests:** Implement `@pytest.mark.fixture_only` CPU suites `tests/experiments/test_solver_matrix.py` (covering `solver_matrix.py`, `phase2.py`, and `phase2_gui.py`) and `tests/experiments/test_gradient_probe.py` (covering `gradient_probe.py`, including an analytic quadratic FD accuracy check and a `pg == 0` double-safe `dr.log` gradient audit). Ensure both pass under bare `requirements.txt` (via `pytest.importorskip("optuna")` + explicit missing-backend test) and with `requirements-experiments.txt` installed.

### `C2` · High · `W1-07` · `gradient_probe.classify()` misclassifies discontinuous/flat FD with missing or non-finite AD, accepts negative noise floors, and crashes on serialized `None` FD values

- **Location:** `src/experiments/gradient_probe.py:17-28`, `123-126`, `130-134`.
- **Evidence (reproduced via CPU probe):**
  - `classify(None, [1.0, 100.0], 1e-4)` and `classify(float("nan"), [1.0, 100.0], 1e-4)` both return `'numerical_only'` instead of `'discontinuous'` / `'unavailable'`, because line 22 (`if ad is None or not math.isfinite(ad): return "numerical_only"`) executes before the FD step-agreement check at line 26. Downstream optimizers relying on `'numerical_only'` would treat a 100× discontinuous FD slope as trustworthy.
  - `classify(float("nan"), [0.0, 0.0], 1e-4)` and `classify(float("inf"), [0.0, 0.0], 1e-4)` return `'numerical_only'` instead of flagging non-finite AD (`'unavailable'`).
  - `classify(0.0, [0.0, 0.0], -1.0)` returns `'verified'` because negative `floor` is not rejected (`floor < 0`).
  - `classify(1.0, [1.0, None], 1e-4)` raises `TypeError: must be real number, not NoneType` even though line 133 serializes non-finite FD entries to `None` in `gradient_report.json`. Empty `estimates=[]` raises `ValueError` and 1-element `estimates=[1.0]` raises `IndexError`.
  - In `worker()` lines 123–126, boundary one-sided FD only checks `if base[i] == 0:`. Any small positive parameter `0 < base[i] < scale[i] * max(STEPS)` (e.g. `S = 0.002`, `h = 0.01`) steps to illegal `S = -0.008 < 0`; similarly `base[i] == 1.0` steps to `1.01 > 1.0`.
- **Required regression tests:** In `test_gradient_probe.py`, test `classify()` across `ad in {None, NaN, Inf, finite}`, `estimates` containing `None`/`NaN`/`Inf`/empty/length-1/discontinuous/flat/consistent pairs, `floor in {-1.0, 0.0, 1e-4, NaN, Inf}`, and boundary FD stepping for `S = 0.0`, `S = 0.002`, and `S = 1.0`.

### `C3` · High · `W1-06`, `W1-07` · `VDT_CONFIG` in parent environment silently overrides the named run's `config_snapshot.yaml`

- **Location:** `src/experiments/phase2.py:23`, `src/experiments/gradient_probe.py:42`, `152-153` (calling `src/config.py:105-113`).
- **Evidence (reproduced via CPU probe):** Setting `VDT_CONFIG=/tmp/.../poison.yaml` (`feeder_loss_db: 99.0`) and calling `load_config(run_name="testnew")` — the exact call used by `phase2.prepare()` and `gradient_probe.worker()` — loaded `poison.yaml` with `feeder_loss_db=99.0` instead of `outputs/runs/testnew/config_snapshot.yaml`, because `load_config()` checks `os.environ["VDT_CONFIG"]` before the named run snapshot whenever `config_path is None`. Furthermore, `gradient_probe.probe()` spawns the worker subprocess inheriting `os.environ` without scrubbing `VDT_CONFIG` / `VDT_RUN_NAME`.
- **Required regression tests:** Poisoned-env tests in `test_solver_matrix.py` and `test_gradient_probe.py` verifying `prepare()` and `worker()` explicitly pass `config_path=outputs/runs/<source>/config_snapshot.yaml` (and `probe()` scrubs `VDT_CONFIG`/`VDT_RUN_NAME` in child env) so parent env overrides cannot alter the experiment snapshot or digest.

### `C4` · High · `W1-06` · `phase2.validate()` crashes instead of retaining default `A` when a challenger drops common support `< 2`, and `diagnostics()` silently drops zero-valid carriers from mean metrics

- **Location:** `src/experiments/phase2.py:117-128` (`diagnostics`), `143-150` (`measure`), `186-201` (`compare`), `204-230` (`validate`).
- **Evidence (reproduced via CPU probe):**
  - Calling `validate()` with a challenger that loses valid predictions on one carrier (EARFCN 2850) raised an uncaught `ValueError: Insufficient common support` inside `compare(ref, pred)` at line 221. Execution aborted and `provisional_profile.yaml` was never written, violating `W1-06` (*"retain default if no validated advantage"*).
  - `compare(empty, empty)` returns scalar `np.float64(nan)`, crashing tuple unpacking (`centered, corr = compare(...)`) with `TypeError`.
  - `diagnostics(empty)` crashes with `KeyError: "None of ['earfcn'] are in the columns"`.
  - When one of 4 carriers has 0 valid rows (`support=0.0`, `mae=NaN`, `r=NaN`), `measure()` line 150 executes `bands.drop(columns="n").mean()` with pandas' default `skipna=True`, silently averaging `mae`/`rmse`/`bias`/`r`/`centered_mae` over only the 3 non-empty carriers (`mae=2.0, r=1.0`) alongside 4-carrier `support=75.0%`.
  - `diagnostics()` line 123 invokes `compute_smooth_monotonic_loss(...)` with the hardcoded default `floor_dbm=-135.0` instead of `cfg["validation"]["min_simulated_rsrp_dbm"]`.
- **Required regression tests:** In `test_solver_matrix.py`, verify `validate()` catches insufficient common support (and failed challenger traces) and writes `provisional_profile.yaml` retaining `"A"` with `validated_advantage: false`; test all rejection gates (`support_guard`, `ci_high_db >= 0`, `paired_mae_diff_db > -0.5`, `centered > 0`, `corr < 0`); test `diagnostics()` and `compare()` on empty frames, 0-valid carriers, constant predictions (`corr=NaN`), and custom `min_simulated_rsrp_dbm`.

### `C5` · Medium · `W1-06` · `phase2.search()` hashes `--minutes` into study ID (breaking CLI/GUI resume), swallows `ZeroDivisionError` on zero-second timings, and duplicates numeric-only trace IDs on resume

- **Location:** `src/experiments/phase2.py:239-240`, `246`, `260-262`, `356-366`, `403`; `src/experiments/phase2_gui.py:38-41`.
- **Evidence (reproduced via CPU probe):**
  1. **Study hash split:** `dest = out / runs.sha256_json(options)[:12]` hashes `minutes` (and stage-irrelevant flags such as `--full` on `tpe`). Because `main()` defines `--minutes` with `type=float, default=0`, omitting `--minutes` hashes `int(0)` whereas `--minutes 0` (always emitted by `phase2_gui.py`) hashes `float(0.0)`. On the real saved study `outputs/phase2/testnew/41523926ca1979ae/c1cc44cffbf1/settings.json` (`"minutes": 0`), passing `--minutes 0` hashes to `3bdc2320da27` instead of `c1cc44cffbf1`. Likewise, resuming a paused `--minutes 60` study with `--minutes 120` creates a different directory (`205662a0dd15` vs `d9fac0819e74`), stranding the previous `solver_matrix.csv` and `rank.json`.
  2. **Swallowed `ZeroDivisionError`:** With `ref["seconds"] == 0.0`, line 358 (`args.cost * item["seconds"] / ref["seconds"]`) raises `ZeroDivisionError` inside `try:`, which line 363 catches and converts into `TrialState.FAIL` for every trial, terminating with misleading `RuntimeError: No eligible profile completed`.
  3. **Numeric-only trace ID duplication on resume:** Loading `solver_matrix.csv` via `pd.read_csv(ledger_path)` without `dtype={"trace": str}` parses an all-digit 20-char hex trace hash (`"00001234567890123456"`) as numeric, breaking `row.get("trace") == item["trace"]` at line 260 and duplicating rows on resume (probe: 2 expected -> 4 rows written).
- **Required regression tests:** In `test_solver_matrix.py`, assert that changing `--minutes` (or omitting vs. `--minutes 0`) reuses the same study directory `dest`, that `ref["seconds"] == 0.0` does not raise or fail trials, and that resuming a ledger containing an all-digit hex `trace` ID produces zero duplicate rows.

### `C6` · Medium · `W1-06` · `phase2_gui.reports()` raises uncaught exceptions (HTTP 500) on missing/malformed study files and lets one corrupt study poison the listing

- **Location:** `src/experiments/phase2_gui.py:59-66`, `94-100`; `src/app.py:1304-1309`.
- **Evidence (reproduced via CPU probe):** `GET /api/phase2` in `src/app.py:1308` catches only `ValueError`. Probing `phase2_gui.reports()` against edge-case directories produced:
  - Missing `config_snapshot.yaml` alongside `provisional_profile.yaml` -> `FileNotFoundError` (HTTP 500).
  - `settings.json` missing `"stage"` (`{}`) -> `KeyError: 'stage'` (HTTP 500).
  - Empty `provisional_profile.yaml` -> `TypeError: 'NoneType' object is not subscriptable` (HTTP 500).
  - Single truncated/corrupt `settings.json` -> `JSONDecodeError`, aborting listing of all other healthy studies under the same `source`.
  - `Phase2Request(source="testnew", stage="tpe", full=True)` is accepted and forwards `--full` to `tpe` even though `web/phase2.js` hides `full` for `tpe` and `tpe` filters out extended profiles.
- **Required regression tests:** Add CPU tests for `Phase2Request` and `reports()` covering missing `config_snapshot.yaml`, corrupt/incomplete `settings.json`, empty `provisional_profile.yaml`, path traversal in `source` (`../etc`, `a/b`, `default`, `""`) and `study`, invalid `profiles`, `NaN`/`Inf` floats, and rejecting `full=True` on non-`factorial`/`matrix` stages.

### `C7` · Medium · `W1-06` · `phase2.main()` CLI validation accepts `NaN`/`Inf` for `--cost` and `--minutes` and non-positive `--side`

- **Location:** `src/experiments/phase2.py:397-412`.
- **Evidence (reproduced via CPU probe):** `phase2.main()` bypassed argument validation and reached `prepare()` for `--cost nan`, `--cost inf`, `--minutes nan`, `--minutes inf`, `--side 0`, and `--side -150`. Because `nan < 0` is `False`, `--minutes nan` passes validation and causes `time.monotonic() - started >= nan` to stay `False`, silently disabling the time budget. (By contrast, `--rho nan/inf/0/1.5`, `--panel 0`, `--profiles` with non-`factorial`, and missing `optuna` cleanly exited with code 2.)
- **Required regression tests:** CLI validation tests in `test_solver_matrix.py` asserting `SystemExit(2)` for non-finite/negative `--cost` and `--minutes`, `--side <= 0`, out-of-range `--rho`, `--profiles` outside `factorial`, missing `optuna`, and exit codes `75` (`BudgetExpired`) and `76` (`VDT_PHASE2_PAUSE`).

### `C8` · Low · Documentation & Artifact Hygiene · Phase 2 docs lag saved matrix validation outputs, and `solver_matrix.main()` leaves stale YAMLs on downgrade

- **Location:** `docs/implementation/PHASE_2.md:52`, `docs/implementation/PROGRESS.md:12`, `src/experiments/solver_matrix.py:57-65`, `outputs/phase2/testnew/41523926ca1979ae/`.
- **Evidence:**
  - `PHASE_2.md:52` and `PROGRESS.md:12` still report *"The full factorial, rank study, TPE search and paired validation are pending"*, whereas `outputs/phase2/testnew/41523926ca1979ae/958523be554d/` contains a completed `matrix` study with `rank.json`, `repeat_noise.json`, `paired_C_111100_{42,101,202}.json`, and `provisional_profile.yaml` (`profile: C_111100`, `validated_advantage: true`). Note also that `41523926ca1979ae` fit `frozen_cells.parquet` under `testnew`'s RT config (`3M rays, depth 3, refraction=True`) while comparing against reference `A` (`2M, depth 5, refraction=False`), and no `tpe` (`tpe_trials.csv`) or standalone `factorial` run is saved yet.
  - Binary files (`split.parquet`, `frozen_cells.parquet`, `probe_fit.parquet`, `traces/*/pg_*.npy`) are excluded by `.gitignore`; running `phase2.prepare()` against the checked-in `fit.json` without `frozen_cells.parquet` will raise `FileNotFoundError` at `phase2.py:43`.
  - Running `solver_matrix --full --out <dir>` (188 YAMLs, or 564 with 3 seeds) followed by `solver_matrix --out <dir>` (56 YAMLs) leaves stale `.yaml` files on disk not listed in `profiles.csv` (probe: 508 stale YAMLs left behind).
- **Required regression tests:** Test `solver_matrix.main()` refreshes/prunes stale `rt_*.yaml` files (or documents append-only semantics) and keep `PHASE_2.md` / `PROGRESS.md` synchronized with committed study artifacts.

---

## `VALIDATION_MATRIX.md` Compliance Audit (`W1-06` & `W1-07`)

| Ticket | Mandatory Requirement | Code Status | Automated Test Status |
|---|---|---|---|
| `W1-06` | Factorial design `A=(2M,5), B=(2M,3), C=(3M,5), D=(3M,3)`; `default.yaml` & `test1.yaml` unmodified | Implemented (`solver_matrix.py`) | **Missing** (`test_solver_matrix.py` absent) |
| `W1-06` | Multi-fidelity `250k`/`500k`/`1M` staged promotion + Spearman failure-guard vs. full fidelity | Implemented (`phase2.py:295-326`; probe verified reversed & constant ranks fall back to native) | **Missing** |
| `W1-06` | Lazy Optuna TPE on `S1.fit` with CRN `rt_seed`, discrete dedup, illegal-flag exclusion, deterministic replay | Implemented (`phase2.py:329-370`; probe verified deterministic replay, `PRUNED` dedup, `FAIL` tracking) | **Missing** |
| `W1-06` | Accuracy-vs-runtime scalarization & missing-backend guard (`pytest.importorskip("optuna")`) | Partial (`C5`: `ZeroDivisionError` on `ref["seconds"]==0`; missing-backend guard present in `main()`) | **Missing** |
| `W1-06` | De-biased MAE / $R$ / support guards; retain default if no validated advantage | Partial (`C4`: crashes if `compare()` hits `< 2` common rows instead of retaining `A`) | **Missing** |
| `W1-06` | Failed profiles visible in `solver_matrix.csv`; per-carrier `repeat_noise.json` | Implemented (`phase2.py:207-209, 265-270`) | **Missing** |
| `W1-07` | Validate central FD on analytic quadratic first | **Missing** | **Missing** (`test_gradient_probe.py` absent) |
| `W1-07` | Two-stage AD check (frozen-mask interior + full smooth objective) & zero NumPy detachment | Implemented (`gradient_probe.py:67-101`) | **Missing** |
| `W1-07` | Boundary one-sided FD at `S_ground=0.0` (no `NaN`, no illegal `S<0`) | Partial (`C2`: guards exact `base==0` only, not `0 < base < h` or `base==1`) | **Missing** |
| `W1-07` | `pg==0` double-safe `dr.log` NaN audit | Implemented (`gradient_probe.py:82`: `dr.log(dr.select(valid, pg, 1.))`) | **Missing** |
| `W1-07` | Noise-floor-guarded 5% error at steps `0.01` & `0.005`; distinct labels (`flat`, `discontinuous`, `unavailable`, `numerical_only`) | Defective (`C2`: `ad=None/NaN` masks discontinuous/flat FD as `numerical_only`; negative `floor` & `None` FD bugs) | **Missing** |

---

## Independent Verification Evidence (Passing Checks)

- **Existing CPU suites:** `.venv/bin/python -m pytest tests/experiments tests/test_runs_and_area.py -q` passed **88/88 tests in 10.33 s**. Blocking `mitsuba`, `sionna`, and `drjit` in `sys.modules` confirmed all 4 Phase 2 modules (`solver_matrix`, `gradient_probe`, `phase2`, `phase2_gui`) are pure CPU-importable.
- **`solver_matrix.py` & `PHASE_2_PROFILES.csv`:** Exact **188/188** row parity (4 reference, 44 factorial, 8 diagnostic, 132 extended; 0 illegal `edge_diffraction` without `diffraction`, 0 all-off profiles). CLI cleanly rejected negative and duplicate `--seeds` (exit 2) and left `config/default.yaml` and `config/test1.yaml` byte-identical.
- **Saved artifact consistency (`outputs/phase2/testnew/41523926ca1979ae/`):**
  - Study hashes `5797999aa568` (`pilot`, 2 OK rows), `c1cc44cffbf1` (`sensitivity`, 8 OK rows), and `958523be554d` (`matrix`, 65 OK rows) each match `sha256_json(settings.json)[:12]`.
  - All 70 directories in `traces/` are referenced across the 3 studies with 0 orphans, 0 config-snapshot mismatches vs. `solver_matrix.csv`, and 0 metric discrepancies `> 1e-9` vs. `traces/*/{fit,val}.csv` and `pg_*.json`.
  - Recomputed `rank.json` (`250k: 0.809524`, `500k: 0.833333`, `1M: 1.0`), `repeat_noise.json`, and `paired_C_111100_{42,101,202}.json` per-carrier stats agree to `< 1e-9` (`mean paired_mae_diff_db = -1.0269, -1.0108, -0.7548 dB`; `ci_high_db = -0.4283, -0.5790, -0.3223 dB`; `support_guard.passed = True` on all 3 seeds).
  - `gradient_report.json` exactly equals `specular.json`, `diffuse.json`, `diffraction.json`, and `slab.json` with 0 `classify()` mismatches across all 36 rows.
  - `bias_fit.csv` fixed-support counts (`1700: 3296, 1871: 3685, 2850: 356, 6250: 4285`) sum identically in `error_by_{distance_m,signal_dbm,sector_id}.csv`; `offsets.csv` matches `calibration_work/calibration_offsets.csv` with all 237 cells within mentor bounds (`±2 m, ±25°, ±2 dB, ±2°`); `config/phase2_fit_earfcn6250_mae8_88.yaml` matches `bias_fit.csv` (`earfcn=6250, extra_loss_db=4`, MAE `8.880991 dB`, bias `-1.070828 dB`) and `fit.json` split/cells SHA-256 hashes.
  - `phase2_gui.reports("testnew", ...)` cleanly loads all 5 saved studies on the committed output tree, and `Phase2Request` / `reports()` reject path traversal (`../etc`, `a/b`, `default`, `""`), invalid stages/profiles, and `NaN`/`Inf` floats.
- **CPU probe verification of `phase2.py` control flow:** Verified `BudgetExpired` -> exit `75`, `VDT_PHASE2_PAUSE` -> exit `76` (with zero spurious `FAILED` rows), reversed/constant Spearman rank fallback to native fidelity, and deterministic Optuna TPE replay with `PRUNED` duplicates and `FAIL` rows logged in `solver_matrix.csv`.
