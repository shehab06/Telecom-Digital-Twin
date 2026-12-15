# Independent Phase 0 Research & Optimization Review (Reviewer D)

## Verdict: `NEEDS_REVISION`

The Phase 0 plan establishes strong software-engineering and anti-leakage foundations (sealed 30% outer holdout, fit-only baseline refit with label-poisoning tests, strict physical bounds, and explicit separation of synthetic fixtures from GPU RF runs). However, it currently contains **one critical mathematical defect in the training objective (`DEC-003`)** that actively breaks gradient-based optimization and gradient verification, plus **multiple high-severity methodological, statistical-power, and budget-fairness gaps** (`DEC-001`×`DEC-004` interaction, EARFCN 2850 single-tile disqualification cliff, ~15–20 cluster bootstrap under-powering, raw-row vs. link-tile population contradiction, and a 2× GPU budget arithmetic error with unspecified search-panel sizing). These must be resolved in `docs/implementation/` before freezing the Phase 0 baseline.

---

## Numbered Findings

### 1. [CRITICAL] `DEC-003` Hard `-135 dBm` Cutoff + Fixed `30 dB` Penalty Introduces an Inverted Incentive, Breaks $C^1$ Smoothness for L-BFGS-B/Adam, and Falsely Fails `W1-07` Gradient Verification
- **Evidence:**
  - `docs/implementation/MASTER_PLAN.md` (L30–L31) & `docs/implementation/DECISIONS.md` (L7) define validity as `path_gain > 0 & sim_rsrp_dbm >= -135.0 dBm` and training loss as per-carrier mean of `|pred - meas|` on valid rows plus a fixed `30.0 dB` penalty per missing prediction.
  - `docs/implementation/ARCHITECTURE.md` (L91) and `docs/implementation/RISKS.md` (L7) require Dr.Jit AD gradients to agree with centered FD at normalized steps `0.01`/`0.005` within `<= 5%` relative error.
  - Contrast with `materials/plan.md` (L78–L89) (continuous `-135 dBm` floor + smooth pseudo-Huber $\sqrt{e^2 + \delta^2} - \delta$ + L2 prior penalty $\lambda = 0.01\text{ dB}$).
- **Why this breaks the research comparison:**
  1. **Inverted anti-gaming incentive:** For any link with `meas > -105 dBm` (e.g., `meas = -95 dBm`) and weak simulation `sim_rsrp = -134.9 dBm`, the valid loss is `39.9 dB`. Pushing `sim_rsrp` down by `0.2 dB` to `-135.1 dBm` triggers the hard cutoff and **drops its loss to `30.0 dB`** (a `-9.9 dB` reward for losing the link!), violating `RSK-005`. Conversely, for `meas = -115 dBm`, crossing `-135 dBm` creates a **`+10.1 dB` step discontinuity**.
  2. **Structural bias against L-BFGS-B and Adam:** L-BFGS-B's Wolfe/Armijo line search and BFGS curvature pairs $(s_k, y_k)$ require a $C^1$ objective. Both the jump discontinuity at `-135 dBm` and the non-smooth L1 kink at `pred == meas` cause directional-derivative/AD mismatches and spurious `ABNORMAL_TERMINATION_IN_LNSRCH`. Additionally, masking rows with `path_gain > 0` and `sim_rsrp < -135 dBm` to constant `30 dB` zeroes out valid Dr.Jit gradients that could otherwise recover weak links.
  3. **False failure of `W1-07`:** Any link crossing `-135 dBm` between $\theta - h$ and $\theta + h$ produces an $\mathcal{O}(10/2h) \sim 10^3$ FD spike while AD yields `0` or the smooth interior derivative, failing the `<= 5%` parity test even when Sionna RT's AD engine is exact.
- **Recommended Correction:**
  1. Replace the discontinuous hard-cutoff training loss with a **continuous, $C^1$-smooth shared training objective** for all 5 optimizers:
     - For `path_gain > 0`, apply a smooth lower floor (e.g., $\tilde{r} = -135 + \tau \ln(1 + \exp((r + 135)/\tau))$ with $\tau \approx 1\text{ dB}$) and pseudo-Huber error $\sqrt{(\tilde{r} - m)^2 + 1} - 1$.
     - For true zero-gain misses (`path_gain == 0`), assign a continuous lower-bounded penalty $\max(30.0,\ |-135.0 - m|)$ so a miss can **never** score better than a valid weak prediction.
     - Retain a small prior anchor $\lambda \|\theta - \theta_0\|_2^2$ (e.g., $\lambda = 0.01\text{ dB}$) to regularize non-identifiable ridges for L-BFGS-B Hessian conditioning.
  2. Keep unpenalized paired MAE + matched-support guard (and optionally the legacy `+30 dB` penalized diagnostic) strictly for **validation/reporting**, not as the differentiable training objective.
  3. In `W1-07`, verify Dr.Jit AD vs. centered FD **in two stages**: (a) on raw `path_gain` / smooth RSRP over strictly interior valid links (isolating Sionna RT AD correctness), and (b) on the full smooth training objective.

---

### 2. [HIGH] Unresolved Observation-Population Contradiction (Raw Rows vs. 10 m Link Tiles)
- **Evidence:**
  - `docs/implementation/MASTER_PLAN.md` (L31) defines development loss over **"valid rows"**.
  - `docs/implementation/RISKS.md` (L11) (`RSK-007`) cites **`606 fit / 140 val link tiles`** and **`min_samples=1` primary**, matching `docs/roadmap/plan.md` (L123–L130) and `materials/plan.md` (L67).
  - Meanwhile, `src/calibrate.py` (L51–L62) (`W1-05`) scores raw scanner rows.
- **Impact:** Scoring raw rows allows stationary drive-test stops (e.g., red lights with 20+ readings in one 10 m pixel) to dominate the objective and injects irreducible intra-tile fast-fading noise that Sionna RT's non-coherent `RadioMapSolver` cannot model. Worse, if Phase 1/3 uses raw rows while Phase 6 uses 10 m link tiles, the matched-population guarantee is broken.
- **Recommended Correction:** Add an explicit `DEC-009` resolving the primary observation unit to **deduplicated 10 m link tiles** (`min_samples=1` primary, with `min_samples=3, 20` sensitivity reports as in `roadmap/plan.md:123`), scored identically across Phases 1, 2, 3, and 6, while retaining raw-row Tier-1 MAE as a labeled secondary compatibility metric.

---

### 3. [HIGH] GPU Compute Budget Arithmetic Contradiction & Missing Search-Panel Specification
- **Evidence:**
  - `docs/implementation/MASTER_PLAN.md` (L51–L57) budgets `12 GPU-h` total and estimates Phase 6 as `4.5–6.0 GPU-h`, yet L57 explicitly specifies: `36 min × 5 methods = 3.0 GPU-h` **per seed**, plus `25%` reserved for `W2-19` & `W2-25`, across **3 paired seeds (`11`, `29`, `47`)**.
  - Exact arithmetic: `3 seeds × 3.0 GPU-h = 9.0 GPU-h` for `W2-18` alone; adding 25% reserve (`+3.0 GPU-h`) = **`12.0 GPU-h` for Phase 6 alone**, and **`18.0 GPU-h` total** with Phases 1–5 (`~6.0 GPU-h`).
  - Furthermore, `MASTER_PLAN.md` omits the **search TX panel size** (all 237 TXs vs. 8-TX stratified subset in `materials/plan.md:347-376`) and drops sub-2M ray levels (`250k`/`500k`/`1M` from `docs/roadmap/plan.md:194`) from Phase 2 (`W1-06`).
- **Recommended Correction:**
  1. Fix the Phase 6 / total GPU-hour math explicitly (either reduce per-method per-seed cap to ~15–20 min on a sized search panel, or raise the authorized GPU budget to ~18 GPU-h).
  2. Explicitly distinguish **search-fidelity profile** (including `250k`/`500k`/`1M` rays in Phase 2 `W1-06` and a fit-only stratified TX panel covering all 4 EARFCNs, verified for rank correlation against full fidelity) from **verification-fidelity profile** (237 TXs, `2M` rays, depth 5, diffraction on). Require Phase 2 warm timings to prove that every optimizer completes a statistically meaningful number of iterations before Phase 6 launches.

---

### 4. [HIGH] Statistical Power & Support-Guard Traps: EARFCN 2850 Single-Tile Cliff and Tiny 200 m Validation Cluster Count
- **Evidence:**
  - `MASTER_PLAN.md` (L29) & `DECISIONS.md` (L6) (`DEC-002`): 200 m × 200 m inner neighborhoods over the `2 km × 2 km` evaluation window (`10 × 10 = 100` neighborhoods max) with ~20% selected for inner validation.
  - `MASTER_PLAN.md` (L34) (`DEC-004`): requires valid support loss `<= 0.5 percentage points` **on every single carrier**.
  - `docs/roadmap/plan.md` (L130) & `RISKS.md` (L11): EARFCN `2850` has only **`140` validation link tiles**.
- **Quantitative Analysis:**
  1. **Single-tile disqualification cliff:** On EARFCN 2850 ($N = 140$), `0.5 pp = 0.70 tiles`. Losing **one single borderline tile** (`1/140 = 0.71 pp`) automatically disqualifies a candidate.
  2. **Severely under-powered 200 m bootstrap:** A `2 km × 2 km` area contains at most `100` 200 m blocks, so ~20% inner validation yields **only ~15–20 total neighborhoods** (and likely only ~5–12 occupied neighborhoods for EARFCN 2850).
- **Recommended Correction:**
  1. Replace the rigid per-carrier `<= 0.5 pp` rule with a noise-calibrated guard: `<= max(0.5 pp, 2 / N_carrier, 2 * repeat_seed_support_std)`.
  2. In `W1-02`, audit occupied cluster counts $G$ per carrier before freezing `DEC-002`. If $G_{\text{val}} < 30$ overall or $G_{\text{val,2850}} < 12$, adopt **100 m × 100 m inner neighborhoods** (exact `2 × 2` multiple of 50 m outer blocks -> zero leakage, ~4× more clusters), or stratify 200 m split by EARFCN 2850 occupancy and report $G$ alongside every CI.

---

### 5. [HIGH] `DEC-001` (2 Global Groups) × `DEC-004` (`>= 0.5 dB`) Collision, `S_ground = 0.0` Parameterization Singularity, and Literature Misalignment
- **Evidence:** `DECISIONS.md` (L5, L8), `config/default.yaml` (L24–L29), `EXPERIMENT_RESULTS.md` (L9–L11), `oneTwin (2601.03216v1.md:264)`, `Beyraghi et al.`, `AWDT/MatAgent`, `Hoydis et al.`.
- **Recommended Correction:**
  1. Specify the exact `materials.py` parameterization in Phase 0: log-scaled $\varepsilon_r - 1$ and $\sigma$ anchored to ITU curves (`exp`), and direct bounded linear $S \in [0.0, 0.95]$ (avoiding `logit(0)`), with `S_ground` frozen if `W2-10` sensitivity falls below `< 0.05 dB`.
  2. Adopt a **two-tier `DEC-004` rule**: classify gains with 95% CI strictly `< 0`, seed-consistent direction, and `>= 0.2 dB` as *statistically verified material improvement*, while retaining `>= 0.5 dB` as the *production/combined-calibration promotion gate*.
  3. Either incorporate a **4-group regional building tier** in Phase 4/6 OR explicitly narrow the Week 2 research claim to *"global effective dielectric calibration"* and defer regional calibration to Week 3.
  4. Pin the exact TX base for `W2-18` (run `W2-18` on `frozen_cells.parquet`, then test `input_candidate` × `material_winner` in `W2-25`).

---

### 6. [HIGH] Optimizer Fairness Gaps: Budget Clock Definition, Checkpoint Selection Bias, `DEC-005` Hyperparameters, and `NUMERICAL_ONLY` Fallback
- **Evidence:** `ARCHITECTURE.md` (L85), `DECISIONS.md` (L9), `RISKS.md` (L7).
- **Recommended Correction:**
  1. Define **one unambiguous primary cap** (synchronized GPU-seconds + secondary hard wall-clock cap, excluding one-time warmup JIT compilation and Drive checkpoint I/O, while logging GPU-s, wall-s, CPU-s, and eval counts separately).
  2. Enforce **identical validation checkpoints** (`[0, 20, 40, 60, 80, 100]%` of search budget) across all 5 methods.
  3. Specify full frozen hyperparameters for all 5 methods in `protocol.json`, enforce complete-generation handoff with unspent-budget rollover for `Hybrid`, and label any FD fallback explicitly as `adam_fd` / `lbfgsb_fd`.

---

### 7. [MEDIUM] Missing Controls & Ablation Ambiguities
- Add equal-budget LHS/random search as a 6th cheap diagnostic floor; log an explicit `DEC` on `bo_categorical`; mandate fixed-location evaluation for the `20 m vs 10 m` grid screen (`W2-09`); and name the exact reference table (`frozen_cells.parquet` vs `input_candidate.json`) for every promotion gate.

---

### 8. [LOW / SUGGESTION] Explicit Monte Carlo Seed-Transfer Check & Quantitative Freeze Threshold in `W2-10`
- Clarify Common Random Numbers (`RT seed = 42` during search; log `MAE(101, 202) - MAE(42)` in `W2-19`), pre-register a quantitative freeze threshold (`< 0.05 dB` full-range sensitivity / SVD collinearity) in `W2-10`, and isolate AD across specular-only, specular+diffuse, and specular+diffraction in `W1-07`.

---

## Missing Methodological Checks
1. Solver-to-solver rank preservation check (Phase 2 -> Phase 6).
2. Cluster-count & carrier-coverage audit (`W1-02`).
3. Zero-perturbation / partition identity check (`W2-10`, `< 1e-4 dB` across all 4 EARFCNs).
4. Equal-budget LHS / Random Search baseline.
5. Multi-carrier vs. single-carrier Phase 3 ablation (`W1-23` vs `W1-05`).
6. Sample-threshold sensitivity (`min_samples = 1, 3, 20`).

## Remaining Research Risks
1. Non-identifiability of dielectric vs. scattering parameters from scalar RSRP (effective scene parameters only).
2. Irreducible modeling floor in Sionna RT `RadioMapSolver` (first-order-only diffraction, missing vegetation/vehicles, locked unsurveyed roof heights).
3. Colab GPU heterogeneity & preemption.
4. Multiple-testing / inner-validation overfitting across 5 optimizers × 3 seeds × checkpoints on small cluster counts.


---

# Round 2 Verification (2026-12-15) — Verdict: `PASS`

All 8 Round 1 findings (1 CRITICAL, 5 HIGH, 1 MEDIUM, 1 LOW/SUGGESTION) and all 6 missing methodological checks are concretely resolved in Revision 2 with **zero methodological regressions**.

**Residual Non-Blocking Notes (Tracked for Phases 1–4):**
1. Account for the 6th LHS/random diagnostic floor inside `W1-08` per-method cap division (or explicit carved-out slice).
2. Lock within-tile RSRP aggregation rule (median dBm vs. linear-mW mean vs. arithmetic dBm mean) in `W1-04`/`protocol.json` identically across Phases 1–6.
3. Apply prior anchor $\lambda \|\theta - \theta_0\|_2^2$ ($\lambda=0.01\text{ dB}$) in normalized `theta01 ∈ [0,1]` coordinates for scale invariance.
