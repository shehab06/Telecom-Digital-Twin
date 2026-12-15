# Independent Phase 0 Telecom RF & Scientific Review — Reviewer B

**Verdict:** `NEEDS_REVISION`

The Phase 0 plan demonstrates strong engineering discipline (explicit leakage awareness, backward-compatible opt-in boundaries, strict separation of `FIXTURE_ONLY` vs. `MEASURED_GPU` evidence, and preservation of 3GPP-accurate EARFCN mappings). However, direct audit of the codebase and RF physics reveals **1 CRITICAL** objective/cutoff pathology and **4 HIGH** electromagnetic, differentiability, and identifiability defects that must be corrected in the Phase 0 design and protocol before freezing `protocol.json` or starting Phase 1–4 execution.

---

## Numbered Findings

### 1. [CRITICAL] Perverse Support-Dropping Incentive and Non-Smooth Discontinuity in the `-135 dBm` + `30.0 dB` Penalized Objective
- **Evidence:** `MASTER_PLAN.md:30-31`, `DECISIONS.md:7`, `RISKS.md:9`, `src/validate.py:112-119`, `config/default.yaml:71-72`.
- **Critique:** Whenever $y_i > -105.0\text{ dBm}$, pushing $\hat{y}_i$ from $-134.5\text{ dBm}$ to $-135.1\text{ dBm}$ drops the loss discontinuously to `30.0 dB` (actively rewarding support drops) and creates a step discontinuity + zero AD gradient below `-135 dBm` that breaks `W1-07` AD-vs-FD parity and SciPy `L-BFGS-B` Wolfe line search.
- **Recommended Correction:** Replace flat `30.0 dB` in the training objective with a monotonic continuous penalty $P_{\text{miss}}(y_i) \ge \max(30.0,\; y_i - (-135.0))$ (retaining finite gradients for `pg > 0` below `-135 dBm`, keeping flat `30.0 dB` strictly as an archival diagnostic), and verify `W1-07` AD first on frozen-valid-mask smooth loss.

### 2. [HIGH] Unspecified Material Schema, Lossless `very_dry_ground` Conductivity Dead-Zone, and `0.5 m` Ground Slab Fabry-Pérot Resonance
- **Evidence:** `config/default.yaml:24-29`, `src/build_scene.py:225-240`, `src/rf_model.py:49-74,102-116`, `MASTER_PLAN.md:17`, `ARCHITECTURE.md:90,104`, `DECISIONS.md:5`.
- **Critique:** Missing exact decision vector/bounds; `very_dry_ground` has $\tan\delta \sim 10^{-3}$ (lossless dead-zone under multiplicative scaling); `terrain_mat` `thickness = 0.5 m` in Sionna RT's single-layer slab model creates half-wavelength Fabry-Pérot reflection ripples across `Δε_r = 0.2` at 2.63 GHz that corrupt FD checks and L-BFGS-B/GP/Adam.
- **Recommended Correction:** Freeze literature-grounded ITU-R P.2040 bounds (`buildings_mat`: $\varepsilon_r \in [2.5, 9.0]$, $\log_{10}\sigma_{1\text{GHz}} \in [\log_{10}0.005, \log_{10}0.5]$ preserving $f^{0.7822}$, $S \in [0.0, 0.85]$; `terrain_mat`: $\varepsilon_r \in [2.5, 20.0]$, $\log_{10}\sigma_{1\text{GHz}} \in [-4.0, -0.5]$ or frozen if sub-noise) and test `terrain_mat` `0.5 m` slab Fabry-Pérot ripples in `W1-07`/`W2-10`.

### 3. [HIGH] Boundary Stationary Trap at `S_ground = 0.0` (Invalid Centered FD) and Derivative Singularity at `S = 1.0`
- **Evidence:** `config/default.yaml:26,29`, `ARCHITECTURE.md:91`, `RISKS.md:8`.
- **Critique:** In Degli-Esposti scattering, $d(S^2)/dS|_{S=0} = 0$ and $d\sqrt{1-S^2}/dS|_{S=0} = 0$ trap gradient methods at `S_ground = 0.0`; centered FD is illegal at `0.0`; $d\sqrt{1-S^2}/dS \to -\infty$ as $S \to 1^-$.
- **Recommended Correction:** Cap $S_{\max} \le 0.85$, run centered FD at interior points (`0.15, 0.40`) and one-sided forward FD at `0.0`, and avoid the `0.0` trap by freezing if sub-noise (`< 0.05 dB`) or starting interior (`S_ground = 0.05`) while still evaluating the `0.0` baseline.

### 4. [HIGH] Differentiable `RadioMapSolver(loop_mode="evaluated")` Unreconciled with `extend_scene_with_mesh`, `diffraction=True` Multi-Call Crashes, AD Tape VRAM OOM, and Dr.Jit `log(0)` NaN Poisoning
- **Evidence:** `src/simulator.py:79,139-141,164-182,229,393`, `src/rf_model.py:113-116,136-137`, `ARCHITECTURE.md:88-91`, `RISKS.md:7,12`.
- **Recommended Correction:** Mandate per-carrier/small-TX-batch gradient accumulation (`dr.flush_malloc_cache()` or worker-isolated `(loss_c, grad_c)`), verify Dr.Jit leaf attachment across `extend_scene_with_mesh` in `W1-07`, and use the double-safe log pattern (`safe_pg = dr.select(valid_pg, pg, 1.0)`) in log-domain RSRP.

### 5. [HIGH] Cross-Layer Identifiability and `+3.35 dB` Systematic Bias Compensation Across RT Screening (`W2-09`), Inputs (`W1-23`), and Materials (`W2-18`/`W2-25`)
- **Evidence:** `PROJECT_CONTEXT.md:34`, `MASTER_PLAN.md:15-19`, `config/default.yaml:34-48`, `tests/test_physics.py:117-140`.
- **Recommended Correction:** Evaluate de-biased MAE, Pearson $R$, valid support, and deep-NLOS strata in `W2-09` before disabling physics; compute SVD/condition number/cosine similarity of the per-observation residual Jacobian in `W2-10`; track bound-pinning rates and signed `bias_db` across `W2-25`'s 4-way matrix.

### 6. [MEDIUM] Multi-Carrier Roof Clearance, Negative Tilt, RET Scope, and L2-vs-L1 Stage C Power Bugs in Calibration Design
- **Evidence:** `src/calibrate.py:286-319,354-366,419-431,441-452`, `src/build_scene.py:159,288-317`, `src/whatif.py:113-130`.
- **Recommended Correction:** Enforce `>= 1.5 m` clearance and `electrical_tilt_deg >= 0` across **every** co-located cell on a shared mount (allowing upward-only recovery within `+2 m` if raw-trapped), specify per-cell RET vs per-sector tilt in `W1-21`/`W1-23`, score geometry across all co-mounted carriers, and fit `W1-23` RS power against exact L1/penalized loss (re-evaluating `-135 dBm` post-shift).

### 7. [MEDIUM] Row-Level vs. Tile-Level Weighting Inconsistency, Sparse EARFCN `2850` 200 m Cluster Variance, and `20 m` Grid Straddling `50 m` Holdout Blocks
- **Evidence:** `MASTER_PLAN.md:15,29-31`, `DECISIONS.md:6`, `RISKS.md:11`, `src/calibrate.py:25-34`, `src/validate.py:83-125`.
- **Recommended Correction:** Resolve row vs. tile aggregation explicitly; audit occupied 200 m blocks for EARFCN `2850` (require `>= 5` or stratify/adjust block size); document `50 m / 20 m = 2.5` split-straddling and narrow-street dilution in `W2-09`.

### 8. [LOW] Fragile Substring Material Matching and Unstated Fixed RF Assumptions
- **Recommended Correction:** Key `W2-10` strictly by exact Mitsuba BSDF ID (`"buildings_mat"`, `"terrain_mat"`), and record fixed RF/array/noise assumptions (`-125 dBm` includes UE NF) in `material_schema.json` and `protocol.json`.

---

## Missing Scientific Checks / Tests
1. Ground slab Fabry-Pérot oscillation test (`0.5 m` vs thick/half-space at 801 & 2630 MHz).
2. Smooth-mask AD vs CRN centered-FD parity test (`< 1%` target on frozen valid mask) + `extend_scene_with_mesh` AD test.
3. Dr.Jit `log(0)` & boundary NaN audit (`pg == 0`, `S = 0.0`, `S = S_max`, box corners).
4. Per-carrier repeat noise & `500k` proxy bias/rank-correlation audit (`W1-06`).
5. Monotonicity under support drop test (`W1-04`/`W2-11`).
6. Multi-carrier clearance, already-trapped TX, circular azimuth wrap & cumulative bound tests (`W1-21`/`W1-23`).
7. 200 m bootstrap carrier-coverage & red-light tile-weighting sensitivity audit (`W1-02`/`W1-04`).
8. A/B/A frequency switching with Dr.Jit leaf retention (`W2-10`).

## Remaining Scientific Risks
1. Unmodeled urban clutter & 2.5D geometry floor (trees, pitched roofs, uniform `4×1` array).
2. Sionna RT 2.2.0 differentiability under `diffraction=True`.
3. Statistical power on sparse EARFCN `2850`.
4. Legacy 50 m outer holdout spatial correlation (`< 50 m` urban shadow-fading correlation length).


---

# Round 2 Verification (2026-12-15) — Verdict: `PASS`

All 8 Round 1 findings (1 CRITICAL, 4 HIGH, 2 MEDIUM, 1 LOW) and all 8 missing scientific checks are concretely resolved in Revision 2 with **zero physical or scientific regressions**.

**Residual Non-Blocking Implementation Guardrails (Tracked for Phases 3–4):**
1. **Float32 `softplus` overflow guard (`W2-11`):** Use `softplus(z) = dr.maximum(z, 0.0) + dr.log(1.0 + dr.exp(-dr.abs(z)))` so strong near-TX signals ($r_i > -46.3\text{ dBm}$) never overflow `float32` `dr.exp()`.
2. **Normalized prior anchor (`W2-11`):** Apply $\lambda \|\theta - \theta_0\|_2^2$ ($\lambda=0.01\text{ dB}$) strictly in normalized $\theta_{01} \in [0, 1]^d$ coordinates.
3. **`terrain_mat` conductivity exponent (`W2-10`):** If `terrain_mat` $\sigma_{1\text{GHz}}$ exceeds the `< 0.05 dB` freeze cutoff, cap $\sigma(f) \le 1.0\text{ S/m}$ / physical ground exponent ($d \le 1.1$) while preserving neutral baseline parity.
4. Record fixed RF provenance (`-125 dBm` includes UE noise figure; `feeder_loss_db = 0.0` in `config/default.yaml`) explicitly in `protocol.json` and `material_schema.json`.
