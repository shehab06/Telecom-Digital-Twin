# Material optimization for the Vienna digital twin

**Status** — Implementation plan for Google Colab, based on Telecom-Digital-Twin commit `2a8a383`. The materials commands, configuration and artifacts below are proposed. The preparation, simulation and validation commands use existing entry points.

**Goal** — Determine whether changing building materials reduces per-cell LTE scanner RSRP error in unseen parts of Vienna. Keep the current deployment, terrain and antenna settings fixed during each experiment. The fitted values describe effective propagation in this particular scene. RSRP alone cannot uniquely identify a building's physical composition.

**First Colab run** — Compare five optimizers on the same four building groups and up to two transmitters (TXs) per carrier. Each optimizer proposes up to 12 numbers. Sionna RT turns them into predicted signal strengths. The winning scene must improve predictions on streets excluded from fitting.

[Experiment](#1-experiment-design) · [Scoring](#3-build-one-trustworthy-measurement-set) · [Scene](#4-give-buildings-independent-radio-properties) · [BO](#5-method-a--bayesian-optimization) · [Adam](#6-method-b--differentiable-adam-optimization) · [L-BFGS-B](#7-method-c--l-bfgs-b) · [PSO](#8-method-d--particle-swarm-optimization-pso) · [PSO → Adam](#9-method-e--hybrid-pso--adam) · [Colab](#10-colab-execution-and-recovery) · [Integration](#11-integration-with-simulation-what-if-and-the-gui) · [Comparison](#12-decide-whether-the-fitted-scene-is-worth-using) · [Tests](#13-implementation-order-and-acceptance-tests)

## 1. Experiment design

Start with the Westbahnhof baseline. Split the buildings into independently adjustable groups, leaving concrete on every group. This **partition control** should reproduce the baseline. Then run the five methods independently, starting from that control with the same fit links, physics, material bounds and compute limits.

| Method | How it chooses the next scene | Needs RT gradients? | What to watch |
|---|---|---|---|
| Bayesian optimization (`bo`) | Predict which untested scene offers the most expected improvement | No | GP fitting cost and uncertainty as dimensions grow |
| Adam (`adam`) | Adapt each step using running averages of gradients and squared gradients | Yes | Noisy batches and learning rate |
| [L-BFGS-B](#7-method-c--l-bfgs-b) (`lbfgsb`) | Estimate curvature from recent steps and search along a feasible direction | Yes | Repeated full-panel evaluations per accepted step |
| [Particle swarm](#8-method-d--particle-swarm-optimization-pso) (`pso`) | Move a population using personal and shared best positions | No | Eight candidate scenes per generation |
| [Hybrid PSO → Adam](#9-method-e--hybrid-pso--adam) (`pso_adam`) | Explore with a swarm, then refine one candidate with Adam | During refinement | Refinement must justify the exploration time it replaces |

```mermaid
flowchart LR
    A["Fixed building groups, TXs and scanner split"] --> B["Propose one bounded material vector"]
    B --> C["Bind properties at each carrier frequency"]
    C --> D["Trace with Sionna RT and predict tile RSRP"]
    D --> E["Fit loss F and gradients when needed"]
    E -->|Update this optimizer| B
    D -->|Scheduled checks| G["Validation MAE J selects a checkpoint"]
    G --> H["Full-fidelity comparison with control"]
    H --> I["Lock choices before scoring holdout"]
```

The [project roadmap](../docs/roadmap/plan.md#five-ways-to-calibrate-materials) defines the continuous comparison. Keep the oneTwin-style category search (`bo_categorical`) as a separate paper comparison because it changes the search space. For an optional second experiment, repeat the control and all five methods on the same fit-only calibrated TX deployment.

**Evidence boundary.** The radio papers below motivate categorical BO, differentiable fitting and the scene model. L-BFGS-B, PSO and their proposed comparison with PSO → Adam are project extensions. The diagrams explain how to implement them. The numerical examples are illustrative and provide no ranking on Vienna data.

### How the papers inform this design

| Source and section | What to implement | Vienna adaptation |
|---|---|---|
| Zhang et al., [oneTwin](https://arxiv.org/abs/2601.03216v1), III.A–B, Fig. 5, V, VI.B | Reduce the problem to influential ray-interacting objects, encode categories one-hot, fit a Gaussian process (GP) and maximize expected improvement (EI). The implementation reports 25 iterations with 10 random warm starts and studies nine material categories. | Use a fixed offline set of scanner links across four carriers. Re-evaluate earlier links whenever a shared building changes. Use radio maps for scoring. The paper's neural radiance field and its Adam settings are separate from material tuning. |
| Beyraghi et al., [Site-Specific RIS Deployment in Cellular Networks via Calibrated Ray Tracing](https://arxiv.org/abs/2510.09478v1), III–III.A | Start from concrete, average RSRP over 10 m × 10 m regions with at least 20 samples, jointly adjust buildings within 100 m using bounded Adam updates. The paper reports 600 steps per cell, region merging and outlier filtering. | Keep the transmitting cell distinct from the spatial tile. Screen for sufficient data, share parameters across adjacent footprints and limit updates to supported groups. Report the effects of exclusions. No RIS deployment is needed. |
| Hoydis et al., [Learning Radio Environments by Differentiable Ray Tracing](https://arxiv.org/abs/2311.18558v1), III.C, III.E–G, Algorithm 1, IV.B and IV.D | Use constrained differentiable parameters, mini-batches and Adam. The paper uses log/sigmoid embeddings and a power plus RMS delay-spread loss. | Use three scalar latent variables per group and measured RSRP. The scanner logs lack measured channel impulse responses and delay spread. Omit the channel-sounder power scaling, antenna fitting and cross-polarization training. |
| Aït Aoudia et al., [Sionna RT technical report](https://arxiv.org/abs/2504.21719v3), §§3–4 | Distinguish path interactions from noncoherent radio-map gains. | Use paths for attribution and the existing terrain-following radio map for final predictions. Cached path gains cannot be reused after changing materials. |
| Lin et al., [Agentic Wireless Digital Twin](https://arxiv.org/abs/2610.01437v1), II.C, Eq. 4 | Rank footprints using nearby RSRP residuals and test changes on validation data. | Use as a clearly labeled proximity heuristic if path attribution is unavailable. None of the optimizers needs an LLM during training. |

## 2. Preserve the existing pipeline

The default scene covers 4 km × 4 km with a 2 km × 2 km evaluation window. Its 200 × 200 grid follows terrain at 1.5 m. Derive dimensions and coordinates from the active run so another Vienna area works unchanged.

1. Run `prepare_data → build_scene → simulate` in a **named run**. Keep `baseline/` immutable. For the material-only comparison use `cfg["paths"]["cells_parquet"]`. Source RS powers, orientation, TX height and channel IDs from this table and verify them against the baseline manifest.
2. Build the split, observations, active group list and partition control once. Train each optimizer under its own directory. Select its checkpoint on inner validation data.
3. Re-trace the control and selected checkpoints at production fidelity for all transmitters and carriers. Run the existing validation, KPI and plotting code plus a paired spatial report. Never publish search maps as finished coverage.
4. Keep the current `calibrate` stage available independently. It tunes sector azimuth, height, electrical tilt and per-cell RS power. Its output is a useful comparator. A combined experiment must freeze those values before fitting materials.

**Important split dependency.** [calibrate.py](../src/calibrate.py) currently fits geometry and power on the entire outer 70% partition. Its existing `calibrated_cells_4km.parquet` would already have used the new inner validation rows. For the combined experiment, first add an optional fit-mask argument to both the sector search and Stage C power fit. Write a separate fit-only TX table and matching TX-only control under the new run. Require a matching split hash. Keep the mentor bounds, clearance checks and default calibration behavior intact. Defer all outer-holdout and phone reports until the experiment choices are locked.

## 3. Build one trustworthy measurement set

Implement `src/materials/observations.py`. Use [prepare_data.py](../src/prepare_data.py), [validate.py](../src/validate.py) and [kpi_engine.py](../src/kpi_engine.py) as the data contract.

- Read the processed scanner parquet. Require finite coordinates and `rsrp_dbm`, `in_2km`, `in_sim_cells`, the configured indoor exclusion and measured RSRP threshold (default −125 dBm). Verify the actual column names before training. The raw dataset documentation also uses `rsrp`. Normalize a confirmed dBm alias once during preparation or fail with a schema error.
- Join many-to-one on `cell_id`. Verify `channel_number == earfcn` and a unique manifest slice. Log missing and mismatched records. PCI alone is ambiguous. Use `local_xy_to_grid_rc` for the south-origin grid. Check bounds before clipping. A TX in the guard band can legitimately serve an evaluation tile.
- Apply `assign_spatial_train_mask` to raw coordinates before aggregation. Preserve its 50 m blocks and approximately 70/30 development/holdout split. Within development, use a second seeded hash of the same block IDs to reserve 20% of blocks for validation (about 56/14/30 overall). Persist block IDs and split labels. Keep all cells, bands and repeated visits within a block together. For nonaligned custom grids, exclude tiles spanning splits or choose an aligned grid before fitting.
- Aggregate by `(split, cell_id, earfcn, grid_row, grid_col)`. Count distinct scanner observations after deduplication and take the arithmetic mean of logged dBm values. This averaging convention is a project choice. Use every occupied 10 m link tile for the primary benchmark. The [Vienna audit](../docs/roadmap/plan.md#what-the-vienna-data-supports) found 13,690 fit groups with at least one observation and only seven with at least 20. The latter loses EARFCN 2850 entirely. Recount by split and carrier after deduplication on every new run. Report minimum counts of 3 and 20 separately as sensitivity checks. Keep each method on identical denominators.
- Use the same fixed eligible links for each candidate. Select training TXs and active areas using fit rows only. Keep phone data for Tier 2 evaluation with the existing vehicle-loss convention. Keep raw eligible rows, including sparse tiles, for the final per-cell report.

### Shared prediction and score

For each transmitter, average its two adjacent measurement-triangle gains in **linear power** before conversion. Verify the same order as `trace_cells_for_earfcn`. For a subset of transmitters, build a fresh local slice lookup from batch order.

```text
g_i       = (gain[tx, 2*j] + gain[tx, 2*j+1]) / 2     where j = row * nx + col
p_i_mW    = g_i * 10^((rs_power_dbm_i - feeder_loss_db)/10)
r_i_dBm   = 10 * log10(max(p_i_mW, 1e-25))
e_i       = max(r_i_dBm, min_simulated_rsrp_dbm) - measured_i_dBm
J         = mean over represented EARFCNs of mean over their link tiles of abs(e_i)
```

Use [rf_model.py](../src/rf_model.py) for the reference link budget. The fixed scoring floor (default −135 dBm) makes a missed ray count as an error. Keep a separate hit rate, fraction below threshold and valid-pair count. Reject nonfinite or negative gains as solver failures. Zero gain is a real miss. Never improve a candidate by removing its missed links. If many fit links are unlit, increase search rays for **all five** methods and rebuild the control before training. The floor removes gradient information on those links for all gradient-based methods.

**Fit on F, select on J.** For the five continuous methods, use the following smooth approximation to absolute error plus a small penalty for moving away from the prior. For K groups, `u, v, w` are the dimensionless corrections defined in §6. Keep frozen components at zero.

```text
F = mean_carrier(mean_tile(sqrt(e_i² + δ²) − δ)) + λ * mean_group(u² + v² + w²)
δ = 1 dB       λ = 0.01 dB
```

Fit observations drive the search. At scheduled checks use unpenalized `J` in dB on the fixed validation panel to select each method’s checkpoint. Give each represented carrier equal weight. Also report the existing row-weighted Tier 1 MAE and a fixed-denominator row MAE including misses. They answer different questions. Do not infer an improvement from changes in the valid-pair denominator.

## 4. Give buildings independent radio properties

[build_scene.py](../src/build_scene.py) currently concatenates all extrusions into `buildings.ply` and binds one `buildings_mat`. Changing a single scene setting changes the whole city. Use the following sequence to make regional fitting possible without changing the baseline.

1. **Retain identity.** In `build_buildings_mesh`, record every accepted extrusion's stable ID, local footprint polygon, vertex range, face range, roof height and scene hash. Derive the ID from the run domain and canonicalized footprint coordinates. Persist `building_index.parquet` beside the original mesh. These are BKM contours, which can already contain multiple adjacent structures. Rebuild older scenes missing this index and verify geometry parity.
2. **Identify influential buildings.** On a fixed sample of fit links, trace from the correct TX to the measured receiver coordinates and `rx_z_m` with `PathSolver`. Use valid [path object and primitive IDs](https://github.com/NVlabs/sionna-rt/blob/v2.2.0/src/sionna/rt/path_solvers/paths.py) on the original building mesh. Check the loaded primitive order against the sidecar on known triangles. Ignore invalid entries, terrain and direct paths. Rank footprints by summed per-path squared channel magnitude over supported links, counting each building once per path. Reduce antenna axes consistently and record the approximation. Cache this ranking only for its exact scene and TX state.
3. **Make the search small.** For the shared pilot, consider footprints within 100 m of eligible fit tiles, ranked by path contribution. Merge adjacent low-support footprints deterministically, give each footprint one group and keep the top four supported groups. Keep the remainder at the configured prior. Record how much path strength the 100 m cutoff excludes. For a oneTwin-style ablation remove the radius restriction and retain distant strong reflectors. If path attribution fails, rank by normalized distance-weighted absolute fit residuals with weights `exp(-distance_to_footprint² / (2 × 90²))`. Mark this as proximity selection and use the same list for all methods.
4. **Partition only once.** Export one PLY per active group and one for the frozen remainder into `materials/shared/scene/`. Generate a separate XML with unique material IDs, the original terrain and unchanged measurement surface. Use `merge_shapes=False`. Keep the original aggregate mesh for `build_web_geometry`. Verify every original face occurs exactly once, with identical coordinates, normals, terrain and roof clearances. Compare an all-prior partition trace with the unmodified baseline under identical settings before any fit.
5. **Bind per frequency.** Add an optional material state to `configure_scene_rf`. Preserve `extend_itu_materials`, configure the carrier and default scattering, then apply the selected group's explicit `relative_permittivity`, `conductivity` and `scattering_coefficient` by exact ID before constructing the extended measurement scene. Repeat on every call. Frequency callbacks can overwrite fitted values. Use independent mutable material instances and recompute from the stored prior each time. Test 6250 → 1700 → 1871 → 2850 → 6250, including the project's 801 MHz extrapolation. Leave terrain, thickness, antenna arrays, XPD and the frozen remainder unchanged.

The relevant Sionna RT 2.2.0 contracts are the [ITU property table](https://github.com/NVlabs/sionna-rt/blob/v2.2.0/src/sionna/rt/radio_materials/itu.py) and [radio material setters and callback](https://github.com/NVlabs/sionna-rt/blob/v2.2.0/src/sionna/rt/radio_materials/radio_material.py). Store the resolved per-carrier values alongside the fitted state so that a resumed run can check them.

## 5. Method A — Bayesian optimization

### Continuous BO for the five-way comparison

Implement `src/materials/bayes.py`. For `bo`, normalize the active latent bounds in §6 to [0, 1]. Score the prior and ten seeded space-filling proposals from a Latin hypercube. Then fit a Matérn GP to observed fit losses `F` and use the expected improvement (EI) rule below for up to 15 further proposals. Evaluate EI on a seeded pool of unseen bounded vectors, decode the maximizer and trace it on the fixed fit panel. Record the pool seed and reject duplicate vectors. Use the same validation schedule as the other four methods.

### Categorical BO for the paper comparison

For `bo_categorical` use fit-set `J` because the category assignments have no continuous correction penalty. One candidate assigns exactly one category to each of K active groups. Its material type stays the same across all EARFCNs. Its electrical properties follow the chosen ITU frequency curve. Hold scattering at the configured building value to isolate category choice.

- Start with `[concrete, brick, glass, marble]`. For a nine-category Vienna study, add `wood, metal, plasterboard, chipboard, plywood` after validating the installed table at every frequency. This is a proposed library. The paper reports nine categories without enumerating all nine in its implementation text. Include the configured prior in any custom library.
- Encode a candidate as K concatenated one-hot vectors of length B. Four groups and four materials give 256 discrete candidates and 16 input features. A single group with four categories only needs four evaluations, so use exhaustive scoring for that smoke test.
- Fit `sklearn.gaussian_process.GaussianProcessRegressor` to training loss with normalized targets, a Matérn kernel (proposed ν = 2.5), seeded fitting and small diagonal jitter. Section III.B describes an RBF kernel while Section V reports a Matérn implementation. Use Matérn by default and retain RBF as a reproducibility option. Estimate additional observation noise from repeated control traces if needed.
- Interpret the paper's budget as **25 trials including 10 random warm starts**. Evaluate the all-prior control separately and include it as an observation. Sample without replacement. For a small search space enumerate feasible unseen assignments. For a larger one, score a seeded pool of random assignments and one-group mutations of the incumbent. Stop when the pool cannot be replenished or the budget expires.

```text
history = [(prior, train_score(prior))]
for each new assignment within budget:
    if warm start: x = random unseen feasible assignment
    else:
        fit GP on (one_hot(history.x), history.loss)
        predict mean mu and standard deviation s for feasible unseen assignments
        improvement = min(history.loss) - mu - xi
        z = improvement / s
        EI = improvement * NormalCDF(z) + s * NormalPDF(z)   for s > 0
        EI = max(improvement, 0)                              otherwise
        x = feasible candidate maximizing EI
    apply x, re-trace the fixed fit TX panel, score all its links, save trial
re-score the two best observed assignments and prior on inner validation
```

This is EI for **minimizing** error. Start with exploration margin `xi = 0.01 dB`. Use a fixed search seed and TX order across trials. Cache results by candidate, group mapping, TX panel, link set, carrier, scene, physics and seed. A single solver invocation uses one scene-wide material state. The virtual-TX batching trick in [calibrate.py](../src/calibrate.py) cannot evaluate competing material assignments in a single shared scene.

## 6. Method B — Differentiable Adam optimization

Implement `src/materials/adam.py` and a differentiable forward path in `src/materials/forward.py`. Use Dr.Jit and the project's Sionna RT 2.2.0, Mitsuba 3.9.1 and Dr.Jit 1.5.0 environment. The older TensorFlow training loops in the literature require translation.

### Parameterization shared by all five optimizers

For each group learn three dimensionless values `u, v, w`, initially zero. Let `ε₀(f), σ₀(f), S₀` denote the configured building prior at frequency f. Share the corrections across bands. This retains the frequency dependence and keeps parameter count at 3K.

```text
εr(f) = 1 + (ε₀(f) - 1) * exp(u)
σ(f)  = σ₀(f) * exp(v)                         [S/m]
S     = sigmoid(logit(S₀) + w)
```

Proposed pilot constraints are `u ∈ [−ln 4, ln 4]`, `v ∈ [−ln 10, ln 10]` and `S ∈ [0.01, 0.95]`. Set each w bound to `logit(S_limit) − logit(S₀)`. Store the ordered bounds once. Project Adam after each step, supply the bounds to L-BFGS-B and use them to decode BO and PSO proposals. These are engineering priors for concrete, separate from the mentor TX bounds. Check initialization against the control. Reject unsupported zero-conductivity or boundary-scattering priors for this parameterization or explicitly freeze the affected parameter. Freeze S if diffuse reflection is disabled. Keep the starting scene and actual learned values in the report.

### Gradient path and update

1. Factor TX construction and solver arguments out of [simulator.py](../src/simulator.py) for reuse. Keep the existing NumPy inference output. For training set [`RadioMapSolver.loop_mode = "evaluated"`](https://github.com/NVlabs/sionna-rt/blob/v2.2.0/src/sionna/rt/radio_map_solvers/radio_map_solver.py) on a dedicated solver. The default symbolic loop does not support automatic differentiation. Enable gradients on the latent variables and assign the resulting Dr.Jit expressions after every frequency reset.
2. Gather only the two faces per observed tile from [`MeshRadioMap.path_gain`](https://github.com/NVlabs/sionna-rt/blob/v2.2.0/src/sionna/rt/radio_map_solvers/mesh_radio_map.py). Implement the linear average, link budget, logarithm, floor, any pooling and loss with Dr.Jit operations. Keep the graph intact through `dr.backward(loss)`. Calling `.numpy()`, casting a learned value to a Python float or passing detached gains between processes breaks this path.
3. Sample a carrier uniformly, then a small TX batch with fit tiles. Sample TXs proportional to tile count or weight the batch to reproduce the carrier-balanced objective. Cycle through supported regions, including previously fitted links when groups overlap. Estimate the common fit objective `F` from §3, including the penalty once per update. Flag persistent large residuals and boundary saturation for geometry review. Freeze any exclusions from fit data for all five methods.
4. Start Adam at learning rate 0.01, β₁ = 0.9, β₂ = 0.999, ε = 1e−8. Use bias-corrected first and second moments. Check gradients for finiteness, clip global norm at 1, update and project, then clear the graph. Process the forward and backward pass in the same worker. If workers must restart, return only loss, gradient vector and diagnostics. The parent can own the Adam moments and step counter. Never combine gradients from different parameter versions.
5. Use the common validation schedule in §10 for benchmarking. For a standalone smoke run, evaluate validation `J` every ten updates on a fixed panel. Save the best checkpoint including step zero. Stop after three checks without a 0.05 dB improvement or at the configured limit. Begin with **60 total mini-batch updates** for the pilot. Scale toward the paper's 600 steps per cell only after measuring cost and useful validation progress. Record actual steps and support per cell.

**Gradient acceptance test.** Use an illuminated, reflected link in a synthetic one-wall scene and an independent LOS-only control. Verify the forward prediction matches the NumPy implementation to 0.001 dB on identical gains. Check each enabled latent's derivative against centered finite differences at several step sizes with matched seeds. For a smooth specular test require the same sign and ≤10% relative error above the noise floor. Expect near-zero sensitivity on the direct-only link. Check S separately with diffuse reflection and repeated seeds because interaction sampling can change. Verify a full update decreases a synthetic target error. Repeat the test on at least one supported Vienna group.

If a gradient is missing or dominated by sampling noise, stop that training profile and isolate the failing interaction. Test specular-only first, then diffuse and diffraction separately. A fallback for a small K is Adam driven by matched-seed centered numerical gradients, explicitly labeled `adam_fd` with 2 × 3K forward evaluations per step for three active properties. Report any frozen parameters or reduced physics. Only a verified automatic differentiation run counts as the primary Adam result.

## 7. Method C — L-BFGS-B

**What it does.** L-BFGS-B is a limited-memory optimizer for variables with lower and upper bounds. Suppose increasing a wall’s conductivity reduces the RSRP error. A gradient gives a local direction. L-BFGS-B also looks at how that slope changed after previous moves. It uses this estimate of curvature to scale the next move and tries step lengths that respect the physical limits. It is a local search, so its starting scene matters.

**Why test it here?** A four-group scene has at most 12 unknowns. A stable full-panel gradient may make a well-chosen step worth several ray traces. If random rays change the slope between evaluations, the estimated curvature becomes unreliable. This is the main risk to measure against Adam.

```mermaid
flowchart TD
    A["Start at the concrete prior"] --> B["Trace the fixed fit panel and compute loss and gradient"]
    B --> C{"Any useful downhill direction inside the bounds?"}
    C -->|No| D["Save the accepted state and stop reason"]
    C -->|Yes| E["Use recent changes in position and gradient to choose a direction"]
    E --> F["Try a feasible step with the same rays and links"]
    F --> G{"Line search accepts the step?"}
    G -->|Yes| H["Save the iterate and update curvature history"]
    H --> C
    G -->|Try another length| F
    G -->|Search failed or budget spent| D
```

### Reading the bound on a graph

Consider one normalized correction `x` between 0 and 1. In this **toy example** the loss is `f(x) = (x − 1.2)²`. Each bar shows the loss at a sampled position along this curve. Shorter is better.

```text
x        Toy loss   Each block is about 0.04
0.0        1.44     ████████████████████████████████████
0.2        1.00     █████████████████████████
0.4        0.64     ████████████████
0.6        0.36     █████████
0.8        0.16     ████
1.0        0.04     █  ← best allowed value
1.2        0.00        ← outside the physical range
```

At `x = 1` the slope is still −0.4, but moving farther right is forbidden. The **projected gradient** ignores that blocked direction and is zero here. In Vienna, log which properties hit their bounds. Repeated saturation warrants reviewing the prior, geometry and TX metadata before changing the limits.

### Implementation and failure handling

1. Add `src/materials/lbfgsb.py` using the repository’s SciPy dependency and [SciPy L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html). Pass `method="L-BFGS-B"`, `jac=True` and the ordered latent bounds to `scipy.optimize.minimize`. Supply a scalar fit loss and a matching flat float64 gradient from the same evaluation. Use §6’s verified Dr.Jit path. Leave gradients unclipped for the line search.
2. Evaluate the **entire fixed fit panel** at each trial point. Accumulate carrier and tile weighted gradients in small TX batches at identical parameters, add the penalty once and keep the ray seeds, TX order and batch boundaries fixed across the solve. Never resample an Adam mini-batch inside this callback.
3. Start with five saved curvature pairs, up to ten line-search steps per iteration and a projected-gradient tolerance of `1e-4` in latent coordinates. Log every attempted evaluation, the accepted iterates, projected-gradient norm, active bounds and solver message. Distinguish convergence, budget expiry and failed line searches.
4. Save only accepted iterates as eligible checkpoints. On an invalid gradient or exhausted search, keep the last valid iterate and flag the failure. Restarting SciPy from it rebuilds the curvature history. Label this a **warm restart** and retain the compute already spent.

## 8. Method D — Particle swarm optimization (PSO)

**What it does.** Each particle proposes a complete material assignment for every active building group. It remembers its own lowest fit loss and can move toward the best assignment found by anyone in the swarm. For example, two particles can test different conductivity and scattering values for the same façade. Neither particle represents a transmitter.

**Why test it here?** PSO only needs forward predictions. It remains available when reflections or scattering make derivatives unreliable. Its main cost is evaluating many complete scenes. With eight particles and eight TXs, one full generation needs 64 TX traces before any validation.

```mermaid
flowchart TD
    A["One prior and seven seeded alternatives"] --> B["Decode each particle into all building materials"]
    B --> C["Trace each scene on the same fit links"]
    C --> D["Update personal bests and the swarm best after all eight scores"]
    D --> E{"Stagnation or budget limit?"}
    E -->|Yes| F["Return the best feasible fit assignment"]
    E -->|No| G["Combine momentum, personal memory and swarm attraction"]
    G --> H["Limit speed and repair boundary crossings"]
    H --> B
```

### How one particle moves

Use the same toy curve as §7. This graph shows **one coordinate** of a particle during a later generation. The other coordinates follow the same rule with their own random draws.

```text
Normalized position
0.0       0.2       0.4       0.6       0.8       1.0
 |---------|---------|---------|---------|---------|
                x----p---->              g
                0.30      0.50           0.80
                now       next           swarm best
                     0.40 personal best
```

For a particle at `x = 0.30` with velocity `v = 0.10`, personal best `p = 0.40` and swarm best `g = 0.80`, take both random draws as 0.5. The proposed velocity is `0.07 + 0.07 + 0.35 = 0.49`. The speed limit reduces it to 0.20, so the particle moves to 0.50. Its toy loss falls from 0.81 to 0.49. It improves its personal best, while the swarm best stays at 0.80 with loss 0.16.

### Implementation and failure handling

Implement `src/materials/pso.py` following [Kennedy and Eberhart’s particle swarm](https://doi.org/10.1109/ICNN.1995.488968) with [Shi and Eberhart’s inertia term](https://doi.org/10.1109/ICEC.1998.699146). The coefficients below are pilot choices.

```text
z = lower + x * (upper - lower)                # decode each active latent
v = 0.7*v + 1.4*r1*(p - x) + 1.4*r2*(g - x)
v = clip(v, -0.20, 0.20)
x = clip(x + v, 0, 1)
```

1. Normalize each unfrozen latent to [0, 1]. Encode the actual zero-correction prior using its bounds. Initialize the other seven positions with seeded uniform draws and all velocities at zero. Set personal bests after scoring the initial population.
2. Draw independent uniform `r1, r2` in [0, 1] per coordinate, particle and generation. Zero outward velocity at a clamped boundary. Keep the same personal and swarm bests throughout a generation. Rank feasible states by full-panel fit loss, breaking ties by stable particle ID.
3. On one Colab GPU evaluate particles sequentially, batching only TXs that share a material state. Log rejected evaluations and charge retries. Invalid states cannot become bests. Fail the generation if no valid evaluation remains.
4. Save positions, velocities, bests, scores, random state, generation and completed particle IDs after each trace panel. Resume the pending generation without redrawing moves. Stop after three complete generations without a 0.01 dB fit improvement or at the compute cap. Do not update the swarm from a partial generation.

## 9. Method E — Hybrid PSO → Adam

**What it does.** PSO explores several plausible scenes. Adam starts from the best feasible one and adjusts individual properties using local gradients. A swarm can discover a promising combination far from concrete, while Adam can refine it without tracing eight competing scenes per update. The trade-off is less time for each phase.

```mermaid
flowchart TD
    A["Verify gradients and reserve one budget"] --> B["PSO explores with up to 60 percent"]
    B --> C["Save the best feasible fit vector from a complete generation"]
    C --> D["Decode the vector and check prediction parity"]
    D --> E{"Loss and gradients valid?"}
    E -->|No| F["Keep PSO for diagnosis and mark hybrid incomplete"]
    E -->|Yes| G["Start Adam with zero moments and step zero"]
    G --> H["Refine within the remaining allowance"]
    H --> I{"Does Adam improve validation over the handoff?"}
    I -->|Yes| J["Keep the best eligible Adam checkpoint"]
    I -->|No| K["Keep the swarm checkpoint"]
    J --> L["Apply the same control and coverage tests"]
    K --> L
```

### How the two phases share time

This is an **illustrative allocation** for a 1,000 GPU-second search allowance. Each block represents 50 GPU-seconds. The 60/40 split is a starting hypothesis. The actual number of updates depends on Colab timings.

```text
GPU-seconds     0          600     1,000
                |-----------|-------|
Hybrid          ████████████▓▓▓▓▓▓▓▓
                PSO 600     Adam 400
                ↑           ↑
                prior       handoff and parity check
```

**Worked selection example.** Suppose the handoff has validation MAE of 5.2 dB. Adam reaches 5.0 dB at a scheduled check and finishes at 5.4 dB. Keep the 5.0 dB state if it meets the coverage guard. If every Adam checkpoint scores at least 5.2 dB, retain the handoff. These numbers illustrate selection only. The outer holdout stays closed.

```text
Illustrative validation MAE (dB)       Lower is better
5.4 |                                  ●  final
5.3 |                              /
5.2 |  ●  handoff              /
5.1 |          \            /
5.0 |                  ●  selected
    +-------------------------------------
      60%             80%            100%   search budget used
```

### Implementation and failure handling

1. Add `src/materials/pso_adam.py` as a coordinator for §8 and §6. Estimate the cost of one generation and a backward pass in the smoke run. Require room for a complete swarm and at least one Adam update. Charge both phases, including handoff checks, to one budget.
2. At the 60% checkpoint (or earlier on swarm stagnation), save the swarm winner chosen by **fit loss**. Decode its normalized position to the ordered `u, v, w` vector. Compare per-band properties and full-panel predictions on identical seeds across the two forward paths before updating. Require the same bounds, frozen dimensions and group IDs. Fail parity if any matched prediction differs by more than the tolerance measured on repeat control traces. Record the handoff validation score once.
3. Initialize [Adam’s two moments](https://arxiv.org/abs/1412.6980) and step counter at zero. The handoff transfers material values only. Run the verified Adam update for at most the remaining 40%. Keep the handoff eligible at every subsequent validation comparison. Apply the common control test in §12 even if refinement helps.
4. Persist the phase, handoff hash, budget used, swarm state and Adam state. On interruption after the handoff, resume the saved phase. If parity or gradients fail, report a blocked hybrid and retain the swarm candidate for diagnosis. Exclude incomplete hybrids from successful comparisons.

## 10. Colab execution and recovery

Use a GPU runtime. Run the checkout on the VM's local disk and use mounted Drive for the dataset archive and completed checkpoints. [Colab resource limits](https://research.google.com/colaboratory/faq.html) vary, so size the experiment from a measured warm run. A notebook should orchestrate short CLI stages and display saved results. The training state must survive a kernel restart.

### Existing setup and baseline commands

Run from the repository root in a Colab Bash cell. The example assumes the project and the dataset ZIP have been staged. Substitute the actual archive path. [setup.sh](../setup.sh) can also fetch its configured archive if `--archive` is omitted. Use `--skip-data` only when all five files are already in the [documented raw layout](../README.md).

```bash
set -euo pipefail
cd /content/Telecom-Digital-Twin
nvidia-smi
df -h /content
bash setup.sh --skip-cloudflared --archive /content/drive/MyDrive/Vienna.zip
export LD_LIBRARY_PATH="/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
.venv/bin/python -m pip check
.venv/bin/python -c 'import sionna.rt, mitsuba as mi, drjit as dr; print(mi.variant()); assert dr.has_backend(dr.JitBackend.CUDA) and mi.variant().startswith("cuda_ad")'
bash run.sh --run-name vienna_mat_v1 --prepare --build-scene
VDT_BATCH_SIZE=4 bash run.sh --run-name vienna_mat_v1 --config outputs/runs/vienna_mat_v1/config_snapshot.yaml --simulate
```

Use the same `.venv/bin/python` for all subsequent commands. Add a materials-only dependency file with `scikit-learn==1.8.0` as a candidate pin, check resolution with the repository requirements and record the actual environment. Verify the GPU variant again inside workers. The first setup needs room for the archive, extraction, decompressed GeoTIFFs and processed data. If host RAM runs out in `_prepare_measurements`, filter Operator A and project parquet batches before concatenating the selected area. GPU batching will not address host RAM exhaustion.

### Proposed interface and starting profile

Add this optional block to the run YAML before snapshotting, or resolve these defaults in the materials CLI when opening a legacy snapshot. Save the resolved settings beside the split before fitting. The explicit CLI below opts in even when automatic pipeline execution is disabled. Changing scene, data, split or solver settings requires a fresh experiment identity.

```yaml
material_optimization:
  enabled: false
  tx_source: baseline
  seed: 42
  observations: {min_samples: 1, sensitivity_counts: [3, 20], radius_m: 100, validation_fraction: 0.20}
  selection: {mode: paths, max_groups: 4}
  search: {tx_per_earfcn: 2, batch_size: 1, samples_per_tx: 250000, max_depth: 3,
           diffuse_reflection: true, diffraction: false, edge_diffraction: false}
  benchmark: {gpu_seconds: null, wall_seconds: null, validate_at_pct: [0, 20, 40, 60, 80, 100]}
  bo: {warm_starts: 10, guided_trials: 15}
  bo_categorical: {categories: [concrete, brick, glass, marble], warm_starts: 10, trials: 25}
  adam: {learning_rate: 0.01, steps: 60, smoke_validate_every: 10, patience: 3}
  lbfgsb: {maxcor: 5, maxls: 10, gtol: 0.0001}
  pso: {particles: 8, inertia: 0.7, cognitive: 1.4, social: 1.4, vmax: 0.20,
        stagnation_generations: 3, min_delta_db: 0.01}
  pso_adam: {pso_fraction: 0.60, reset_moments: true}
```

```bash
# Proposed commands after implementing src/materials/ and the additional dependency file
.venv/bin/python -m pip install -r materials/requirements.txt
.venv/bin/python -m src.materials prepare --run-name vienna_mat_v1
.venv/bin/python -m src.materials smoke --run-name vienna_mat_v1
# Set both caps from the smoke timings and freeze the benchmark profile before fitting.
for method in bo adam lbfgsb pso pso_adam; do
  .venv/bin/python -m src.materials fit --run-name vienna_mat_v1 --method "$method" --resume
done
.venv/bin/python -m src.materials finalize --run-name vienna_mat_v1 --methods bo adam lbfgsb pso pso_adam
```

### Equal compute and validation opportunities

- **Smoke** — One supported TX, one group, one carrier, then an 801 MHz repeat. Verify reflected power changes, worker parity, the category library and the gradient tests. Measure cold start, synchronized warm forward and backward seconds, peak GPU memory and hit rates. If gradient verification fails, continue BO and PSO and record why the other three methods are blocked.
- **Budget** — The null caps above allow smoke testing only. Set positive GPU-second and wall-clock limits from the timings before freezing the benchmark snapshot. Give each method the same hardware class and limits. Charge all fit evaluations, line-search trials, backward passes, particles, handoff work and retries. Log CPU search and checkpoint overhead against wall time. Reserve the same separate validation and final-trace allowance for each method. Stop at the first limit. Log any overrun by an in-flight evaluation.
- **Checkpoints** — Validate the prior, then the latest eligible candidate at 20%, 40%, 60%, 80% and 100% of the search GPU budget. Use the best fit proposal from completed BO trials or complete PSO generations, the last accepted L-BFGS-B iterate and the current Adam vector. The hybrid handoff uses the 60% check even if swarm stagnation brings it forward. Record actual cost and keep the 40% refinement cap. Keep the lowest validation `J` across eligible checks, including any pre-handoff checks, subject to the coverage guard in §12. If an evaluation crosses several checkpoints, reuse its score once and mark skipped checks. Record early stops at actual cost.
- **Pilot** — For eight TXs and 250,000 rays per TX, one full candidate costs two million forward rays. The 25 BO proposals cost 50 million, one eight-particle generation costs 16 million and three L-BFGS-B evaluations cost six million plus backward work. Sixty single-TX Adam updates cost 15 million plus backward work. These estimates exclude controls, validation and retries. Recompute for the actual panel. At production fidelity, 237 TXs × two million rays require 474 million launched rays per full trace.
- **Scale** — Increase samples if hit coverage is poor. On GPU memory failure halve TX batch size and use isolated workers. A change in ray count, depth or interaction flags starts a new profile for every method. Repeat control checks before resuming a comparison.
- **Resume** — Write atomic local checkpoints after completed trials, updates, accepted iterates or particle panels. Mirror versioned bundles to Drive at validation and phase boundaries with checksums and a completion marker written last. Include the snapshot, input hashes, split, group map, environment, random states, consumed budgets, validation history, best state and method-specific state. BO needs the observation history and GP settings. Adam needs moments, step and sampler position. See §§7–9 for the other restart rules. Restore run-relative paths on a new VM and verify hashes before continuing.

### Extending the pilot across Vienna

For a larger run, build a fixed partition covering the supported footprints before training. Process groups in blocks of up to four, ordered by fit-set influence. Keep accepted values outside the current block fixed. Reset the optimizer state, including GP history, moments, curvature pairs or swarm memory, whenever active variables change. Re-score a common panel of earlier links alongside the new region, and compare the resulting full assignment with the previous incumbent on inner validation. Roll back a block that worsens the global validation score or breaches the coverage guard. Save the accepted group map and next block index. Stop when the queue or compute budget is exhausted and report the fraction of eligible tiles covered. Run a separate matched experiment for another study area.

## 11. Integration with simulation, What-If and the GUI

Use one material experiment per named run. Resolve all outputs under `cfg["paths"]["outputs_dir"]`. Use a different run name for another area, TX source or search profile. Keep implementation code in `src/materials/` and the plan, optional dependency file and future Colab notebook in the repository's `materials/` directory.

```text
outputs/runs/vienna_mat_v1/
  config_snapshot.yaml
  processed/  scene/  baseline/  calibrated/ (optional)
  materials/
    shared/        split.parquet, observations.parquet, groups.parquet, scene/, inputs.json
    control/       state.json, final/
    bo/            trials.jsonl, checkpoints/, state.json, final/
    adam/          steps.jsonl, checkpoints/, state.json, final/
    lbfgsb/        evaluations.jsonl, checkpoints/, state.json, final/
    pso/           generations.jsonl, checkpoints/, state.json, final/
    pso_adam/      generations.jsonl, handoff.json, steps.jsonl, checkpoints/, state.json, final/
    bo_categorical/  trials.jsonl, checkpoints/, state.json, final/ (optional)
    comparison.json, comparison.csv
```

`state.json` is the portable input to inference. Include a schema version, method, prior, ordered group IDs, category or latent values, resolved εr/σ/S per carrier, relative scene paths, scene and TX hashes, split ID, search settings and selected checkpoint. Keep runtime objects and absolute Colab paths out of it.

| Integration point | Required change |
|---|---|
| [config.py](../src/config.py), [run_setup.py](../src/run_setup.py) | Resolve the materials directory, validate optional settings and expose completed methods in saved-run summaries. On resume load the exact snapshot explicitly. Normal non-GUI setup can regenerate it from defaults. Check run-local scene and processed hashes because named runs can fall back to shared data. |
| `src/materials/__main__.py`, `scene.py`, `state.py` | Implement prepare, smoke, fit and finalize. Build and validate the sidecar, partition, carrier bindings and checkpoints. Refuse a mismatched group map or partial run. Keep the materials package import lightweight for CPU tests. |
| [simulator.py](../src/simulator.py), [rf_model.py](../src/rf_model.py) | Add optional explicit state and scene arguments through `run_simulation`, `load_simulation_context`, `trace_cells_for_earfcn` and isolated EARFCN workers. Pass a read-only state path and snapshot to child processes, including adaptive retries. An in-memory parent config edit alone is lost when workers call `load_config()`. Include the state hash and actual per-band values in `sim_summary.json`. |
| [validate.py](../src/validate.py), [plots.py](../src/plots.py) | Run `run_simulation(save_dir=method_final, cells_df_override=frozen_cells, …)`, then `run_validation(sim_dir=method_final, …)`. Keep the existing manifest, per-EARFCN NPY files, metrics, maps, sector CSV and five plots. Add a split-aware paired report separately. Mark a result complete only after all files pass shape and hash checks. |
| [whatif.py](../src/whatif.py), [retrace_worker.py](../src/retrace_worker.py) | Load the selected base's state for both in-process and subprocess retracing. Power and outage edits reuse that base's gains. Geometry edits re-trace affected TXs with its frozen materials. A changed material assignment invalidates the whole gain cache. Include the state hash and source in exports and isolate same-named scenarios by source. |
| [app.py](../src/app.py), [app.js](../web/app.js), [index.html](../web/index.html) | Expose completed `materials_<method>` sources from a registry of `bo`, `adam`, `lbfgsb`, `pso`, `pso_adam` and optional `bo_categorical`. Add these sources to discovery, selection, results, heatmap, compare and plot allowlists. Replace binary baseline/calibrated UI choices with a source list from the API. Preserve the current default and prevent fallback when a requested material source is missing. Clear KPI and scenario caches on state changes. Display the method, TX source, hit rate, held-out MAE and run cost. Keep the aggregate display mesh. |
| [run.sh](../run.sh), [run.ps1](../run.ps1), pipeline studio | After CLI validation add opt-in stages via `_PIPELINE_STAGE_MAP` and the stage checkboxes. Preserve the optional YAML block through studio edits. Avoid automatic training in existing `--all` runs. Resume explicitly on retry. Colab can complete all work without a GUI server or public tunnel. |

## 12. Decide whether the fitted scene is worth using

1. **Before fitting**, compare the partition control with the unchanged baseline on a fixed fit panel. Use identical seeds, TX ordering, batch boundaries and RT options. Establish repeatability with repeated control traces. Investigate changes beyond measurement noise in the face mapping, hit rate or paired RSRP before optimizing.
2. **Before unlocking holdout**, re-score each finalist and control on the same inner validation panel at production fidelity. Use the active snapshot, including diffraction and edge diffraction. The default is 2,000,000 samples per TX, depth 5 and seed 42. Repeat with a second fixed seed to expose unstable gains. A proposed selection rule requires at least 0.2 dB lower validation `J` than control on average, improvement on both seeds and at most a 1 percentage point drop in hit rate. Record the rule in advance. Select the qualifying method with the lowest mean validation `J`. Break ties by lower GPU cost. If none qualifies, retain the control and report all outcomes.
3. **After locking choices**, generate final maps for every cell on EARFCNs 6250, 1700, 1871 and 2850 in the default run. Evaluate the outer holdout once for all locked methods. Report paired differences on identical scanner rows, valid-pair intersection, lost and recovered links, MAE, RMSE, bias, correlation, P90 absolute error and sample counts per carrier. Use a paired bootstrap over 50 m blocks for uncertainty. Show both the whole area and the active area, defined before fitting as tiles whose centers are within 100 m of an active footprint. Mark unsupported carriers or empty splits explicitly.
4. **Check downstream effects** with the existing Tier 2 scanner and phone reports, composite outdoor hit rate, best-server RSRP and per-EARFCN co-channel SINR. Keep full-dataset metrics separate from holdout metrics. Compare runtime, peak memory, failed trials and seed variability. Report inconclusive or negative results without retuning on holdout. Use the README’s historical results for context and recompute the baseline for each experiment.

### What the benchmark should show

Use three paired optimizer seeds when affordable. Pair the data, ray seeds and TX order across methods within each repeat. Mark smaller studies exploratory. Keep the categorical comparison separate.

| Question | Graph or statistic to generate from the run logs |
|---|---|
| Which method predicts best? | Plot paired holdout `J` differences versus the control with 95% spatial bootstrap intervals, per carrier and overall. |
| Which converges sooner? | Plot best eligible validation `J` against cumulative GPU-seconds at the common checks. Show the hybrid handoff and actual stop times. Report time to the 0.2 dB improvement threshold or “not reached”. |
| Which costs less? | Show median and spread of wall time, GPU-seconds, forward rays, backward passes, retries, peak memory and dB gained per 100 GPU-seconds. Report failed or incomplete runs separately. |
| Did combining methods help? | Compare hybrid with full-budget PSO and Adam and with its own saved handoff. Count how often Adam refinement was kept. |

## 13. Implementation order and acceptance tests

| Milestone | Deliverable | Exit test |
|---|---|---|
| 1. Data and physics | Observation builder, fixed splits, scoring and one-wall AD probe | No block leakage or ambiguous TX joins. A missing ray cannot remove a row. Two-face averaging and dBm gradients agree with analytic fixtures. |
| 2. Scene and workers | Building index, partition control, state round trip | Face conservation, roof clearance, no parameter bleed across groups or carriers, 801 MHz round trip, identical parent and worker material hashes. |
| 3. BO | Continuous and categorical GP/EI searches and trial logs | Toy optimum recovered by exhaustive mode. EI favors lower losses. No duplicate trials. Resume produces the same next suggestion. |
| 4. Adam | Verified gradients, bounded updates, checkpoints | Reflected target loss decreases, LOS control stays insensitive, enabled gradients pass checks, resumed moments reproduce the next step within tolerance. |
| 5. L-BFGS-B | Full-panel gradient and bounded search | Recover the §7 boundary optimum with a near-zero projected gradient. Reject invalid steps, count line-search calls and flag a warm restart. |
| 6. PSO | Synchronous population and bounded moves | Reproduce the §8 move. Exercise both bounds. Best fit loss never increases. Resuming mid-generation gives the same next population. |
| 7. Hybrid | Handoff and phase-aware recovery | Decode the same per-band scene, reset both moments, respect the single cap and retain the handoff on regression. A failed parity check blocks refinement. |
| 8. Colab pilot | Five independent fits, full-fidelity reruns and paired report | Restore a checkpoint in a fresh process. Cache loader reads each final directory. All four carriers have explicit counts and the original baseline is unchanged. |
| 9. Application | Source switch, comparison, export and selective retrace | No-op matches selected base. Power edits stay instant. A geometry edit matches a direct trace under the same material state. Switching back restores baseline. |

Add CPU fixtures in `tests/test_materials_*.py` and separate GPU integration tests for solver and worker behavior. Run the existing physics, named-run, What-If and API regression suites with their required data. The current API tests assume the populated default Westbahnhof baseline and calibrated caches. A named Colab pilot alone does not provide those fixtures.
