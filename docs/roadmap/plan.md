# Radio network digital twin

**Implementation roadmap · Vienna LTE · Colab first**

Build a twin that answers two separate questions. **Calibration** asks how accurately the model predicts the network that exists. **Planning** asks which affordable network changes meet a coverage target without degrading nearby service. Freeze the calibrated environment before searching for network changes.

```mermaid
flowchart TD
    A["Vienna scanner logs, terrain and cell metadata"] --> B["Reproduce the LTE baseline"]
    B --> C["Material properties"]
    B --> D["Ray-tracing settings"]
    B --> E["Building and antenna inputs"]
    C --> F["Joint calibration on fit blocks"]
    D --> F
    E --> F
    F --> G["Compare with the control on validation blocks"]
    G --> H["Lock finalists and test on unseen blocks"]
    H --> I["Freeze the accepted twin or keep the control"]
    I --> J["Search for low-cost RSRP and SINR improvements"]
    J --> K["Verify neighboring coverage and replay changes"]
    K --> L["2D and 3D maps, reports and reviewed recommendations"]
```

## Contents

- **Evidence and calibration** — [Vienna data](#what-the-vienna-data-supports) · [Five optimizers](#five-ways-to-calibrate-materials) · [Ray tracing](#calibrate-the-ray-tracer) · [Inputs](#calibrate-uncertain-inputs) · [Joint validation](#joint-calibration-and-validation)
- **Network planning** — [RSRP targets](#plan-coverage-changes-from-a-target) · [SINR and interference](#add-interference-and-sinr-targets)
- **Delivery** — [Architecture](#platform-architecture) · [Colab and production](#compute-reliability-and-release) · [Four-week schedule](#parallel-delivery-over-four-weeks)
- **Expansion** — [Agentic AI and 5G/6G](#from-a-pilot-to-an-ai-assisted-platform) · [Data and references](#evidence-and-reproduction-notes)

## What we can deliver

| Horizon | Deliverable | Evidence required |
|---|---|---|
| Two weeks | Reproducible calibration demonstrator for Westbahnhof | Baseline replay, five optimizer implementations tested on small fixtures, measured pilot comparisons and explicit failures |
| Four weeks | Conditional private planning pilot for multiple Vienna windows | Validated models, constrained recommendations, isolated jobs, a recovery drill and repeatable installation |
| Production | Multi-user platform with monitored operations | Independent map tests, agreed service and security targets, capacity tests, release review and successful rollback |
| Further research | NR validation, 6G scenarios and an AI workflow assistant | Technology-specific measurements, reproducible comparisons and bounded access |

The starting point is repository revision `2a8a383`. It already has a terrain-aware LTE simulator, named runs, bounded transmitter calibration, a What-If engine and a FastAPI/Three.js application. The current model covers Operator A on four LTE carriers. Its 4 × 4 km simulation domain surrounds a 2 × 2 km evaluation area.

**First decision.** Complete the shared measurement and simulation checks before expanding the optimizer budget. A cheaper algorithm cannot correct a biased sample set. The Vienna measurement audit below changes the first experiment.

All budgets and thresholds below are proposals unless labeled as measured or existing.

## What the Vienna data supports

A read-only check of the local drive-test data found **237 eligible LTE cells** and **13,690 fit groups** in the default window. A group here means one transmitting cell on one carrier observed in one 10 m tile. The separate building groups used by the optimizers describe geometry.

### How the sample threshold changes the experiment

```text
Min.  Share retained                          Groups    Share
  1   ████████████████████████████████████████ 13,690  100.00%
  2   ███████▍                                  2,520   18.41%
  3   ██▏                                         743    5.43%
  5   ▊                                           249    1.82%
 10   ▏                                            65    0.47%
 20   ·                                             7    0.05%
```

The bars show the fraction retained on a linear scale. A dot marks the smallest nonzero count. These counts measure data availability. Prediction accuracy requires a separate experiment.

<details>
<summary>View the occupied 50 m blocks in the 2 km × 2 km Westbahnhof window</summary>

Each character represents one 50 m block. North is at the top and east is to the right. The map shows which areas contributed observations to development. A dot indicates an unobserved or held-out location. It gives no information about signal strength.

```text
    F = 634 fit blocks    V = 137 validation blocks
    · = unobserved or held out

                      North
    ····V··FVF·F·F·V·FV··F·F·FFV·FFF·FV····F
    F···F···F·FFFVVFV·FVF·F·F·FFFFFF·FF·V··F
    ·F·V···F···F·F·FF·VFVFV·FF·FF····VVF···F
    F··F·FF·F·F·F·F··F···FFFF··FF·F·FFFF··F·
    VFFF·FF··F··VFFF···VF····FFVF·FVFF·F···F
    ···FFFFVF··VF·V·F·VFFFFF·VF·F·F·F·F··FFV
    ·········F·FFF·FV·F···F·FF·FF··F····FF··
    ·F·FF·F·····VFF·F·V·FF····FFFVV·FF·FF·F·
    ·FVF·F············FFFF·FF·F··F·FFFVF··F·
    ·F···F············V·F·FF·FFFFF··F·FV··FF
    FF·F·F·············F·F·F·F·F·V····FFV···
    F·FV···············VVFF··FF····F··F·F···
    F··F·F············FF·F····FF···F···F·FF·
    FVFF··············V··FVF·F·····F·FVFFV··
    VF·FFVF·············FF············F··F··
    F··FVFF···········FFFFFFF···F·······FFVF
    FFFV···VFF········F··F·FVF··V··FFFV··F·F
    ·FFFF·FVV·FFF·F···FFF··FFF···FVF····FFFF
    ·FFV·FF···F·FF·F·FF··VFV·F·VFFF···VF·FFF
    ·FF·FFV·FF··F··FV·FVFVF·FF·F··FFF··F·FF·
    FF·F·F··V····F·FFFF·FVFV·F·FFFF····FVVFF
    F·FFFVFF·FFFV··FF··FFFF·F·F·VV·······FFV
    FF·FF·FF·FFFFF·F·F·V·F·F·F··F·FF·F··F··F
    FFF·FFF··F······VFFFV··FFF··FFF·F·F·F·FF
    FF·F·F·V·F······F·FFFF··F····F···FFFFVVV
    ·F··FFFFF···F···V··VF·F·V·V··F·FFV····VF
    ··F·FF·F·F··FF··FF·F·F·FF······V········
    ·FV·FF·F·VF·F·F·FV··V·FF···FF··········F
    FF·F·F·····FFFFF····VFFFFF·V······FF···F
    ··F···F·F·F·FFFFVFV··FVFFF·············F
    FFFF··F·F·FFF·FFFV··FF····V·FFFFFF·FFFVF
    ·FFV···FF·····F··FFFF·······F·F···F·FFFV
    ····F···VF·F·FFV··F········F··F···F·F·F·
    FFFFF··V·FFF··V·F·········F·FF··FFF·F··F
    VVFFFVFF·FF·FFF···········F·V·FFFVF···FF
    ·F·FF·FFFF·FF········FF·F······V·F··V·VV
    ·FVF·V··FVF·······FF··F·VVFFFF·F··FF·VVF
    ·····FF·F········FFVFFV·V·VVV·VFF·F··VFF
    ·····F·FF·····FFFF·F·F·F·VFFVFF·FF·FF·F·
    ··F··F··FFFF··FVF·····FFFF··FFF··F···FF·
                      South
```

</details>

### Adapt the regional calibration paper

The urban RIS paper [2] averages regions with at least 20 samples. Applying that threshold separately to each Vienna cell and tile leaves **seven fit groups and eight validation groups**. EARFCN 2850 contributes zero fit groups at that threshold. Even pooling within 20 m tiles while respecting split boundaries leaves only ten fit groups.

Use all occupied 10 m link tiles for the main experiment. Average deduplicated RSRP readings in dBm per link tile, weight tiles equally within a carrier and give carriers equal weight. Keep an independent raw-row score. Report sensitivity at minimum counts of 3 and 20, including unsupported carriers. This supersedes the initial 20-reading default in the [materials pilot](../../materials/plan.md).

| EARFCN | Frequency | Eligible transmitters | Fit groups | Validation groups |
|---|---:|---:|---:|---:|
| 6250 | 801.0 MHz | 56 | 4,504 | 1,011 |
| 1700 | 1855.0 MHz | 64 | 3,577 | 850 |
| 1871 | 1872.1 MHz | 65 | 5,003 | 1,062 |
| 2850 | 2630.0 MHz | 52 | 606 | 140 |

**Spatial protocol.** Split before aggregation. Preserve the repository’s 50 m block holdout. Divide the remaining blocks into fit and validation sets with a second deterministic hash. Target shares are about 56%, 14% and 30% of blocks. All visits, cells and frequencies at a block stay together. The audit counted 18,386 fit and 4,177 validation readings. It did not score the holdout. See the [reproduction notes](#evidence-and-reproduction-notes) for the exact filters and split.

## Five ways to calibrate materials

The current scene uses one material for all buildings. Retain extrusion IDs, footprints and face ranges during scene construction. Select four groups using fit-only links, proximity within 100 m and reflected path contribution [1, 2]. Export separate meshes for those groups and a fixed remainder. Re-trace the split scene with identical concrete properties to check that partitioning alone preserves predictions.

### How the five optimizers use the same simulation

```mermaid
flowchart TD
    S["Shared bounds, training links and compute budget"] --> A["Adam"]
    S --> B["Bayesian optimization"]
    S --> C["L-BFGS-B"]
    S --> D["Particle swarm"]
    S --> E["Hybrid PSO then Adam"]
    A --> F["Sionna RT on the same transmitter panel"]
    B --> F
    C --> F
    D --> F
    E --> F
    F --> G["Compare predicted and measured RSRP"]
    G --> H["Return loss and gradients where needed"]
    H --> I["Update each method independently until its budget expires"]
    I --> J["Compare validation error, speed and compute cost"]
```

### Make the comparison fair

Learn three bounded corrections per group. Relative permittivity affects reflection, conductivity affects electrical losses, and scattering controls diffuse redistribution. Share corrections across carriers while preserving the frequency-dependent material curves. Four groups give **12 continuous variables**. Start every method from the same prior with a common feasible domain.

| Method | Update rule | Pilot configuration and failure check |
|---|---|---|
| Adam | Use gradients and running estimates of their mean and scale. | Start at learning rate 0.01. Try up to 60 updates, validate every 10. Reject detached or unstable gradients. |
| Bayesian optimization | Fit a Gaussian process to observed losses. Choose the next point using expected improvement for minimization. | Use bounded continuous corrections for the five-way comparison. Begin with 10 space-filling trials, then 15 guided trials. Check for duplicates. |
| L-BFGS-B | Estimate local curvature from recent gradients. Take a bounded line-search step. | Fix the same sample panel and ray seeds through every line search. Count all evaluations. Record projected gradient and failed searches. |
| Particle swarm (PSO) | Each candidate follows its own best position and the swarm’s best. | Start with eight particles including the prior. Bound velocity and repair out-of-range moves. Stop at budget or stagnation. |
| PSO → Adam | Explore with PSO, then refine its best feasible training candidate using Adam. | Reserve 60% of the same compute cap for PSO. Start fresh Adam moments. Keep the swarm result if refinement regresses on validation. |

**Separate paper comparison.** Preserve oneTwin’s categorical BO [1] with concrete, brick, glass and marble. Four labels across four groups produce 256 assignments. Evaluate 10 random and 15 guided proposals plus the control. Its search space differs from the continuous benchmark. Report the distinction whenever comparing results.

**Gradient test.** Keep the Sionna RT 2.2.0 solver in evaluated mode and use Dr.Jit through face averaging, power conversion and loss. Convert to NumPy only after differentiation. Test a reflected path against finite differences and a direct path for near-zero material sensitivity. Check diffuse scattering separately. If these tests fail, continue BO and PSO and flag the three gradient-dependent runs as blocked or explicitly numerical.

## Calibrate the ray tracer

The simulator controls how precisely we calculate propagation. More rays can reduce sampling error, while deeper paths and extra interactions change the modeled physics. Select the fastest tested configuration that preserves predictive quality.

### Ray budget for one simulation pass

```text
Transmitters × rays each                  Primary rays
  8 × 250,000      ▏                          2 million
  8 × 2,000,000    █▎                        16 million
237 × 500,000      ██████████               118.5 million
237 × 2,000,000    ████████████████████████████████████████  474 million
```

The full reference pass launches **237 times** as many primary rays as the eight-transmitter pilot at 250,000 rays each. Runtime also depends on interactions, gradient calculations, memory pressure and retries. Measure it on the assigned Colab GPU.

### Screen settings in stages

| Factor | Proposed levels | What to check |
|---|---|---|
| Rays per TX | 250k, 500k, 1M, 2M, then 3M for a stability check | Miss rate, seed variance, time, memory |
| Maximum depth | 2, 3, 5, optionally 7 | Benefit on obstructed links and near boundaries |
| Reflection and scattering | LOS control, specular, specular plus diffuse | Change in bias and the number of illuminated tiles |
| Diffraction and refraction | Diffraction off/on, edge effects with diffraction, refraction off/on | Corner and shadow errors, memory, valid flag combinations |
| Measurement grid | 20 m, 10 m, 5 m | Grid bias and cost against fixed scanner coordinates |

1. **Reproduce the reference.** The default uses two million rays per transmitter, depth 5, 10 m resolution, specular and diffuse reflection, diffraction and edge diffraction, with refraction off. Keep this profile as the common final reference.
2. **Screen about 12 profiles** on up to two fit-supported TXs per carrier, with materials and deployment fixed. Include the reference and a cheap profile. Vary one factor first, then test interactions such as ray count × grid size and depth × diffraction. Use valid configurations only.
3. **Keep two to four candidates** on the accuracy–runtime frontier. Recheck their rankings with multiple matched seeds and at least one alternative material state. Report the cost of each solver profile separately from optimizer costs.

Rebuild the measurement surface and verify its face count whenever resolution changes. Sample every profile at the same reference locations and evaluate area coverage on a common, fixed outdoor grid. Never let a coarser grid remove difficult locations from the score. Treat a worker retry with fewer rays as a different profile.

## Calibrate uncertain inputs

The deployment metadata is inferred. A wrong rooftop height, antenna orientation or building boundary can create an error that material fitting would otherwise absorb. Start with a sensitivity study and fit only variables the data can distinguish.

| Parameter | Initial policy | Implementation and evidence |
|---|---|---|
| Building height | Use a surveyed uncertainty interval where available. Otherwise lock the production value. | Perturb coherent roof groups in a labeled sensitivity run. Rebuild meshes, verify terrain anchoring and TX clearance. |
| Footprint and geometry | Require map-quality evidence and valid topology. | Test small rigid shifts before local shape edits. Reject overlap, self-intersection or a transmitter trapped inside a mesh. |
| Antenna height | Existing bound ±2 m | Preserve at least 1.5 m roof clearance and shared mounting constraints. |
| Azimuth | Existing bound ±25° | Rotate an entire physical sector, wrap angles and preserve shared carrier orientations. |
| Electrical tilt | Existing bound ±2° | Initially vary one effective tilt. Validate electrical steering independently before claiming a physical control. |
| Mechanical tilt | Locked until physical bounds are supplied | Implement panel rotation separately from electrical steering. Couple carriers that share a mount. |
| Reference-signal power | Existing bound ±2 dBm | Apply per cell in the link budget, preserve total-power and feeder constraints. Do not add array gain twice. |
| Antenna characteristics | Manufacturer-supported patterns and discrete array configurations | Check boresight, gain, beamwidth, polarization and sidelobes against references before fitting. |

### Resolve the tilt ambiguity first

Today `whatif.py` adds electrical and mechanical tilt, and `simulator.py` rotates the antenna by that sum. A 1° electrical increase and a 1° mechanical decrease therefore cancel. No optimizer can uniquely separate these controls in that model.

Keep mechanical tilt fixed in the first demonstration. Label the simulated edit as an effective tilt proxy. Then implement physical panel rotation and electrical array weights as separate operations. Verify elevation cuts, boresight, sidelobes and frequency response. Compare their sensitivities on measured links. If the measurements cannot distinguish the effects, retain one control.

**Search sequence.** Run small paired perturbations on fit blocks. Flag correlated or weakly supported variables. Fit sector orientation and antenna height, then bounded cell power, then evidenced building adjustments. Anchor every cumulative change to the original metadata. Require approval for any new uncertainty bounds. Re-trace geometry changes and reuse cached gains for power-only changes.

## Joint calibration and validation

Minimize prediction error under physical and compute constraints. The search can establish the best validated configuration among those tested. It cannot prove a global minimum for a noisy, mixed discrete and continuous problem.

```mermaid
flowchart TD
    A["Choose one shortlisted solver profile"] --> B["Load the best feasible state"]
    B --> C["Fit antenna and building inputs within bounds"]
    C --> D["Fit materials with the updated inputs frozen"]
    D --> E{"Physical checks pass and validation improves?"}
    E -->|Yes| F["Save candidate and validation record"]
    E -->|No| G["Restore the previous state"]
    G --> H{"Budget and cycles remaining?"}
    F --> H
    H -->|Yes| B
    H -->|No| I{"Another shortlisted profile?"}
    I -->|Yes| A
    I -->|No| J["Compare finalists at full fidelity with matched seeds"]
    J --> K["Lock choices and evaluate the holdout once"]
```

### One protocol for every candidate

For a fixed link, average the two mesh-face gains in linear units, then convert received power to dBm with the cell’s conducted RS power and feeder loss. Apply the existing measured threshold of −125 dBm. Count zero-gain predictions at the −135 dBm scoring floor. Reject negative or nonfinite gains. Report the actual hit rate separately.

**Fit loss.** Let e be predicted minus measured tile RSRP in dB. Average `sqrt(e² + 1) − 1` within each carrier, then across carriers. Add a declared penalty for normalized changes from the prior. Start at 0.01 dB times the mean squared normalized change. Use the same objective and observation weights for all five methods. Freeze unsupported variables rather than fitting noise.

**Model selection.** Score unpenalized carrier-balanced mean absolute error (MAE) on validation blocks at fixed checkpoints. Cap the joint run at three alternating cycles per shortlisted profile. Restore the best feasible state when a cycle regresses. Stop after two cycles gaining less than 0.05 dB or when the total budget runs out.

**Attribution.** Compare the original baseline, unchanged partition control, RT-only, input-only, material-only, input plus material and joint fits. Refit the existing TX calibration on fit blocks only, including its power stage. The current 70% fit would use inner validation data. Re-evaluate frozen physical settings using the common full solver and also report the chosen deployment profile.

### Proposed evidence threshold

Require ≥0.2 dB lower validation MAE than the matched control on average, improvement on both confirmation seeds, ≤1 percentage point lower link hit rate and zero physical violations. Lock finalists before one holdout evaluation. Report paired differences with a 95% interval from resampling 50 m blocks, by carrier and area, plus raw-row MAE, RMSE, bias, correlation, P90 error and missed links. If the interval includes zero, label the improvement inconclusive. Keep the control available.

## Plan coverage changes from a target

Reference signal received power (RSRP) measures signal strength. The planner takes a geographical polygon, a minimum RSRP, a required area percentage, a list of allowed edits and an explicit cost policy. It returns a replayable change list and the predicted impact on nearby cells.

### Example request and decision

> Cover at least 95% of the outdoor area at −95 dBm or better. Try electrical tilt first, keep transmit power and site locations locked, allow azimuth only if needed and protect neighboring coverage.

Clip an independent outdoor grid to the polygon. Weight each pixel by its outdoor intersection area. Keep the denominator fixed for every candidate. Recompute the strongest eligible serving cell after edits. Unlit pixels count as failures. Reject empty polygons and areas with insufficient simulation margins.

```mermaid
flowchart TD
    A["Target area, coverage goal, locks and costs"] --> B["Check the unchanged network"]
    B --> C{"Meets all requirements?"}
    C -->|Yes| D["Recommend no change"]
    C -->|No| E["Try allowed changes in priority order"]
    E --> F["Recompute received power and interference"]
    F --> G{"Meets target and protects neighbors?"}
    G -->|Yes| H["Keep the least costly feasible plan seen"]
    G -->|No| I["Record the failed constraint"]
    H --> J{"Search complete?"}
    I --> J
    J -->|No| E
    J -->|Yes| K["Replay finalists at full settings"]
    K --> L["Return verified changes or explain the remaining gap"]
```

| Illustrative alternative | Area at or above −95 dBm | Worst neighbor coverage loss | Decision |
|---|---:|---:|---|
| No change | 92.0% | 0.0 percentage points | Below 95% target |
| Tilt only | 95.4% | 0.4 percentage points | Meets both constraints |
| Tilt and azimuth | 97.1% | 1.6 percentage points | Exceeds 1-point neighbor limit |

**Why tilt wins in this example.** It reaches the target within the neighbor limit. Extra coverage inside the polygon cannot compensate for a failed neighbor constraint.

### Implement the search

1. Freeze the calibrated scene, baseline neighbor footprints, editable sectors, hardware limits, step sizes and budget. Check the no-change plan first. Calibration bounds describe uncertainty. Obtain separate allowed operating ranges for planning.
2. Rank sectors by baseline signal in weak tiles and test small legal perturbations. Reuse `WhatIfEngine.evaluate`. Use cached power changes and selective geometric re-traces. Search a discrete neighborhood before escalating to a constrained GP or PSO for larger spaces.
3. Enforce locks and priorities before scoring. A strict priority opens the next edit class only after the cheaper class has been searched. Soft preferences use `cost = site visits + Σ weight × |change| / allowed step`. Count a shared visit once. Among feasible plans choose the least costly, breaking ties by coverage margin.
4. Recheck the applied values after any clipping, full re-trace and seed changes. Return the actual edits, area maps, neighbor deltas, cost and rollback values. If no tested plan qualifies, report unmet constraints and the closest verified alternatives without silently relaxing any lock.

## Add interference and SINR targets

Signal-to-interference-plus-noise ratio (SINR) asks whether the intended signal is usable in the presence of other transmitters and noise. A stronger serving signal can still produce worse service if competing signals grow faster.

```mermaid
flowchart LR
    S["Serving cell"] --> P["Useful received power"]
    A["Other cells on the same carrier"] --> I["Sum interference in mW"]
    I --> D["Interference plus noise"]
    N["Receiver noise"] --> D
    P --> R["Divide useful power by interference plus noise"]
    D --> R
    R --> Q["SINR in dB"]
```

| Illustrative link | Serving power | Combined interference and noise | SINR |
|---|---:|---:|---:|
| Before | −90 dBm | −100 dBm | 10 dB |
| After | −87 dBm | −92 dBm | 5 dB |

The useful signal gains 3 dB while interference plus noise rises by 8 dB. The resulting 5 dB drop in SINR explains why a planner must check both metrics.

### Extend the existing KPI engine

The project already sums received powers on each EARFCN in linear milliwatts. Its default assumes fully active co-channel cells, chooses the strongest RSRP server and uses a −125 dBm noise floor per 15 kHz subcarrier. Preserve that as a named reference scenario. Keep unbounded numerical SINR for scoring. Apply the existing −15 to 30 dB clipping only for display.

For serving cell s and pixel i, use `SINR = P(s,i) / (N + Σ load(j) × P(j,i))`. Include enabled co-channel interferers j other than s. Define the power and noise over the same bandwidth. Convert the ratio to dB after summation. Recompute association after every edit. If load measurements are unavailable, report sensitivity scenarios and state the assumptions.

### Demand joint service on the same pixels

A polygon with 95% RSRP coverage and 95% SINR coverage can have only 90% meeting both. For a combined request, count a pixel only if its own serving link satisfies **both** thresholds, for example RSRP ≥−95 dBm and SINR ≥5 dB. Apply the target to their weighted intersection. Return separate coverage figures and the joint figure.

Protect each original neighbor footprint, including edited sites, and an external buffer. Proposed guardrails are ≤1 percentage point coverage loss and ≤0.5 dB loss in fifth-percentile SINR on each footprint. Track lost service explicitly. Use a fixed declared outage value for percentile comparisons and report outage area separately. Show cost versus joint coverage for feasible alternatives.

**Validation requirement.** Match scanner `cinr_db` to the same measured cell, frequency and location. Verify definitions, bandwidth, reference resources, association and loading. Evaluate phone `sinr_db` separately. If these quantities are not comparable, label output as simulated SINR and withhold claims of validated SINR improvement. Check equal co-channel powers with negligible noise (approximately 0 dB), separate carriers, all-off, changed server and missing edge interferers.

## Platform architecture

Keep the numerical code callable from a Colab notebook or a worker. Move each user's selected map, job and scenario out of the shared application state. A fresh deployment must accept its first job with no pre-existing simulation files.

```mermaid
flowchart TD
    U["2D maps, 3D scene and experiment dashboard"] --> A["FastAPI with project-scoped access"]
    A --> M["Versioned map registry"]
    A --> Q["Persistent run database and job queue"]
    M --> W["Worker loads approved data and run manifest"]
    Q --> W
    W --> G["Isolated GPU workers"]
    G --> V["Validate outputs and verify checksums"]
    V --> S["Versioned artifacts and reports"]
    S --> A
    G --> T["Progress, resource use and failures"]
    T --> Q
    T --> U
```

**Colab equivalent** — The notebook submits the same jobs to a local queue. One GPU processes them in order. Each completed checkpoint is copied to Drive.

### Interfaces and responsibilities

| Component | Implementation contract |
|---|---|
| Map registry | Store map ID, revision, CRS, height datum, terrain, footprints, measurement schema, rights, validity dates and hashes. Validate units and bounds. Prevent silent fallback to a shared scene. |
| Engine | Keep `prepare_data`, `area_crop`, `build_scene`, `rf_model` and `simulator`. Add explicit scene, parameter and fidelity arguments for all workers. Reapply material values after carrier frequency callbacks. |
| Calibration | Add `src/calibration/` for splits, scorer, constrained variables and optimizer adapters. Reuse `src/materials/` for group bindings, Dr.Jit and portable state. Extend `calibrate.py` with a fit mask. |
| Planner | Add `src/planning/` for polygons, allowed actions, costs, locks and feasibility. Extend `whatif.py`, `retrace_worker.py` and `kpi_engine.py`. Cache by verified input identity. |
| API and storage | FastAPI, durable job database, queue and versioned artifact storage. Scope every request by project, map, run and scenario. Support submit, inspect, cancel, resume, compare and export. Return immutable IDs. |
| Experience | Link 2D tiles and 3D terrain to a shared selection. Overlay measured, baseline, calibrated and proposed maps. Include before/after deltas, convergence, costs, warnings, experiment history and downloadable reports. |

**State contract.** A run manifest pins code, dependency versions, input hashes, calibration split, scene, cell order, four-carrier material values, RF settings, seeds, hardware and actual solver options. Write per-carrier gains, transmitter manifest, metrics, masks, plots and report to a new run directory. Publish a complete result only after checksum, schema and dimension checks. A changed material state invalidates every affected map cache.

## Compute, reliability and release

### Start with a measured Colab budget

Use one local job executor per GPU, the repository’s isolated Python environment and pinned RT stack. Verify GPU mode, data schema and free disk before work. Stage large rasters on VM storage. Use Drive for versioned checkpoints and reports. The five raw inputs are omitted from Git. Verify hashes after staging the spreadsheet, scanner, phone, BKM and GLM files.

Start with a single reflected link, one group and one TX. Verify an 801 MHz round trip, worker replay, memory use and checkpoint restore. Then expand to the eight-TX panel. Time a warm forward pass, backward pass and full-carrier chunk before setting the budget. Reserve resources for confirmation and final maps. [Colab resource availability varies](https://research.google.com/colaboratory/faq.html).

**Fair benchmark.** Give each method the same maximum GPU-seconds on one hardware class and the same wall-clock ceiling. Count line searches, backward calls, all particles, both hybrid phases and retries. Use three paired optimizer seeds if affordable and mark smaller comparisons exploratory. At fixed budget fractions plot best validation MAE against cumulative GPU-seconds. Report median and spread, time to the accuracy threshold, failures, peak memory, CPU time and total wall time. Publish measured curves only.

### Operation and acceptance checks

| Failure or risk | Control and required test |
|---|---|
| GPU exhaustion or disconnect | Isolate GPU processes. Reduce TX batch size before changing physics. Save trial history, RNG state, population or moments and latest stable iterate. Kill a process mid-run and compare recovery to uninterrupted execution. Document any L-BFGS-B solver restart. |
| Duplicate or stalled work | Use idempotency keys, job leases, heartbeats, unique scratch directories and bounded retries. Cancel descendants. Retry an interrupted task twice in a drill and verify exactly one published result. |
| Cross-project access | Authenticate, authorize every object and action, isolate storage, encrypt traffic and stored data, restrict uploads and job quotas. Test denied reads, writes, cancellation and exports across tenants [11]. |
| Sensitive location data | Keep raw traces access-controlled. Minimize exports, redact logs, record retention and deletion policies, preserve dataset attribution and audit access. Test an exported report for unintended coordinates. |
| Release regression | Automate unit, GPU integration, API and end-to-end tests. Pin container builds and migrations. Run concurrent maps, bad-checksum, queue recovery and backup-restore drills. Rehearse reverting model and application versions. |

**Production decision.** Agree workload, latency, recovery and cost limits with the operator before load testing. Monitor queue delay, job duration, failure rate, GPU occupancy, memory, input drift and accuracy drift by map. Assign owners and alert paths. Require signed scientific and operational review before deployment. Keep live network actuation outside the pilot.

## Parallel delivery over four weeks

Treat two weeks as a calibration demonstration and four as a private pilot target. This assumes four parallel development roles, one integration owner, a reviewer for radio assumptions, access to the data and enough GPU time to run the tests. One person can cover multiple roles. Elapsed time depends on measured throughput.

| Parallel workstream | Week 1 | Week 2 | Week 3 | Week 4 |
|---|---|---|---|---|
| RF and data | Baseline and gradients | Fit inputs | Verify serving links | Test a second map |
| Optimizers | Five adapters | Joint calibration | Constrained planning | Benchmark and profile |
| Experiments | Screen RT settings | Locked holdout | Neighbor protection | Independent replay |
| Platform | Job contract | Run registry | Planner interface | Recovery and rollout |
| **Decision** | **Trust the scores?** | **Demo ready?** | **Changes feasible?** | **Pilot ready?** |

### Weekly decisions

1. **Week 1 · Can we trust the evaluator?** Reproduce the default baseline. Check group identity, scorer parity and gradients. Implement all five optimizers on synthetic fixtures. Screen RT profiles and begin pilot runs. If time is tight, reduce the panel equally before cutting validation.
2. **Week 2 · Does calibration generalize?** Fit bounded inputs and run alternating calibration. Compare ablations. Lock candidates, evaluate the reserved blocks once and publish a report with uncertainty. At a two-week stop, deliver the reproducible demonstrator, including any blocked or failed methods.
3. **Week 3 · Can we explain each proposed change?** Deliver the polygon planner, locks, visit costs, neighbor checks and SINR scenarios. Verify a tiny case by exhaustive enumeration. Compare against no change, power-only and equal-budget random search. Require replay of each returned plan.
4. **Week 4 · Can another team run it?** Rehearse installation, test another Vienna window, benchmark concurrency, perform failure and access-control drills, generate a report and roll back a staged release. Require an independently held-out map or campaign for broader transfer claims.

### How parallel AI-assisted development works

Assign separate owners for measurement and RF physics, optimizer implementations, network planning, and infrastructure/UI. Freeze a typed candidate, result and job schema on day one. Use isolated branches, small reviewed changes, deterministic fixtures and daily integration. Keep scientific thresholds under review independent of optimizer authors. AI can generate tests, adapters and documentation. A reviewer checks physical assumptions, evidence and release decisions.

Run independent profiles, maps, seeds and swarm particles on distinct available GPUs. Keep adaptive BO proposals, line searches and optimizer updates in order. A one-GPU notebook runs a serialized queue. If compute runs short, defer expansion, extra maps and UI polish before compromising the holdout or full-fidelity replay.

## From a pilot to an AI-assisted platform

Automation begins with a repeatable numerical workflow. Give the assistant typed tools, explicit job budgets, map-scoped memory and access to reproducible evidence. A user can inspect every step and rerun it without the language model.

### Next-phase workflow

```mermaid
flowchart TD
    A["Natural-language planning request"] --> B["Check map, units, constraints and budget"]
    B --> C["Inspect data and build a versioned scene"]
    C --> D["Select an approved calibration and planning workflow"]
    D --> E["Execute jobs with checkpoints"]
    E --> F{"Outputs valid?"}
    F -->|Yes| G["Independent validation and human review"]
    F -->|No| H{"Recoverable within budget?"}
    H -->|Yes| E
    H -->|No| I["Stop and report the cause"]
    G --> J["Save approved results and scoped lessons"]
    J -.-> D
```

1. **Interpret.** Convert a request into a structured specification with map, polygon, signal units, targets, protected areas, priority order, allowed edits and maximum cost. Ask for missing consequential constraints. Show the interpreted request before expensive work.
2. **Inspect and prepare.** Validate measurement provenance, anonymization, coordinate systems, elevation datums, carrier mappings and equipment metadata. Generate a versioned scene and diagnose missing data or geometry errors.
3. **Diagnose and choose.** Use coverage gaps, sensitivity, repeated-seed variance, gradient availability and measured compute cost to rank approved methods. Record why an alternative was rejected.
4. **Execute and recover.** Launch jobs through the same controller. Recover from checkpoints, retry transient failures within limits and escalate persistent errors. Never silently weaken constraints, reduce final fidelity or resample the holdout.
5. **Validate and report.** Generate a reproducible evidence report with links to artifacts, split identity, candidate history and caveats. A separate deterministic checker enforces limits and compares against the unchanged configuration.
6. **Remember and learn.** Store reviewed outcomes, solver profiles and failure diagnoses per project. Transfer priors only after matching environment and measurement schemas. Compare a warm start against a cold start at equal budget on a new map. Version any accepted update and retain a rollback path.

Start with read-only diagnosis, then bounded offline execution, then reviewed recommendations. Require explicit human authority for operational changes. Test malformed requests, ambiguous units, unauthorized data reuse, unavailable tools, budget exhaustion and attempted constraint bypass.

### Technology expansion

| Stage | Evidence required before making a claim |
|---|---|
| Vienna LTE | Replicate the first window, then test geospatially separate blocks and another area. Audit overlap of guard regions and measurement routes. |
| New cities | Validate map ingestion, height references, antenna metadata and generalization on independent routes. Record local recalibration effort. |
| 5G NR | Add NR channel mapping, numerology, bandwidth and noise, antenna patterns, beams and SSB association, TDD and load scenarios. Validate SS-RSRP and SS-SINR against appropriate measurements before publishing NR accuracy claims. |
| 6G research | Version frequency, hardware, propagation and traffic assumptions. Compare hypotheses under stated uncertainty. Keep this work labeled exploratory until independent measurements exist. |

## Evidence and reproduction notes

### Data and existing performance

The repository README reports an earlier 30% spatial holdout RSRP MAE change from **11.87 to 10.72 dB** after bounded transmitter calibration. Those numbers predate this split and do not measure the five optimizers. Re-run controls with the same settings as the new experiments. No new GPU accuracy or runtime results are asserted here.

The data audit used the sibling `Vienna-full-4G-dataset-main` directory. Select Operator A rows in spreadsheet sheet `cell_info_final_lte_A` with complete TX fields and one of the four carriers. Project from WGS84 into EPSG:31287 around (622408, 482129) m. Select TXs within ±2,000 m on both axes. Use scanner observations within ±1,000 m, matching cell and channel, RSRP ≥−125 dBm and a BKM height ≤2.5 m at the location.

Compute `bx = floor(local_x / 50)` and `by = floor(local_y / 50)`. Apply `assign_spatial_train_mask` from `src/calibrate.py`. For development blocks, take the first eight hex digits of SHA-256 of the UTF-8 string `42:{bx}:{by}` as an integer. Reserve residues equal to zero modulo five for validation. Count distinct `measurement_id` within each cell, carrier and aligned tile. Audit totals should be recomputed if inputs or preparation change. SHA-256 prefixes are `7974d9853644` for the workbook and `b58479562703` for the scanner file.

**Attribution.** TU Wien, [Vienna 4G/5G Drive-Test Dataset](https://doi.org/10.5281/zenodo.18322065). Stadtvermessung Wien – Baukörpermodell (LOD1.4) and Geländemodell (DGM) – Open Government Data Wien. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figures aggregate filtered measurements into spatial blocks and tile counts.

### Reading list and design decisions

1. Zhang et al., [oneTwin](https://arxiv.org/abs/2601.03216v1), III.B and V. Path-based object selection and categorical GP search.
2. Beyraghi et al., [Site-Specific RIS Deployment](https://arxiv.org/abs/2510.09478v1), III. Regional RSRP fitting and nearby buildings.
3. Hoydis et al., [Learning Radio Environments](https://arxiv.org/abs/2311.18558v1), III.C–G. Differentiable parameterization. Vienna lacks measured delay spread, so the fit uses RSRP.
4. Aït Aoudia et al., [Sionna RT technical report](https://arxiv.org/abs/2504.21719v3), sections 3–4, and the [versioned solver](https://github.com/NVlabs/sionna-rt/blob/v2.2.0/src/sionna/rt/radio_map_solvers/radio_map_solver.py). Path and radio-map semantics.
5. [Geometry sensitivity](https://doi.org/10.1049/iet-map.2015.0655) and [bounded base-station calibration](https://arxiv.org/abs/2607.04400v1). Motivation for a sensitivity screen.
6. [Coverage and capacity optimization](https://arxiv.org/abs/2010.13710v2) and [physics-guided BO](https://arxiv.org/abs/2610.00974v1). Multi-objective tradeoffs and optional reduced-cost search.
7. Kingma and Ba, [Adam](https://arxiv.org/abs/1412.6980). Adaptive moments.
8. [SciPy L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html). Bounds, stopping and line search.
9. Kennedy and Eberhart, [Particle swarm optimization](https://doi.org/10.1109/ICNN.1995.488968). Swarm search.
10. [Colab FAQ](https://research.google.com/colaboratory/faq.html). Runtime and resource limits.
11. [OWASP API Security Top 10](https://owasp.org/API-Security/editions/2023/en/0x11-t10/). Authorization and resource-consumption test design.

Continuous BO, PSO → Adam, the pilot budgets and the numerical promotion criteria are project proposals. They require the comparisons and release checks in this roadmap.
