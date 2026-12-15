# Dependency Graph — All 25 Implementation Tickets (Revision 2 — Cycle-Free Exact `dispatch.json` Parity)

Source of truth: `/home/ahmad/Downloads/hand/dispatch.json` and `TASKS.csv`.  
Programmatically verified: **25/25 intact tickets, 0 ticket splits, 0 cycles, 0 phase inversions** (`W1-08` freezes Week 1 completely at the end of Phase 3 before any `W2-*` ticket executes).

```mermaid
flowchart TD
    subgraph P1["Phase 1: Baseline & Validation"]
        W1_01["W1-01\npreflight"]
        W1_02["W1-02\nsplits"]
        W1_03["W1-03\nruns + simulator.py"]
        W1_04["W1-04\nmetrics"]
        W1_05["W1-05\ndevelopment + calibrate.py"]
    end

    subgraph P2["Phase 2: Week 1 RT Solver Matrix & Gradient Probe"]
        W1_06["W1-06\nsolver_matrix"]
        W1_07["W1-07\ngradient_probe"]
    end

    subgraph P3["Phase 3: Physical Input Calibration & Week 1 Freeze"]
        W1_21["W1-21\ninput_bounds"]
        W1_22["W1-22\nroof_fit + build_scene.py"]
        W1_23["W1-23\nradio_fit"]
        W1_08["W1-08\nprotocol.py + WEEK1_DECISION\n(Week 1 Freeze)"]
    end

    subgraph P4["Phase 4: Week 2 Screen, Combined Inputs & Materials"]
        W2_09["W2-09\nscreen -> solver_final.yaml"]
        W2_24["W2-24\ninput_refit"]
        W2_10["W2-10\nmaterials + rf_model.py"]
        W2_11["W2-11\nobjective + AD re-check"]
    end

    subgraph P5["Phase 5: Optimization Algorithms"]
        W2_12["W2-12\nbenchmark harness"]
        W2_13["W2-13\nAdam"]
        W2_14["W2-14\nL-BFGS-B"]
        W2_15["W2-15\nBayesian"]
        W2_16["W2-16\nPSO"]
        W2_17["W2-17\nHybrid PSO+Adam"]
    end

    subgraph P6["Phase 6: Benchmarking & Combined Calibration"]
        W2_18["W2-18\ncampaign"]
        W2_19["W2-19\nverification"]
        W2_25["W2-25\ninput_review"]
    end

    subgraph P7["Phase 7: Final Integration & Release"]
        W2_20["W2-20\nrelease + INDEX + graphify"]
    end

    W1_02 --> W1_04
    W1_01 & W1_02 & W1_03 & W1_04 --> W1_05

    W1_03 & W1_04 & W1_05 --> W1_06
    W1_03 --> W1_07

    W1_02 & W1_03 & W1_04 & W1_21 --> W1_22
    W1_05 & W1_21 --> W1_23
    W1_06 & W1_07 & W1_22 & W1_23 --> W1_08

    W1_08 --> W2_09
    W1_08 --> W2_10
    W1_08 & W2_09 & W1_22 & W1_23 --> W2_24
    W2_09 & W2_10 --> W2_11

    W1_08 --> W2_12
    W2_11 & W2_12 --> W2_13 & W2_14 & W2_15 & W2_16
    W2_13 & W2_16 --> W2_17

    W2_13 & W2_14 & W2_15 & W2_16 & W2_17 --> W2_18
    W2_18 --> W2_19
    W2_19 & W2_24 --> W2_25
    W2_19 & W2_25 --> W2_20
```

## Verified Critical Path & Parallel Execution Waves (Within Approved Phases)

- **Verified Critical Path (13 nodes / 12 edges):**
  `W1-02 -> W1-04 -> W1-05 -> W1-06 -> W1-08 -> W2-09 -> W2-11 -> W2-13 -> W2-17 -> W2-18 -> W2-19 -> W2-25 -> W2-20`
  *(Equally long 13-node parallel critical paths pass through `W1-05 -> W1-23 -> W1-08` and `W2-11 -> W2-16 -> W2-17`.)*
- **Phase 1 Waves:** Wave 1A (`W1-01`, `W1-02`, `W1-03` parallel) -> Wave 1B (`W1-04`) -> Wave 1C (`W1-05`).
- **Phase 2 Wave:** `W1-06` and `W1-07` in parallel (CPU fixtures parallel; GPU queue serialized).
- **Phase 3 Waves:** Wave 3A (`W1-21`) -> Wave 3B (`W1-22`, `W1-23` parallel) -> Wave 3C (`W1-08` Week 1 Freeze).
- **Phase 4 Waves:** Wave 4A (`W2-09`, `W2-10` parallel) -> Wave 4B (`W2-24`, `W2-11` parallel).
- **Phase 5 Waves:** Wave 5A (`W2-12`) -> Wave 5B (`W2-13`, `W2-14`, `W2-15`, `W2-16` 4-way parallel) -> Wave 5C (`W2-17`).
- **Phase 6 Sequential GPU Queue:** `W2-18` -> `W2-19` -> `W2-25`.
- **Phase 7:** `W2-20` + Graphify & `INDEX.md` refresh + full regression.
