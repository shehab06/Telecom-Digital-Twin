# Agent Assignments — Implementation & Independent Review Organization

## 1. Implementation Agents

| Agent ID | Role | Assigned Tickets | Primary Scope |
|---|---|---|---|
| **Agent 0** | Master Orchestrator | Phase gating, integration, `W1-08`, `W2-20` coordination | Maintains `docs/implementation/`, dependency DAG, file ownership, review dispatch, human approval stops. Never sole reviewer. |
| **Agent 1** | Repository & Software Architecture | `W1-03`, `W1-08` (deps/pkg init), `W2-12` | `runs.py`, `simulator.py` snapshot fix, `protocol.py`, `requirements-experiments.txt`, `src/experiments/__init__.py`, `benchmark.py`. |
| **Agent 2** | Data & Scientific Validation | `W1-01`, `W1-02`, `W1-04`, `W1-05` | `preflight.py`, `splits.py`, `metrics.py`, `development.py`, `calibrate.py` fit-only path. |
| **Agent 3** | Sionna RT Calibration | `W1-06`, `W2-09` | `solver_matrix.py` (2M/3M × depth 3/5), `screen.py` (propagation flags & 20 m/10 m mesh screen). |
| **Agent 4** | Physical Input Calibration | `W1-21`, `W1-22`, `W1-23`, `W2-24` | `input_bounds.py`, `roof_fit.py` (`build_scene.py`), `radio_fit.py`, `input_refit.py`. |
| **Agent 5** | Material Physics & Differentiability | `W1-07`, `W2-10`, `W2-11` | `gradient_probe.py`, `materials.py` (`rf_model.py`), `objective.py`. |
| **Agent 6A** | Gradient Descent & Adam Optimizers | `W2-13` | `gd.py` & `test_gd.py` (projected GD baseline) + `adam.py` & `test_adam.py` |
| **Agent 6B** | L-BFGS-B Optimizer | `W2-14` | `lbfgsb.py` & `test_lbfgsb.py` |
| **Agent 6C** | Bayesian Optimization | `W2-15` | `bayesian.py` & `test_bayesian.py` |
| **Agent 6D** | Particle Swarm Optimization | `W2-16` | `pso.py` & `test_pso.py` |
| **Agent 6E** | Hybrid PSO + Adam | `W2-17` | `hybrid.py` & `test_hybrid.py` (reuses 6A + 6D) |
| **Agent 7** | Benchmarking & Research | `W2-18`, `W2-19`, `W2-25` | `campaign.py`, `verification.py`, `input_review.py`, comparison tables, residual & convergence plots. |
| **Agent 8** | Integration & Documentation | `W2-20`, post-phase doc/Graphify refresh | `release.py`, `INDEX.md`, `graphify-out/`, `WEEK_1_REPORT.md`, `WEEK_2_REPORT.md`, `handoff/WEEK_3_HANDOFF.md`. |

---

## 2. Independent Review Team (Genuine Separate Subagents)

Executed via Antigravity native subagents (`define_subagent` / `invoke_subagent`) in isolated conversation contexts so each reviewer forms an independent assessment without sharing implementing-agent bias:

| Reviewer | Role | Focus | Output Artifact per Phase |
|---|---|---|---|
| **Reviewer A** | Senior Software Engineering Reviewer | Architecture, modularity, APIs, backward compatibility, error handling, atomic IO, caching, technical debt | `reviews/phase-N/ENGINEERING_REVIEW.md` |
| **Reviewer B** | Telecom RF & Scientific Reviewer | RF physics, ITU materials, antenna/tilt conventions, physical bounds, AD/FD gradients, data leakage, overfitting | `reviews/phase-N/SCIENTIFIC_REVIEW.md` |
| **Reviewer C** | Independent Testing & Validation Reviewer | Acceptance criteria, edge cases, independent test execution, failure/timeout/checkpoint recovery, reproducibility | `reviews/phase-N/TESTING_REVIEW.md` |
| **Reviewer D** | Research & Optimization Reviewer | Research question alignment, fair budgets/populations, objective/hyperparameters, statistical uncertainty, literature grounding | `reviews/phase-N/RESEARCH_REVIEW.md` |
