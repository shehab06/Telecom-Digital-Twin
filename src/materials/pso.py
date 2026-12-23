"""Synchronous Particle Swarm Optimization (PSO) with mid-generation resume."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.materials.forward import EvalResult
from src.materials.state import atomic_write_json


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=False) + "\n")


def pso_step_particle(
    x: np.ndarray,
    v: np.ndarray,
    p_best: np.ndarray,
    g_best: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    *,
    inertia: float = 0.7,
    cognitive: float = 1.4,
    social: float = 1.4,
    vmax: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one bounded PSO velocity/position update in normalized [0, 1] coordinates."""
    v_new = (
        float(inertia) * v
        + float(cognitive) * r1 * (p_best - x)
        + float(social) * r2 * (g_best - x)
    )
    v_new = np.clip(v_new, -float(vmax), float(vmax))
    x_raw = x + v_new
    x_new = np.clip(x_raw, 0.0, 1.0)
    # Zero outward velocity at clamped boundaries
    at_lo = (x_raw < 0.0) & (v_new < 0.0)
    at_hi = (x_raw > 1.0) & (v_new > 0.0)
    v_new[at_lo | at_hi] = 0.0
    return x_new, v_new


def run_pso(
    evaluate_fit: Callable[[np.ndarray], EvalResult],
    evaluate_val: Callable[[np.ndarray], EvalResult],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    z0: np.ndarray | None = None,
    frozen_mask: list[bool] | None = None,
    n_particles: int = 8,
    max_generations: int = 12,
    inertia: float = 0.7,
    cognitive: float = 1.4,
    social: float = 1.4,
    vmax: float = 0.20,
    stagnation_generations: int = 3,
    min_delta_db: float = 0.01,
    seed: int = 42,
    gpu_budget_s: float | None = None,
    wall_budget_s: float | None = None,
    out_dir: Path | None = None,
    resume: bool = False,
    evaluate_batch: Callable[[list[np.ndarray]], list[EvalResult]] | None = None,
    batch_size: int = 1,
    checkpoint_callback: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run synchronous bounded PSO over normalized [0, 1] latent coordinates."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    dim = len(lo)
    span = np.where(hi > lo, hi - lo, 1.0)
    frozen = list(frozen_mask) if frozen_mask is not None else [False] * dim
    prior_z = np.zeros(dim, dtype=np.float64) if z0 is None else np.clip(np.asarray(z0, dtype=np.float64).ravel(), lo, hi)
    prior_x = np.clip((prior_z - lo) / span, 0.0, 1.0)

    rng = np.random.default_rng(int(seed))
    ckpt_path = out_dir / "checkpoints" / "pso_state.json" if out_dir is not None else None
    gen_path = out_dir / "generations.jsonl" if out_dir is not None else None

    if resume and ckpt_path is not None and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        X = np.asarray(saved["X"], dtype=np.float64)
        V = np.asarray(saved["V"], dtype=np.float64)
        P = np.asarray(saved["P"], dtype=np.float64)
        p_scores = np.asarray(saved["p_scores"], dtype=np.float64)
        g_best = np.asarray(saved["g_best"], dtype=np.float64)
        g_score = float(saved["g_score"])
        gen = int(saved["gen"])
        gen_scores: list[float] = [float(s) for s in saved.get("pending_gen_scores", [])]
        stagnation = int(saved.get("stagnation", 0))
        gpu_used = float(saved["gpu_seconds"])
        forward_rays = int(saved["forward_rays"])
        if "rng_state" in saved:
            rng.bit_generator.state = saved["rng_state"]
    else:
        X = rng.random((int(n_particles), dim))
        X[0] = prior_x
        for i, is_f in enumerate(frozen):
            if is_f:
                X[:, i] = prior_x[i]
        V = np.zeros_like(X)
        P = X.copy()
        p_scores = np.full(int(n_particles), float("inf"), dtype=np.float64)
        g_best = prior_x.copy()
        g_score = float("inf")
        gen = 0
        gen_scores = []
        stagnation = 0
        gpu_used = 0.0
        forward_rays = 0

    def _decode(x_norm: np.ndarray) -> np.ndarray:
        z = lo + x_norm * span
        z = np.clip(z, lo, hi)
        for i, is_f in enumerate(frozen):
            if is_f:
                z[i] = prior_z[i]
        return z

    def _persist(status: str = "running") -> None:
        if ckpt_path is None:
            return
        atomic_write_json(
            ckpt_path,
            {
                "method": "pso",
                "status": status,
                "seed": int(seed),
                "gen": int(gen),
                "X": X.tolist(),
                "V": V.tolist(),
                "P": P.tolist(),
                "p_scores": p_scores.tolist(),
                "g_best": g_best.tolist(),
                "g_score": float(g_score),
                "pending_gen_scores": gen_scores,
                "stagnation": int(stagnation),
                "gpu_seconds": float(gpu_used),
                "forward_rays": int(forward_rays),
                "rng_state": rng.bit_generator.state,
            },
        )

    t_wall_start = time.perf_counter()
    stop_reason = "max_generations"
    if batch_size < 1:
        raise ValueError("PSO batch_size must be positive")
    while gen < int(max_generations):
        if gen > 0 and stagnation >= int(stagnation_generations):
            stop_reason = "stagnation"
            break
        budget_hit = False
        while len(gen_scores) < int(n_particles):
            if gpu_budget_s is not None and gpu_used >= float(gpu_budget_s):
                stop_reason = "gpu_budget"
                budget_hit = True
                break
            if wall_budget_s is not None and (time.perf_counter() - t_wall_start) >= float(wall_budget_s):
                stop_reason = "wall_budget"
                budget_hit = True
                break
            pid = len(gen_scores)
            # A generation is synchronous. Only the parent advances the swarm
            # and checkpoints results, in particle order regardless of completion.
            if evaluate_batch is None:
                results = [evaluate_fit(_decode(X[pid]))]
            else:
                batch = [_decode(x) for x in X[pid:pid + batch_size]]
                results = evaluate_batch(batch)
                if len(results) != len(batch):
                    raise ValueError("Incomplete particle batch")
            for res in results:
                if not np.isfinite(res.loss_f):
                    raise ValueError("Nonfinite particle loss")
                gen_scores.append(float(res.loss_f))
                gpu_used += float(res.gpu_seconds)
                forward_rays += int(res.forward_rays)
                _persist("running")

        if budget_hit:
            break

        # Complete synchronous generation update
        prev_g = g_score
        for pid, score in enumerate(gen_scores):
            if score < p_scores[pid]:
                p_scores[pid] = score
                P[pid] = X[pid].copy()
            if score < g_score:
                g_score = score
                g_best = X[pid].copy()

        if prev_g - g_score >= float(min_delta_db):
            stagnation = 0
        else:
            stagnation += 1

        if gen_path is not None:
            _append_jsonl(
                gen_path,
                {
                    "gen": int(gen),
                    "g_score": float(g_score),
                    "gen_min": float(np.min(gen_scores)),
                    "gen_mean": float(np.mean(gen_scores)),
                    "gpu_seconds": float(gpu_used),
                    "g_best_z": _decode(g_best).tolist(),
                },
            )

        if evaluate_batch is not None:
            print(f"[PSO] {out_dir.name if out_dir else 'swarm'} generation "
                  f"{gen + 1}/{max_generations}, best fit={g_score:.4f}", flush=True)
        gen += 1
        gen_scores = []

        if stagnation >= int(stagnation_generations):
            stop_reason = "stagnation"
            _persist("running")
            break

        # Advance particles synchronously for next generation
        if gen < int(max_generations):
            for pid in range(int(n_particles)):
                r1 = rng.random(dim)
                r2 = rng.random(dim)
                xn, vn = pso_step_particle(
                    X[pid],
                    V[pid],
                    P[pid],
                    g_best,
                    r1,
                    r2,
                    inertia=inertia,
                    cognitive=cognitive,
                    social=social,
                    vmax=vmax,
                )
                for i, is_f in enumerate(frozen):
                    if is_f:
                        xn[i] = prior_x[i]
                        vn[i] = 0.0
                X[pid] = xn
                V[pid] = vn
            _persist("running")
            if checkpoint_callback:
                checkpoint_callback()

    best_fit_z = _decode(g_best)
    best_val_j: float | None = None
    best_val_z = prior_z.copy()
    best_val_hit = 0.0
    for cand_z in (prior_z, best_fit_z):
        vr = evaluate_val(cand_z)
        vj = float(vr.val_j if vr.val_j is not None else vr.loss_f)
        if best_val_j is None or vj < best_val_j:
            best_val_j = vj
            best_val_z = cand_z.copy()
            best_val_hit = float(vr.hit_rate_pct)

    _persist("completed")
    return {
        "method": "pso",
        "stop_reason": stop_reason,
        "generations": int(gen),
        "n_particles": int(n_particles),
        "best_fit_loss": float(g_score),
        "best_fit_z": best_fit_z.tolist(),
        "best_val_j": float(best_val_j) if best_val_j is not None else None,
        "best_val_z": best_val_z.tolist(),
        "best_val_hit_rate_pct": float(best_val_hit),
        "gpu_seconds": float(gpu_used),
        "wall_seconds": float(time.perf_counter() - t_wall_start),
        "forward_rays": int(forward_rays),
        "backward_passes": 0,
        "grad_mode": "none",
    }
