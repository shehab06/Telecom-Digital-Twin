"""Hybrid PSO -> Adam optimizer with 60/40 budget split, handoff parity, and fresh moments."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.materials.adam import run_adam
from src.materials.forward import EvalResult
from src.materials.pso import run_pso
from src.materials.state import atomic_write_json, canonical_sha256


def run_pso_adam(
    evaluate_fit_pso: Callable[[np.ndarray], EvalResult],
    evaluate_fit_adam: Callable[[np.ndarray, bool], EvalResult],
    evaluate_val: Callable[[np.ndarray], EvalResult],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    z0: np.ndarray | None = None,
    frozen_mask: list[bool] | None = None,
    grad_mode: str = "ad",
    pso_fraction: float = 0.60,
    gpu_budget_s: float | None = None,
    wall_budget_s: float | None = None,
    parity_tol_db: float = 0.05,
    n_particles: int = 8,
    max_generations: int = 8,
    adam_steps: int = 30,
    learning_rate: float = 0.01,
    validate_every: int = 10,
    seed: int = 42,
    out_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Explore with PSO (up to 60% budget), then refine with fresh-moment Adam (40%).

    Keeps the PSO handoff checkpoint whenever Adam fails parity or regresses on validation.
    """
    t_wall_start = time.perf_counter()
    pso_gpu_cap = float(gpu_budget_s) * float(pso_fraction) if gpu_budget_s is not None else None
    pso_wall_cap = float(wall_budget_s) * float(pso_fraction) if wall_budget_s is not None else None

    pso_dir = (out_dir / "pso_phase") if out_dir is not None else None
    adam_dir = (out_dir / "adam_phase") if out_dir is not None else None

    pso_res = run_pso(
        evaluate_fit_pso,
        evaluate_val,
        lower,
        upper,
        z0=z0,
        frozen_mask=frozen_mask,
        n_particles=n_particles,
        max_generations=max_generations,
        seed=seed,
        gpu_budget_s=pso_gpu_cap,
        wall_budget_s=pso_wall_cap,
        out_dir=pso_dir,
        resume=resume,
    )

    handoff_z = np.asarray(pso_res["best_fit_z"], dtype=np.float64)
    handoff_val_res = evaluate_val(handoff_z)
    handoff_val_j = float(handoff_val_res.val_j if handoff_val_res.val_j is not None else handoff_val_res.loss_f)
    handoff_hit = float(handoff_val_res.hit_rate_pct)

    # Check forward prediction parity across the two evaluation paths before Adam updates
    r_pso = evaluate_fit_pso(handoff_z)
    r_adam = evaluate_fit_adam(handoff_z, False)
    parity_diff = abs(float(r_pso.loss_f) - float(r_adam.loss_f))
    parity_ok = parity_diff <= float(parity_tol_db)

    handoff_info = {
        "handoff_sha256": canonical_sha256(handoff_z.tolist()),
        "handoff_z": handoff_z.tolist(),
        "handoff_fit_loss_pso": float(r_pso.loss_f),
        "handoff_fit_loss_adam": float(r_adam.loss_f),
        "parity_diff_db": float(parity_diff),
        "parity_ok": bool(parity_ok),
        "handoff_val_j": float(handoff_val_j),
        "handoff_hit_rate_pct": float(handoff_hit),
    }
    if out_dir is not None:
        atomic_write_json(out_dir / "handoff.json", handoff_info)

    if not parity_ok:
        return {
            "method": "pso_adam",
            "status": "blocked_parity",
            "stop_reason": "handoff_parity_failed",
            "kept_phase": "pso_handoff",
            "handoff": handoff_info,
            "pso_phase": pso_res,
            "adam_phase": None,
            "best_fit_loss": float(pso_res["best_fit_loss"]),
            "best_fit_z": handoff_z.tolist(),
            "best_val_j": float(handoff_val_j),
            "best_val_z": handoff_z.tolist(),
            "best_val_hit_rate_pct": float(handoff_hit),
            "gpu_seconds": float(pso_res["gpu_seconds"]),
            "wall_seconds": float(time.perf_counter() - t_wall_start),
            "forward_rays": int(pso_res["forward_rays"]),
            "backward_passes": 0,
            "grad_mode": grad_mode,
        }

    rem_gpu = max(0.0, float(gpu_budget_s) - float(pso_res["gpu_seconds"])) if gpu_budget_s is not None else None
    rem_wall = max(0.0, float(wall_budget_s) - (time.perf_counter() - t_wall_start)) if wall_budget_s is not None else None

    adam_res = run_adam(
        evaluate_fit_adam,
        evaluate_val,
        lower,
        upper,
        z0=handoff_z,
        frozen_mask=frozen_mask,
        grad_mode=grad_mode,
        learning_rate=learning_rate,
        steps=adam_steps,
        validate_every=validate_every,
        seed=seed,
        gpu_budget_s=rem_gpu,
        wall_budget_s=rem_wall,
        out_dir=adam_dir,
        resume=resume,
    )

    adam_val_j = adam_res.get("best_val_j")
    if adam_val_j is not None and float(adam_val_j) < float(handoff_val_j):
        kept_phase = "adam_refined"
        best_val_j = float(adam_val_j)
        best_val_z = list(adam_res["best_val_z"])
        best_val_hit = float(adam_res["best_val_hit_rate_pct"])
        best_fit_loss = float(adam_res["best_fit_loss"])
        best_fit_z = list(adam_res["best_fit_z"])
    else:
        kept_phase = "pso_handoff"
        best_val_j = float(handoff_val_j)
        best_val_z = handoff_z.tolist()
        best_val_hit = float(handoff_hit)
        best_fit_loss = float(pso_res["best_fit_loss"])
        best_fit_z = handoff_z.tolist()

    return {
        "method": "pso_adam",
        "status": "completed",
        "stop_reason": str(adam_res["stop_reason"]),
        "kept_phase": kept_phase,
        "handoff": handoff_info,
        "pso_phase": pso_res,
        "adam_phase": adam_res,
        "best_fit_loss": float(best_fit_loss),
        "best_fit_z": best_fit_z,
        "best_val_j": float(best_val_j),
        "best_val_z": best_val_z,
        "best_val_hit_rate_pct": float(best_val_hit),
        "gpu_seconds": float(pso_res["gpu_seconds"]) + float(adam_res["gpu_seconds"]),
        "wall_seconds": float(time.perf_counter() - t_wall_start),
        "forward_rays": int(pso_res["forward_rays"]) + int(adam_res["forward_rays"]),
        "backward_passes": int(adam_res["backward_passes"]),
        "grad_mode": grad_mode,
    }
