"""Bounded SciPy L-BFGS-B optimizer over the fixed full fit panel."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from src.materials.forward import EvalResult, compute_centered_fd_gradient
from src.materials.state import atomic_write_json


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=False) + "\n")


def _projected_grad_norm(z: np.ndarray, grad: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    pg = np.zeros_like(grad)
    for i in range(len(z)):
        if z[i] <= lo[i] + 1e-12 and grad[i] > 0.0:
            pg[i] = 0.0
        elif z[i] >= hi[i] - 1e-12 and grad[i] < 0.0:
            pg[i] = 0.0
        else:
            pg[i] = grad[i]
    return float(np.linalg.norm(pg, ord=np.inf))


class _BudgetExceeded(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def run_lbfgsb(
    evaluate_fit: Callable[[np.ndarray, bool], EvalResult],
    evaluate_val: Callable[[np.ndarray], EvalResult],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    z0: np.ndarray | None = None,
    frozen_mask: list[bool] | None = None,
    grad_mode: str = "ad",
    maxcor: int = 5,
    maxls: int = 10,
    gtol: float = 1e-4,
    maxiter: int = 30,
    fd_step: float = 1e-2,
    gpu_budget_s: float | None = None,
    wall_budget_s: float | None = None,
    out_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run bounded SciPy L-BFGS-B keeping unclipped gradients and accepted-only checkpoints."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    dim = len(lo)
    frozen = list(frozen_mask) if frozen_mask is not None else [False] * dim
    start_z = np.zeros(dim, dtype=np.float64) if z0 is None else np.clip(np.asarray(z0, dtype=np.float64).ravel(), lo, hi)
    bounds = [(float(lo[i]), float(hi[i])) for i in range(dim)]

    ckpt_path = out_dir / "checkpoints" / "lbfgsb_state.json" if out_dir is not None else None
    evals_path = out_dir / "evaluations.jsonl" if out_dir is not None else None

    warm_restart = False
    gpu_used = 0.0
    forward_rays = 0
    backward_passes = 0
    n_evals = 0
    accepted_iterates: list[dict[str, Any]] = []
    best_fit_loss = float("inf")
    best_fit_z = start_z.copy()

    if resume and ckpt_path is not None and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        start_z = np.asarray(saved["last_accepted_z"], dtype=np.float64)
        gpu_used = float(saved["gpu_seconds"])
        forward_rays = int(saved["forward_rays"])
        backward_passes = int(saved["backward_passes"])
        best_fit_loss = float(saved["best_fit_loss"])
        best_fit_z = np.asarray(saved["best_fit_z"], dtype=np.float64)
        warm_restart = True

    t_wall_start = time.perf_counter()
    method_label = "lbfgsb" if grad_mode == "ad" else "lbfgsb_fd"

    def _obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal gpu_used, forward_rays, backward_passes, n_evals, best_fit_loss, best_fit_z
        if gpu_budget_s is not None and gpu_used >= float(gpu_budget_s):
            raise _BudgetExceeded("gpu_budget")
        if wall_budget_s is not None and (time.perf_counter() - t_wall_start) >= float(wall_budget_s):
            raise _BudgetExceeded("wall_budget")

        xc = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
        if grad_mode == "ad":
            res = evaluate_fit(xc, True)
            loss_f = float(res.loss_f)
            if res.grad is None:
                raise _BudgetExceeded("missing_gradient")
            grad = np.asarray(res.grad, dtype=np.float64).ravel()
            gpu_used += float(res.gpu_seconds)
            forward_rays += int(res.forward_rays)
            backward_passes += max(1, int(res.backward_passes))
        else:
            res = evaluate_fit(xc, False)
            loss_f = float(res.loss_f)
            gpu_used += float(res.gpu_seconds)
            forward_rays += int(res.forward_rays)

            def _loss_only(cand: np.ndarray) -> float:
                nonlocal gpu_used, forward_rays
                r_fd = evaluate_fit(cand, False)
                gpu_used += float(r_fd.gpu_seconds)
                forward_rays += int(r_fd.forward_rays)
                return float(r_fd.loss_f)

            grad, _ = compute_centered_fd_gradient(
                _loss_only, xc, lo, hi, step=float(fd_step), frozen_mask=frozen
            )

        if not math.isfinite(loss_f) or not np.all(np.isfinite(grad)):
            raise _BudgetExceeded("nonfinite_gradient")

        for i, is_f in enumerate(frozen):
            if is_f:
                grad[i] = 0.0

        n_evals += 1
        pg_norm = _projected_grad_norm(xc, grad, lo, hi)
        if loss_f < best_fit_loss:
            best_fit_loss = loss_f
            best_fit_z = xc.copy()

        active_bounds = [
            i for i in range(dim)
            if (not frozen[i]) and (xc[i] <= lo[i] + 1e-9 or xc[i] >= hi[i] - 1e-9)
        ]
        if evals_path is not None:
            _append_jsonl(
                evals_path,
                {
                    "eval": int(n_evals),
                    "loss_f": float(loss_f),
                    "proj_grad_norm": float(pg_norm),
                    "active_bounds": active_bounds,
                    "gpu_seconds": float(gpu_used),
                    "z": xc.tolist(),
                },
            )
        return loss_f, grad.astype(np.float64)

    def _callback(xk: np.ndarray) -> None:
        xc = np.clip(np.asarray(xk, dtype=np.float64), lo, hi)
        accepted_iterates.append({"iter": len(accepted_iterates) + 1, "z": xc.tolist()})
        if ckpt_path is not None:
            atomic_write_json(
                ckpt_path,
                {
                    "method": method_label,
                    "status": "running",
                    "grad_mode": grad_mode,
                    "warm_restart": bool(warm_restart),
                    "last_accepted_z": xc.tolist(),
                    "best_fit_loss": float(best_fit_loss),
                    "best_fit_z": best_fit_z.tolist(),
                    "gpu_seconds": float(gpu_used),
                    "forward_rays": int(forward_rays),
                    "backward_passes": int(backward_passes),
                },
            )

    stop_reason = "converged"
    solver_message = ""
    try:
        res_opt = minimize(
            _obj_and_grad,
            start_z,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=_callback,
            options={
                "maxcor": int(maxcor),
                "maxls": int(maxls),
                "gtol": float(gtol),
                "maxiter": int(maxiter),
            },
        )
        solver_message = str(res_opt.message)
        stop_reason = "converged" if bool(res_opt.success) else "line_search_or_maxiter"
    except _BudgetExceeded as exc:
        stop_reason = exc.reason
        solver_message = exc.reason

    # Validate prior and best accepted iterate
    best_val_j: float | None = None
    best_val_z = start_z.copy()
    best_val_hit = 0.0
    for cand_z in (start_z, best_fit_z):
        vr = evaluate_val(cand_z)
        vj = float(vr.val_j if vr.val_j is not None else vr.loss_f)
        if best_val_j is None or vj < best_val_j:
            best_val_j = vj
            best_val_z = cand_z.copy()
            best_val_hit = float(vr.hit_rate_pct)

    if ckpt_path is not None:
        atomic_write_json(
            ckpt_path,
            {
                "method": method_label,
                "status": "completed",
                "grad_mode": grad_mode,
                "warm_restart": bool(warm_restart),
                "stop_reason": stop_reason,
                "solver_message": solver_message,
                "last_accepted_z": best_fit_z.tolist(),
                "best_fit_loss": float(best_fit_loss),
                "best_fit_z": best_fit_z.tolist(),
                "best_val_j": best_val_j,
                "best_val_z": best_val_z.tolist(),
                "gpu_seconds": float(gpu_used),
                "forward_rays": int(forward_rays),
                "backward_passes": int(backward_passes),
            },
        )

    return {
        "method": method_label,
        "grad_mode": grad_mode,
        "warm_restart": bool(warm_restart),
        "stop_reason": stop_reason,
        "solver_message": solver_message,
        "n_evals": int(n_evals),
        "accepted_iters": len(accepted_iterates),
        "best_fit_loss": float(best_fit_loss),
        "best_fit_z": best_fit_z.tolist(),
        "best_val_j": float(best_val_j) if best_val_j is not None else None,
        "best_val_z": best_val_z.tolist(),
        "best_val_hit_rate_pct": float(best_val_hit),
        "gpu_seconds": float(gpu_used),
        "wall_seconds": float(time.perf_counter() - t_wall_start),
        "forward_rays": int(forward_rays),
        "backward_passes": int(backward_passes),
    }
