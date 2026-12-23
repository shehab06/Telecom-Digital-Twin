"""Bounded differentiable Adam optimizer with *_fd fallback and moment persistence."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.materials.forward import EvalResult, compute_centered_fd_gradient
from src.materials.state import atomic_write_json


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=False) + "\n")


def run_adam(
    evaluate_fit: Callable[[np.ndarray, bool], EvalResult],
    evaluate_val: Callable[[np.ndarray], EvalResult],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    z0: np.ndarray | None = None,
    frozen_mask: list[bool] | None = None,
    grad_mode: str = "ad",
    learning_rate: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    grad_clip: float = 1.0,
    steps: int = 60,
    validate_every: int = 10,
    patience: int = 3,
    min_delta_db: float = 0.05,
    fd_step: float = 1e-2,
    seed: int = 42,
    gpu_budget_s: float | None = None,
    wall_budget_s: float | None = None,
    out_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run bounded Adam optimization (supports verified AD or matched-seed ``fd`` fallback)."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    dim = len(lo)
    frozen = list(frozen_mask) if frozen_mask is not None else [False] * dim
    active = [i for i in range(dim) if not frozen[i] and hi[i] > lo[i]]
    rng = np.random.default_rng(int(seed))
    z = np.zeros(dim, dtype=np.float64) if z0 is None else np.clip(np.asarray(z0, dtype=np.float64).ravel(), lo, hi)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    step = 0
    best_val_j: float | None = None
    best_val_z = z.copy()
    best_val_hit = 0.0
    best_fit_loss = float("inf")
    best_fit_z = z.copy()
    no_improve_checks = 0
    gpu_used = 0.0
    forward_rays = 0
    backward_passes = 0
    t_wall_start = time.perf_counter()

    ckpt_path = out_dir / "checkpoints" / "adam_state.json" if out_dir is not None else None
    steps_path = out_dir / "steps.jsonl" if out_dir is not None else None

    if resume and ckpt_path is not None and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        z = np.asarray(saved["z"], dtype=np.float64)
        m = np.asarray(saved["m"], dtype=np.float64)
        v = np.asarray(saved["v"], dtype=np.float64)
        step = int(saved["step"])
        best_val_j = saved["best_val_j"]
        best_val_z = np.asarray(saved["best_val_z"], dtype=np.float64)
        best_val_hit = float(saved.get("best_val_hit_rate_pct", 0.0))
        best_fit_loss = float(saved["best_fit_loss"])
        best_fit_z = np.asarray(saved["best_fit_z"], dtype=np.float64)
        no_improve_checks = int(saved.get("no_improve_checks", 0))
        gpu_used = float(saved["gpu_seconds"])
        forward_rays = int(saved["forward_rays"])
        backward_passes = int(saved["backward_passes"])
        if "rng_state" in saved:
            rng.bit_generator.state = saved["rng_state"]

    method_label = "adam" if grad_mode == "ad" else "adam_fd"

    def _persist(status: str = "running") -> None:
        if ckpt_path is None:
            return
        atomic_write_json(
            ckpt_path,
            {
                "method": method_label,
                "status": status,
                "grad_mode": grad_mode,
                "step": int(step),
                "z": z.tolist(),
                "m": m.tolist(),
                "v": v.tolist(),
                "best_val_j": best_val_j,
                "best_val_z": best_val_z.tolist(),
                "best_val_hit_rate_pct": float(best_val_hit),
                "best_fit_loss": float(best_fit_loss),
                "best_fit_z": best_fit_z.tolist(),
                "no_improve_checks": int(no_improve_checks),
                "gpu_seconds": float(gpu_used),
                "forward_rays": int(forward_rays),
                "backward_passes": int(backward_passes),
                "rng_state": rng.bit_generator.state,
            },
        )

    # Initial validation check at step 0 if not resumed
    if step == 0 and best_val_j is None:
        v0 = evaluate_val(z)
        best_val_j = float(v0.val_j if v0.val_j is not None else v0.loss_f)
        best_val_z = z.copy()
        best_val_hit = float(v0.hit_rate_pct)

    stop_reason = "max_steps"
    while step < int(steps):
        if gpu_budget_s is not None and gpu_used >= float(gpu_budget_s):
            stop_reason = "gpu_budget"
            break
        elapsed_wall = time.perf_counter() - t_wall_start
        if wall_budget_s is not None and (
            elapsed_wall >= float(wall_budget_s)
            or (step > 0 and elapsed_wall + 0.5 * (elapsed_wall / step) >= float(wall_budget_s))
        ):
            stop_reason = "wall_budget"
            break

        if grad_mode == "ad":
            res = evaluate_fit(z, True)
            loss_f = float(res.loss_f)
            if res.grad is None:
                stop_reason = "missing_gradient"
                break
            grad = np.asarray(res.grad, dtype=np.float64).ravel()
            gpu_used += float(res.gpu_seconds)
            forward_rays += int(res.forward_rays)
            backward_passes += max(1, int(res.backward_passes))
        else:
            res = evaluate_fit(z, False)
            loss_f = float(res.loss_f)
            gpu_used += float(res.gpu_seconds)
            forward_rays += int(res.forward_rays)

            def _loss_only(cand: np.ndarray) -> float:
                nonlocal gpu_used, forward_rays
                r_fd = evaluate_fit(cand, False)
                gpu_used += float(r_fd.gpu_seconds)
                forward_rays += int(r_fd.forward_rays)
                return float(r_fd.loss_f)

            if len(active) <= 4:
                grad, _ = compute_centered_fd_gradient(
                    _loss_only, z, lo, hi, step=float(fd_step), frozen_mask=frozen
                )
            else:
                # 2-eval SPSA avoids 2*D forward passes in high-dimensional FD fallback.
                delta = np.zeros(dim, dtype=np.float64)
                delta[active] = rng.choice((-1.0, 1.0), size=len(active))
                z_plus = np.clip(z + float(fd_step) * delta, lo, hi)
                z_minus = np.clip(z - float(fd_step) * delta, lo, hi)
                f_plus = _loss_only(z_plus)
                f_minus = _loss_only(z_minus)
                grad = np.zeros(dim, dtype=np.float64)
                for i in active:
                    denom = float(z_plus[i] - z_minus[i])
                    if abs(denom) > 1e-12:
                        grad[i] = (f_plus - f_minus) / denom

        if not math.isfinite(loss_f) or not np.all(np.isfinite(grad)):
            stop_reason = "nonfinite_gradient"
            break

        if loss_f < best_fit_loss:
            best_fit_loss = loss_f
            best_fit_z = z.copy()

        # Zero frozen dimensions & clip global norm
        for i, is_f in enumerate(frozen):
            if is_f:
                grad[i] = 0.0
        gnorm = float(np.linalg.norm(grad))
        if grad_clip > 0.0 and gnorm > float(grad_clip):
            grad = grad * (float(grad_clip) / gnorm)

        step += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)
        z_next = z - float(learning_rate) * m_hat / (np.sqrt(v_hat) + float(eps))
        z = np.clip(z_next, lo, hi)
        for i, is_f in enumerate(frozen):
            if is_f:
                z[i] = float(z0[i]) if z0 is not None else 0.0

        val_logged: float | None = None
        if validate_every > 0 and (step % int(validate_every) == 0 or step == int(steps)):
            vr = evaluate_val(z)
            vj = float(vr.val_j if vr.val_j is not None else vr.loss_f)
            val_logged = vj
            if best_val_j is None or vj < best_val_j - float(min_delta_db):
                best_val_j = vj
                best_val_z = z.copy()
                best_val_hit = float(vr.hit_rate_pct)
                no_improve_checks = 0
            else:
                if vj < best_val_j:
                    best_val_j = vj
                    best_val_z = z.copy()
                    best_val_hit = float(vr.hit_rate_pct)
                no_improve_checks += 1

        if steps_path is not None:
            _append_jsonl(
                steps_path,
                {
                    "step": int(step),
                    "loss_f": float(loss_f),
                    "grad_norm": float(gnorm),
                    "val_j": val_logged,
                    "gpu_seconds": float(gpu_used),
                    "z": z.tolist(),
                },
            )
        _persist("running")

        if patience > 0 and no_improve_checks >= int(patience):
            stop_reason = "early_stop_patience"
            break

    _persist("completed")
    return {
        "method": method_label,
        "grad_mode": grad_mode,
        "stop_reason": stop_reason,
        "steps": int(step),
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
