"""Bayesian optimization for continuous (bo) and categorical (bo_categorical) material search."""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.materials.forward import EvalResult
from src.materials.state import atomic_write_json


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def expected_improvement_min(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_y: float,
    *,
    xi: float = 0.01,
) -> np.ndarray:
    """Expected improvement for *minimization*."""
    mu_a = np.asarray(mu, dtype=np.float64)
    s_a = np.asarray(sigma, dtype=np.float64)
    improvement = float(best_y) - mu_a - float(xi)
    ei = np.zeros_like(mu_a)
    pos = s_a > 1e-12
    if np.any(pos):
        z = improvement[pos] / s_a[pos]
        ei[pos] = improvement[pos] * _norm_cdf(z) + s_a[pos] * _norm_pdf(z)
    if np.any(~pos):
        ei[~pos] = np.maximum(improvement[~pos], 0.0)
    return ei


def _fit_gp(X: np.ndarray, y: np.ndarray, *, kernel_name: str = "matern", seed: int = 42) -> Any:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel

    base = Matern(nu=2.5) if kernel_name == "matern" else RBF()
    kernel = base + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1))
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        random_state=int(seed),
        n_restarts_optimizer=1,
    )
    gp.fit(X, y)
    return gp


def _latin_hypercube(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    if n_samples <= 0 or dim <= 0:
        return np.zeros((0, dim), dtype=np.float64)
    u = np.zeros((n_samples, dim), dtype=np.float64)
    for d in range(dim):
        perm = rng.permutation(n_samples)
        u[:, d] = (perm + rng.random(n_samples)) / float(n_samples)
    return u


def _active_dims(frozen_mask: list[bool] | None, dim: int) -> list[int]:
    if frozen_mask is None:
        return list(range(dim))
    return [i for i in range(dim) if not frozen_mask[i]]


def _is_duplicate(cand: np.ndarray, seen: list[np.ndarray], tol: float = 1e-6) -> bool:
    for prev in seen:
        if np.max(np.abs(cand - prev)) <= tol:
            return True
    return False


def _save_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=False) + "\n")


def run_continuous_bo(
    evaluate_fit: Callable[[np.ndarray], EvalResult],
    evaluate_val: Callable[[np.ndarray], EvalResult],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    z0: np.ndarray | None = None,
    frozen_mask: list[bool] | None = None,
    warm_starts: int = 10,
    guided_trials: int = 15,
    xi_db: float = 0.01,
    pool_size: int = 2048,
    seed: int = 42,
    gpu_budget_s: float | None = None,
    wall_budget_s: float | None = None,
    out_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run bounded continuous Bayesian optimization (Matérn GP + EI) with resume support."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    dim = len(lo)
    span = np.where(hi > lo, hi - lo, 1.0)
    active = _active_dims(frozen_mask, dim)
    prior_z = np.zeros(dim, dtype=np.float64) if z0 is None else np.clip(np.asarray(z0, dtype=np.float64).ravel(), lo, hi)
    prior_u = np.clip((prior_z - lo) / span, 0.0, 1.0)

    ckpt_path = out_dir / "checkpoints" / "bo_state.json" if out_dir is not None else None
    trials_path = out_dir / "trials.jsonl" if out_dir is not None else None

    history_u: list[np.ndarray] = []
    history_z: list[np.ndarray] = []
    history_f: list[float] = []
    gpu_used = 0.0
    forward_rays = 0
    best_val_j: float | None = None
    best_val_z: np.ndarray = prior_z.copy()
    best_val_hit: float = 0.0
    t_wall_start = time.perf_counter()

    if resume and ckpt_path is not None and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        history_u = [np.asarray(u, dtype=np.float64) for u in saved["history_u"]]
        history_z = [np.asarray(z, dtype=np.float64) for z in saved["history_z"]]
        history_f = [float(v) for v in saved["history_f"]]
        gpu_used = float(saved["gpu_seconds"])
        forward_rays = int(saved["forward_rays"])
        best_val_j = saved["best_val_j"]
        best_val_z = np.asarray(saved["best_val_z"], dtype=np.float64)
        best_val_hit = float(saved.get("best_val_hit_rate_pct", 0.0))

    rng = np.random.default_rng(int(seed))
    lhs_u = _latin_hypercube(int(warm_starts), len(active), rng)
    total_target = 1 + int(warm_starts) + int(guided_trials)

    def _to_full_u(u_act: np.ndarray) -> np.ndarray:
        u = prior_u.copy()
        for k, idx in enumerate(active):
            u[idx] = float(np.clip(u_act[k], 0.0, 1.0))
        return u

    def _decode_z(u_full: np.ndarray) -> np.ndarray:
        z = lo + u_full * span
        return np.clip(z, lo, hi)

    def _persist(status: str = "running") -> None:
        if ckpt_path is None:
            return
        atomic_write_json(
            ckpt_path,
            {
                "method": "bo",
                "status": status,
                "seed": int(seed),
                "history_u": [u.tolist() for u in history_u],
                "history_z": [z.tolist() for z in history_z],
                "history_f": [float(v) for v in history_f],
                "gpu_seconds": float(gpu_used),
                "forward_rays": int(forward_rays),
                "best_val_j": best_val_j,
                "best_val_z": best_val_z.tolist(),
                "best_val_hit_rate_pct": float(best_val_hit),
            },
        )

    stop_reason = "budget_trials"
    while len(history_u) < total_target:
        if history_u and gpu_budget_s is not None and gpu_used >= float(gpu_budget_s):
            stop_reason = "gpu_budget"
            break
        if history_u and wall_budget_s is not None and (time.perf_counter() - t_wall_start) >= float(wall_budget_s):
            stop_reason = "wall_budget"
            break

        trial_idx = len(history_u)
        if trial_idx == 0:
            u_cand = prior_u.copy()
            phase = "prior"
        elif trial_idx <= int(warm_starts):
            u_cand = _to_full_u(lhs_u[trial_idx - 1])
            phase = "warm_start"
        else:
            phase = "ei_guided"
            X = np.array([u[active] for u in history_u], dtype=np.float64)
            y = np.asarray(history_f, dtype=np.float64)
            gp = _fit_gp(X, y, kernel_name="matern", seed=int(seed) + trial_idx)
            pool_rng = np.random.default_rng(int(seed) * 1009 + trial_idx)
            pool_act = pool_rng.random((int(pool_size), len(active)))
            mu, std = gp.predict(pool_act, return_std=True)
            ei = expected_improvement_min(mu, std, float(np.min(y)), xi=float(xi_db))
            order = np.argsort(-ei)
            chosen_u = None
            for idx in order:
                cand_u = _to_full_u(pool_act[idx])
                if not _is_duplicate(cand_u, history_u):
                    chosen_u = cand_u
                    break
            if chosen_u is None:
                stop_reason = "pool_exhausted"
                break
            u_cand = chosen_u

        z_cand = _decode_z(u_cand)
        res = evaluate_fit(z_cand)
        history_u.append(u_cand)
        history_z.append(z_cand)
        history_f.append(float(res.loss_f))
        gpu_used += float(res.gpu_seconds)
        forward_rays += int(res.forward_rays)

        if trials_path is not None:
            _save_jsonl(
                trials_path,
                {
                    "trial": int(trial_idx),
                    "phase": phase,
                    "loss_f": float(res.loss_f),
                    "hit_rate_pct": float(res.hit_rate_pct),
                    "gpu_seconds": float(gpu_used),
                    "z": z_cand.tolist(),
                },
            )
        _persist("running")

    # Evaluate prior and top-2 fit candidates on inner validation
    best_idx = int(np.argmin(history_f))
    check_indices = sorted({0, best_idx} | set(np.argsort(history_f)[:2].tolist()))
    for ci in check_indices:
        v_res = evaluate_val(history_z[ci])
        vj = float(v_res.val_j if v_res.val_j is not None else v_res.loss_f)
        if best_val_j is None or vj < best_val_j:
            best_val_j = vj
            best_val_z = history_z[ci].copy()
            best_val_hit = float(v_res.hit_rate_pct)

    _persist("completed")
    return {
        "method": "bo",
        "stop_reason": stop_reason,
        "n_trials": len(history_u),
        "best_fit_loss": float(history_f[best_idx]),
        "best_fit_z": history_z[best_idx].tolist(),
        "best_val_j": float(best_val_j) if best_val_j is not None else None,
        "best_val_z": best_val_z.tolist(),
        "best_val_hit_rate_pct": float(best_val_hit),
        "gpu_seconds": float(gpu_used),
        "wall_seconds": float(time.perf_counter() - t_wall_start),
        "forward_rays": int(forward_rays),
        "backward_passes": 0,
        "grad_mode": "none",
    }


def _one_hot_encode(assignments: list[tuple[int, ...]], n_cats: int) -> np.ndarray:
    rows = []
    for a in assignments:
        vec = np.zeros(len(a) * n_cats, dtype=np.float64)
        for gi, ci in enumerate(a):
            vec[gi * n_cats + ci] = 1.0
        rows.append(vec)
    return np.vstack(rows)


def run_categorical_bo(
    evaluate_fit_cats: Callable[[dict[str, str]], EvalResult],
    evaluate_val_cats: Callable[[dict[str, str]], EvalResult],
    group_ids: list[str],
    categories: list[str],
    *,
    prior_category: str = "concrete",
    warm_starts: int = 10,
    trials: int = 25,
    xi_db: float = 0.01,
    kernel_name: str = "matern",
    seed: int = 42,
    exhaustive_limit: int = 16,
    gpu_budget_s: float | None = None,
    wall_budget_s: float | None = None,
    out_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Isolated oneTwin-style categorical BO over discrete ITU material assignments."""
    if prior_category not in categories:
        raise ValueError(f"prior_category {prior_category!r} must be included in categories={categories}.")
    k_groups = len(group_ids)
    n_cats = len(categories)
    prior_idx = categories.index(prior_category)
    prior_assign = tuple(prior_idx for _ in range(k_groups))
    total_space = n_cats ** k_groups

    rng = np.random.default_rng(int(seed))
    ckpt_path = out_dir / "checkpoints" / "bo_categorical_state.json" if out_dir is not None else None
    trials_path = out_dir / "trials.jsonl" if out_dir is not None else None

    history_a: list[tuple[int, ...]] = []
    history_j: list[float] = []
    gpu_used = 0.0
    forward_rays = 0
    t_wall_start = time.perf_counter()

    if resume and ckpt_path is not None and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        history_a = [tuple(int(v) for v in a) for a in saved["history_a"]]
        history_j = [float(v) for v in saved["history_j"]]
        gpu_used = float(saved["gpu_seconds"])
        forward_rays = int(saved["forward_rays"])

    def _to_cat_map(assign: tuple[int, ...]) -> dict[str, str]:
        return {gid: categories[ci] for gid, ci in zip(group_ids, assign)}

    def _persist(status: str = "running") -> None:
        if ckpt_path is None:
            return
        atomic_write_json(
            ckpt_path,
            {
                "method": "bo_categorical",
                "status": status,
                "kernel": kernel_name,
                "categories": list(categories),
                "group_ids": list(group_ids),
                "seed": int(seed),
                "history_a": [list(a) for a in history_a],
                "history_j": [float(v) for v in history_j],
                "gpu_seconds": float(gpu_used),
                "forward_rays": int(forward_rays),
            },
        )

    use_exhaustive = total_space <= int(exhaustive_limit)
    all_candidates: list[tuple[int, ...]] | None = None
    if total_space <= 4096:
        all_candidates = list(itertools.product(range(n_cats), repeat=k_groups))

    max_evals = total_space if use_exhaustive else min(total_space, 1 + int(trials))
    seen: set[tuple[int, ...]] = set(history_a)

    stop_reason = "exhaustive_complete" if use_exhaustive else "budget_trials"
    while len(history_a) < max_evals:
        if history_a and gpu_budget_s is not None and gpu_used >= float(gpu_budget_s):
            stop_reason = "gpu_budget"
            break
        if history_a and wall_budget_s is not None and (time.perf_counter() - t_wall_start) >= float(wall_budget_s):
            stop_reason = "wall_budget"
            break
        step = len(history_a)
        if step == 0:
            cand = prior_assign
            phase = "prior"
        elif use_exhaustive and all_candidates is not None:
            unseen = [c for c in all_candidates if c not in seen]
            if not unseen:
                break
            cand = unseen[0]
            phase = "exhaustive"
        elif step <= int(warm_starts):
            if all_candidates is not None:
                unseen = [c for c in all_candidates if c not in seen]
                if not unseen:
                    stop_reason = "space_exhausted"
                    break
                cand = unseen[int(rng.integers(0, len(unseen)))]
            else:
                cand = None
                for _ in range(512):
                    draw = tuple(int(v) for v in rng.integers(0, n_cats, size=k_groups))
                    if draw not in seen:
                        cand = draw
                        break
                if cand is None:
                    stop_reason = "pool_exhausted"
                    break
            phase = "warm_start"
        else:
            phase = "ei_guided"
            if all_candidates is not None:
                pool = [c for c in all_candidates if c not in seen]
            else:
                best_now = history_a[int(np.argmin(history_j))]
                pool_set: set[tuple[int, ...]] = set()
                # One-group mutations of incumbent + random draws
                for gi in range(k_groups):
                    for ci in range(n_cats):
                        m = list(best_now)
                        m[gi] = ci
                        t = tuple(m)
                        if t not in seen:
                            pool_set.add(t)
                for _ in range(512):
                    draw = tuple(int(v) for v in rng.integers(0, n_cats, size=k_groups))
                    if draw not in seen:
                        pool_set.add(draw)
                pool = sorted(pool_set)
            if not pool:
                stop_reason = "pool_exhausted"
                break
            X = _one_hot_encode(history_a, n_cats)
            y = np.asarray(history_j, dtype=np.float64)
            gp = _fit_gp(X, y, kernel_name=kernel_name, seed=int(seed) + step)
            Xp = _one_hot_encode(pool, n_cats)
            mu, std = gp.predict(Xp, return_std=True)
            ei = expected_improvement_min(mu, std, float(np.min(y)), xi=float(xi_db))
            cand = pool[int(np.argmax(ei))]

        res = evaluate_fit_cats(_to_cat_map(cand))
        score_j = float(res.val_j if res.val_j is not None else res.loss_f)
        history_a.append(cand)
        history_j.append(score_j)
        seen.add(cand)
        gpu_used += float(res.gpu_seconds)
        forward_rays += int(res.forward_rays)

        if trials_path is not None:
            _save_jsonl(
                trials_path,
                {
                    "trial": int(step),
                    "phase": phase,
                    "fit_j": float(score_j),
                    "categories": _to_cat_map(cand),
                    "gpu_seconds": float(gpu_used),
                },
            )
        _persist("running")

    # Re-score prior and two best assignments on inner validation
    order = np.argsort(history_j)
    val_check = sorted({0} | set(order[:2].tolist()))
    best_val_j: float | None = None
    best_val_assign = prior_assign
    best_val_hit = 0.0
    for idx in val_check:
        vr = evaluate_val_cats(_to_cat_map(history_a[idx]))
        vj = float(vr.val_j if vr.val_j is not None else vr.loss_f)
        if best_val_j is None or vj < best_val_j:
            best_val_j = vj
            best_val_assign = history_a[idx]
            best_val_hit = float(vr.hit_rate_pct)

    _persist("completed")
    return {
        "method": "bo_categorical",
        "kernel": kernel_name,
        "exhaustive": bool(use_exhaustive),
        "stop_reason": stop_reason,
        "n_trials": len(history_a),
        "search_space_size": int(total_space),
        "best_fit_j": float(np.min(history_j)),
        "best_fit_categories": _to_cat_map(history_a[int(order[0])]),
        "best_val_j": float(best_val_j) if best_val_j is not None else None,
        "best_val_categories": _to_cat_map(best_val_assign),
        "best_val_hit_rate_pct": float(best_val_hit),
        "gpu_seconds": float(gpu_used),
        "wall_seconds": float(time.perf_counter() - t_wall_start),
        "forward_rays": int(forward_rays),
        "backward_passes": 0,
    }
