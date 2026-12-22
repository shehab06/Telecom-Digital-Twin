"""Paired spatial bootstrap reporting, acceptance gate evaluation, and comparison tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.materials.state import atomic_write_json


def paired_block_bootstrap(
    cand_abs_err: np.ndarray,
    ctrl_abs_err: np.ndarray,
    block_ids: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap over 50 m spatial blocks for mean(cand_abs_err - ctrl_abs_err)."""
    diff = np.asarray(cand_abs_err, dtype=np.float64) - np.asarray(ctrl_abs_err, dtype=np.float64)
    blocks = np.asarray(block_ids)
    if len(diff) == 0:
        return {"mean_diff_db": float("nan"), "ci_low_db": float("nan"), "ci_high_db": float("nan")}

    unique_blocks, inv = np.unique(blocks, return_inverse=True)
    n_b = len(unique_blocks)
    sums = np.bincount(inv, weights=diff, minlength=n_b)
    cnts = np.bincount(inv, minlength=n_b).astype(np.float64)

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_resamples), dtype=np.float64)
    for r in range(int(n_resamples)):
        idx = rng.integers(0, n_b, size=n_b)
        tot_cnt = float(np.sum(cnts[idx]))
        boot[r] = float(np.sum(sums[idx]) / tot_cnt) if tot_cnt > 0 else float("nan")

    lo = float(np.nanpercentile(boot, 100.0 * (alpha / 2.0)))
    hi = float(np.nanpercentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean_diff_db": float(np.mean(diff)),
        "ci_low_db": lo,
        "ci_high_db": hi,
        "n_blocks": int(n_b),
        "n_tiles": int(len(diff)),
    }


def evaluate_acceptance_gate(
    control_seed_scores: list[dict[str, float]],
    candidate_seed_scores: list[dict[str, float]],
    *,
    min_improvement_db: float = 0.2,
    max_hit_rate_drop_pp: float = 1.0,
) -> dict[str, Any]:
    """Enforce the locked selection rule across production validation seeds.

    Requires:
      1. Mean validation J improved by at least ``min_improvement_db`` over control.
      2. Every matched seed improves over control (delta_j < 0).
      3. Mean hit-rate drop does not exceed ``max_hit_rate_drop_pp`` percentage points.
    """
    if len(control_seed_scores) == 0 or len(control_seed_scores) != len(candidate_seed_scores):
        return {
            "accepted": False,
            "reason": "mismatched_or_missing_seed_scores",
            "mean_improvement_db": None,
            "all_seeds_improved": False,
            "hit_rate_delta_pp": None,
        }

    ctrl_js = [float(s["j_db"]) for s in control_seed_scores]
    cand_js = [float(s["j_db"]) for s in candidate_seed_scores]
    ctrl_hits = [float(s["hit_rate_pct"]) for s in control_seed_scores]
    cand_hits = [float(s["hit_rate_pct"]) for s in candidate_seed_scores]

    deltas = [c - k for c, k in zip(ctrl_js, cand_js)]  # positive = improvement
    mean_imp = float(np.mean(deltas))
    all_improved = all(d > 0.0 for d in deltas)
    hit_delta_pp = float(np.mean(cand_hits) - np.mean(ctrl_hits))
    hit_ok = hit_delta_pp >= -float(max_hit_rate_drop_pp)
    imp_ok = mean_imp >= float(min_improvement_db)
    accepted = bool(imp_ok and all_improved and hit_ok)

    reasons = []
    if not imp_ok:
        reasons.append(f"mean_improvement {mean_imp:.3f} dB < {min_improvement_db:.3f} dB")
    if not all_improved:
        reasons.append("not all production seeds improved")
    if not hit_ok:
        reasons.append(f"hit_rate drop {hit_delta_pp:.2f} pp exceeds -{max_hit_rate_drop_pp:.2f} pp")

    return {
        "accepted": accepted,
        "reason": "passed" if accepted else "; ".join(reasons),
        "mean_control_j_db": float(np.mean(ctrl_js)),
        "mean_candidate_j_db": float(np.mean(cand_js)),
        "mean_improvement_db": mean_imp,
        "per_seed_improvement_db": deltas,
        "all_seeds_improved": all_improved,
        "hit_rate_delta_pp": hit_delta_pp,
    }


def select_winning_method(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select qualifying method with lowest mean validation J (tie-break by GPU cost)."""
    qualifying = [e for e in entries if e.get("acceptance", {}).get("accepted")]
    if not qualifying:
        return None
    return min(
        qualifying,
        key=lambda e: (
            float(e["acceptance"]["mean_candidate_j_db"]),
            float(e.get("gpu_seconds", float("inf"))),
        ),
    )


def write_comparison_artifacts(
    materials_dir: Path,
    entries: list[dict[str, Any]],
    *,
    control_entry: dict[str, Any] | None = None,
    winner: dict[str, Any] | None = None,
    holdout_unlocked: bool = False,
) -> tuple[Path, Path]:
    """Write ``comparison.json`` and ``comparison.csv`` under ``outputs/runs/<run>/materials/``."""
    out_dir = Path(materials_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "holdout_unlocked": bool(holdout_unlocked),
        "winner_method": winner["method"] if winner else "control",
        "control": control_entry,
        "methods": entries,
    }
    json_path = atomic_write_json(out_dir / "comparison.json", payload)

    csv_path = out_dir / "comparison.csv"
    fieldnames = [
        "method",
        "status",
        "grad_mode",
        "tx_source",
        "best_fit_loss",
        "best_val_j",
        "best_val_hit_rate_pct",
        "accepted",
        "acceptance_reason",
        "mean_improvement_db",
        "hit_rate_delta_pp",
        "gpu_seconds",
        "wall_seconds",
        "forward_rays",
        "backward_passes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in entries:
            acc = e.get("acceptance", {})
            writer.writerow(
                {
                    "method": e.get("method"),
                    "status": e.get("status", "completed"),
                    "grad_mode": e.get("grad_mode", "none"),
                    "tx_source": e.get("tx_source", "baseline"),
                    "best_fit_loss": e.get("best_fit_loss"),
                    "best_val_j": e.get("best_val_j"),
                    "best_val_hit_rate_pct": e.get("best_val_hit_rate_pct"),
                    "accepted": acc.get("accepted"),
                    "acceptance_reason": acc.get("reason"),
                    "mean_improvement_db": acc.get("mean_improvement_db"),
                    "hit_rate_delta_pp": acc.get("hit_rate_delta_pp"),
                    "gpu_seconds": e.get("gpu_seconds"),
                    "wall_seconds": e.get("wall_seconds"),
                    "forward_rays": e.get("forward_rays"),
                    "backward_passes": e.get("backward_passes"),
                }
            )
    return json_path, csv_path
