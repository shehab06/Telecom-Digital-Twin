"""CLI entry point for the Vienna Digital Twin material optimization benchmark.

Subcommands:
  prepare   - Build split, observations, building groups, and partitioned control scene.
  ablation  - Validate the 9-category ITU material library across all active EARFCNs.
  smoke     - Check environment, material binding round-trip, and run AD/FD gradient probe.
  fit       - Run one optimizer (bo, adam, lbfgsb, pso, pso_adam, or bo_categorical).
  finalize  - Enforce acceptance gate and write comparison.json / comparison.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config, resolve_material_optimization_config
from src.materials import MATERIAL_METHODS
from src.materials.report import evaluate_acceptance_gate, select_winning_method, write_comparison_artifacts
from src.materials.prepare import prepare_inputs, resolve_tx_table
from src.materials.state import (
    NINE_CATEGORY_LIBRARY,
    atomic_write_json,
    build_material_state,
    file_sha256,
    load_material_state,
    save_material_state,
    validate_material_library,
)


def cmd_prepare(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(run_name=args.run_name)
    mat_cfg = resolve_material_optimization_config(cfg)
    paths = cfg["paths"]
    obs_cfg = mat_cfg["observations"]
    sel_cfg = mat_cfg["selection"]

    if args.tx_source:
        mat_cfg["tx_source"] = args.tx_source
    if args.max_groups is not None:
        sel_cfg["max_groups"] = int(args.max_groups)
    if args.radius_m is not None:
        obs_cfg["radius_m"] = None if args.radius_m < 0 else float(args.radius_m)

    return prepare_inputs(cfg, mat_cfg, pd.read_parquet(paths["scanner_parquet"]))


def cmd_ablation(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(run_name=args.run_name)
    earfcns = [int(e) for e in cfg["rf"]["earfcns"]]
    report = validate_material_library(NINE_CATEGORY_LIBRARY, earfcns)
    out_path = cfg["paths"]["materials_dir"] / "ablation_9cat" / "library_validation.json"
    atomic_write_json(out_path, report)
    status = "PASS" if report["valid"] else f"ISSUES ({len(report['errors'])})"
    print(f"9-category ITU material library validation: {status} -> {out_path}")
    return report


def cmd_smoke(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(run_name=args.run_name)
    earfcns = [int(e) for e in cfg["rf"]["earfcns"]]
    mat_cfg = resolve_material_optimization_config(cfg)
    cat_lib = validate_material_library(mat_cfg["bo_categorical"]["categories"], earfcns)

    gpu_info: dict[str, Any] = {"cuda_ad_available": False, "variant": None}
    try:
        import drjit as dr  # type: ignore
        import mitsuba as mi  # type: ignore

        gpu_info["variant"] = str(mi.variant())
        gpu_info["cuda_ad_available"] = bool(
            dr.has_backend(dr.JitBackend.CUDA) and str(mi.variant()).startswith("cuda_ad")
        )
    except Exception as exc:
        gpu_info["error"] = str(exc)

    summary = {
        "run_name": cfg.get("run_name") or "default",
        "physics_profile": cfg["ray_tracing"],
        "gpu": gpu_info,
        "category_library_valid": bool(cat_lib["valid"]),
        "note": (
            "Ready for GPU smoke/fit."
            if gpu_info["cuda_ad_available"]
            else "CUDA/Dr.Jit AD runtime not available locally; run smoke/fit on Colab GPU."
        ),
    }
    out_path = cfg["paths"]["materials_dir"] / "shared" / "smoke.json"
    atomic_write_json(out_path, summary)
    print(json.dumps(summary, indent=2))
    return summary


def cmd_fit(args: argparse.Namespace) -> dict[str, Any]:
    from src.materials.adam import run_adam
    from src.materials.bayes import run_categorical_bo, run_continuous_bo
    from src.materials.forward import SionnaMaterialEvaluator
    from src.materials.pso import run_pso
    from src.materials.pso_adam import run_pso_adam
    from src.materials.state import latent_bounds_for_groups

    cfg = load_config(run_name=args.run_name)
    mat_cfg = resolve_material_optimization_config(cfg)
    method = str(args.method)
    if method not in MATERIAL_METHODS:
        raise ValueError(f"Unknown method {method!r}. Expected one of {MATERIAL_METHODS}.")

    mat_dir = cfg["paths"]["materials_dir"]
    shared_dir = mat_dir / "shared"
    shared_inputs_path = shared_dir / "inputs.json"
    if not shared_inputs_path.exists():
        raise FileNotFoundError(
            f"Shared experiment inputs missing at {shared_inputs_path}. Run `python -m src.materials prepare` first."
        )

    # Verify CUDA GPU runtime before attempting live Sionna RT fitting
    try:
        import drjit as dr  # type: ignore
        import mitsuba as mi  # type: ignore
        import sionna.rt  # noqa: F401  # initializes Mitsuba variant to cuda_ad_mono_polarized

        if mi.variant() is None and dr.has_backend(dr.JitBackend.CUDA):
            mi.set_variant("cuda_ad_mono_polarized")
        if not (dr.has_backend(dr.JitBackend.CUDA) and str(mi.variant()).startswith("cuda_ad")):
            raise RuntimeError(f"Mitsuba variant {mi.variant()!r} is not CUDA AD.")
    except Exception as exc:
        raise RuntimeError(
            f"Live material fitting for {method!r} requires a CUDA/Dr.Jit Sionna RT GPU runtime: {exc}"
        ) from exc

    inputs = json.loads(shared_inputs_path.read_text(encoding="utf-8"))
    group_ids = list(inputs["group_ids"])
    tx_source = str(inputs.get("tx_source", "baseline"))
    obs_df = pd.read_parquet(shared_dir / "observations.parquet")
    cells_df, _ = resolve_tx_table(cfg, {"tx_source": tx_source})
    tx_path = (cfg["paths"]["calibrated_dir"] / "calibrated_cells_4km.parquet"
               if tx_source == "calibrated" else cfg["paths"]["cells_parquet"])
    tx_hash = file_sha256(tx_path)
    if inputs.get("frozen_tx_sha256", tx_hash) != tx_hash:
        raise ValueError("Transmitter inventory changed after material preparation")
    if inputs.get("attribution", {}).get("mode") == "regions":
        mat_cfg = inputs["resolved_config"]
    scene_xml = shared_dir / "scene" / "scene.xml"

    out_dir = mat_dir / method
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluator = SionnaMaterialEvaluator(
        cfg,
        scene_xml_path=scene_xml,
        obs_df=obs_df,
        cells_df=cells_df,
        group_ids=group_ids,
        mat_cfg=mat_cfg,
    )

    freeze_scat = not bool(cfg["ray_tracing"].get("diffuse_reflection", True))
    lower, upper, frozen = latent_bounds_for_groups(
        len(group_ids),
        float(cfg["scene"]["building_scattering_coefficient"]),
        freeze_scattering=freeze_scat,
    )

    gpu_budget = mat_cfg["benchmark"].get("gpu_seconds")
    wall_budget = mat_cfg["benchmark"].get("wall_seconds")
    seed = int(mat_cfg.get("seed", 42))
    t_fit_start = time.perf_counter()

    # Pre-flight AD/FD gradient probe for gradient-based methods
    grad_mode = "none"
    if method in ("adam", "lbfgsb", "pso_adam"):
        probe = evaluator.run_preflight_probe(lower, upper, frozen)
        atomic_write_json(out_dir / "gradient_probe.json", probe)
        grad_mode = "ad" if probe["passed"] else "fd"
        print(
            f"[probe] {method}: passed={probe['passed']} -> using grad_mode={grad_mode!r} ({probe['reason']})",
            flush=True,
        )

    # Stage 1 (when multiple clusters exist): optimize one global material across all buildings,
    # then warm-start the cluster optimization from that global solution.
    z0_cluster: np.ndarray | None = None
    prior_cat = str(cfg["scene"]["building_material"])
    global_summary: dict[str, Any] | None = None
    if len(group_ids) > 1:
        global_dir = out_dir / "global_phase"
        global_summary_path = global_dir / "summary.json"
        if bool(args.resume) and global_summary_path.exists():
            global_summary = json.loads(global_summary_path.read_text(encoding="utf-8"))
        else:
            global_dir.mkdir(parents=True, exist_ok=True)
            g_wall = float(wall_budget) * 0.30 if wall_budget is not None else None
            g_gpu = float(gpu_budget) * 0.30 if gpu_budget is not None else None
            print(f"[fit] {method}: stage 1/2 global optimization (all buildings shared)...", flush=True)
            if method == "bo_categorical":
                cats = list(mat_cfg["bo_categorical"]["categories"])
                best_cat = prior_cat
                best_cat_j = float("inf")
                g_gpu_used = 0.0
                g_rays = 0
                for cat in cats:
                    if g_wall is not None and (time.perf_counter() - t_fit_start) >= g_wall:
                        break
                    res_c = evaluator.evaluate_val_cats({gid: cat for gid in group_ids})
                    cj = float(res_c.val_j if res_c.val_j is not None else res_c.loss_f)
                    g_gpu_used += float(res_c.gpu_seconds)
                    g_rays += int(res_c.forward_rays)
                    if cj < best_cat_j:
                        best_cat_j = cj
                        best_cat = cat
                global_summary = {
                    "method": "bo_categorical_global",
                    "best_val_category": best_cat,
                    "best_val_j": best_cat_j,
                    "gpu_seconds": g_gpu_used,
                    "forward_rays": g_rays,
                }
            else:
                from dataclasses import replace

                n_groups = len(group_ids)
                g_lo, g_hi, g_frozen = latent_bounds_for_groups(
                    1,
                    float(cfg["scene"]["building_scattering_coefficient"]),
                    freeze_scattering=freeze_scat,
                )

                def _expand_g(z3: np.ndarray) -> np.ndarray:
                    return np.tile(np.asarray(z3, dtype=np.float64).reshape(3), n_groups)

                def _eval_fit_g(z3: np.ndarray, need_grad: bool = False):
                    res_g = evaluator.evaluate_fit(_expand_g(z3), need_grad=need_grad)
                    if need_grad and res_g.grad is not None:
                        grad_sum = np.asarray(res_g.grad, dtype=np.float64).reshape(n_groups, 3).sum(axis=0)
                        return replace(res_g, grad=grad_sum)
                    return res_g

                def _eval_val_g(z3: np.ndarray):
                    return evaluator.evaluate_val(_expand_g(z3))

                if method == "bo":
                    bo_cfg = mat_cfg["bo"]
                    global_summary = run_continuous_bo(
                        lambda z3: _eval_fit_g(z3, False),
                        _eval_val_g,
                        g_lo,
                        g_hi,
                        frozen_mask=g_frozen,
                        warm_starts=int(bo_cfg.get("global_warm_starts", 4)),
                        guided_trials=int(bo_cfg.get("global_guided_trials", 4)),
                        xi_db=float(bo_cfg["xi_db"]),
                        pool_size=int(bo_cfg["pool_size"]),
                        seed=seed,
                        gpu_budget_s=g_gpu,
                        wall_budget_s=g_wall,
                        out_dir=global_dir,
                        resume=bool(args.resume),
                    )
                elif method == "adam":
                    a_cfg = mat_cfg["adam"]
                    global_summary = run_adam(
                        _eval_fit_g,
                        _eval_val_g,
                        g_lo,
                        g_hi,
                        frozen_mask=g_frozen,
                        grad_mode=grad_mode,
                        learning_rate=float(a_cfg["learning_rate"]),
                        beta1=float(a_cfg["beta1"]),
                        beta2=float(a_cfg["beta2"]),
                        eps=float(a_cfg["eps"]),
                        grad_clip=float(a_cfg["grad_clip"]),
                        steps=int(a_cfg.get("global_steps", 4)),
                        validate_every=max(1, min(2, int(a_cfg.get("global_steps", 4)))),
                        patience=int(a_cfg["patience"]),
                        min_delta_db=float(a_cfg["min_delta_db"]),
                        seed=seed,
                        gpu_budget_s=g_gpu,
                        wall_budget_s=g_wall,
                        out_dir=global_dir,
                        resume=bool(args.resume),
                    )
                elif method == "lbfgsb":
                    from src.materials.lbfgsb import run_lbfgsb

                    l_cfg = mat_cfg["lbfgsb"]
                    global_summary = run_lbfgsb(
                        _eval_fit_g,
                        _eval_val_g,
                        g_lo,
                        g_hi,
                        frozen_mask=g_frozen,
                        grad_mode=grad_mode,
                        maxcor=int(l_cfg["maxcor"]),
                        maxls=int(l_cfg["maxls"]),
                        gtol=float(l_cfg["gtol"]),
                        gpu_budget_s=g_gpu,
                        wall_budget_s=g_wall,
                        out_dir=global_dir,
                        resume=bool(args.resume),
                    )
                else:  # pso or pso_adam
                    p_cfg = mat_cfg["pso"]
                    global_summary = run_pso(
                        lambda z3: _eval_fit_g(z3, False),
                        _eval_val_g,
                        g_lo,
                        g_hi,
                        frozen_mask=g_frozen,
                        n_particles=int(p_cfg.get("global_particles", 4)),
                        max_generations=int(p_cfg.get("global_generations", 3)),
                        inertia=float(p_cfg["inertia"]),
                        cognitive=float(p_cfg["cognitive"]),
                        social=float(p_cfg["social"]),
                        vmax=float(p_cfg["vmax"]),
                        stagnation_generations=int(p_cfg["stagnation_generations"]),
                        min_delta_db=float(p_cfg["min_delta_db"]),
                        seed=seed,
                        gpu_budget_s=g_gpu,
                        wall_budget_s=g_wall,
                        out_dir=global_dir,
                        resume=bool(args.resume),
                    )
            atomic_write_json(global_summary_path, global_summary)
        if method == "bo_categorical":
            prior_cat = str(global_summary["best_val_category"])
            print(f"[fit] {method}: global winner={prior_cat!r} (val_j={global_summary.get('best_val_j')})", flush=True)
        else:
            z0_cluster = np.tile(np.asarray(global_summary["best_val_z"], dtype=np.float64).reshape(3), len(group_ids))
            print(f"[fit] {method}: global winner val_j={global_summary.get('best_val_j')} -> warm-starting {len(group_ids)} clusters", flush=True)

    g_gpu_spent = float(global_summary.get("gpu_seconds", 0.0)) if global_summary else 0.0
    rem_gpu = max(0.0, float(gpu_budget) - g_gpu_spent) if gpu_budget is not None else None
    rem_wall = max(0.0, float(wall_budget) - (time.perf_counter() - t_fit_start)) if wall_budget is not None else None

    print(f"[fit] Running {method} on groups={group_ids} (tx_source={tx_source}, resume={args.resume})...", flush=True)
    if method == "bo":
        bo_cfg = mat_cfg["bo"]
        result = run_continuous_bo(
            lambda z: evaluator.evaluate_fit(z, need_grad=False),
            evaluator.evaluate_val,
            lower,
            upper,
            z0=z0_cluster,
            frozen_mask=frozen,
            warm_starts=int(bo_cfg["warm_starts"]),
            guided_trials=int(bo_cfg["guided_trials"]),
            xi_db=float(bo_cfg["xi_db"]),
            pool_size=int(bo_cfg["pool_size"]),
            seed=seed,
            gpu_budget_s=rem_gpu,
            wall_budget_s=rem_wall,
            out_dir=out_dir,
            resume=bool(args.resume),
        )
    elif method == "adam":
        a_cfg = mat_cfg["adam"]
        result = run_adam(
            evaluator.evaluate_fit,
            evaluator.evaluate_val,
            lower,
            upper,
            z0=z0_cluster,
            frozen_mask=frozen,
            grad_mode=grad_mode,
            learning_rate=float(a_cfg["learning_rate"]),
            beta1=float(a_cfg["beta1"]),
            beta2=float(a_cfg["beta2"]),
            eps=float(a_cfg["eps"]),
            grad_clip=float(a_cfg["grad_clip"]),
            steps=int(a_cfg["steps"]),
            validate_every=int(a_cfg["smoke_validate_every"]),
            patience=int(a_cfg["patience"]),
            min_delta_db=float(a_cfg["min_delta_db"]),
            seed=seed,
            gpu_budget_s=rem_gpu,
            wall_budget_s=rem_wall,
            out_dir=out_dir,
            resume=bool(args.resume),
        )
    elif method == "lbfgsb":
        from src.materials.lbfgsb import run_lbfgsb

        l_cfg = mat_cfg["lbfgsb"]
        result = run_lbfgsb(
            evaluator.evaluate_fit,
            evaluator.evaluate_val,
            lower,
            upper,
            z0=z0_cluster,
            frozen_mask=frozen,
            grad_mode=grad_mode,
            maxcor=int(l_cfg["maxcor"]),
            maxls=int(l_cfg["maxls"]),
            gtol=float(l_cfg["gtol"]),
            gpu_budget_s=rem_gpu,
            wall_budget_s=rem_wall,
            out_dir=out_dir,
            resume=bool(args.resume),
        )
    elif method == "pso":
        p_cfg = mat_cfg["pso"]
        result = run_pso(
            lambda z: evaluator.evaluate_fit(z, need_grad=False),
            evaluator.evaluate_val,
            lower,
            upper,
            z0=z0_cluster,
            frozen_mask=frozen,
            n_particles=int(p_cfg["particles"]),
            max_generations=int(p_cfg.get("max_generations", 4)),
            inertia=float(p_cfg["inertia"]),
            cognitive=float(p_cfg["cognitive"]),
            social=float(p_cfg["social"]),
            vmax=float(p_cfg["vmax"]),
            stagnation_generations=int(p_cfg["stagnation_generations"]),
            min_delta_db=float(p_cfg["min_delta_db"]),
            seed=seed,
            gpu_budget_s=rem_gpu,
            wall_budget_s=rem_wall,
            out_dir=out_dir,
            resume=bool(args.resume),
        )
    elif method == "pso_adam":
        p_cfg = mat_cfg["pso"]
        a_cfg = mat_cfg["adam"]
        h_cfg = mat_cfg["pso_adam"]
        result = run_pso_adam(
            lambda z: evaluator.evaluate_fit(z, need_grad=False),
            evaluator.evaluate_fit,
            evaluator.evaluate_val,
            lower,
            upper,
            z0=z0_cluster,
            frozen_mask=frozen,
            grad_mode=grad_mode,
            pso_fraction=float(h_cfg["pso_fraction"]),
            gpu_budget_s=rem_gpu,
            wall_budget_s=rem_wall,
            n_particles=int(h_cfg.get("pso_particles", p_cfg["particles"])),
            max_generations=int(h_cfg.get("pso_generations", p_cfg.get("max_generations", 3))),
            adam_steps=int(h_cfg.get("adam_steps", a_cfg["steps"])),
            learning_rate=float(a_cfg["learning_rate"]),
            validate_every=min(int(a_cfg["smoke_validate_every"]), int(h_cfg.get("adam_steps", a_cfg["steps"]))),
            seed=seed,
            out_dir=out_dir,
            resume=bool(args.resume),
        )
    else:  # bo_categorical
        c_cfg = mat_cfg["bo_categorical"]
        result = run_categorical_bo(
            evaluator.evaluate_fit_cats,
            evaluator.evaluate_val_cats,
            group_ids=group_ids,
            categories=list(c_cfg["categories"]),
            prior_category=prior_cat,
            warm_starts=int(c_cfg["warm_starts"]),
            trials=int(c_cfg["trials"]),
            xi_db=float(c_cfg["xi_db"]),
            kernel_name=str(c_cfg["kernel"]),
            seed=seed,
            gpu_budget_s=rem_gpu,
            wall_budget_s=rem_wall,
            out_dir=out_dir,
            resume=bool(args.resume),
        )
    if global_summary is not None:
        result["global_phase"] = global_summary
        result["gpu_seconds"] = float(result.get("gpu_seconds", 0.0)) + g_gpu_spent
        result["forward_rays"] = int(result.get("forward_rays", 0)) + int(global_summary.get("forward_rays", 0))
        result["wall_seconds"] = float(time.perf_counter() - t_fit_start)

    # Production scoring is a separate pass over the saved finalists.
    if method == "bo_categorical":
        state = build_material_state(
            method=method,
            group_ids=group_ids,
            earfcns=[int(e) for e in cfg["rf"]["earfcns"]],
            prior_material=str(cfg["scene"]["building_material"]),
            prior_scattering=float(cfg["scene"]["building_scattering_coefficient"]),
            categories_by_group=result["best_val_categories"],
            scene_xml_rel="materials/shared/scene/scene.xml",
            split_sha256=inputs["split"]["split_sha256"],
            tx_source=tx_source,
            tx_sha256=tx_hash,
            scene_sha256=inputs["partition"]["scene_sha256"],
            selected_checkpoint={"best_val_j": result.get("best_val_j")},
        )
    else:
        state = build_material_state(
            method=method,
            group_ids=group_ids,
            earfcns=[int(e) for e in cfg["rf"]["earfcns"]],
            prior_material=str(cfg["scene"]["building_material"]),
            prior_scattering=float(cfg["scene"]["building_scattering_coefficient"]),
            latent_vector=result["best_val_z"],
            scene_xml_rel="materials/shared/scene/scene.xml",
            split_sha256=inputs["split"]["split_sha256"],
            tx_source=tx_source,
            tx_sha256=tx_hash,
            scene_sha256=inputs["partition"]["scene_sha256"],
            selected_checkpoint={"best_val_j": result.get("best_val_j")},
        )
    save_material_state(state, out_dir / "state.json")
    atomic_write_json(out_dir / "summary.json", result)
    print(
        f"[fit] Done {method}: best_val_j={result.get('best_val_j')} | "
        f"gpu_s={result.get('gpu_seconds'):.2f}s | saved -> {out_dir}",
        flush=True,
    )
    return result


def _score_production(cfg: dict, mat_cfg: dict, methods: list[str]) -> None:
    from src.materials.forward import SionnaMaterialEvaluator

    root = cfg["paths"]["materials_dir"]
    shared = root / "shared"
    inputs = json.loads((shared / "inputs.json").read_text(encoding="utf-8"))
    cells, _ = resolve_tx_table(cfg, inputs)
    evaluator = SionnaMaterialEvaluator(
        cfg, scene_xml_path=shared / "scene" / "scene.xml",
        obs_df=pd.read_parquet(shared / "observations.parquet"),
        cells_df=cells, group_ids=inputs["group_ids"],
        mat_cfg={**mat_cfg, "search": {**mat_cfg["search"], "samples_per_tx": None}},
    )
    if not evaluator.val_by_e:
        raise ValueError("No inner-validation observations on the material panel.")

    for method in ["control", *methods]:
        state = load_material_state(root / method / "state.json")
        if (state["split_sha256"] != inputs["split"]["split_sha256"]
                or state["scene_sha256"] != inputs["partition"]["scene_sha256"]
                or state["group_ids"] != inputs["group_ids"]
                or state["tx_source"] != inputs["tx_source"]):
            raise ValueError(f"{method} state does not match the prepared material experiment")
        scores = []
        for seed in mat_cfg["acceptance"]["seeds"]:
            print(f"[validation] {method}, seed={seed}", flush=True)
            if state["categories_by_group"] is not None:
                result = evaluator.evaluate_val_cats(state["categories_by_group"], seed=seed)
            else:
                result = evaluator.evaluate_val(np.asarray(state["latent_vector"]), seed=seed)
            if not np.isfinite([result.val_j, result.hit_rate_pct]).all():
                raise ValueError(f"Invalid validation scores for {method}, seed={seed}")
            scores.append({"seed": seed, "j_db": result.val_j, "hit_rate_pct": result.hit_rate_pct})
        atomic_write_json(root / method / "production_scores.json", scores)


def cmd_finalize(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(run_name=args.run_name)
    mat_dir = cfg["paths"]["materials_dir"]
    mat_cfg = resolve_material_optimization_config(cfg)
    acc_cfg = mat_cfg["acceptance"]

    entries: list[dict[str, Any]] = []
    methods = args.methods or list(MATERIAL_METHODS)
    if getattr(args, "score_production", False):
        _score_production(cfg, mat_cfg, methods)
    ctrl_scores_path = mat_dir / "control" / "production_scores.json"
    ctrl_scores = json.loads(ctrl_scores_path.read_text(encoding="utf-8")) if ctrl_scores_path.exists() else []

    for m in methods:
        state_path = mat_dir / m / "state.json"
        if not state_path.exists():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        scores_path = mat_dir / m / "production_scores.json"
        cand_scores = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else []
        acc = evaluate_acceptance_gate(
            ctrl_scores,
            cand_scores,
            min_improvement_db=float(acc_cfg["min_improvement_db"]),
            max_hit_rate_drop_pp=float(acc_cfg["max_hit_rate_drop_pp"]),
        )
        summary_path = mat_dir / m / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        entries.append({**summary, "method": m, "tx_source": state.get("tx_source", "baseline"), "acceptance": acc})

    winner = select_winning_method(entries)
    json_path, csv_path = write_comparison_artifacts(
        mat_dir, entries, winner=winner, holdout_unlocked=False,
        control_entry={"production_scores": ctrl_scores} if ctrl_scores else None,
    )
    print(f"Finalized {len(entries)} methods -> {json_path} | winner={winner['method'] if winner else 'control'}")
    return {"winner": winner["method"] if winner else "control", "json_path": str(json_path), "csv_path": str(csv_path)}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Vienna Digital Twin material optimization CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("prepare", help="Prepare splits, observations, building groups, and control scene.")
    sp.add_argument("--run-name", type=str, default=None)
    sp.add_argument("--tx-source", choices=("baseline", "calibrated"), default=None)
    sp.add_argument("--max-groups", type=int, default=None)
    sp.add_argument("--radius-m", type=float, default=None, help="Radius in meters (-1 for unlimited).")
    sp.set_defaults(func=cmd_prepare)

    sa = sub.add_parser("ablation", help="Validate 9-category ITU material library across active EARFCNs.")
    sa.add_argument("--run-name", type=str, default=None)
    sa.set_defaults(func=cmd_ablation)

    ss = sub.add_parser("smoke", help="Check runtime, categories, and physics configuration.")
    ss.add_argument("--run-name", type=str, default=None)
    ss.set_defaults(func=cmd_smoke)

    sf = sub.add_parser("fit", help="Run one material optimizer.")
    sf.add_argument("--run-name", type=str, default=None)
    sf.add_argument("--method", choices=MATERIAL_METHODS, required=True)
    sf.add_argument("--resume", action="store_true")
    sf.set_defaults(func=cmd_fit)

    sn = sub.add_parser("finalize", help="Compare completed runs and enforce acceptance gate.")
    sn.add_argument("--run-name", type=str, default=None)
    sn.add_argument("--score-production", action="store_true",
                    help="Re-evaluate control and finalists at production fidelity on inner validation.")
    sn.add_argument("--methods", nargs="+", choices=MATERIAL_METHODS, default=None)
    sn.set_defaults(func=cmd_finalize)

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
