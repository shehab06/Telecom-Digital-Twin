"""Fit-only TX/material alternation and matched inner-validation physics sweeps."""
from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import run_calibration
from src.config import load_config, resolve_material_optimization_config
from src.materials.forward import SionnaMaterialEvaluator
from src.materials.joint_workers import JointPanel
from src.materials.observations import prepare_observations
from src.materials.pso import run_pso
from src.materials.scene import cluster_buildings, export_partitioned_scene, load_building_index
from src.materials.state import (atomic_write_json, build_material_state, file_sha256,
                                 latent_bounds_for_groups, load_material_state, save_material_state)
from src.save_results import sync_run
from src.workers import worker_count


def expand_global(z, groups):
    """Tie every region to the same three latent material parameters."""
    return np.tile(np.asarray(z, dtype=float).reshape(3), groups)


def panel(cfg, mat, scene, groups, observations, cells):
    # Power is used separately from path gain. Refresh it after each TX update.
    powers = cells.set_index("cell_id")["rs_power_dbm"]
    if not powers.index.is_unique:
        raise ValueError("Duplicate cell_id in TX table")
    obs = observations.assign(rs_power_dbm=observations.cell_id.map(powers))
    if obs.rs_power_dbm.isna().any():
        raise ValueError("Missing transmit power for a measured cell")
    ev = SionnaMaterialEvaluator(cfg, scene_xml_path=scene, obs_df=obs, cells_df=cells,
                                 group_ids=groups, mat_cfg=mat)
    if set(ev.val_by_e) != set(ev.fit_by_e) or not ev.val_by_e:
        raise ValueError("Need inner validation support for each fitted carrier")
    return ev


def optimize(ev, cfg, mat, start, global_fit, seed, folder, generations):
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary["initial_z"] != np.asarray(start).tolist():
            raise ValueError("PSO start changed on resume")
        return expand_global(summary["best_val_z"], len(ev.group_ids)) if global_fit else np.asarray(summary["best_val_z"])
    n = len(ev.group_ids)
    lo, hi, frozen = latent_bounds_for_groups(
        1 if global_fit else n, cfg["scene"]["building_scattering_coefficient"],
        freeze_scattering=not cfg["ray_tracing"]["diffuse_reflection"])

    def expand(x):
        return expand_global(x, n) if global_fit else x

    pso = mat["pso"]
    summary = run_pso(
        lambda x: ev.evaluate_fit(expand(x)), lambda x: ev.evaluate_val(expand(x)),
        lo, hi, z0=start, frozen_mask=frozen, n_particles=pso["particles"],
        evaluate_batch=lambda zs: ev.evaluate_batch([expand(z) for z in zs]),
        batch_size=worker_count(), resume=True,
        checkpoint_callback=lambda: sync_run(cfg["paths"]["outputs_dir"]),
        max_generations=generations, seed=seed, out_dir=folder,
        inertia=pso["inertia"], cognitive=pso["cognitive"], social=pso["social"],
        vmax=pso["vmax"], stagnation_generations=pso["stagnation_generations"],
        min_delta_db=pso["min_delta_db"], gpu_budget_s=mat["benchmark"]["gpu_seconds"],
        wall_budget_s=mat["benchmark"]["wall_seconds"])
    summary["initial_z"] = np.asarray(start).tolist()
    atomic_write_json(summary_path, summary)
    sync_run(cfg["paths"]["outputs_dir"])
    return expand(np.asarray(summary["best_val_z"]))


def run(cfg, args):
    paths = cfg["paths"]
    mat = resolve_material_optimization_config(cfg)
    seed = int(mat["seed"])
    seeds = list(mat["acceptance"]["seeds"])
    if not seeds:
        raise ValueError("At least one validation seed is required")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    root = paths["materials_dir"] / "joint" / stamp
    root.mkdir(parents=True)
    print(f"Joint experiment: {root}", flush=True)
    cells = pd.read_parquet(paths["cells_parquet"])
    obs_cfg = mat["observations"]
    rows, obs, split = prepare_observations(
        pd.read_parquet(paths["scanner_parquet"]), cells, cfg, seed=seed,
        validation_fraction=obs_cfg["validation_fraction"], min_samples=obs_cfg["min_samples"],
        sensitivity_counts=obs_cfg["sensitivity_counts"])
    fit = rows.loc[rows.split == "fit"].drop(columns=["tx_channel_number", "tx_earfcn"])
    obs = obs.loc[obs.split.isin(["fit", "val"])].copy()
    directory = paths["scene_dir"]
    buildings = load_building_index(directory / "building_index.parquet")
    grouped, groups = cluster_buildings(buildings, obs.loc[obs.split == "fit"], args.regions, seed)
    grouped.to_csv(root / "groups.csv", index=False)
    scene = root / "scene" / "scene.xml"
    mesh = export_partitioned_scene(
        buildings_ply=directory / "buildings.ply", terrain_ply=directory / "terrain.ply",
        groups_df=grouped, group_ids=groups, scene_cfg=cfg["scene"], out_scene_dir=scene.parent)
    return _alternate(cfg, mat, args, root, groups, scene, mesh, fit, obs, split,
                      paths["cells_parquet"], calibrated=False)


def fit_joint(cfg, inputs, fit):
    """Continue the named calibration-first campaign with a fixed split and scene."""
    paths = cfg["paths"]
    root = paths["materials_dir"] / "joint"
    shared = root.parent / "shared"
    root.mkdir(exist_ok=True)
    mat = inputs["resolved_config"]
    args = argparse.Namespace(**mat["joint"], regions=len(inputs["group_ids"]), sweep_only=False)
    initial = paths["calibrated_dir"] / "calibrated_cells_4km.parquet"
    obs = pd.read_parquet(shared / "observations.parquet")
    pd.read_parquet(shared / "groups.parquet").to_csv(root / "groups.csv", index=False)
    _alternate(cfg, mat, args, root, inputs["group_ids"], shared / "scene/scene.xml",
               inputs["partition"], fit, obs, inputs["split"], initial, calibrated=True)
    return paths["outputs_dir"] / json.loads((root / "summary.json").read_text())["tx_table"]


def _alternate(cfg, mat, args, root, groups, scene, mesh, fit, obs, split, initial, *, calibrated):
    paths = cfg["paths"]
    seed = int(mat["seed"])
    seeds = list(mat["acceptance"]["seeds"])
    profiles = sorted({(s, d) for s in args.samples for d in args.depths})
    if not seeds or not profiles or min(args.samples) < 1 or min(args.depths) < 0:
        raise ValueError("Joint calibration needs valid validation profiles and seeds")
    rt = dict(cfg["ray_tracing"])
    for key in ("samples_per_tx", "max_depth"):
        if mat["search"].get(key) is not None:
            rt[key] = mat["search"][key]
    search_cfg = {**cfg, "ray_tracing": rt}
    if calibrated:
        # Keep the same calibration protocol as the initial fit, including its loss convention.
        search_cfg = {**search_cfg, "rf": {**cfg["rf"], "feeder_loss_db": 0.0}}
    panel_cfg = {**cfg, "ray_tracing": rt}

    def open_panel(tx):
        return JointPanel(panel, (panel_cfg, mat, scene, groups, obs, pd.read_parquet(tx)),
                          groups, profiles, seeds, mat["pso"]["particles"])

    def save_stage(label, z, tx, method=None):
        state = build_material_state(
            method=method or label, group_ids=groups, earfcns=cfg["rf"]["earfcns"],
            prior_material=cfg["scene"]["building_material"],
            prior_scattering=cfg["scene"]["building_scattering_coefficient"],
            latent_vector=z, scene_xml_rel=scene.relative_to(paths["outputs_dir"]).as_posix(),
            split_sha256=split["split_sha256"], scene_sha256=mesh["scene_sha256"],
            tx_source="baseline" if tx == paths["cells_parquet"] else "calibrated",
            tx_sha256=file_sha256(tx))
        folder = root.parent / method if method else root / label
        return save_material_state(state, folder / "state.json")

    def tx_name(tx):
        return "baseline" if tx == paths["cells_parquet"] else str(tx.relative_to(paths["outputs_dir"]))

    def check_tx(name, digest):
        tx = paths["cells_parquet"] if name == "baseline" else paths["outputs_dir"] / name
        if file_sha256(tx) != digest:
            raise ValueError("Joint transmitter table changed since checkpoint")
        return tx

    csv = root / "sweep.csv"
    records = pd.read_csv(csv).to_dict("records") if csv.exists() else []

    def record(label, result):
        records[:] = [row for row in records if row["stage"] != label]
        records.extend(dict(stage=label, **row) for row in result.extra["sweep"])
        tmp = csv.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(csv)
        print(f"[joint] {label} mean validation MAE={result.val_j:.4f} dB", flush=True)

    history_path = root / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    z = np.zeros(3 * len(groups))
    global_z = np.zeros(3)
    tx_path = initial
    state_path = save_stage("control", z, tx_path)
    if history:
        last = history[-1]
        state_path = root / last["state"]
        saved = load_material_state(state_path)
        if saved["state_sha256"] != last["state_sha256"]:
            raise ValueError("Joint material state changed since checkpoint")
        tx_path = check_tx(last["tx_table"], saved["tx_sha256"])
        z = np.asarray(saved["latent_vector"])
        global_z = np.asarray(last["global_z"])
        best = last["selected_db"]
    else:
        with open_panel(initial) as ev:
            control = ev.evaluate_val(z)
            best = control.val_j
            record("control", control)
            atomic_write_json(root / "experiment.json", dict(
                args=vars(args), split=split, domain=cfg["domain"], search_rt=rt, materials=mat,
                counts=pd.read_csv(root / "groups.csv").group_id.value_counts().to_dict(),
                holdout_unlocked=False, initial_tx=tx_name(initial)))
            sync_run(paths["outputs_dir"])
            if args.sweep_only:
                return root

    for cycle in range(len(history) + 1, args.cycles + 1):
        if history and history[-1]["stopped"]:
            break
        previous = best
        prefix = f"cycle_{cycle}"
        folder = root / prefix
        # Cycle one already has a bounded TX calibration in the named workflow.
        candidate = tx_path
        if cycle > 1 or not calibrated:
            tx_marker = folder / "tx_done.json"
            if tx_marker.exists():
                done = json.loads(tx_marker.read_text())
                candidate = check_tx(done["tx_table"], done["tx_sha256"])
            else:
                print(f"[joint] {prefix} recalibrating with selected materials", flush=True)
                cal = run_calibration(search_cfg, fit_scanner_df=fit, save_dir=folder / "tx",
                                      suppress_validation=True, material_state_path=state_path)
                candidate = Path(cal["calibrated_cells_path"])
                atomic_write_json(tx_marker, dict(tx_table=tx_name(candidate), tx_sha256=file_sha256(candidate)))
                sync_run(paths["outputs_dir"])

        with ExitStack() as stack:
            ev = stack.enter_context(open_panel(candidate))
            if cycle == 1 and calibrated:
                # The initial calibrated control was just scored on this exact grid.
                ev.cache[tuple(z)] = control
            proposed = ev.evaluate_val(z)
            if candidate != tx_path:
                record(f"{prefix}/proposed_tx", proposed)
                if proposed.val_j < best:
                    tx_path, best = candidate, proposed.val_j
                else:
                    stack.close()
                    ev = stack.enter_context(open_panel(tx_path))
            tx_best = best
            save_stage(f"{prefix}/after_tx", z, tx_path)
            record(f"{prefix}/after_tx", ev.evaluate_val(z))
            start_z = z.copy()
            global_vector = optimize(ev, panel_cfg, mat, global_z, True, seed + cycle,
                                     folder / "global", args.generations)
            global_z = global_vector[:3].copy()
            regional = optimize(ev, panel_cfg, mat, global_vector, False, seed + cycle,
                                folder / "regional", args.generations)
            scores = {}
            for name, vector in (("global", global_vector), ("regional", regional)):
                label = f"{prefix}/{name}"
                result = ev.evaluate_val(vector)
                scores[name] = result.val_j
                save_stage(label, vector, tx_path)
                record(label, result)
                if result.val_j < best:
                    z, best = vector.copy(), result.val_j
            state_path = save_stage(f"{prefix}/selected", z, tx_path)
            record("selected", ev.evaluate_val(z))
        history.append(dict(cycle=cycle, before_db=previous, proposed_tx_db=proposed.val_j,
                            after_tx_db=tx_best, global_db=scores["global"], regional_db=scores["regional"],
                            selected_db=best, tx_table=tx_name(tx_path), global_z=global_z.tolist(),
                            state=state_path.relative_to(root).as_posix(),
                            state_sha256=load_material_state(state_path)["state_sha256"],
                            stopped=previous - best <= args.min_delta or np.array_equal(start_z, z)))
        atomic_write_json(history_path, history)
        sync_run(paths["outputs_dir"])

    pd.read_parquet(tx_path).to_csv(root / "selected_cells.csv", index=False)
    if calibrated:
        save_stage("", z, tx_path, method="joint")
        if tx_path != initial:
            save_stage("", np.zeros_like(z), tx_path, method="joint_control")
        atomic_write_json(root / "summary.json", dict(
            method="joint", best_val_j=best, tx_table=tx_name(tx_path), cycles=len(history),
            tx_sha256=file_sha256(tx_path), selection="mean over matched profiles and seeds"))
        sync_run(paths["outputs_dir"])
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name")
    p.add_argument("--regions", type=int, default=6)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--min-delta", type=float, default=0.05)
    p.add_argument("--samples", type=int, nargs="+", default=[250000, 500000])
    p.add_argument("--depths", type=int, nargs="+", default=[3, 5])
    p.add_argument("--sweep-only", action="store_true", help="Run the control physics sweep only")
    args = p.parse_args()
    if min(args.regions, args.cycles, args.generations, *args.samples) <= 0 or min(args.depths) < 0 or args.min_delta < 0:
        p.error("Counts must be positive, depths and min-delta nonnegative")
    run(load_config(run_name=args.run_name), args)


if __name__ == "__main__":
    main()
