"""Fit-only TX/material alternation and matched inner-validation physics sweeps."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import run_calibration
from src.config import load_config, resolve_material_optimization_config
from src.materials.forward import SionnaMaterialEvaluator
from src.materials.observations import prepare_observations
from src.materials.pso import run_pso
from src.materials.scene import cluster_buildings, export_partitioned_scene, load_building_index
from src.materials.state import (atomic_write_json, build_material_state, file_sha256,
                                 latent_bounds_for_groups, save_material_state)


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
    folder.mkdir(parents=True)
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
        max_generations=generations, seed=seed, out_dir=folder,
        inertia=pso["inertia"], cognitive=pso["cognitive"], social=pso["social"],
        vmax=pso["vmax"], stagnation_generations=pso["stagnation_generations"],
        min_delta_db=pso["min_delta_db"], gpu_budget_s=mat["benchmark"]["gpu_seconds"],
        wall_budget_s=mat["benchmark"]["wall_seconds"])
    summary["initial_z"] = np.asarray(start).tolist()
    atomic_write_json(folder / "summary.json", summary)
    return expand(np.asarray(summary["best_val_z"]))


def sweep(ev, z, label, profiles, seeds, records, destination):
    original = ev.rt_cfg.copy()
    try:
        for samples, depth in profiles:
            ev.rt_cfg.update(samples_per_tx=samples, max_depth=depth)
            for seed in seeds:
                result = ev.evaluate_val(z, seed=seed)
                if not np.isfinite([result.val_j, result.hit_rate_pct]).all():
                    raise ValueError("Nonfinite validation result")
                records.append(dict(stage=label, samples_per_tx=samples, max_depth=depth,
                                    seed=seed, mae_db=result.val_j, hit_pct=result.hit_rate_pct,
                                    seconds=result.gpu_seconds, rays=result.forward_rays))
                pd.DataFrame(records).to_csv(destination, index=False)
                print(f"{label} {samples} rays/TX depth={depth} seed={seed}: "
                      f"MAE={result.val_j:.4f} dB hits={result.hit_rate_pct:.2f}%", flush=True)
    finally:
        ev.rt_cfg = original


def run(cfg, args):
    paths = cfg["paths"]
    mat = resolve_material_optimization_config(cfg)
    seed = int(mat["seed"])
    seeds = list(mat["acceptance"]["seeds"])
    if not seeds:
        raise ValueError("At least one validation seed is required")
    profiles = sorted({(s, d) for s in args.samples for d in args.depths})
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
    rt = dict(cfg["ray_tracing"])
    for key in ("samples_per_tx", "max_depth"):
        if mat["search"].get(key) is not None:
            rt[key] = mat["search"][key]
    search_cfg = {**cfg, "ray_tracing": rt}
    ev = panel(search_cfg, mat, scene, groups, obs, cells)
    atomic_write_json(root / "experiment.json", dict(
        args=vars(args), split=split, domain=cfg["domain"], search_rt=rt, materials=mat,
        panel={str(ch): frame.cell_id.tolist() for ch, frame in ev.tx_by_e.items()},
        counts=grouped.group_id.value_counts().to_dict(), holdout_unlocked=False))

    def save_stage(label, z, tx_path):
        state = build_material_state(
            method=label, group_ids=groups, earfcns=cfg["rf"]["earfcns"],
            prior_material=cfg["scene"]["building_material"],
            prior_scattering=cfg["scene"]["building_scattering_coefficient"],
            latent_vector=z, scene_xml_rel=scene.relative_to(paths["outputs_dir"]).as_posix(),
            split_sha256=split["split_sha256"], scene_sha256=mesh["scene_sha256"],
            tx_source="baseline" if tx_path == paths["cells_parquet"] else "calibrated",
            tx_sha256=file_sha256(tx_path))
        return save_material_state(state, root / label / "state.json")

    z = np.zeros(3 * len(groups))
    tx_path = paths["cells_parquet"]
    state_path = save_stage("control", z, tx_path)
    records = []
    csv = root / "sweep.csv"
    sweep(ev, z, "control", profiles, seeds, records, csv)
    if args.sweep_only:
        return root

    history = []
    best = float(ev.evaluate_val(z).val_j)
    global_z = np.zeros(3)
    for cycle in range(1, args.cycles + 1):
        previous = best
        prefix = f"cycle_{cycle}"
        print(f"{prefix}: fit-only TX calibration with {state_path}", flush=True)
        del ev
        # Search absolute offsets from measured geometry every time to prevent bound drift.
        cal = run_calibration(search_cfg, fit_scanner_df=fit, save_dir=root / prefix / "tx",
                              suppress_validation=True, material_state_path=state_path)
        candidate_tx = Path(cal["calibrated_cells_path"])
        ev = panel(search_cfg, mat, scene, groups, obs, pd.read_parquet(candidate_tx))
        tx_score = float(ev.evaluate_val(z).val_j)
        if tx_score < best:
            tx_path, best = candidate_tx, tx_score
        else:
            del ev
            ev = panel(search_cfg, mat, scene, groups, obs, pd.read_parquet(tx_path))
        tx_best = best
        save_stage(f"{prefix}/after_tx", z, tx_path)
        sweep(ev, z, f"{prefix}/after_tx", profiles, seeds, records, csv)
        print(f"{prefix}: global PSO, then regional PSO", flush=True)
        global_vector = optimize(ev, search_cfg, mat, global_z, True, seed + cycle,
                                 root / prefix / "global", args.generations)
        global_z = global_vector[:3].copy()
        regional = optimize(ev, search_cfg, mat, global_vector, False, seed + cycle,
                            root / prefix / "regional", args.generations)
        scores = {}
        for name, vector in (("global", global_vector), ("regional", regional)):
            label = f"{prefix}/{name}"
            scores[name] = float(ev.evaluate_val(vector).val_j)
            save_stage(label, vector, tx_path)
            sweep(ev, vector, label, profiles, seeds, records, csv)
            if scores[name] < best:
                z, best = vector.copy(), scores[name]
        state_path = save_stage(f"{prefix}/selected", z, tx_path)
        history.append(dict(cycle=cycle, before_db=previous, proposed_tx_db=tx_score,
                            after_tx_db=tx_best, global_db=scores["global"], regional_db=scores["regional"],
                            selected_db=best, tx_table=str(tx_path.relative_to(paths["outputs_dir"]))
                            if tx_path != paths["cells_parquet"] else "baseline",
                            state=state_path.relative_to(root).as_posix()))
        atomic_write_json(root / "history.json", history)
        if previous - best <= args.min_delta:
            break
    pd.read_parquet(tx_path).to_csv(root / "selected_cells.csv", index=False)
    sweep(ev, z, "selected", profiles, seeds, records, csv)
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name")
    p.add_argument("--regions", type=int, default=6)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--generations", type=int, default=12)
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
