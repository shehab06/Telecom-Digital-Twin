"""Isolated Dr.Jit material derivative checks on one well-observed fit transmitter."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments import runs

STEPS = (.01, .005)
PARAMS = ("relative_permittivity", "conductivity", "scattering_coefficient")


def classify(ad, estimates, floor):
    if not math.isfinite(floor) or not all(map(math.isfinite, estimates)):
        return "unavailable"
    if max(map(abs, estimates)) <= floor and (ad is None or abs(ad) <= floor):
        return "flat"
    if ad is None or not math.isfinite(ad):
        return "numerical_only"
    if all(abs(ad-g) <= .05*max(abs(g), floor) for g in estimates):
        return "verified"
    if abs(estimates[0]-estimates[1]) > .1*max(floor, *map(abs, estimates)):
        return "discontinuous"
    return "numerical_only"


def worker(folder, mode):
    import drjit as dr
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt.scene_utils import extend_scene_with_mesh
    from src.config import load_config
    from src.simulator import load_simulation_context
    from src.rf_model import configure_scene_rf, earfcn_to_band_info, sector_orientation_rad
    from src.kpi_engine import local_xy_to_grid_rc

    spec = json.loads((folder / "probe_input.json").read_text())
    cfg = load_config(run_name=spec["source"])
    ctx = load_simulation_context(cfg)
    cell = pd.read_parquet(folder/"frozen_cells.parquet").set_index("cell_id").loc[spec["cell"]]
    obs = pd.read_parquet(folder/"probe_fit.parquet")
    if set(obs.split) != {"fit"} or set(obs.cell_id) != {spec["cell"]}:
        raise ValueError("Invalid probe observations")
    _, _, freq = earfcn_to_band_info(int(cell.channel_number))
    configure_scene_rf(ctx.scene, freq, cfg["rf"], cfg["scene"])
    ctx.solver.loop_mode = "evaluated"
    ctx.scene.add(rt.Transmitter(name="probe", position=[float(cell.local_x), float(cell.local_y), float(cell.tx_z_m)],
                  orientation=sector_orientation_rad(float(cell.azimuth_deg), float(cell.total_tilt_deg)),
                  power_dbm=float(cell.rs_power_dbm)))
    dom = cfg["domain"]
    r, c = local_xy_to_grid_rc(obs.local_x.to_numpy(), obs.local_y.to_numpy(),
                                dom["eval_half_m"], dom["cell_size_m"], ctx.grid_shape[0])
    idx = mi.UInt32((2*(r*ctx.grid_shape[1]+c)).astype(np.uint32))
    y = mi.Float(obs.rsrp_dbm.to_numpy(dtype=np.float32))
    coords = [(key, p, ctx.scene.radio_materials[key]) for key in ("buildings_mat", "terrain_mat")
              for p in PARAMS]
    base = [float(getattr(mat, p)[0]) for _, p, mat in coords]
    scale = [x if p != "scattering_coefficient" else 1. for x, (_, p, _) in zip(base, coords)]
    flags = dict(los=True, specular_reflection=True, diffuse_reflection=mode in ("diffuse", "diffraction"),
                 refraction=False, diffraction=mode=="diffraction", edge_diffraction=mode=="diffraction")
    frozen = None

    def evaluate(delta, ad=False):
        nonlocal frozen
        leaves = [mi.Float(float(v)) for v in delta]
        for i, (_, p, mat) in enumerate(coords):
            if ad:
                dr.enable_grad(leaves[i])
            setattr(mat, p, base[i]+scale[i]*leaves[i])
        extended = extend_scene_with_mesh(ctx.scene.mi_scene, ctx.meas_surface)
        rm = ctx.solver(scene=ctx.scene, measurement_surface=ctx.meas_surface,
                        modified_scene=extended, samples_per_tx=100_000, max_depth=3,
                        seed=42, check_cells_area=True, **flags)
        faces = dr.ravel(rm.path_gain)
        pg = .5*(dr.gather(mi.Float, faces, idx)+dr.gather(mi.Float, faces, idx+1))
        valid = (pg > 0) & dr.isfinite(pg)
        power = float(cell.rs_power_dbm)-cfg["rf"]["feeder_loss_db"]
        rx = power + (10/math.log(10))*dr.log(dr.select(valid, pg, 1.))
        if frozen is None:
            frozen = dr.detach(valid & (rx > -130))
            if not dr.any(frozen):
                raise ValueError("No interior observations")
        z = rx+135
        soft = dr.maximum(z, 0.)+dr.log(1.+dr.exp(-dr.abs(z)))-135
        error = dr.sqrt(1+dr.square(soft-y))-1
        loss = dr.select(valid, error, dr.maximum(30., dr.abs(-135-y)))
        values = [dr.sum(dr.select(frozen, loss, 0.))/dr.count(frozen), dr.mean(loss)]
        gradients = []
        for v in values:
            if ad and dr.grad_enabled(v):
                for leaf in leaves:
                    dr.clear_grad(leaf)
                dr.backward(v, flags=dr.ADFlag.ClearInterior)
                gradients.append([float(dr.grad(x)[0]) for x in leaves])
            else:
                gradients.append([None]*len(leaves))
        return np.array([float(v[0]) for v in values]), gradients

    zero = np.zeros(len(coords))
    if mode == "slab":
        terrain = ctx.scene.radio_materials["terrain_mat"]
        sweep = []
        for thickness in (.48, .49, .495, .5, .505, .51, .52):
            terrain.thickness = thickness
            values, _ = evaluate(zero)
            sweep.append(dict(thickness_m=thickness, full_loss=float(values[1])))
        runs.atomic_write_json(folder/"slab.json", dict(mode=mode, flags=flags, sweep=sweep))
        return
    baseline, grads = evaluate(zero, True)
    repeat, _ = evaluate(zero)
    floor = np.maximum(1e-4, abs(repeat-baseline)/min(STEPS))
    rows = []
    for i, (key, param, _) in enumerate(coords):
        estimates = []
        for h in STEPS:
            delta = zero.copy()
            delta[i] = h
            plus = evaluate(delta)[0]
            if base[i] == 0:
                estimates.append((plus-baseline)/h)
            else:
                estimates.append((plus-evaluate(-delta)[0])/(2*h))
        for j, stage in enumerate(("interior", "full")):
            ad = grads[j][i]
            fd = [float(a[j]) for a in estimates]
            rows.append(dict(material=key, parameter=param, stage=stage, base=base[i],
                             scale=scale[i], one_sided=base[i]==0, noise_floor=float(floor[j]),
                             ad=ad if ad is not None and math.isfinite(ad) else None,
                             fd=[v if math.isfinite(v) else None for v in fd],
                             status=classify(ad, fd, floor[j])))
    runs.atomic_write_json(folder/f"{mode}.json", dict(mode=mode, flags=flags, rows=rows))


def probe(data):
    cfg, out, cells, fit, _ = data
    eligible = fit[fit.in_2km & fit.in_sim_cells & (fit.rsrp_dbm >= cfg["validation"]["min_measured_rsrp_dbm"])]
    if cfg["validation"]["exclude_indoor_gnss"]:
        eligible = eligible[~eligible.is_indoor_gnss]
    cid = int(eligible.cell_id.value_counts().idxmax())
    obs = eligible[eligible.cell_id == cid]
    runs.atomic_write_parquet(out/"probe_fit.parquet", obs)
    spec = dict(source=cfg["run_name"], cell=cid, observations=len(obs), seed=42,
                samples_per_tx=100000, max_depth=3, steps=list(STEPS))
    runs.atomic_write_json(out/"probe_input.json", spec)
    report = dict(**spec, modes={}, earfcn=int(cells.set_index("cell_id").loc[cid, "channel_number"]))
    for mode in ("specular", "diffuse", "diffraction", "slab"):
        try:
            proc = subprocess.run([sys.executable, "-m", "src.experiments.gradient_probe",
                                   str(out), mode], capture_output=True, text=True, timeout=240)
            if proc.returncode:
                raise RuntimeError(f"{proc.returncode}: {proc.stderr[-1500:]}")
            result = json.loads((out/f"{mode}.json").read_text())
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            result = dict(status="unavailable", reason=str(exc))
        report["modes"][mode] = result
        runs.atomic_write_json(out/"gradient_report.json", report)
        print(mode, result.get("reason", "completed"), flush=True)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])

