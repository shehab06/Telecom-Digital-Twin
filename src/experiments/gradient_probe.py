"""Isolated Dr.Jit material derivative checks on one well-observed fit transmitter."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments import runs
from src.experiments.solver_matrix import ROOT

STEPS = (.01, .005)
PARAMS = ("relative_permittivity", "conductivity", "scattering_coefficient")


def verify_central_fd_quadratic(steps=STEPS, tol=1e-6):
    """Validate central finite differences on an analytic quadratic before RT probes (W1-07)."""
    a, b, c, x0 = 3.5, -1.25, 7.0, 0.7
    f = lambda x: a * x * x + b * x + c
    exact = 2.0 * a * x0 + b
    estimates = [(f(x0 + h) - f(x0 - h)) / (2.0 * h) for h in steps]
    max_rel_err = max(abs(g - exact) / max(abs(exact), 1e-12) for g in estimates)
    passed = bool(math.isfinite(max_rel_err) and max_rel_err <= tol)
    if not passed:
        raise RuntimeError(f"Analytic quadratic FD self-check failed (max_rel_err={max_rel_err})")
    return dict(
        passed=passed,
        exact=exact,
        estimates=[float(g) for g in estimates],
        steps=list(steps),
        max_rel_error=float(max_rel_err),
    )


def fd_stencil(base_val: float, scale_val: float, h: float, param_name: str) -> tuple[str, float]:
    """Choose centered or bounded one-sided finite-difference stencil respecting physical limits."""
    step = float(scale_val) * float(h)
    if param_name == "scattering_coefficient":
        low, high = 0.0, 1.0
        if base_val - step < low:
            if base_val + step > high:
                raise ValueError(f"Step {step} exceeds [0, 1] bounds at base={base_val}")
            return "forward", float(h)
        if base_val + step > high:
            return "backward", float(h)
        return "centered", float(h)
    # Permittivity and conductivity must remain strictly positive.
    if base_val - step <= 0.0:
        return "forward", float(h)
    return "centered", float(h)


def classify(ad, estimates, floor):
    """Classify AD vs. two-step finite-difference agreement with strict NaN/bound guards."""
    if floor is None or not isinstance(floor, (int, float)) or not math.isfinite(floor) or floor < 0:
        return "unavailable"
    if not estimates or len(estimates) < 2:
        return "unavailable"
    vals = []
    for g in estimates:
        if g is None or not isinstance(g, (int, float)) or not math.isfinite(g):
            return "unavailable"
        vals.append(float(g))
    if ad is not None:
        if not isinstance(ad, (int, float)) or not math.isfinite(ad):
            return "unavailable"
        ad = float(ad)
    if max(map(abs, vals)) <= floor and (ad is None or abs(ad) <= floor):
        return "flat"
    if abs(vals[0] - vals[1]) > 0.1 * max(floor, *map(abs, vals)):
        return "discontinuous"
    if ad is None:
        return "numerical_only"
    if all(abs(ad - g) <= 0.05 * max(abs(g), floor) for g in vals):
        return "verified"
    return "numerical_only"


def _clean_worker_env():
    env = os.environ.copy()
    for key in ("VDT_CONFIG", "VDT_RUN_NAME", "VDT_BATCH_SIZE"):
        env.pop(key, None)
    return env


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
    snapshot = folder / "config_snapshot.yaml"
    cfg = load_config(snapshot, run_name=spec["source"], write_processed=True, write_scene=True)
    ctx = load_simulation_context(cfg)
    cell = pd.read_parquet(folder / "frozen_cells.parquet").set_index("cell_id").loc[spec["cell"]]
    obs = pd.read_parquet(folder / "probe_fit.parquet")
    if set(obs.split) != {"fit"} or set(obs.cell_id) != {spec["cell"]}:
        raise ValueError("Invalid probe observations")
    _, _, freq = earfcn_to_band_info(int(cell.channel_number))
    configure_scene_rf(ctx.scene, freq, cfg["rf"], cfg["scene"])
    ctx.solver.loop_mode = "evaluated"
    ctx.scene.add(rt.Transmitter(
        name="probe",
        position=[float(cell.local_x), float(cell.local_y), float(cell.tx_z_m)],
        orientation=sector_orientation_rad(float(cell.azimuth_deg), float(cell.total_tilt_deg)),
        power_dbm=float(cell.rs_power_dbm),
    ))
    dom = cfg["domain"]
    r, c = local_xy_to_grid_rc(obs.local_x.to_numpy(), obs.local_y.to_numpy(),
                                dom["eval_half_m"], dom["cell_size_m"], ctx.grid_shape[0])
    idx = mi.UInt32((2 * (r * ctx.grid_shape[1] + c)).astype(np.uint32))
    y = mi.Float(obs.rsrp_dbm.to_numpy(dtype=np.float32))
    coords = [(key, p, ctx.scene.radio_materials[key]) for key in ("buildings_mat", "terrain_mat")
              for p in PARAMS]
    base = [float(getattr(mat, p)[0]) for _, p, mat in coords]
    scale = [x if p != "scattering_coefficient" else 1.0 for x, (_, p, _) in zip(base, coords)]
    flags = dict(
        los=True,
        specular_reflection=True,
        diffuse_reflection=mode in ("diffuse", "diffraction", "refraction"),
        refraction=(mode == "refraction"),
        diffraction=(mode == "diffraction"),
        edge_diffraction=(mode == "diffraction"),
    )
    frozen = None

    def evaluate(delta, ad=False):
        nonlocal frozen
        leaves = [mi.Float(float(v)) for v in delta]
        for i, (_, p, mat) in enumerate(coords):
            if ad:
                dr.enable_grad(leaves[i])
            setattr(mat, p, base[i] + scale[i] * leaves[i])
        extended = extend_scene_with_mesh(ctx.scene.mi_scene, ctx.meas_surface)
        rm = ctx.solver(scene=ctx.scene, measurement_surface=ctx.meas_surface,
                        modified_scene=extended, samples_per_tx=100_000, max_depth=3,
                        seed=42, check_cells_area=True, **flags)
        faces = dr.ravel(rm.path_gain)
        pg = 0.5 * (dr.gather(mi.Float, faces, idx) + dr.gather(mi.Float, faces, idx + 1))
        valid = (pg > 0) & dr.isfinite(pg)
        power = float(cell.rs_power_dbm) - cfg["rf"]["feeder_loss_db"]
        rx = power + (10 / math.log(10)) * dr.log(dr.select(valid, pg, 1.0))
        if frozen is None:
            frozen = dr.detach(valid & (rx > -130))
            if not dr.any(frozen):
                raise ValueError("No interior observations")
        z = rx + 135
        soft = dr.maximum(z, 0.0) + dr.log(1.0 + dr.exp(-dr.abs(z))) - 135
        error = dr.sqrt(1 + dr.square(soft - y)) - 1
        loss = dr.select(valid, error, dr.maximum(30.0, dr.abs(-135 - y)))
        values = [dr.sum(dr.select(frozen, loss, 0.0)) / dr.count(frozen), dr.mean(loss)]
        gradients = []
        for v in values:
            if ad and dr.grad_enabled(v):
                for leaf in leaves:
                    dr.clear_grad(leaf)
                dr.backward(v, flags=dr.ADFlag.ClearInterior)
                gradients.append([float(dr.grad(x)[0]) for x in leaves])
            else:
                gradients.append([None] * len(leaves))
        return np.array([float(v[0]) for v in values]), gradients

    zero = np.zeros(len(coords))
    if mode == "slab":
        terrain = ctx.scene.radio_materials["terrain_mat"]
        sweep = []
        for thickness in (.48, .49, .495, .5, .505, .51, .52):
            terrain.thickness = thickness
            values, _ = evaluate(zero)
            sweep.append(dict(thickness_m=thickness, full_loss=float(values[1])))
        runs.atomic_write_json(folder / "slab.json", dict(mode=mode, flags=flags, sweep=sweep))
        return
    baseline, grads = evaluate(zero, True)
    repeat, _ = evaluate(zero)
    floor = np.maximum(1e-4, abs(repeat - baseline) / min(STEPS))
    rows = []
    for i, (key, param, _) in enumerate(coords):
        estimates = []
        stencils = []
        for h in STEPS:
            kind, step_h = fd_stencil(base[i], scale[i], h, param)
            stencils.append(kind)
            delta = zero.copy()
            delta[i] = step_h
            if kind == "forward":
                estimates.append((evaluate(delta)[0] - baseline) / step_h)
            elif kind == "backward":
                estimates.append((baseline - evaluate(-delta)[0]) / step_h)
            else:
                estimates.append((evaluate(delta)[0] - evaluate(-delta)[0]) / (2.0 * step_h))
        for j, stage in enumerate(("interior", "full")):
            ad = grads[j][i]
            fd = [float(a[j]) for a in estimates]
            rows.append(dict(
                material=key,
                parameter=param,
                stage=stage,
                base=base[i],
                scale=scale[i],
                one_sided=any(s != "centered" for s in stencils),
                stencil=stencils[0],
                noise_floor=float(floor[j]),
                ad=ad if ad is not None and math.isfinite(ad) else None,
                fd=[v if math.isfinite(v) else None for v in fd],
                status=classify(ad, fd, float(floor[j])),
            ))
    runs.atomic_write_json(folder / f"{mode}.json", dict(mode=mode, flags=flags, rows=rows))


def probe(data, timeout_s=240):
    cfg, out, cells, fit, _ = data
    quad = verify_central_fd_quadratic()
    eligible = fit[fit.in_2km & fit.in_sim_cells & (fit.rsrp_dbm >= cfg["validation"]["min_measured_rsrp_dbm"])]
    if cfg["validation"]["exclude_indoor_gnss"]:
        eligible = eligible[~eligible.is_indoor_gnss]
    if eligible.empty:
        raise ValueError("No eligible fit observations for gradient probe.")
    counts = eligible.cell_id.value_counts()
    ranked = sorted(counts.items(), key=lambda kv: (-int(kv[1]), int(kv[0])))
    cid = int(ranked[0][0])
    obs = eligible[eligible.cell_id == cid]
    runs.atomic_write_parquet(out / "probe_fit.parquet", obs)
    spec = dict(source=cfg["run_name"], cell=cid, observations=len(obs), seed=42,
                samples_per_tx=100000, max_depth=3, steps=list(STEPS))
    runs.atomic_write_json(out / "probe_input.json", spec)
    modes = ["specular", "diffuse", "diffraction"]
    if cfg.get("ray_tracing", {}).get("refraction"):
        modes.append("refraction")
    modes.append("slab")
    report = dict(
        **spec,
        quadratic_fd_check=quad,
        modes={},
        earfcn=int(cells.set_index("cell_id").loc[cid, "channel_number"]),
    )
    child_env = _clean_worker_env()
    for mode in modes:
        mode_file = out / f"{mode}.json"
        mode_file.unlink(missing_ok=True)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "src.experiments.gradient_probe", str(out), mode],
                cwd=str(ROOT),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode:
                raise RuntimeError(f"{proc.returncode}: {proc.stderr[-1500:]}")
            result = json.loads(mode_file.read_text(encoding="utf-8"))
        except (RuntimeError, subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as exc:
            result = dict(status="unavailable", reason=str(exc))
        report["modes"][mode] = result
        runs.atomic_write_json(out / "gradient_report.json", report)
        print(mode, result.get("reason", "completed"), flush=True)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
