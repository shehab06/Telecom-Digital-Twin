"""Shared multi-band Sionna RT simulation engine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import mitsuba as mi
    import sionna.rt as rt

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ensure_dirs, load_config
from src.rf_model import (
    configure_scene_rf,
    earfcn_to_band_info,
    path_gain_to_rsrp_dbm,
    sector_orientation_rad,
)
from src.workers import run_jobs, worker_count


@dataclass
class SimulationContext:
    """Loaded Sionna scene, terrain-following measurement mesh, and solver."""

    cfg: dict[str, Any]
    scene: rt.Scene
    meas_surface: mi.Mesh
    grid_shape: tuple[int, int]
    solver: rt.RadioMapSolver


def load_simulation_context(
    cfg: dict[str, Any] | None = None,
    *,
    scene_xml_override: Path | None = None,
) -> SimulationContext:
    """Load the 3D scene and measurement surface mesh for ray tracing."""
    import mitsuba as mi
    import sionna.rt as rt

    cfg = cfg or load_config()
    paths = cfg["paths"]
    dom = cfg["domain"]

    scene_xml_path = Path(scene_xml_override) if scene_xml_override is not None else paths["scene_xml"]
    scene = rt.load_scene(str(scene_xml_path), merge_shapes=False)
    meas_surface = mi.load_dict(
        {"type": "ply", "filename": str(paths["meas_surface_ply"]), "face_normals": True}
    )

    n_cells = int(round((2.0 * float(dom["eval_half_m"])) / float(dom["cell_size_m"])))
    expected_faces = 2 * n_cells * n_cells
    actual_faces = int(meas_surface.face_count())
    if actual_faces != expected_faces:
        raise ValueError(
            f"Measurement surface face count {actual_faces} != expected {expected_faces}."
        )

    return SimulationContext(
        cfg=cfg,
        scene=scene,
        meas_surface=meas_surface,
        grid_shape=(n_cells, n_cells),
        solver=rt.RadioMapSolver(),
    )


def auto_batch_size_for_grid(
    grid_shape: tuple[int, int],
    samples_per_tx: int = 2_000_000,
    max_rays_per_launch: int = 200_000_000,
    refraction: bool = False,
    max_depth: int = 5,
    *,
    ignore_env: bool = False,
) -> int:
    """Scale single-launch TX chunk size for 4 GB VRAM while avoiding multi-call diffraction/refraction crashes."""
    env_override = "" if ignore_env else os.environ.get("VDT_BATCH_SIZE", "").strip()
    if env_override:
        try:
            parsed = int(env_override)
            if parsed > 0:
                return parsed
        except ValueError:
            pass

    cells = int(grid_shape[0]) * int(grid_shape[1])
    if cells <= 50_000:
        grid_cap = 65
    elif cells <= 100_000:
        grid_cap = 32
    elif cells <= 200_000:
        grid_cap = 16
    else:
        grid_cap = 8

    eff_max_rays = (
        min(max_rays_per_launch, 28_000_000 if int(max_depth) >= 5 else 40_000_000)
        if refraction
        else max_rays_per_launch
    )
    ray_cap = max(1, int(eff_max_rays // max(1, int(samples_per_tx))))
    return max(1, min(grid_cap, ray_cap))


def trace_cells_for_earfcn(
    ctx: SimulationContext,
    cells_df: pd.DataFrame,
    earfcn: int,
    rt_overrides: dict[str, Any] | None = None,
    batch_size: int | None = None,
    verbose: bool = False,
    *,
    material_state: dict[str, Any] | None = None,
) -> np.ndarray:
    """Ray-trace a set of cells at one EARFCN and return (N, ny, nx) linear path gains."""
    import sionna.rt as rt
    from sionna.rt.scene_utils import extend_scene_with_mesh

    ny, nx = ctx.grid_shape
    if len(cells_df) == 0:
        return np.zeros((0, ny, nx), dtype=np.float32)

    _, _, freq_hz = earfcn_to_band_info(earfcn)
    rt_cfg = dict(ctx.cfg["ray_tracing"])
    if rt_overrides:
        rt_cfg.update(rt_overrides)

    samples_per_tx = int(rt_cfg["samples_per_tx"])
    step = (
        int(batch_size)
        if batch_size and batch_size > 0
        else auto_batch_size_for_grid(
            ctx.grid_shape,
            samples_per_tx,
            refraction=bool(rt_cfg["refraction"]),
            max_depth=int(rt_cfg["max_depth"]),
        )
    )
    chunks: list[np.ndarray] = []

    configure_scene_rf(
        ctx.scene,
        freq_hz,
        ctx.cfg["rf"],
        scene_cfg=ctx.cfg.get("scene"),
        material_state=material_state,
    )
    # Build extended Mitsuba scene once per EARFCN after RF frequency configuration
    earfcn_mod_scene = extend_scene_with_mesh(ctx.scene.mi_scene, ctx.meas_surface)
    n_total = len(cells_df)
    n_batches = (n_total + step - 1) // step

    try:
        for batch_idx, start in enumerate(range(0, n_total, step), start=1):
            batch_df = cells_df.iloc[start : start + step]
            for tx_name in list(ctx.scene.transmitters.keys()):
                ctx.scene.remove(tx_name)

            for i, (_, r) in enumerate(batch_df.iterrows()):
                tx = rt.Transmitter(
                    name=f"tx_{start + i}_cid_{int(r['cell_id'])}",
                    position=[float(r["local_x"]), float(r["local_y"]), float(r["tx_z_m"])],
                    orientation=sector_orientation_rad(
                        float(r["azimuth_deg"]),
                        float(r["total_tilt_deg"]),
                    ),
                    power_dbm=float(r["rs_power_dbm"]),
                    display_radius=6.0,
                )
                ctx.scene.add(tx)

            rm = ctx.solver(
                scene=ctx.scene,
                measurement_surface=ctx.meas_surface,
                modified_scene=earfcn_mod_scene,
                check_cells_area=True,
                samples_per_tx=samples_per_tx,
                max_depth=int(rt_cfg["max_depth"]),
                los=bool(rt_cfg["los"]),
                specular_reflection=bool(rt_cfg["specular_reflection"]),
                diffuse_reflection=bool(rt_cfg["diffuse_reflection"]),
                refraction=bool(rt_cfg["refraction"]),
                diffraction=bool(rt_cfg["diffraction"]),
                edge_diffraction=bool(rt_cfg["edge_diffraction"]),
                seed=int(rt_cfg["seed"]),
            )
            pg_faces = rm.path_gain.numpy()
            pg_grid = pg_faces.reshape(len(batch_df), ny, nx, 2).mean(axis=-1).astype(np.float32)
            chunks.append(pg_grid)
            del rm
            if verbose and n_batches > 1:
                print(
                    f"    EARFCN {earfcn} batch {batch_idx}/{n_batches} ({start + len(batch_df)}/{n_total} cells)...",
                    flush=True,
                )
    finally:
        del earfcn_mod_scene

    return np.concatenate(chunks, axis=0)


def _run_earfcn_worker_in_process(
    cfg: dict[str, Any],
    cells_path: Path,
    earfcn: int,
    out_npy: Path,
    batch_size: int | None,
    rt_overrides: dict[str, Any] | None,
    material_state_path: Path | None = None,
) -> None:
    """Trace all cells of a single EARFCN inside a clean process and save to out_npy."""
    cells_df = pd.read_parquet(cells_path)
    mat_state = None
    scene_xml_override = None
    if material_state_path is not None:
        from src.materials.state import load_material_state

        mat_state = load_material_state(Path(material_state_path))
        rel_xml = mat_state.get("scene_xml_rel")
        if rel_xml:
            cand = cfg["paths"]["outputs_dir"] / rel_xml
            if cand.exists():
                scene_xml_override = cand

    ctx = load_simulation_context(cfg, scene_xml_override=scene_xml_override)
    try:
        pg_stack = trace_cells_for_earfcn(
            ctx,
            cells_df,
            int(earfcn),
            rt_overrides=rt_overrides,
            batch_size=batch_size,
            verbose=True,
            material_state=mat_state,
        )
    finally:
        del ctx
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, pg_stack.astype(np.float32))


def build_worker_env(
    cfg: dict[str, Any],
    pg_path: Path,
    *,
    explicit_config_path: Path | None = None,
    experiment_mode: bool = False,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a clean subprocess worker environment without leaking stale VDT_* variables."""
    child_env = dict(base_env) if base_env is not None else os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"

    paths = cfg.get("paths") or {}
    if explicit_config_path is not None:
        snap_path = Path(explicit_config_path).resolve()
    elif paths.get("config_snapshot_yaml") is not None:
        snap_path = Path(paths["config_snapshot_yaml"]).resolve()
    else:
        snap_base = Path(paths.get("outputs_dir", pg_path.parent))
        snap_path = (snap_base / "config_snapshot.yaml").resolve()

    if cfg.get("run_name"):
        child_env["VDT_RUN_NAME"] = str(cfg["run_name"])
    else:
        child_env.pop("VDT_RUN_NAME", None)

    if experiment_mode or explicit_config_path is not None:
        if not snap_path.is_file():
            raise FileNotFoundError(f"Missing experiment snapshot: {snap_path}")
        child_env["VDT_CONFIG"] = str(snap_path)
        child_env.pop("VDT_BATCH_SIZE", None)
    else:
        if not child_env.get("VDT_CONFIG") and snap_path.exists():
            child_env["VDT_CONFIG"] = str(snap_path)

    return child_env


def _trace_earfcn_in_subprocess(
    cfg: dict[str, Any],
    sub_df: pd.DataFrame,
    earfcn: int,
    pg_path: Path,
    batch_size: int,
    rt_overrides: dict[str, Any] | None,
    adaptive_cap: list[int] | None = None,
    *,
    explicit_config_path: Path | None = None,
    experiment_mode: bool = False,
    retry_counter: list[int] | None = None,
    material_state_path: Path | None = None,
) -> np.ndarray:
    """Trace an EARFCN using isolated single-solver-call subprocesses (safe under diffraction=True)."""
    child_env = build_worker_env(
        cfg,
        pg_path,
        explicit_config_path=explicit_config_path,
        experiment_mode=experiment_mode,
    )
    worker_config_path: Path | None = None
    if explicit_config_path is not None:
        worker_config_path = Path(explicit_config_path).resolve()
    elif experiment_mode and child_env.get("VDT_CONFIG"):
        worker_config_path = Path(child_env["VDT_CONFIG"]).resolve()

    cap = adaptive_cap if adaptive_cap is not None else [max(1, int(batch_size))]

    retry_lock = Lock()

    def record_retry() -> None:
        if retry_counter is not None:
            with retry_lock:
                retry_counter[0] += 1

    def _run_chunk_subprocess(chunk_df: pd.DataFrame, parallel: bool = False) -> np.ndarray:
        cur_cap = max(1, int(cap[0]))
        if len(chunk_df) > cur_cap:
            sub_parts = [
                _run_chunk_subprocess(chunk_df.iloc[s : s + cur_cap].reset_index(drop=True), parallel)
                for s in range(0, len(chunk_df), cur_cap)
            ]
            return np.concatenate(sub_parts, axis=0)

        tag = uuid4().hex
        tmp_cells = pg_path.parent / f"_worker_cells_{earfcn}_{tag}.parquet"
        tmp_out = pg_path.parent / f"_worker_pg_{earfcn}_{tag}.npy"
        chunk_df.to_parquet(tmp_cells, index=False)

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker-earfcn",
            str(earfcn),
            "--worker-cells",
            str(tmp_cells),
            "--worker-out",
            str(tmp_out),
            "--batch-size",
            str(len(chunk_df)),
        ]
        if worker_config_path is not None:
            cmd.extend(["--worker-config", str(worker_config_path)])
            # Snapshots omit runtime paths. A nested trial can use a different mesh.
            assets = {key: str(Path(cfg["paths"][key]).resolve())
                      for key in _WORKER_ASSETS if key in cfg["paths"]}
            cmd.extend(["--worker-assets", json.dumps(assets)])
        if rt_overrides:
            cmd.extend(["--rt-overrides", json.dumps(rt_overrides)])
        if material_state_path is not None:
            cmd.extend(["--material-state", str(Path(material_state_path).resolve())])

        try:
            sys.stdout.flush()
            proc = subprocess.run(cmd, env=child_env, check=False)
            if proc.returncode == 0 and tmp_out.exists():
                return np.load(tmp_out)

            record_retry()
            if parallel:
                # Drain competing jobs before changing the original batch boundaries.
                raise subprocess.CalledProcessError(proc.returncode or 1, cmd)

            if len(chunk_df) > 1:
                mid = len(chunk_df) // 2
                cap[0] = max(1, min(cap[0], mid))
                print(
                    f"  [Warn] EARFCN {earfcn} single-call chunk ({len(chunk_df)} cells) exited with "
                    f"{proc.returncode}; lowering adaptive batch cap to {cap[0]} and splitting ({mid} + {len(chunk_df) - mid})...",
                    flush=True,
                )
                left = _run_chunk_subprocess(chunk_df.iloc[:mid].reset_index(drop=True))
                right = _run_chunk_subprocess(chunk_df.iloc[mid:].reset_index(drop=True))
                return np.concatenate([left, right], axis=0)

            print(
                f"  [Warn] EARFCN {earfcn} 1-cell GPU worker exited with {proc.returncode}; retrying once...",
                flush=True,
            )
            proc = subprocess.run(cmd, env=child_env, check=False)
            if proc.returncode != 0 or not tmp_out.exists():
                raise RuntimeError(f"EARFCN {earfcn} GPU worker failed with exit code {proc.returncode}.")
            return np.load(tmp_out)
        finally:
            tmp_cells.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)

    step = max(1, min(int(batch_size), cap[0]))
    starts = range(0, len(sub_df), step)

    def launch(start: int, parallel: bool) -> np.ndarray:
        part = sub_df.iloc[start:start + step].reset_index(drop=True)
        print(f"    EARFCN {earfcn} batch {start // step + 1}/{len(starts)} "
              f"(cells {start + 1}-{start + len(part)}/{len(sub_df)})...", flush=True)
        result = _run_chunk_subprocess(part, parallel)
        if result.shape[0] != len(part):
            raise RuntimeError(f"EARFCN {earfcn} worker returned the wrong number of cells")
        return result

    chunks = run_jobs(starts, launch)
    pg_stack = np.concatenate(chunks, axis=0).astype(np.float32)
    pg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pg = pg_path.parent / f".{pg_path.name}.{os.getpid()}.tmp"
    try:
        with tmp_pg.open("wb") as f:
            np.save(f, pg_stack)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_pg, pg_path)
    except Exception:
        tmp_pg.unlink(missing_ok=True)
        raise
    return pg_stack


def run_simulation(
    cfg: dict[str, Any] | None = None,
    earfcns: list[int] | None = None,
    rt_overrides: dict[str, Any] | None = None,
    save_dir: Path | None = None,
    batch_size: int | None = None,
    cells_df_override: pd.DataFrame | None = None,
    isolate_earfcns: bool = True,
    *,
    explicit_config_path: Path | None = None,
    experiment_mode: bool = False,
    retry_counter: list[int] | None = None,
    material_state_path: Path | None = None,
) -> dict[str, Any]:
    """Run multi-band Sionna RT over configured Operator A EARFCNs and persist per-cell path gains."""
    cfg = cfg or load_config()
    ensure_dirs(cfg)
    paths = cfg["paths"]
    out_dir = Path(save_dir) if save_dir is not None else paths["baseline_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    cells_df = (
        cells_df_override.copy()
        if cells_df_override is not None
        else pd.read_parquet(paths["cells_parquet"])
    )
    outdoor_mask = np.load(paths["outdoor_mask_npy"])
    feeder_loss_db = float(cfg["rf"]["feeder_loss_db"])
    target_earfcns = [int(e) for e in (earfcns or cfg["rf"]["earfcns"])]

    rt_effective = dict(cfg["ray_tracing"])
    if rt_overrides:
        rt_effective.update(rt_overrides)

    dom = cfg["domain"]
    n_cells = int(round((2.0 * float(dom["eval_half_m"])) / float(dom["cell_size_m"])))
    if outdoor_mask.shape != (n_cells, n_cells):
        raise ValueError(
            f"outdoor_mask shape {outdoor_mask.shape} != configured grid {(n_cells, n_cells)}. "
            "Run -Prepare -BuildScene after changing area size."
        )
    eff_batch = (
        batch_size
        if batch_size is not None
        else auto_batch_size_for_grid(
            (n_cells, n_cells),
            int(rt_effective["samples_per_tx"]),
            refraction=bool(rt_effective["refraction"]),
            max_depth=int(rt_effective["max_depth"]),
            ignore_env=experiment_mode or explicit_config_path is not None,
        )
    )

    print("=" * 75, flush=True)
    print("PHASE 4 / MULTI-BAND SIONNA RT SIMULATION", flush=True)
    print(f"EARFCNs: {target_earfcns} | samples_per_tx={rt_effective['samples_per_tx']:,} | "
          f"max_depth={rt_effective['max_depth']} | diffuse={rt_effective['diffuse_reflection']} | "
          f"diffraction={rt_effective['diffraction']} | batch_size={eff_batch} | workers={worker_count()}", flush=True)
    print("=" * 75, flush=True)

    manifest_frames: list[pd.DataFrame] = []
    earfcn_summaries: list[dict[str, Any]] = []
    shared_cap = [max(1, int(eff_batch))]
    t_all = time.perf_counter()

    for earfcn in target_earfcns:
        band_name, band_label, freq_hz = earfcn_to_band_info(earfcn)
        sub_df = cells_df[cells_df["channel_number"] == earfcn].reset_index(drop=True)
        if len(sub_df) == 0:
            print(f"  [Skip] EARFCN {earfcn}: 0 cells", flush=True)
            continue

        pg_path = out_dir / f"path_gain_earfcn_{earfcn}.npy"
        t0 = time.perf_counter()
        if isolate_earfcns and (len(target_earfcns) > 1 or len(sub_df) > shared_cap[0]):
            pg_stack = _trace_earfcn_in_subprocess(
                cfg,
                sub_df,
                earfcn,
                pg_path,
                batch_size=eff_batch,
                rt_overrides=rt_overrides,
                adaptive_cap=shared_cap,
                explicit_config_path=explicit_config_path,
                experiment_mode=experiment_mode,
                retry_counter=retry_counter,
                material_state_path=material_state_path,
            )
        else:
            mat_state = None
            scene_xml_override = None
            if material_state_path is not None:
                from src.materials.state import load_material_state

                mat_state = load_material_state(Path(material_state_path))
                rel_xml = mat_state.get("scene_xml_rel")
                if rel_xml:
                    cand = cfg["paths"]["outputs_dir"] / rel_xml
                    if cand.exists():
                        scene_xml_override = cand
            ctx = load_simulation_context(cfg, scene_xml_override=scene_xml_override)
            try:
                pg_stack = trace_cells_for_earfcn(
                    ctx,
                    sub_df,
                    earfcn,
                    rt_overrides=rt_overrides,
                    batch_size=eff_batch,
                    verbose=True,
                    material_state=mat_state,
                )
            finally:
                del ctx
            np.save(pg_path, pg_stack)
        elapsed = time.perf_counter() - t0

        rsrp_cells = path_gain_to_rsrp_dbm(
            pg_stack,
            sub_df["rs_power_dbm"].to_numpy(dtype=np.float64),
            feeder_loss_db=feeder_loss_db,
        )
        best_pg = pg_stack.max(axis=0)
        best_rsrp = rsrp_cells.max(axis=0)
        out_pg = best_pg[outdoor_mask]
        out_rsrp = best_rsrp[outdoor_mask]
        hit_pct = float(100.0 * np.mean(out_pg > 0.0))

        sub_manifest = sub_df[
            [
                "enb_id",
                "sector_id",
                "cell_id",
                "pci",
                "local_x",
                "local_y",
                "in_2km",
                "azimuth_deg",
                "height_m",
                "terrain_z",
                "tx_z_m",
                "electrical_tilt_deg",
                "mechanical_tilt_deg",
                "total_tilt_deg",
                "rs_power_dbm",
            ]
        ].copy()
        sub_manifest.insert(0, "earfcn", earfcn)
        sub_manifest.insert(1, "slice_idx", np.arange(len(sub_df), dtype=np.int64))
        sub_manifest["band_name"] = band_name
        sub_manifest["freq_hz"] = freq_hz
        manifest_frames.append(sub_manifest)

        info = {
            "earfcn": earfcn,
            "band_name": band_name,
            "band_label": band_label,
            "freq_hz": freq_hz,
            "num_cells": int(len(sub_df)),
            "shape": list(pg_stack.shape),
            "runtime_s": float(elapsed),
            "outdoor_hit_pct": hit_pct,
            "outdoor_best_rsrp_dbm": {
                "min": float(out_rsrp.min()),
                "median": float(np.median(out_rsrp)),
                "mean": float(out_rsrp.mean()),
                "max": float(out_rsrp.max()),
            },
        }
        earfcn_summaries.append(info)
        print(
            f"  EARFCN {earfcn} ({band_name} {freq_hz/1e6:.1f} MHz, {len(sub_df)} cells): "
            f"{elapsed:.2f}s | shape={pg_stack.shape} | outdoor_hit={hit_pct:.2f}% | "
            f"outdoor RSRP med={info['outdoor_best_rsrp_dbm']['median']:.1f} dBm, "
            f"mean={info['outdoor_best_rsrp_dbm']['mean']:.1f} dBm",
            flush=True,
        )

    total_time = time.perf_counter() - t_all
    manifest_df = pd.concat(manifest_frames, ignore_index=True) if manifest_frames else pd.DataFrame()
    manifest_path = out_dir / "tx_manifest.parquet"
    manifest_df.to_parquet(manifest_path, index=False)

    summary = {
        "ray_tracing": rt_effective,
        "scene_materials": {
            "building_scattering_coefficient": float(cfg["scene"].get("building_scattering_coefficient", 0.0)),
            "ground_scattering_coefficient": float(cfg["scene"].get("ground_scattering_coefficient", 0.0)),
        },
        "rf": {
            "feeder_loss_db": feeder_loss_db,
            "tx_array": cfg["rf"]["tx_array"],
            "rx_array": cfg["rf"]["rx_array"],
        },
        "workers": worker_count(),
        "total_runtime_s": float(total_time),
        "total_cells": int(len(manifest_df)),
        "earfcns": earfcn_summaries,
        "output_dir": str(out_dir),
        "material_state_path": str(material_state_path) if material_state_path is not None else None,
    }
    summary_path = out_dir / "sim_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Finished {len(manifest_df)} cells in {total_time:.2f}s -> {out_dir}", flush=True)
    return summary


_WORKER_ASSETS = ("outputs_dir", "scene_dir", "scene_xml", "meas_surface_ply", "processed_dir",
                  "cells_parquet", "outdoor_mask_npy")


def _load_worker_config(snapshot: Path | None, assets: str | None) -> dict[str, Any]:
    cfg = load_config(config_path=snapshot)
    if assets:
        for name, path in json.loads(assets).items():
            if name not in _WORKER_ASSETS or not Path(path).is_absolute():
                raise ValueError(f"Invalid worker asset: {name}")
            cfg["paths"][name] = Path(path)
    return cfg


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-band Sionna RT simulation.")
    parser.add_argument("--earfcns", nargs="+", type=int, default=None, help="Subset of EARFCNs to run.")
    parser.add_argument("--diffuse", action="store_true", help="Enable diffuse reflection.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional TX batch size per solver call.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory override.")
    parser.add_argument("--worker-earfcn", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-cells", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-assets", help=argparse.SUPPRESS)
    parser.add_argument("--worker-config", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rt-overrides", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--material-state", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.worker_earfcn is not None:
        assert args.worker_cells is not None and args.worker_out is not None
        worker_overrides = json.loads(args.rt_overrides) if args.rt_overrides else None
        _run_earfcn_worker_in_process(
            cfg=_load_worker_config(args.worker_config, args.worker_assets),
            cells_path=args.worker_cells,
            earfcn=args.worker_earfcn,
            out_npy=args.worker_out,
            batch_size=args.batch_size,
            rt_overrides=worker_overrides,
            material_state_path=args.material_state,
        )
    else:
        overrides = {"diffuse_reflection": True} if args.diffuse else None
        run_simulation(
            earfcns=args.earfcns,
            rt_overrides=overrides,
            save_dir=args.out_dir,
            batch_size=args.batch_size,
        )
