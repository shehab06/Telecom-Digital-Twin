"""Shared multi-band Sionna RT simulation engine."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mitsuba as mi
import numpy as np
import pandas as pd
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


@dataclass
class SimulationContext:
    """Loaded Sionna scene, terrain-following measurement mesh, and solver."""

    cfg: dict[str, Any]
    scene: rt.Scene
    meas_surface: mi.Mesh
    grid_shape: tuple[int, int]
    solver: rt.RadioMapSolver


def load_simulation_context(cfg: dict[str, Any] | None = None) -> SimulationContext:
    """Load the 3D scene and measurement surface mesh once for reuse across bands."""
    cfg = cfg or load_config()
    paths = cfg["paths"]
    dom = cfg["domain"]

    scene = rt.load_scene(str(paths["scene_xml"]), merge_shapes=False)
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


def auto_batch_size_for_grid(grid_shape: tuple[int, int]) -> int | None:
    """Scale TX batch size conservatively for 4 GB VRAM as measurement grid grows."""
    cells = int(grid_shape[0]) * int(grid_shape[1])
    if cells <= 50_000:
        return None
    if cells <= 100_000:
        return 32
    if cells <= 200_000:
        return 16
    return 8


def trace_cells_for_earfcn(
    ctx: SimulationContext,
    cells_df: pd.DataFrame,
    earfcn: int,
    rt_overrides: dict[str, Any] | None = None,
    batch_size: int | None = None,
) -> np.ndarray:
    """Ray-trace a set of cells at one EARFCN and return (N, ny, nx) linear path gains."""
    ny, nx = ctx.grid_shape
    if len(cells_df) == 0:
        return np.zeros((0, ny, nx), dtype=np.float32)

    _, _, freq_hz = earfcn_to_band_info(earfcn)
    rt_cfg = dict(ctx.cfg["ray_tracing"])
    if rt_overrides:
        rt_cfg.update(rt_overrides)

    step = int(batch_size) if batch_size and batch_size > 0 else len(cells_df)
    chunks: list[np.ndarray] = []

    configure_scene_rf(ctx.scene, freq_hz, ctx.cfg["rf"], scene_cfg=ctx.cfg.get("scene"))

    for start in range(0, len(cells_df), step):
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
            check_cells_area=True,
            samples_per_tx=int(rt_cfg["samples_per_tx"]),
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

    return np.concatenate(chunks, axis=0)


def run_simulation(
    cfg: dict[str, Any] | None = None,
    earfcns: list[int] | None = None,
    rt_overrides: dict[str, Any] | None = None,
    save_dir: Path | None = None,
    batch_size: int | None = None,
    cells_df_override: pd.DataFrame | None = None,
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

    print("=" * 75)
    print("PHASE 4 / MULTI-BAND SIONNA RT SIMULATION")
    print(f"EARFCNs: {target_earfcns} | samples_per_tx={rt_effective['samples_per_tx']:,} | "
          f"max_depth={rt_effective['max_depth']} | diffuse={rt_effective['diffuse_reflection']} | "
          f"diffraction={rt_effective['diffraction']}")
    print("=" * 75)

    ctx = load_simulation_context(cfg)
    if outdoor_mask.shape != ctx.grid_shape:
        raise ValueError(
            f"outdoor_mask shape {outdoor_mask.shape} != scene grid shape {ctx.grid_shape}. "
            "Run -Prepare -BuildScene after changing area size."
        )
    eff_batch = batch_size if batch_size is not None else auto_batch_size_for_grid(ctx.grid_shape)
    manifest_frames: list[pd.DataFrame] = []
    earfcn_summaries: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for earfcn in target_earfcns:
        band_name, band_label, freq_hz = earfcn_to_band_info(earfcn)
        sub_df = cells_df[cells_df["channel_number"] == earfcn].reset_index(drop=True)
        if len(sub_df) == 0:
            print(f"  [Skip] EARFCN {earfcn}: 0 cells")
            continue

        t0 = time.perf_counter()
        pg_stack = trace_cells_for_earfcn(
            ctx,
            sub_df,
            earfcn,
            rt_overrides=rt_overrides,
            batch_size=eff_batch,
        )
        elapsed = time.perf_counter() - t0

        pg_path = out_dir / f"path_gain_earfcn_{earfcn}.npy"
        np.save(pg_path, pg_stack)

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
            f"mean={info['outdoor_best_rsrp_dbm']['mean']:.1f} dBm"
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
        "total_runtime_s": float(total_time),
        "total_cells": int(len(manifest_df)),
        "earfcns": earfcn_summaries,
        "output_dir": str(out_dir),
    }
    summary_path = out_dir / "sim_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Finished {len(manifest_df)} cells in {total_time:.2f}s -> {out_dir}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-band Sionna RT simulation.")
    parser.add_argument("--earfcns", nargs="+", type=int, default=None, help="Subset of EARFCNs to run.")
    parser.add_argument("--diffuse", action="store_true", help="Enable diffuse reflection.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional TX batch size per solver call.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory override.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    overrides = {"diffuse_reflection": True} if args.diffuse else None
    run_simulation(
        earfcns=args.earfcns,
        rt_overrides=overrides,
        save_dir=args.out_dir,
        batch_size=args.batch_size,
    )
