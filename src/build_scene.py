"""Build the 3D terrain, building, and measurement meshes for Sionna RT."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import mapbox_earcut as earcut
import mitsuba as mi
import numpy as np
import pandas as pd
import sionna.rt as rt
import trimesh

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.area_crop import load_active_rasters
from src.config import ensure_dirs, load_config
from src.prepare_data import sample_raster_local


def _build_regular_surface_mesh(
    terrain_z_grid: np.ndarray,
    sim_half_m: float,
    half_m: float,
    step_m: float,
    z_offset_m: float,
    out_path: Path,
) -> dict[str, Any]:
    """Build an upward-facing regular triangulated surface mesh over [-half_m, +half_m]^2."""
    n_cells_x = int(round((2.0 * half_m) / step_m))
    n_cells_y = int(round((2.0 * half_m) / step_m))
    nx = n_cells_x + 1
    ny = n_cells_y + 1

    xs = np.linspace(-half_m, half_m, nx, dtype=np.float64)
    ys = np.linspace(-half_m, half_m, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    x_flat = xx.ravel()
    y_flat = yy.ravel()

    tz_flat = sample_raster_local(terrain_z_grid, x_flat, y_flat, sim_half_m).astype(np.float64)
    z_flat = tz_flat + float(z_offset_m)
    verts = np.column_stack([x_flat, y_flat, z_flat]).astype(np.float32)

    r_idx, c_idx = np.meshgrid(
        np.arange(n_cells_y, dtype=np.uint32),
        np.arange(n_cells_x, dtype=np.uint32),
        indexing="ij",
    )
    v00 = r_idx * nx + c_idx
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

    tri1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
    tri2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
    faces = np.empty((2 * n_cells_y * n_cells_x, 3), dtype=np.uint32)
    faces[0::2] = tri1
    faces[1::2] = tri2

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.export(out_path)

    return {
        "path": str(out_path),
        "grid_cells": [n_cells_y, n_cells_x],
        "vertices": int(len(verts)),
        "faces": int(len(faces)),
        "z_min_m": float(z_flat.min()),
        "z_max_m": float(z_flat.max()),
        "min_face_area_m2": float(mesh.area_faces.min()),
    }


def build_terrain_mesh(
    terrain_z_grid: np.ndarray,
    sim_half_m: float,
    step_m: float,
    out_path: Path,
) -> dict[str, Any]:
    """Build the 4 km x 4 km terrain mesh (terrain.ply) from relative GLM heights."""
    return _build_regular_surface_mesh(
        terrain_z_grid=terrain_z_grid,
        sim_half_m=sim_half_m,
        half_m=sim_half_m,
        step_m=step_m,
        z_offset_m=0.0,
        out_path=out_path,
    )


def build_measurement_surface(
    terrain_z_grid: np.ndarray,
    sim_half_m: float,
    eval_half_m: float,
    cell_size_m: float,
    rx_height_m: float,
    out_path: Path,
) -> dict[str, Any]:
    """Build the 2 km x 2 km terrain-following measurement surface (meas_2km.ply)."""
    return _build_regular_surface_mesh(
        terrain_z_grid=terrain_z_grid,
        sim_half_m=sim_half_m,
        half_m=eval_half_m,
        step_m=cell_size_m,
        z_offset_m=rx_height_m,
        out_path=out_path,
    )


def build_buildings_mesh(
    bkm: np.ndarray,
    terrain_z_grid: np.ndarray,
    sim_half_m: float,
    scene_cfg: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Extrude terrain-anchored building footprints using within-contour 90th percentile height."""
    min_h = float(scene_cfg["building_min_height_m"])
    min_area = float(scene_cfg["building_min_area_m2"])
    pct = float(scene_cfg["building_height_percentile"])
    approx_eps = float(scene_cfg["contour_approx_eps_m"])

    mask = (bkm > min_h).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bldg_verts: list[np.ndarray] = []
    bldg_faces: list[np.ndarray] = []
    bldg_records: list[dict[str, Any]] = []
    v_count = 0
    f_count = 0
    n_buildings = 0
    roof_heights: list[float] = []

    for c in contours:
        c_approx = cv2.approxPolyDP(c, approx_eps, True)
        if len(c_approx) < 3 or cv2.contourArea(c_approx) < min_area:
            continue

        x, y, w, h_box = cv2.boundingRect(c)
        local_mask = np.zeros((h_box, w), dtype=np.uint8)
        shifted_contour = c - np.array([[[x, y]]], dtype=c.dtype)
        cv2.drawContours(local_mask, [shifted_contour], -1, 1, thickness=-1)

        inside_bkm = bkm[y : y + h_box, x : x + w][local_mask == 1]
        inside_bkm = inside_bkm[inside_bkm > min_h]
        if len(inside_bkm) == 0:
            continue

        h_bldg = float(np.percentile(inside_bkm, pct))
        if h_bldg < 3.0:
            continue

        inside_tz = terrain_z_grid[y : y + h_box, x : x + w][local_mask == 1]
        z_base = float(np.min(inside_tz)) - 2.0
        z_roof = float(np.median(inside_tz)) + h_bldg
        if z_roof <= z_base + 1.0:
            continue

        pts = c_approx.reshape(-1, 2).astype(np.float64)
        pts_local = np.column_stack([pts[:, 0] - sim_half_m, sim_half_m - pts[:, 1]])
        n = len(pts_local)

        # Enforce CCW polygon winding so walls face outward and roof faces +z
        signed_area2 = float(
            np.sum(
                pts_local[:, 0] * np.roll(pts_local[:, 1], -1)
                - np.roll(pts_local[:, 0], -1) * pts_local[:, 1]
            )
        )
        if abs(signed_area2) < 1e-6:
            continue
        if signed_area2 < 0.0:
            pts_local = pts_local[::-1].copy()

        try:
            tri_top = earcut.triangulate_float64(pts_local, np.array([n], dtype=np.uint32))
        except Exception:
            continue
        if len(tri_top) == 0:
            continue
        tri_top = tri_top.reshape(-1, 3).astype(np.uint32)

        p0 = pts_local[tri_top[0, 0]]
        p1 = pts_local[tri_top[0, 1]]
        p2 = pts_local[tri_top[0, 2]]
        cross_z = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if cross_z < 0.0:
            tri_top = tri_top[:, ::-1]

        vb = np.hstack([pts_local, np.full((n, 1), z_base, dtype=np.float64)])
        vt = np.hstack([pts_local, np.full((n, 1), z_roof, dtype=np.float64)])

        idx = np.arange(n, dtype=np.uint32)
        nxt = np.roll(idx, -1)
        w1 = np.column_stack([idx, nxt, n + nxt])
        w2 = np.column_stack([idx, n + nxt, n + idx])

        faces_this = np.vstack([tri_top[:, ::-1], tri_top + n, w1, w2])
        bldg_verts.append(np.vstack([vb, vt]).astype(np.float32))
        bldg_faces.append(faces_this + v_count)

        import hashlib as _hashlib

        canon_pts = np.round(pts_local, 2).tolist()
        bid = _hashlib.sha1(f"{sim_half_m:.1f}:{canon_pts}".encode("utf-8")).hexdigest()[:12]
        bldg_records.append(
            {
                "building_id": bid,
                "vertex_start": int(v_count),
                "vertex_end": int(v_count + 2 * n),
                "face_start": int(f_count),
                "face_end": int(f_count + len(faces_this)),
                "centroid_x": float(np.mean(pts_local[:, 0])),
                "centroid_y": float(np.mean(pts_local[:, 1])),
                "roof_height_m": float(h_bldg),
                "z_base_m": float(z_base),
                "z_roof_m": float(z_roof),
                "area_m2": float(cv2.contourArea(c_approx)),
            }
        )
        v_count += 2 * n
        f_count += len(faces_this)
        n_buildings += 1
        roof_heights.append(h_bldg)

    verts_all = np.vstack(bldg_verts)
    faces_all = np.vstack(bldg_faces)
    mesh = trimesh.Trimesh(vertices=verts_all, faces=faces_all, process=False)
    mesh.export(out_path)

    import pandas as _pd

    index_path = Path(out_path).with_name("building_index.parquet")
    _pd.DataFrame(bldg_records).to_parquet(index_path, index=False)

    return {
        "path": str(out_path),
        "building_index_path": str(index_path),
        "buildings": int(n_buildings),
        "vertices": int(len(verts_all)),
        "faces": int(len(faces_all)),
        "bldg_height_median_m": float(np.median(roof_heights)) if roof_heights else 0.0,
        "bldg_height_max_m": float(np.max(roof_heights)) if roof_heights else 0.0,
        "z_min_m": float(verts_all[:, 2].min()),
        "z_max_m": float(verts_all[:, 2].max()),
    }


def write_scene_xml(scene_cfg: dict[str, Any], out_path: Path) -> None:
    """Write Sionna RT Mitsuba scene XML referencing buildings.ply and terrain.ply only."""
    b_mat = scene_cfg["building_material"]
    b_thick = float(scene_cfg["building_thickness_m"])
    g_mat = scene_cfg["ground_material"]
    g_thick = float(scene_cfg["ground_thickness_m"])

    xml = f"""<scene version="2.1.0">
    <bsdf type="itu-radio-material" id="buildings_mat">
        <string name="type" value="{b_mat}"/>
        <float name="thickness" value="{b_thick}"/>
    </bsdf>
    <bsdf type="itu-radio-material" id="terrain_mat">
        <string name="type" value="{g_mat}"/>
        <float name="thickness" value="{g_thick}"/>
    </bsdf>
    <shape type="ply" id="buildings">
        <string name="filename" value="buildings.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="buildings_mat" name="bsdf"/>
    </shape>
    <shape type="ply" id="terrain">
        <string name="filename" value="terrain.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="terrain_mat" name="bsdf"/>
    </shape>
</scene>
"""
    out_path.write_text(xml, encoding="utf-8")


def check_scene_and_tx_clearance(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the Sionna scene and measurement surface, then check TX roof clearances."""
    paths = cfg["paths"]
    min_clear = float(cfg["scene"]["tx_roof_clearance_m"])
    height_bound = float(cfg["calibration_bounds"]["height_m"])

    scene = rt.load_scene(str(paths["scene_xml"]), merge_shapes=False)
    scene_shapes = sorted(list(scene.objects.keys()))

    meas_shape = mi.load_dict(
        {"type": "ply", "filename": str(paths["meas_surface_ply"]), "face_normals": True}
    )
    meas_face_count = int(meas_shape.face_count())

    cells_df = pd.read_parquet(paths["cells_parquet"])
    tx_sites = (
        cells_df[["enb_id", "local_x", "local_y", "height_m", "terrain_z", "tx_z_m", "in_2km"]]
        .drop_duplicates(["enb_id", "local_x", "local_y", "height_m", "terrain_z", "tx_z_m"])
        .sort_values(["enb_id", "height_m"])
        .reset_index(drop=True)
    )

    mi_scene = scene.mi_scene
    tx_records: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []

    for _, r in tx_sites.iterrows():
        lx = float(r["local_x"])
        ly = float(r["local_y"])
        tz = float(r["terrain_z"])
        tx_z = float(r["tx_z_m"])

        ray_up = mi.Ray3f(mi.Point3f(lx, ly, tx_z), mi.Vector3f(0.0, 0.0, 1.0))
        si_up = mi_scene.ray_intersect(ray_up)
        trapped = bool(si_up.is_valid()[0])
        up_hit_z = float(tx_z + float(si_up.t[0])) if trapped else None

        ray_dn = mi.Ray3f(mi.Point3f(lx, ly, tx_z + 200.0), mi.Vector3f(0.0, 0.0, -1.0))
        si_dn = mi_scene.ray_intersect(ray_dn)
        if bool(si_dn.is_valid()[0]):
            mesh_top_z = float((tx_z + 200.0) - float(si_dn.t[0]))
        else:
            mesh_top_z = tz

        clearance_m = tx_z - mesh_top_z
        needed_lift_m = max(0.0, (mesh_top_z + min_clear) - tx_z)
        rec = {
            "enb_id": int(r["enb_id"]),
            "in_2km": bool(r["in_2km"]),
            "height_m": float(r["height_m"]),
            "terrain_z": tz,
            "tx_z_m": tx_z,
            "mesh_top_z": mesh_top_z,
            "up_hit_z": up_hit_z,
            "clearance_m": clearance_m,
            "trapped": trapped,
            "needed_lift_m": needed_lift_m,
            "within_height_bound": needed_lift_m <= height_bound,
        }
        tx_records.append(rec)
        if trapped or clearance_m < min_clear:
            flagged.append(rec)

    return {
        "scene_shapes": scene_shapes,
        "meas_surface_faces": meas_face_count,
        "unique_tx_positions": len(tx_records),
        "trapped_count": int(sum(1 for r in tx_records if r["trapped"])),
        "low_clearance_count": len(flagged),
        "flagged_tx_sites": flagged,
    }


def run_build_scene(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build all Phase 3 meshes, write scene.xml, and verify TX clearances."""
    cfg = cfg or load_config(write_scene=True)
    ensure_dirs(cfg)
    paths = cfg["paths"]
    dom = cfg["domain"]
    scene_cfg = cfg["scene"]

    bkm, glm, raster_meta = load_active_rasters(cfg)
    if (
        abs(float(raster_meta.get("center_x", dom["center_x"])) - float(dom["center_x"])) > 0.5
        or abs(float(raster_meta.get("center_y", dom["center_y"])) - float(dom["center_y"])) > 0.5
        or abs(float(raster_meta.get("sim_half_m", dom["sim_half_m"])) - float(dom["sim_half_m"])) > 0.5
    ):
        raise ValueError(
            "Active BKM/GLM rasters do not match configured domain. Run prepare_data.py (-Prepare) before build_scene.py."
        )
    center_elev_m = float(raster_meta["center_elev_m"])
    terrain_z_grid = (glm - center_elev_m).astype(np.float32)

    sim_half_m = float(dom["sim_half_m"])
    eval_half_m = float(dom["eval_half_m"])
    eval_km = 2.0 * eval_half_m / 1000.0
    cell_size_m = float(dom["cell_size_m"])
    rx_height_m = float(dom["rx_height_m"])
    terrain_step_m = float(scene_cfg["terrain_step_m"])

    print("=" * 75)
    print(f"PHASE 3: 3D TERRAIN, BUILDING & MEASUREMENT SCENE BUILDER (eval={eval_km:g}km, guard={2*sim_half_m/1000:g}km)")
    print("=" * 75)

    terrain_info = build_terrain_mesh(
        terrain_z_grid, sim_half_m, terrain_step_m, paths["scene_dir"] / "terrain.ply"
    )
    print(f"Terrain:  {terrain_info['vertices']:,} verts, {terrain_info['faces']:,} faces, "
          f"Z=[{terrain_info['z_min_m']:.2f}, {terrain_info['z_max_m']:.2f}] m")

    meas_info = build_measurement_surface(
        terrain_z_grid, sim_half_m, eval_half_m, cell_size_m, rx_height_m, paths["meas_surface_ply"]
    )
    print(f"Meas {eval_km:g}km: {meas_info['grid_cells'][0]}x{meas_info['grid_cells'][1]} cells "
          f"({meas_info['faces']:,} faces), min_area={meas_info['min_face_area_m2']:.1f} m^2, "
          f"Z=[{meas_info['z_min_m']:.2f}, {meas_info['z_max_m']:.2f}] m")

    bldg_info = build_buildings_mesh(
        bkm, terrain_z_grid, sim_half_m, scene_cfg, paths["scene_dir"] / "buildings.ply"
    )
    print(f"Buildings:{bldg_info['buildings']:,} polygons, {bldg_info['vertices']:,} verts, "
          f"{bldg_info['faces']:,} faces, median_h={bldg_info['bldg_height_median_m']:.1f} m, "
          f"max_h={bldg_info['bldg_height_max_m']:.1f} m")

    write_scene_xml(scene_cfg, paths["scene_xml"])
    clearance_info = check_scene_and_tx_clearance(cfg)
    print(f"Sionna:   shapes={clearance_info['scene_shapes']}, "
          f"meas_faces={clearance_info['meas_surface_faces']:,}")
    print(f"TX Check: {clearance_info['unique_tx_positions']} unique TX positions | "
          f"trapped={clearance_info['trapped_count']} | "
          f"below {scene_cfg['tx_roof_clearance_m']}m clearance={clearance_info['low_clearance_count']}")
    for rec in clearance_info["flagged_tx_sites"]:
        print(f"  - eNB {rec['enb_id']} (in_2km={rec['in_2km']}): tx_z={rec['tx_z_m']:.2f}m, "
              f"mesh_top={rec['mesh_top_z']:.2f}m, clearance={rec['clearance_m']:+.2f}m, "
              f"trapped={rec['trapped']}, needed_lift={rec['needed_lift_m']:.2f}m "
              f"(within ±2m={rec['within_height_bound']})")

    summary = {
        "center_elev_m": center_elev_m,
        "terrain": terrain_info,
        "measurement_surface": meas_info,
        "buildings": bldg_info,
        "validation": clearance_info,
    }
    summary_path = paths["scene_dir"] / "scene_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_path}")
    return summary


if __name__ == "__main__":
    run_build_scene()
