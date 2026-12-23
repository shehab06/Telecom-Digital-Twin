"""Building footprint index, attribution, group selection, and PLY scene partitioning."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.materials.state import canonical_sha256, file_sha256


def load_building_index(index_path: Path) -> pd.DataFrame:
    """Load and validate ``building_index.parquet`` beside ``buildings.ply``."""
    p = Path(index_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing building index at {p}. Rebuild the scene with build_scene to retain extrusion IDs."
        )
    df = pd.read_parquet(p)
    required = [
        "building_id",
        "face_start",
        "face_end",
        "vertex_start",
        "vertex_end",
        "centroid_x",
        "centroid_y",
        "roof_height_m",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"building_index.parquet missing columns: {missing}")
    return df


def _min_distance_to_tiles(
    centroids_xy: np.ndarray,
    tile_xy: np.ndarray,
) -> np.ndarray:
    """Compute minimum Euclidean distance from each building centroid to any fit tile."""
    if len(tile_xy) == 0:
        return np.full(len(centroids_xy), float("inf"), dtype=np.float64)
    # Chunk to avoid huge memory matrices
    out = np.full(len(centroids_xy), float("inf"), dtype=np.float64)
    chunk = 512
    for s in range(0, len(centroids_xy), chunk):
        c = centroids_xy[s : s + chunk]
        dx = c[:, None, 0] - tile_xy[None, :, 0]
        dy = c[:, None, 1] - tile_xy[None, :, 1]
        d2 = dx * dx + dy * dy
        out[s : s + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


def rank_buildings_by_proximity_residuals(
    building_index: pd.DataFrame,
    fit_obs: pd.DataFrame,
    *,
    residuals_db: np.ndarray | None = None,
    sigma_m: float = 90.0,
    radius_m: float | None = 100.0,
) -> pd.DataFrame:
    """Rank buildings by normalized distance-weighted fit residuals (fallback heuristic)."""
    b_xy = building_index[["centroid_x", "centroid_y"]].to_numpy(dtype=np.float64)
    t_xy = fit_obs[["local_x", "local_y"]].to_numpy(dtype=np.float64)
    if residuals_db is None:
        weights = np.ones(len(fit_obs), dtype=np.float64)
    else:
        weights = np.abs(np.asarray(residuals_db, dtype=np.float64))
        if len(weights) != len(fit_obs):
            raise ValueError("residuals_db length must match fit_obs rows.")

    min_dist = _min_distance_to_tiles(b_xy, t_xy)
    scores = np.zeros(len(building_index), dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * float(sigma_m) * float(sigma_m))
    chunk = 256
    for s in range(0, len(b_xy), chunk):
        c = b_xy[s : s + chunk]
        dx = c[:, None, 0] - t_xy[None, :, 0]
        dy = c[:, None, 1] - t_xy[None, :, 1]
        w = np.exp(-(dx * dx + dy * dy) * inv_2s2)
        scores[s : s + chunk] = w @ weights

    out = building_index.copy()
    out["min_dist_to_fit_m"] = min_dist
    out["score"] = scores
    out["attribution_mode"] = "proximity_residual"
    if radius_m is not None:
        out["within_radius"] = out["min_dist_to_fit_m"] <= float(radius_m)
    else:
        out["within_radius"] = True
    return out.sort_values(["within_radius", "score", "building_id"], ascending=[False, False, True]).reset_index(drop=True)


def rank_buildings_by_path_attribution(
    cfg: dict[str, Any],
    building_index: pd.DataFrame,
    fit_obs: pd.DataFrame,
    cells_df: pd.DataFrame,
    *,
    radius_m: float | None = 100.0,
    max_links: int = 200,
    max_depth: int = 3,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attribute reflected path power to buildings using Sionna PathSolver.

    Falls back cleanly to proximity-residual ranking if Sionna RT / GPU is unavailable
    or if path attribution fails.
    """
    try:
        import sionna.rt as rt  # type: ignore
        from src.rf_model import configure_scene_rf, earfcn_to_band_info
    except Exception as exc:
        ranked = rank_buildings_by_proximity_residuals(building_index, fit_obs, radius_m=radius_m)
        return ranked, {
            "mode": "proximity_residual",
            "fallback_reason": f"Sionna RT unavailable: {exc}",
            "links_used": int(len(fit_obs)),
        }

    try:
        scene = rt.load_scene(str(cfg["paths"]["scene_xml"]), merge_shapes=False)
        solver = rt.PathSolver()
        face_ends = building_index["face_end"].to_numpy(dtype=np.int64)
        b_ids = building_index["building_id"].astype(str).to_numpy()
        power_by_bldg: dict[str, float] = {bid: 0.0 for bid in b_ids}
        rx_z = float(cfg["domain"].get("rx_height_m", 1.5))

        sample = fit_obs.iloc[: min(len(fit_obs), int(max_links))]
        tx_lookup = cells_df.set_index("cell_id")
        links_traced = 0

        for earfcn, grp in sample.groupby("earfcn"):
            _, _, freq_hz = earfcn_to_band_info(int(earfcn))
            configure_scene_rf(scene, freq_hz, cfg["rf"], scene_cfg=cfg.get("scene"))
            for _, row in grp.iterrows():
                cid = int(row["cell_id"])
                if cid not in tx_lookup.index:
                    continue
                tx_row = tx_lookup.loc[cid]
                for name in list(scene.transmitters.keys()):
                    scene.remove(name)
                for name in list(scene.receivers.keys()):
                    scene.remove(name)
                scene.add(
                    rt.Transmitter(
                        name="tx_attr",
                        position=[float(tx_row["local_x"]), float(tx_row["local_y"]), float(tx_row["tx_z_m"])],
                    )
                )
                scene.add(
                    rt.Receiver(
                        name="rx_attr",
                        position=[float(row["local_x"]), float(row["local_y"]), rx_z],
                    )
                )
                paths = solver(scene, max_depth=int(max_depth), specular_reflection=True, diffuse_reflection=False, seed=int(seed))
                primitives = np.asarray(paths.primitives)
                if primitives.size == 0:
                    continue
                a_r, a_i = paths.a
                p_path = np.sum(np.asarray(a_r) ** 2 + np.asarray(a_i) ** 2, axis=tuple(range(len(np.asarray(a_r).shape) - 1)))
                seen_for_link: set[str] = set()
                for prim_idx in np.unique(primitives[primitives >= 0]):
                    bi = int(np.searchsorted(face_ends, int(prim_idx), side="right"))
                    if 0 <= bi < len(b_ids):
                        seen_for_link.add(b_ids[bi])
                link_p = float(np.sum(p_path)) if p_path.size else 0.0
                for bid in seen_for_link:
                    power_by_bldg[bid] += link_p
                links_traced += 1

        if links_traced == 0 or sum(power_by_bldg.values()) <= 0.0:
            raise RuntimeError("PathSolver attributed zero reflected power.")

        b_xy = building_index[["centroid_x", "centroid_y"]].to_numpy(dtype=np.float64)
        t_xy = fit_obs[["local_x", "local_y"]].to_numpy(dtype=np.float64)
        out = building_index.copy()
        out["min_dist_to_fit_m"] = _min_distance_to_tiles(b_xy, t_xy)
        out["score"] = out["building_id"].astype(str).map(power_by_bldg).astype(np.float64)
        out["attribution_mode"] = "paths"
        out["within_radius"] = (out["min_dist_to_fit_m"] <= float(radius_m)) if radius_m is not None else True
        total_p = float(out["score"].sum())
        inside_p = float(out.loc[out["within_radius"], "score"].sum())
        excluded_frac = 1.0 - (inside_p / total_p) if total_p > 0 else 0.0
        ranked = out.sort_values(["within_radius", "score", "building_id"], ascending=[False, False, True]).reset_index(drop=True)
        return ranked, {
            "mode": "paths",
            "links_used": int(links_traced),
            "radius_m": float(radius_m) if radius_m is not None else None,
            "excluded_power_fraction": float(excluded_frac),
        }
    except Exception as exc:
        ranked = rank_buildings_by_proximity_residuals(building_index, fit_obs, radius_m=radius_m)
        return ranked, {
            "mode": "proximity_residual",
            "fallback_reason": str(exc),
            "links_used": int(len(fit_obs)),
        }


def select_building_groups(
    ranked_buildings: pd.DataFrame,
    *,
    max_groups: int = 4,
    radius_m: float | None = 100.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Assign top ``max_groups`` eligible buildings to active groups and the rest to ``frozen``."""
    df = ranked_buildings.copy()
    if "within_radius" not in df.columns:
        df["within_radius"] = (df["min_dist_to_fit_m"] <= float(radius_m)) if radius_m is not None else True

    eligible = df[df["within_radius"]].sort_values(["score", "building_id"], ascending=[False, True])
    chosen_ids = eligible["building_id"].astype(str).head(int(max_groups)).tolist()
    group_map = {bid: f"g{idx}" for idx, bid in enumerate(chosen_ids)}
    group_ids = [f"g{idx}" for idx in range(len(chosen_ids))]

    df["group_id"] = df["building_id"].astype(str).map(group_map).fillna("frozen")
    return df, group_ids


def cluster_buildings(buildings: pd.DataFrame, fit_obs: pd.DataFrame, n_regions: int, seed: int):
    """Partition all buildings by location, morphology and proximity to fit measurements."""
    from scipy.spatial import cKDTree
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    if not 1 <= n_regions <= len(buildings) or not buildings.building_id.is_unique:
        raise ValueError("Need unique buildings and at least one per region")
    if fit_obs.empty or not fit_obs["split"].eq("fit").all():
        raise ValueError("Clustering requires fit observations only")
    if "area_m2" not in buildings:
        raise ValueError("Rebuild the scene for joint optimization. The building index lacks area_m2.")
    df = buildings.sort_values("building_id").reset_index(drop=True)
    xy = df[["centroid_x", "centroid_y"]].to_numpy(float)
    df["neighbors_100m"] = cKDTree(xy).query_ball_point(xy, 100, return_length=True) - 1
    df["fit_distance_m"] = cKDTree(fit_obs[["local_x", "local_y"]]).query(xy)[0]
    features = np.column_stack((xy, df.roof_height_m, np.log1p(df.area_m2),
                                df.neighbors_100m, np.log1p(df.fit_distance_m)))
    # Prefer nearby buildings without forcing dissimilar blocks into one material.
    scaled = StandardScaler().fit_transform(features)
    scaled[:, :2] *= 2
    labels = KMeans(n_clusters=n_regions, random_state=seed, n_init=10).fit_predict(scaled)
    if len(np.unique(labels)) != n_regions:
        raise ValueError("Too few distinct building features for requested regions")
    groups = [f"g{i}" for i in range(n_regions)]
    df["group_id"] = [groups[i] for i in labels]
    return df, groups


def group_all_buildings(
    buildings: pd.DataFrame, fit_tiles: pd.DataFrame, regions: int, seed: int,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Assign each footprint to the nearest training-region center in local meters."""
    from sklearn.cluster import KMeans

    xy = fit_tiles.drop_duplicates(["grid_row", "grid_col"])[["local_x", "local_y"]].to_numpy(float)
    if regions < 1 or regions > len(xy):
        raise ValueError(f"Need at least {regions} distinct training tile locations, found {len(xy)}")
    if buildings.empty or not buildings.building_id.is_unique:
        raise ValueError("Expected a nonempty index with unique building IDs")
    faces = buildings.sort_values("face_start")
    starts, ends = faces.face_start.to_numpy(), faces.face_end.to_numpy()
    if starts[0] != 0 or (ends <= starts).any() or not np.array_equal(starts[1:], ends[:-1]):
        raise ValueError("Building face ranges must be contiguous and non-overlapping")
    model = KMeans(n_clusters=regions, random_state=seed, n_init=10).fit(xy)
    labels = model.predict(buildings[["centroid_x", "centroid_y"]].to_numpy(float))
    active = sorted(set(labels.tolist()))
    ids = [f"g{i}" for i in range(len(active))]
    mapping = dict(zip(active, ids))
    groups = buildings.assign(group_id=[mapping[label] for label in labels])
    return groups, ids, {
        "mode": "regions", "requested_regions": regions,
        "centers_m": dict(zip(ids, model.cluster_centers_[active].tolist())),
        "buildings": len(groups), "counts": groups.groupby("group_id").size().to_dict(),
    }


def export_partitioned_scene(
    *,
    buildings_ply: Path,
    terrain_ply: Path,
    groups_df: pd.DataFrame,
    group_ids: list[str],
    scene_cfg: dict[str, Any],
    out_scene_dir: Path,
) -> dict[str, Any]:
    """Export one PLY per active building group plus a frozen remainder and ``scene.xml``.

    Verifies exact face conservation: every face in the original ``buildings.ply``
    appears in exactly one exported building mesh.
    """
    import trimesh

    out_dir = Path(out_scene_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_mesh = trimesh.load(str(buildings_ply), process=False, force="mesh")
    verts = np.asarray(src_mesh.vertices, dtype=np.float32)
    faces = np.asarray(src_mesh.faces, dtype=np.int64)
    total_faces = len(faces)

    # Map every original face to a group label
    face_group = np.full(total_faces, "frozen", dtype=object)
    for _, row in groups_df.iterrows():
        f0 = int(row["face_start"])
        f1 = int(row["face_end"])
        gid = str(row["group_id"])
        face_group[f0:f1] = gid

    exported_files: list[dict[str, Any]] = []
    face_sum = 0
    bsdf_blocks: list[str] = []
    shape_blocks: list[str] = []

    b_mat = str(scene_cfg["building_material"])
    b_thick = float(scene_cfg["building_thickness_m"])
    g_mat = str(scene_cfg["ground_material"])
    g_thick = float(scene_cfg["ground_thickness_m"])

    all_labels = list(group_ids) + ["frozen"]
    for gid in all_labels:
        mask = face_group == gid
        count = int(np.sum(mask))
        if count == 0:
            continue
        sub_faces = faces[mask]
        used_v, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
        sub_verts = verts[used_v]
        remapped_faces = inv.reshape(-1, 3)

        fname = f"bldg_{gid}.ply"
        sub_mesh = trimesh.Trimesh(vertices=sub_verts, faces=remapped_faces, process=False)
        sub_mesh.export(out_dir / fname)

        mat_id = f"bldg_group_{gid}_mat" if gid != "frozen" else "buildings_frozen_mat"
        shape_id = f"bldg_group_{gid}" if gid != "frozen" else "buildings_frozen"
        bsdf_blocks.append(
            f'    <bsdf type="itu-radio-material" id="{mat_id}">\n'
            f'        <string name="type" value="{b_mat}"/>\n'
            f'        <float name="thickness" value="{b_thick}"/>\n'
            f'    </bsdf>'
        )
        shape_blocks.append(
            f'    <shape type="ply" id="{shape_id}">\n'
            f'        <string name="filename" value="{fname}"/>\n'
            f'        <boolean name="face_normals" value="true"/>\n'
            f'        <ref id="{mat_id}" name="bsdf"/>\n'
            f'    </shape>'
        )
        exported_files.append({"group_id": gid, "filename": fname, "faces": count, "mat_id": mat_id})
        face_sum += count

    if face_sum != total_faces:
        raise AssertionError(
            f"Face conservation failed during scene partition: exported {face_sum} != original {total_faces}."
        )

    # Copy terrain mesh reference (local copy for self-contained scene.xml)
    terrain_dst = out_dir / "terrain.ply"
    if Path(terrain_ply).resolve() != terrain_dst.resolve():
        terrain_dst.write_bytes(Path(terrain_ply).read_bytes())

    bsdf_blocks.append(
        f'    <bsdf type="itu-radio-material" id="terrain_mat">\n'
        f'        <string name="type" value="{g_mat}"/>\n'
        f'        <float name="thickness" value="{g_thick}"/>\n'
        f'    </bsdf>'
    )
    shape_blocks.append(
        '    <shape type="ply" id="terrain">\n'
        '        <string name="filename" value="terrain.ply"/>\n'
        '        <boolean name="face_normals" value="true"/>\n'
        '        <ref id="terrain_mat" name="bsdf"/>\n'
        '    </shape>'
    )

    xml = '<scene version="2.1.0">\n' + "\n".join(bsdf_blocks) + "\n" + "\n".join(shape_blocks) + "\n</scene>\n"
    scene_xml = out_dir / "scene.xml"
    scene_xml.write_text(xml, encoding="utf-8")

    manifest = {
        "scene_xml": str(scene_xml),
        "original_faces": int(total_faces),
        "exported_faces": int(face_sum),
        "face_conserved": True,
        "group_ids": list(group_ids),
        "parts": exported_files,
        "scene_sha256": file_sha256(scene_xml),
        "manifest_sha256": canonical_sha256(exported_files),
    }
    (out_dir / "partition_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
