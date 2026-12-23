"""Build shared material observations, geometry and control once before launching workers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.materials.observations import prepare_observations
from src.materials.scene import (
    cluster_buildings,
    export_partitioned_scene,
    group_all_buildings,
    load_building_index,
    rank_buildings_by_path_attribution,
    rank_buildings_by_proximity_residuals,
    select_building_groups,
)
from src.materials.state import atomic_write_json, build_material_state, file_sha256, save_material_state


def resolve_tx_table(cfg: dict[str, Any], mat_cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    tx_src = str(mat_cfg.get("tx_source", "baseline"))
    paths = cfg["paths"]
    if tx_src == "calibrated":
        cal_cells = paths["calibrated_dir"] / "calibrated_cells_4km.parquet"
        if not cal_cells.exists():
            raise FileNotFoundError(
                f"tx_source='calibrated' requested, but {cal_cells} does not exist. "
                "Run fit-only calibration first."
            )
        return pd.read_parquet(cal_cells), "calibrated"
    return pd.read_parquet(paths["cells_parquet"]), "baseline"


def prepare_inputs(
    cfg: dict[str, Any], mat_cfg: dict[str, Any], scanner_df: pd.DataFrame,
    *, regions: int | None = None,
) -> dict[str, Any]:
    paths = cfg["paths"]
    obs_cfg = mat_cfg["observations"]
    sel_cfg = mat_cfg["selection"]
    cells_df, tx_source = resolve_tx_table(cfg, mat_cfg)
    tx_path = (paths["calibrated_dir"] / "calibrated_cells_4km.parquet"
               if tx_source == "calibrated" else paths["cells_parquet"])
    tx_hash = file_sha256(tx_path)
    rows_df, obs_df, split_meta = prepare_observations(
        scanner_df,
        cells_df,
        cfg,
        validation_fraction=float(obs_cfg["validation_fraction"]),
        seed=int(mat_cfg["seed"]),
        min_samples=int(obs_cfg["min_samples"]),
        sensitivity_counts=list(obs_cfg["sensitivity_counts"]),
    )

    shared_dir = paths["materials_dir"] / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    rows_df.to_parquet(shared_dir / "split.parquet", index=False)
    obs_df.to_parquet(shared_dir / "observations.parquet", index=False)

    # Load building index & select influential groups
    bldg_index_path = paths["scene_dir"] / "building_index.parquet"
    bldg_index = load_building_index(bldg_index_path)
    fit_obs = obs_df[obs_df["split"] == "fit"].reset_index(drop=True)
    radius_m = obs_cfg["radius_m"]
    max_groups = int(sel_cfg["max_groups"])

    if regions is not None:
        from src.materials.forward import select_search_panel

        _, training, tuning = select_search_panel(
            obs_df, cells_df, tx_per_earfcn=int(mat_cfg["search"]["tx_per_earfcn"])
        )
        if set(training) != set(cfg["rf"]["earfcns"]) or set(training) != set(tuning):
            raise ValueError("Need training and tuning links on each carrier. Increase search.tx_per_earfcn.")
        if sel_cfg["mode"] == "joint":
            groups_df, group_ids = cluster_buildings(bldg_index, fit_obs, regions, int(mat_cfg["seed"]))
            attr_meta = {"mode": "joint", "counts": groups_df.groupby("group_id").size().to_dict()}
        else:
            groups_df, group_ids, attr_meta = group_all_buildings(
                bldg_index, fit_obs, regions, int(mat_cfg["seed"])
            )
    else:
        if str(sel_cfg.get("mode", "paths")) == "paths":
            ranked, attr_meta = rank_buildings_by_path_attribution(
                cfg, bldg_index, fit_obs, cells_df, radius_m=radius_m, seed=int(mat_cfg["seed"])
            )
        else:
            ranked = rank_buildings_by_proximity_residuals(bldg_index, fit_obs, radius_m=radius_m)
            attr_meta = {"mode": "proximity_residual", "links_used": int(len(fit_obs))}

        groups_df, group_ids = select_building_groups(ranked, max_groups=max_groups, radius_m=radius_m)
    groups_df.to_parquet(shared_dir / "groups.parquet", index=False)

    part_manifest = export_partitioned_scene(
        buildings_ply=paths["scene_dir"] / "buildings.ply",
        terrain_ply=paths["scene_dir"] / "terrain.ply",
        groups_df=groups_df,
        group_ids=group_ids,
        scene_cfg=cfg["scene"],
        out_scene_dir=shared_dir / "scene",
    )

    if regions is not None:
        exported = {part["group_id"] for part in part_manifest["parts"]}
        if exported != set(group_ids) or groups_df.face_end.max() != part_manifest["original_faces"]:
            raise ValueError("Every building face must belong to an active material group")
        print(f"Assigned all {len(groups_df)} buildings to {len(group_ids)} groups: {attr_meta['counts']}")

    # Write concrete partition control state.json
    ctrl_state = build_material_state(
        method="control",
        group_ids=group_ids,
        earfcns=[int(e) for e in cfg["rf"]["earfcns"]],
        prior_material=str(cfg["scene"]["building_material"]),
        prior_scattering=float(cfg["scene"]["building_scattering_coefficient"]),
        latent_vector=[0.0] * (3 * len(group_ids)),
        scene_xml_rel="materials/shared/scene/scene.xml",
        split_sha256=split_meta["split_sha256"],
        tx_source=tx_source,
        scene_sha256=part_manifest["scene_sha256"],
        tx_sha256=tx_hash,
    )
    save_material_state(ctrl_state, paths["materials_dir"] / "control" / "state.json")

    inputs_meta = {
        "run_name": cfg.get("run_name") or "default",
        "tx_source": tx_source,
        "resolved_config": mat_cfg,
        "frozen_tx_sha256": tx_hash,
        "split": split_meta,
        "attribution": attr_meta,
        "group_ids": group_ids,
        "partition": part_manifest,
    }
    atomic_write_json(shared_dir / "inputs.json", inputs_meta)
    print(f"Prepared materials experiment at {shared_dir} | groups={group_ids} | mode={attr_meta['mode']}")
    return inputs_meta
