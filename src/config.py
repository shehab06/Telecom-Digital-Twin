"""Configuration loader, named-run isolation, and canonical path resolver for the digital twin."""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
PHASE2_INPUTS = (
    "config_snapshot.yaml", "scene/scene.xml", "scene/meas_2km.ply",
    "scene/terrain.ply", "scene/buildings.ply", "processed/opA_cells_4km.parquet",
    "processed/opA_scanner_4km.parquet", "processed/outdoor_mask_2km.npy",
)
DEFAULT_CONFIG_PATH: Path = ROOT_DIR / "config" / "default.yaml"
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def sanitize_run_name(name: str) -> str:
    """Validate and return a filesystem-safe named run identifier."""
    clean = str(name or "").strip()
    if not clean or clean.lower() == "default":
        raise ValueError("Run name cannot be empty or 'default' (reserved for root outputs/).")
    if clean in (".", "..") or ".." in clean or not _RUN_NAME_RE.match(clean):
        raise ValueError(
            f"Invalid run name {clean!r}. Use only letters, digits, '-', '_', and '.' (no spaces or paths)."
        )
    return clean


def _build_paths(
    config_file: Path,
    run_name: str | None = None,
    write_processed: bool = False,
    write_scene: bool = False,
) -> dict[str, Path]:
    """Return resolved Path objects for all project directories and data artifacts."""
    data_dir = ROOT_DIR / "data"
    raw_dir = data_dir / "raw"
    default_processed = data_dir / "processed"
    default_scene = data_dir / "scene"
    runs_dir = ROOT_DIR / "outputs" / "runs"

    if run_name:
        run_dir = runs_dir / run_name
        outputs_dir = run_dir
        run_processed = run_dir / "processed"
        run_scene = run_dir / "scene"
        has_run_proc = (run_processed / "opA_cells_4km.parquet").exists() or (
            run_processed / "raster_meta.json"
        ).exists()
        has_run_scene = (run_scene / "scene.xml").exists()
        processed_dir = run_processed if (write_processed or has_run_proc) else default_processed
        scene_dir = run_scene if (write_scene or has_run_scene) else default_scene
        config_snapshot_yaml = run_dir / "config_snapshot.yaml"
    else:
        outputs_dir = ROOT_DIR / "outputs"
        processed_dir = default_processed
        scene_dir = default_scene
        config_snapshot_yaml = outputs_dir / "config_snapshot.yaml"

    return {
        "root": ROOT_DIR,
        "config_file": config_file,
        "config_snapshot_yaml": config_snapshot_yaml,
        "data_dir": data_dir,
        "raw_dir": raw_dir,
        "processed_dir": processed_dir,
        "scene_dir": scene_dir,
        "outputs_dir": outputs_dir,
        "runs_dir": runs_dir,
        "baseline_dir": outputs_dir / "baseline",
        "calibrated_dir": outputs_dir / "calibrated",
        "materials_dir": outputs_dir / "materials",
        "whatif_dir": outputs_dir / "whatif",
        "web_dir": ROOT_DIR / "web",
        "raw_cell_info_xlsx": raw_dir / "cell_info" / "cell_info_final_lte V2.xlsx",
        "raw_scanner_parquet": raw_dir / "scanner" / "scanner_data_lte.parquet",
        "raw_phone_parquet": raw_dir / "phone" / "phone_data_lte.parquet",
        "raw_bkm_tif": raw_dir / "city_model" / "bkm_complete_31287.tif",
        "raw_glm_tif": raw_dir / "city_model" / "glm_complete_31287.tif",
        "cells_parquet": processed_dir / "opA_cells_4km.parquet",
        "towers_gpkg": processed_dir / "opA_towers_4km.gpkg",
        "scanner_parquet": processed_dir / "opA_scanner_4km.parquet",
        "phone_parquet": processed_dir / "opA_phone_4km.parquet",
        "outdoor_mask_npy": processed_dir / "outdoor_mask_2km.npy",
        "scene_xml": scene_dir / "scene.xml",
        "meas_surface_ply": scene_dir / "meas_2km.ply",
    }


DEFAULT_MATERIAL_OPTIMIZATION: dict[str, Any] = {
    "enabled": False,
    "tx_source": "baseline",
    "seed": 42,
    "observations": {
        "min_samples": 1,
        "sensitivity_counts": [3, 20],
        "radius_m": 100.0,
        "validation_fraction": 0.20,
    },
    "selection": {
        "mode": "paths",
        "max_groups": 4,
    },
    "search": {
        "tx_per_earfcn": 2,
        "batch_size": 1,
        "samples_per_tx": 250000,
        "max_depth": 3,
        "diffuse_reflection": True,
        "diffraction": True,
        "edge_diffraction": True,
        "refraction": True,
    },
    "loss": {
        "huber_delta_db": 1.0,
        "prior_lambda_db": 0.01,
    },
    "benchmark": {
        "gpu_seconds": None,
        "wall_seconds": 900,
        "validate_at_pct": [0, 20, 40, 60, 80, 100],
    },
    "bo": {
        "warm_starts": 6,
        "guided_trials": 8,
        "global_warm_starts": 4,
        "global_guided_trials": 4,
        "xi_db": 0.01,
        "pool_size": 2048,
    },
    "bo_categorical": {
        "categories": ["concrete", "brick", "glass", "marble"],
        "warm_starts": 6,
        "trials": 15,
        "xi_db": 0.01,
        "kernel": "matern",
    },
    "adam": {
        "learning_rate": 0.01,
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "grad_clip": 1.0,
        "steps": 10,
        "global_steps": 4,
        "smoke_validate_every": 5,
        "patience": 2,
        "min_delta_db": 0.05,
    },
    "lbfgsb": {
        "maxcor": 5,
        "maxls": 10,
        "gtol": 1e-4,
    },
    "pso": {
        "particles": 6,
        "max_generations": 4,
        "global_particles": 4,
        "global_generations": 3,
        "inertia": 0.7,
        "cognitive": 1.4,
        "social": 1.4,
        "vmax": 0.20,
        "stagnation_generations": 2,
        "min_delta_db": 0.01,
    },
    "pso_adam": {
        "pso_fraction": 0.55,
        "pso_particles": 5,
        "pso_generations": 3,
        "adam_steps": 6,
        "reset_moments": True,
    },
    "acceptance": {
        "min_improvement_db": 0.2,
        "max_hit_rate_drop_pp": 1.0,
        "seeds": [42, 43],
    },
}

MATERIAL_METHOD_REGISTRY: tuple[str, ...] = (
    "joint",
    "joint_control",
    "bo",
    "adam",
    "lbfgsb",
    "pso",
    "pso_adam",
    "bo_categorical",
)


def resolve_material_optimization_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge optional cfg['material_optimization'] over defaults."""
    resolved = copy.deepcopy(DEFAULT_MATERIAL_OPTIMIZATION)
    override = cfg.get("material_optimization")
    if isinstance(override, dict):
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(resolved.get(k), dict):
                resolved[k].update(copy.deepcopy(v))
            else:
                resolved[k] = copy.deepcopy(v)
    return resolved


def load_config(
    config_path: str | Path | None = None,
    run_name: str | None = None,
    write_processed: bool = False,
    write_scene: bool = False,
) -> dict[str, Any]:
    """Load YAML configuration (respecting VDT_RUN_NAME / VDT_CONFIG) and attach cfg['paths']."""
    raw_run = run_name if run_name is not None else os.environ.get("VDT_RUN_NAME", "")
    clean_run = raw_run.strip() if raw_run else ""
    if clean_run.lower() == "default" or not clean_run:
        active_run: str | None = None
    else:
        active_run = sanitize_run_name(clean_run)

    if config_path is not None:
        cfg_file = Path(config_path).resolve()
    elif os.environ.get("VDT_CONFIG", "").strip():
        cfg_file = Path(os.environ["VDT_CONFIG"].strip()).resolve()
    elif active_run is not None:
        snap = ROOT_DIR / "outputs" / "runs" / active_run / "config_snapshot.yaml"
        cfg_file = snap if snap.exists() else DEFAULT_CONFIG_PATH
    else:
        cfg_file = DEFAULT_CONFIG_PATH

    with cfg_file.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    cfg["run_name"] = active_run
    cfg["paths"] = _build_paths(
        cfg_file,
        run_name=active_run,
        write_processed=write_processed,
        write_scene=write_scene,
    )
    return cfg


def save_config_snapshot(cfg: dict[str, Any], out_path: Path | None = None) -> Path:
    """Persist a clean YAML snapshot (excluding runtime paths/run_name) for reproducibility."""
    target = Path(out_path) if out_path is not None else cfg["paths"]["config_snapshot_yaml"]
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ("paths", "run_name")}
    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean_cfg, f, sort_keys=False, default_flow_style=False)
    return target


def _summarize_run_dir(run_name: str, run_dir: Path, cfg_file: Path) -> dict[str, Any]:
    with cfg_file.open("r", encoding="utf-8") as f:
        c = yaml.safe_load(f)
    dom = c["domain"]
    base_dir = run_dir / "baseline"
    cal_dir = run_dir / "calibrated"
    mat_dir = run_dir / "materials"
    has_base = (base_dir / "tx_manifest.parquet").exists()
    has_cal = (cal_dir / "tx_manifest.parquet").exists()
    completed_materials = [
        m for m in MATERIAL_METHOD_REGISTRY
        if (mat_dir / m / "final" / "tx_manifest.parquet").exists()
        and (mat_dir / m / "state.json").exists()
    ]

    def _read_mae(d: Path) -> float | None:
        vp = d / "validation_metrics.json"
        if not vp.exists():
            return None
        try:
            with vp.open("r", encoding="utf-8") as f:
                vm = json.load(f)
            return vm.get("tier1_per_cell", {}).get("overall", {}).get("metrics", {}).get("mae_db")
        except Exception:
            return None

    return {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "config_file": str(cfg_file),
        "center_x": float(dom["center_x"]),
        "center_y": float(dom["center_y"]),
        "eval_km": round(2.0 * float(dom["eval_half_m"]) / 1000.0, 3),
        "sim_km": round(2.0 * float(dom["sim_half_m"]) / 1000.0, 3),
        "cell_size_m": float(dom["cell_size_m"]),
        "has_baseline": has_base,
        "has_calibrated": has_cal,
        "has_materials": bool(completed_materials),
        "material_methods": completed_materials,
        "has_custom_scene": (run_dir / "scene" / "scene.xml").exists(),
        "audit_ready": run_name != "default" and (run_dir / "config_snapshot.yaml").is_file()
                       and (run_dir / "processed/opA_scanner_4km.parquet").is_file(),
        "phase2_ready": run_name != "default" and all((run_dir / p).is_file() for p in PHASE2_INPUTS),
        "baseline_mae_db": _read_mae(base_dir) if has_base else None,
        "calibrated_mae_db": _read_mae(cal_dir) if has_cal else None,
    }


def list_saved_runs() -> list[dict[str, Any]]:
    """List the default root run plus all named runs under outputs/runs/."""
    runs: list[dict[str, Any]] = []
    default_out = ROOT_DIR / "outputs"
    if DEFAULT_CONFIG_PATH.exists():
        runs.append(_summarize_run_dir("default", default_out, DEFAULT_CONFIG_PATH))

    runs_root = default_out / "runs"
    if runs_root.exists():
        for entry in sorted(runs_root.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir():
                continue
            snap = entry / "config_snapshot.yaml"
            cfg_file = snap if snap.exists() else DEFAULT_CONFIG_PATH
            if snap.exists() or (entry / "baseline" / "tx_manifest.parquet").exists() or (entry / "calibrated" / "tx_manifest.parquet").exists():
                runs.append(_summarize_run_dir(entry.name, entry, cfg_file))
    return runs


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create writable output and intermediate data directories if missing."""
    paths = cfg["paths"]
    for key in ("processed_dir", "scene_dir", "baseline_dir", "whatif_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
