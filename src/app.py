"""FastAPI backend for the interactive 3D WebGL & multi-band What-If GUI."""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import concurrent.futures
import copy
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyproj
import trimesh
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.area_crop import (
    build_vienna_overview,
    inspect_geotiff_meta,
    load_active_rasters,
    validate_domain_in_tif_bounds,
)
from src.config import (
    DEFAULT_CONFIG_PATH,
    ROOT_DIR,
    list_saved_runs,
    load_config,
    sanitize_run_name,
    save_config_snapshot,
)
from src.kpi_engine import compute_composite_kpis, load_simulation_cache, local_xy_to_grid_rc
from src.experiments.phase2_gui import Phase2Request, report_routes
from src.prepare_data import sample_raster_local
from src.rf_model import earfcn_to_band_info
from src.run_setup import configure_named_run
from src.whatif import WhatIfEngine, _kill_process_tree

_DRJIT_ABORT_CODES = {3221226505, -1073740791, 3221225477, -1073741819}
_CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.ya?ml$")
_PLOT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.png$")
_HEX_COLOR_RE = re.compile(r"^#?[0-9A-Fa-f]{6}$")
ALLOWED_CMAPS = {
    "turbo",
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "jet",
    "coolwarm",
    "RdYlGn",
    "RdBu_r",
    "RdBu",
    "bwr",
    "PiYG",
    "Spectral",
    "PRGn",
    "PuOr",
}


def _parse_hex_rgb(
    hex_str: str | None,
    default: tuple[int, int, int] = (22, 26, 34),
) -> tuple[int, int, int]:
    """Parse a '#RRGGBB' hex color string into an (R, G, B) byte tuple."""
    if hex_str is None or not str(hex_str).strip():
        return default
    clean = str(hex_str).strip()
    if not _HEX_COLOR_RE.match(clean):
        raise ValueError(f"Invalid hex color {hex_str!r}; expected #RRGGBB.")
    raw = clean.lstrip("#")
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))


def _dilate_sparse_outdoor_grid(grid: np.ndarray, outdoor_mask: np.ndarray) -> np.ndarray:
    """Fill 1-pixel NaN outdoor neighbors on sparse drive-test tracks without altering observed pixels."""
    arr = np.asarray(grid, dtype=np.float32)
    out = np.asarray(outdoor_mask, dtype=bool)
    fin = np.isfinite(arr)
    n_out = max(1, int(np.sum(out)))
    n_fin_out = int(np.sum(fin & out))
    if n_fin_out == 0 or n_fin_out >= 0.35 * n_out:
        return arr

    # Vectorized 3x3 neighbor average only on NaN outdoor pixels
    val_pad = np.pad(np.where(fin, arr, 0.0), 1, mode="constant", constant_values=0.0)
    cnt_pad = np.pad(fin.astype(np.float32), 1, mode="constant", constant_values=0.0)
    ny, nx = arr.shape
    sum_nbr = np.zeros_like(arr, dtype=np.float32)
    cnt_nbr = np.zeros_like(arr, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            r0 = 1 + dy
            c0 = 1 + dx
            sum_nbr += val_pad[r0 : r0 + ny, c0 : c0 + nx]
            cnt_nbr += cnt_pad[r0 : r0 + ny, c0 : c0 + nx]

    fill_mask = out & (~fin) & (cnt_nbr > 0.0)
    filled = arr.copy()
    filled[fill_mask] = sum_nbr[fill_mask] / cnt_nbr[fill_mask]
    return filled
_PIPELINE_STAGE_MAP: dict[str, tuple[str, ...]] = {
    "prepare": ("src/prepare_data.py",),
    "build_scene": ("src/build_scene.py",),
    "simulate": ("src/simulator.py",),
    "validate": ("src/validate.py",),
    "calibrate": ("src/calibrate.py",),
    "test": ("-m", "pytest", "tests", "-v"),
}


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _sanitize_config_filename(name: str) -> str:
    clean = str(name or "").strip()
    if not clean:
        raise ValueError("Config filename cannot be empty.")
    if not clean.lower().endswith((".yaml", ".yml")):
        clean += ".yaml"
    if ".." in clean or "/" in clean or "\\" in clean or not _CONFIG_NAME_RE.match(clean):
        raise ValueError(f"Invalid config filename {clean!r}. Use letters, digits, '-', '_', '.' ending in .yaml.")
    return clean


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _summarize_validation_blob(val_data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not val_data:
        return None
    comp = val_data.get("outdoor_kpis", {}).get("composite") or {}
    t1_overall = val_data.get("tier1_per_cell", {}).get("overall") or {}
    t1_m = t1_overall.get("metrics") or {}
    t2 = val_data.get("tier2_best_server") or {}
    t2_scan = (t2.get("scanner_known_cells") or {}).get("metrics") or {}
    t2_phone = (t2.get("phone_known_cells") or {}).get("metrics") or {}
    return {
        "outdoor_hit_pct": comp.get("outdoor_hit_pct"),
        "rsrp_median_dbm": comp.get("rsrp_median_dbm"),
        "rsrp_mean_dbm": comp.get("rsrp_mean_dbm"),
        "rsrp_p10_dbm": comp.get("rsrp_p10_dbm"),
        "rsrp_p90_dbm": comp.get("rsrp_p90_dbm"),
        "pct_rsrp_ge_neg95": comp.get("pct_rsrp_ge_neg95"),
        "sinr_mean_db": comp.get("sinr_mean_db"),
        "sinr_median_db": comp.get("sinr_median_db"),
        "pct_sinr_ge_10db": comp.get("pct_sinr_ge_10db"),
        "pct_lit_sinr_lt_0db": comp.get("pct_lit_sinr_lt_0db"),
        "tier1_mae_db": t1_m.get("mae_db"),
        "tier1_rmse_db": t1_m.get("rmse_db"),
        "tier1_bias_db": t1_m.get("bias_db"),
        "tier1_corr": t1_m.get("correlation"),
        "tier1_within_6db": t1_m.get("pct_within_6db"),
        "tier1_within_10db": t1_m.get("pct_within_10db"),
        "tier1_p50_abs_err_db": t1_m.get("p50_abs_err_db"),
        "tier1_p90_abs_err_db": t1_m.get("p90_abs_err_db"),
        "tier1_hit_pct": t1_overall.get("sim_hit_pct"),
        "tier2_scanner_mae_db": t2_scan.get("mae_db"),
        "tier2_phone_mae_db": t2_phone.get("mae_db"),
    }


def _collect_run_metrics_entry(run_info: dict[str, Any], include_detail: bool = False) -> dict[str, Any]:
    run_dir = Path(run_info["run_dir"])
    cfg_file = Path(run_info["config_file"])
    config_summary: dict[str, Any] = {}
    if cfg_file.exists():
        try:
            with cfg_file.open("r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            rt = c.get("ray_tracing") or {}
            sc = c.get("scene") or {}
            rf = c.get("rf") or {}
            config_summary = {
                "samples_per_tx": rt.get("samples_per_tx"),
                "max_depth": rt.get("max_depth"),
                "building_material": sc.get("building_material"),
                "building_scattering_coefficient": sc.get("building_scattering_coefficient"),
                "ground_material": sc.get("ground_material"),
                "diffuse_reflection": rt.get("diffuse_reflection"),
                "diffraction": rt.get("diffraction"),
                "earfcns": rf.get("earfcns"),
            }
        except Exception:
            pass

    base_dir = run_dir / "baseline"
    cal_dir = run_dir / "calibrated"
    base_val = _read_json_safe(base_dir / "validation_metrics.json")
    cal_val = _read_json_safe(cal_dir / "validation_metrics.json")
    cal_rep = _read_json_safe(cal_dir / "calibration_report.json")
    if cal_rep is None:
        cal_rep = (_read_json_safe(run_dir / "paired_study/calibration.json") or {}).get("report")

    base_sum = _summarize_validation_blob(base_val)
    cal_sum = _summarize_validation_blob(cal_val)
    d_mae = (
        float(cal_sum["tier1_mae_db"]) - float(base_sum["tier1_mae_db"])
        if base_sum and cal_sum and base_sum.get("tier1_mae_db") is not None and cal_sum.get("tier1_mae_db") is not None
        else None
    )
    holdout_raw = ((cal_rep or {}).get("raw_baseline_split") or {}).get("holdout", {}).get("mae_db")
    holdout_cal = ((cal_rep or {}).get("calibrated_split") or {}).get("holdout", {}).get("mae_db")

    entry: dict[str, Any] = {
        "run_name": run_info["run_name"],
        "eval_km": run_info["eval_km"],
        "sim_km": run_info["sim_km"],
        "cell_size_m": run_info["cell_size_m"],
        "has_baseline": bool(run_info["has_baseline"]),
        "has_calibrated": bool(run_info["has_calibrated"]),
        "config_summary": config_summary,
        "baseline": base_sum,
        "calibrated": cal_sum,
        "delta_mae_db": d_mae,
        "holdout_raw_mae_db": holdout_raw,
        "holdout_cal_mae_db": holdout_cal,
    }
    if include_detail:
        base_plots = sorted(p.name for p in base_dir.glob("*.png")) if base_dir.exists() else []
        cal_plots = sorted(p.name for p in cal_dir.glob("*.png")) if cal_dir.exists() else []
        entry.update(
            {
                "baseline_validation": base_val,
                "calibrated_validation": cal_val,
                "calibration_report": cal_rep,
                "baseline_plots": base_plots,
                "calibrated_plots": cal_plots,
            }
        )
    return entry


def _clean_config_dict(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate required sections and return a serializable config dict."""
    required = ("project", "domain", "scene", "rf", "ray_tracing", "calibration_bounds", "validation")
    missing = [k for k in required if k not in raw_cfg or not isinstance(raw_cfg[k], dict)]
    if missing:
        raise ValueError(f"Config missing required section(s): {', '.join(missing)}")

    cleaned = {k: copy.deepcopy(v) for k, v in raw_cfg.items() if k not in ("paths", "run_name")}
    dom = cleaned["domain"]
    sim_half = float(dom["sim_half_m"])
    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    if eval_half <= 0 or sim_half < eval_half or cell_size <= 0:
        raise ValueError("Domain must satisfy sim_half_m >= eval_half_m > 0 and cell_size_m > 0.")
    ratio = (2.0 * eval_half) / cell_size
    if abs(ratio - round(ratio)) > 1e-6:
        raise ValueError(
            f"Evaluation width {2 * eval_half:.1f} m must be cleanly divisible by cell_size_m={cell_size:.1f} m."
        )
    earfcns = cleaned["rf"].get("earfcns") or []
    if not earfcns:
        raise ValueError("rf.earfcns must contain at least one EARFCN.")
    return cleaned


def _build_measured_grids(cfg: dict[str, Any], grid_shape: tuple[int, int]) -> dict[str, Any]:
    """Aggregate outdoor scanner RSRP and CINR onto the evaluation grid (composite + per-EARFCN)."""
    ny, nx = int(grid_shape[0]), int(grid_shape[1])
    empty_pair = {
        "rsrp_dbm": np.full((ny, nx), np.nan, dtype=np.float32),
        "sinr_db": np.full((ny, nx), np.nan, dtype=np.float32),
    }

    scan_path = Path(cfg["paths"]["scanner_parquet"])
    if not scan_path.exists():
        return {"composite": copy.deepcopy(empty_pair), "per_earfcn": {}}

    df = pd.read_parquet(scan_path)
    val_cfg = cfg["validation"]
    dom = cfg["domain"]
    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    min_meas = float(val_cfg["min_measured_rsrp_dbm"])

    mask = df["in_2km"].to_numpy(dtype=bool) & (df["rsrp_dbm"].to_numpy(dtype=np.float64) >= min_meas)
    if bool(val_cfg.get("exclude_indoor_gnss", True)) and "is_indoor_gnss" in df.columns:
        mask = mask & (~df["is_indoor_gnss"].to_numpy(dtype=bool))
    if "in_sim_cells" in df.columns and np.any(mask & df["in_sim_cells"].to_numpy(dtype=bool)):
        mask = mask & df["in_sim_cells"].to_numpy(dtype=bool)

    sub = df.loc[mask].copy()
    if len(sub) == 0:
        return {"composite": copy.deepcopy(empty_pair), "per_earfcn": {}}

    r, c = local_xy_to_grid_rc(
        sub["local_x"].to_numpy(dtype=np.float64),
        sub["local_y"].to_numpy(dtype=np.float64),
        eval_half,
        cell_size,
        ny,
    )
    sub["grid_row"] = r
    sub["grid_col"] = c

    def _rasterize(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        rsrp_grid = np.full((ny, nx), np.nan, dtype=np.float32)
        sinr_grid = np.full((ny, nx), np.nan, dtype=np.float32)
        if len(frame) == 0:
            return {"rsrp_dbm": rsrp_grid, "sinr_db": sinr_grid}
        best = frame.sort_values("rsrp_dbm", ascending=False).drop_duplicates(["grid_row", "grid_col"])
        rr = best["grid_row"].to_numpy(dtype=np.int64)
        cc = best["grid_col"].to_numpy(dtype=np.int64)
        rsrp_grid[rr, cc] = best["rsrp_dbm"].to_numpy(dtype=np.float32)
        if "cinr_db" in best.columns:
            sinr_vals = best["cinr_db"].to_numpy(dtype=np.float32)
            fin = np.isfinite(sinr_vals)
            sinr_grid[rr[fin], cc[fin]] = sinr_vals[fin]
        return {"rsrp_dbm": rsrp_grid, "sinr_db": sinr_grid}

    per_earfcn: dict[int, dict[str, np.ndarray]] = {}
    for ch in cfg["rf"]["earfcns"]:
        ch_int = int(ch)
        per_earfcn[ch_int] = _rasterize(sub[sub["channel_number"] == ch_int])

    return {
        "composite": _rasterize(sub),
        "per_earfcn": per_earfcn,
    }


def build_web_geometry(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build compact evaluation-domain terrain grid and 3D buildings mesh for Three.js."""
    paths = cfg["paths"]
    dom = cfg["domain"]
    eval_half = float(dom["eval_half_m"])
    sim_half = float(dom["sim_half_m"])

    _, glm, meta = load_active_rasters(cfg)
    center_elev = float(meta["center_elev_m"])
    terrain_z = (glm - center_elev).astype(np.float32)

    nx = 101 if eval_half <= 1500.0 else 121
    ny = nx
    xs = np.linspace(-eval_half, eval_half, nx, dtype=np.float64)
    # North (+eval_half) to South (-eval_half) matches Three.js PlaneGeometry vertex order
    ys = np.linspace(eval_half, -eval_half, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    zz = sample_raster_local(terrain_z, xx.ravel(), yy.ravel(), sim_half).astype(np.float32)

    bldg_mesh = trimesh.load(paths["scene_dir"] / "buildings.ply", process=False)
    verts = np.asarray(bldg_mesh.vertices, dtype=np.float32)
    faces = np.asarray(bldg_mesh.faces, dtype=np.uint32)

    tri_centroids = verts[faces].mean(axis=1)
    clip_lim = eval_half + 50.0
    keep = (np.abs(tri_centroids[:, 0]) <= clip_lim) & (np.abs(tri_centroids[:, 1]) <= clip_lim)
    kept_faces = faces[keep]

    unique_v, inverse = np.unique(kept_faces.ravel(), return_inverse=True)
    compact_verts = np.ascontiguousarray(verts[unique_v], dtype=np.float32)
    compact_faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.uint32)

    return {
        "terrain": {
            "size_m": float(2.0 * eval_half),
            "nx": nx,
            "ny": ny,
            "z_min": float(zz.min()),
            "z_max": float(zz.max()),
            "z_b64": base64.b64encode(np.ascontiguousarray(zz).tobytes()).decode("ascii"),
        },
        "buildings": {
            "vertex_count": int(len(compact_verts)),
            "face_count": int(len(compact_faces)),
            "positions_b64": base64.b64encode(compact_verts.tobytes()).decode("ascii"),
            "indices_b64": base64.b64encode(compact_faces.tobytes()).decode("ascii"),
        },
    }


def render_heatmap_png(
    grid: np.ndarray,
    outdoor_mask: np.ndarray,
    metric: str,
    view: str,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap_name: str | None = None,
    nan_rgb: tuple[int, int, int] = (22, 26, 34),
    dilate_sparse: bool = False,
) -> bytes:
    """Render an origin='lower' metric grid into a top-down RGBA PNG."""
    if view == "delta":
        cmap_name = cmap_name or "RdYlGn"
        vmin = -8.0 if vmin is None else float(vmin)
        vmax = 8.0 if vmax is None else float(vmax)
    elif metric == "sinr":
        cmap_name = cmap_name or "coolwarm"
        vmin = -5.0 if vmin is None else float(vmin)
        vmax = 25.0 if vmax is None else float(vmax)
    else:
        cmap_name = cmap_name or "turbo"
        vmin = -115.0 if vmin is None else float(vmin)
        vmax = -55.0 if vmax is None else float(vmax)

    if cmap_name not in ALLOWED_CMAPS:
        raise ValueError(f"Unsupported colormap {cmap_name!r}. Choose one of: {sorted(ALLOWED_CMAPS)}")
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        raise ValueError(f"Heatmap range requires vmax > vmin (got vmin={vmin}, vmax={vmax}).")

    work_grid = _dilate_sparse_outdoor_grid(grid, outdoor_mask) if dilate_sparse else np.asarray(grid, dtype=np.float32)

    # Flip vertically so row 0 of the PNG corresponds to North (+y) for Three.js PlaneGeometry UVs
    g_top = np.asarray(work_grid, dtype=np.float32)[::-1, :]
    out_top = np.asarray(outdoor_mask, dtype=bool)[::-1, :]

    valid = np.isfinite(g_top)
    norm = np.clip((np.where(valid, g_top, vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = (cmap(norm) * 255.0).astype(np.uint8)

    rgba[~valid] = [int(nan_rgb[0]), int(nan_rgb[1]), int(nan_rgb[2]), 235]
    bldg = ~out_top
    rgba[bldg, :3] = (rgba[bldg, :3].astype(np.float32) * 0.45).astype(np.uint8)
    rgba[bldg, 3] = 210

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class EditItem(BaseModel):
    scope: str = "sector"
    cell_id: int | list[int] | None = None
    enb_id: int | list[int] | None = None
    azimuth_deg: float | None = None
    earfcn: int | list[int] | None = None
    cx: float = 0.0
    cy: float = 0.0
    r_min_m: float = 0.0
    r_max_m: float = 1e9
    delta_rs_power_dbm: float | None = None
    rs_power_dbm: float | None = None
    delta_electrical_tilt_deg: float | None = None
    electrical_tilt_deg: float | None = None
    delta_mechanical_tilt_deg: float | None = None
    mechanical_tilt_deg: float | None = None
    delta_azimuth_deg: float | None = None
    azimuth_deg_set: float | None = None
    delta_height_m: float | None = None
    height_m: float | None = None
    enabled: bool | None = None


class ScenarioRequest(BaseModel):
    name: str = "gui_scenario"
    enforce_mentor_bounds: bool = False
    edits: list[EditItem] = Field(default_factory=list)


class SwitchBaseRequest(BaseModel):
    source: str


class SwitchRunRequest(BaseModel):
    run_name: str


class RunAreaRequest(BaseModel):
    run_name: str
    center_x: float
    center_y: float
    eval_km: float = 2.0
    guard_km: float | None = None
    cell_size_m: float = 10.0
    run_calibrate: bool = True


class SaveConfigRequest(BaseModel):
    filename: str
    config: dict[str, Any] | None = None
    raw_yaml: str | None = None


class RunPipelineRequest(BaseModel):
    run_name: str = "default"
    config: dict[str, Any] | None = None
    raw_yaml: str | None = None
    config_name: str | None = None
    stages: list[str] = Field(default_factory=lambda: ["simulate", "validate"])


class ExportRequest(BaseModel):
    name: str | None = None


class AppState:
    """Thread-safe container holding active WhatIfEngine, cached geometry/scanner grids, and pipeline jobs."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.lock = threading.Lock()
        self.gpu_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sionna-gpu"
        )
        self.base_source = self._default_source_for_cfg(self.cfg)
        self.engine = WhatIfEngine(
            self.cfg,
            base_dir=self._source_dir(self.base_source, self.cfg),
            retrace_in_subprocess=True,
            retrace_batch_size=32,
        )
        self.latest_result: dict[str, Any] | None = None
        self.geometry_cache: dict[str, Any] | None = None
        self.vienna_overview_cache: dict[str, Any] | None = None
        self.measured_grids_cache: dict[str, Any] | None = None
        self.source_kpis_cache: dict[str, dict[str, Any]] = {}

        self.job_lock = threading.Lock()
        self.job_proc: subprocess.Popen[str] | None = None
        self.job_cancelled = False
        self.pause_file: Path | None = None
        self.area_job: dict[str, Any] = {
            "status": "idle",
            "run_name": None,
            "current_stage": None,
            "stage_index": 0,
            "stage_total": 0,
            "stages_completed": [],
            "log_tail": [],
            "error": None,
        }

    def _source_dir(self, source: str, cfg: dict[str, Any] | None = None) -> Path:
        c = cfg or self.cfg
        if source == "calibrated":
            return c["paths"]["calibrated_dir"]
        if source == "baseline":
            return c["paths"]["baseline_dir"]
        if source.startswith("materials_"):
            from src.config import MATERIAL_METHOD_REGISTRY

            method = source[len("materials_") :]
            if method not in MATERIAL_METHOD_REGISTRY:
                raise ValueError(f"Unknown material method source: {source!r}")
            return c["paths"]["materials_dir"] / method / "final"
        raise ValueError(f"Unknown base source: {source!r}")

    def available_sources(self, cfg: dict[str, Any] | None = None) -> list[str]:
        from src.config import MATERIAL_METHOD_REGISTRY

        c = cfg or self.cfg
        sources: list[str] = []
        for s in ("calibrated", "baseline"):
            if (self._source_dir(s, c) / "tx_manifest.parquet").exists():
                sources.append(s)
        for m in MATERIAL_METHOD_REGISTRY:
            s = f"materials_{m}"
            d = self._source_dir(s, c)
            if m in ("joint", "joint_control") and not (d / "trace_done.json").exists():
                continue
            if (d / "tx_manifest.parquet").exists() and (d.parent / "state.json").exists():
                sources.append(s)
        # A primary trace can finish before the other seeds. Only promote a
        # finalized winner after the full-network acceptance checks have passed.
        comparison = _read_json_safe(c["paths"]["materials_dir"] / "comparison.json") or {}
        winner = comparison.get("winner_method")
        preferred = f"materials_{winner}"
        if preferred in sources and any(
            row.get("method") == winner and row.get("acceptance", {}).get("accepted")
            for row in comparison.get("methods", [])
        ):
            sources.remove(preferred)
            sources.insert(0, preferred)
        return sources

    def _default_source_for_cfg(self, cfg: dict[str, Any]) -> str:
        avail = self.available_sources(cfg)
        if not avail:
            raise FileNotFoundError(
                f"No baseline or calibrated simulation found for run {cfg.get('run_name') or 'default'}."
            )
        return avail[0]

    def switch_base(self, source: str) -> None:
        if source not in self.available_sources():
            raise HTTPException(status_code=400, detail=f"Base source {source!r} is not available.")
        with self.lock:
            self.base_source = source
            self.engine = WhatIfEngine(
                self.cfg,
                base_dir=self._source_dir(source),
                retrace_in_subprocess=True,
                retrace_batch_size=32,
            )
            self.latest_result = None
            self.source_kpis_cache = {}

    def switch_run(self, run_name: str) -> None:
        clean = None if (not run_name or run_name.strip().lower() == "default") else sanitize_run_name(run_name)
        new_cfg = load_config(run_name=clean)
        avail = self.available_sources(new_cfg)
        if not avail:
            raise HTTPException(
                status_code=400,
                detail=f"Run {run_name!r} has no simulation outputs yet. Run Simulate first.",
            )
        new_src = avail[0]
        new_engine = WhatIfEngine(
            new_cfg,
            base_dir=self._source_dir(new_src, new_cfg),
            retrace_in_subprocess=True,
            retrace_batch_size=32,
        )
        with self.lock:
            self.cfg = new_cfg
            self.base_source = new_src
            self.engine = new_engine
            self.latest_result = None
            self.source_kpis_cache = {}
            self.geometry_cache = None
            self.measured_grids_cache = None
            self.source_kpis_cache = {}

    def get_measured_grids(self) -> dict[str, Any]:
        if self.measured_grids_cache is None:
            self.measured_grids_cache = _build_measured_grids(self.cfg, self.engine.outdoor_mask.shape)
        return self.measured_grids_cache

    def get_source_kpis(self, src_name: str) -> dict[str, Any]:
        if src_name == self.base_source:
            return self.engine.base_kpis
        if src_name in self.source_kpis_cache:
            return self.source_kpis_cache[src_name]
        src_dir = self._source_dir(src_name)
        if not (src_dir / "tx_manifest.parquet").exists():
            raise ValueError(f"{src_name!r} simulation is not available for this run yet.")
        pg_by_earfcn, manifest_df = load_simulation_cache(src_dir)
        kpis = compute_composite_kpis(
            pg_by_earfcn,
            manifest_df,
            self.engine.outdoor_mask,
            self.cfg["rf"],
        )
        self.source_kpis_cache[src_name] = kpis
        return kpis

    def _read_validation_tier1(self, src_name: str) -> dict[str, Any] | None:
        if src_name not in self.available_sources():
            return None
        val_path = self._source_dir(src_name) / "validation_metrics.json"
        if not val_path.exists():
            return None
        with val_path.open("r", encoding="utf-8") as f:
            vm = json.load(f)
        return vm.get("tier1_per_cell", {}).get("overall", {}).get("metrics")

    def _normalize_source(self, src: str) -> str:
        s = str(src or "").strip().lower()
        if s.startswith("materials_") and s in self.available_sources():
            return s
        if s not in ("measured", "simulated", "baseline", "calibrated", "whatif"):
            raise ValueError(
                f"Unsupported comparison/view source {src!r}; expected measured, simulated, baseline, calibrated, or whatif."
            )
        return s

    def _resolve_effective_source(self, norm_src: str) -> str:
        return self.base_source if norm_src == "simulated" else norm_src

    def get_metric_grid(
        self,
        source: str,
        metric: str,
        earfcn: str,
        allow_fallback: bool = True,
    ) -> tuple[np.ndarray, bool]:
        norm_src = self._normalize_source(source)
        field = "rsrp_dbm" if metric == "rsrp" else "sinr_db"
        res = self.latest_result
        has_whatif = res is not None

        if norm_src == "measured":
            mg = self.get_measured_grids()
            if earfcn == "all":
                return mg["composite"][field], has_whatif
            try:
                ch = int(earfcn)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid EARFCN: {earfcn}") from exc
            if ch not in mg["per_earfcn"]:
                raise HTTPException(status_code=404, detail=f"EARFCN {ch} not found")
            return mg["per_earfcn"][ch][field], has_whatif

        if norm_src in ("baseline", "calibrated") or norm_src.startswith("materials_"):
            try:
                kpis = self.get_source_kpis(norm_src)
            except ValueError:
                if not allow_fallback:
                    raise
                kpis = self.engine.base_kpis
        else:
            kpis = self.engine.base_kpis

        if earfcn == "all":
            if norm_src == "whatif":
                return (res["_grids"][f"wi_{metric}"] if res is not None else kpis["composite"][field]), has_whatif
            return kpis["composite"][field], has_whatif

        try:
            ch = int(earfcn)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid EARFCN: {earfcn}") from exc
        if ch not in kpis["per_earfcn"]:
            raise HTTPException(status_code=404, detail=f"EARFCN {ch} not found")

        if norm_src == "whatif" and res is not None:
            return res["_grids"]["per_earfcn"][ch][f"wi_{metric}"], has_whatif
        return kpis["per_earfcn"][ch][field], has_whatif

    def compute_comparison(self, source_a: str, source_b: str, metric: str, earfcn: str) -> dict[str, Any]:
        norm_a = self._normalize_source(source_a)
        norm_b = self._normalize_source(source_b)
        eff_a = self._resolve_effective_source(norm_a)
        eff_b = self._resolve_effective_source(norm_b)
        if eff_a == eff_b:
            raise ValueError("Source A and Source B must be different to compute a delta.")

        grid_a, has_wi = self.get_metric_grid(eff_a, metric, earfcn, allow_fallback=False)
        grid_b, _ = self.get_metric_grid(eff_b, metric, earfcn, allow_fallback=False)
        valid = self.engine.outdoor_mask & np.isfinite(grid_a) & np.isfinite(grid_b)
        n_valid = int(np.sum(valid))

        if n_valid == 0:
            stats = {
                "paired_pixels": 0,
                "mean_delta_db": None,
                "median_delta_db": None,
                "mae_db": None,
                "rmse_db": None,
                "std_delta_db": None,
                "p10_delta_db": None,
                "p90_delta_db": None,
                "correlation": None,
                "pct_within_3db": None,
                "pct_within_6db": None,
                "pct_within_10db": None,
                "mean_a": None,
                "mean_b": None,
                "median_a": None,
                "median_b": None,
            }
        else:
            va = grid_a[valid].astype(np.float64)
            vb = grid_b[valid].astype(np.float64)
            diff = va - vb
            abs_d = np.abs(diff)
            corr = float(np.corrcoef(va, vb)[0, 1]) if n_valid > 1 and np.std(va) > 0 and np.std(vb) > 0 else 0.0
            stats = {
                "paired_pixels": n_valid,
                "mean_delta_db": float(np.mean(diff)),
                "median_delta_db": float(np.median(diff)),
                "mae_db": float(np.mean(abs_d)),
                "rmse_db": float(np.sqrt(np.mean(diff**2))),
                "std_delta_db": float(np.std(diff)),
                "p10_delta_db": float(np.percentile(diff, 10)),
                "p90_delta_db": float(np.percentile(diff, 90)),
                "correlation": corr,
                "pct_within_3db": float(100.0 * np.mean(abs_d <= 3.0)),
                "pct_within_6db": float(100.0 * np.mean(abs_d <= 6.0)),
                "pct_within_10db": float(100.0 * np.mean(abs_d <= 10.0)),
                "mean_a": float(np.mean(va)),
                "mean_b": float(np.mean(vb)),
                "median_a": float(np.median(va)),
                "median_b": float(np.median(vb)),
            }

        return _sanitize_json(
            {
                "source_a": eff_a,
                "source_b": eff_b,
                "metric": metric,
                "earfcn": earfcn,
                "has_whatif": has_wi,
                "validation_a": self._read_validation_tier1(eff_a),
                "validation_b": self._read_validation_tier1(eff_b),
                **stats,
            }
        )

    def _serialize_cells(self) -> list[dict[str, Any]]:
        base_df = self.engine.base_manifest
        mod_df = self.latest_result["mod_manifest"] if self.latest_result else base_df
        mod_cids = set(self.latest_result["edit_report"]["modified_cell_ids"]) if self.latest_result else set()

        records: list[dict[str, Any]] = []
        for i in range(len(mod_df)):
            b = base_df.iloc[i]
            m = mod_df.iloc[i]
            cid = int(m["cell_id"])
            records.append(
                {
                    "cell_id": cid,
                    "enb_id": int(m["enb_id"]),
                    "sector_id": int(m["sector_id"]),
                    "earfcn": int(m["earfcn"]),
                    "band_name": str(m["band_name"]),
                    "freq_mhz": float(m["freq_hz"]) / 1e6,
                    "local_x": float(m["local_x"]),
                    "local_y": float(m["local_y"]),
                    "in_2km": bool(m["in_2km"]),
                    "terrain_z": float(m["terrain_z"]),
                    "height_m": float(m["height_m"]),
                    "tx_z_m": float(m["tx_z_m"]),
                    "azimuth_deg": float(m["azimuth_deg"]),
                    "electrical_tilt_deg": float(m["electrical_tilt_deg"]),
                    "mechanical_tilt_deg": float(m["mechanical_tilt_deg"]),
                    "total_tilt_deg": float(m["total_tilt_deg"]),
                    "rs_power_dbm": float(m["rs_power_dbm"]),
                    "enabled": bool(m["enabled"]),
                    "base_azimuth_deg": float(b["azimuth_deg"]),
                    "base_height_m": float(b["height_m"]),
                    "base_electrical_tilt_deg": float(b["electrical_tilt_deg"]),
                    "base_mechanical_tilt_deg": float(b["mechanical_tilt_deg"]),
                    "base_rs_power_dbm": float(b["rs_power_dbm"]),
                    "modified": cid in mod_cids,
                }
            )
        return records

    def build_state_payload(self) -> dict[str, Any]:
        base_df = self.engine.base_manifest
        towers_df = self.engine.towers_gdf
        towers_payload = [
            {
                "enb_id": int(r["enb_id"]),
                "local_x": float(r["local_x"]),
                "local_y": float(r["local_y"]),
                "in_2km": bool(r["in_2km"]),
                "terrain_z": float(r["terrain_z"]),
                "height_max_m": float(r["height_max_m"]),
                "n_sectors": int(r["n_sectors"]),
                "n_cells": int(r["n_cells"]),
            }
            for _, r in towers_df.sort_values("enb_id").iterrows()
        ]

        earfcns_payload = []
        for ch in sorted(int(e) for e in base_df["earfcn"].unique()):
            b_name, b_lbl, f_hz = earfcn_to_band_info(ch)
            earfcns_payload.append(
                {
                    "earfcn": ch,
                    "band_name": b_name,
                    "band_label": b_lbl,
                    "freq_mhz": float(f_hz / 1e6),
                    "cell_count": int((base_df["earfcn"] == ch).sum()),
                }
            )

        val_summary = None
        val_path = self.engine.base_dir / "validation_metrics.json"
        if val_path.exists():
            with val_path.open("r", encoding="utf-8") as f:
                vm = json.load(f)
            base_vm = _read_json_safe(self._source_dir("baseline") / "validation_metrics.json")
            cal_vm = _read_json_safe(self._source_dir("calibrated") / "validation_metrics.json")
            comparison = _read_json_safe(self.cfg["paths"]["materials_dir"] / "comparison.json") or {}
            joint = next((m for m in comparison.get("methods", []) if m.get("method") == "joint"), {})
            val_summary = {
                "joint_paired": joint.get("paired", []),
                "joint_accepted": joint.get("acceptance", {}).get("accepted"),
                "tier1": vm["tier1_per_cell"]["overall"]["metrics"],
                "tier2_scanner_known": vm["tier2_best_server"]["scanner_known_cells"]["metrics"],
                "baseline_tier1": (base_vm or {}).get("tier1_per_cell", {}).get("overall", {}).get("metrics"),
                "calibrated_tier1": (cal_vm or {}).get("tier1_per_cell", {}).get("overall", {}).get("metrics"),
            }

        per_earfcn_base = {
            str(ch): v["stats"] for ch, v in self.engine.base_kpis["per_earfcn"].items()
        }

        dom = self.cfg["domain"]
        tr_inv = pyproj.Transformer.from_crs(self.cfg["project"]["crs"], "EPSG:4326", always_xy=True)
        dom_lon, dom_lat = tr_inv.transform(float(dom["center_x"]), float(dom["center_y"]))
        domain_payload = {
            "center_x": float(dom["center_x"]),
            "center_y": float(dom["center_y"]),
            "center_lat": round(float(dom_lat), 6),
            "center_lon": round(float(dom_lon), 6),
            "eval_km": round(2.0 * float(dom["eval_half_m"]) / 1000.0, 3),
            "sim_km": round(2.0 * float(dom["sim_half_m"]) / 1000.0, 3),
            "cell_size_m": float(dom["cell_size_m"]),
        }

        res = self.latest_result
        return _sanitize_json(
            {
                "project": self.cfg["project"],
                "run_name": self.cfg.get("run_name") or "default",
                "available_runs": list_saved_runs(),
                "domain": domain_payload,
                "base_source": self.base_source,
                "available_sources": self.available_sources(),
                "calibration_bounds": self.cfg["calibration_bounds"],
                "earfcns": earfcns_payload,
                "towers": towers_payload,
                "cells": self._serialize_cells(),
                "baseline_stats": self.engine.base_kpis["composite"]["stats"],
                "whatif_stats": res["whatif_stats"] if res else None,
                "delta_stats": res["delta_stats"] if res else None,
                "per_earfcn_stats": per_earfcn_base,
                "per_earfcn_deltas": res["per_earfcn_deltas"] if res else None,
                "neighbor_impact": res["neighbor_impact"] if res else [],
                "execution": res["execution"] if res else None,
                "edit_report": res["edit_report"] if res else None,
                "scenario": res["scenario"] if res else None,
                "validation_summary": val_summary,
            }
        )

    def _launch_stages_job(
        self,
        run_label: str,
        snap_path: str,
        env_run_name: str,
        stages: list[tuple[str, tuple[str, ...]]],
        phase2: Phase2Request | None = None,
    ) -> dict[str, Any]:
        with self.job_lock:
            if self.area_job["status"] == "running":
                raise HTTPException(status_code=409, detail="A pipeline or area simulation job is already running.")
            self.job_cancelled = False
            pause_file = ROOT_DIR / "outputs" / "phase2" / f".pause-{uuid.uuid4().hex}" if phase2 else None
            self.pause_file = pause_file
            self.area_job = {
                "phase2": phase2.model_dump() if phase2 else None,
                "status": "running",
                "run_name": run_label,
                "current_stage": stages[0][0],
                "stage_index": 1,
                "stage_total": len(stages),
                "stages_completed": [],
                "log_tail": [f"Configured {run_label}: {snap_path}"],
                "error": None,
            }

        def _worker() -> None:
            logs: collections.deque[str] = collections.deque(maxlen=100)
            logs.append(f"Configured {run_label}: {snap_path}")

            try:
                for idx, (stage_name, cmd_args) in enumerate(stages, start=1):
                    with self.job_lock:
                        if self.job_cancelled:
                            raise RuntimeError("Job cancelled by user.")
                        self.area_job["current_stage"] = stage_name
                        self.area_job["stage_index"] = idx
                        self.area_job["log_tail"] = list(logs)

                    child_env = os.environ.copy()
                    if pause_file:
                        child_env["VDT_PHASE2_PAUSE"] = str(pause_file)
                    child_env["PYTHONIOENCODING"] = "utf-8"
                    child_env["PYTHONUNBUFFERED"] = "1"
                    if stage_name == "test":
                        child_env["VDT_RUN_NAME"] = ""
                        child_env["VDT_CONFIG"] = ""
                    else:
                        child_env["VDT_RUN_NAME"] = env_run_name
                        child_env["VDT_CONFIG"] = snap_path

                    full_args = (
                        [sys.executable, *cmd_args]
                        if cmd_args[0].startswith("-")
                        else [sys.executable, str(ROOT_DIR / cmd_args[0]), *cmd_args[1:]]
                    )

                    def _run_stage_once(args: list[str], env_map: dict[str, str]) -> tuple[int, bool]:
                        proc = subprocess.Popen(
                            args,
                            cwd=str(ROOT_DIR),
                            env=env_map,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            start_new_session=(sys.platform != "win32"),
                        )
                        with self.job_lock:
                            self.job_proc = proc
                            if self.job_cancelled:
                                _kill_process_tree(proc.pid)
                                if sys.platform != "win32":
                                    proc.kill()

                        assert proc.stdout is not None
                        for line in proc.stdout:
                            stripped = line.rstrip()
                            if stripped:
                                logs.append(stripped)
                                with self.job_lock:
                                    self.area_job["log_tail"] = list(logs)

                        rc_val = proc.wait()
                        with self.job_lock:
                            self.job_proc = None
                            was_cancelled = self.job_cancelled
                        return rc_val, was_cancelled

                    rc, cancelled = _run_stage_once(full_args, child_env)
                    if (
                        not cancelled
                        and stage_name in ("simulate", "calibrate")
                        and rc in _DRJIT_ABORT_CODES
                    ):
                        warn_msg = (
                            f"[Warn] GPU stage '{stage_name}' exited with {rc} "
                            "(CUDA/Dr.Jit memory abort); retrying once with conservative batch_size=32..."
                        )
                        logs.append(warn_msg)
                        with self.job_lock:
                            self.area_job["log_tail"] = list(logs)
                        retry_env = dict(child_env)
                        retry_env["VDT_BATCH_SIZE"] = "32"
                        retry_args = (
                            [*full_args, "--batch-size", "32"]
                            if stage_name == "simulate"
                            else list(full_args)
                        )
                        rc, cancelled = _run_stage_once(retry_args, retry_env)

                    if cancelled:
                        raise RuntimeError("Job cancelled by user.")
                    if phase2 and rc in (75, 76):
                        with self.job_lock:
                            self.area_job.update(status="paused", error="Time budget reached." if rc == 75 else None)
                        return
                    if rc != 0:
                        raise RuntimeError(f"Stage '{stage_name}' failed with exit code {rc}.")

                    with self.job_lock:
                        self.area_job["stages_completed"] = [*self.area_job["stages_completed"], stage_name]

                with self.job_lock:
                    self.area_job["status"] = "done"
                    self.area_job["current_stage"] = None
                    self.area_job["log_tail"] = list(logs)
            except Exception as exc:
                with self.job_lock:
                    self.job_proc = None
                    if self.job_cancelled:
                        self.area_job["status"] = "cancelled"
                        self.area_job["error"] = "Cancelled by user."
                    else:
                        self.area_job["status"] = "error"
                        self.area_job["error"] = str(exc)
                    self.area_job["log_tail"] = list(logs)

            finally:
                if pause_file:
                    pause_file.unlink(missing_ok=True)
                with self.job_lock:
                    if self.pause_file == pause_file:
                        self.pause_file = None

        t = threading.Thread(target=_worker, name="pipeline-job-runner", daemon=True)
        t.start()
        with self.job_lock:
            return dict(self.area_job)

    def start_area_job(self, req: RunAreaRequest) -> dict[str, Any]:
        clean_run = sanitize_run_name(req.run_name)
        setup_res = configure_named_run(
            run_name=clean_run,
            center_x=float(req.center_x),
            center_y=float(req.center_y),
            eval_km=float(req.eval_km),
            guard_km=float(req.guard_km) if req.guard_km is not None else None,
            cell_size_m=float(req.cell_size_m),
        )
        snap_path = setup_res["snapshot_path"]
        stage_names = ["prepare", "build_scene", "simulate", "validate"]
        if req.run_calibrate:
            stage_names.append("calibrate")
        stages = [(s, _PIPELINE_STAGE_MAP[s]) for s in stage_names]
        return self._launch_stages_job(clean_run, snap_path, clean_run, stages)

    def _resolve_config_input(
        self,
        raw_yaml: str | None = None,
        config_dict: dict[str, Any] | None = None,
        config_name: str | None = None,
    ) -> dict[str, Any]:
        if raw_yaml is not None and raw_yaml.strip():
            parsed = yaml.safe_load(raw_yaml)
            if not isinstance(parsed, dict):
                raise ValueError("YAML must deserialize to a mapping object.")
            return _clean_config_dict(parsed)
        if config_dict is not None:
            return _clean_config_dict(config_dict)
        if config_name:
            fname = _sanitize_config_filename(config_name)
            fpath = DEFAULT_CONFIG_PATH.parent / fname
            if not fpath.exists():
                raise ValueError(f"Config file not found: config/{fname}")
            with fpath.open("r", encoding="utf-8") as f:
                return _clean_config_dict(yaml.safe_load(f))
        return _clean_config_dict(self.cfg)

    def start_pipeline_job(self, req: RunPipelineRequest) -> dict[str, Any]:
        if not req.stages:
            raise ValueError("Select at least one pipeline stage to run.")
        invalid_stages = [s for s in req.stages if s not in _PIPELINE_STAGE_MAP]
        if invalid_stages:
            raise ValueError(f"Unknown pipeline stage(s): {', '.join(invalid_stages)}")

        cfg_data = self._resolve_config_input(req.raw_yaml, req.config, req.config_name)
        dom = cfg_data["domain"]
        if "prepare" in req.stages or "build_scene" in req.stages:
            bkm_tif = self.cfg["paths"]["raw_bkm_tif"]
            glm_tif = self.cfg["paths"]["raw_glm_tif"]
            if bkm_tif.exists() and glm_tif.exists():
                sh = float(dom["sim_half_m"])
                cx, cy = float(dom["center_x"]), float(dom["center_y"])
                validate_domain_in_tif_bounds(inspect_geotiff_meta(bkm_tif), cx, cy, sh, "BKM GeoTIFF")
                validate_domain_in_tif_bounds(inspect_geotiff_meta(glm_tif), cx, cy, sh, "GLM GeoTIFF")

        raw_run = str(req.run_name or "").strip()
        if not raw_run or raw_run.lower() == "default":
            run_label = "default"
            env_run_name = ""
            snap_target = self.cfg["paths"]["runs_dir"].parent / "config_snapshot.yaml"
        else:
            run_label = sanitize_run_name(raw_run)
            env_run_name = run_label
            snap_target = self.cfg["paths"]["runs_dir"] / run_label / "config_snapshot.yaml"

        save_config_snapshot(cfg_data, snap_target)
        stages = [(s, _PIPELINE_STAGE_MAP[s]) for s in req.stages]
        return self._launch_stages_job(run_label, str(snap_target), env_run_name, stages)

    def cancel_job(self) -> dict[str, Any]:
        with self.job_lock:
            self.job_cancelled = True
            proc = self.job_proc
            if proc is not None and proc.poll() is None:
                _kill_process_tree(proc.pid)
                if sys.platform != "win32":
                    proc.kill()
            if self.area_job["status"] == "running":
                self.area_job["error"] = "Stopping job..."
            return dict(self.area_job)


def create_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = cfg or load_config()
    state = AppState(cfg)
    config_dir = DEFAULT_CONFIG_PATH.parent

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            with state.job_lock:
                if state.job_proc is not None and state.job_proc.poll() is None:
                    _kill_process_tree(state.job_proc.pid)
                    if sys.platform != "win32":
                        state.job_proc.kill()
            state.gpu_executor.shutdown(wait=False)

    app = FastAPI(title="Vienna Operator A Digital Network Twin GUI", lifespan=lifespan)

    @app.middleware("http")
    async def add_no_cache_headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static"):
            response.headers["Cache-Control"] = "no-store"
        return response

    async def _run_on_gpu_thread(fn: Any, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(state.gpu_executor, fn, *args)

    web_dir = cfg["paths"]["web_dir"]
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        index_path = web_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found")
        return FileResponse(str(index_path), headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            with state.lock:
                return state.build_state_payload()

        return await _run_on_gpu_thread(_work)

    @app.get("/api/runs")
    def get_runs() -> dict[str, Any]:
        with state.lock:
            cur = state.cfg.get("run_name") or "default"
        return _sanitize_json({"current_run": cur, "runs": list_saved_runs()})

    @app.post("/api/switch_run")
    async def post_switch_run(req: SwitchRunRequest) -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            try:
                state.switch_run(req.run_name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            with state.lock:
                return state.build_state_payload()

        return await _run_on_gpu_thread(_work)

    @app.delete("/api/runs/{run_name}")
    def delete_run(run_name: str) -> dict[str, Any]:
        try:
            clean = sanitize_run_name(run_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with state.lock:
            cur = state.cfg.get("run_name") or "default"
        if clean == cur:
            raise HTTPException(status_code=400, detail=f"Cannot delete currently active run {clean!r}. Switch runs first.")
        target = state.cfg["paths"]["runs_dir"] / clean
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Run {clean!r} not found.")
        shutil.rmtree(target)
        return _sanitize_json({"deleted": clean, "runs": list_saved_runs()})

    @app.get("/api/configs")
    def get_configs() -> dict[str, Any]:
        config_files = sorted(p.name for p in config_dir.glob("*.yaml")) + sorted(p.name for p in config_dir.glob("*.yml"))
        with state.lock:
            active_clean = _clean_config_dict(state.cfg)
            active_run = state.cfg.get("run_name") or "default"
        raw_yaml = yaml.safe_dump(active_clean, sort_keys=False, default_flow_style=False)
        return _sanitize_json(
            {
                "config_files": sorted(set(config_files)),
                "active_run": active_run,
                "active_config": active_clean,
                "active_yaml": raw_yaml,
                "runs": list_saved_runs(),
            }
        )

    @app.get("/api/config")
    def get_single_config(
        filename: str | None = Query(None),
        run_name: str | None = Query(None),
    ) -> dict[str, Any]:
        if run_name is not None:
            if run_name.strip().lower() == "default":
                target = DEFAULT_CONFIG_PATH
                label = "default (default.yaml)"
            else:
                clean = sanitize_run_name(run_name)
                snap = state.cfg["paths"]["runs_dir"] / clean / "config_snapshot.yaml"
                target = snap if snap.exists() else DEFAULT_CONFIG_PATH
                label = f"run:{clean}"
        elif filename is not None:
            fname = _sanitize_config_filename(filename)
            target = config_dir / fname
            label = fname
        else:
            target = DEFAULT_CONFIG_PATH
            label = "default.yaml"

        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Config {label!r} not found.")
        raw_text = target.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
        return _sanitize_json({"name": label, "config": _clean_config_dict(parsed), "raw_yaml": raw_text})

    @app.post("/api/save_config")
    def post_save_config(req: SaveConfigRequest) -> dict[str, Any]:
        try:
            fname = _sanitize_config_filename(req.filename)
            cfg_data = state._resolve_config_input(req.raw_yaml, req.config)
            target = config_dir / fname
            save_config_snapshot(cfg_data, target)
            config_files = sorted(set([*(p.name for p in config_dir.glob("*.yaml")), *(p.name for p in config_dir.glob("*.yml"))]))
            raw_yaml = yaml.safe_dump(cfg_data, sort_keys=False, default_flow_style=False)
            return _sanitize_json({"saved": fname, "config_files": config_files, "config": cfg_data, "raw_yaml": raw_yaml})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/materials/sources")
    def get_material_sources() -> dict[str, Any]:
        return _sanitize_json(
            {
                "run_name": state.cfg.get("run_name") or "default",
                "available_sources": state.available_sources(),
                "active_source": state.base_source,
            }
        )

    @app.get("/api/materials/comparison")
    def get_material_comparison() -> dict[str, Any]:
        comp_path = state.cfg["paths"]["materials_dir"] / "comparison.json"
        if not comp_path.exists():
            return _sanitize_json({"available": False, "run_name": state.cfg.get("run_name") or "default"})
        data = json.loads(comp_path.read_text(encoding="utf-8"))
        data["available"] = True
        return _sanitize_json(data)

    app.include_router(report_routes)

    @app.post("/api/phase2")
    def post_phase2(req: Phase2Request) -> dict[str, Any]:
        try:
            name, snapshot, cmd = req.command()
            return _sanitize_json(
                state._launch_stages_job(
                    name,
                    str(snapshot),
                    name,
                    [("Experiment / " + req.stage, cmd)],
                    phase2=req,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/phase2/pause")
    def pause_phase2() -> dict[str, Any]:
        with state.job_lock:
            job = state.area_job
            p2 = job.get("phase2")
            if (
                job["status"] != "running"
                or state.job_cancelled
                or not state.pause_file
                or not p2
                or p2["stage"] in ("validation", "calibration")
                or p2["gradient"]
            ):
                raise HTTPException(409, "No active solver sweep to pause.")
            state.pause_file.parent.mkdir(parents=True, exist_ok=True)
            state.pause_file.touch()
            job["error"] = "Pausing at the next profile boundary..."
            return _sanitize_json(dict(job))

    @app.post("/api/run_pipeline")
    def post_run_pipeline(req: RunPipelineRequest) -> dict[str, Any]:
        try:
            return _sanitize_json(state.start_pipeline_job(req))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/cancel_job")
    def post_cancel_job() -> dict[str, Any]:
        return _sanitize_json(state.cancel_job())

    @app.get("/api/vienna_overview")
    def get_vienna_overview() -> dict[str, Any]:
        with state.lock:
            if state.vienna_overview_cache is None:
                state.vienna_overview_cache = build_vienna_overview(state.cfg)
            return _sanitize_json(state.vienna_overview_cache)

    @app.post("/api/run_area")
    def post_run_area(req: RunAreaRequest) -> dict[str, Any]:
        try:
            return _sanitize_json(state.start_area_job(req))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/area_job_status")
    def get_area_job_status() -> dict[str, Any]:
        with state.job_lock:
            return _sanitize_json(dict(state.area_job))

    @app.get("/api/results")
    def get_results(run_name: str | None = Query(None)) -> dict[str, Any]:
        with state.lock:
            active_run = state.cfg.get("run_name") or "default"
        saved = list_saved_runs()
        target_name = run_name.strip() if (run_name is not None and run_name.strip()) else active_run
        target_info = next((r for r in saved if r["run_name"] == target_name), None)
        if target_info is None:
            raise HTTPException(status_code=404, detail=f"Run {target_name!r} not found.")
        leaderboard = [_collect_run_metrics_entry(r, include_detail=False) for r in saved]
        selected_detail = _collect_run_metrics_entry(target_info, include_detail=True)
        return _sanitize_json(
            {
                "active_run": active_run,
                "runs": leaderboard,
                "selected_run": selected_detail,
            }
        )

    @app.get("/api/results/plot")
    def get_results_plot(
        run_name: str = Query("default"),
        source: str = Query("calibrated", pattern="^(baseline|calibrated)$"),
        filename: str = Query(...),
    ) -> FileResponse:
        clean_fn = str(filename or "").strip()
        if ".." in clean_fn or "/" in clean_fn or "\\" in clean_fn or not _PLOT_NAME_RE.match(clean_fn):
            raise HTTPException(status_code=400, detail=f"Invalid plot filename {filename!r}.")
        if run_name.strip().lower() == "default":
            base_out = ROOT_DIR / "outputs"
        else:
            try:
                clean_run = sanitize_run_name(run_name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            base_out = ROOT_DIR / "outputs" / "runs" / clean_run
        target = base_out / source / clean_fn
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Plot {clean_fn!r} not found for run {run_name!r} ({source}).")
        return FileResponse(str(target), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/geometry")
    def get_geometry() -> dict[str, Any]:
        with state.lock:
            if state.geometry_cache is None:
                state.geometry_cache = build_web_geometry(state.cfg)
            return state.geometry_cache

    @app.get("/api/compare")
    async def get_compare(
        source_a: str = Query("calibrated", pattern="^(measured|simulated|baseline|calibrated|whatif|materials_[a-z_]+)$"),
        source_b: str = Query("baseline", pattern="^(measured|simulated|baseline|calibrated|whatif|materials_[a-z_]+)$"),
        metric: str = Query("rsrp", pattern="^(rsrp|sinr)$"),
        earfcn: str = Query("all"),
    ) -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            with state.lock:
                try:
                    return state.compute_comparison(source_a, source_b, metric, earfcn)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await _run_on_gpu_thread(_work)

    @app.get("/api/heatmap")
    async def get_heatmap(
        metric: str = Query("rsrp", pattern="^(rsrp|sinr)$"),
        view: str = Query("baseline", pattern="^(baseline|calibrated|simulated|whatif|measured|delta)$"),
        earfcn: str = Query("all"),
        source_a: str = Query("calibrated", pattern="^(measured|simulated|baseline|calibrated|whatif|materials_[a-z_]+)$"),
        source_b: str = Query("baseline", pattern="^(measured|simulated|baseline|calibrated|whatif|materials_[a-z_]+)$"),
        cmap: str | None = Query(None),
        vmin: float | None = Query(None),
        vmax: float | None = Query(None),
        nan_color: str | None = Query(None),
    ) -> Response:
        clean_cmap = None if (cmap is None or not cmap.strip() or cmap.strip().lower() == "auto") else cmap.strip()
        if clean_cmap is not None and clean_cmap not in ALLOWED_CMAPS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported colormap {clean_cmap!r}. Allowed: {sorted(ALLOWED_CMAPS)}",
            )
        try:
            nan_rgb = _parse_hex_rgb(nan_color)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _work() -> bytes:
            with state.lock:
                try:
                    if view == "delta":
                        norm_a = state._normalize_source(source_a)
                        norm_b = state._normalize_source(source_b)
                        eff_a = state._resolve_effective_source(norm_a)
                        eff_b = state._resolve_effective_source(norm_b)
                        if eff_a == eff_b:
                            raise HTTPException(status_code=400, detail="Source A and Source B must differ for Delta view.")
                        ga, _ = state.get_metric_grid(eff_a, metric, earfcn, allow_fallback=False)
                        gb, _ = state.get_metric_grid(eff_b, metric, earfcn, allow_fallback=False)
                        grid = ga - gb
                        has_meas = "measured" in (eff_a, eff_b)
                        eff_vmin = (-20.0 if has_meas else -8.0) if vmin is None else float(vmin)
                        eff_vmax = (20.0 if has_meas else 8.0) if vmax is None else float(vmax)
                        eff_cmap = clean_cmap or ("RdBu_r" if has_meas else "RdYlGn")
                        return render_heatmap_png(
                            grid,
                            state.engine.outdoor_mask,
                            metric,
                            "delta",
                            vmin=eff_vmin,
                            vmax=eff_vmax,
                            cmap_name=eff_cmap,
                            nan_rgb=nan_rgb,
                            dilate_sparse=has_meas,
                        )

                    grid, _ = state.get_metric_grid(view, metric, earfcn, allow_fallback=True)
                    return render_heatmap_png(
                        grid,
                        state.engine.outdoor_mask,
                        metric,
                        view,
                        vmin=vmin,
                        vmax=vmax,
                        cmap_name=clean_cmap,
                        nan_rgb=nan_rgb,
                        dilate_sparse=(view == "measured"),
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

        png_bytes = await _run_on_gpu_thread(_work)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/switch_base")
    async def post_switch_base(req: SwitchBaseRequest) -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            state.switch_base(req.source)
            with state.lock:
                return state.build_state_payload()

        return await _run_on_gpu_thread(_work)

    @app.post("/api/whatif")
    async def post_whatif(req: ScenarioRequest) -> dict[str, Any]:
        scenario_dict = {
            "name": req.name,
            "enforce_mentor_bounds": req.enforce_mentor_bounds,
            "edits": [e.model_dump(exclude_none=True) for e in req.edits],
        }

        def _work() -> dict[str, Any]:
            with state.lock:
                try:
                    state.latest_result = state.engine.evaluate(scenario_dict)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except Exception as exc:
                    traceback.print_exc()
                    raise HTTPException(status_code=500, detail=str(exc)) from exc
                return state.build_state_payload()

        return await _run_on_gpu_thread(_work)

    @app.post("/api/reset")
    async def post_reset() -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            with state.lock:
                state.latest_result = None
                return state.build_state_payload()

        return await _run_on_gpu_thread(_work)

    @app.post("/api/export")
    async def post_export(req: ExportRequest) -> dict[str, Any]:
        def _work() -> dict[str, Any]:
            with state.lock:
                res = state.latest_result
                if res is None:
                    res = state.engine.evaluate({"name": req.name or "baseline_snapshot", "edits": []})
                elif req.name:
                    res = dict(res)
                    res["scenario"] = dict(res["scenario"])
                    res["scenario"]["name"] = req.name
                out_dir = state.engine.export_scenario(res)
                files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
            return {"export_dir": str(out_dir), "files": files}

        return await _run_on_gpu_thread(_work)

    return app


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the interactive 3D & What-If GUI server.")
    parser.add_argument("--host", type=str, default=None, help="Bind host (defaults to config gui.host).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (defaults to config gui.port).")
    parser.add_argument("--run-name", type=str, default=None, help="Named run identifier to load.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config override.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    active_cfg = load_config(config_path=args.config, run_name=args.run_name)
    gui_cfg = active_cfg["gui"]
    host = args.host or str(gui_cfg["host"])
    port = int(args.port or gui_cfg["port"])
    run_lbl = active_cfg.get("run_name") or "default"
    print(f"Starting Vienna Operator A Digital Twin GUI (run={run_lbl}) at http://{host}:{port}")
    uvicorn.run(create_app(active_cfg), host=host, port=port, log_level="info")
else:
    app = create_app()
