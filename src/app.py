"""FastAPI backend for the interactive 3D WebGL & multi-band What-If GUI."""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import concurrent.futures
import io
import json
import os
import subprocess
import sys
import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyproj
import trimesh
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.area_crop import build_vienna_overview, load_active_rasters
from src.config import ROOT_DIR, list_saved_runs, load_config, sanitize_run_name
from src.prepare_data import sample_raster_local
from src.rf_model import earfcn_to_band_info
from src.run_setup import configure_named_run
from src.whatif import WhatIfEngine, _kill_process_tree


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
) -> bytes:
    """Render an origin='lower' metric grid into a top-down RGBA PNG."""
    if view == "delta":
        cmap_name, vmin, vmax = "RdYlGn", -8.0, 8.0
    elif metric == "sinr":
        cmap_name, vmin, vmax = "coolwarm", -5.0, 25.0
    else:
        cmap_name, vmin, vmax = "turbo", -115.0, -55.0

    # Flip vertically so row 0 of the PNG corresponds to North (+y) for Three.js PlaneGeometry UVs
    g_top = np.asarray(grid, dtype=np.float32)[::-1, :]
    out_top = np.asarray(outdoor_mask, dtype=bool)[::-1, :]

    valid = np.isfinite(g_top)
    norm = np.clip((np.where(valid, g_top, vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = (cmap(norm) * 255.0).astype(np.uint8)

    rgba[~valid] = [26, 29, 36, 220]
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


class ExportRequest(BaseModel):
    name: str | None = None


class AppState:
    """Thread-safe container holding active WhatIfEngine, cached geometry, and background area jobs."""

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

        self.job_lock = threading.Lock()
        self.job_proc: subprocess.Popen[str] | None = None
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
        raise ValueError(f"Unknown base source: {source!r}")

    def available_sources(self, cfg: dict[str, Any] | None = None) -> list[str]:
        c = cfg or self.cfg
        sources: list[str] = []
        for s in ("calibrated", "baseline"):
            if (self._source_dir(s, c) / "tx_manifest.parquet").exists():
                sources.append(s)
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
            self.geometry_cache = None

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
            val_summary = {
                "tier1": vm["tier1_per_cell"]["overall"]["metrics"],
                "tier2_scanner_known": vm["tier2_best_server"]["scanner_known_cells"]["metrics"],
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

        stages = [
            ("prepare", "src/prepare_data.py"),
            ("build_scene", "src/build_scene.py"),
            ("simulate", "src/simulator.py"),
            ("validate", "src/validate.py"),
        ]
        if req.run_calibrate:
            stages.append(("calibrate", "src/calibrate.py"))

        with self.job_lock:
            if self.area_job["status"] == "running":
                raise HTTPException(status_code=409, detail="An area simulation job is already running.")
            self.area_job = {
                "status": "running",
                "run_name": clean_run,
                "current_stage": stages[0][0],
                "stage_index": 1,
                "stage_total": len(stages),
                "stages_completed": [],
                "log_tail": [f"Configured {clean_run}: {snap_path}"],
                "error": None,
            }

        def _worker() -> None:
            logs: collections.deque[str] = collections.deque(maxlen=80)
            logs.append(f"Configured {clean_run}: {snap_path}")
            child_env = os.environ.copy()
            child_env["PYTHONIOENCODING"] = "utf-8"
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env["VDT_RUN_NAME"] = clean_run
            child_env["VDT_CONFIG"] = snap_path

            try:
                for idx, (stage_name, rel_script) in enumerate(stages, start=1):
                    with self.job_lock:
                        self.area_job["current_stage"] = stage_name
                        self.area_job["stage_index"] = idx
                        self.area_job["log_tail"] = list(logs)

                    script = ROOT_DIR / rel_script
                    proc = subprocess.Popen(
                        [sys.executable, str(script)],
                        cwd=str(ROOT_DIR),
                        env=child_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    with self.job_lock:
                        self.job_proc = proc

                    assert proc.stdout is not None
                    for line in proc.stdout:
                        stripped = line.rstrip()
                        if stripped:
                            logs.append(stripped)
                            with self.job_lock:
                                self.area_job["log_tail"] = list(logs)

                    rc = proc.wait()
                    with self.job_lock:
                        self.job_proc = None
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
                    self.area_job["status"] = "error"
                    self.area_job["error"] = str(exc)
                    self.area_job["log_tail"] = list(logs)

        t = threading.Thread(target=_worker, name="area-job-runner", daemon=True)
        t.start()
        with self.job_lock:
            return dict(self.area_job)


def create_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = cfg or load_config()
    state = AppState(cfg)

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

    @app.get("/api/geometry")
    def get_geometry() -> dict[str, Any]:
        with state.lock:
            if state.geometry_cache is None:
                state.geometry_cache = build_web_geometry(state.cfg)
            return state.geometry_cache

    @app.get("/api/heatmap")
    async def get_heatmap(
        metric: str = Query("rsrp", pattern="^(rsrp|sinr)$"),
        view: str = Query("baseline", pattern="^(baseline|whatif|delta)$"),
        earfcn: str = Query("all"),
    ) -> Response:
        def _work() -> bytes:
            with state.lock:
                res = state.latest_result
                if earfcn == "all":
                    base_grid = state.engine.base_kpis["composite"][f"{metric}_dbm" if metric == "rsrp" else "sinr_db"]
                    if res is not None:
                        wi_grid = res["_grids"][f"wi_{metric}"]
                        delta_grid = res["_grids"][f"delta_{metric}"]
                    else:
                        wi_grid = base_grid
                        delta_grid = np.where(np.isfinite(base_grid), np.float32(0.0), np.nan)
                else:
                    try:
                        ch = int(earfcn)
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid EARFCN: {earfcn}") from exc
                    if ch not in state.engine.base_kpis["per_earfcn"]:
                        raise HTTPException(status_code=404, detail=f"EARFCN {ch} not found")
                    b_e = state.engine.base_kpis["per_earfcn"][ch]
                    base_grid = b_e["rsrp_dbm" if metric == "rsrp" else "sinr_db"]
                    if res is not None:
                        g_e = res["_grids"]["per_earfcn"][ch]
                        wi_grid = g_e[f"wi_{metric}"]
                        delta_grid = g_e[f"delta_{metric}"]
                    else:
                        wi_grid = base_grid
                        delta_grid = np.where(np.isfinite(base_grid), np.float32(0.0), np.nan)

                if view == "baseline":
                    grid = base_grid
                elif view == "whatif":
                    grid = wi_grid
                else:
                    grid = delta_grid

                return render_heatmap_png(grid, state.engine.outdoor_mask, metric, view)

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
                    traceback.print_exc()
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
