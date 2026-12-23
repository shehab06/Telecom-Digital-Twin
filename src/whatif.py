"""Dynamic multi-band What-If scenario engine with instant power and selective GPU re-trace."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT_DIR, load_config
from src.kpi_engine import compute_composite_kpis, load_simulation_cache
from src.plots import draw_sectors

if TYPE_CHECKING:
    from src.simulator import SimulationContext


def _as_int_set(val: Any) -> set[int]:
    if isinstance(val, (list, tuple, set)):
        return {int(v) for v in val}
    return {int(val)}


def _select_edit_mask(df: pd.DataFrame, edit: dict[str, Any]) -> np.ndarray:
    """Resolve boolean row mask on base_manifest for an edit's scope and optional earfcn filter."""
    scope = str(edit.get("scope", "all")).lower()
    if scope == "all":
        mask = np.ones(len(df), dtype=bool)
    elif scope == "cell":
        if edit.get("cell_id") is None:
            raise ValueError("Cell edit requires 'cell_id'.")
        cids = _as_int_set(edit["cell_id"])
        mask = df["cell_id"].isin(cids).to_numpy(dtype=bool)
    elif scope == "enb":
        if edit.get("enb_id") is None:
            raise ValueError("eNB edit requires 'enb_id'.")
        enbs = _as_int_set(edit["enb_id"])
        mask = df["enb_id"].isin(enbs).to_numpy(dtype=bool)
    elif scope == "earfcn":
        if edit.get("earfcn") is None:
            raise ValueError("EARFCN edit requires 'earfcn'.")
        chs = _as_int_set(edit["earfcn"])
        mask = df["earfcn"].isin(chs).to_numpy(dtype=bool)
    elif scope == "sector":
        if edit.get("enb_id") is None or edit.get("azimuth_deg") is None:
            raise ValueError("Sector edit requires both 'enb_id' and 'azimuth_deg'.")
        enbs = _as_int_set(edit["enb_id"])
        target_az = float(edit["azimuth_deg"])
        az_diff = np.abs(((df["azimuth_deg"].to_numpy(dtype=np.float64) - target_az + 180.0) % 360.0) - 180.0)
        mask = df["enb_id"].isin(enbs).to_numpy(dtype=bool) & (az_diff <= 1.0)
    elif scope == "zone":
        cx = float(edit.get("cx", 0.0))
        cy = float(edit.get("cy", 0.0))
        r_min = float(edit.get("r_min_m", 0.0))
        r_max = float(edit.get("r_max_m", 1e9))
        dist = np.hypot(df["local_x"].to_numpy(dtype=np.float64) - cx, df["local_y"].to_numpy(dtype=np.float64) - cy)
        mask = (dist >= r_min) & (dist <= r_max)
    else:
        raise ValueError(f"Unsupported edit scope: {scope!r}")

    if "earfcn" in edit and edit["earfcn"] is not None and scope != "earfcn":
        chs = _as_int_set(edit["earfcn"])
        mask = mask & df["earfcn"].isin(chs).to_numpy(dtype=bool)

    return mask


def apply_scenario_edits(
    base_manifest: pd.DataFrame,
    scenario: dict[str, Any],
    bounds: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply arbitrary scenario edits onto base_manifest and classify geometry vs power changes."""
    df = base_manifest.copy().reset_index(drop=True)
    if "enabled" not in df.columns:
        df["enabled"] = True

    n = len(df)
    base_pw = df["rs_power_dbm"].to_numpy(dtype=np.float64)
    base_az = df["azimuth_deg"].to_numpy(dtype=np.float64)
    base_et = df["electrical_tilt_deg"].to_numpy(dtype=np.float64)
    base_mt = df["mechanical_tilt_deg"].to_numpy(dtype=np.float64)
    base_h = df["height_m"].to_numpy(dtype=np.float64)
    base_tz = df["terrain_z"].to_numpy(dtype=np.float64)
    base_en = df["enabled"].to_numpy(dtype=bool)

    cum_pw = np.zeros(n, dtype=np.float64)
    cum_az = np.zeros(n, dtype=np.float64)
    cum_et = np.zeros(n, dtype=np.float64)
    cum_mt = np.zeros(n, dtype=np.float64)
    cum_h = np.zeros(n, dtype=np.float64)
    enabled = base_en.copy()

    edits = scenario.get("edits", [])
    for edit in edits:
        scope = str(edit.get("scope", "all")).lower()
        if scope == "sector" and any(
            edit.get(k) is not None
            for k in (
                "delta_electrical_tilt_deg",
                "electrical_tilt_deg",
                "delta_mechanical_tilt_deg",
                "mechanical_tilt_deg",
            )
        ):
            raise ValueError(
                "Tilt changes are not allowed on scope='sector'. Use scope='cell' for tilt changes."
            )
        if scope == "cell" and any(
            edit.get(k) is not None for k in ("delta_azimuth_deg", "azimuth_deg_set")
        ):
            raise ValueError(
                "Azimuth changes are not allowed on scope='cell'. Use scope='sector' for azimuth changes."
            )

        m = _select_edit_mask(df, edit)
        if not np.any(m):
            continue

        if "delta_rs_power_dbm" in edit and edit["delta_rs_power_dbm"] is not None:
            cum_pw[m] += float(edit["delta_rs_power_dbm"])
        if "rs_power_dbm" in edit and edit["rs_power_dbm"] is not None:
            cum_pw[m] = float(edit["rs_power_dbm"]) - base_pw[m]

        if "delta_electrical_tilt_deg" in edit and edit["delta_electrical_tilt_deg"] is not None:
            cum_et[m] += float(edit["delta_electrical_tilt_deg"])
        if "electrical_tilt_deg" in edit and edit["electrical_tilt_deg"] is not None:
            cum_et[m] = float(edit["electrical_tilt_deg"]) - base_et[m]

        if "delta_mechanical_tilt_deg" in edit and edit["delta_mechanical_tilt_deg"] is not None:
            cum_mt[m] += float(edit["delta_mechanical_tilt_deg"])
        if "mechanical_tilt_deg" in edit and edit["mechanical_tilt_deg"] is not None:
            cum_mt[m] = float(edit["mechanical_tilt_deg"]) - base_mt[m]

        if "delta_azimuth_deg" in edit and edit["delta_azimuth_deg"] is not None:
            cum_az[m] += float(edit["delta_azimuth_deg"])
        if "azimuth_deg_set" in edit and edit["azimuth_deg_set"] is not None:
            signed_diff = ((float(edit["azimuth_deg_set"]) - base_az[m] + 180.0) % 360.0) - 180.0
            cum_az[m] = signed_diff

        if "delta_height_m" in edit and edit["delta_height_m"] is not None:
            cum_h[m] += float(edit["delta_height_m"])
        if "height_m" in edit and edit["height_m"] is not None:
            cum_h[m] = float(edit["height_m"]) - base_h[m]

        if "enabled" in edit and edit["enabled"] is not None:
            enabled[m] = bool(edit["enabled"])

    enforce_bounds = bool(scenario.get("enforce_mentor_bounds", False))
    b_pw = float(bounds["rs_power_dbm"])
    b_az = float(bounds["azimuth_deg"])
    b_et = float(bounds["electrical_tilt_deg"])
    b_h = float(bounds["height_m"])

    warnings: list[dict[str, Any]] = []
    exceeded_mask = (
        (np.abs(cum_pw) > b_pw + 1e-6)
        | (np.abs(cum_az) > b_az + 1e-6)
        | (np.abs(cum_et) > b_et + 1e-6)
        | (np.abs(cum_h) > b_h + 1e-6)
    )
    if np.any(exceeded_mask):
        for i in np.where(exceeded_mask)[0]:
            warnings.append(
                {
                    "cell_id": int(df.loc[i, "cell_id"]),
                    "enb_id": int(df.loc[i, "enb_id"]),
                    "action": "clipped" if enforce_bounds else "warning_exceeds_mentor_bounds",
                    "requested_deltas": {
                        "rs_power_dbm": float(cum_pw[i]),
                        "azimuth_deg": float(cum_az[i]),
                        "electrical_tilt_deg": float(cum_et[i]),
                        "height_m": float(cum_h[i]),
                    },
                }
            )
    if enforce_bounds:
        cum_pw = np.clip(cum_pw, -b_pw, b_pw)
        cum_az = np.clip(cum_az, -b_az, b_az)
        cum_et = np.clip(cum_et, -b_et, b_et)
        cum_h = np.clip(cum_h, -b_h, b_h)

    df["rs_power_dbm"] = np.clip(base_pw + cum_pw, -10.0, 35.0)
    df["azimuth_deg"] = (base_az + cum_az) % 360.0
    df["electrical_tilt_deg"] = np.clip(base_et + cum_et, 0.0, 30.0)
    df["mechanical_tilt_deg"] = np.clip(base_mt + cum_mt, -5.0, 25.0)
    df["total_tilt_deg"] = df["electrical_tilt_deg"] + df["mechanical_tilt_deg"]
    df["height_m"] = np.maximum(base_h + cum_h, 3.0)
    df["tx_z_m"] = base_tz + df["height_m"]
    df["enabled"] = enabled

    df["delta_rs_power_dbm"] = df["rs_power_dbm"] - base_pw
    df["delta_azimuth_deg"] = cum_az
    df["delta_electrical_tilt_deg"] = df["electrical_tilt_deg"] - base_et
    df["delta_mechanical_tilt_deg"] = df["mechanical_tilt_deg"] - base_mt
    df["delta_height_m"] = df["height_m"] - base_h

    az_delta_mod = np.abs(((df["azimuth_deg"].to_numpy() - base_az + 180.0) % 360.0) - 180.0)
    geom_changed = (
        enabled
        & (
            (az_delta_mod > 1e-6)
            | (np.abs(df["total_tilt_deg"].to_numpy() - (base_et + base_mt)) > 1e-6)
            | (np.abs(df["height_m"].to_numpy() - base_h) > 1e-6)
        )
    )
    any_modified = (
        geom_changed
        | (enabled != base_en)
        | (np.abs(df["rs_power_dbm"].to_numpy() - base_pw) > 1e-6)
    )

    mod_cids = [int(c) for c in df.loc[any_modified, "cell_id"].tolist()]
    geom_cids = [int(c) for c in df.loc[geom_changed, "cell_id"].tolist()]
    geom_set = set(geom_cids)
    pwr_cids = [c for c in mod_cids if c not in geom_set]

    edit_report = {
        "modified_cells_count": len(mod_cids),
        "geometry_changed_count": len(geom_cids),
        "power_or_state_only_count": len(pwr_cids),
        "disabled_cells_count": int((~enabled).sum()),
        "modified_cell_ids": mod_cids,
        "geometry_changed_cell_ids": geom_cids,
        "power_or_state_only_cell_ids": pwr_cids,
        "bounds_exceeded_warnings": warnings,
    }
    return df, edit_report


def _compute_stats_deltas(base_stats: dict[str, Any], wi_stats: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for k, bv in base_stats.items():
        wv = wi_stats.get(k)
        if isinstance(bv, (int, float)) and isinstance(wv, (int, float)):
            deltas[k] = float(wv - bv) if isinstance(bv, float) or isinstance(wv, float) else int(wv - bv)
    return deltas


def _compute_neighbor_impact(
    base_serving_cid: np.ndarray,
    base_rsrp: np.ndarray,
    wi_rsrp: np.ndarray,
    base_sinr: np.ndarray,
    wi_sinr: np.ndarray,
    outdoor_mask: np.ndarray,
    base_manifest: pd.DataFrame,
    mod_manifest: pd.DataFrame,
    modified_cell_ids: list[int],
) -> list[dict[str, Any]]:
    """Measure RSRP/SINR changes inside each baseline eNB's outdoor serving footprint."""
    cid_to_enb = dict(zip(base_manifest["cell_id"].astype(int), base_manifest["enb_id"].astype(int)))
    mod_enbs = set(int(e) for e in mod_manifest.loc[mod_manifest["cell_id"].isin(modified_cell_ids), "enb_id"])

    out_cids = base_serving_cid[outdoor_mask]
    out_dr = (wi_rsrp - base_rsrp)[outdoor_mask]
    out_ds = (wi_sinr - base_sinr)[outdoor_mask]

    enb_arr = np.array([cid_to_enb.get(int(c), -1) for c in out_cids], dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for enb_id in sorted(int(e) for e in np.unique(enb_arr) if e >= 0):
        m = enb_arr == enb_id
        dr = out_dr[m]
        ds = out_ds[m]
        fin_r = dr[np.isfinite(dr)]
        fin_s = ds[np.isfinite(ds)]
        mean_dr = float(np.mean(fin_r)) if len(fin_r) else 0.0
        mean_ds = float(np.mean(fin_s)) if len(fin_s) else 0.0
        # Pixels that lost coverage entirely or lost >1 dB SINR
        degraded = (~np.isfinite(ds)) | (ds < -1.0)
        pct_deg = float(100.0 * np.mean(degraded)) if len(ds) else 0.0
        is_mod = enb_id in mod_enbs
        rows.append(
            {
                "enb_id": enb_id,
                "is_modified_enb": is_mod,
                "outdoor_pixels": int(np.sum(m)),
                "mean_delta_rsrp_db": mean_dr,
                "mean_delta_sinr_db": mean_ds,
                "pct_pixels_degraded_sinr_gt_1db": pct_deg,
                "degradation_flag": bool((not is_mod) and (mean_ds < -0.5 or mean_dr < -0.5)),
            }
        )
    return rows


def _kill_process_tree(pid: int) -> None:
    """Terminate a process and all descendants (Windows taskkill / POSIX process group)."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        return
    try:
        pgid = os.getpgid(int(pid))
        if pgid != os.getpgrp():
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(int(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


class WhatIfEngine:
    """Stateful multi-band What-If simulator with instant power recompute and selective GPU re-trace."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        base_dir: Path | None = None,
        retrace_in_subprocess: bool = False,
        retrace_batch_size: int = 32,
    ) -> None:
        self.cfg = cfg or load_config()
        self.retrace_in_subprocess = bool(retrace_in_subprocess)
        self.retrace_batch_size = int(retrace_batch_size)
        paths = self.cfg["paths"]
        if base_dir is not None:
            self.base_dir = Path(base_dir)
        else:
            cal_dir = paths["calibrated_dir"]
            self.base_dir = cal_dir if (cal_dir / "tx_manifest.parquet").exists() else paths["baseline_dir"]

        # Detect optional portable material state.json for fitted material bases
        cand_state = self.base_dir.parent / "state.json"
        if self.base_dir == paths["calibrated_dir"] and (self.base_dir / "trace_done.json").exists():
            cand_state = paths["materials_dir"] / "control/state.json"
        self.material_state_path: Path | None = cand_state if cand_state.exists() else None
        self.material_state: dict[str, Any] | None = None
        if self.material_state_path is not None:
            from src.materials.state import load_material_state

            self.material_state = load_material_state(self.material_state_path)

        self.base_pg_by_earfcn, self.base_manifest = load_simulation_cache(self.base_dir)
        if "enabled" not in self.base_manifest.columns:
            self.base_manifest["enabled"] = True

        self.outdoor_mask = np.load(paths["outdoor_mask_npy"])
        from src.simulator import auto_batch_size_for_grid

        grid_cap = auto_batch_size_for_grid(self.outdoor_mask.shape)
        if grid_cap is not None:
            self.retrace_batch_size = min(self.retrace_batch_size, grid_cap)
        self.towers_gdf = gpd.read_file(paths["towers_gpkg"])
        self.base_kpis = compute_composite_kpis(
            self.base_pg_by_earfcn,
            self.base_manifest,
            self.outdoor_mask,
            self.cfg["rf"],
        )
        self._ctx: SimulationContext | None = None

    def _get_ctx(self) -> SimulationContext:
        if self._ctx is None:
            from src.simulator import load_simulation_context

            scene_xml_override = None
            if self.material_state is not None:
                rel_xml = self.material_state.get("scene_xml_rel")
                if rel_xml:
                    cand = self.cfg["paths"]["outputs_dir"] / rel_xml
                    if cand.exists():
                        scene_xml_override = cand
            self._ctx = load_simulation_context(self.cfg, scene_xml_override=scene_xml_override)
        return self._ctx

    def _retrace_via_subprocess(
        self,
        geom_df: pd.DataFrame,
        rt_overrides: dict[str, Any] | None = None,
    ) -> dict[int, np.ndarray]:
        """Run selective GPU re-trace in an isolated main-thread subprocess with adaptive VRAM fallback."""
        worker_script = ROOT_DIR / "src" / "retrace_worker.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cells_path = tmp_dir / "geom_cells.parquet"
            out_dir = tmp_dir / "out"
            geom_df.to_parquet(cells_path, index=False)

            low_ray_overrides = dict(rt_overrides or {})
            low_ray_overrides.setdefault("samples_per_tx", 500_000)

            attempts: list[tuple[int, dict[str, Any] | None]] = [
                (self.retrace_batch_size, rt_overrides),
                (min(16, self.retrace_batch_size), low_ray_overrides),
            ]

            last_code = -1
            last_output = ""
            for attempt_idx, (bs, ov) in enumerate(attempts, start=1):
                cmd = [
                    sys.executable,
                    str(worker_script),
                    "--cells",
                    str(cells_path),
                    "--out-dir",
                    str(out_dir),
                    "--batch-size",
                    str(bs),
                    "--config",
                    str(self.cfg["paths"]["config_file"]),
                ]
                if self.cfg.get("run_name"):
                    cmd.extend(["--run-name", str(self.cfg["run_name"])])
                if self.material_state_path is not None:
                    cmd.extend(["--material-state", str(self.material_state_path.resolve())])
                if ov:
                    cmd.extend(["--rt-overrides", json.dumps(ov)])

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=(sys.platform != "win32"),
                )
                try:
                    stdout, stderr = proc.communicate(timeout=180)
                    last_code = int(proc.returncode or 0)
                    last_output = ((stdout or "") + "\n" + (stderr or "")).strip()
                except subprocess.TimeoutExpired:
                    _kill_process_tree(proc.pid)
                    if sys.platform != "win32":
                        proc.kill()
                    try:
                        stdout, stderr = proc.communicate(timeout=5)
                    except Exception:
                        stdout, stderr = "", ""
                    last_code = -9
                    extra = ((stdout or "") + "\n" + (stderr or "")).strip()
                    last_output = f"{extra}\nWorker timed out after 180s".strip()

                if last_code == 0:
                    break

                last_line = last_output.splitlines()[-1] if last_output else "no output"
                if attempt_idx < len(attempts):
                    next_bs, next_ov = attempts[attempt_idx]
                    next_rays = next_ov.get("samples_per_tx", "default") if next_ov else "default"
                    print(
                        f"  [Warn] GPU worker attempt {attempt_idx} failed (exit {last_code}: {last_line}); "
                        f"retrying with batch_size={next_bs}, samples_per_tx={next_rays}...",
                        flush=True,
                    )
                    time.sleep(0.5)

            if last_code != 0:
                tail = "\n".join(last_output.splitlines()[-15:]) if last_output else "no output"
                raise RuntimeError(f"GPU re-trace worker failed (exit {last_code}):\n{tail}")

            results: dict[int, np.ndarray] = {}
            for ch in sorted(int(e) for e in geom_df["earfcn"].unique()):
                results[ch] = np.load(out_dir / f"pg_earfcn_{ch}.npy")
            return results

    def evaluate(
        self,
        scenario: dict[str, Any],
        rt_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate an arbitrary What-If scenario against the cached baseline."""
        t0 = time.perf_counter()
        mod_manifest, edit_report = apply_scenario_edits(
            self.base_manifest, scenario, self.cfg["calibration_bounds"]
        )

        geom_cids = set(edit_report["geometry_changed_cell_ids"])
        if not geom_cids:
            pg_wi = self.base_pg_by_earfcn
            mode = "instant_power_recompute"
            retrace_earfcns: list[int] = []
            retrace_runtime_s = 0.0
        else:
            t_rt = time.perf_counter()
            pg_wi = dict(self.base_pg_by_earfcn)
            retrace_earfcns = []
            geom_df = mod_manifest[mod_manifest["cell_id"].isin(geom_cids)]
            if self.retrace_in_subprocess:
                retraced_by_ch = self._retrace_via_subprocess(geom_df, rt_overrides=rt_overrides)
                for earfcn, sub_df in geom_df.groupby("earfcn"):
                    ch = int(earfcn)
                    pg_copy = self.base_pg_by_earfcn[ch].copy()
                    slice_indices = sub_df["slice_idx"].to_numpy(dtype=np.int64)
                    pg_copy[slice_indices] = retraced_by_ch[ch]
                    pg_wi[ch] = pg_copy
                    retrace_earfcns.append(ch)
            else:
                from src.simulator import trace_cells_for_earfcn

                ctx = self._get_ctx()
                for earfcn, sub_df in geom_df.groupby("earfcn"):
                    ch = int(earfcn)
                    updated_pg = trace_cells_for_earfcn(
                        ctx,
                        sub_df.reset_index(drop=True),
                        ch,
                        rt_overrides=rt_overrides,
                        batch_size=self.retrace_batch_size,
                        material_state=self.material_state,
                    )
                    pg_copy = self.base_pg_by_earfcn[ch].copy()
                    slice_indices = sub_df["slice_idx"].to_numpy(dtype=np.int64)
                    pg_copy[slice_indices] = updated_pg
                    pg_wi[ch] = pg_copy
                    retrace_earfcns.append(ch)
            mode = "selective_gpu_retrace"
            retrace_runtime_s = float(time.perf_counter() - t_rt)

        wi_kpis = compute_composite_kpis(
            pg_wi, mod_manifest, self.outdoor_mask, self.cfg["rf"]
        )

        base_comp = self.base_kpis["composite"]
        wi_comp = wi_kpis["composite"]
        delta_rsrp = wi_comp["rsrp_dbm"] - base_comp["rsrp_dbm"]
        delta_sinr = wi_comp["sinr_db"] - base_comp["sinr_db"]

        per_earfcn_deltas: dict[str, Any] = {}
        per_earfcn_grids: dict[int, dict[str, np.ndarray]] = {}
        for ch in sorted(wi_kpis["per_earfcn"].keys()):
            b_e = self.base_kpis["per_earfcn"][ch]
            w_e = wi_kpis["per_earfcn"][ch]
            per_earfcn_deltas[str(ch)] = {
                "baseline": b_e["stats"],
                "whatif": w_e["stats"],
                "delta": _compute_stats_deltas(b_e["stats"], w_e["stats"]),
            }
            per_earfcn_grids[int(ch)] = {
                "base_rsrp": b_e["rsrp_dbm"],
                "wi_rsrp": w_e["rsrp_dbm"],
                "delta_rsrp": w_e["rsrp_dbm"] - b_e["rsrp_dbm"],
                "base_sinr": b_e["sinr_db"],
                "wi_sinr": w_e["sinr_db"],
                "delta_sinr": w_e["sinr_db"] - b_e["sinr_db"],
            }

        neighbor_impact = _compute_neighbor_impact(
            base_comp["serving_cell_id"],
            base_comp["rsrp_dbm"],
            wi_comp["rsrp_dbm"],
            base_comp["sinr_db"],
            wi_comp["sinr_db"],
            self.outdoor_mask,
            self.base_manifest,
            mod_manifest,
            edit_report["modified_cell_ids"],
        )

        total_runtime_s = float(time.perf_counter() - t0)
        return {
            "scenario": {
                "name": str(scenario.get("name", "custom_scenario")),
                "enforce_mentor_bounds": bool(scenario.get("enforce_mentor_bounds", False)),
                "edits": scenario.get("edits", []),
                "base_dir": str(self.base_dir),
            },
            "execution": {
                "mode": mode,
                "retrace_cells_count": len(geom_cids),
                "retrace_earfcns": retrace_earfcns,
                "retrace_runtime_s": retrace_runtime_s,
                "total_runtime_s": total_runtime_s,
            },
            "edit_report": edit_report,
            "baseline_stats": base_comp["stats"],
            "whatif_stats": wi_comp["stats"],
            "delta_stats": _compute_stats_deltas(base_comp["stats"], wi_comp["stats"]),
            "per_earfcn_deltas": per_earfcn_deltas,
            "neighbor_impact": neighbor_impact,
            "mod_manifest": mod_manifest,
            "_grids": {
                "base_rsrp": base_comp["rsrp_dbm"],
                "wi_rsrp": wi_comp["rsrp_dbm"],
                "delta_rsrp": delta_rsrp,
                "base_sinr": base_comp["sinr_db"],
                "wi_sinr": wi_comp["sinr_db"],
                "delta_sinr": delta_sinr,
                "serving_earfcn": wi_comp["serving_earfcn"],
                "serving_cell_id": wi_comp["serving_cell_id"],
                "per_earfcn": per_earfcn_grids,
            },
        }

    def export_scenario(self, result: dict[str, Any], out_dir: Path | None = None) -> Path:
        """Persist scenario config, cell changes, KPI JSON, grids, and 3 comparison PNGs."""
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", result["scenario"]["name"]).strip("_") or "scenario"
        target_dir = Path(out_dir) if out_dir is not None else (self.cfg["paths"]["whatif_dir"] / safe_name)
        target_dir.mkdir(parents=True, exist_ok=True)

        with (target_dir / "scenario_config.json").open("w", encoding="utf-8") as f:
            json.dump(result["scenario"], f, indent=2)

        mod_df = result["mod_manifest"]
        mod_df.to_csv(target_dir / "modified_cells.csv", index=False)

        metrics_payload = {
            "scenario": result["scenario"],
            "execution": result["execution"],
            "edit_report": result["edit_report"],
            "baseline_stats": result["baseline_stats"],
            "whatif_stats": result["whatif_stats"],
            "delta_stats": result["delta_stats"],
            "per_earfcn_deltas": result["per_earfcn_deltas"],
            "neighbor_impact": result["neighbor_impact"],
        }
        with (target_dir / "whatif_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

        g = result["_grids"]
        np.save(target_dir / "whatif_rsrp_2km.npy", g["wi_rsrp"])
        np.save(target_dir / "whatif_sinr_2km.npy", g["wi_sinr"])
        np.save(target_dir / "delta_rsrp_2km.npy", g["delta_rsrp"])
        np.save(target_dir / "delta_sinr_2km.npy", g["delta_sinr"])

        self._plot_3panel(
            g["base_rsrp"],
            g["wi_rsrp"],
            g["delta_rsrp"],
            vmin=-115.0,
            vmax=-55.0,
            d_lim=8.0,
            cmap_main="turbo",
            title=f"What-If RSRP Impact — {result['scenario']['name']}",
            unit="RSRP (dBm)",
            mod_manifest=mod_df,
            out_path=target_dir / "whatif_rsrp_comparison.png",
        )
        self._plot_3panel(
            g["base_sinr"],
            g["wi_sinr"],
            g["delta_sinr"],
            vmin=-5.0,
            vmax=25.0,
            d_lim=8.0,
            cmap_main="coolwarm",
            title=f"What-If Co-Channel SINR Impact — {result['scenario']['name']}",
            unit="SINR (dB)",
            mod_manifest=mod_df,
            out_path=target_dir / "whatif_sinr_comparison.png",
        )
        self._plot_cdf_dashboard(result, target_dir / "whatif_cdf_dashboard.png")
        return target_dir

    def _plot_3panel(
        self,
        base_grid: np.ndarray,
        wi_grid: np.ndarray,
        delta_grid: np.ndarray,
        vmin: float,
        vmax: float,
        d_lim: float,
        cmap_main: str,
        title: str,
        unit: str,
        mod_manifest: pd.DataFrame,
        out_path: Path,
    ) -> None:
        eval_half = float(self.cfg["domain"]["eval_half_m"])
        extent = (-eval_half, eval_half, -eval_half, eval_half)
        towers_2km = self.towers_gdf[self.towers_gdf["in_2km"]]
        bldg = np.ma.masked_where(self.outdoor_mask, np.zeros_like(self.outdoor_mask, dtype=np.float32))

        cmap_m = plt.get_cmap(cmap_main).with_extremes(bad="#1a1d24")
        cmap_d = plt.get_cmap("RdYlGn").with_extremes(bad="#eceff1")

        fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=170)
        panels = [
            ("A. Baseline", base_grid, cmap_m, vmin, vmax, unit),
            ("B. What-If", wi_grid, cmap_m, vmin, vmax, unit),
            ("C. Delta (What-If − Baseline)", delta_grid, cmap_d, -d_lim, d_lim, f"Delta ({unit})"),
        ]
        active_df = mod_manifest[mod_manifest["enabled"]] if "enabled" in mod_manifest else mod_manifest
        for ax, (ptitle, grid, cm, lo, hi, clabel) in zip(axes, panels):
            im = ax.imshow(grid, extent=extent, origin="lower", cmap=cm, vmin=lo, vmax=hi)
            ax.imshow(bldg, extent=extent, origin="lower", cmap="gray", vmin=0.0, vmax=1.0, alpha=0.4)
            draw_sectors(ax, active_df, radius=60.0, extent=extent, alpha=0.25)
            ax.scatter(
                towers_2km["local_x"],
                towers_2km["local_y"],
                c="black",
                s=35,
                marker="^",
                edgecolors="white",
                linewidths=0.8,
                zorder=10,
            )
            ax.set_xlim(-eval_half, eval_half)
            ax.set_ylim(-eval_half, eval_half)
            ax.set_title(ptitle, fontsize=11, fontweight="bold")
            ax.set_xlabel("Local X (m)")
            ax.set_ylabel("Local Y (m)")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(clabel, fontsize=9)

        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_path, dpi=170, bbox_inches="tight")
        plt.close(fig)

    def _plot_cdf_dashboard(self, result: dict[str, Any], out_path: Path) -> None:
        g = result["_grids"]
        m = self.outdoor_mask
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=170)

        for ax, b_arr, w_arr, xlabel, ptitle in [
            (axes[0], g["base_rsrp"][m], g["wi_rsrp"][m], "Outdoor RSRP (dBm)", "A. Outdoor RSRP CDF"),
            (axes[1], g["base_sinr"][m], g["wi_sinr"][m], "Outdoor Co-Channel SINR (dB)", "B. Outdoor SINR CDF"),
        ]:
            bv = np.sort(b_arr[np.isfinite(b_arr)])
            wv = np.sort(w_arr[np.isfinite(w_arr)])
            if len(bv):
                ax.plot(bv, np.linspace(0, 100, len(bv)), color="#607d8b", linestyle="--", lw=2.0, label="Baseline")
            if len(wv):
                ax.plot(wv, np.linspace(0, 100, len(wv)), color="#00bcd4", lw=2.2, label="What-If")
            ax.set_title(ptitle, fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Cumulative Outdoor Cells (%)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower right")

        ax = axes[2]
        ax.axis("off")
        bs = result["baseline_stats"]
        ws = result["whatif_stats"]
        ds = result["delta_stats"]
        ex = result["execution"]
        er = result["edit_report"]
        n_deg = sum(1 for r in result["neighbor_impact"] if r["degradation_flag"])
        def _fv(v: float | None, spec: str = ".2f") -> str:
            return format(float(v), spec) if v is not None else "N/A"

        card = (
            f"WHAT-IF SCENARIO SUMMARY\n"
            f"{'-' * 42}\n"
            f"Name:       {result['scenario']['name']}\n"
            f"Mode:       {ex['mode']}\n"
            f"Retraced:   {ex['retrace_cells_count']} cell(s) ({ex['retrace_runtime_s']:.2f}s)\n"
            f"Modified:   {er['modified_cells_count']} cell(s)\n"
            f"Neighbors:  {n_deg} eNB(s) flagged degraded\n\n"
            f"Outdoor Hit:   {bs['outdoor_hit_pct']:.1f}% -> {ws['outdoor_hit_pct']:.1f}% ({ds['outdoor_hit_pct']:+.2f} pts)\n"
            f"RSRP Median:   {_fv(bs['rsrp_median_dbm'])} -> {_fv(ws['rsrp_median_dbm'])} dBm ({_fv(ds.get('rsrp_median_dbm'), '+.2f')})\n"
            f"RSRP >= -95:   {bs['pct_rsrp_ge_neg95']:.1f}% -> {ws['pct_rsrp_ge_neg95']:.1f}% ({ds['pct_rsrp_ge_neg95']:+.2f} pts)\n"
            f"SINR Mean:     {_fv(bs['sinr_mean_db'])} -> {_fv(ws['sinr_mean_db'])} dB ({_fv(ds.get('sinr_mean_db'), '+.2f')})\n"
            f"SINR >= 10 dB: {bs['pct_sinr_ge_10db']:.1f}% -> {ws['pct_sinr_ge_10db']:.1f}% ({ds['pct_sinr_ge_10db']:+.2f} pts)\n"
        )
        ax.text(
            0.02,
            0.96,
            card,
            fontsize=9.2,
            family="monospace",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.7", facecolor="#f5f7fa", edgecolor="#333333"),
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=170, bbox_inches="tight")
        plt.close(fig)


def _demo_scenario() -> dict[str, Any]:
    return {
        "name": "demo_westbahnhof",
        "enforce_mentor_bounds": True,
        "edits": [
            {
                "scope": "enb",
                "enb_id": 416,
                "delta_electrical_tilt_deg": 2.0,
                "delta_rs_power_dbm": -1.5,
            },
            {
                "scope": "zone",
                "r_min_m": 800.0,
                "r_max_m": 2000.0,
                "earfcn": 6250,
                "delta_rs_power_dbm": 1.5,
            },
        ],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-band What-If scenario analysis.")
    parser.add_argument("--scenario-json", type=Path, default=None, help="Path to scenario JSON file.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Baseline/calibrated simulation directory.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory override.")
    parser.add_argument("--demo", action="store_true", help="Run built-in Westbahnhof multi-band demo scenario.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.demo:
        scenario = _demo_scenario()
    elif args.scenario_json is not None:
        with args.scenario_json.open("r", encoding="utf-8") as f:
            scenario = json.load(f)
    else:
        raise SystemExit("Provide --scenario-json <file> or --demo.")

    engine = WhatIfEngine(base_dir=args.base_dir)
    res = engine.evaluate(scenario)
    out = engine.export_scenario(res, out_dir=args.out_dir)
    print(f"Scenario '{res['scenario']['name']}' ({res['execution']['mode']}) "
          f"finished in {res['execution']['total_runtime_s']:.2f}s -> {out}")
    print(f"  Outdoor RSRP med: {res['baseline_stats']['rsrp_median_dbm']:.2f} -> "
          f"{res['whatif_stats']['rsrp_median_dbm']:.2f} dBm ({res['delta_stats']['rsrp_median_dbm']:+.2f} dB)")
    print(f"  Outdoor SINR mean:{res['baseline_stats']['sinr_mean_db']:.2f} -> "
          f"{res['whatif_stats']['sinr_mean_db']:.2f} dB ({res['delta_stats']['sinr_mean_db']:+.2f} dB)")
