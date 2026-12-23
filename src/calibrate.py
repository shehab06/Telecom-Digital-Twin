"""Mentor-bounded parameter calibration with spatial train/holdout validation."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import mitsuba as mi

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.kpi_engine import compute_composite_kpis, load_simulation_cache, local_xy_to_grid_rc
from src.rf_model import path_gain_to_rsrp_dbm
from src.simulator import _trace_earfcn_in_subprocess, load_simulation_context, run_simulation
from src.validate import compute_error_metrics, run_validation


def assign_spatial_train_mask(
    local_x: np.ndarray | pd.Series,
    local_y: np.ndarray | pd.Series,
    block_size_m: float = 50.0,
) -> np.ndarray:
    """Deterministic 70/30 spatial block split (True=train, False=holdout)."""
    bx = np.floor(np.asarray(local_x, dtype=np.float64) / block_size_m).astype(np.int64)
    by = np.floor(np.asarray(local_y, dtype=np.float64) / block_size_m).astype(np.int64)
    hashed = ((bx * np.int64(73856093)) ^ (by * np.int64(19349663))) & np.int64(0x7FFFFFFF)
    return (hashed % 10) < 7


def _score_sector_candidates(
    pg_slice: np.ndarray,
    candidates: list[tuple[float, float, float]],
    rs_power_dbm: float,
    scan_rows: np.ndarray,
    scan_cols: np.ndarray,
    scan_meas: np.ndarray,
    min_meas: float,
    min_sim: float,
    feeder_loss_db: float,
) -> list[dict[str, Any]]:
    """Compute hit-rate and MAE for one sector's candidate path-gain slices."""
    results: list[dict[str, Any]] = []
    for idx, (d_az, d_h, d_et) in enumerate(candidates):
        pg_vals = pg_slice[idx, scan_rows, scan_cols]
        has_hit = pg_vals > 0.0
        hit_pct = float(100.0 * np.mean(has_hit)) if len(pg_vals) else 0.0
        sim_rsrp = path_gain_to_rsrp_dbm(pg_vals, rs_power_dbm, feeder_loss_db=feeder_loss_db)
        valid = has_hit & (scan_meas >= min_meas) & (sim_rsrp >= min_sim)
        if int(np.sum(valid)) < 5:
            mae = float("inf")
            bias = 0.0
        else:
            err = sim_rsrp[valid].astype(np.float64) - scan_meas[valid].astype(np.float64)
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(err))
        results.append(
            {
                "delta_az": float(d_az),
                "delta_h": float(d_h),
                "delta_etilt": float(d_et),
                "hit_pct": hit_pct,
                "mae_db": mae,
                "bias_db": bias,
                "n_valid": int(np.sum(valid)),
            }
        )
    return results


def _pick_best_candidate(results: list[dict[str, Any]], min_hit_pct: float) -> dict[str, Any] | None:
    """Select the lowest-MAE candidate that preserves coverage hit-rate."""
    eligible = [r for r in results if r["hit_pct"] >= min_hit_pct and np.isfinite(r["mae_db"])]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda r: (
            round(r["mae_db"], 6),
            abs(r["delta_az"]) + 5.0 * abs(r["delta_h"]) + 5.0 * abs(r["delta_etilt"]),
        ),
    )


def _trace_and_score_stage(
    cfg: dict[str, Any],
    cal_dir: Path,
    stage_tag: str,
    sector_specs: list[dict[str, Any]],
    candidates_by_sec: list[list[tuple[float, float, float]]],
    rt_search: dict[str, Any],
    min_meas: float,
    min_sim: float,
    feeder_loss: float,
    batch_size: int = 96,
    material_state_path: Path | None = None,
) -> list[list[dict[str, Any]]]:
    """Batch virtual TX candidates per EARFCN in isolated single-call GPU worker subprocesses."""
    by_earfcn: dict[int, list[int]] = {}
    for sec_i, spec in enumerate(sector_specs):
        by_earfcn.setdefault(int(spec["rep_earfcn"]), []).append(sec_i)

    all_results: list[list[dict[str, Any]]] = [[] for _ in sector_specs]

    for ch, sec_indices in sorted(by_earfcn.items()):
        cand_rows: list[dict[str, Any]] = []
        slices: list[tuple[int, int, int]] = []
        cursor = 0
        for sec_i in sec_indices:
            rep_row = sector_specs[sec_i]["rep_row"]
            cands = candidates_by_sec[sec_i]
            for d_az, d_h, d_et in cands:
                rc = rep_row.to_dict()
                rc["azimuth_deg"] = (float(rep_row["azimuth_deg"]) + float(d_az)) % 360.0
                rc["height_m"] = float(rep_row["height_m"]) + float(d_h)
                rc["tx_z_m"] = float(rep_row["tx_z_m"]) + float(d_h)
                rc["electrical_tilt_deg"] = float(rep_row["electrical_tilt_deg"]) + float(d_et)
                rc["total_tilt_deg"] = rc["electrical_tilt_deg"] + float(rep_row["mechanical_tilt_deg"])
                cand_rows.append(rc)
            slices.append((sec_i, cursor, cursor + len(cands)))
            cursor += len(cands)

        tmp_pg = cal_dir / f"_cal_{stage_tag}_earfcn_{ch}.npy"
        try:
            pg_all = _trace_earfcn_in_subprocess(
                cfg,
                pd.DataFrame(cand_rows),
                ch,
                tmp_pg,
                batch_size=batch_size,
                rt_overrides=rt_search,
                explicit_config_path=cfg["paths"].get("fit_snapshot"),
                material_state_path=material_state_path,
            )
        finally:
            tmp_pg.unlink(missing_ok=True)
        for sec_i, s0, s1 in slices:
            spec = sector_specs[sec_i]
            all_results[sec_i] = _score_sector_candidates(
                pg_all[s0:s1],
                candidates_by_sec[sec_i],
                float(spec["rep_row"]["rs_power_dbm"]),
                spec["scan_rows"],
                spec["scan_cols"],
                spec["scan_meas"],
                min_meas,
                min_sim,
                feeder_loss,
            )
    return all_results


def _eval_split_per_cell(
    scan_df: pd.DataFrame,
    pg_by_earfcn: dict[int, np.ndarray],
    manifest_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate matched per-cell_id scanner metrics separately on Train vs. 30% Holdout blocks."""
    dom = cfg["domain"]
    val_cfg = cfg["validation"]
    feeder_loss = float(cfg["rf"].get("feeder_loss_db", 0.0))
    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    n_cells = int(round((2.0 * eval_half) / cell_size))

    lookup = manifest_df[["cell_id", "earfcn", "slice_idx", "rs_power_dbm"]]
    merged = scan_df.merge(lookup, on="cell_id", how="inner")
    row, col = local_xy_to_grid_rc(
        merged["local_x"].to_numpy(), merged["local_y"].to_numpy(), eval_half, cell_size, n_cells
    )
    merged["grid_row"] = row
    merged["grid_col"] = col

    sim_pg = np.zeros(len(merged), dtype=np.float64)
    for ch, idx_arr in merged.groupby("earfcn").groups.items():
        pos = merged.index.get_indexer(idx_arr)
        pg_stack = pg_by_earfcn[int(ch)]
        s_idx = merged.loc[idx_arr, "slice_idx"].to_numpy(dtype=np.int64)
        sim_pg[pos] = pg_stack[
            s_idx,
            merged.loc[idx_arr, "grid_row"].to_numpy(dtype=np.int64),
            merged.loc[idx_arr, "grid_col"].to_numpy(dtype=np.int64),
        ]

    merged["sim_pg"] = sim_pg
    merged["sim_rsrp_dbm"] = path_gain_to_rsrp_dbm(
        sim_pg, merged["rs_power_dbm"].to_numpy(dtype=np.float64), feeder_loss_db=feeder_loss
    )
    valid = (
        (merged["sim_pg"] > 0.0)
        & (merged["rsrp_dbm"] >= float(val_cfg["min_measured_rsrp_dbm"]))
        & (merged["sim_rsrp_dbm"] >= float(val_cfg["min_simulated_rsrp_dbm"]))
    )

    out: dict[str, Any] = {}
    for split_name, mask in [("train", merged["is_train"] & valid), ("holdout", (~merged["is_train"]) & valid)]:
        sub = merged[mask]
        out[split_name] = compute_error_metrics(
            sub["rsrp_dbm"].to_numpy(), sub["sim_rsrp_dbm"].to_numpy()
        )
    return out


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> Path:
    """Atomically write a Parquet file via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, raw_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        os.close(fd)
        tmp_path = Path(raw_name)
        df.to_parquet(tmp_path, index=False)
        with tmp_path.open("r+b") as f:  # Windows requires write access for fsync.
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
        return target
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> Path:
    """Atomically write a CSV file via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
        return target
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON file via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
        return target
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _validate_channel_earfcn_consistency(df: pd.DataFrame, label: str) -> None:
    """Enforce channel_number == earfcn whenever both columns are present."""
    if "channel_number" in df.columns and "earfcn" in df.columns:
        ch = pd.to_numeric(df["channel_number"], errors="raise").to_numpy(dtype=np.int64)
        ea = pd.to_numeric(df["earfcn"], errors="raise").to_numpy(dtype=np.int64)
        if np.any(ch != ea):
            raise ValueError(f"Join integrity violation in {label}: channel_number != earfcn.")


def _lookup_roof_z(roof_z_cache: dict[Any, float], row: pd.Series) -> float:
    """Resolve roof elevation for a TX row across supported key formats."""
    lx = float(row["local_x"])
    ly = float(row["local_y"])
    if "enb_id" in row.index:
        key_enb = (int(row["enb_id"]), lx, ly)
        if key_enb in roof_z_cache:
            return float(roof_z_cache[key_enb])
    if "cell_id" in row.index:
        key_cid = (int(row["cell_id"]), lx, ly)
        if key_cid in roof_z_cache:
            return float(roof_z_cache[key_cid])
    key_xy = (lx, ly)
    if key_xy in roof_z_cache:
        return float(roof_z_cache[key_xy])
    return float(row["terrain_z"])


def _recompute_post_power_kpis(
    cal_dir: Path,
    cal_pg: dict[int, np.ndarray],
    cal_manifest: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Recompute outdoor RSRP and composite KPIs after Stage C RS power shifts."""
    paths = cfg.get("paths", {})
    mask_path = paths.get("outdoor_mask_npy")
    if mask_path is None or not Path(mask_path).is_file() or not cal_pg:
        return None

    outdoor_mask = np.load(mask_path)
    sample_pg = next(iter(cal_pg.values()))
    if sample_pg.ndim != 3 or tuple(sample_pg.shape[1:]) != tuple(outdoor_mask.shape):
        return None

    feeder_loss_db = float(cfg["rf"].get("feeder_loss_db", 0.0))
    comp = compute_composite_kpis(cal_pg, cal_manifest, outdoor_mask, cfg["rf"])

    sim_summary_path = cal_dir / "sim_summary.json"
    if sim_summary_path.is_file():
        try:
            sim_summary = json.loads(sim_summary_path.read_text(encoding="utf-8"))
        except Exception:
            sim_summary = None
        if isinstance(sim_summary, dict) and isinstance(sim_summary.get("earfcns"), list):
            for entry in sim_summary["earfcns"]:
                ch = int(entry["earfcn"])
                if ch not in cal_pg:
                    continue
                sub_m = cal_manifest[cal_manifest["earfcn"] == ch].sort_values("slice_idx")
                if len(sub_m) == 0:
                    continue
                pg_stack = cal_pg[ch]
                rsrp_cells = path_gain_to_rsrp_dbm(
                    pg_stack,
                    sub_m["rs_power_dbm"].to_numpy(dtype=np.float64),
                    feeder_loss_db=feeder_loss_db,
                )
                best_pg = pg_stack.max(axis=0)
                best_rsrp = rsrp_cells.max(axis=0)
                out_pg = best_pg[outdoor_mask]
                out_rsrp = best_rsrp[outdoor_mask]
                entry["outdoor_hit_pct"] = float(100.0 * np.mean(out_pg > 0.0))
                entry["outdoor_best_rsrp_dbm"] = {
                    "min": float(out_rsrp.min()),
                    "median": float(np.median(out_rsrp)),
                    "mean": float(out_rsrp.mean()),
                    "max": float(out_rsrp.max()),
                }
            _atomic_write_json(sim_summary_path, sim_summary)

    return {
        "composite": comp["composite"]["stats"],
        "per_earfcn": {str(ch): res["stats"] for ch, res in comp["per_earfcn"].items()},
    }


def run_calibration(
    cfg: dict[str, Any] | None = None,
    *,
    fit_scanner_df: pd.DataFrame | None = None,
    save_dir: Path | str | None = None,
    suppress_validation: bool = False,
    roof_z_override: dict[Any, float] | Callable[[pd.DataFrame], dict[Any, float]] | None = None,
    stage_tracer: Callable[..., list[list[dict[str, Any]]]] | None = None,
    full_simulator: Callable[..., dict[str, Any]] | None = None,
    material_state_path: Path | None = None,
) -> dict[str, Any]:
    """Run mentor-bounded per-sector geometry/tilt and per-cell power calibration."""
    cfg = cfg or load_config()
    paths = cfg["paths"]
    dom = cfg["domain"]
    bounds = cfg["calibration_bounds"]
    val_cfg = cfg["validation"]

    b_height = float(bounds["height_m"])
    b_az = float(bounds["azimuth_deg"])
    b_power = float(bounds["rs_power_dbm"])
    b_etilt = float(bounds["electrical_tilt_deg"])
    min_clear = float(cfg["scene"]["tx_roof_clearance_m"])
    feeder_loss = float(cfg["rf"].get("feeder_loss_db", 0.0))

    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    n_cells = int(round((2.0 * eval_half) / cell_size))
    min_meas = float(val_cfg["min_measured_rsrp_dbm"])
    min_sim = float(val_cfg["min_simulated_rsrp_dbm"])

    cal_dir = Path(save_dir) if save_dir is not None else Path(paths["calibrated_dir"])
    if suppress_validation != (fit_scanner_df is not None):
        raise ValueError("fit_scanner_df and suppress_validation must be supplied together.")
    if fit_scanner_df is not None:
        protected = [Path(paths["calibrated_dir"]), Path(__file__).resolve().parents[1] / "outputs/calibrated"]
        if save_dir is None or any(cal_dir.resolve().is_relative_to(p.resolve()) for p in protected):
            raise ValueError("An isolated save_dir is required for fit-only calibration.")
        if not {"split", "row_id"}.issubset(fit_scanner_df.columns):
            raise ValueError("fit_scanner_df requires split and row_id.")
        ids = fit_scanner_df["row_id"]
        if ids.isna().any() or ids.astype(str).duplicated().any():
            raise ValueError("fit_scanner_df requires unique non-null row_id values.")
    cal_dir.mkdir(parents=True, exist_ok=True)
    search_batch_size = max(8, min(96, int(96 * 40_000 / max(1, n_cells * n_cells))))

    cells_df = pd.read_parquet(paths["cells_parquet"])
    _validate_channel_earfcn_consistency(cells_df, "cells_df")

    if fit_scanner_df is not None:
        if "split" in fit_scanner_df.columns:
            bad_splits = sorted({str(s) for s in fit_scanner_df["split"].unique()} - {"fit"})
            if bad_splits:
                raise ValueError(
                    f"Anti-leakage violation: fit_scanner_df must contain only 'fit' rows, found {bad_splits}."
                )
        _validate_channel_earfcn_consistency(fit_scanner_df, "fit_scanner_df")
        scan_match = fit_scanner_df.copy()
        if "channel_number" not in scan_match.columns and "earfcn" in scan_match.columns:
            scan_match["channel_number"] = scan_match["earfcn"]
        if "in_2km" in scan_match.columns:
            scan_match = scan_match[scan_match["in_2km"].astype(bool)].copy()
        if "in_sim_cells" in scan_match.columns:
            scan_match = scan_match[scan_match["in_sim_cells"].astype(bool)].copy()
        if bool(val_cfg["exclude_indoor_gnss"]) and "is_indoor_gnss" in scan_match.columns:
            scan_match = scan_match[~scan_match["is_indoor_gnss"].astype(bool)].copy()
        scan_match["is_train"] = True
    else:
        scan_df = pd.read_parquet(paths["scanner_parquet"])
        _validate_channel_earfcn_consistency(scan_df, "scanner_df")
        scan_match = scan_df[scan_df["in_2km"] & scan_df["in_sim_cells"]].copy()
        if bool(val_cfg["exclude_indoor_gnss"]):
            scan_match = scan_match[~scan_match["is_indoor_gnss"]].copy()
        scan_match["is_train"] = assign_spatial_train_mask(scan_match["local_x"], scan_match["local_y"])

    if fit_scanner_df is not None:
        from src.experiments.runs import atomic_save_config_snapshot
        snap = atomic_save_config_snapshot(cfg, cal_dir / "config_snapshot.yaml")
        cfg = {**cfg, "paths": {**paths, "fit_snapshot": snap}}

    s_row, s_col = local_xy_to_grid_rc(
        scan_match["local_x"].to_numpy(), scan_match["local_y"].to_numpy(), eval_half, cell_size, n_cells
    )
    scan_match["grid_row"] = s_row
    scan_match["grid_col"] = s_col

    cell_sec_cols = ["cell_id", "enb_id", "azimuth_deg", "channel_number"]
    if "earfcn" in cells_df.columns:
        cell_sec_cols.append("earfcn")
    cell_sec_map = cells_df[cell_sec_cols].rename(
        columns={
            "enb_id": "tx_enb_id",
            "azimuth_deg": "tx_azimuth_deg",
            "channel_number": "tx_channel_number",
            "earfcn": "tx_earfcn",
        }
    )
    scan_train = scan_match[scan_match["is_train"]].merge(cell_sec_map, on="cell_id", how="inner")
    if len(scan_train) > 0 and "channel_number" in scan_train.columns:
        sc_ch = pd.to_numeric(scan_train["channel_number"], errors="raise").to_numpy(dtype=np.int64)
        tx_ch = pd.to_numeric(scan_train["tx_channel_number"], errors="raise").to_numpy(dtype=np.int64)
        if np.any(sc_ch != tx_ch):
            raise ValueError(
                "Join integrity violation: scanner channel_number != cells_df channel_number for matched cell_id."
            )
        if "tx_earfcn" in scan_train.columns:
            tx_ea = pd.to_numeric(scan_train["tx_earfcn"], errors="raise").to_numpy(dtype=np.int64)
            if np.any(sc_ch != tx_ea):
                raise ValueError(
                    "Join integrity violation: scanner channel_number != cells_df earfcn for matched cell_id."
                )

    print("=" * 75, flush=True)
    print("PHASE 5: MENTOR-BOUNDED CALIBRATION", flush=True)
    print(f"Bounds: height ±{b_height}m | azimuth ±{b_az}° | RS power ±{b_power} dBm | etilt ±{b_etilt}°", flush=True)
    if fit_scanner_df is not None:
        print(f"Fit-Only View: {int(len(scan_match)):,} fit rows (validation/holdout strictly excluded)", flush=True)
    else:
        print(f"Spatial Split: {int(scan_match['is_train'].sum()):,} train / {int((~scan_match['is_train']).sum()):,} holdout matched rows", flush=True)
    print("=" * 75, flush=True)

    rt_search = {
        "samples_per_tx": 500_000,
        "max_depth": int(cfg["ray_tracing"]["max_depth"]),
        "diffuse_reflection": bool(cfg["ray_tracing"]["diffuse_reflection"]),
        "edge_diffraction": bool(cfg["ray_tracing"]["edge_diffraction"]),
        "seed": int(cfg["ray_tracing"]["seed"]),
    }

    # Pre-check roof Z under each unique TX coordinate so height_m - 2m never drops below roof
    roof_z_cache: dict[Any, float] = {}
    if roof_z_override is None:
        import mitsuba as mi

        ctx = load_simulation_context(cfg)
        try:
            for _, r in cells_df[["local_x", "local_y", "tx_z_m", "terrain_z"]].drop_duplicates().iterrows():
                key = (float(r["local_x"]), float(r["local_y"]))
                if key in roof_z_cache:
                    continue
                ray_dn = mi.Ray3f(
                    mi.Point3f(key[0], key[1], float(r["tx_z_m"]) + 200.0),
                    mi.Vector3f(0.0, 0.0, -1.0),
                )
                si_dn = ctx.scene.mi_scene.ray_intersect(ray_dn)
                roof_z_cache[key] = (
                    float((float(r["tx_z_m"]) + 200.0) - float(si_dn.t[0]))
                    if bool(si_dn.is_valid()[0])
                    else float(r["terrain_z"])
                )
        finally:
            del ctx
    else:
        roof_z_cache = dict(roof_z_override(cells_df)) if callable(roof_z_override) else dict(roof_z_override)

    sector_groups = list(cells_df.groupby(["enb_id", "azimuth_deg"]))
    active_specs: list[dict[str, Any]] = []
    sector_offsets: dict[tuple[int, float], dict[str, Any]] = {}

    for (enb_id, az_deg), sec_cells in sector_groups:
        sec_train = scan_train[
            (scan_train["tx_enb_id"] == enb_id) & (scan_train["tx_azimuth_deg"] == az_deg)
        ]
        if len(sec_train) < 30:
            sector_offsets[(int(enb_id), float(az_deg))] = {
                "delta_az": 0.0,
                "delta_h": 0.0,
                "delta_etilt": 0.0,
                "active": False,
                "accepted": False,
                "train_samples": int(len(sec_train)),
            }
            continue

        rep_earfcn = int(sec_train["channel_number"].value_counts().idxmax())
        rep_row = sec_cells[sec_cells["channel_number"] == rep_earfcn].iloc[0]
        earfcn_train = sec_train[sec_train["channel_number"] == rep_earfcn]
        active_specs.append(
            {
                "enb_id": int(enb_id),
                "az_deg": float(az_deg),
                "rep_earfcn": rep_earfcn,
                "rep_row": rep_row,
                "scan_rows": earfcn_train["grid_row"].to_numpy(dtype=np.int64),
                "scan_cols": earfcn_train["grid_col"].to_numpy(dtype=np.int64),
                "scan_meas": earfcn_train["rsrp_dbm"].to_numpy(dtype=np.float64),
                "train_samples": int(len(sec_train)),
            }
        )

    t_search0 = time.perf_counter()
    tuned_sectors = 0
    tracer_fn = stage_tracer if stage_tracer is not None else _trace_and_score_stage
    if material_state_path is not None:
        from functools import partial
        tracer_fn = partial(tracer_fn, material_state_path=material_state_path)
        rt_search["samples_per_tx"] = int(cfg["ray_tracing"]["samples_per_tx"])

    if active_specs:
        # Stage A1: Coarse azimuth sweep across all active sectors (batched per EARFCN)
        coarse_az = [-b_az, -15.0, -5.0, 0.0, 5.0, 15.0, b_az]
        cands_a1 = [[(d_az, 0.0, 0.0) for d_az in coarse_az] for _ in active_specs]
        res_a1_all = tracer_fn(
            cfg, cal_dir, "a1", active_specs, cands_a1, rt_search, min_meas, min_sim, feeder_loss, batch_size=search_batch_size
        )

        base_res_all: list[dict[str, Any]] = []
        best_a1_all: list[dict[str, Any]] = []
        cands_a2: list[list[tuple[float, float, float]]] = []
        for res_list in res_a1_all:
            base_r = next(r for r in res_list if r["delta_az"] == 0.0)
            base_res_all.append(base_r)
            best_r = _pick_best_candidate(res_list, base_r["hit_pct"] - 5.0) or base_r
            best_a1_all.append(best_r)
            az0 = best_r["delta_az"]
            fine_az = sorted({float(np.clip(az0 + d, -b_az, b_az)) for d in (-5.0, -2.5, 0.0, 2.5, 5.0)})
            cands_a2.append([(a, 0.0, 0.0) for a in fine_az])
        print(f"  Stage A1 (coarse azimuth, {len(active_specs)} sectors) finished in {time.perf_counter() - t_search0:.1f}s", flush=True)

        # Stage A2: Fine azimuth sweep
        t_a2 = time.perf_counter()
        res_a2_all = tracer_fn(
            cfg, cal_dir, "a2", active_specs, cands_a2, rt_search, min_meas, min_sim, feeder_loss, batch_size=search_batch_size
        )
        cands_b: list[list[tuple[float, float, float]]] = []
        for spec, base_r, best_a1, res_a2 in zip(active_specs, base_res_all, best_a1_all, res_a2_all):
            best_a2 = _pick_best_candidate(res_a2, base_r["hit_pct"] - 5.0) or best_a1
            best_az = best_a2["delta_az"]
            rep_row = spec["rep_row"]
            roof_z = _lookup_roof_z(roof_z_cache, rep_row)
            valid_dh = [
                float(dh)
                for dh in (-b_height, 0.0, b_height)
                if dh == 0.0 or (float(rep_row["tx_z_m"]) + dh >= roof_z + min_clear)
            ]
            valid_det = [
                float(det)
                for det in (-b_etilt, 0.0, b_etilt)
                if float(rep_row["electrical_tilt_deg"]) + det >= 0.0
            ]
            cands_b.append([(best_az, dh, det) for dh in valid_dh for det in valid_det])
        print(f"  Stage A2 (fine azimuth) finished in {time.perf_counter() - t_a2:.1f}s", flush=True)

        # Stage B: Height (+-2m) x Electrical tilt (+-2 deg)
        t_b = time.perf_counter()
        res_b_all = tracer_fn(
            cfg, cal_dir, "b", active_specs, cands_b, rt_search, min_meas, min_sim, feeder_loss, batch_size=search_batch_size
        )
        print(f"  Stage B (height x tilt) finished in {time.perf_counter() - t_b:.1f}s", flush=True)

        for spec, base_r, res_b in zip(active_specs, base_res_all, res_b_all):
            best_b = _pick_best_candidate(res_b, base_r["hit_pct"] - 5.0)
            accepted = False
            if best_b is not None and np.isfinite(base_r["mae_db"]) and (best_b["mae_db"] <= base_r["mae_db"] - 0.20):
                accepted = True
                tuned_sectors += 1
                d_az_f, d_h_f, d_et_f = best_b["delta_az"], best_b["delta_h"], best_b["delta_etilt"]
                print(
                    f"  [Tune] eNB {spec['enb_id']:4d} Az {spec['az_deg']:5.1f}° (EARFCN {spec['rep_earfcn']}, n={len(spec['scan_meas'])}): "
                    f"dAz={d_az_f:+5.1f}°, dH={d_h_f:+4.1f}m, dET={d_et_f:+4.1f}° | "
                    f"train MAE {base_r['mae_db']:.2f} -> {best_b['mae_db']:.2f} dB"
                )
            else:
                d_az_f, d_h_f, d_et_f = 0.0, 0.0, 0.0

            sector_offsets[(spec["enb_id"], spec["az_deg"])] = {
                "delta_az": float(d_az_f),
                "delta_h": float(d_h_f),
                "delta_etilt": float(d_et_f),
                "active": True,
                "accepted": accepted,
                "train_samples": spec["train_samples"],
            }
    else:
        print("  [Warn] 0 sectors with >=30 train samples; skipping sector geometry search.")

    print(
        f"Sector geometry search finished in {time.perf_counter() - t_search0:.1f}s "
        f"({len(active_specs)} active / {len(sector_groups)} total sectors; {tuned_sectors} improved >=0.20 dB)."
    )

    # Build calibrated cells table without mutating data/processed/opA_cells_4km.parquet
    cal_cells = cells_df.copy()
    cal_cells["raw_height_m"] = cal_cells["height_m"]
    cal_cells["raw_azimuth_deg"] = cal_cells["azimuth_deg"]
    cal_cells["raw_electrical_tilt_deg"] = cal_cells["electrical_tilt_deg"]
    cal_cells["raw_rs_power_dbm"] = cal_cells["rs_power_dbm"]
    cal_cells["raw_tx_z_m"] = cal_cells["tx_z_m"]
    cal_cells["delta_azimuth_deg"] = 0.0
    cal_cells["delta_height_m"] = 0.0
    cal_cells["delta_electrical_tilt_deg"] = 0.0
    cal_cells["delta_rs_power_dbm"] = 0.0

    for (enb_id, raw_az), offs in sector_offsets.items():
        if not offs["accepted"]:
            continue
        m = (cal_cells["enb_id"] == enb_id) & (cal_cells["raw_azimuth_deg"] == raw_az)
        cal_cells.loc[m, "delta_azimuth_deg"] = offs["delta_az"]
        cal_cells.loc[m, "delta_height_m"] = offs["delta_h"]
        cal_cells.loc[m, "delta_electrical_tilt_deg"] = offs["delta_etilt"]

    cal_cells["azimuth_deg"] = (cal_cells["raw_azimuth_deg"] + cal_cells["delta_azimuth_deg"]) % 360.0
    cal_cells["height_m"] = cal_cells["raw_height_m"] + cal_cells["delta_height_m"]
    cal_cells["tx_z_m"] = cal_cells["raw_tx_z_m"] + cal_cells["delta_height_m"]
    cal_cells["electrical_tilt_deg"] = cal_cells["raw_electrical_tilt_deg"] + cal_cells["delta_electrical_tilt_deg"]
    cal_cells["total_tilt_deg"] = cal_cells["electrical_tilt_deg"] + cal_cells["mechanical_tilt_deg"]

    # Full-fidelity calibrated ray trace into cal_dir
    sim_fn = full_simulator if full_simulator is not None else run_simulation
    worker_args = {}
    if fit_scanner_df is not None and full_simulator is None:
        worker_args = dict(explicit_config_path=cfg["paths"]["fit_snapshot"], experiment_mode=True)
    if material_state_path is not None:
        worker_args["material_state_path"] = material_state_path
    sim_fn(cfg=cfg, save_dir=cal_dir, cells_df_override=cal_cells, **worker_args)

    # Stage C: Per-cell bounded RS power calibration (+-2.0 dBm) using train/fit split only
    cal_pg, cal_manifest = load_simulation_cache(cal_dir)
    if fit_scanner_df is not None:
        ids = cal_manifest["cell_id"]
        if (ids.isna().any() or not ids.is_unique or not cal_cells.cell_id.is_unique
                or set(ids) != set(cal_cells.cell_id)):
            raise ValueError("Incomplete or duplicate cell_id inventory in tx_manifest.")
        expected = cal_cells.set_index("cell_id").loc[ids]
        if not np.array_equal(expected.channel_number.to_numpy(), cal_manifest.earfcn.to_numpy()):
            raise ValueError("tx_manifest earfcn differs from cell channel_number.")
        if not np.allclose(expected.rs_power_dbm, cal_manifest.rs_power_dbm, atol=1e-9, rtol=0):
            raise ValueError("Pre-fit RS power differs from tx_manifest.")
    if cal_manifest.duplicated(["earfcn", "cell_id"]).any():
        raise ValueError("Join integrity violation: duplicate (earfcn, cell_id) keys in tx_manifest.")

    scan_train_for_c = scan_match[scan_match["is_train"]].drop(columns=["earfcn"], errors="ignore")
    scan_train_all = scan_train_for_c.merge(
        cal_manifest[["cell_id", "earfcn", "slice_idx", "rs_power_dbm"]], on="cell_id", how="inner"
    )
    if len(scan_train_all) > 0:
        _validate_channel_earfcn_consistency(scan_train_all, "stage_c_manifest_join")

    power_deltas: dict[int, float] = {}
    for cid, grp in scan_train_all.groupby("cell_id"):
        ch = int(grp["earfcn"].iloc[0])
        s_idx = int(grp["slice_idx"].iloc[0])
        rs_raw = float(grp["rs_power_dbm"].iloc[0])
        pg_vals = cal_pg[ch][s_idx, grp["grid_row"].to_numpy(dtype=np.int64), grp["grid_col"].to_numpy(dtype=np.int64)]
        sim_rsrp = path_gain_to_rsrp_dbm(pg_vals, rs_raw, feeder_loss_db=feeder_loss)
        valid = (pg_vals > 0.0) & (grp["rsrp_dbm"].to_numpy() >= min_meas) & (sim_rsrp >= min_sim)
        if int(np.sum(valid)) >= 10:
            train_bias = float(np.mean(sim_rsrp[valid] - grp["rsrp_dbm"].to_numpy()[valid]))
            power_deltas[int(cid)] = float(np.clip(-train_bias, -b_power, b_power))

    cal_cells["delta_rs_power_dbm"] = cal_cells["cell_id"].map(power_deltas).fillna(0.0).astype(np.float64)
    cal_cells["rs_power_dbm"] = cal_cells["raw_rs_power_dbm"] + cal_cells["delta_rs_power_dbm"]

    power_map = dict(zip(cal_cells["cell_id"], cal_cells["rs_power_dbm"]))
    cal_manifest["rs_power_dbm"] = cal_manifest["cell_id"].map(power_map).astype(np.float64)

    manifest_check = cal_manifest[["cell_id", "rs_power_dbm"]].merge(
        cal_cells[["cell_id", "rs_power_dbm"]],
        on="cell_id",
        how="inner",
        suffixes=("_manifest", "_cells"),
    )
    if len(manifest_check) != len(cal_manifest) or not np.allclose(
        manifest_check["rs_power_dbm_manifest"].to_numpy(dtype=np.float64),
        manifest_check["rs_power_dbm_cells"].to_numpy(dtype=np.float64),
        atol=1e-9,
        rtol=0.0,
    ):
        raise ValueError("Post-Stage-C consistency failure: tx_manifest and calibrated_cells disagree on rs_power_dbm.")

    manifest_path = _atomic_write_parquet(cal_dir / "tx_manifest.parquet", cal_manifest)
    cal_cells_path = _atomic_write_parquet(cal_dir / "calibrated_cells_4km.parquet", cal_cells)

    assert np.all(np.abs(cal_cells["delta_height_m"]) <= b_height + 1e-9)
    assert np.all(np.abs(cal_cells["delta_azimuth_deg"]) <= b_az + 1e-9)
    assert np.all(np.abs(cal_cells["delta_electrical_tilt_deg"]) <= b_etilt + 1e-9)
    assert np.all(np.abs(cal_cells["delta_rs_power_dbm"]) <= b_power + 1e-9)

    offset_cols = [
        "cell_id", "enb_id", "sector_id", "channel_number", "in_2km",
        "raw_height_m", "delta_height_m", "height_m",
        "raw_azimuth_deg", "delta_azimuth_deg", "azimuth_deg",
        "raw_electrical_tilt_deg", "delta_electrical_tilt_deg", "electrical_tilt_deg",
        "raw_rs_power_dbm", "delta_rs_power_dbm", "rs_power_dbm",
    ]
    offsets_path = _atomic_write_csv(cal_dir / "calibration_offsets.csv", cal_cells[offset_cols])

    post_power_kpis = _recompute_post_power_kpis(cal_dir, cal_pg, cal_manifest, cfg)

    if suppress_validation:
        return {
            "mode": "development_fit_only",
            "bounds": bounds,
            "sectors_total": len(sector_groups),
            "sectors_active_ge30_train": len(active_specs),
            "sectors_geometry_tuned": tuned_sectors,
            "cells_total": int(len(cal_cells)),
            "cells_power_tuned": len(power_deltas),
            "fit_samples": int(len(scan_match)),
            "calibrated_cells_path": str(cal_cells_path),
            "offsets_path": str(offsets_path),
            "manifest_path": str(manifest_path),
            "save_dir": str(cal_dir),
            "post_power_kpis": post_power_kpis,
            "validation_suppressed": True,
        }

    run_validation(cfg=cfg, sim_dir=cal_dir, generate_plots=True)

    base_pg, base_manifest = load_simulation_cache(paths["baseline_dir"])
    cal_pg2, cal_manifest2 = load_simulation_cache(cal_dir)
    raw_split = _eval_split_per_cell(scan_match, base_pg, base_manifest, cfg)
    cal_split = _eval_split_per_cell(scan_match, cal_pg2, cal_manifest2, cfg)

    report = {
        "bounds": bounds,
        "sectors_total": len(sector_groups),
        "sectors_active_ge30_train": len(active_specs),
        "sectors_geometry_tuned": tuned_sectors,
        "cells_power_tuned": len(power_deltas),
        "raw_baseline_split": raw_split,
        "calibrated_split": cal_split,
    }
    _atomic_write_json(cal_dir / "calibration_report.json", report)

    print("\n" + "=" * 75)
    print("CALIBRATION TRAIN vs. 30% SPATIAL HOLDOUT COMPARISON (Per-cell_id)")
    print("=" * 75)
    def _fmt(v: float | None, spec: str = ".2f") -> str:
        return format(float(v), spec) if v is not None else "N/A"

    for split in ("train", "holdout"):
        rm = raw_split[split]
        cm = cal_split[split]
        d_mae = (
            f"{cm['mae_db'] - rm['mae_db']:+.2f}"
            if cm["mae_db"] is not None and rm["mae_db"] is not None
            else "N/A"
        )
        print(
            f"  {split.upper():7s} | RAW: MAE={_fmt(rm['mae_db'])} dB, Bias={_fmt(rm['bias_db'], '+.2f')} dB, R={_fmt(rm['correlation'], '.3f')} "
            f"-> CAL: MAE={_fmt(cm['mae_db'])} dB, Bias={_fmt(cm['bias_db'], '+.2f')} dB, R={_fmt(cm['correlation'], '.3f')} "
            f"(dMAE={d_mae} dB)"
        )
    return report


if __name__ == "__main__":
    run_calibration()
