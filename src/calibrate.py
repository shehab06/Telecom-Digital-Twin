"""Mentor-bounded parameter calibration with spatial train/holdout validation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mitsuba as mi
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.kpi_engine import load_simulation_cache, local_xy_to_grid_rc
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


def run_calibration(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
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

    cal_dir = paths["calibrated_dir"]
    cal_dir.mkdir(parents=True, exist_ok=True)
    search_batch_size = max(8, min(96, int(96 * 40_000 / max(1, n_cells * n_cells))))

    cells_df = pd.read_parquet(paths["cells_parquet"])
    scan_df = pd.read_parquet(paths["scanner_parquet"])
    scan_match = scan_df[scan_df["in_2km"] & scan_df["in_sim_cells"]].copy()
    if bool(val_cfg["exclude_indoor_gnss"]):
        scan_match = scan_match[~scan_match["is_indoor_gnss"]].copy()
    scan_match["is_train"] = assign_spatial_train_mask(scan_match["local_x"], scan_match["local_y"])

    s_row, s_col = local_xy_to_grid_rc(
        scan_match["local_x"].to_numpy(), scan_match["local_y"].to_numpy(), eval_half, cell_size, n_cells
    )
    scan_match["grid_row"] = s_row
    scan_match["grid_col"] = s_col

    cell_sec_map = cells_df[["cell_id", "enb_id", "azimuth_deg"]].rename(
        columns={"enb_id": "tx_enb_id", "azimuth_deg": "tx_azimuth_deg"}
    )
    scan_train = scan_match[scan_match["is_train"]].merge(cell_sec_map, on="cell_id", how="inner")

    print("=" * 75, flush=True)
    print("PHASE 5: MENTOR-BOUNDED CALIBRATION", flush=True)
    print(f"Bounds: height ±{b_height}m | azimuth ±{b_az}° | RS power ±{b_power} dBm | etilt ±{b_etilt}°", flush=True)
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
    roof_z_cache: dict[tuple[float, float], float] = {}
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

    if active_specs:
        # Stage A1: Coarse azimuth sweep across all active sectors (batched per EARFCN)
        coarse_az = [-b_az, -15.0, -5.0, 0.0, 5.0, 15.0, b_az]
        cands_a1 = [[(d_az, 0.0, 0.0) for d_az in coarse_az] for _ in active_specs]
        res_a1_all = _trace_and_score_stage(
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
        res_a2_all = _trace_and_score_stage(
            cfg, cal_dir, "a2", active_specs, cands_a2, rt_search, min_meas, min_sim, feeder_loss, batch_size=search_batch_size
        )
        cands_b: list[list[tuple[float, float, float]]] = []
        for spec, base_r, best_a1, res_a2 in zip(active_specs, base_res_all, best_a1_all, res_a2_all):
            best_a2 = _pick_best_candidate(res_a2, base_r["hit_pct"] - 5.0) or best_a1
            best_az = best_a2["delta_az"]
            rep_row = spec["rep_row"]
            roof_z = roof_z_cache[(float(rep_row["local_x"]), float(rep_row["local_y"]))]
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
        res_b_all = _trace_and_score_stage(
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

    # Full-fidelity calibrated ray trace into outputs/calibrated/
    run_simulation(cfg=cfg, save_dir=cal_dir, cells_df_override=cal_cells)

    # Stage C: Per-cell bounded RS power calibration (+-2.0 dBm) using train split only
    cal_pg, cal_manifest = load_simulation_cache(cal_dir)
    scan_train_all = scan_match[scan_match["is_train"]].merge(
        cal_manifest[["cell_id", "earfcn", "slice_idx", "rs_power_dbm"]], on="cell_id", how="inner"
    )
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

    cal_manifest["rs_power_dbm"] = cal_manifest["cell_id"].map(
        dict(zip(cal_cells["cell_id"], cal_cells["rs_power_dbm"]))
    )
    cal_manifest.to_parquet(cal_dir / "tx_manifest.parquet", index=False)
    cal_cells.to_parquet(cal_dir / "calibrated_cells_4km.parquet", index=False)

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
    cal_cells[offset_cols].to_csv(cal_dir / "calibration_offsets.csv", index=False)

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
    with (cal_dir / "calibration_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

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
