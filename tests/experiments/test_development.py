"""Unit, anti-leakage, bounds, and CPU-import tests for W1-05 fit-only development baseline."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.experiments.runs import TrialSpec, create_trial, hash_cell_table
from src.experiments.splits import (
    assign_spatial_train_mask as splits_assign_mask,
    make_dev_views,
    make_splits,
)
from src.kpi_engine import local_xy_to_grid_rc
from src.rf_model import earfcn_to_band_info, path_gain_to_rsrp_dbm

EARFCNS: tuple[int, ...] = (6250, 1700, 1871, 2850)


# ---------------------------------------------------------------------------
# Synthetic 4-EARFCN fixture builders (pure CPU, deterministic)
# ---------------------------------------------------------------------------


def _make_base_cfg(tmp_path: Path, eval_half_m: float = 400.0, cell_size_m: float = 10.0) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["domain"]["eval_half_m"] = float(eval_half_m)
    cfg["domain"]["sim_half_m"] = float(eval_half_m * 2.0)
    cfg["domain"]["cell_size_m"] = float(cell_size_m)
    cfg["rf"]["earfcns"] = list(EARFCNS)
    cfg["rf"]["feeder_loss_db"] = 0.0
    cfg["validation"]["min_measured_rsrp_dbm"] = -125.0
    cfg["validation"]["min_simulated_rsrp_dbm"] = -135.0
    cfg["validation"]["exclude_indoor_gnss"] = True
    cfg["scene"]["tx_roof_clearance_m"] = 1.5

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    cal_dir = tmp_path / "protected_calibrated"
    cal_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    n_cells = int(round((2.0 * eval_half_m) / cell_size_m))
    outdoor_mask = np.ones((n_cells, n_cells), dtype=bool)
    np.save(proc_dir / "outdoor_mask_2km.npy", outdoor_mask)

    cfg["paths"] = dict(cfg["paths"])
    cfg["paths"]["processed_dir"] = proc_dir
    cfg["paths"]["cells_parquet"] = proc_dir / "opA_cells_4km.parquet"
    cfg["paths"]["scanner_parquet"] = proc_dir / "opA_scanner_4km.parquet"
    cfg["paths"]["outdoor_mask_npy"] = proc_dir / "outdoor_mask_2km.npy"
    cfg["paths"]["calibrated_dir"] = cal_dir
    cfg["paths"]["runs_dir"] = runs_dir
    cfg["paths"]["outputs_dir"] = tmp_path / "outputs"
    return cfg


def _build_synthetic_cells() -> pd.DataFrame:
    """Create 2 sectors (eNB 100 az=60, eNB 200 az=210), each carrying all 4 EARFCNs (8 cells)."""
    rows: list[dict[str, Any]] = []
    sectors = [
        # enb_id, sector_id, local_x, local_y, az, height_m, terrain_z, etilt, mtilt, rs_power
        (100, 1, -120.0, -80.0, 60.0, 22.0, 10.0, 4.0, 2.0, 18.0),
        (200, 1, 140.0, 110.0, 210.0, 25.0, 12.0, 6.0, 2.0, 18.0),
    ]
    cid = 1000
    for enb_id, sec_id, lx, ly, az, h_m, tz, etilt, mtilt, rsp in sectors:
        for ch_idx, ch in enumerate(EARFCNS):
            cid += 1
            rows.append(
                {
                    "enb_id": int(enb_id),
                    "sector_id": int(sec_id),
                    "cell_id": int(cid),
                    "pci": int(10 + cid % 500),
                    "channel_number": int(ch),
                    "local_x": float(lx),
                    "local_y": float(ly),
                    "in_2km": True,
                    "azimuth_deg": float(az),
                    "height_m": float(h_m),
                    "terrain_z": float(tz),
                    "tx_z_m": float(tz + h_m),
                    "electrical_tilt_deg": float(etilt),
                    "mechanical_tilt_deg": float(mtilt),
                    "total_tilt_deg": float(etilt + mtilt),
                    "rs_power_dbm": float(rsp),
                }
            )
    return pd.DataFrame(rows)


def _true_pg_for_cell(
    cell_row: pd.Series | dict[str, Any],
    grid_shape: tuple[int, int],
    eval_half_m: float,
    cell_size_m: float,
    *,
    true_offsets: dict[tuple[int, float], tuple[float, float, float]],
) -> np.ndarray:
    """Smooth analytical path-gain field peaking when cell matches sector's true geometry."""
    ny, nx = grid_shape
    xs = -eval_half_m + (np.arange(nx, dtype=np.float64) + 0.5) * cell_size_m
    ys = -eval_half_m + (np.arange(ny, dtype=np.float64) + 0.5) * cell_size_m
    xx, yy = np.meshgrid(xs, ys)

    tx_x = float(cell_row["local_x"])
    tx_y = float(cell_row["local_y"])
    dist = np.hypot(xx - tx_x, yy - tx_y) + 25.0

    # Base free-space-like decay in dB: -75 - 20*log10(dist/50)
    base_pg_db = -95.0 - 15.0 * np.log10(dist / 50.0)

    # Geometry mismatch penalty relative to sector's hidden true parameters
    enb_id = int(cell_row["enb_id"])
    raw_az = float(cell_row.get("raw_azimuth_deg", cell_row["azimuth_deg"]))
    t_az, t_h, t_et = true_offsets.get((enb_id, raw_az), (0.0, 0.0, 0.0))

    cur_az = float(cell_row["azimuth_deg"])
    target_az = (raw_az + t_az) % 360.0
    d_az = ((cur_az - target_az + 180.0) % 360.0) - 180.0

    raw_h = float(cell_row.get("raw_height_m", cell_row["height_m"]))
    d_h = float(cell_row["height_m"]) - (raw_h + t_h)

    raw_et = float(cell_row.get("raw_electrical_tilt_deg", cell_row["electrical_tilt_deg"]))
    d_et = float(cell_row["electrical_tilt_deg"]) - (raw_et + t_et)

    # Directional + height + tilt mismatch shifts predicted PG away from true PG
    mismatch_db = 0.25 * abs(d_az) + 0.6 * abs(d_h) + 0.5 * abs(d_et)
    pg_db = base_pg_db - mismatch_db
    return (10.0 ** (pg_db / 10.0)).astype(np.float32)


def _make_synthetic_dataset(
    tmp_path: Path,
    *,
    true_offsets: dict[tuple[int, float], tuple[float, float, float]] | None = None,
    power_bias_by_cell: dict[int, float] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[tuple[int, float], tuple[float, float, float]]]:
    """Create a complete synthetic 4-EARFCN dataset spanning multiple 200 m blocks (fit, val, outer_holdout)."""
    cfg = _make_base_cfg(tmp_path, eval_half_m=400.0, cell_size_m=10.0)
    cells_df = _build_synthetic_cells()
    cells_df.to_parquet(cfg["paths"]["cells_parquet"], index=False)

    if true_offsets is None:
        true_offsets = {
            (100, 60.0): (10.0, 2.0, -2.0),
            (200, 210.0): (-15.0, -2.0, 2.0),
        }
    if power_bias_by_cell is None:
        # True measured RSRP = sim_rsrp(true_geom) + power_bias_by_cell[cid]
        # So train_bias = sim - meas = -power_bias -> Stage C applies delta_p = clip(power_bias, -2, +2)
        power_bias_by_cell = {
            1001: 1.5,
            1002: -1.2,
            1003: 3.5,   # clips to +2.0 dB
            1004: -4.0,  # clips to -2.0 dB
            1005: 0.8,
            1006: -0.9,
            1007: 1.1,
            1008: -1.6,
        }

    eval_half = float(cfg["domain"]["eval_half_m"])
    cell_size = float(cfg["domain"]["cell_size_m"])
    n_cells = int(round((2.0 * eval_half) / cell_size))

    # Dense grid of points across [-380, 380] so spatial_block (50m outer, 200m inner)
    # has plenty of fit, val, and outer_holdout blocks across all 4 EARFCNs.
    coords: list[tuple[float, float]] = []
    for gx in range(-375, 380, 50):
        for gy in range(-375, 380, 50):
            coords.append((float(gx), float(gy)))

    scan_rows: list[dict[str, Any]] = []
    for _, cell in cells_df.iterrows():
        cid = int(cell["cell_id"])
        ch = int(cell["channel_number"])
        # Compute ground-truth PG at the true sector parameters
        true_cell = cell.copy()
        t_az, t_h, t_et = true_offsets.get((int(cell["enb_id"]), float(cell["azimuth_deg"])), (0.0, 0.0, 0.0))
        true_cell["raw_azimuth_deg"] = float(cell["azimuth_deg"])
        true_cell["raw_height_m"] = float(cell["height_m"])
        true_cell["raw_electrical_tilt_deg"] = float(cell["electrical_tilt_deg"])
        true_cell["azimuth_deg"] = (float(cell["azimuth_deg"]) + t_az) % 360.0
        true_cell["height_m"] = float(cell["height_m"]) + t_h
        true_cell["electrical_tilt_deg"] = float(cell["electrical_tilt_deg"]) + t_et

        pg_true = _true_pg_for_cell(
            true_cell, (n_cells, n_cells), eval_half, cell_size, true_offsets=true_offsets
        )
        p_bias = float(power_bias_by_cell.get(cid, 0.0))

        for lx, ly in coords:
            rr, cc = local_xy_to_grid_rc(np.array([lx]), np.array([ly]), eval_half, cell_size, n_cells)
            pg_val = float(pg_true[int(rr[0]), int(cc[0])])
            meas_rsrp = float(
                path_gain_to_rsrp_dbm(np.array([pg_val]), float(cell["rs_power_dbm"]) + p_bias)[0]
            )
            scan_rows.append(
                {
                    "cell_id": cid,
                    "channel_number": ch,
                    "local_x": lx,
                    "local_y": ly,
                    "rsrp_dbm": meas_rsrp,
                    "in_2km": True,
                    "in_sim_cells": True,
                    "is_indoor_gnss": False,
                }
            )

    scanner_df = pd.DataFrame(scan_rows)
    scanner_df.to_parquet(cfg["paths"]["scanner_parquet"], index=False)
    return cfg, cells_df, scanner_df, true_offsets


def _make_fake_hooks(
    true_offsets: dict[tuple[int, float], tuple[float, float, float]],
    *,
    tracer_log: list[dict[str, Any]] | None = None,
    sim_log: list[dict[str, Any]] | None = None,
    force_dh_neg_best: bool = False,
):
    """Build deterministic pure-CPU `stage_tracer` and `full_simulator` callables."""
    from src.calibrate import _score_sector_candidates

    def stage_tracer(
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
        if tracer_log is not None:
            tracer_log.append(
                {
                    "stage_tag": stage_tag,
                    "rt_search": dict(rt_search),
                    "n_sectors": len(sector_specs),
                    "sector_keys": [(int(s["enb_id"]), float(s["az_deg"])) for s in sector_specs],
                    "candidates_by_sec": [list(c) for c in candidates_by_sec],
                }
            )
        dom = cfg["domain"]
        eval_half = float(dom["eval_half_m"])
        cell_size = float(dom["cell_size_m"])
        n_cells = int(round((2.0 * eval_half) / cell_size))

        all_res: list[list[dict[str, Any]]] = []
        for spec, cands in zip(sector_specs, candidates_by_sec):
            rep_row = spec["rep_row"]
            pg_list: list[np.ndarray] = []
            for d_az, d_h, d_et in cands:
                rc = rep_row.to_dict()
                rc["raw_azimuth_deg"] = float(rep_row["azimuth_deg"])
                rc["raw_height_m"] = float(rep_row["height_m"])
                rc["raw_electrical_tilt_deg"] = float(rep_row["electrical_tilt_deg"])
                rc["azimuth_deg"] = (float(rep_row["azimuth_deg"]) + float(d_az)) % 360.0
                rc["height_m"] = float(rep_row["height_m"]) + float(d_h)
                rc["tx_z_m"] = float(rep_row["tx_z_m"]) + float(d_h)
                rc["electrical_tilt_deg"] = float(rep_row["electrical_tilt_deg"]) + float(d_et)
                rc["total_tilt_deg"] = rc["electrical_tilt_deg"] + float(rep_row["mechanical_tilt_deg"])
                eff_offsets = dict(true_offsets)
                if force_dh_neg_best:
                    key = (int(rep_row["enb_id"]), float(rep_row["azimuth_deg"]))
                    az_t, _, et_t = eff_offsets.get(key, (0.0, 0.0, 0.0))
                    eff_offsets[key] = (az_t, -2.0, et_t)
                pg_list.append(
                    _true_pg_for_cell(
                        rc, (n_cells, n_cells), eval_half, cell_size, true_offsets=eff_offsets
                    )
                )
            pg_slice = np.stack(pg_list, axis=0)
            all_res.append(
                _score_sector_candidates(
                    pg_slice,
                    cands,
                    float(rep_row["rs_power_dbm"]),
                    spec["scan_rows"],
                    spec["scan_cols"],
                    spec["scan_meas"],
                    min_meas,
                    min_sim,
                    feeder_loss,
                )
            )
        return all_res

    def full_simulator(
        cfg: dict[str, Any],
        save_dir: Path,
        cells_df_override: pd.DataFrame,
    ) -> dict[str, Any]:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dom = cfg["domain"]
        eval_half = float(dom["eval_half_m"])
        cell_size = float(dom["cell_size_m"])
        n_cells = int(round((2.0 * eval_half) / cell_size))
        feeder_loss_db = float(cfg["rf"].get("feeder_loss_db", 0.0))
        outdoor_mask = np.load(cfg["paths"]["outdoor_mask_npy"])

        manifest_frames: list[pd.DataFrame] = []
        earfcn_summaries: list[dict[str, Any]] = []
        for earfcn in [int(e) for e in cfg["rf"]["earfcns"]]:
            band_name, band_label, freq_hz = earfcn_to_band_info(earfcn)
            sub_df = cells_df_override[cells_df_override["channel_number"] == earfcn].reset_index(drop=True)
            if len(sub_df) == 0:
                continue
            pg_stack = np.stack(
                [
                    _true_pg_for_cell(
                        r, (n_cells, n_cells), eval_half, cell_size, true_offsets=true_offsets
                    )
                    for _, r in sub_df.iterrows()
                ],
                axis=0,
            ).astype(np.float32)
            np.save(out_dir / f"path_gain_earfcn_{earfcn}.npy", pg_stack)

            rsrp_cells = path_gain_to_rsrp_dbm(
                pg_stack,
                sub_df["rs_power_dbm"].to_numpy(dtype=np.float64),
                feeder_loss_db=feeder_loss_db,
            )
            best_rsrp = rsrp_cells.max(axis=0)
            out_rsrp = best_rsrp[outdoor_mask]
            out_pg = pg_stack.max(axis=0)[outdoor_mask]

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

            earfcn_summaries.append(
                {
                    "earfcn": earfcn,
                    "band_name": band_name,
                    "band_label": band_label,
                    "freq_hz": freq_hz,
                    "num_cells": int(len(sub_df)),
                    "shape": list(pg_stack.shape),
                    "runtime_s": 0.01,
                    "outdoor_hit_pct": float(100.0 * np.mean(out_pg > 0.0)),
                    "outdoor_best_rsrp_dbm": {
                        "min": float(out_rsrp.min()),
                        "median": float(np.median(out_rsrp)),
                        "mean": float(out_rsrp.mean()),
                        "max": float(out_rsrp.max()),
                    },
                }
            )

        manifest_df = pd.concat(manifest_frames, ignore_index=True) if manifest_frames else pd.DataFrame()
        manifest_df.to_parquet(out_dir / "tx_manifest.parquet", index=False)
        summary = {
            "total_cells": int(len(manifest_df)),
            "earfcns": earfcn_summaries,
            "output_dir": str(out_dir),
        }
        (out_dir / "sim_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if sim_log is not None:
            sim_log.append({"save_dir": str(out_dir), "n_cells": int(len(manifest_df))})
        return summary

    return stage_tracer, full_simulator


# ---------------------------------------------------------------------------
# 1. CPU-Only Import Test & Mask Parity
# ---------------------------------------------------------------------------


def test_cpu_only_import_blocks_gpu_libs() -> None:
    """Both src.calibrate and src.experiments.development must import cleanly without GPU libs."""
    repo_root = Path(__file__).resolve().parents[2]
    script = """
import sys

class _BlockGPU:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in {"mitsuba", "sionna", "drjit"}:
            raise ImportError(f"Blocked GPU library import: {fullname}")
        return None

sys.meta_path.insert(0, _BlockGPU())

import numpy as np
import src.calibrate as cal
import src.experiments.development as dev

mask = cal.assign_spatial_train_mask(np.array([-120.0, 0.0, 55.0]), np.array([10.0, -75.0, 200.0]))
assert mask.dtype == bool and len(mask) == 3
assert hasattr(dev, "FrozenCells")
assert hasattr(dev, "run_development")
print("CPU_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CPU import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CPU_IMPORT_OK" in proc.stdout


def test_assign_spatial_train_mask_parity_with_splits() -> None:
    """src.calibrate.assign_spatial_train_mask must match src.experiments.splits bit-for-bit."""
    from src.calibrate import assign_spatial_train_mask as cal_assign_mask

    rng = np.random.default_rng(12345)
    boundary_x = np.array([-1000.0, -50.01, -50.0, -49.99, -0.01, 0.0, 0.01, 49.99, 50.0, 50.01, 999.99])
    boundary_y = np.array([999.99, -50.0, -0.01, 0.0, 50.0, -100.0, -100.01, 150.0, -250.5, 312.4, -777.7])
    rand_x = rng.uniform(-2000.0, 2000.0, size=5000)
    rand_y = rng.uniform(-2000.0, 2000.0, size=5000)

    xs = np.concatenate([boundary_x, rand_x])
    ys = np.concatenate([boundary_y, rand_y])
    np.testing.assert_array_equal(cal_assign_mask(xs, ys), splits_assign_mask(xs, ys))


# ---------------------------------------------------------------------------
# 2. Mandatory Label-Poisoning Test (CRITICAL)
# ---------------------------------------------------------------------------


def test_label_poisoning_produces_bit_identical_frozen_cells_and_offsets(tmp_path: Path) -> None:
    """Corrupting val and outer_holdout labels (+999/-999 dB) must yield bit-identical frozen_cells & offsets."""
    from src.experiments.development import FrozenCells, run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_w105")
    fit_df, val_df = make_dev_views(split_df, scanner_df)

    # Confirm all 3 splits are populated across all 4 EARFCNs
    assert set(split_df["split"].unique()) == {"fit", "val", "outer_holdout"}
    assert set(fit_df["earfcn"].unique()) == set(EARFCNS)
    assert set(val_df["earfcn"].unique()) == set(EARFCNS)

    roof_map = {
        (float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) + 10.0
        for _, r in cells_df.iterrows()
    }
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    # Run 1: Clean scanner_parquet and clean val_rows
    out_clean = tmp_path / "dev_clean"
    res_clean = run_development(
        cfg,
        fit_df,
        "split_hash_abc123",
        out_dir=out_clean,
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
        val_rows=val_df,
        status_mode="FIXTURE",
    )
    assert isinstance(res_clean, FrozenCells)
    assert res_clean.status == "FIXTURE"
    assert res_clean.n_cells == len(cells_df)
    assert res_clean.n_sectors_calibrated >= 1
    assert res_clean.metrics_path is not None and res_clean.metrics_path.is_file()
    assert res_clean.reference_metrics is not None

    # Poison underlying scanner_parquet on disk for BOTH val and outer_holdout rows
    poisoned_scanner = scanner_df.copy()
    is_val = split_df["split"].to_numpy() == "val"
    is_outer = split_df["split"].to_numpy() == "outer_holdout"
    assert np.any(is_val) and np.any(is_outer)
    poisoned_scanner.loc[is_val, "rsrp_dbm"] = 999.0
    poisoned_scanner.loc[is_outer, "rsrp_dbm"] = -999.0
    poisoned_scanner.to_parquet(cfg["paths"]["scanner_parquet"], index=False)

    # Also poison val_rows passed to post-freeze scoring (must NEVER affect frozen_cells/offsets!)
    poisoned_val_df = val_df.copy()
    poisoned_val_df["rsrp_dbm"] = 999.0

    # Run 2: Poisoned scanner_parquet + poisoned val_rows
    out_poison = tmp_path / "dev_poison"
    res_poison = run_development(
        cfg,
        fit_df,
        "split_hash_abc123",
        out_dir=out_poison,
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
        val_rows=poisoned_val_df,
        status_mode="FIXTURE",
    )

    # CRITICAL ASSERTION: bit-for-bit identical frozen_cells.parquet and offsets.csv
    assert res_clean.cells_path.read_bytes() == res_poison.cells_path.read_bytes()
    assert res_clean.offsets_path.read_bytes() == res_poison.offsets_path.read_bytes()
    assert res_clean.cell_table_hash == res_poison.cell_table_hash
    assert res_clean.n_sectors_calibrated == res_poison.n_sectors_calibrated
    pd.testing.assert_frame_equal(
        pd.read_parquet(res_clean.cells_path),
        pd.read_parquet(res_poison.cells_path),
    )

    # Confirm post-freeze validation metrics DID respond to val_rows (proving val_rows was scored post-freeze)
    clean_mae = res_clean.reference_metrics["reference"]["equal_weighted"]["mae_db"]
    poison_mae = res_poison.reference_metrics["reference"]["equal_weighted"]["mae_db"]
    assert clean_mae is not None and poison_mae is not None
    assert abs(poison_mae - clean_mae) > 500.0


# ---------------------------------------------------------------------------
# 3. Leakage Rejection Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_split", ["val", "outer_holdout", "buffer_excluded", "external_region"])
def test_leakage_rejection_guard_rejects_non_fit_rows(tmp_path: Path, bad_split: str) -> None:
    """Passing even 1 non-'fit' row in fit_rows must raise ValueError immediately."""
    from src.calibrate import run_calibration
    from src.experiments.development import run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_leak")
    fit_df, _ = make_dev_views(split_df, scanner_df)

    contaminated = fit_df.copy()
    contaminated.loc[contaminated.index[0], "split"] = bad_split

    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    with pytest.raises(ValueError, match="fit"):
        run_development(
            cfg,
            contaminated,
            "split_hash_leak",
            out_dir=tmp_path / f"dev_{bad_split}",
            roof_z_override=roof_map,
            stage_tracer=stage_tracer,
            full_simulator=full_simulator,
        )

    with pytest.raises(ValueError, match="fit"):
        run_calibration(
            cfg,
            fit_scanner_df=contaminated,
            save_dir=tmp_path / f"cal_{bad_split}",
            suppress_validation=True,
            roof_z_override=roof_map,
            stage_tracer=stage_tracer,
            full_simulator=full_simulator,
        )


@pytest.mark.parametrize("bad_val_split", ["outer_holdout", "external_region", "fit"])
def test_val_rows_rejects_outer_holdout_or_fit(tmp_path: Path, bad_val_split: str) -> None:
    """Passing outer_holdout, external_region, or fit rows in val_rows must raise ValueError."""
    from src.experiments.development import run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_val_guard")
    fit_df, val_df = make_dev_views(split_df, scanner_df)

    bad_val = val_df.copy()
    bad_val.loc[bad_val.index[0], "split"] = bad_val_split

    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    with pytest.raises(ValueError):
        run_development(
            cfg,
            fit_df,
            "split_hash_val_guard",
            out_dir=tmp_path / f"dev_badval_{bad_val_split}",
            roof_z_override=roof_map,
            stage_tracer=stage_tracer,
            full_simulator=full_simulator,
            val_rows=bad_val,
        )


# ---------------------------------------------------------------------------
# 4. Suppress Validation & Never Overwrite outputs/calibrated/
# ---------------------------------------------------------------------------


def test_suppress_validation_and_protected_calibrated_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Development mode must never invoke run_validation/_eval_split_per_cell or touch outputs/calibrated/."""
    import src.calibrate as cal_mod
    from src.experiments.development import run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_suppress")
    fit_df, _ = make_dev_views(split_df, scanner_df)

    # Plant sentinel files inside protected calibrated_dir
    protected_dir = Path(cfg["paths"]["calibrated_dir"])
    sentinel_file = protected_dir / "sentinel.txt"
    sentinel_file.write_text("DO_NOT_TOUCH", encoding="utf-8")

    def _forbid_run_validation(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("run_validation MUST NOT be called in development mode!")

    def _forbid_eval_split(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_eval_split_per_cell MUST NOT be called in development mode!")

    monkeypatch.setattr(cal_mod, "run_validation", _forbid_run_validation)
    monkeypatch.setattr(cal_mod, "_eval_split_per_cell", _forbid_eval_split)

    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    out_dir = tmp_path / "isolated_dev"
    res = run_development(
        cfg,
        fit_df,
        "split_hash_suppress",
        out_dir=out_dir,
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
        status_mode="FIXTURE",
    )

    assert res.cells_path.is_file()
    assert res.offsets_path.is_file()
    assert res.metrics_path is None
    assert res.reference_metrics is None

    # Protected calibrated_dir is completely untouched
    assert list(protected_dir.iterdir()) == [sentinel_file]
    assert sentinel_file.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    # No full legacy validation or calibration holdout report written
    assert not (out_dir / "calibration_report.json").exists()
    assert not (out_dir / "calibration_work" / "calibration_report.json").exists()
    assert not (out_dir / "calibration_work" / "validation_report.json").exists()


# ---------------------------------------------------------------------------
# 5. Legacy Rules: 30-row sector, 10-valid-row power, 500k proxy, 1.5 m clearance, bounds
# ---------------------------------------------------------------------------


def test_legacy_thresholds_30_row_sector_10_row_power_and_500k_proxy(tmp_path: Path) -> None:
    """Enforce exact 30-row sector minimum, 10-valid-row power minimum, and 500k search proxy."""
    from src.experiments.development import run_development

    cfg = _make_base_cfg(tmp_path, eval_half_m=400.0, cell_size_m=10.0)
    cells_df = _build_synthetic_cells()
    cells_df.to_parquet(cfg["paths"]["cells_parquet"], index=False)

    true_offsets = {
        (100, 60.0): (15.0, 0.0, 0.0),  # Sector 100 will get only 29 fit rows -> MUST stay 0!
        (200, 210.0): (-15.0, 0.0, 0.0),  # Sector 200 will get 30 fit rows -> MUST tune!
    }

    eval_half = float(cfg["domain"]["eval_half_m"])
    cell_size = float(cfg["domain"]["cell_size_m"])
    n_cells = int(round((2.0 * eval_half) / cell_size))

    def _make_rows_for_cell(
        cell: pd.Series,
        n_rows: int,
        power_bias_db: float,
        row_id_prefix: str,
    ) -> list[dict[str, Any]]:
        true_cell = cell.copy()
        t_az, t_h, t_et = true_offsets[(int(cell["enb_id"]), float(cell["azimuth_deg"]))]
        true_cell["raw_azimuth_deg"] = float(cell["azimuth_deg"])
        true_cell["raw_height_m"] = float(cell["height_m"])
        true_cell["raw_electrical_tilt_deg"] = float(cell["electrical_tilt_deg"])
        true_cell["azimuth_deg"] = (float(cell["azimuth_deg"]) + t_az) % 360.0
        true_cell["height_m"] = float(cell["height_m"]) + t_h
        true_cell["electrical_tilt_deg"] = float(cell["electrical_tilt_deg"]) + t_et
        pg_true = _true_pg_for_cell(
            true_cell, (n_cells, n_cells), eval_half, cell_size, true_offsets=true_offsets
        )
        out: list[dict[str, Any]] = []
        for i in range(n_rows):
            lx = -200.0 + 10.0 * (i % 20)
            ly = -100.0 + 10.0 * (i // 20)
            rr, cc = local_xy_to_grid_rc(np.array([lx]), np.array([ly]), eval_half, cell_size, n_cells)
            pg_val = float(pg_true[int(rr[0]), int(cc[0])])
            meas = float(
                path_gain_to_rsrp_dbm(np.array([pg_val]), float(cell["rs_power_dbm"]) + power_bias_db)[0]
            )
            out.append(
                {
                    "row_id": f"{row_id_prefix}:{i}",
                    "cell_id": int(cell["cell_id"]),
                    "channel_number": int(cell["channel_number"]),
                    "earfcn": int(cell["channel_number"]),
                    "local_x": lx,
                    "local_y": ly,
                    "rsrp_dbm": meas,
                    "in_2km": True,
                    "in_sim_cells": True,
                    "is_indoor_gnss": False,
                    "split": "fit",
                }
            )
        return out

    rows: list[dict[str, Any]] = []
    # Sector 100: 29 total fit rows across its cells (cell 1001 gets 9 rows, cell 1002 gets 10, cell 1003 gets 10 -> total 29)
    # Wait: 9 + 10 + 10 = 29 < 30! So Sector 100 stays inactive in Stage A/B.
    # In Stage C: cell 1001 has 9 valid rows (< 10 -> delta_p == 0), cell 1002 has 10 valid rows (bias +5 -> clipped -2 or +2)!
    c1001 = cells_df[cells_df["cell_id"] == 1001].iloc[0]
    c1002 = cells_df[cells_df["cell_id"] == 1002].iloc[0]
    c1003 = cells_df[cells_df["cell_id"] == 1003].iloc[0]
    c1005 = cells_df[cells_df["cell_id"] == 1005].iloc[0]

    rows.extend(_make_rows_for_cell(c1001, 9, 4.0, "c1001"))    # 9 rows (<10 -> power delta MUST be 0)
    rows.extend(_make_rows_for_cell(c1002, 10, -8.0, "c1002"))  # 10 rows -> Stage C shift clipped to -2.0 dB
    rows.extend(_make_rows_for_cell(c1003, 10, 1.25, "c1003"))  # 10 rows -> Stage C shift clipped to +2.0 dB
    # Sector 200: 30 rows on cell 1005 (>= 30 -> MUST enter Stage A/B and tune!)
    rows.extend(_make_rows_for_cell(c1005, 30, 1.0, "c1005"))

    fit_df = pd.DataFrame(rows)
    fit_df.to_parquet(cfg["paths"]["scanner_parquet"], index=False)

    tracer_log: list[dict[str, Any]] = []
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets, tracer_log=tracer_log)
    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}

    res = run_development(
        cfg,
        fit_df,
        "split_hash_thresholds",
        out_dir=tmp_path / "dev_thresholds",
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
        status_mode="FIXTURE",
    )

    # Verify 500k search proxy across all 3 stages (a1, a2, b) and only Sector 200 active
    assert [entry["stage_tag"] for entry in tracer_log] == ["a1", "a2", "b"]
    for entry in tracer_log:
        assert entry["rt_search"]["samples_per_tx"] == 500_000
        assert entry["sector_keys"] == [(200, 210.0)]

    fitted = pd.read_parquet(res.cells_path).set_index("cell_id")
    # Sector 100 had 29 rows -> geometry deltas strictly 0
    assert float(fitted.loc[1001, "delta_azimuth_deg"]) == 0.0
    assert float(fitted.loc[1001, "delta_height_m"]) == 0.0
    assert float(fitted.loc[1001, "delta_electrical_tilt_deg"]) == 0.0
    # Sector 200 had 30 rows -> geometry tuned toward -15 deg
    assert float(fitted.loc[1005, "delta_azimuth_deg"]) == pytest.approx(-15.0, abs=1e-6)
    assert res.n_sectors_calibrated == 1

    # Stage C power rules:
    # cell 1001 had 9 valid rows -> delta_rs_power_dbm == 0.0
    assert float(fitted.loc[1001, "delta_rs_power_dbm"]) == 0.0
    # cell 1002 had 10 valid rows with strong negative bias -> clipped to -2.0 dB
    assert float(fitted.loc[1002, "delta_rs_power_dbm"]) == pytest.approx(-2.0, abs=1e-6)
    # cell 1005 was geometry-matched perfectly, bias=-1.0 (sim - meas = -1.0 -> delta_p = +1.0 dB)
    assert float(fitted.loc[1005, "delta_rs_power_dbm"]) == pytest.approx(1.0, abs=1e-4)


def test_rooftop_clearance_1_5m_and_mentor_bounds_enforced(tmp_path: Path) -> None:
    """Height candidate violating roof_z + 1.5m clearance must be excluded even if lower MAE."""
    from src.experiments.development import run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(
        tmp_path,
        true_offsets={
            (100, 60.0): (10.0, -2.0, -2.0),  # Wants -2m height, but roof blocks it!
            (200, 210.0): (-10.0, 2.0, 2.0),
        },
    )
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_roof")
    fit_df, _ = make_dev_views(split_df, scanner_df)

    # For eNB 100: tx_z_m = 32.0. Set roof_z = 30.0 -> 32.0 - 2.0 = 30.0 < 30.0 + 1.5 = 31.5 (FORBIDDEN!)
    # For eNB 200: tx_z_m = 37.0. Set roof_z = 25.0 -> 37.0 - 2.0 = 35.0 >= 26.5 (allowed)
    def roof_lookup_callable(df: pd.DataFrame) -> dict[tuple[int, float, float], float]:
        out: dict[tuple[int, float, float], float] = {}
        for _, r in df.iterrows():
            enb = int(r["enb_id"])
            out[(enb, float(r["local_x"]), float(r["local_y"]))] = 30.0 if enb == 100 else 25.0
        return out

    tracer_log: list[dict[str, Any]] = []
    stage_tracer, full_simulator = _make_fake_hooks(
        true_offsets, tracer_log=tracer_log, force_dh_neg_best=True
    )

    res = run_development(
        cfg,
        fit_df,
        "split_hash_roof",
        out_dir=tmp_path / "dev_roof",
        roof_z_override=roof_lookup_callable,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
        status_mode="FIXTURE",
    )

    stage_b = next(e for e in tracer_log if e["stage_tag"] == "b")
    idx_100 = stage_b["sector_keys"].index((100, 60.0))
    offered_dh_100 = {dh for (_, dh, _) in stage_b["candidates_by_sec"][idx_100]}
    assert -2.0 not in offered_dh_100
    assert 0.0 in offered_dh_100 and 2.0 in offered_dh_100

    fitted = pd.read_parquet(res.cells_path)
    sec100 = fitted[fitted["enb_id"] == 100]
    assert np.all(sec100["tx_z_m"] >= 30.0 + 1.5 - 1e-9)
    assert np.all(sec100["delta_height_m"] >= 0.0)

    # Verify all mentor bounds globally
    assert np.all(np.abs(fitted["delta_height_m"]) <= 2.0 + 1e-9)
    assert np.all(np.abs(fitted["delta_azimuth_deg"]) <= 25.0 + 1e-9)
    assert np.all(np.abs(fitted["delta_electrical_tilt_deg"]) <= 2.0 + 1e-9)
    assert np.all(np.abs(fitted["delta_rs_power_dbm"]) <= 2.0 + 1e-9)
    assert np.all(fitted["electrical_tilt_deg"] >= -1e-9)


# ---------------------------------------------------------------------------
# 6. Post-Power Manifest Parity & KPI / RSRP Recomputation
# ---------------------------------------------------------------------------


def test_post_power_manifest_parity_and_kpi_recomputation(tmp_path: Path) -> None:
    """Manifest & frozen_cells must agree on post-power rs_power_dbm and recompute outdoor RSRP/KPIs."""
    from src.experiments.development import run_development

    # Uniform +1.5 dB power bias across all cells so Stage C shifts every cell by +1.5 dB
    uniform_bias = {cid: 1.5 for cid in range(1001, 1009)}
    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(
        tmp_path,
        true_offsets={(100, 60.0): (0.0, 0.0, 0.0), (200, 210.0): (0.0, 0.0, 0.0)},
        power_bias_by_cell=uniform_bias,
    )
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_power_kpi")
    fit_df, val_df = make_dev_views(split_df, scanner_df)

    # Record pre-Stage-C sim_summary outdoor median RSRP before calibration updates it
    pre_power_medians: dict[int, float] = {}
    stage_tracer, base_sim = _make_fake_hooks(true_offsets)

    def capturing_sim(cfg: dict[str, Any], save_dir: Path, cells_df_override: pd.DataFrame) -> dict[str, Any]:
        summary = base_sim(cfg=cfg, save_dir=save_dir, cells_df_override=cells_df_override)
        for entry in summary["earfcns"]:
            pre_power_medians[int(entry["earfcn"])] = float(entry["outdoor_best_rsrp_dbm"]["median"])
        return summary

    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    out_dir = tmp_path / "dev_power_kpi"
    res = run_development(
        cfg,
        fit_df,
        "split_hash_power_kpi",
        out_dir=out_dir,
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=capturing_sim,
        val_rows=val_df,
        status_mode="FIXTURE",
    )

    frozen = pd.read_parquet(res.cells_path)
    manifest = pd.read_parquet(out_dir / "calibration_work" / "tx_manifest.parquet")
    merged = frozen[["cell_id", "rs_power_dbm", "delta_rs_power_dbm"]].merge(
        manifest[["cell_id", "rs_power_dbm"]], on="cell_id", suffixes=("_cells", "_manifest")
    )
    assert len(merged) == len(frozen)
    np.testing.assert_allclose(merged["rs_power_dbm_cells"], merged["rs_power_dbm_manifest"], atol=1e-9)
    np.testing.assert_allclose(merged["delta_rs_power_dbm"], 1.5, atol=1e-4)

    # sim_summary.json MUST have been updated with post-Stage-C (+1.5 dB) outdoor RSRP!
    sim_summary = json.loads((out_dir / "calibration_work" / "sim_summary.json").read_text(encoding="utf-8"))
    for entry in sim_summary["earfcns"]:
        ch = int(entry["earfcn"])
        post_med = float(entry["outdoor_best_rsrp_dbm"]["median"])
        assert post_med == pytest.approx(pre_power_medians[ch] + 1.5, abs=1e-3)

    # Validation metrics on noiseless val_df must now show ~0 dB MAE (proving post-power RSRP used!)
    assert res.reference_metrics is not None
    assert res.reference_metrics["reference"]["equal_weighted"]["mae_db"] == pytest.approx(0.0, abs=1e-3)
    assert "post_power_kpis" in res.reference_metrics
    assert (out_dir / "config_snapshot.yaml").is_file()
    assert (out_dir / "support.csv").is_file()
    assert (out_dir / "predictions.parquet").is_file()


# ---------------------------------------------------------------------------
# 7. Join Integrity (channel_number == earfcn) & TrialContext Post-Freeze Order
# ---------------------------------------------------------------------------


def test_channel_number_earfcn_join_integrity_error(tmp_path: Path) -> None:
    """Mismatched channel_number vs earfcn (within fit_rows or against cells_df) must raise ValueError."""
    from src.experiments.development import run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_join")
    fit_df, _ = make_dev_views(split_df, scanner_df)

    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    # Case 1: channel_number != earfcn inside fit_df
    bad_internal = fit_df.copy()
    bad_internal.loc[bad_internal.index[0], "earfcn"] = 2850 if int(bad_internal.loc[bad_internal.index[0], "channel_number"]) != 2850 else 6250
    with pytest.raises(ValueError, match="channel_number"):
        run_development(
            cfg,
            bad_internal,
            "split_hash_join1",
            out_dir=tmp_path / "dev_join1",
            roof_z_override=roof_map,
            stage_tracer=stage_tracer,
            full_simulator=full_simulator,
        )

    # Case 2: fit_df channel_number disagrees with cells_df channel_number for same cell_id
    bad_cell_ch = fit_df.copy()
    orig_ch = int(bad_cell_ch.loc[bad_cell_ch.index[0], "channel_number"])
    wrong_ch = 2850 if orig_ch != 2850 else 6250
    bad_cell_ch.loc[bad_cell_ch.index[0], "channel_number"] = wrong_ch
    bad_cell_ch.loc[bad_cell_ch.index[0], "earfcn"] = wrong_ch
    with pytest.raises(ValueError, match="channel_number|earfcn"):
        run_development(
            cfg,
            bad_cell_ch,
            "split_hash_join2",
            out_dir=tmp_path / "dev_join2",
            roof_z_override=roof_map,
            stage_tracer=stage_tracer,
            full_simulator=full_simulator,
        )


def test_trial_context_integration_and_post_freeze_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation scorer must run strictly AFTER frozen_cells.parquet, offsets.csv, and config are persisted."""
    import src.experiments.development as dev_mod
    from src.experiments.metrics import score as real_score

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_order")
    fit_df, val_df = make_dev_views(split_df, scanner_df)

    # Create a real isolated TrialContext pointing to tmp_path/runs
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "scene.xml").write_text("<scene/>", encoding="utf-8")

    spec = TrialSpec(
        run_id="w105_dev_trial",
        base_cfg=cfg,
        runs_root=tmp_path / "runs",
        custom_scene_dir=scene_dir,
        custom_processed_dir=cfg["paths"]["processed_dir"],
        split_hash="split_hash_order",
    )
    ctx = create_trial(spec)

    observed_files_at_score_time: dict[str, bool] = {}

    def spy_score(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed_files_at_score_time["frozen_cells"] = (ctx.experiment_dir / "frozen_cells.parquet").is_file()
        observed_files_at_score_time["offsets"] = (ctx.experiment_dir / "offsets.csv").is_file()
        observed_files_at_score_time["config"] = (ctx.experiment_dir / "config_snapshot.yaml").is_file()
        return real_score(*args, **kwargs)

    monkeypatch.setattr(dev_mod, "score", spy_score)

    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    res = dev_mod.run_development(
        ctx.cfg,
        fit_df,
        "split_hash_order",
        trial_ctx=ctx,
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
        val_rows=val_df,
        status_mode="FIXTURE",
    )

    assert observed_files_at_score_time == {
        "frozen_cells": True,
        "offsets": True,
        "config": True,
    }
    assert res.cell_table_hash == hash_cell_table(res.cells_path)
    assert ctx.manifest["cell_table_hash"] == res.cell_table_hash
    assert ctx.manifest["split_hash"] == "split_hash_order"
    assert res.metrics_path is not None and res.metrics_path.is_file()
    events = ctx.read_events()
    event_names = [e.get("event") for e in events]
    assert "development_frozen" in event_names
    assert "development_scored" in event_names


def test_default_legacy_run_calibration_path_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default run_calibration(cfg) path (fit_scanner_df=None, suppress_validation=False) remains backward-compatible."""
    import src.calibrate as cal_mod

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    base_dir = tmp_path / "baseline"
    cfg["paths"]["baseline_dir"] = base_dir

    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)
    # Seed baseline cache so legacy raw_split comparison works without GPU
    full_simulator(cfg=cfg, save_dir=base_dir, cells_df_override=cells_df)

    val_called: list[Path] = []

    def fake_run_validation(cfg: dict[str, Any], sim_dir: Path, generate_plots: bool = True) -> dict[str, Any]:
        val_called.append(Path(sim_dir))
        return {"ok": True}

    monkeypatch.setattr(cal_mod, "run_validation", fake_run_validation)
    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}

    report = cal_mod.run_calibration(
        cfg,
        roof_z_override=roof_map,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
    )

    assert len(val_called) == 1
    assert val_called[0] == Path(cfg["paths"]["calibrated_dir"])
    assert "raw_baseline_split" in report
    assert "calibrated_split" in report
    assert (Path(cfg["paths"]["calibrated_dir"]) / "calibration_report.json").is_file()
    assert (Path(cfg["paths"]["calibrated_dir"]) / "calibrated_cells_4km.parquet").is_file()


def test_development_guards_invalid_args_and_protected_dir(tmp_path: Path) -> None:
    """run_development rejects invalid status_mode, empty split_hash, and writing into calibrated_dir."""
    from src.experiments.development import run_development

    cfg, cells_df, scanner_df, true_offsets = _make_synthetic_dataset(tmp_path)
    split_df = make_splits(scanner_df, cfg, seed=42, source_digest="synth_guards")
    fit_df, _ = make_dev_views(split_df, scanner_df)
    roof_map = {(float(r["local_x"]), float(r["local_y"])): float(r["terrain_z"]) for _, r in cells_df.iterrows()}
    stage_tracer, full_simulator = _make_fake_hooks(true_offsets)

    with pytest.raises(ValueError, match="status_mode"):
        run_development(cfg, fit_df, "hash_ok", out_dir=tmp_path / "d1", status_mode="INVALID")

    with pytest.raises(ValueError, match="split_hash"):
        run_development(cfg, fit_df, "   ", out_dir=tmp_path / "d2", status_mode="FIXTURE")

    with pytest.raises(ValueError, match="protected"):
        run_development(
            cfg,
            fit_df,
            "hash_ok",
            out_dir=Path(cfg["paths"]["calibrated_dir"]),
            roof_z_override=roof_map,
            stage_tracer=stage_tracer,
            full_simulator=full_simulator,
            status_mode="FIXTURE",
        )



def test_review_require_explicit_views_and_complete_manifest(tmp_path):
    from src.calibrate import run_calibration
    from src.experiments.development import _guard_fit_rows, _guard_val_rows, _verify_manifest_power_parity
    cfg, cells, scanner, _ = _make_synthetic_dataset(tmp_path)
    with pytest.raises(ValueError):
        _guard_fit_rows(scanner)
    with pytest.raises(ValueError):
        _guard_val_rows(scanner, scanner)
    with pytest.raises(ValueError):
        run_calibration(cfg, fit_scanner_df=scanner.assign(split="fit"))
    partial = cells.iloc[:1].assign(earfcn=lambda d: d.channel_number)
    path = tmp_path / "manifest.parquet"
    for invalid in [partial, pd.concat([partial, partial])]:
        invalid.to_parquet(path)
        with pytest.raises(ValueError):
            _verify_manifest_power_parity(cells, path)
