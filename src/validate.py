"""Two-tier validation against Operator A scanner and phone drive-test measurements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.kpi_engine import (
    compute_composite_kpis,
    load_simulation_cache,
    local_xy_to_grid_rc,
)
from src.plots import generate_all_plots
from src.rf_model import earfcn_to_band_info, path_gain_to_rsrp_dbm


def compute_error_metrics(meas: np.ndarray, sim: np.ndarray) -> dict[str, Any]:
    """Compute MAE, RMSE, bias, Pearson R, and error percentiles on paired dBm arrays."""
    meas = np.asarray(meas, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    n = int(len(meas))
    if n == 0:
        return {
            "count": 0,
            "mae_db": None,
            "rmse_db": None,
            "bias_db": None,
            "correlation": None,
            "pct_within_6db": None,
            "pct_within_10db": None,
            "p50_abs_err_db": None,
            "p90_abs_err_db": None,
        }

    err = sim - meas
    abs_err = np.abs(err)
    corr = float(np.corrcoef(meas, sim)[0, 1]) if n > 1 and np.std(meas) > 0 and np.std(sim) > 0 else 0.0
    return {
        "count": n,
        "mae_db": float(np.mean(abs_err)),
        "rmse_db": float(np.sqrt(np.mean(err**2))),
        "bias_db": float(np.mean(err)),
        "correlation": corr,
        "pct_within_6db": float(100.0 * np.mean(abs_err <= 6.0)),
        "pct_within_10db": float(100.0 * np.mean(abs_err <= 10.0)),
        "p50_abs_err_db": float(np.percentile(abs_err, 50)),
        "p90_abs_err_db": float(np.percentile(abs_err, 90)),
    }


def evaluate_per_cell_id(
    scanner_df: pd.DataFrame,
    pg_by_earfcn: dict[int, np.ndarray],
    manifest_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]:
    """Tier 1 validation: match simulated cell_id RSRP directly against scanner cell_id logs."""
    dom = cfg["domain"]
    val_cfg = cfg["validation"]
    feeder_loss_db = float(cfg["rf"].get("feeder_loss_db", 0.0))
    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    n_cells = int(round((2.0 * eval_half) / cell_size))

    df = scanner_df[scanner_df["in_2km"] & scanner_df["in_sim_cells"]].copy()
    if bool(val_cfg["exclude_indoor_gnss"]):
        df = df[~df["is_indoor_gnss"]].copy()

    cell_lookup = manifest_df[
        ["cell_id", "earfcn", "slice_idx", "enb_id", "azimuth_deg", "rs_power_dbm", "in_2km"]
    ].rename(columns={"in_2km": "tx_in_2km", "azimuth_deg": "tx_azimuth_deg"})
    merged = df.merge(cell_lookup, on="cell_id", how="inner")

    row, col = local_xy_to_grid_rc(
        merged["local_x"].to_numpy(),
        merged["local_y"].to_numpy(),
        eval_half,
        cell_size,
        n_cells,
    )
    merged["grid_row"] = row
    merged["grid_col"] = col

    sim_pg = np.zeros(len(merged), dtype=np.float64)
    for ch, idx_arr in merged.groupby("earfcn").groups.items():
        pos = merged.index.get_indexer(idx_arr)
        pg_stack = pg_by_earfcn[int(ch)]
        s_idx = merged.loc[idx_arr, "slice_idx"].to_numpy(dtype=np.int64)
        rr = merged.loc[idx_arr, "grid_row"].to_numpy(dtype=np.int64)
        cc = merged.loc[idx_arr, "grid_col"].to_numpy(dtype=np.int64)
        sim_pg[pos] = pg_stack[s_idx, rr, cc]

    merged["sim_pg"] = sim_pg
    merged["has_hit"] = sim_pg > 0.0
    merged["sim_rsrp_dbm"] = path_gain_to_rsrp_dbm(
        sim_pg,
        merged["rs_power_dbm"].to_numpy(dtype=np.float64),
        feeder_loss_db=feeder_loss_db,
    )

    min_meas = float(val_cfg["min_measured_rsrp_dbm"])
    min_sim = float(val_cfg["min_simulated_rsrp_dbm"])
    valid_mask = (
        merged["has_hit"]
        & (merged["rsrp_dbm"] >= min_meas)
        & (merged["sim_rsrp_dbm"] >= min_sim)
    )
    merged["valid_pair"] = valid_mask

    valid_df = merged[valid_mask]
    overall_metrics = compute_error_metrics(
        valid_df["rsrp_dbm"].to_numpy(),
        valid_df["sim_rsrp_dbm"].to_numpy(),
    )

    per_earfcn: dict[str, Any] = {}
    for ch, grp in merged.groupby("earfcn"):
        b_name, b_lbl, f_hz = earfcn_to_band_info(int(ch))
        v_grp = grp[grp["valid_pair"]]
        per_earfcn[str(int(ch))] = {
            "earfcn": int(ch),
            "band_name": b_name,
            "freq_mhz": float(f_hz / 1e6),
            "matched_rows": int(len(grp)),
            "sim_hit_pct": float(100.0 * grp["has_hit"].mean()),
            "metrics": compute_error_metrics(
                v_grp["rsrp_dbm"].to_numpy(),
                v_grp["sim_rsrp_dbm"].to_numpy(),
            ),
        }

    sector_rows: list[dict[str, Any]] = []
    for (enb_id, az), grp in merged.groupby(["enb_id_y" if "enb_id_y" in merged else "enb_id", "tx_azimuth_deg"]):
        v_grp = grp[grp["valid_pair"]]
        m = compute_error_metrics(v_grp["rsrp_dbm"].to_numpy(), v_grp["sim_rsrp_dbm"].to_numpy())
        sector_rows.append(
            {
                "enb_id": int(enb_id),
                "azimuth_deg": float(az),
                "tx_in_2km": bool(grp["tx_in_2km"].iloc[0]),
                "n_samples": int(len(grp)),
                "hit_pct": float(100.0 * grp["has_hit"].mean()),
                "n_valid": int(m["count"]),
                "mae_db": m["mae_db"],
                "rmse_db": m["rmse_db"],
                "bias_db": m["bias_db"],
                "correlation": m["correlation"],
            }
        )
    sector_df = pd.DataFrame(sector_rows).sort_values(["enb_id", "azimuth_deg"]).reset_index(drop=True)

    summary = {
        "overall": {
            "matched_rows": int(len(merged)),
            "sim_hit_pct": float(100.0 * merged["has_hit"].mean()) if len(merged) else 0.0,
            "metrics": overall_metrics,
        },
        "by_earfcn": per_earfcn,
    }
    arrays = {
        "t1_meas": valid_df["rsrp_dbm"].to_numpy(dtype=np.float32),
        "t1_sim": valid_df["sim_rsrp_dbm"].to_numpy(dtype=np.float32),
        "t1_err": (valid_df["sim_rsrp_dbm"] - valid_df["rsrp_dbm"]).to_numpy(dtype=np.float32),
    }
    return summary, sector_df, arrays


def evaluate_best_server(
    meas_df: pd.DataFrame,
    rsrp_2km: np.ndarray,
    cfg: dict[str, Any],
    known_only: bool = False,
    loss_db: float = 0.0,
    group_by_loc: bool = True,
    with_spatial_breakdown: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Tier 2 validation: compare composite best-server RSRP against scanner or phone logs."""
    dom = cfg["domain"]
    val_cfg = cfg["validation"]
    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    n_cells = rsrp_2km.shape[0]

    df = meas_df[meas_df["in_2km"]].copy()
    if bool(val_cfg["exclude_indoor_gnss"]):
        df = df[~df["is_indoor_gnss"]].copy()
    if known_only:
        df = df[df["in_sim_cells"]].copy()

    if group_by_loc and len(df) > 0:
        df = (
            df.groupby(["latitude", "longitude"], as_index=False)
            .agg(rsrp_dbm=("rsrp_dbm", "max"), local_x=("local_x", "first"), local_y=("local_y", "first"))
        )

    row, col = local_xy_to_grid_rc(
        df["local_x"].to_numpy(),
        df["local_y"].to_numpy(),
        eval_half,
        cell_size,
        n_cells,
    )
    sim_vals = rsrp_2km[row, col] - float(loss_db)
    meas_vals = df["rsrp_dbm"].to_numpy(dtype=np.float64)

    min_meas = float(val_cfg["min_measured_rsrp_dbm"])
    min_sim = float(val_cfg["min_simulated_rsrp_dbm"])
    has_hit = np.isfinite(sim_vals)
    valid = has_hit & (meas_vals >= min_meas) & (sim_vals >= min_sim)

    m_valid = meas_vals[valid]
    s_valid = sim_vals[valid]
    metrics = compute_error_metrics(m_valid, s_valid)

    out: dict[str, Any] = {
        "total_points": int(len(df)),
        "sim_hit_pct": float(100.0 * np.mean(has_hit)) if len(df) else 0.0,
        "metrics": metrics,
    }

    arrays: dict[str, np.ndarray] = {
        "err": (s_valid - m_valid).astype(np.float32),
    }

    if with_spatial_breakdown and np.any(valid):
        r_valid = np.hypot(df["local_x"].to_numpy()[valid], df["local_y"].to_numpy()[valid])
        abs_err = np.abs(s_valid - m_valid)
        c_mask = r_valid <= 600.0
        e_mask = r_valid >= 800.0
        center_mae = float(np.mean(abs_err[c_mask])) if np.any(c_mask) else None
        edge_mae = float(np.mean(abs_err[e_mask])) if np.any(e_mask) else None
        out["center_mae_db"] = center_mae
        out["edge_mae_db"] = edge_mae
        out["edge_center_gap_db"] = (
            float(abs(edge_mae - center_mae)) if center_mae is not None and edge_mae is not None else None
        )

        diff_grid = np.full(rsrp_2km.shape, np.nan, dtype=np.float32)
        grid_df = (
            pd.DataFrame({"r": row[valid], "c": col[valid], "diff": s_valid - m_valid})
            .groupby(["r", "c"], as_index=False)["diff"]
            .mean()
        )
        diff_grid[grid_df["r"].to_numpy(), grid_df["c"].to_numpy()] = grid_df["diff"].to_numpy(dtype=np.float32)
        arrays["diff_grid"] = diff_grid

    return out, arrays


def run_validation(
    cfg: dict[str, Any] | None = None,
    sim_dir: Path | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Compute composite KPIs, run Tier 1 & Tier 2 validation, and write metrics & plots."""
    cfg = cfg or load_config()
    paths = cfg["paths"]
    target_dir = Path(sim_dir) if sim_dir is not None else paths["baseline_dir"]

    pg_by_earfcn, manifest_df = load_simulation_cache(target_dir)
    outdoor_mask = np.load(paths["outdoor_mask_npy"])
    scanner_df = pd.read_parquet(paths["scanner_parquet"])
    phone_df = pd.read_parquet(paths["phone_parquet"])
    towers_gdf = gpd.read_file(paths["towers_gpkg"])

    kpis = compute_composite_kpis(pg_by_earfcn, manifest_df, outdoor_mask, cfg["rf"])
    comp = kpis["composite"]

    np.save(target_dir / "composite_rsrp_2km.npy", comp["rsrp_dbm"])
    np.save(target_dir / "composite_sinr_2km.npy", comp["sinr_db"])
    np.save(target_dir / "serving_earfcn_2km.npy", comp["serving_earfcn"])
    np.save(target_dir / "serving_cell_id_2km.npy", comp["serving_cell_id"])

    t1_summary, sector_df, t1_arrays = evaluate_per_cell_id(scanner_df, pg_by_earfcn, manifest_df, cfg)
    sector_df.to_csv(target_dir / "per_sector_validation.csv", index=False)

    vehicle_loss = float(cfg["rf"]["vehicle_loss_db"])
    t2_scan_known, t2_sk_arr = evaluate_best_server(
        scanner_df, comp["rsrp_dbm"], cfg, known_only=True, loss_db=0.0, group_by_loc=True, with_spatial_breakdown=True
    )
    t2_scan_all, _ = evaluate_best_server(
        scanner_df, comp["rsrp_dbm"], cfg, known_only=False, loss_db=0.0, group_by_loc=True
    )
    t2_phone_known, t2_pk_arr = evaluate_best_server(
        phone_df, comp["rsrp_dbm"], cfg, known_only=True, loss_db=vehicle_loss, group_by_loc=False
    )
    t2_phone_all, _ = evaluate_best_server(
        phone_df, comp["rsrp_dbm"], cfg, known_only=False, loss_db=vehicle_loss, group_by_loc=False
    )

    val_results: dict[str, Any] = {
        "sim_dir": str(target_dir),
        "outdoor_kpis": {
            "composite": comp["stats"],
            "per_earfcn": {str(ch): v["stats"] for ch, v in kpis["per_earfcn"].items()},
        },
        "tier1_per_cell": t1_summary,
        "tier2_best_server": {
            "scanner_known_cells": t2_scan_known,
            "scanner_all_opA": t2_scan_all,
            "phone_known_cells": t2_phone_known,
            "phone_all_opA": t2_phone_all,
        },
    }

    metrics_path = target_dir / "validation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(val_results, f, indent=2)

    val_results["_arrays"] = {
        **t1_arrays,
        "t2_scan_err": t2_sk_arr["err"],
        "t2_phone_err": t2_pk_arr["err"],
        "scanner_best_known_diff_grid": t2_sk_arr["diff_grid"],
    }

    if generate_plots:
        plot_paths = generate_all_plots(
            cfg, target_dir, kpis, val_results, manifest_df, towers_gdf, outdoor_mask
        )
        print(f"Saved {len(plot_paths)} plots -> {target_dir}")

    _print_validation_report(val_results)
    return val_results


def _fmt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    return f"{format(float(val), fmt)}{suffix}" if val is not None else "N/A"


def _print_validation_report(val: dict[str, Any]) -> None:
    cs = val["outdoor_kpis"]["composite"]
    t1 = val["tier1_per_cell"]["overall"]
    t1_m = t1["metrics"]
    t2_sk = val["tier2_best_server"]["scanner_known_cells"]
    t2_sa = val["tier2_best_server"]["scanner_all_opA"]
    t2_pk = val["tier2_best_server"]["phone_known_cells"]

    print("\n" + "=" * 75)
    print(f"VALIDATION REPORT ({Path(val['sim_dir']).name})")
    print("=" * 75)
    print(
        f"Outdoor KPIs: hit={cs['outdoor_hit_pct']:.1f}% | "
        f"RSRP med={_fmt(cs['rsrp_median_dbm'], '.2f', ' dBm')}, mean={_fmt(cs['rsrp_mean_dbm'], '.2f', ' dBm')}, "
        f">= -95 dBm: {cs['pct_rsrp_ge_neg95']:.1f}% | "
        f"SINR mean={_fmt(cs['sinr_mean_db'], '.2f', ' dB')}, >=10 dB: {cs['pct_sinr_ge_10db']:.1f}%"
    )
    print(
        f"Tier 1 Per-cell_id Scanner: {t1['matched_rows']:,} rows, hit={t1['sim_hit_pct']:.1f}%, "
        f"valid={t1_m['count']:,} | MAE={_fmt(t1_m['mae_db'], '.2f', ' dB')}, RMSE={_fmt(t1_m['rmse_db'], '.2f', ' dB')}, "
        f"Bias={_fmt(t1_m['bias_db'], '+.2f', ' dB')}, R={_fmt(t1_m['correlation'], '.3f')}, <=6dB={_fmt(t1_m['pct_within_6db'], '.1f', '%')}"
    )
    for ch, info in val["tier1_per_cell"]["by_earfcn"].items():
        m = info["metrics"]
        print(
            f"  - EARFCN {ch} ({info['band_name']} {info['freq_mhz']:.1f} MHz): "
            f"hit={info['sim_hit_pct']:.1f}%, valid={m['count']:,} | "
            f"MAE={_fmt(m['mae_db'], '.2f', ' dB')}, Bias={_fmt(m['bias_db'], '+.2f', ' dB')}, R={_fmt(m['correlation'], '.3f')}"
        )
    print(
        f"Tier 2 Best-Server Scanner (known cells): {t2_sk['metrics']['count']:,} valid pts | "
        f"MAE={_fmt(t2_sk['metrics']['mae_db'], '.2f', ' dB')}, Bias={_fmt(t2_sk['metrics']['bias_db'], '+.2f', ' dB')}, "
        f"R={_fmt(t2_sk['metrics']['correlation'], '.3f')}, center/edge gap={_fmt(t2_sk.get('edge_center_gap_db'), '.2f', ' dB')}"
    )
    print(
        f"Tier 2 Best-Server Scanner (all Op-A):    {t2_sa['metrics']['count']:,} valid pts | "
        f"MAE={_fmt(t2_sa['metrics']['mae_db'], '.2f', ' dB')}, Bias={_fmt(t2_sa['metrics']['bias_db'], '+.2f', ' dB')}, "
        f"R={_fmt(t2_sa['metrics']['correlation'], '.3f')}"
    )
    print(
        f"Tier 2 Phone Known Cells (5dB car loss):  {t2_pk['metrics']['count']:,} valid pts | "
        f"MAE={_fmt(t2_pk['metrics']['mae_db'], '.2f', ' dB')}, Bias={_fmt(t2_pk['metrics']['bias_db'], '+.2f', ' dB')}, "
        f"R={_fmt(t2_pk['metrics']['correlation'], '.3f')}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate digital twin simulation against measurements.")
    parser.add_argument("--sim-dir", type=Path, default=None, help="Simulation directory (defaults to outputs/baseline).")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_validation(sim_dir=args.sim_dir, generate_plots=not args.no_plots)
