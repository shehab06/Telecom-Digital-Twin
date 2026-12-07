"""KPI engine: per-EARFCN co-channel SINR, composite best-server maps, and outdoor stats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def local_xy_to_grid_rc(
    local_x: np.ndarray | pd.Series,
    local_y: np.ndarray | pd.Series,
    eval_half_m: float,
    cell_size_m: float,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map local (East, North) coordinates to origin='lower' (row, col) grid indices."""
    lx = np.asarray(local_x, dtype=np.float64)
    ly = np.asarray(local_y, dtype=np.float64)
    col = np.clip(np.floor((lx + eval_half_m) / cell_size_m).astype(int), 0, n_cells - 1)
    row = np.clip(np.floor((ly + eval_half_m) / cell_size_m).astype(int), 0, n_cells - 1)
    return row, col


def compute_earfcn_kpis(
    pg_stack: np.ndarray,
    rs_power_dbm: np.ndarray,
    noise_floor_dbm: float,
    feeder_loss_db: float = 0.0,
    enabled_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute best-server RSRP and co-channel SINR for one EARFCN."""
    n_cells, ny, nx = pg_stack.shape
    if n_cells == 0:
        empty_f = np.full((ny, nx), np.nan, dtype=np.float32)
        return {
            "best_p_mw": np.zeros((ny, nx), dtype=np.float32),
            "rsrp_dbm": empty_f,
            "sinr_db": empty_f.copy(),
            "serving_idx": np.full((ny, nx), -1, dtype=np.int32),
        }

    p_tx_dbm = np.asarray(rs_power_dbm, dtype=np.float64) - float(feeder_loss_db)
    p_tx_mw = 10.0 ** (p_tx_dbm / 10.0)
    if enabled_mask is not None:
        p_tx_mw = np.where(np.asarray(enabled_mask, dtype=bool), p_tx_mw, 0.0)

    p_rx_mw = pg_stack.astype(np.float64) * p_tx_mw[:, None, None]
    best_idx = np.argmax(p_rx_mw, axis=0).astype(np.int32)
    best_p_mw = np.max(p_rx_mw, axis=0)
    interf_mw = np.maximum(np.sum(p_rx_mw, axis=0) - best_p_mw, 0.0)
    noise_mw = 10.0 ** (float(noise_floor_dbm) / 10.0)

    lit = best_p_mw > 0.0
    rsrp_dbm = np.where(lit, 10.0 * np.log10(np.maximum(best_p_mw, 1e-25)), np.nan).astype(
        np.float32
    )
    sinr_lin = np.where(lit, best_p_mw / (interf_mw + noise_mw), 0.0)
    sinr_db = np.where(
        lit,
        np.clip(10.0 * np.log10(np.maximum(sinr_lin, 1e-6)), -15.0, 30.0),
        np.nan,
    ).astype(np.float32)

    return {
        "best_p_mw": best_p_mw.astype(np.float32),
        "rsrp_dbm": rsrp_dbm,
        "sinr_db": sinr_db,
        "serving_idx": np.where(lit, best_idx, -1).astype(np.int32),
    }


def summarize_outdoor_kpis(
    rsrp_dbm: np.ndarray,
    sinr_db: np.ndarray,
    outdoor_mask: np.ndarray,
) -> dict[str, Any]:
    """Summarize coverage and signal quality strictly across outdoor 2 km evaluation cells."""
    out_r = rsrp_dbm[outdoor_mask]
    out_s = sinr_db[outdoor_mask]
    valid = np.isfinite(out_r) & np.isfinite(out_s)

    n_total = int(outdoor_mask.sum())
    n_lit = int(valid.sum())
    if n_lit == 0:
        return {
            "outdoor_cells_total": n_total,
            "outdoor_cells_lit": 0,
            "outdoor_hit_pct": 0.0,
            "rsrp_mean_dbm": None,
            "rsrp_median_dbm": None,
            "rsrp_p10_dbm": None,
            "rsrp_p90_dbm": None,
            "sinr_mean_db": None,
            "sinr_median_db": None,
            "sinr_p10_db": None,
            "pct_rsrp_ge_neg95": 0.0,
            "pct_rsrp_ge_neg105": 0.0,
            "pct_sinr_ge_10db": 0.0,
            "pct_lit_sinr_lt_0db": 0.0,
        }

    r_val = out_r[valid]
    s_val = out_s[valid]
    return {
        "outdoor_cells_total": n_total,
        "outdoor_cells_lit": n_lit,
        "outdoor_hit_pct": float(100.0 * n_lit / n_total),
        "rsrp_mean_dbm": float(np.mean(r_val)),
        "rsrp_median_dbm": float(np.median(r_val)),
        "rsrp_p10_dbm": float(np.percentile(r_val, 10)),
        "rsrp_p90_dbm": float(np.percentile(r_val, 90)),
        "sinr_mean_db": float(np.mean(s_val)),
        "sinr_median_db": float(np.median(s_val)),
        "sinr_p10_db": float(np.percentile(s_val, 10)),
        "pct_rsrp_ge_neg95": float(100.0 * np.sum(r_val >= -95.0) / n_total),
        "pct_rsrp_ge_neg105": float(100.0 * np.sum(r_val >= -105.0) / n_total),
        "pct_sinr_ge_10db": float(100.0 * np.sum(s_val >= 10.0) / n_total),
        "pct_lit_sinr_lt_0db": float(100.0 * np.mean(s_val < 0.0)),
    }


def compute_composite_kpis(
    pg_by_earfcn: dict[int, np.ndarray],
    manifest_df: pd.DataFrame,
    outdoor_mask: np.ndarray,
    rf_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Combine per-EARFCN KPIs into composite best-server RSRP and co-channel SINR maps."""
    noise_dbm = float(rf_cfg["noise_floor_dbm"])
    feeder_loss_db = float(rf_cfg.get("feeder_loss_db", 0.0))
    grid_shape = outdoor_mask.shape

    best_p_comp = np.zeros(grid_shape, dtype=np.float32)
    rsrp_comp = np.full(grid_shape, np.nan, dtype=np.float32)
    sinr_comp = np.full(grid_shape, np.nan, dtype=np.float32)
    serving_earfcn = np.full(grid_shape, -1, dtype=np.int32)
    serving_cell_id = np.full(grid_shape, -1, dtype=np.int64)

    per_earfcn: dict[int, dict[str, Any]] = {}
    has_enabled = "enabled" in manifest_df.columns

    for earfcn in sorted(pg_by_earfcn.keys()):
        pg_stack = pg_by_earfcn[earfcn]
        sub = manifest_df[manifest_df["earfcn"] == earfcn].sort_values("slice_idx")
        rs_powers = sub["rs_power_dbm"].to_numpy(dtype=np.float64)
        cell_ids = sub["cell_id"].to_numpy(dtype=np.int64)
        enabled_mask = sub["enabled"].to_numpy(dtype=bool) if has_enabled else None

        res = compute_earfcn_kpis(
            pg_stack=pg_stack,
            rs_power_dbm=rs_powers,
            noise_floor_dbm=noise_dbm,
            feeder_loss_db=feeder_loss_db,
            enabled_mask=enabled_mask,
        )
        res["stats"] = summarize_outdoor_kpis(res["rsrp_dbm"], res["sinr_db"], outdoor_mask)
        per_earfcn[int(earfcn)] = res

        better = res["best_p_mw"] > best_p_comp
        best_p_comp = np.where(better, res["best_p_mw"], best_p_comp)
        rsrp_comp = np.where(better, res["rsrp_dbm"], rsrp_comp)
        sinr_comp = np.where(better, res["sinr_db"], sinr_comp)
        serving_earfcn = np.where(better, int(earfcn), serving_earfcn)

        sidx = res["serving_idx"]
        mapped_cids = np.where(sidx >= 0, cell_ids[np.maximum(sidx, 0)], -1)
        serving_cell_id = np.where(better, mapped_cids, serving_cell_id)

    comp_stats = summarize_outdoor_kpis(rsrp_comp, sinr_comp, outdoor_mask)
    return {
        "composite": {
            "best_p_mw": best_p_comp,
            "rsrp_dbm": rsrp_comp,
            "sinr_db": sinr_comp,
            "serving_earfcn": serving_earfcn,
            "serving_cell_id": serving_cell_id,
            "stats": comp_stats,
        },
        "per_earfcn": per_earfcn,
    }


def load_simulation_cache(sim_dir: Path) -> tuple[dict[int, np.ndarray], pd.DataFrame]:
    """Load tx_manifest.parquet and all per-EARFCN path-gain tensors from a simulation directory."""
    sim_path = Path(sim_dir)
    manifest_df = pd.read_parquet(sim_path / "tx_manifest.parquet")
    pg_by_earfcn: dict[int, np.ndarray] = {}
    for earfcn in sorted(int(e) for e in manifest_df["earfcn"].unique()):
        pg_path = sim_path / f"path_gain_earfcn_{earfcn}.npy"
        if not pg_path.exists():
            raise FileNotFoundError(f"Missing cached path gain file: {pg_path}")
        pg_by_earfcn[earfcn] = np.load(pg_path)
    return pg_by_earfcn, manifest_df
