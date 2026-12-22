"""Measurement contract, spatial block splits, tile aggregation, and shared F/J losses."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from src.calibrate import assign_spatial_train_mask
from src.kpi_engine import local_xy_to_grid_rc

SPLIT_FIT = "fit"
SPLIT_VAL = "val"
SPLIT_HOLDOUT = "holdout"
VALID_SPLITS = (SPLIT_FIT, SPLIT_VAL, SPLIT_HOLDOUT)


def _block_ids(
    local_x: np.ndarray,
    local_y: np.ndarray,
    block_size_m: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    bx = np.floor(np.asarray(local_x, dtype=np.float64) / float(block_size_m)).astype(np.int64)
    by = np.floor(np.asarray(local_y, dtype=np.float64) / float(block_size_m)).astype(np.int64)
    return bx, by


def assign_three_way_spatial_split(
    local_x: np.ndarray | pd.Series,
    local_y: np.ndarray | pd.Series,
    *,
    block_size_m: float = 50.0,
    validation_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (split_labels, block_key_strings) preserving the 70/30 outer holdout.

    Outer 70/30 split uses the exact repository hash in ``assign_spatial_train_mask``.
    Inside development (outer train), a second deterministic seeded hash assigns
    approximately ``validation_fraction`` of blocks to ``val`` and the rest to ``fit``
    (~56% fit / 14% val / 30% holdout overall).
    """
    if not (0.0 < float(validation_fraction) < 1.0):
        raise ValueError(f"validation_fraction must be in (0, 1), got {validation_fraction}")

    x = np.asarray(local_x, dtype=np.float64)
    y = np.asarray(local_y, dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("local_x and local_y must contain only finite values.")

    bx, by = _block_ids(x, y, block_size_m=block_size_m)
    is_dev = assign_spatial_train_mask(x, y, block_size_m=block_size_m)

    # Second deterministic seeded hash using uint64 mixing for inner split
    s = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    ux = bx.astype(np.uint64)
    uy = by.astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (
            (ux * np.uint64(0x9E3779B97F4A7C15))
            ^ (uy * np.uint64(0xBF58476D1CE4E5B9))
            ^ (s * np.uint64(0x94D049BB133111EB))
        )
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
    u01 = (h % np.uint64(10_000)).astype(np.float64) / 10_000.0

    labels = np.full(len(x), SPLIT_HOLDOUT, dtype=object)
    is_val = is_dev & (u01 < float(validation_fraction))
    is_fit = is_dev & (~is_val)
    labels[is_fit] = SPLIT_FIT
    labels[is_val] = SPLIT_VAL

    block_keys = np.array([f"{int(i)}_{int(j)}" for i, j in zip(bx, by)], dtype=object)
    return labels, block_keys


def normalize_scanner_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required scanner columns and normalize confirmed dBm aliases."""
    out = df.copy()
    if "rsrp_dbm" not in out.columns:
        if "rsrp" in out.columns:
            out["rsrp_dbm"] = pd.to_numeric(out["rsrp"], errors="raise")
        else:
            raise ValueError("Scanner table missing required 'rsrp_dbm' (or 'rsrp') column.")
    if "channel_number" not in out.columns and "earfcn" in out.columns:
        out["channel_number"] = out["earfcn"]

    required = ["cell_id", "local_x", "local_y", "rsrp_dbm", "channel_number"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Scanner table missing required columns: {missing}")

    if "row_id" not in out.columns:
        out["row_id"] = np.arange(len(out), dtype=np.int64)
    return out


def prepare_observations(
    scanner_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    validation_fraction: float = 0.20,
    seed: int = 42,
    block_size_m: float = 50.0,
    min_samples: int = 1,
    sensitivity_counts: tuple[int, ...] | list[int] = (3, 20),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build split-labeled rows, aggregated 10 m link tiles, and a split metadata dict.

    Returns
    -------
    rows_df : pd.DataFrame
        Eligible scanner rows with ``split``, ``block_id``, ``grid_row``, ``grid_col``, ``earfcn``.
    obs_df : pd.DataFrame
        Aggregated link tiles keyed by ``(split, cell_id, earfcn, grid_row, grid_col)``.
    meta : dict
        Split hash, counts per split/carrier, and sensitivity table for ``min_samples``.
    """
    dom = cfg["domain"]
    val_cfg = cfg["validation"]
    eval_half = float(dom["eval_half_m"])
    cell_size = float(dom["cell_size_m"])
    n_cells = int(round((2.0 * eval_half) / cell_size))
    min_meas = float(val_cfg["min_measured_rsrp_dbm"])
    exclude_indoor = bool(val_cfg.get("exclude_indoor_gnss", True))

    scan = normalize_scanner_schema(scanner_df)
    if "in_2km" in scan.columns:
        scan = scan[scan["in_2km"].astype(bool)].copy()
    if "in_sim_cells" in scan.columns:
        scan = scan[scan["in_sim_cells"].astype(bool)].copy()
    if exclude_indoor and "is_indoor_gnss" in scan.columns:
        scan = scan[~scan["is_indoor_gnss"].astype(bool)].copy()

    # Finite coordinates & measured RSRP threshold
    for col in ("local_x", "local_y", "rsrp_dbm"):
        vals = pd.to_numeric(scan[col], errors="coerce")
        scan = scan[np.isfinite(vals)].copy()
        scan[col] = vals.loc[scan.index].astype(np.float64)
    scan = scan[scan["rsrp_dbm"] >= min_meas].copy()

    # Deduplicate exact repeated observations before splitting/aggregation
    dedup_cols = [c for c in ("row_id",) if c in scan.columns]
    if dedup_cols and scan["row_id"].duplicated().any():
        scan = scan.drop_duplicates(subset=["cell_id", "channel_number", "local_x", "local_y", "rsrp_dbm"]).copy()

    # Validate cells table uniqueness and EARFCN consistency
    cells = cells_df.copy()
    if cells["cell_id"].duplicated().any():
        raise ValueError("cells_df has duplicate cell_id entries; many-to-one join would be ambiguous.")
    if "channel_number" not in cells.columns and "earfcn" in cells.columns:
        cells["channel_number"] = cells["earfcn"]
    if "earfcn" not in cells.columns and "channel_number" in cells.columns:
        cells["earfcn"] = cells["channel_number"]

    tx_lookup = cells[["cell_id", "channel_number", "earfcn", "rs_power_dbm"]].rename(
        columns={
            "channel_number": "tx_channel_number",
            "earfcn": "tx_earfcn",
            "rs_power_dbm": "tx_rs_power_dbm",
        }
    )
    joined = scan.merge(tx_lookup, on="cell_id", how="inner")
    if len(joined) == 0:
        raise ValueError("No eligible scanner rows matched cells_df by cell_id.")

    sc_ch = pd.to_numeric(joined["channel_number"], errors="raise").to_numpy(dtype=np.int64)
    tx_ch = pd.to_numeric(joined["tx_channel_number"], errors="raise").to_numpy(dtype=np.int64)
    tx_ea = pd.to_numeric(joined["tx_earfcn"], errors="raise").to_numpy(dtype=np.int64)
    if np.any(sc_ch != tx_ch) or np.any(sc_ch != tx_ea):
        raise ValueError("Join integrity violation: scanner channel_number != cells_df earfcn/channel_number.")
    joined["earfcn"] = tx_ea

    # Bounds check before clipping into grid indices
    lx = joined["local_x"].to_numpy(dtype=np.float64)
    ly = joined["local_y"].to_numpy(dtype=np.float64)
    in_bounds = (lx >= -eval_half) & (lx <= eval_half) & (ly >= -eval_half) & (ly <= eval_half)
    joined = joined[in_bounds].copy()

    rows, cols = local_xy_to_grid_rc(
        joined["local_x"].to_numpy(dtype=np.float64),
        joined["local_y"].to_numpy(dtype=np.float64),
        eval_half,
        cell_size,
        n_cells,
    )
    joined["grid_row"] = rows.astype(np.int64)
    joined["grid_col"] = cols.astype(np.int64)

    # Split BEFORE aggregation so all visits/cells/bands in a block stay together
    split_labels, block_ids = assign_three_way_spatial_split(
        joined["local_x"].to_numpy(dtype=np.float64),
        joined["local_y"].to_numpy(dtype=np.float64),
        block_size_m=block_size_m,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    joined["split"] = split_labels
    joined["block_id"] = block_ids

    # Sanity check: zero block leakage
    block_splits = joined.groupby("block_id")["split"].nunique()
    if (block_splits > 1).any():
        raise AssertionError("Spatial block leakage detected across splits.")

    # Aggregate into link tiles
    obs_df = (
        joined.groupby(["split", "cell_id", "earfcn", "grid_row", "grid_col"], as_index=False)
        .agg(
            measured_rsrp_dbm=("rsrp_dbm", "mean"),
            n_samples=("rsrp_dbm", "count"),
            local_x=("local_x", "mean"),
            local_y=("local_y", "mean"),
            block_id=("block_id", "first"),
            rs_power_dbm=("tx_rs_power_dbm", "first"),
        )
        .sort_values(["split", "earfcn", "cell_id", "grid_row", "grid_col"])
        .reset_index(drop=True)
    )
    obs_df["cell_id"] = obs_df["cell_id"].astype(np.int64)
    obs_df["earfcn"] = obs_df["earfcn"].astype(np.int64)
    obs_df["tile_flat_idx"] = obs_df["grid_row"].astype(np.int64) * n_cells + obs_df["grid_col"].astype(np.int64)
    obs_df["n_samples"] = obs_df["n_samples"].astype(np.int64)

    if int(min_samples) > 1:
        obs_active = obs_df[obs_df["n_samples"] >= int(min_samples)].reset_index(drop=True)
    else:
        obs_active = obs_df

    # Deterministic split hash over block -> split mapping
    blk_map = (
        joined[["block_id", "split"]]
        .drop_duplicates()
        .sort_values("block_id")
        .to_dict(orient="records")
    )
    split_sha = hashlib.sha256(
        json.dumps(blk_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    counts_by_split: dict[str, int] = {
        s: int((obs_active["split"] == s).sum()) for s in VALID_SPLITS
    }
    raw_counts_by_split: dict[str, int] = {
        s: int((joined["split"] == s).sum()) for s in VALID_SPLITS
    }
    counts_by_earfcn: dict[str, dict[str, int]] = {}
    for s in VALID_SPLITS:
        sub = obs_active[obs_active["split"] == s]
        counts_by_earfcn[s] = {
            str(int(ch)): int(cnt)
            for ch, cnt in sub.groupby("earfcn").size().sort_index().items()
        }

    sensitivity: dict[str, dict[str, int]] = {}
    for k in sensitivity_counts:
        sub = obs_df[obs_df["n_samples"] >= int(k)]
        sensitivity[f"min_{int(k)}"] = {
            s: int((sub["split"] == s).sum()) for s in VALID_SPLITS
        }

    meta = {
        "split_sha256": split_sha,
        "block_size_m": float(block_size_m),
        "validation_fraction": float(validation_fraction),
        "seed": int(seed),
        "min_samples": int(min_samples),
        "grid_n_cells": int(n_cells),
        "raw_rows_by_split": raw_counts_by_split,
        "tile_counts_by_split": counts_by_split,
        "tile_counts_by_split_earfcn": counts_by_earfcn,
        "sensitivity_counts": sensitivity,
    }
    return joined.reset_index(drop=True), obs_active, meta


def average_two_face_path_gain(
    face_gains: np.ndarray,
    tx_indices: np.ndarray,
    tile_flat_indices: np.ndarray,
) -> np.ndarray:
    """Average adjacent measurement-triangle gains in linear power before dBm conversion.

    Expects ``face_gains`` with shape ``(n_tx, 2 * n_tiles)`` matching Sionna's MeshRadioMap order.
    Rejects nonfinite or negative gains as solver failures.
    """
    fg = np.asarray(face_gains, dtype=np.float64)
    if fg.ndim != 2 or (fg.shape[1] % 2 != 0):
        raise ValueError(f"Expected face_gains shape (n_tx, 2 * n_tiles), got {fg.shape}.")
    if not np.all(np.isfinite(fg)):
        raise ValueError("Solver returned nonfinite path gain values.")
    if np.any(fg < 0.0):
        raise ValueError("Solver returned negative path gain values.")

    tx = np.asarray(tx_indices, dtype=np.int64)
    j = np.asarray(tile_flat_indices, dtype=np.int64)
    return 0.5 * (fg[tx, 2 * j] + fg[tx, 2 * j + 1])


def path_gain_to_rsrp_exact_dbm(
    linear_gain: np.ndarray,
    rs_power_dbm: np.ndarray | float,
    *,
    feeder_loss_db: float = 0.0,
    floor_mw: float = 1e-25,
) -> np.ndarray:
    """Convert linear gain to RSRP (dBm) with fixed floor in mW."""
    g = np.asarray(linear_gain, dtype=np.float64)
    if not np.all(np.isfinite(g)) or np.any(g < 0.0):
        raise ValueError("linear_gain must be finite and non-negative.")
    p_tx_mw = np.power(10.0, (np.asarray(rs_power_dbm, dtype=np.float64) - float(feeder_loss_db)) / 10.0)
    p_rx_mw = np.maximum(g * p_tx_mw, float(floor_mw))
    return 10.0 * np.log10(p_rx_mw)


def compute_link_errors(
    pred_rsrp_dbm: np.ndarray,
    measured_rsrp_dbm: np.ndarray,
    *,
    min_simulated_rsrp_dbm: float = -135.0,
) -> np.ndarray:
    """Compute signed errors e_i = max(pred_i, floor) - measured_i on fixed denominators."""
    pred = np.asarray(pred_rsrp_dbm, dtype=np.float64)
    meas = np.asarray(measured_rsrp_dbm, dtype=np.float64)
    if pred.shape != meas.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs meas {meas.shape}.")
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(meas)):
        raise ValueError("Predictions and measurements must be finite.")
    return np.maximum(pred, float(min_simulated_rsrp_dbm)) - meas


def compute_carrier_balanced_mae_j(
    errors_db: np.ndarray,
    earfcns: np.ndarray,
) -> float:
    """Unpenalized validation score J: mean over represented EARFCNs of tile MAE (dB)."""
    err = np.asarray(errors_db, dtype=np.float64)
    ch = np.asarray(earfcns, dtype=np.int64)
    if len(err) == 0:
        return float("nan")
    carrier_maes = [float(np.mean(np.abs(err[ch == c]))) for c in np.unique(ch)]
    return float(np.mean(carrier_maes))


def compute_smooth_fit_loss_f(
    errors_db: np.ndarray,
    earfcns: np.ndarray,
    latent_vector: np.ndarray | None = None,
    *,
    n_groups: int | None = None,
    huber_delta_db: float = 1.0,
    prior_lambda_db: float = 0.01,
) -> float:
    """Smooth fit loss F = mean_carrier(mean_tile(sqrt(e^2 + delta^2) - delta)) + lambda * mean_group(u^2+v^2+w^2)."""
    err = np.asarray(errors_db, dtype=np.float64)
    ch = np.asarray(earfcns, dtype=np.int64)
    delta = float(huber_delta_db)
    if len(err) == 0:
        raise ValueError("Cannot compute loss F on empty observation set.")
    smooth_abs = np.sqrt(err * err + delta * delta) - delta
    carrier_losses = [float(np.mean(smooth_abs[ch == c])) for c in np.unique(ch)]
    base = float(np.mean(carrier_losses))

    if latent_vector is None or float(prior_lambda_db) == 0.0:
        return base
    z = np.asarray(latent_vector, dtype=np.float64).ravel()
    if len(z) == 0:
        return base
    k = int(n_groups) if n_groups is not None else max(1, len(z) // 3)
    penalty = float(prior_lambda_db) * float(np.sum(z * z) / float(k))
    return base + penalty


def summarize_predictions(
    pred_rsrp_dbm: np.ndarray,
    measured_rsrp_dbm: np.ndarray,
    linear_gain: np.ndarray,
    earfcns: np.ndarray,
    *,
    min_simulated_rsrp_dbm: float = -135.0,
) -> dict[str, Any]:
    """Summarize fixed-denominator metrics (J, row MAE, RMSE, bias, P90, hit rate)."""
    pred = np.asarray(pred_rsrp_dbm, dtype=np.float64)
    meas = np.asarray(measured_rsrp_dbm, dtype=np.float64)
    g = np.asarray(linear_gain, dtype=np.float64)
    ch = np.asarray(earfcns, dtype=np.int64)
    err = compute_link_errors(pred, meas, min_simulated_rsrp_dbm=min_simulated_rsrp_dbm)
    abs_err = np.abs(err)

    has_hit = g > 0.0
    above_floor = pred >= float(min_simulated_rsrp_dbm)
    valid = has_hit & above_floor
    per_carrier: dict[str, dict[str, float | int]] = {}
    for c in sorted(int(v) for v in np.unique(ch)):
        m = ch == c
        mv = m & valid
        per_carrier[str(c)] = {
            "n_tiles": int(np.sum(m)),
            "n_valid": int(np.sum(mv)),
            "hit_rate_pct": float(100.0 * np.mean(has_hit[m])),
            "mae_db": float(np.mean(abs_err[m])),
            "valid_mae_db": float(np.mean(np.abs(pred[mv] - meas[mv]))) if np.any(mv) else float("nan"),
            "rmse_db": float(np.sqrt(np.mean(err[m] ** 2))),
            "bias_db": float(np.mean(err[m])),
            "p90_abs_err_db": float(np.percentile(abs_err[m], 90.0)),
        }

    return {
        "n_tiles": int(len(err)),
        "n_valid": int(np.sum(valid)),
        "hit_rate_pct": float(100.0 * np.mean(has_hit)) if len(err) else 0.0,
        "below_floor_pct": float(100.0 * np.mean(~above_floor)) if len(err) else 0.0,
        "j_db": compute_carrier_balanced_mae_j(err, ch),
        "mae_db": float(np.mean(abs_err)) if len(err) else float("nan"),
        "rmse_db": float(np.sqrt(np.mean(err ** 2))) if len(err) else float("nan"),
        "bias_db": float(np.mean(err)) if len(err) else float("nan"),
        "p90_abs_err_db": float(np.percentile(abs_err, 90.0)) if len(err) else float("nan"),
        "per_carrier": per_carrier,
    }
