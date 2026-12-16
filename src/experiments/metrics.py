"""Matched-support scoring, 10 m link-tile aggregation, DEC-003 losses, and cluster bootstrap (W1-04).

100% pure-CPU module with zero GPU library imports (`mitsuba`, `sionna`, `drjit`).

Implements:
1. `build_predictions_table`: eligibility enforcement, transparent `buffer_excluded` exclusion,
   join-integrity checks (`row_id`, `channel_number == earfcn`, unique manifest `(earfcn, cell_id)`),
   single-application `feeder_loss_db` via `src.rf_model.path_gain_to_rsrp_dbm`, and explicit
   validity/miss-reason classification.
2. `aggregate_link_tiles`: deduplicated 10 m link-tile aggregation (`DEC-009`) with deterministic
   median dBm default (`"median" | "mean_dbm" | "mean_mw"`), `n_obs` counts, and `min_samples`
   sensitivity support (`1, 3, 20`).
3. `compute_smooth_monotonic_loss` (`DEC-003`) & `compute_legacy_penalized_loss` (`START_HERE.md` §6).
4. `bootstrap_paired_diff`: fixed-seed cluster bootstrap resampling `group_id` with replacement
   (preserving duplicate draws) for equal-carrier paired MAE difference 95% CIs.
5. `score`: matched-support comparison, equal-weighted 4-carrier averages, `DEC-004`
   noise-calibrated support guard, raw-row + link-tile (`min_samples=1, 3, 20`) diagnostics,
   and segregated Tier-2 / phone companion summaries.
6. `build_support_table` & `save_scoring_artifacts`: atomic persistence (`tmp + fsync + os.replace`)
   for `metrics.json`, `support.csv`, and `predictions.parquet`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiments.splits import validate_join_integrity
from src.kpi_engine import local_xy_to_grid_rc
from src.rf_model import earfcn_to_band_info, path_gain_to_rsrp_dbm

logger = logging.getLogger(__name__)

DEFAULT_REQUIRED_EARFCNS: tuple[int, ...] = (6250, 1700, 1871, 2850)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "row_id",
    "cell_id",
    "earfcn",
    "local_x",
    "local_y",
    "grid_row",
    "grid_col",
    "block_id",
    "group_id",
    "split",
    "measured_dbm",
    "predicted_dbm",
    "valid",
    "miss_reason",
)

VALID_TILE_AGGS: tuple[str, ...] = ("median", "mean_dbm", "mean_mw")

DEFAULT_SCORING_POLICY: dict[str, Any] = {
    "required_earfcns": list(DEFAULT_REQUIRED_EARFCNS),
    "min_measured_rsrp_dbm": -125.0,
    "min_simulated_rsrp_dbm": -135.0,
    "miss_penalty_db": 30.0,
    "smooth_floor_dbm": -135.0,
    "smooth_tau_db": 1.0,
    "smooth_huber_delta_db": 1.0,
    "smooth_min_miss_penalty_db": 30.0,
    "bootstrap_samples": 1000,
    "bootstrap_seed": 42,
    "confidence_level": 0.95,
    "improvement_threshold_db": 0.5,
    "research_tier_threshold_db": 0.2,
    "support_loss_base_pp": 0.5,
    "support_loss_min_tiles": 2.0,
    "repeat_seed_support_std_pp": 0.0,
    "primary_unit": "raw_row",
    "tile_agg": "median",
    "min_samples_list": [1, 3, 20],
    "active_splits": None,
}

_FORBIDDEN_TIER1_SOURCES: frozenset[str] = frozenset(
    {"phone", "phone_drive_test", "tier2", "tier_2", "tier2_scanner", "best_server"}
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_policy(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    resolved = dict(DEFAULT_SCORING_POLICY)
    if policy is not None:
        for k, v in policy.items():
            resolved[k] = v
    resolved["required_earfcns"] = [int(ch) for ch in resolved["required_earfcns"]]
    resolved["min_samples_list"] = [int(m) for m in resolved["min_samples_list"]]
    return resolved


def _band_name_safe(earfcn: int) -> str:
    try:
        band_name, _, _ = earfcn_to_band_info(int(earfcn))
        return band_name
    except ValueError:
        return f"EARFCN_{int(earfcn)}"


def _resolve_earfcn_array(df: pd.DataFrame) -> np.ndarray:
    """Resolve int64 EARFCN array enforcing channel_number == earfcn when both exist."""
    has_ch = "channel_number" in df.columns
    has_ea = "earfcn" in df.columns
    if has_ch and has_ea:
        ch = pd.to_numeric(df["channel_number"], errors="raise").to_numpy(dtype=np.int64)
        ea = pd.to_numeric(df["earfcn"], errors="raise").to_numpy(dtype=np.int64)
        if np.any(ch != ea):
            raise ValueError("Join integrity violation: channel_number != earfcn in DataFrame.")
        return ea
    if has_ea:
        return pd.to_numeric(df["earfcn"], errors="raise").to_numpy(dtype=np.int64)
    if has_ch:
        return pd.to_numeric(df["channel_number"], errors="raise").to_numpy(dtype=np.int64)
    raise ValueError("DataFrame must contain 'earfcn' or 'channel_number' column.")


def _check_not_tier2_or_phone(df: pd.DataFrame, label: str) -> None:
    """Reject Tier-2 or phone drive-test rows from contaminating Tier-1 cell_id scoring."""
    for col in ("measurement_source", "source_tier", "data_source", "tier"):
        if col in df.columns:
            vals = {str(v).strip().lower() for v in df[col].dropna().unique().tolist()}
            bad = vals & _FORBIDDEN_TIER1_SOURCES
            if bad:
                raise ValueError(
                    f"{label} contains non-Tier-1 source(s) {sorted(bad)} in column '{col}'; "
                    "keep Tier-2 and phone summaries strictly separate from Tier-1 scoring."
                )


def _count_buffer_excluded(
    df: pd.DataFrame,
    earfcn_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return boolean mask of buffer_excluded rows and per-carrier exclusion counts."""
    n = len(df)
    if "split" not in df.columns or n == 0:
        return np.zeros(n, dtype=bool), {"total": 0, "by_earfcn": {}}

    is_buf = df["split"].astype(str).to_numpy() == "buffer_excluded"
    total = int(np.sum(is_buf))
    by_earfcn: dict[str, int] = {}
    if total > 0 and earfcn_arr is not None:
        buf_chs = earfcn_arr[is_buf]
        for ch in sorted(int(c) for c in np.unique(buf_chs)):
            by_earfcn[str(ch)] = int(np.sum(buf_chs == ch))
    return is_buf, {"total": total, "by_earfcn": by_earfcn}


def _block_50m_ids(local_x: np.ndarray, local_y: np.ndarray) -> np.ndarray:
    bx = np.floor(local_x / 50.0).astype(np.int64)
    by = np.floor(local_y / 50.0).astype(np.int64)
    return np.array([f"b50:{int(x)}:{int(y)}" for x, y in zip(bx, by)], dtype=object)


def _deterministic_mode_str(series: pd.Series) -> str:
    """Return the most frequent string value, breaking ties lexicographically."""
    counts = series.astype(str).value_counts()
    max_c = int(counts.max())
    winners = sorted(str(k) for k, v in counts.items() if int(v) == max_c)
    return winners[0]


def _sanitize_json_value(obj: Any) -> Any:
    """Convert numpy/path types and replace non-finite floats with None for strict JSON."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(x) for x in obj]
    return str(obj)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _repeat_std_for_carrier(spec: Any, earfcn: int) -> float:
    if isinstance(spec, Mapping):
        if earfcn in spec:
            return max(0.0, float(spec[earfcn]))
        if str(earfcn) in spec:
            return max(0.0, float(spec[str(earfcn)]))
        return 0.0
    return max(0.0, float(spec))


# ---------------------------------------------------------------------------
# 1. Both loss formulations (DEC-003 & START_HERE.md §6)
# ---------------------------------------------------------------------------


def compute_smooth_monotonic_loss(
    measured_dbm: np.ndarray | Sequence[float] | pd.Series,
    predicted_dbm: np.ndarray | Sequence[float] | pd.Series,
    path_gain: np.ndarray | Sequence[float] | pd.Series,
    *,
    floor_dbm: float = -135.0,
    tau_db: float = 1.0,
    huber_delta_db: float = 1.0,
    min_miss_penalty_db: float = 30.0,
) -> np.ndarray:
    """Compute per-observation DEC-003 C^1 soft-floor pseudo-Huber + monotonic miss penalty.

    For `path_gain > 0` (and finite `predicted_dbm`):
        z = (predicted_dbm - floor_dbm) / tau_db
        softplus(z) = max(z, 0) + log1p(exp(-|z|))
        r_tilde = floor_dbm + tau_db * softplus(z)
        loss = hypot(r_tilde - measured_dbm, huber_delta_db) - huber_delta_db

    For `path_gain == 0` (true miss, or non-finite prediction):
        loss = max(min_miss_penalty_db, |floor_dbm - measured_dbm|)

    Provably never rewards pushing a link below `floor_dbm` or dropping it to `path_gain == 0`.
    """
    if tau_db <= 0.0:
        raise ValueError(f"tau_db must be strictly positive, got {tau_db}.")
    if huber_delta_db <= 0.0:
        raise ValueError(f"huber_delta_db must be strictly positive, got {huber_delta_db}.")
    if min_miss_penalty_db < 0.0:
        raise ValueError(f"min_miss_penalty_db must be non-negative, got {min_miss_penalty_db}.")

    meas = np.asarray(measured_dbm, dtype=np.float64)
    pred = np.asarray(predicted_dbm, dtype=np.float64)
    pg = np.asarray(path_gain, dtype=np.float64)

    if not (meas.shape == pred.shape == pg.shape):
        raise ValueError(
            f"Shape mismatch: measured_dbm={meas.shape}, predicted_dbm={pred.shape}, path_gain={pg.shape}."
        )
    if np.any(np.isfinite(pg) & (pg < 0.0)):
        raise ValueError("path_gain must be non-negative.")

    if meas.size == 0:
        return np.empty(meas.shape, dtype=np.float64)

    has_hit = np.isfinite(pg) & (pg > 0.0) & np.isfinite(pred)
    pred_safe = np.where(has_hit, pred, float(floor_dbm))

    z = (pred_safe - float(floor_dbm)) / float(tau_db)
    softplus_z = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
    r_tilde = float(floor_dbm) + float(tau_db) * softplus_z
    hit_loss = np.hypot(r_tilde - meas, float(huber_delta_db)) - float(huber_delta_db)

    miss_loss = np.maximum(float(min_miss_penalty_db), np.abs(float(floor_dbm) - meas))
    return np.where(has_hit, hit_loss, miss_loss).astype(np.float64)


def compute_legacy_penalized_loss(
    measured_dbm: np.ndarray | Sequence[float] | pd.Series,
    predicted_dbm: np.ndarray | Sequence[float] | pd.Series,
    valid: np.ndarray | Sequence[bool] | pd.Series,
    *,
    miss_penalty_db: float = 30.0,
) -> float:
    """Compute archival START_HERE.md §6 flat penalized loss: mean(|pred - meas| if valid else penalty)."""
    if miss_penalty_db < 0.0:
        raise ValueError(f"miss_penalty_db must be non-negative, got {miss_penalty_db}.")

    meas = np.asarray(measured_dbm, dtype=np.float64)
    pred = np.asarray(predicted_dbm, dtype=np.float64)
    valid_arr = np.asarray(valid, dtype=bool)

    if not (meas.shape == pred.shape == valid_arr.shape):
        raise ValueError(
            f"Shape mismatch: measured_dbm={meas.shape}, predicted_dbm={pred.shape}, valid={valid_arr.shape}."
        )
    if meas.size == 0:
        return float("nan")

    valid_eff = valid_arr & np.isfinite(pred) & np.isfinite(meas)
    pred_safe = np.where(valid_eff, pred, meas)
    per_row = np.where(valid_eff, np.abs(pred_safe - meas), float(miss_penalty_db))
    return float(np.mean(per_row))


# ---------------------------------------------------------------------------
# 2. Prediction table builder
# ---------------------------------------------------------------------------


def build_predictions_table(
    scanner_df: pd.DataFrame,
    pg_by_earfcn: Mapping[int, np.ndarray],
    manifest_df: pd.DataFrame,
    cfg: Mapping[str, Any],
    *,
    include_path_gain: bool = False,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Build canonical predictions table with eligibility, manifest join integrity, and feeder loss.

    Applies `feeder_loss_db` exactly once via `src.rf_model.path_gain_to_rsrp_dbm`.
    Explicitly excludes `buffer_excluded` rows and records per-carrier exclusion counts.
    Keeps unmatched cells and invalid/negative/nonfinite path gains as explicit misses.
    """
    _check_not_tier2_or_phone(scanner_df, "scanner_df")
    if "row_id" not in scanner_df.columns:
        raise ValueError("scanner_df must contain a persisted 'row_id' column.")
    if "cell_id" not in scanner_df.columns:
        raise ValueError("scanner_df must contain a 'cell_id' column.")
    if not {"local_x", "local_y"}.issubset(scanner_df.columns):
        raise ValueError("scanner_df must contain 'local_x' and 'local_y' columns.")

    meas_col = (
        "rsrp_dbm"
        if "rsrp_dbm" in scanner_df.columns
        else ("measured_dbm" if "measured_dbm" in scanner_df.columns else None)
    )
    if meas_col is None:
        raise ValueError("scanner_df must contain 'rsrp_dbm' or 'measured_dbm'.")

    req_manifest_cols = {"earfcn", "cell_id", "slice_idx", "rs_power_dbm"}
    missing_m = req_manifest_cols - set(manifest_df.columns)
    if missing_m:
        raise ValueError(f"manifest_df missing required columns: {sorted(missing_m)}")

    validate_join_integrity(scanner_df, manifest_df=manifest_df)
    if manifest_df.duplicated(["earfcn", "slice_idx"]).any():
        raise ValueError("Found duplicate (earfcn, slice_idx) keys in manifest_df.")

    earfcn_all = _resolve_earfcn_array(scanner_df)

    # Validate scanner channel_number / earfcn against manifest_df for known cell_ids
    manifest_cell_earfcns: dict[int, set[int]] = {}
    for cid, ch in zip(
        pd.to_numeric(manifest_df["cell_id"], errors="raise").astype(np.int64).tolist(),
        pd.to_numeric(manifest_df["earfcn"], errors="raise").astype(np.int64).tolist(),
    ):
        manifest_cell_earfcns.setdefault(int(cid), set()).add(int(ch))

    scan_cids = pd.to_numeric(scanner_df["cell_id"], errors="raise").to_numpy(dtype=np.int64)
    for cid, ch in zip(scan_cids.tolist(), earfcn_all.tolist()):
        known_chs = manifest_cell_earfcns.get(int(cid))
        if known_chs is not None and int(ch) not in known_chs:
            raise ValueError(
                f"Join integrity violation: scanner channel_number/earfcn ({ch}) != "
                f"manifest earfcn ({sorted(known_chs)}) for cell_id={cid}."
            )

    # Config resolution
    dom = cfg.get("domain", {})
    val_cfg = cfg.get("validation", {})
    rf_cfg = cfg.get("rf", {})

    eval_half_m = float(dom.get("eval_half_m", 1000.0))
    cell_size_m = float(dom.get("cell_size_m", 10.0))
    n_cells = int(round((2.0 * eval_half_m) / cell_size_m))
    exclude_indoor = bool(val_cfg.get("exclude_indoor_gnss", True))
    min_meas_dbm = float(val_cfg.get("min_measured_rsrp_dbm", -125.0))
    min_sim_dbm = float(val_cfg.get("min_simulated_rsrp_dbm", -135.0))
    feeder_loss_db = float(rf_cfg.get("feeder_loss_db", 0.0))

    # Explicitly exclude buffer_excluded rows and log counts transparently
    is_buf, buf_counts = _count_buffer_excluded(scanner_df, earfcn_all)
    if buf_counts["total"] > 0:
        logger.info(
            "Excluded %d buffer_excluded rows from predictions table (by_earfcn=%s).",
            buf_counts["total"],
            buf_counts["by_earfcn"],
        )

    n_input = len(scanner_df)
    lx_all = pd.to_numeric(scanner_df["local_x"], errors="coerce").to_numpy(dtype=np.float64)
    ly_all = pd.to_numeric(scanner_df["local_y"], errors="coerce").to_numpy(dtype=np.float64)
    meas_all = pd.to_numeric(scanner_df[meas_col], errors="coerce").to_numpy(dtype=np.float64)

    in_2km = (
        scanner_df["in_2km"].fillna(False).to_numpy(dtype=bool)
        if "in_2km" in scanner_df.columns
        else ((np.abs(lx_all) <= eval_half_m) & (np.abs(ly_all) <= eval_half_m))
    )
    in_sim_cells = (
        scanner_df["in_sim_cells"].fillna(False).to_numpy(dtype=bool)
        if "in_sim_cells" in scanner_df.columns
        else np.ones(n_input, dtype=bool)
    )
    indoor_mask = (
        scanner_df["is_indoor_gnss"].fillna(False).to_numpy(dtype=bool)
        if "is_indoor_gnss" in scanner_df.columns
        else np.zeros(n_input, dtype=bool)
    )

    finite_mask = np.isfinite(lx_all) & np.isfinite(ly_all) & np.isfinite(meas_all)
    elig_mask = (~is_buf) & in_2km & in_sim_cells & finite_mask & (meas_all >= min_meas_dbm)
    if exclude_indoor:
        elig_mask &= ~indoor_mask

    elig_idx = np.flatnonzero(elig_mask)
    n_elig = len(elig_idx)

    eligibility_summary: dict[str, Any] = {
        "n_input_rows": int(n_input),
        "n_eligible_rows": int(n_elig),
        "buffer_excluded_counts": buf_counts,
        "excluded_non_buffer_rows": int(n_input - buf_counts["total"] - n_elig),
        "feeder_loss_db": feeder_loss_db,
        "min_measured_rsrp_dbm": min_meas_dbm,
        "min_simulated_rsrp_dbm": min_sim_dbm,
        "exclude_indoor_gnss": exclude_indoor,
    }

    if n_elig == 0:
        cols = list(PREDICTION_COLUMNS) + (["path_gain"] if include_path_gain else [])
        empty_df = pd.DataFrame(columns=cols)
        empty_df.attrs["eligibility_summary"] = eligibility_summary
        return (empty_df, eligibility_summary) if return_metadata else empty_df

    sub = scanner_df.iloc[elig_idx].copy().reset_index(drop=True)
    lx = lx_all[elig_idx]
    ly = ly_all[elig_idx]
    meas = meas_all[elig_idx]
    ea = earfcn_all[elig_idx]
    cids = scan_cids[elig_idx]

    grid_row, grid_col = local_xy_to_grid_rc(lx, ly, eval_half_m, cell_size_m, n_cells)
    grid_row = grid_row.astype(np.int64)
    grid_col = grid_col.astype(np.int64)

    if "block_50m_id" in sub.columns:
        block_id = sub["block_50m_id"].astype(str).to_numpy(dtype=object)
    elif "block_id" in sub.columns:
        block_id = sub["block_id"].astype(str).to_numpy(dtype=object)
    else:
        block_id = _block_50m_ids(lx, ly)

    group_id = (
        sub["group_id"].astype(str).to_numpy(dtype=object)
        if "group_id" in sub.columns
        else block_id.copy()
    )
    split_arr = (
        sub["split"].astype(str).to_numpy(dtype=object)
        if "split" in sub.columns
        else np.full(n_elig, "unspecified", dtype=object)
    )

    work = pd.DataFrame(
        {
            "row_id": sub["row_id"].astype(str).to_numpy(dtype=object),
            "cell_id": cids,
            "earfcn": ea,
            "local_x": lx,
            "local_y": ly,
            "grid_row": grid_row,
            "grid_col": grid_col,
            "block_id": block_id,
            "group_id": group_id,
            "split": split_arr,
            "measured_dbm": meas,
        }
    )

    m_lookup = pd.DataFrame(
        {
            "earfcn": pd.to_numeric(manifest_df["earfcn"], errors="raise").astype(np.int64),
            "cell_id": pd.to_numeric(manifest_df["cell_id"], errors="raise").astype(np.int64),
            "slice_idx": pd.to_numeric(manifest_df["slice_idx"], errors="raise").astype(np.int64),
            "rs_power_dbm": pd.to_numeric(manifest_df["rs_power_dbm"], errors="coerce").astype(np.float64),
        }
    )

    joined = work.merge(
        m_lookup,
        on=["earfcn", "cell_id"],
        how="left",
        validate="many_to_one",
    )

    pg_map: dict[int, np.ndarray] = {int(k): np.asarray(v) for k, v in pg_by_earfcn.items()}

    sim_pg = np.full(n_elig, np.nan, dtype=np.float64)
    predicted_dbm = np.full(n_elig, np.nan, dtype=np.float64)
    valid = np.zeros(n_elig, dtype=bool)
    miss_reason = np.full(n_elig, "", dtype=object)

    matched_manifest = joined["slice_idx"].notna().to_numpy(dtype=bool)
    miss_reason[~matched_manifest] = "unmatched_cell"

    # Lookup linear path gain per carrier for manifest-matched rows
    matched_idx = np.flatnonzero(matched_manifest)
    if len(matched_idx) > 0:
        ea_matched = joined["earfcn"].to_numpy(dtype=np.int64)
        s_all = joined["slice_idx"].to_numpy(dtype=np.float64)
        rs_all = joined["rs_power_dbm"].to_numpy(dtype=np.float64)

        for ch in sorted(int(c) for c in np.unique(ea_matched[matched_idx])):
            pos = matched_idx[ea_matched[matched_idx] == ch]
            if ch not in pg_map:
                miss_reason[pos] = "unmatched_cell"
                continue
            pg_stack = pg_map[ch]
            if pg_stack.ndim != 3:
                raise ValueError(
                    f"pg_by_earfcn[{ch}] must be 3D (n_cells, ny, nx), got shape {pg_stack.shape}."
                )
            s_idx = s_all[pos].astype(np.int64)
            rr = grid_row[pos]
            cc = grid_col[pos]

            if np.any((s_idx < 0) | (s_idx >= pg_stack.shape[0])):
                raise ValueError(
                    f"Manifest slice_idx out of bounds for earfcn={ch} (stack depth={pg_stack.shape[0]})."
                )
            if np.any((rr < 0) | (rr >= pg_stack.shape[1]) | (cc < 0) | (cc >= pg_stack.shape[2])):
                raise ValueError(
                    f"Grid indices out of bounds for earfcn={ch} (grid shape={pg_stack.shape[1:]})."
                )

            pg_vals = pg_stack[s_idx, rr, cc].astype(np.float64)
            sim_pg[pos] = pg_vals

            nonfinite_pg = ~np.isfinite(pg_vals)
            neg_pg = np.isfinite(pg_vals) & (pg_vals < 0.0)
            zero_pg = np.isfinite(pg_vals) & (pg_vals == 0.0)
            pos_pg = np.isfinite(pg_vals) & (pg_vals > 0.0)

            miss_reason[pos[nonfinite_pg]] = "nonfinite_prediction"
            miss_reason[pos[neg_pg]] = "negative_path_gain"
            miss_reason[pos[zero_pg]] = "zero_path_gain"

            pos_hit_indices = pos[pos_pg]
            if len(pos_hit_indices) > 0:
                rs_vals = rs_all[pos_hit_indices]
                finite_rs = np.isfinite(rs_vals)
                miss_reason[pos_hit_indices[~finite_rs]] = "nonfinite_prediction"

                eval_indices = pos_hit_indices[finite_rs]
                if len(eval_indices) > 0:
                    # Feeder loss applied EXACTLY ONCE via path_gain_to_rsrp_dbm
                    pred_vals = path_gain_to_rsrp_dbm(
                        sim_pg[eval_indices],
                        rs_all[eval_indices],
                        feeder_loss_db=feeder_loss_db,
                    ).astype(np.float64)

                    fin_pred = np.isfinite(pred_vals)
                    miss_reason[eval_indices[~fin_pred]] = "nonfinite_prediction"

                    fin_eval = eval_indices[fin_pred]
                    fin_pred_vals = pred_vals[fin_pred]
                    predicted_dbm[fin_eval] = fin_pred_vals

                    above_floor = fin_pred_vals >= min_sim_dbm
                    valid[fin_eval[above_floor]] = True
                    miss_reason[fin_eval[above_floor]] = ""
                    miss_reason[fin_eval[~above_floor]] = "below_min_sim_rsrp"

    out_data: dict[str, Any] = {
        "row_id": work["row_id"],
        "cell_id": work["cell_id"],
        "earfcn": work["earfcn"],
        "local_x": work["local_x"],
        "local_y": work["local_y"],
        "grid_row": work["grid_row"],
        "grid_col": work["grid_col"],
        "block_id": work["block_id"],
        "group_id": work["group_id"],
        "split": work["split"],
        "measured_dbm": work["measured_dbm"],
        "predicted_dbm": predicted_dbm,
        "valid": valid,
        "miss_reason": miss_reason,
    }
    if include_path_gain:
        out_data["path_gain"] = sim_pg

    out_df = pd.DataFrame(out_data)
    out_df.attrs["eligibility_summary"] = eligibility_summary
    return (out_df, eligibility_summary) if return_metadata else out_df


# ---------------------------------------------------------------------------
# 3. 10 m Link-Tile Aggregation (DEC-009)
# ---------------------------------------------------------------------------


def _has_tile_columns(df: pd.DataFrame) -> bool:
    has_cell = "cell_id" in df.columns
    has_grid = {"grid_row", "grid_col"}.issubset(df.columns)
    has_xy = {"local_x", "local_y"}.issubset(df.columns)
    return has_cell and (has_grid or has_xy)


def aggregate_link_tiles(
    pred_df: pd.DataFrame,
    *,
    agg: str = "median",
    min_samples: int = 1,
    eval_half_m: float = 1000.0,
    cell_size_m: float = 10.0,
) -> pd.DataFrame:
    """Deduplicate predictions to 10 m link tiles `(split, cell_id, earfcn, grid_row, grid_col)`.

    Aggregates `measured_dbm` using `agg` (`"median"` default, `"mean_dbm"`, or `"mean_mw"`),
    records `n_obs` per tile, preserves consistent `group_id`/`block_id`, and filters by
    `n_obs >= min_samples`.
    """
    if agg not in VALID_TILE_AGGS:
        raise ValueError(f"Unsupported tile aggregation '{agg}'; expected one of {VALID_TILE_AGGS}.")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples}.")

    req_cols = {"cell_id", "measured_dbm", "predicted_dbm", "valid"}
    missing = req_cols - set(pred_df.columns)
    if missing:
        raise ValueError(f"pred_df missing required columns for tile aggregation: {sorted(missing)}")

    work = pred_df.copy()
    work["earfcn"] = _resolve_earfcn_array(work)
    if "split" not in work.columns:
        work["split"] = "unspecified"
    else:
        work = work.loc[work["split"].astype(str) != "buffer_excluded"].copy()

    if len(work) == 0:
        cols = list(PREDICTION_COLUMNS) + ["n_obs"]
        if "path_gain" in pred_df.columns:
            cols.append("path_gain")
        return pd.DataFrame(columns=cols)

    if not {"grid_row", "grid_col"}.issubset(work.columns):
        if not {"local_x", "local_y"}.issubset(work.columns):
            raise ValueError("pred_df must contain ('grid_row','grid_col') or ('local_x','local_y').")
        n_cells = int(round((2.0 * eval_half_m) / cell_size_m))
        rr, cc = local_xy_to_grid_rc(
            work["local_x"].to_numpy(dtype=np.float64),
            work["local_y"].to_numpy(dtype=np.float64),
            eval_half_m,
            cell_size_m,
            n_cells,
        )
        work["grid_row"] = rr.astype(np.int64)
        work["grid_col"] = cc.astype(np.int64)

    if "local_x" not in work.columns:
        work["local_x"] = -eval_half_m + (work["grid_col"].to_numpy(dtype=np.float64) + 0.5) * cell_size_m
    if "local_y" not in work.columns:
        work["local_y"] = -eval_half_m + (work["grid_row"].to_numpy(dtype=np.float64) + 0.5) * cell_size_m
    if "block_id" not in work.columns:
        work["block_id"] = _block_50m_ids(
            work["local_x"].to_numpy(dtype=np.float64),
            work["local_y"].to_numpy(dtype=np.float64),
        )
    if "group_id" not in work.columns:
        work["group_id"] = work["block_id"]
    if "miss_reason" not in work.columns:
        work["miss_reason"] = np.where(work["valid"].to_numpy(dtype=bool), "", "missing_prediction")
    if "row_id" in work.columns:
        work = work.sort_values("row_id", kind="mergesort")

    has_pg = "path_gain" in work.columns
    group_keys = ["split", "cell_id", "earfcn", "grid_row", "grid_col"]

    records: list[dict[str, Any]] = []
    for key, grp in work.groupby(group_keys, sort=True):
        n_obs = int(len(grp))
        if n_obs < min_samples:
            continue
        sp, cid, ch, rr, cc = key
        meas_vals = grp["measured_dbm"].to_numpy(dtype=np.float64)
        if agg == "median":
            meas_agg = float(np.median(meas_vals))
        elif agg == "mean_dbm":
            meas_agg = float(np.mean(meas_vals))
        else:  # mean_mw
            meas_agg = float(10.0 * np.log10(np.mean(10.0 ** (meas_vals / 10.0))))

        pred_vals = grp["predicted_dbm"].to_numpy(dtype=np.float64)
        finite_preds = pred_vals[np.isfinite(pred_vals)]
        pred_agg = float(np.median(finite_preds)) if len(finite_preds) > 0 else float("nan")

        valid_agg = bool(np.all(grp["valid"].to_numpy(dtype=bool)) and np.isfinite(pred_agg))
        if valid_agg:
            miss_agg = ""
        else:
            reasons = [str(r) for r in grp["miss_reason"].tolist() if str(r)]
            miss_agg = reasons[0] if reasons else "missing_prediction"

        rec: dict[str, Any] = {
            "row_id": f"tile:{sp}:{int(ch)}:{int(cid)}:{int(rr)}:{int(cc)}",
            "cell_id": int(cid),
            "earfcn": int(ch),
            "local_x": float(np.mean(grp["local_x"].to_numpy(dtype=np.float64))),
            "local_y": float(np.mean(grp["local_y"].to_numpy(dtype=np.float64))),
            "grid_row": int(rr),
            "grid_col": int(cc),
            "block_id": _deterministic_mode_str(grp["block_id"]),
            "group_id": _deterministic_mode_str(grp["group_id"]),
            "split": str(sp),
            "measured_dbm": meas_agg,
            "predicted_dbm": pred_agg,
            "valid": valid_agg,
            "miss_reason": miss_agg,
            "n_obs": n_obs,
        }
        if has_pg:
            pg_vals = grp["path_gain"].to_numpy(dtype=np.float64)
            fin_pg = pg_vals[np.isfinite(pg_vals)]
            rec["path_gain"] = float(np.median(fin_pg)) if len(fin_pg) > 0 else float("nan")
        records.append(rec)

    cols = list(PREDICTION_COLUMNS) + ["n_obs"] + (["path_gain"] if has_pg else [])
    if not records:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(records, columns=cols)
    return out.sort_values(["split", "earfcn", "cell_id", "grid_row", "grid_col"], kind="mergesort").reset_index(
        drop=True
    )


# ---------------------------------------------------------------------------
# 4. Paired Cluster Bootstrap
# ---------------------------------------------------------------------------


def bootstrap_paired_diff(
    paired_df: pd.DataFrame,
    *,
    required_earfcns: Sequence[int] | None = None,
    n_samples: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
    group_col: str = "group_id",
    earfcn_col: str = "earfcn",
    measured_col: str = "measured_dbm",
    ref_pred_col: str = "ref_predicted_dbm",
    cand_pred_col: str = "cand_predicted_dbm",
) -> dict[str, Any]:
    """Paired cluster bootstrap over `group_id` preserving duplicate sampled clusters.

    Recomputes the equal-carrier paired MAE difference (`candidate - reference`) across
    `n_samples` resamples with replacement using a fixed seed. Returns
    `bootstrap_status="insufficient_support"` and `ci=None` when `< 2` clusters exist.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    if len(paired_df) == 0:
        return {
            "bootstrap_status": "insufficient_support",
            "reason": "no_matched_support_rows",
            "n_clusters": 0,
            "n_samples": int(n_samples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "point_estimate_db": None,
            "mean_db": None,
            "std_db": None,
            "ci_low_db": None,
            "ci_high_db": None,
            "ci": None,
            "n_valid_replicates": 0,
            "n_dropped_replicates": 0,
            "sparse_group_warning": True,
        }

    if group_col not in paired_df.columns:
        raise ValueError(f"paired_df missing cluster column '{group_col}'.")
    if earfcn_col not in paired_df.columns:
        raise ValueError(f"paired_df missing carrier column '{earfcn_col}'.")

    ea_arr = pd.to_numeric(paired_df[earfcn_col], errors="raise").to_numpy(dtype=np.int64)
    if required_earfcns is None:
        req_bands = sorted(int(c) for c in np.unique(ea_arr))
    else:
        req_bands = [int(c) for c in required_earfcns]

    if "abs_err_diff_db" in paired_df.columns:
        diff_arr = pd.to_numeric(paired_df["abs_err_diff_db"], errors="raise").to_numpy(dtype=np.float64)
    else:
        meas = pd.to_numeric(paired_df[measured_col], errors="raise").to_numpy(dtype=np.float64)
        ref_p = pd.to_numeric(paired_df[ref_pred_col], errors="raise").to_numpy(dtype=np.float64)
        cand_p = pd.to_numeric(paired_df[cand_pred_col], errors="raise").to_numpy(dtype=np.float64)
        diff_arr = np.abs(cand_p - meas) - np.abs(ref_p - meas)

    grp_arr = paired_df[group_col].astype(str).to_numpy()
    unique_groups = sorted(set(grp_arr.tolist()))
    n_groups = len(unique_groups)
    n_bands = len(req_bands)

    # Check carrier presence on matched support and compute point estimate
    per_band_means: list[float] = []
    missing_bands: list[int] = []
    for ch in req_bands:
        m = ea_arr == ch
        if not np.any(m):
            missing_bands.append(ch)
        else:
            per_band_means.append(float(np.mean(diff_arr[m])))

    point_est = float(np.mean(per_band_means)) if (len(missing_bands) == 0 and n_bands > 0) else None

    if missing_bands:
        return {
            "bootstrap_status": "insufficient_support",
            "reason": f"missing_matched_support_for_carriers:{missing_bands}",
            "n_clusters": int(n_groups),
            "n_samples": int(n_samples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "point_estimate_db": None,
            "mean_db": None,
            "std_db": None,
            "ci_low_db": None,
            "ci_high_db": None,
            "ci": None,
            "n_valid_replicates": 0,
            "n_dropped_replicates": int(n_samples),
            "sparse_group_warning": True,
        }

    if n_groups < 2:
        return {
            "bootstrap_status": "insufficient_support",
            "reason": "fewer_than_two_clusters",
            "n_clusters": int(n_groups),
            "n_samples": int(n_samples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "point_estimate_db": point_est,
            "mean_db": None,
            "std_db": None,
            "ci_low_db": None,
            "ci_high_db": None,
            "ci": None,
            "n_valid_replicates": 0,
            "n_dropped_replicates": 0,
            "sparse_group_warning": True,
        }

    # Build (G, C) cluster sufficient-statistics matrices so duplicate draws are preserved exactly
    grp_to_idx = {g: i for i, g in enumerate(unique_groups)}
    band_to_idx = {ch: i for i, ch in enumerate(req_bands)}

    cluster_count = np.zeros((n_groups, n_bands), dtype=np.float64)
    cluster_sum_diff = np.zeros((n_groups, n_bands), dtype=np.float64)

    g_indices = np.array([grp_to_idx[g] for g in grp_arr.tolist()], dtype=np.int64)
    for ch, b_idx in band_to_idx.items():
        mask = ea_arr == ch
        if np.any(mask):
            np.add.at(cluster_count[:, b_idx], g_indices[mask], 1.0)
            np.add.at(cluster_sum_diff[:, b_idx], g_indices[mask], diff_arr[mask])

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_groups, size=(int(n_samples), n_groups))

    # Multiplicity weight matrix W[b, g] = times cluster g appeared in replicate b (preserves duplicates!)
    weights = np.zeros((int(n_samples), n_groups), dtype=np.float64)
    row_idx = np.repeat(np.arange(int(n_samples), dtype=np.int64), n_groups)
    np.add.at(weights, (row_idx, draws.ravel()), 1.0)

    total_count = weights @ cluster_count  # (B, C)
    total_sum_diff = weights @ cluster_sum_diff  # (B, C)

    valid_rep = np.all(total_count > 0.0, axis=1)
    n_valid_rep = int(np.sum(valid_rep))
    n_dropped_rep = int(n_samples) - n_valid_rep

    if n_valid_rep == 0:
        return {
            "bootstrap_status": "insufficient_support",
            "reason": "no_valid_bootstrap_replicates",
            "n_clusters": int(n_groups),
            "n_samples": int(n_samples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "point_estimate_db": point_est,
            "mean_db": None,
            "std_db": None,
            "ci_low_db": None,
            "ci_high_db": None,
            "ci": None,
            "n_valid_replicates": 0,
            "n_dropped_replicates": int(n_dropped_rep),
            "sparse_group_warning": True,
        }

    band_diffs = total_sum_diff[valid_rep] / total_count[valid_rep]  # (B_valid, C)
    boot_vals = np.mean(band_diffs, axis=1)  # equal-carrier paired MAE diff per replicate

    alpha = 1.0 - float(confidence_level)
    ci_low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "bootstrap_status": "OK",
        "reason": None,
        "n_clusters": int(n_groups),
        "n_samples": int(n_samples),
        "seed": int(seed),
        "confidence_level": float(confidence_level),
        "point_estimate_db": point_est,
        "mean_db": float(np.mean(boot_vals)),
        "std_db": float(np.std(boot_vals, ddof=1)) if n_valid_rep > 1 else 0.0,
        "ci_low_db": ci_low,
        "ci_high_db": ci_high,
        "ci": [ci_low, ci_high],
        "n_valid_replicates": n_valid_rep,
        "n_dropped_replicates": n_dropped_rep,
        "sparse_group_warning": bool((n_groups < 12) or (n_dropped_rep > 0)),
    }


# ---------------------------------------------------------------------------
# 5. Core Scoring Engine (`score`)
# ---------------------------------------------------------------------------


def _infer_effective_path_gain(
    pred_dbm: np.ndarray,
    valid: np.ndarray,
    miss_reason: np.ndarray,
    path_gain: np.ndarray | None,
) -> np.ndarray:
    """Derive non-negative effective path_gain for DEC-003 loss scoring without crashing on corrupt pg."""
    if path_gain is not None:
        pg = np.asarray(path_gain, dtype=np.float64)
        return np.where(np.isfinite(pg) & (pg > 0.0), pg, 0.0)
    # Infer positive path gain from valid hits OR finite predictions below -135 dBm floor
    mr = np.asarray(miss_reason, dtype=object)
    has_pos = (valid | (mr == "below_min_sim_rsrp")) & np.isfinite(pred_dbm)
    return np.where(has_pos, 1.0, 0.0)


def _compute_paired_error_stats(meas: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Compute residual = pred - meas stats on already-validated paired arrays."""
    n = int(len(meas))
    if n == 0:
        return {
            "mae_db": None,
            "mae_reason": "zero_valid_predictions",
            "bias_db": None,
            "rmse_db": None,
            "p90_abs_err_db": None,
            "pearson_r": None,
            "pearson_r_reason": "zero_valid_predictions",
        }

    residual = pred - meas
    abs_err = np.abs(residual)

    if n < 2:
        r_val: float | None = None
        r_reason: str | None = "fewer_than_two_valid_rows"
    else:
        std_m = float(np.std(meas))
        std_p = float(np.std(pred))
        if std_m == 0.0 and std_p == 0.0:
            r_val = None
            r_reason = "constant_measured_and_predicted"
        elif std_m == 0.0:
            r_val = None
            r_reason = "constant_measured"
        elif std_p == 0.0:
            r_val = None
            r_reason = "constant_predicted"
        else:
            corr = float(np.corrcoef(meas, pred)[0, 1])
            if math.isfinite(corr):
                r_val = float(np.clip(corr, -1.0, 1.0))
                r_reason = None
            else:
                r_val = None
                r_reason = "nonfinite_correlation"

    return {
        "mae_db": float(np.mean(abs_err)),
        "mae_reason": None,
        "bias_db": float(np.mean(residual)),
        "rmse_db": float(np.sqrt(np.mean(residual**2))),
        "p90_abs_err_db": float(np.percentile(abs_err, 90)),
        "pearson_r": r_val,
        "pearson_r_reason": r_reason,
    }


def _equal_weighted_summary(
    by_earfcn: Mapping[str, Mapping[str, Any]],
    required_earfcns: Sequence[int],
    *,
    blocked: bool,
) -> dict[str, Any]:
    """Compute strictly equal-weighted averages across all required carriers."""
    if blocked or len(required_earfcns) == 0:
        return {
            "n_carriers": len(required_earfcns),
            "n_eligible_total": int(sum(int(by_earfcn[str(ch)]["n_eligible"]) for ch in required_earfcns)),
            "n_valid_total": int(sum(int(by_earfcn[str(ch)]["n_valid"]) for ch in required_earfcns)),
            "valid_pct": None,
            "mae_db": None,
            "mae_reason": "missing_required_earfcn",
            "bias_db": None,
            "rmse_db": None,
            "p90_abs_err_db": None,
            "pearson_r": None,
            "pearson_r_reason": "missing_required_earfcn",
            "legacy_penalized_loss_db": None,
            "smooth_monotonic_loss_db": None,
        }

    def _mean_if_all_defined(field: str) -> float | None:
        vals = [by_earfcn[str(ch)][field] for ch in required_earfcns]
        if any(v is None for v in vals):
            return None
        return float(np.mean([float(v) for v in vals]))

    mae = _mean_if_all_defined("mae_db")
    r_val = _mean_if_all_defined("pearson_r")
    return {
        "n_carriers": len(required_earfcns),
        "n_eligible_total": int(sum(int(by_earfcn[str(ch)]["n_eligible"]) for ch in required_earfcns)),
        "n_valid_total": int(sum(int(by_earfcn[str(ch)]["n_valid"]) for ch in required_earfcns)),
        "valid_pct": _mean_if_all_defined("valid_pct"),
        "mae_db": mae,
        "mae_reason": None if mae is not None else "undefined_in_one_or_more_carriers",
        "bias_db": _mean_if_all_defined("bias_db"),
        "rmse_db": _mean_if_all_defined("rmse_db"),
        "p90_abs_err_db": _mean_if_all_defined("p90_abs_err_db"),
        "pearson_r": r_val,
        "pearson_r_reason": None if r_val is not None else "undefined_in_one_or_more_carriers",
        "legacy_penalized_loss_db": _mean_if_all_defined("legacy_penalized_loss_db"),
        "smooth_monotonic_loss_db": _mean_if_all_defined("smooth_monotonic_loss_db"),
    }


def _score_single_unit(
    ref_aligned: pd.DataFrame,
    cand_aligned: pd.DataFrame | None,
    resolved_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Score reference (and optional candidate on matched support) for one observation unit."""
    req_bands: list[int] = list(resolved_policy["required_earfcns"])
    miss_penalty = float(resolved_policy["miss_penalty_db"])
    s_floor = float(resolved_policy["smooth_floor_dbm"])
    s_tau = float(resolved_policy["smooth_tau_db"])
    s_delta = float(resolved_policy["smooth_huber_delta_db"])
    s_min_pen = float(resolved_policy["smooth_min_miss_penalty_db"])
    base_pp = float(resolved_policy["support_loss_base_pp"])
    min_tiles = float(resolved_policy["support_loss_min_tiles"])
    rep_std_spec = resolved_policy["repeat_seed_support_std_pp"]

    ea_arr = ref_aligned["earfcn"].to_numpy(dtype=np.int64)
    meas_arr = ref_aligned["measured_dbm"].to_numpy(dtype=np.float64)
    grp_arr = ref_aligned["group_id"].astype(str).to_numpy()

    ref_pred = ref_aligned["predicted_dbm"].to_numpy(dtype=np.float64)
    ref_valid = ref_aligned["valid"].to_numpy(dtype=bool) & np.isfinite(ref_pred) & np.isfinite(meas_arr)
    ref_mr = ref_aligned["miss_reason"].to_numpy(dtype=object)
    ref_pg = _infer_effective_path_gain(
        ref_pred,
        ref_valid,
        ref_mr,
        ref_aligned["path_gain"].to_numpy(dtype=np.float64) if "path_gain" in ref_aligned.columns else None,
    )

    if cand_aligned is not None:
        cand_pred = cand_aligned["predicted_dbm"].to_numpy(dtype=np.float64)
        cand_valid = cand_aligned["valid"].to_numpy(dtype=bool) & np.isfinite(cand_pred) & np.isfinite(meas_arr)
        cand_mr = cand_aligned["miss_reason"].to_numpy(dtype=object)
        cand_pg = _infer_effective_path_gain(
            cand_pred,
            cand_valid,
            cand_mr,
            cand_aligned["path_gain"].to_numpy(dtype=np.float64) if "path_gain" in cand_aligned.columns else None,
        )
    else:
        cand_pred = None
        cand_valid = None
        cand_pg = None

    blocked_reasons: list[str] = []
    ref_by_earfcn: dict[str, dict[str, Any]] = {}
    cand_by_earfcn: dict[str, dict[str, Any]] = {}
    ms_by_earfcn: dict[str, dict[str, Any]] = {}
    failed_guard_earfcns: list[int] = []

    for ch in req_bands:
        ch_key = str(ch)
        band_name = _band_name_safe(ch)
        mask = ea_arr == ch
        n_elig = int(np.sum(mask))

        if n_elig == 0:
            blocked_reasons.append(f"missing_required_earfcn:{ch}")
            empty_band = {
                "earfcn": int(ch),
                "band_name": band_name,
                "n_eligible": 0,
                "n_valid": 0,
                "valid_pct": None,
                "mae_db": None,
                "mae_reason": "no_eligible_rows",
                "bias_db": None,
                "rmse_db": None,
                "p90_abs_err_db": None,
                "pearson_r": None,
                "pearson_r_reason": "no_eligible_rows",
                "legacy_penalized_loss_db": None,
                "smooth_monotonic_loss_db": None,
            }
            ref_by_earfcn[ch_key] = dict(empty_band)
            if cand_aligned is not None:
                cand_by_earfcn[ch_key] = dict(empty_band)
                ms_by_earfcn[ch_key] = {
                    "earfcn": int(ch),
                    "band_name": band_name,
                    "n_eligible": 0,
                    "kept_valid": 0,
                    "lost_valid": 0,
                    "gained_valid": 0,
                    "both_missing": 0,
                    "ref_valid_pct": None,
                    "cand_valid_pct": None,
                    "support_delta_pp": None,
                    "support_loss_pp": None,
                    "support_guard_limit_pp": None,
                    "support_guard_passed": False,
                    "ref_common_mae_db": None,
                    "cand_common_mae_db": None,
                    "paired_mae_diff_db": None,
                    "paired_mae_diff_reason": "no_eligible_rows",
                    "ref_common_bias_db": None,
                    "cand_common_bias_db": None,
                    "paired_bias_diff_db": None,
                    "ref_common_rmse_db": None,
                    "cand_common_rmse_db": None,
                    "paired_rmse_diff_db": None,
                    "ref_common_p90_abs_err_db": None,
                    "cand_common_p90_abs_err_db": None,
                    "paired_p90_diff_db": None,
                    "legacy_penalized_loss_diff_db": None,
                    "smooth_monotonic_loss_diff_db": None,
                }
                failed_guard_earfcns.append(int(ch))
            continue

        m_ch = meas_arr[mask]
        rp_ch = ref_pred[mask]
        rv_ch = ref_valid[mask]
        rpg_ch = ref_pg[mask]

        ref_err_stats = _compute_paired_error_stats(m_ch[rv_ch], rp_ch[rv_ch])
        ref_n_valid = int(np.sum(rv_ch))
        ref_valid_pct = float(100.0 * ref_n_valid / n_elig)
        ref_legacy = compute_legacy_penalized_loss(m_ch, rp_ch, rv_ch, miss_penalty_db=miss_penalty)
        ref_smooth = float(
            np.mean(
                compute_smooth_monotonic_loss(
                    m_ch,
                    rp_ch,
                    rpg_ch,
                    floor_dbm=s_floor,
                    tau_db=s_tau,
                    huber_delta_db=s_delta,
                    min_miss_penalty_db=s_min_pen,
                )
            )
        )
        ref_by_earfcn[ch_key] = {
            "earfcn": int(ch),
            "band_name": band_name,
            "n_eligible": n_elig,
            "n_valid": ref_n_valid,
            "valid_pct": ref_valid_pct,
            **ref_err_stats,
            "legacy_penalized_loss_db": ref_legacy,
            "smooth_monotonic_loss_db": ref_smooth,
        }

        if cand_aligned is not None and cand_pred is not None and cand_valid is not None and cand_pg is not None:
            cp_ch = cand_pred[mask]
            cv_ch = cand_valid[mask]
            cpg_ch = cand_pg[mask]

            cand_err_stats = _compute_paired_error_stats(m_ch[cv_ch], cp_ch[cv_ch])
            cand_n_valid = int(np.sum(cv_ch))
            cand_valid_pct = float(100.0 * cand_n_valid / n_elig)
            cand_legacy = compute_legacy_penalized_loss(m_ch, cp_ch, cv_ch, miss_penalty_db=miss_penalty)
            cand_smooth = float(
                np.mean(
                    compute_smooth_monotonic_loss(
                        m_ch,
                        cp_ch,
                        cpg_ch,
                        floor_dbm=s_floor,
                        tau_db=s_tau,
                        huber_delta_db=s_delta,
                        min_miss_penalty_db=s_min_pen,
                    )
                )
            )
            cand_by_earfcn[ch_key] = {
                "earfcn": int(ch),
                "band_name": band_name,
                "n_eligible": n_elig,
                "n_valid": cand_n_valid,
                "valid_pct": cand_valid_pct,
                **cand_err_stats,
                "legacy_penalized_loss_db": cand_legacy,
                "smooth_monotonic_loss_db": cand_smooth,
            }

            common = rv_ch & cv_ch
            kept_valid = int(np.sum(common))
            lost_valid = int(np.sum(rv_ch & ~cv_ch))
            gained_valid = int(np.sum(~rv_ch & cv_ch))
            both_missing = int(np.sum(~rv_ch & ~cv_ch))

            support_delta_pp = float(cand_valid_pct - ref_valid_pct)
            support_loss_pp = float(max(0.0, -support_delta_pp))
            rep_std_pp = _repeat_std_for_carrier(rep_std_spec, ch)
            guard_limit_pp = float(max(base_pp, (100.0 * min_tiles) / n_elig, 2.0 * rep_std_pp))
            guard_passed = bool(support_loss_pp <= guard_limit_pp + 1e-12)
            if not guard_passed:
                failed_guard_earfcns.append(int(ch))

            ref_c = _compute_paired_error_stats(m_ch[common], rp_ch[common])
            cand_c = _compute_paired_error_stats(m_ch[common], cp_ch[common])

            paired_mae_diff = (
                float(cand_c["mae_db"] - ref_c["mae_db"])
                if (cand_c["mae_db"] is not None and ref_c["mae_db"] is not None)
                else None
            )
            paired_bias_diff = (
                float(cand_c["bias_db"] - ref_c["bias_db"])
                if (cand_c["bias_db"] is not None and ref_c["bias_db"] is not None)
                else None
            )
            paired_rmse_diff = (
                float(cand_c["rmse_db"] - ref_c["rmse_db"])
                if (cand_c["rmse_db"] is not None and ref_c["rmse_db"] is not None)
                else None
            )
            paired_p90_diff = (
                float(cand_c["p90_abs_err_db"] - ref_c["p90_abs_err_db"])
                if (cand_c["p90_abs_err_db"] is not None and ref_c["p90_abs_err_db"] is not None)
                else None
            )

            ms_by_earfcn[ch_key] = {
                "earfcn": int(ch),
                "band_name": band_name,
                "n_eligible": n_elig,
                "kept_valid": kept_valid,
                "lost_valid": lost_valid,
                "gained_valid": gained_valid,
                "both_missing": both_missing,
                "ref_valid_pct": ref_valid_pct,
                "cand_valid_pct": cand_valid_pct,
                "support_delta_pp": support_delta_pp,
                "support_loss_pp": support_loss_pp,
                "support_guard_limit_pp": guard_limit_pp,
                "support_guard_passed": guard_passed,
                "ref_common_mae_db": ref_c["mae_db"],
                "cand_common_mae_db": cand_c["mae_db"],
                "paired_mae_diff_db": paired_mae_diff,
                "paired_mae_diff_reason": None if paired_mae_diff is not None else "zero_common_valid_rows",
                "ref_common_bias_db": ref_c["bias_db"],
                "cand_common_bias_db": cand_c["bias_db"],
                "paired_bias_diff_db": paired_bias_diff,
                "ref_common_rmse_db": ref_c["rmse_db"],
                "cand_common_rmse_db": cand_c["rmse_db"],
                "paired_rmse_diff_db": paired_rmse_diff,
                "ref_common_p90_abs_err_db": ref_c["p90_abs_err_db"],
                "cand_common_p90_abs_err_db": cand_c["p90_abs_err_db"],
                "paired_p90_diff_db": paired_p90_diff,
                "legacy_penalized_loss_diff_db": float(cand_legacy - ref_legacy),
                "smooth_monotonic_loss_diff_db": float(cand_smooth - ref_smooth),
            }

    blocked = len(blocked_reasons) > 0
    ref_eq = _equal_weighted_summary(ref_by_earfcn, req_bands, blocked=blocked)
    ref_block = {"by_earfcn": ref_by_earfcn, "equal_weighted": ref_eq}

    if cand_aligned is None or cand_pred is None or cand_valid is None:
        return {
            "status": "BLOCKED" if blocked else "OK",
            "blocked_reasons": blocked_reasons,
            "reference": ref_block,
            "candidate": None,
            "matched_support": None,
            "support_guard": None,
            "bootstrap": None,
        }

    cand_eq = _equal_weighted_summary(cand_by_earfcn, req_bands, blocked=blocked)
    cand_block = {"by_earfcn": cand_by_earfcn, "equal_weighted": cand_eq}

    def _ms_mean(field: str) -> float | None:
        if blocked or not req_bands:
            return None
        vals = [ms_by_earfcn[str(ch)][field] for ch in req_bands]
        if any(v is None for v in vals):
            return None
        return float(np.mean([float(v) for v in vals]))

    ms_eq = {
        "n_carriers": len(req_bands),
        "kept_valid_total": int(sum(ms_by_earfcn[str(ch)]["kept_valid"] for ch in req_bands)),
        "lost_valid_total": int(sum(ms_by_earfcn[str(ch)]["lost_valid"] for ch in req_bands)),
        "gained_valid_total": int(sum(ms_by_earfcn[str(ch)]["gained_valid"] for ch in req_bands)),
        "both_missing_total": int(sum(ms_by_earfcn[str(ch)]["both_missing"] for ch in req_bands)),
        "ref_common_mae_db": _ms_mean("ref_common_mae_db"),
        "cand_common_mae_db": _ms_mean("cand_common_mae_db"),
        "paired_mae_diff_db": _ms_mean("paired_mae_diff_db"),
        "paired_bias_diff_db": _ms_mean("paired_bias_diff_db"),
        "paired_rmse_diff_db": _ms_mean("paired_rmse_diff_db"),
        "paired_p90_diff_db": _ms_mean("paired_p90_diff_db"),
        "support_delta_pp": _ms_mean("support_delta_pp"),
        "legacy_penalized_loss_diff_db": _ms_mean("legacy_penalized_loss_diff_db"),
        "smooth_monotonic_loss_diff_db": _ms_mean("smooth_monotonic_loss_diff_db"),
    }

    common_all = ref_valid & cand_valid & np.isin(ea_arr, np.array(req_bands, dtype=np.int64))
    paired_df = pd.DataFrame(
        {
            "earfcn": ea_arr[common_all],
            "group_id": grp_arr[common_all],
            "measured_dbm": meas_arr[common_all],
            "ref_predicted_dbm": ref_pred[common_all],
            "cand_predicted_dbm": cand_pred[common_all],
        }
    )
    boot_res = bootstrap_paired_diff(
        paired_df,
        required_earfcns=req_bands,
        n_samples=int(resolved_policy["bootstrap_samples"]),
        seed=int(resolved_policy["bootstrap_seed"]),
        confidence_level=float(resolved_policy["confidence_level"]),
    )

    support_guard = {
        "passed": bool((not blocked) and (len(failed_guard_earfcns) == 0)),
        "failed_earfcns": failed_guard_earfcns,
        "base_limit_pp": base_pp,
        "min_tiles_allowance": min_tiles,
    }

    return {
        "status": "BLOCKED" if blocked else "OK",
        "blocked_reasons": blocked_reasons,
        "reference": ref_block,
        "candidate": cand_block,
        "matched_support": {
            "by_earfcn": ms_by_earfcn,
            "equal_weighted": ms_eq,
        },
        "support_guard": support_guard,
        "bootstrap": boot_res,
    }


def _normalize_prediction_frame(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate join integrity, reject Tier-2/phone rows, and strip buffer_excluded transparently."""
    _check_not_tier2_or_phone(df, label)
    if "row_id" not in df.columns:
        raise ValueError(f"{label} must contain 'row_id' column.")
    validate_join_integrity(df)

    work = df.copy()
    work["row_id"] = work["row_id"].astype(str)
    ea_arr = _resolve_earfcn_array(work)
    work["earfcn"] = ea_arr

    is_buf, buf_counts = _count_buffer_excluded(work, ea_arr)
    if buf_counts["total"] > 0:
        logger.info(
            "Excluded %d buffer_excluded rows from %s (by_earfcn=%s).",
            buf_counts["total"],
            label,
            buf_counts["by_earfcn"],
        )
        work = work.loc[~is_buf].copy().reset_index(drop=True)
    else:
        work = work.reset_index(drop=True)

    return work, buf_counts


def _align_predictions_to_eligible(
    elig: pd.DataFrame,
    pred: pd.DataFrame,
) -> pd.DataFrame:
    """Left-align predictions to eligible row_ids; unmatched rows become invalid misses."""
    pred_cols = ["row_id", "predicted_dbm", "valid"]
    if "miss_reason" in pred.columns:
        pred_cols.append("miss_reason")
    if "path_gain" in pred.columns:
        pred_cols.append("path_gain")

    keys = ["earfcn"] + (["cell_id"] if "cell_id" in elig and "cell_id" in pred else [])
    matched = elig[["row_id", *keys]].merge(pred[["row_id", *keys]], on="row_id",
                                             validate="one_to_one", suffixes=("_eligible", "_pred"))
    for key in keys:
        left, right = matched[key + "_eligible"], matched[key + "_pred"]
        if left.isna().any() or right.isna().any() or not left.eq(right).all():
            raise ValueError(f"Prediction {key} mismatch for matched row_id.")
    p_sub = pred.loc[:, pred_cols].copy()
    p_sub["valid"] = p_sub["valid"].fillna(False).astype(bool)

    base_cols = [c for c in elig.columns if c not in {"predicted_dbm", "valid", "miss_reason", "path_gain"}]
    merged = elig.loc[:, base_cols].merge(p_sub, on="row_id", how="left", validate="one_to_one")

    unmatched = merged["valid"].isna().to_numpy(dtype=bool)
    merged["valid"] = merged["valid"].fillna(False).astype(bool)
    merged["predicted_dbm"] = pd.to_numeric(merged["predicted_dbm"], errors="coerce").astype(np.float64)
    if "miss_reason" not in merged.columns:
        merged["miss_reason"] = np.where(merged["valid"].to_numpy(dtype=bool), "", "missing_prediction")
    else:
        mr = merged["miss_reason"].astype(object)
        mr = mr.where(~unmatched, "missing_prediction")
        mr = mr.fillna("")
        merged["miss_reason"] = mr

    if "group_id" not in merged.columns:
        if "block_id" in merged.columns:
            merged["group_id"] = merged["block_id"].astype(str)
        else:
            merged["group_id"] = "default_group"
    if "split" not in merged.columns:
        merged["split"] = "unspecified"
    if "measured_dbm" not in merged.columns and "rsrp_dbm" in merged.columns:
        merged["measured_dbm"] = pd.to_numeric(merged["rsrp_dbm"], errors="coerce").astype(np.float64)
    else:
        merged["measured_dbm"] = pd.to_numeric(merged["measured_dbm"], errors="coerce").astype(np.float64)

    return merged


def score(
    reference: pd.DataFrame,
    candidate: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    policy: Mapping[str, Any] | None = None,
    *,
    tier2_summary: Mapping[str, Any] | None = None,
    phone_summary: Mapping[str, Any] | None = None,
    outdoor_hit_pct: float | None = None,
) -> dict[str, Any]:
    """Compare reference and candidate predictions on identical matched support.

    Validates zero duplicate `row_id`, excludes `buffer_excluded` rows transparently with
    counts, enforces equal-weighted carrier averages across `required_earfcns`, runs paired
    cluster bootstrap on `group_id`, checks the `DEC-004` noise-calibrated support guard,
    computes raw-row and 10 m link-tile (`min_samples=1, 3, 20`) diagnostics, and keeps
    Tier-2 / phone summaries strictly segregated.
    """
    resolved = _resolve_policy(policy)

    ref_clean, ref_buf = _normalize_prediction_frame(reference, "reference")
    cand_clean: pd.DataFrame | None = None
    if candidate is not None:
        cand_clean, _ = _normalize_prediction_frame(candidate, "candidate")

    if eligible is not None:
        elig_clean, elig_buf = _normalize_prediction_frame(eligible, "eligible")
    else:
        elig_clean = ref_clean.copy()
        elig_buf = ref_buf

    active_splits = resolved.get("active_splits")
    if active_splits is not None:
        if "split" not in elig_clean.columns:
            raise ValueError("active_splits requires explicit split labels.")
        allowed = {str(s) for s in active_splits} - {"buffer_excluded"}
        elig_clean = elig_clean.loc[elig_clean["split"].astype(str).isin(allowed)].copy().reset_index(drop=True)

    ref_aligned = _align_predictions_to_eligible(elig_clean, ref_clean)
    cand_aligned = _align_predictions_to_eligible(elig_clean, cand_clean) if cand_clean is not None else None

    for aligned in (ref_aligned, cand_aligned):
        if aligned is not None:
            below = aligned["predicted_dbm"] < resolved["min_simulated_rsrp_dbm"]
            aligned.loc[below & aligned["valid"], "miss_reason"] = "below_min_sim_rsrp"
            aligned.loc[below, "valid"] = False
    raw_result = _score_single_unit(ref_aligned, cand_aligned, resolved)

    # 10 m Link-tile diagnostics (min_samples=1, 3, 20)
    tile_agg = str(resolved["tile_agg"])
    min_samples_list = list(resolved["min_samples_list"])
    link_tiles_report: dict[str, Any] = {}
    can_tile = _has_tile_columns(ref_aligned)

    if can_tile:
        ref_tiles_base = aggregate_link_tiles(ref_aligned, agg=tile_agg, min_samples=1)
        cand_tiles_base = (
            aggregate_link_tiles(cand_aligned, agg=tile_agg, min_samples=1)
            if cand_aligned is not None
            else None
        )
        for ms in min_samples_list:
            rt_ms = ref_tiles_base.loc[ref_tiles_base["n_obs"] >= ms].copy().reset_index(drop=True)
            if cand_tiles_base is not None:
                ct_ms = cand_tiles_base.loc[cand_tiles_base["n_obs"] >= ms].copy().reset_index(drop=True)
                ct_aligned = _align_predictions_to_eligible(rt_ms, ct_ms)
            else:
                ct_aligned = None
            link_tiles_report[str(ms)] = _score_single_unit(rt_ms, ct_aligned, resolved)
    else:
        link_tiles_report = {
            "status": "unavailable",
            "reason": "missing_spatial_grid_columns",
        }

    requested_unit = str(resolved.get("primary_unit", "raw_row"))
    if requested_unit == "link_tile":
        if not can_tile:
            raise ValueError(
                "primary_unit='link_tile' requested, but input DataFrame lacks spatial tile columns "
                "('cell_id' and ('grid_row','grid_col') or ('local_x','local_y'))."
            )
        primary_key = "1" if "1" in link_tiles_report else str(min_samples_list[0])
        primary_result = link_tiles_report[primary_key]
        active_unit = "link_tile"
    elif requested_unit == "raw_row":
        primary_result = raw_result
        active_unit = "raw_row"
    else:
        raise ValueError(f"Unsupported primary_unit '{requested_unit}'; expected 'raw_row' or 'link_tile'.")

    report: dict[str, Any] = {
        "status": primary_result["status"],
        "blocked_reasons": list(primary_result["blocked_reasons"]),
        "primary_unit": active_unit,
        "required_earfcns": list(resolved["required_earfcns"]),
        "policy": dict(resolved),
        "buffer_excluded_counts": elig_buf,
        "reference": primary_result["reference"],
        "candidate": primary_result["candidate"],
        "matched_support": primary_result["matched_support"],
        "support_guard": primary_result["support_guard"],
        "bootstrap": primary_result["bootstrap"],
        "raw_row": raw_result,
        "link_tiles": link_tiles_report,
        "companion_summaries": {
            "tier2_scanner": dict(tier2_summary) if tier2_summary is not None else None,
            "phone_drive_test": dict(phone_summary) if phone_summary is not None else None,
            "map_outdoor_hit_pct": float(outdoor_hit_pct) if outdoor_hit_pct is not None else None,
        },
    }
    return _sanitize_json_value(report)


# ---------------------------------------------------------------------------
# 6. Support transitions table & atomic artifact persistence
# ---------------------------------------------------------------------------


def build_support_table(metrics_report: Mapping[str, Any]) -> pd.DataFrame:
    """Extract a canonical per-carrier support & paired-comparison DataFrame for `support.csv`."""
    req_bands = [int(ch) for ch in metrics_report.get("required_earfcns", DEFAULT_REQUIRED_EARFCNS)]
    unit = str(metrics_report.get("primary_unit", "raw_row"))
    ref_by = (metrics_report.get("reference") or {}).get("by_earfcn", {})
    cand_by = (metrics_report.get("candidate") or {}).get("by_earfcn", {}) if metrics_report.get("candidate") else {}
    ms_by = (
        (metrics_report.get("matched_support") or {}).get("by_earfcn", {})
        if metrics_report.get("matched_support")
        else {}
    )
    buf_by = (metrics_report.get("buffer_excluded_counts") or {}).get("by_earfcn", {})

    rows: list[dict[str, Any]] = []
    for ch in req_bands:
        k = str(ch)
        r = ref_by.get(k, {})
        c = cand_by.get(k, {})
        m = ms_by.get(k, {})
        rows.append(
            {
                "earfcn": ch,
                "band_name": r.get("band_name", _band_name_safe(ch)),
                "unit": unit,
                "n_eligible": r.get("n_eligible", 0),
                "ref_n_valid": r.get("n_valid", 0),
                "ref_valid_pct": r.get("valid_pct"),
                "cand_n_valid": c.get("n_valid"),
                "cand_valid_pct": c.get("valid_pct"),
                "kept_valid": m.get("kept_valid"),
                "lost_valid": m.get("lost_valid"),
                "gained_valid": m.get("gained_valid"),
                "both_missing": m.get("both_missing"),
                "support_delta_pp": m.get("support_delta_pp"),
                "support_loss_pp": m.get("support_loss_pp"),
                "support_guard_limit_pp": m.get("support_guard_limit_pp"),
                "support_guard_passed": m.get("support_guard_passed"),
                "ref_common_mae_db": m.get("ref_common_mae_db"),
                "cand_common_mae_db": m.get("cand_common_mae_db"),
                "paired_mae_diff_db": m.get("paired_mae_diff_db"),
                "ref_legacy_loss_db": r.get("legacy_penalized_loss_db"),
                "cand_legacy_loss_db": c.get("legacy_penalized_loss_db"),
                "ref_smooth_loss_db": r.get("smooth_monotonic_loss_db"),
                "cand_smooth_loss_db": c.get("smooth_monotonic_loss_db"),
                "buffer_excluded_count": int(buf_by.get(k, 0)),
            }
        )
    return pd.DataFrame(rows)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_json_value(payload)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            json.dump(sanitized, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        return path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        return path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, raw_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(raw_name)
        df.to_parquet(tmp_path, index=False)
        with tmp_path.open("r+b") as f:  # Windows requires write access for fsync.
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        return path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_scoring_artifacts(
    out_dir: str | Path,
    *,
    metrics_report: Mapping[str, Any],
    predictions_df: pd.DataFrame | None = None,
    support_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Atomically persist `metrics.json`, `support.csv`, and optional `predictions.parquet`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, str] = {}
    hashes: dict[str, str] = {}

    p_metrics = _atomic_write_json(target_dir / "metrics.json", metrics_report)
    paths["metrics.json"] = str(p_metrics)
    hashes["metrics.json"] = _sha256_file(p_metrics)

    sup_df = support_df if support_df is not None else build_support_table(metrics_report)
    p_support = _atomic_write_csv(target_dir / "support.csv", sup_df)
    paths["support.csv"] = str(p_support)
    hashes["support.csv"] = _sha256_file(p_support)

    if predictions_df is not None:
        p_preds = _atomic_write_parquet(target_dir / "predictions.parquet", predictions_df)
        paths["predictions.parquet"] = str(p_preds)
        hashes["predictions.parquet"] = _sha256_file(p_preds)

    return {
        "out_dir": str(target_dir),
        "paths": paths,
        "sha256": hashes,
    }
