"""Three-strategy spatial splitting, leakage audits, and atomic artifact persistence (W1-02).

100% pure-CPU module with zero GPU library imports (`mitsuba`, `sionna`, `drjit`).

Strategies implemented under one unified column schema
(`row_id`, `strategy`, `split`, `group_id`, `buffer_m`) and standardized split enum
`{"fit", "val", "outer_holdout", "buffer_excluded", "external_region"}`:

1. `spatial_block`: Exact legacy 50 m 70/30 `outer_holdout` + seeded 150 m (approved `DEC-002`; or 200 m / 100 m)
   exact-multiple inner ~80/20 `fit`/`val` neighborhoods.
2. `road_segment`: Chronological `(measurement_id, time)` snapshot deduplication,
   stationary GPS jitter suppression (`ds < 5 m`), non-transitive heading-aware corridor
   merging (`<= 25 deg` axial, `>= 50%` overlap within `25 m`), and symmetric Euclidean
   separation buffers (`buffer_m`) on both raw points and 10 m tile centers supporting
   `mode_2a`, `mode_2b_week2`, and `mode_2b_full`.
3. `independent_region`: Deterministic Vienna external-region search enforcing exact
   Chebyshev (L_inf) disjointness `max(|dx|, |dy|) > 2 * sim_half_m`, GeoTIFF bounds,
   programmatic cell/row disjointness, and 4-EARFCN coverage.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

VALID_SPLITS: tuple[str, ...] = (
    "fit",
    "val",
    "outer_holdout",
    "buffer_excluded",
    "external_region",
)
VALID_STRATEGIES: tuple[str, ...] = (
    "spatial_block",
    "road_segment",
    "independent_region",
)
UNIFIED_SPLIT_COLUMNS: tuple[str, ...] = (
    "row_id",
    "strategy",
    "split",
    "group_id",
    "buffer_m",
)
DEFAULT_REQUIRED_EARFCNS: tuple[int, ...] = (6250, 1700, 1871, 2850)


# ---------------------------------------------------------------------------
# 1. Pure legacy outer mask, stable row IDs, and join integrity helpers
# ---------------------------------------------------------------------------


def assign_spatial_train_mask(
    local_x: np.ndarray | pd.Series,
    local_y: np.ndarray | pd.Series,
    block_size_m: float = 50.0,
) -> np.ndarray:
    """Bit-exact pure-NumPy copy of `src/calibrate.py:25-34` (True=train, False=holdout)."""
    bx = np.floor(np.asarray(local_x, dtype=np.float64) / block_size_m).astype(np.int64)
    by = np.floor(np.asarray(local_y, dtype=np.float64) / block_size_m).astype(np.int64)
    hashed = ((bx * np.int64(73856093)) ^ (by * np.int64(19349663))) & np.int64(0x7FFFFFFF)
    return (hashed % 10) < 7


def assign_stable_row_ids(df: pd.DataFrame, source_digest: str) -> pd.Series:
    """Assign deterministic row IDs from source digest prefix + original row ordinal."""
    prefix = str(source_digest).strip()[:16]
    if not prefix:
        raise ValueError("source_digest must be a non-empty string.")
    ordinals = np.arange(len(df), dtype=np.int64)
    ids = [f"{prefix}:{int(i)}" for i in ordinals]
    return pd.Series(ids, index=df.index, name="row_id", dtype="object")


def _resolve_row_ids(df: pd.DataFrame, source_digest: str) -> pd.Series:
    """Preserve existing validated `row_id` or generate deterministic ones."""
    if "row_id" in df.columns:
        row_ids = df["row_id"]
        if row_ids.isna().any():
            raise ValueError("Scanner DataFrame contains null row_id entries.")
        as_str = row_ids.astype(str)
        if as_str.duplicated().any():
            raise ValueError("Scanner DataFrame contains duplicate row_id entries.")
        return pd.Series(as_str.to_numpy(), index=df.index, name="row_id", dtype="object")
    return assign_stable_row_ids(df, source_digest)


def _resolve_earfcn_series(df: pd.DataFrame) -> pd.Series | None:
    """Return int64 EARFCN series enforcing channel_number == earfcn when both exist."""
    has_ch = "channel_number" in df.columns
    has_ea = "earfcn" in df.columns
    if has_ch and has_ea:
        ch = pd.to_numeric(df["channel_number"], errors="raise").astype(np.int64)
        ea = pd.to_numeric(df["earfcn"], errors="raise").astype(np.int64)
        if (ch != ea).any():
            raise ValueError("Join integrity violation: channel_number != earfcn in DataFrame.")
        return ea
    if has_ea:
        return pd.to_numeric(df["earfcn"], errors="raise").astype(np.int64)
    if has_ch:
        return pd.to_numeric(df["channel_number"], errors="raise").astype(np.int64)
    return None


def validate_join_integrity(
    df: pd.DataFrame,
    *,
    manifest_df: pd.DataFrame | None = None,
) -> None:
    """Enforce row_id uniqueness, channel_number == earfcn, and manifest (earfcn, cell_id) uniqueness."""
    if "row_id" in df.columns:
        if df["row_id"].isna().any():
            raise ValueError("Null row_id detected.")
        if df["row_id"].astype(str).duplicated().any():
            raise ValueError("Found duplicate row_id entries in DataFrame.")

    _resolve_earfcn_series(df)

    if manifest_df is not None:
        if {"earfcn", "cell_id"}.issubset(manifest_df.columns):
            if manifest_df.duplicated(["earfcn", "cell_id"]).any():
                raise ValueError("Found duplicate (earfcn, cell_id) keys in manifest_df.")


def _block_ids(
    local_x: np.ndarray,
    local_y: np.ndarray,
    block_size_m: float,
    prefix: str,
) -> np.ndarray:
    bx = np.floor(local_x / block_size_m).astype(np.int64)
    by = np.floor(local_y / block_size_m).astype(np.int64)
    return np.array([f"{prefix}:{int(x)}:{int(y)}" for x, y in zip(bx, by)], dtype=object)


def _seeded_digest(seed: int, key: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{key}".encode("utf-8")).hexdigest()


def _tile_rc_and_centers(
    local_x: np.ndarray,
    local_y: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 10 m grid (row, col) indices and center coordinates (N, 2) in local meters."""
    dom = (cfg or {}).get("domain", {})
    eval_half_m = float(dom.get("eval_half_m", 1000.0))
    cell_size_m = float(dom.get("cell_size_m", 10.0))
    col = np.floor((local_x + eval_half_m) / cell_size_m).astype(np.int64)
    row = np.floor((local_y + eval_half_m) / cell_size_m).astype(np.int64)
    cx = -eval_half_m + (col.astype(np.float64) + 0.5) * cell_size_m
    cy = -eval_half_m + (row.astype(np.float64) + 0.5) * cell_size_m
    return row, col, np.column_stack([cx, cy])


def _count_unique_tiles(row_idx: np.ndarray, col_idx: np.ndarray) -> int:
    if len(row_idx) == 0:
        return 0
    return int(len(set(zip(row_idx.tolist(), col_idx.tolist()))))


def _align_split_and_scanner(
    split_df: pd.DataFrame,
    scanner: pd.DataFrame,
) -> pd.DataFrame:
    """Align split metadata with scanner rows strictly by row_id (or position if row_id absent)."""
    if "row_id" not in split_df.columns or "split" not in split_df.columns:
        raise ValueError("split_df must contain 'row_id' and 'split' columns.")
    validate_join_integrity(split_df)
    invalid_splits = set(split_df["split"].astype(str).unique()) - set(VALID_SPLITS)
    if invalid_splits:
        raise ValueError(f"Invalid split label(s) in split_df: {sorted(invalid_splits)}")

    if "row_id" in scanner.columns:
        validate_join_integrity(scanner)
        # Only the persisted partition may supply split membership and bootstrap groups.
        scan_copy = scanner.drop(columns=["strategy", "split", "group_id", "buffer_m",
                                          "block_50m_id"], errors="ignore").copy()
        scan_copy["row_id"] = scan_copy["row_id"].astype(str)
        split_copy = split_df.copy()
        split_copy["row_id"] = split_copy["row_id"].astype(str)
        merged = scan_copy.merge(
            split_copy,
            on="row_id",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_split"),
        )
        if len(merged) != len(scan_copy) or len(merged) != len(split_copy):
            raise ValueError(
                f"row_id mismatch between scanner ({len(scan_copy)}) and split_df ({len(split_copy)})."
            )
        return merged

    if len(scanner) != len(split_df):
        raise ValueError(
            f"Scanner length ({len(scanner)}) != split_df length ({len(split_df)}) without row_id."
        )
    merged = scanner.reset_index(drop=True).copy()
    split_reset = split_df.reset_index(drop=True)
    # Without explicit IDs only accept the original ordinal order and verified geography.
    prefix = str(split_reset["row_id"].iloc[0]).rsplit(":", 1)[0] if len(scanner) else "scanner"
    expected = assign_stable_row_ids(merged, prefix)
    if not np.array_equal(split_reset["row_id"].astype(str), expected):
        raise ValueError("Provide scanner row_id when reordering split rows.")
    if "block_50m_id" not in split_reset or not np.array_equal(
        split_reset["block_50m_id"], _block_ids(merged.local_x.to_numpy(), merged.local_y.to_numpy(), 50, "b50")
    ):
        raise ValueError("Cannot verify scanner order without row_id. Persist IDs before filtering.")
    for col in split_reset.columns:
        if col not in merged.columns:
            merged[col] = split_reset[col]
        elif col in ("split", "group_id", "strategy", "buffer_m", "block_50m_id", "row_id"):
            merged[col] = split_reset[col]
    return merged


# ---------------------------------------------------------------------------
# 2. Strategy 1 — spatial_block
# ---------------------------------------------------------------------------


def make_splits(
    scanner: pd.DataFrame,
    cfg: dict[str, Any],
    seed: int = 42,
    *,
    source_digest: str = "scanner",
    inner_block_m: float = 150.0,
    val_fraction: float = 0.20,
    outer_block_m: float = 50.0,
) -> pd.DataFrame:
    """Strategy 1 (`spatial_block`): legacy 50 m 70/30 outer holdout + seeded inner block fit/val."""
    if outer_block_m <= 0.0 or inner_block_m <= 0.0:
        raise ValueError("outer_block_m and inner_block_m must be strictly positive.")
    ratio = inner_block_m / outer_block_m
    if inner_block_m < outer_block_m or abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(
            f"inner_block_m ({inner_block_m}) must be an exact integer multiple of outer_block_m ({outer_block_m})."
        )
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    if not {"local_x", "local_y"}.issubset(scanner.columns):
        raise ValueError("scanner DataFrame must contain 'local_x' and 'local_y' columns.")

    validate_join_integrity(scanner)
    row_ids = _resolve_row_ids(scanner, source_digest)
    earfcns = _resolve_earfcn_series(scanner)

    lx = scanner["local_x"].to_numpy(dtype=np.float64)
    ly = scanner["local_y"].to_numpy(dtype=np.float64)
    n_rows = len(scanner)

    is_outer_train = assign_spatial_train_mask(lx, ly, block_size_m=outer_block_m)
    blk_50 = _block_ids(lx, ly, outer_block_m, "b50")

    gx = np.floor(lx / inner_block_m).astype(np.int64)
    gy = np.floor(ly / inner_block_m).astype(np.int64)
    inner_tag = f"sb{int(round(inner_block_m))}"

    splits = np.full(n_rows, "outer_holdout", dtype=object)
    group_ids = blk_50.copy()

    train_idx = np.flatnonzero(is_outer_train)
    if len(train_idx) > 0:
        train_pairs = list(zip(gx[train_idx].tolist(), gy[train_idx].tolist()))
        unique_pairs = sorted(
            set(train_pairs),
            key=lambda p: (_seeded_digest(seed, f"{p[0]}:{p[1]}"), p[0], p[1]),
        )
        n_groups = len(unique_pairs)
        if n_groups >= 2:
            n_val = max(1, min(n_groups - 1, int(round(val_fraction * n_groups))))
        else:
            n_val = 0
        val_set = set(unique_pairs[:n_val])

        for i in train_idx:
            pair = (int(gx[i]), int(gy[i]))
            splits[i] = "val" if pair in val_set else "fit"
            group_ids[i] = f"{inner_tag}:{pair[0]}:{pair[1]}"

    out_data: dict[str, Any] = {
        "row_id": row_ids.to_numpy(dtype=object),
        "strategy": np.full(n_rows, "spatial_block", dtype=object),
        "split": splits,
        "group_id": group_ids,
        "buffer_m": np.zeros(n_rows, dtype=np.float64),
        "block_50m_id": blk_50,
    }
    if earfcns is not None:
        out_data["earfcn"] = earfcns.to_numpy(dtype=np.int64)

    return pd.DataFrame(out_data)


def audit_spatial_splits(
    split_df: pd.DataFrame,
    scanner: pd.DataFrame,
    required_earfcns: list[int] | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit Strategy 1 splits for zero 50 m block leakage, carrier coverage, borders, and val cluster count."""
    merged = _align_split_and_scanner(split_df, scanner)
    lx = merged["local_x"].to_numpy(dtype=np.float64)
    ly = merged["local_y"].to_numpy(dtype=np.float64)
    blk_50 = (
        merged["block_50m_id"].astype(str).to_numpy()
        if "block_50m_id" in merged.columns
        else _block_ids(lx, ly, 50.0, "b50")
    )
    tile_r, tile_c, _ = _tile_rc_and_centers(lx, ly, cfg=cfg)
    earfcn_series = _resolve_earfcn_series(merged)
    earfcn_arr = earfcn_series.to_numpy(dtype=np.int64) if earfcn_series is not None else None

    if required_earfcns is None:
        cfg_earfcns = (cfg or {}).get("rf", {}).get("earfcns")
        if cfg_earfcns is not None:
            req_bands = [int(e) for e in cfg_earfcns]
        elif earfcn_arr is not None:
            req_bands = sorted(int(e) for e in np.unique(earfcn_arr))
        else:
            req_bands = list(DEFAULT_REQUIRED_EARFCNS)
    else:
        req_bands = [int(e) for e in required_earfcns]

    split_arr = merged["split"].astype(str).to_numpy()
    grp_arr = merged["group_id"].astype(str).to_numpy()

    # Shared 50 m blocks across distinct splits
    active_names = ("fit", "val", "outer_holdout")
    blocks_by_split: dict[str, set[str]] = {
        name: set(blk_50[split_arr == name].tolist()) for name in active_names
    }
    shared_blocks: set[str] = set()
    for idx_a, sa in enumerate(active_names):
        for sb in active_names[idx_a + 1 :]:
            shared_blocks |= blocks_by_split[sa] & blocks_by_split[sb]

    # Adjacent 4-connected fit/val 50 m border pairs
    bx50 = np.floor(lx / 50.0).astype(np.int64)
    by50 = np.floor(ly / 50.0).astype(np.int64)
    fit_coords = set(zip(bx50[split_arr == "fit"].tolist(), by50[split_arr == "fit"].tolist()))
    val_coords = set(zip(bx50[split_arr == "val"].tolist(), by50[split_arr == "val"].tolist()))
    border_50m_pairs = 0
    for vx, vy in val_coords:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (vx + dx, vy + dy) in fit_coords:
                border_50m_pairs += 1

    # Overall counts
    counts_overall: dict[str, dict[str, int]] = {}
    for name in active_names:
        mask = split_arr == name
        counts_overall[name] = {
            "rows": int(np.sum(mask)),
            "tiles_10m": _count_unique_tiles(tile_r[mask], tile_c[mask]),
            "blocks_50m": int(len(blocks_by_split[name])),
            "clusters": int(len(set(grp_arr[mask].tolist()))),
        }

    # Per-carrier counts
    counts_by_earfcn: dict[int, dict[str, dict[str, int]]] = {}
    blocked_reasons: list[str] = []
    if len(shared_blocks) > 0:
        blocked_reasons.append(f"shared_50m_blocks_across_splits:{len(shared_blocks)}")

    low_cluster_earfcns: list[int] = []
    for ch in req_bands:
        ch_counts: dict[str, dict[str, int]] = {}
        for name in active_names:
            if earfcn_arr is None:
                mask = np.zeros(len(merged), dtype=bool)
            else:
                mask = (split_arr == name) & (earfcn_arr == ch)
            ch_counts[name] = {
                "rows": int(np.sum(mask)),
                "tiles_10m": _count_unique_tiles(tile_r[mask], tile_c[mask]),
                "blocks_50m": int(len(set(blk_50[mask].tolist()))),
                "clusters": int(len(set(grp_arr[mask].tolist()))),
            }
        counts_by_earfcn[ch] = ch_counts
        if ch_counts["fit"]["rows"] == 0:
            blocked_reasons.append(f"empty_carrier_in_fit:{ch}")
        if ch_counts["val"]["rows"] == 0:
            blocked_reasons.append(f"empty_carrier_in_val:{ch}")
        if ch_counts["val"]["clusters"] < 12:
            low_cluster_earfcns.append(ch)

    g_val_overall = counts_overall["val"]["clusters"]
    cluster_warning = (g_val_overall < 30) or (len(low_cluster_earfcns) > 0)
    cluster_rec = (
        "Validation cluster count below threshold (G_val < 30 or G_val_earfcn < 12); "
        "consider 150 m (3x3) or 100 m (2x2) inner blocks."
        if cluster_warning
        else None
    )

    # Repeat diagnostics (rows sharing same (earfcn, tile_r, tile_c))
    if earfcn_arr is not None and len(merged) > 0:
        n_unique_link_tiles = len(set(zip(earfcn_arr.tolist(), tile_r.tolist(), tile_c.tolist())))
        duplicate_tile_rows = int(len(merged) - n_unique_link_tiles)
    else:
        duplicate_tile_rows = 0

    return {
        "strategy": "spatial_block",
        "status": "BLOCKED" if blocked_reasons else "OK",
        "blocked_reasons": blocked_reasons,
        "shared_50m_blocks": int(len(shared_blocks)),
        "shared_50m_block_ids": sorted(shared_blocks)[:20],
        "border_50m_pairs": int(border_50m_pairs),
        "duplicate_tile_rows": int(duplicate_tile_rows),
        "g_val_overall": int(g_val_overall),
        "low_cluster_earfcns": low_cluster_earfcns,
        "cluster_warning": bool(cluster_warning),
        "cluster_recommendation": cluster_rec,
        "counts_overall": counts_overall,
        "counts_by_earfcn": {str(k): v for k, v in counts_by_earfcn.items()},
    }


def make_dev_views(
    split_df: pd.DataFrame,
    scanner: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `(fit_df, val_df)` strictly excluding `outer_holdout`, `buffer_excluded`, `external_region`."""
    merged = _align_split_and_scanner(split_df, scanner)
    fit_df = merged.loc[merged["split"] == "fit"].copy().reset_index(drop=True)
    val_df = merged.loc[merged["split"] == "val"].copy().reset_index(drop=True)

    fit_ids = set(fit_df["row_id"].astype(str))
    val_ids = set(val_df["row_id"].astype(str))
    if not fit_ids.isdisjoint(val_ids):
        raise RuntimeError("Leakage error: fit_df and val_df share row_id entries.")
    return fit_df, val_df


# ---------------------------------------------------------------------------
# 3. Strategy 2 — road_segment (buffered drive-test split)
# ---------------------------------------------------------------------------


def _time_to_seconds(series: pd.Series) -> np.ndarray:
    """Convert datetime64 (any unit/tz), Timestamp, or numeric time column to float64 seconds."""
    if pd.api.types.is_datetime64_any_dtype(series):
        ts = pd.to_datetime(series)
        epoch = pd.Timestamp("1970-01-01", tz=ts.dt.tz)
        return (ts - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=np.float64)
    try:
        return pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
    except Exception:
        ts = pd.to_datetime(series)
        epoch = pd.Timestamp("1970-01-01", tz=ts.dt.tz)
        return (ts - epoch).dt.total_seconds().to_numpy(dtype=np.float64)


def _circular_heading_diff_deg(rad_a: float, rad_b: float) -> float:
    """Absolute circular angle difference in [0, 180] degrees."""
    diff = (math.degrees(rad_a - rad_b) + 180.0) % 360.0 - 180.0
    return abs(diff)


def _axial_angle_diff_deg(deg_a: float, deg_b: float) -> float:
    """Smallest angle between two undirected axes in [0, 180), returning value in [0, 90]."""
    diff = abs(deg_a - deg_b) % 180.0
    return min(diff, 180.0 - diff)


def _segment_principal_axis_deg(pts: np.ndarray) -> float | None:
    """Principal axis orientation mod 180 deg in [0, 180), or None if degenerate."""
    if len(pts) < 2:
        return None
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[-1]) <= 1e-9:
        return None
    vec = eigvecs[:, -1]
    return float(math.degrees(math.atan2(float(vec[1]), float(vec[0]))) % 180.0)


def _extract_unique_snapshots(
    scanner: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Collapse multi-cell rows to unique chronological GPS snapshots and return row->snapshot map."""
    lx = scanner["local_x"].to_numpy(dtype=np.float64)
    ly = scanner["local_y"].to_numpy(dtype=np.float64)
    n_rows = len(scanner)

    if "measurement_id" in scanner.columns:
        mids = scanner["measurement_id"].to_numpy()
        times = (
            _time_to_seconds(scanner["time"])
            if "time" in scanner.columns
            else np.arange(n_rows, dtype=np.float64)
        )
        tmp = pd.DataFrame(
            {
                "measurement_id": mids,
                "time_s": times,
                "local_x": lx,
                "local_y": ly,
            }
        )
        snaps = (
            tmp.groupby("measurement_id", as_index=False, sort=False)
            .agg(time_s=("time_s", "min"), local_x=("local_x", "mean"), local_y=("local_y", "mean"))
            .sort_values(["time_s", "measurement_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        mid_to_idx = {mid: idx for idx, mid in enumerate(snaps["measurement_id"].tolist())}
        row_to_snap = np.array([mid_to_idx[m] for m in mids.tolist()], dtype=np.int64)
        return snaps, row_to_snap

    if "time" in scanner.columns:
        times = _time_to_seconds(scanner["time"])
        rx = np.round(lx, 3)
        ry = np.round(ly, 3)
        tmp = pd.DataFrame({"time_s": times, "rx": rx, "ry": ry, "local_x": lx, "local_y": ly})
        snaps = (
            tmp.groupby(["time_s", "rx", "ry"], as_index=False, sort=False)
            .agg(local_x=("local_x", "mean"), local_y=("local_y", "mean"))
            .sort_values(["time_s", "local_x", "local_y"], kind="mergesort")
            .reset_index(drop=True)
        )
        key_to_idx = {
            (float(t), float(x), float(y)): idx
            for idx, (t, x, y) in enumerate(zip(snaps["time_s"], snaps["rx"], snaps["ry"]))
        }
        row_to_snap = np.array(
            [key_to_idx[(float(t), float(x), float(y))] for t, x, y in zip(times, rx, ry)],
            dtype=np.int64,
        )
        return snaps[["time_s", "local_x", "local_y"]], row_to_snap

    # Fallback when neither measurement_id nor time exists
    rx = np.round(lx, 3)
    ry = np.round(ly, 3)
    seen: dict[tuple[float, float], int] = {}
    snap_rows: list[dict[str, float]] = []
    row_to_snap = np.empty(n_rows, dtype=np.int64)
    for i in range(n_rows):
        k = (float(rx[i]), float(ry[i]))
        if k not in seen:
            seen[k] = len(snap_rows)
            snap_rows.append({"time_s": float(len(snap_rows)), "local_x": float(lx[i]), "local_y": float(ly[i])})
        row_to_snap[i] = seen[k]
    return pd.DataFrame(snap_rows), row_to_snap


def _segment_chronological_snapshots(
    snaps: pd.DataFrame,
    *,
    dt_break_s: float,
    ds_break_m: float,
    heading_break_deg: float,
    min_step_m: float,
    max_seg_len_m: float,
) -> tuple[np.ndarray, dict[int, int], dict[int, str]]:
    """Split chronological snapshots into raw segments; return seg_ids, pass_ids, and break_reasons."""
    m = len(snaps)
    if m == 0:
        return np.empty(0, dtype=np.int64), {}, {}

    t = snaps["time_s"].to_numpy(dtype=np.float64)
    x = snaps["local_x"].to_numpy(dtype=np.float64)
    y = snaps["local_y"].to_numpy(dtype=np.float64)

    seg_ids = np.zeros(m, dtype=np.int64)
    seg_pass: dict[int, int] = {0: 0}
    seg_break_reason: dict[int, str] = {0: "start"}

    curr_seg = 0
    curr_pass = 0
    cum_len = 0.0
    last_valid_heading: float | None = None

    for i in range(1, m):
        dt = float(t[i] - t[i - 1])
        dx = float(x[i] - x[i - 1])
        dy = float(y[i] - y[i - 1])
        ds = math.hypot(dx, dy)

        reason: str | None = None
        new_pass = False
        if dt > dt_break_s or dt < 0.0:
            reason = "dt_break"
            new_pass = True
        elif ds > ds_break_m:
            reason = "ds_break"
            new_pass = True
        else:
            if ds >= min_step_m:
                curr_heading = math.atan2(dy, dx)
                if last_valid_heading is not None:
                    d_ang = _circular_heading_diff_deg(curr_heading, last_valid_heading)
                    if d_ang > heading_break_deg:
                        reason = "heading_break"
            if reason is None and (cum_len + ds) >= max_seg_len_m:
                reason = "max_len"

        if reason is not None:
            curr_seg += 1
            if new_pass:
                curr_pass += 1
            seg_pass[curr_seg] = curr_pass
            seg_break_reason[curr_seg] = reason
            cum_len = 0.0
            last_valid_heading = None
        else:
            cum_len += ds
            if ds >= min_step_m:
                last_valid_heading = math.atan2(dy, dx)

        seg_ids[i] = curr_seg

    return seg_ids, seg_pass, seg_break_reason


def _merge_corridors_non_transitive(
    snaps: pd.DataFrame,
    seg_ids: np.ndarray,
    seg_pass: dict[int, int],
    seg_break_reason: dict[int, str],
    *,
    corridor_dist_m: float,
    corridor_angle_deg: float,
    corridor_overlap_frac: float,
) -> dict[int, str]:
    """Non-transitive heading-aware corridor merging using exact-clique anchor clustering."""
    unique_segs = sorted(int(s) for s in np.unique(seg_ids))
    if not unique_segs:
        return {}

    xy = snaps[["local_x", "local_y"]].to_numpy(dtype=np.float64)
    times = snaps["time_s"].to_numpy(dtype=np.float64)

    seg_pts: dict[int, np.ndarray] = {}
    seg_trees: dict[int, cKDTree] = {}
    seg_axis: dict[int, float | None] = {}
    seg_dir_vec: dict[int, np.ndarray] = {}
    seg_bbox: dict[int, tuple[float, float, float, float]] = {}
    seg_len: dict[int, float] = {}
    seg_t0: dict[int, float] = {}

    for s in unique_segs:
        idx = np.flatnonzero(seg_ids == s)
        pts = xy[idx]
        seg_pts[s] = pts
        seg_trees[s] = cKDTree(pts)
        seg_axis[s] = _segment_principal_axis_deg(pts)
        seg_dir_vec[s] = pts[-1] - pts[0] if len(pts) >= 2 else np.zeros(2, dtype=np.float64)
        seg_bbox[s] = (
            float(pts[:, 0].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].min()),
            float(pts[:, 1].max()),
        )
        if len(pts) >= 2:
            diffs = np.diff(pts, axis=0)
            seg_len[s] = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        else:
            seg_len[s] = 0.0
        seg_t0[s] = float(times[idx[0]])

    # Build direct-match adjacency with overlap weights (vectorized bbox pre-filter)
    neighbors: dict[int, dict[int, float]] = {s: {} for s in unique_segs}
    n_segs = len(unique_segs)
    bbox_min_x = np.array([seg_bbox[s][0] for s in unique_segs], dtype=np.float64)
    bbox_max_x = np.array([seg_bbox[s][1] for s in unique_segs], dtype=np.float64)
    bbox_min_y = np.array([seg_bbox[s][2] for s in unique_segs], dtype=np.float64)
    bbox_max_y = np.array([seg_bbox[s][3] for s in unique_segs], dtype=np.float64)

    for i in range(n_segs):
        sa = unique_segs[i]
        ax_a = seg_axis[sa]
        if ax_a is None or i + 1 >= n_segs:
            continue
        amin_x, amax_x, amin_y, amax_y = seg_bbox[sa]
        pts_a = seg_pts[sa]
        tree_a = seg_trees[sa]

        cand_js = (
            np.flatnonzero(
                (bbox_max_x[i + 1 :] + corridor_dist_m >= amin_x)
                & (amax_x + corridor_dist_m >= bbox_min_x[i + 1 :])
                & (bbox_max_y[i + 1 :] + corridor_dist_m >= amin_y)
                & (amax_y + corridor_dist_m >= bbox_min_y[i + 1 :])
            )
            + (i + 1)
        )

        for j in cand_js.tolist():
            sb = unique_segs[j]
            ax_b = seg_axis[sb]
            if ax_b is None:
                continue

            # Exclude sequential consecutive forward pieces of the same pass
            if sb == sa + 1 and seg_pass.get(sa) == seg_pass.get(sb):
                br = seg_break_reason.get(sb, "")
                dot_dir = float(np.dot(seg_dir_vec[sa], seg_dir_vec[sb]))
                if br == "max_len" or dot_dir > 0.0:
                    continue

            # Principal axis agreement mod 180 deg
            if _axial_angle_diff_deg(ax_a, ax_b) > corridor_angle_deg:
                continue

            # Overlap fraction of shorter segment within corridor_dist_m
            pts_b = seg_pts[sb]
            tree_b = seg_trees[sb]
            if len(pts_a) < len(pts_b):
                d_ab, _ = tree_b.query(pts_a, k=1)
                overlap = float(np.mean(d_ab <= corridor_dist_m))
            elif len(pts_b) < len(pts_a):
                d_ba, _ = tree_a.query(pts_b, k=1)
                overlap = float(np.mean(d_ba <= corridor_dist_m))
            else:
                d_ab, _ = tree_b.query(pts_a, k=1)
                d_ba, _ = tree_a.query(pts_b, k=1)
                overlap = float(min(np.mean(d_ab <= corridor_dist_m), np.mean(d_ba <= corridor_dist_m)))

            if overlap >= corridor_overlap_frac:
                neighbors[sa][sb] = overlap
                neighbors[sb][sa] = overlap

    # Deterministic exact-clique greedy clustering (strictly non-transitive!)
    anchor_order = sorted(
        unique_segs,
        key=lambda s: (-len(seg_pts[s]), -round(seg_len[s], 6), s),
    )
    assigned: set[int] = set()
    clusters: list[list[int]] = []

    for u in anchor_order:
        if u in assigned:
            continue
        clique = [u]
        assigned.add(u)
        cand_list = sorted(
            (v for v in neighbors[u] if v not in assigned),
            key=lambda v: (-neighbors[u][v], -len(seg_pts[v]), v),
        )
        for v in cand_list:
            if all(v in neighbors[w] for w in clique):
                clique.append(v)
                assigned.add(v)
        clusters.append(sorted(clique))

    # Deterministic corridor numbering ordered by earliest snapshot timestamp and coordinates
    clusters.sort(
        key=lambda cl: (
            min(seg_t0[s] for s in cl),
            float(seg_pts[cl[0]][0, 0]),
            float(seg_pts[cl[0]][0, 1]),
            cl[0],
        )
    )
    seg_to_corridor: dict[int, str] = {}
    for c_idx, cl in enumerate(clusters):
        cid = f"cor:{c_idx:05d}"
        for s in cl:
            seg_to_corridor[s] = cid
    return seg_to_corridor


def _pairwise_min_dists(
    split_arr: np.ndarray,
    raw_xy: np.ndarray,
    tile_xy: np.ndarray,
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Compute post-buffer minimum Euclidean distances for all 3 active split pairs."""
    pairs = (("fit", "val"), ("fit", "outer_holdout"), ("val", "outer_holdout"))
    raw_out: dict[str, float | None] = {}
    tile_out: dict[str, float | None] = {}
    for sa, sb in pairs:
        key = f"{sa}__{sb}"
        ma = split_arr == sa
        mb = split_arr == sb
        if not np.any(ma) or not np.any(mb):
            raw_out[key] = None
            tile_out[key] = None
            continue
        d_raw, _ = cKDTree(raw_xy[mb]).query(raw_xy[ma], k=1)
        d_tile, _ = cKDTree(tile_xy[mb]).query(tile_xy[ma], k=1)
        raw_out[key] = float(np.min(d_raw))
        tile_out[key] = float(np.min(d_tile))
    return raw_out, tile_out


def make_road_segment_splits(
    scanner: pd.DataFrame,
    cfg: dict[str, Any],
    seed: int = 42,
    *,
    source_digest: str = "scanner",
    buffer_m: float = 50.0,
    mode: str = "mode_2b_week2",
    spatial_split_df: pd.DataFrame | None = None,
    dt_break_s: float = 10.0,
    ds_break_m: float = 50.0,
    heading_break_deg: float = 45.0,
    min_step_m: float = 5.0,
    max_seg_len_m: float = 250.0,
    corridor_dist_m: float = 25.0,
    corridor_angle_deg: float = 25.0,
    corridor_overlap_frac: float = 0.50,
    val_fraction: float = 0.20,
    outer_fraction: float = 0.30,
    required_earfcns: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strategy 2 (`road_segment`): corridor segmentation with symmetric Euclidean separation buffers."""
    valid_modes = ("mode_2a", "mode_2b_week2", "mode_2b_full")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {valid_modes}.")
    if buffer_m < 0.0:
        raise ValueError(f"buffer_m must be >= 0, got {buffer_m}.")
    if mode == "mode_2a" and spatial_split_df is None:
        raise ValueError("mode='mode_2a' requires spatial_split_df from Strategy 1.")
    if not {"local_x", "local_y"}.issubset(scanner.columns):
        raise ValueError("scanner DataFrame must contain 'local_x' and 'local_y' columns.")

    validate_join_integrity(scanner)
    row_ids = _resolve_row_ids(scanner, source_digest)
    earfcns = _resolve_earfcn_series(scanner)
    earfcn_arr = earfcns.to_numpy(dtype=np.int64) if earfcns is not None else None

    lx = scanner["local_x"].to_numpy(dtype=np.float64)
    ly = scanner["local_y"].to_numpy(dtype=np.float64)
    raw_xy = np.column_stack([lx, ly])
    tile_r, tile_c, tile_xy = _tile_rc_and_centers(lx, ly, cfg=cfg)
    blk_50 = _block_ids(lx, ly, 50.0, "b50")
    n_rows = len(scanner)

    # 1. Deduplicate to unique chronological snapshots & segment
    snaps, row_to_snap = _extract_unique_snapshots(scanner)
    snap_seg_ids, seg_pass, seg_break_reason = _segment_chronological_snapshots(
        snaps,
        dt_break_s=dt_break_s,
        ds_break_m=ds_break_m,
        heading_break_deg=heading_break_deg,
        min_step_m=min_step_m,
        max_seg_len_m=max_seg_len_m,
    )
    seg_to_corridor = _merge_corridors_non_transitive(
        snaps,
        snap_seg_ids,
        seg_pass,
        seg_break_reason,
        corridor_dist_m=corridor_dist_m,
        corridor_angle_deg=corridor_angle_deg,
        corridor_overlap_frac=corridor_overlap_frac,
    )

    snap_corridors = np.array([seg_to_corridor[int(s)] for s in snap_seg_ids], dtype=object)
    row_corridors = snap_corridors[row_to_snap] if n_rows > 0 else np.empty(0, dtype=object)

    # Helper to align Strategy 1 spatial_split_df when needed
    s1_splits: np.ndarray | None = None
    if mode in ("mode_2a", "mode_2b_week2"):
        if spatial_split_df is None:
            s1_df = make_splits(scanner, cfg, seed=seed, source_digest=source_digest)
        else:
            s1_df = spatial_split_df
        validate_join_integrity(s1_df)
        if not s1_df["split"].isin(["fit", "val", "outer_holdout"]).all():
            raise ValueError("Invalid spatial_split_df split labels.")
        s1_map = dict(zip(s1_df["row_id"].astype(str), s1_df["split"].astype(str)))
        r_list = row_ids.astype(str).tolist()
        if len(s1_map) != n_rows or any(r not in s1_map for r in r_list):
            raise ValueError("spatial_split_df row_id values do not match scanner 1:1.")
        s1_splits = np.array([s1_map[r] for r in r_list], dtype=object)

    splits = np.empty(n_rows, dtype=object)
    group_ids = row_corridors.copy()

    # 2. Mode-specific initial assignment & separation buffering
    if mode == "mode_2a":
        assert s1_splits is not None
        fit_mask = s1_splits == "fit"
        val_mask = s1_splits == "val"
        outer_mask = s1_splits == "outer_holdout"

        splits[fit_mask] = "fit"
        splits[outer_mask] = "outer_holdout"
        group_ids[outer_mask] = np.array([f"outer:{b}" for b in blk_50[outer_mask]], dtype=object)

        fit_corridors = set(row_corridors[fit_mask].tolist())
        val_idx = np.flatnonzero(val_mask)

        if len(val_idx) > 0:
            unseen_ok = np.array([row_corridors[i] not in fit_corridors for i in val_idx], dtype=bool)
            if np.any(fit_mask) and buffer_m > 0.0:
                d_raw, _ = cKDTree(raw_xy[fit_mask]).query(raw_xy[val_idx], k=1)
                d_tile, _ = cKDTree(tile_xy[fit_mask]).query(tile_xy[val_idx], k=1)
                dist_ok = (d_raw >= buffer_m) & (d_tile >= buffer_m)
            else:
                dist_ok = np.ones(len(val_idx), dtype=bool)

            keep_val = unseen_ok & dist_ok
            splits[val_idx] = np.where(keep_val, "val", "buffer_excluded")

        # Keep measurement_id atomic if any row in a snapshot was excluded
        if "measurement_id" in scanner.columns and n_rows > 0:
            mids = scanner["measurement_id"].to_numpy()
            excl_mids = set(mids[splits == "buffer_excluded"].tolist())
            if excl_mids:
                in_excl = np.isin(mids, list(excl_mids)) & (splits == "val")
                splits[in_excl] = "buffer_excluded"

    elif mode == "mode_2b_week2":
        assert s1_splits is not None
        outer_mask = s1_splits == "outer_holdout"
        dev_mask = ~outer_mask

        splits[outer_mask] = "outer_holdout"
        group_ids[outer_mask] = np.array([f"outer:{b}" for b in blk_50[outer_mask]], dtype=object)

        dev_corridors = sorted(
            set(row_corridors[dev_mask].tolist()),
            key=lambda c: (_seeded_digest(seed, c), c),
        )
        n_c = len(dev_corridors)
        n_val = max(1, min(n_c - 1, int(round(val_fraction * n_c)))) if n_c >= 2 else 0
        val_c_set = set(dev_corridors[:n_val])

        dev_idx = np.flatnonzero(dev_mask)
        for i in dev_idx:
            splits[i] = "val" if row_corridors[i] in val_c_set else "fit"

        splits = _apply_symmetric_buffer(
            splits,
            raw_xy,
            tile_xy,
            buffer_m=buffer_m,
            measurement_ids=scanner["measurement_id"].to_numpy() if "measurement_id" in scanner.columns else None,
        )

    else:  # mode == "mode_2b_full"
        all_corridors = sorted(
            set(row_corridors.tolist()),
            key=lambda c: (_seeded_digest(seed, c), c),
        )
        n_c = len(all_corridors)
        if n_c >= 3:
            n_outer = max(1, min(n_c - 2, int(round(outer_fraction * n_c))))
            n_dev = n_c - n_outer
            n_val = max(1, min(n_dev - 1, int(round(val_fraction * n_dev))))
            outer_c_set = set(all_corridors[:n_outer])
            val_c_set = set(all_corridors[n_outer : n_outer + n_val])
        elif n_c == 2:
            outer_c_set = set()
            val_c_set = {all_corridors[0]}
        else:
            outer_c_set = set()
            val_c_set = set()

        for i in range(n_rows):
            c = row_corridors[i]
            if c in outer_c_set:
                splits[i] = "outer_holdout"
            elif c in val_c_set:
                splits[i] = "val"
            else:
                splits[i] = "fit"

        splits = _apply_symmetric_buffer(
            splits,
            raw_xy,
            tile_xy,
            buffer_m=buffer_m,
            measurement_ids=scanner["measurement_id"].to_numpy() if "measurement_id" in scanner.columns else None,
        )

    out_data: dict[str, Any] = {
        "row_id": row_ids.to_numpy(dtype=object),
        "strategy": np.full(n_rows, "road_segment", dtype=object),
        "split": splits,
        "group_id": group_ids,
        "buffer_m": np.full(n_rows, float(buffer_m), dtype=np.float64),
        "block_50m_id": blk_50,
    }
    if earfcn_arr is not None:
        out_data["earfcn"] = earfcn_arr
    road_df = pd.DataFrame(out_data)

    # 3. Comprehensive leakage, distance, coverage & adequacy audit
    if required_earfcns is None:
        cfg_earfcns = (cfg or {}).get("rf", {}).get("earfcns")
        if cfg_earfcns is not None:
            req_bands = [int(e) for e in cfg_earfcns]
        elif earfcn_arr is not None:
            req_bands = sorted(int(e) for e in np.unique(earfcn_arr))
        else:
            req_bands = list(DEFAULT_REQUIRED_EARFCNS)
    else:
        req_bands = [int(e) for e in required_earfcns]

    all_split_names = ("fit", "val", "outer_holdout", "buffer_excluded")
    counts_overall: dict[str, dict[str, int]] = {}
    for sname in all_split_names:
        m = splits == sname
        counts_overall[sname] = {
            "rows": int(np.sum(m)),
            "tiles_10m": _count_unique_tiles(tile_r[m], tile_c[m]),
            "corridors": int(len(set(group_ids[m].tolist()))),
            "snapshots": int(len(set(row_to_snap[m].tolist()))) if n_rows > 0 else 0,
        }

    counts_by_earfcn: dict[int, dict[str, dict[str, int]]] = {}
    buffer_excluded_by_earfcn: dict[int, int] = {}
    obs_bands = (
        sorted(set(req_bands) | {int(e) for e in np.unique(earfcn_arr)})
        if earfcn_arr is not None
        else list(req_bands)
    )
    for ch in obs_bands:
        ch_counts: dict[str, dict[str, int]] = {}
        for sname in all_split_names:
            m = (splits == sname) & (earfcn_arr == ch) if earfcn_arr is not None else np.zeros(n_rows, dtype=bool)
            ch_counts[sname] = {
                "rows": int(np.sum(m)),
                "tiles_10m": _count_unique_tiles(tile_r[m], tile_c[m]),
                "corridors": int(len(set(group_ids[m].tolist()))),
            }
        counts_by_earfcn[ch] = ch_counts
        buffer_excluded_by_earfcn[ch] = ch_counts["buffer_excluded"]["rows"]

    raw_min_dists, tile_min_dists = _pairwise_min_dists(splits, raw_xy, tile_xy)

    # Shared measurement_id and corridor checks across active splits
    active_all = ("fit", "val", "outer_holdout")
    shared_mids = 0
    if "measurement_id" in scanner.columns and n_rows > 0:
        mids = scanner["measurement_id"].to_numpy()
        mid_sets = {s: set(mids[splits == s].tolist()) for s in active_all}
        shared_set: set[Any] = set()
        for ia, sa in enumerate(active_all):
            for sb in active_all[ia + 1 :]:
                shared_set |= mid_sets[sa] & mid_sets[sb]
        shared_mids = len(shared_set)

    fit_c = set(row_corridors[splits == "fit"].tolist())
    val_c = set(row_corridors[splits == "val"].tolist())
    shared_corridors_fit_val = len(fit_c & val_c)

    grp_sets = {s: set(group_ids[splits == s].tolist()) for s in active_all}
    shared_grp_all: set[str] = set()
    for ia, sa in enumerate(active_all):
        for sb in active_all[ia + 1 :]:
            shared_grp_all |= grp_sets[sa] & grp_sets[sb]

    active_check_splits = ("fit", "val", "outer_holdout") if mode == "mode_2b_full" else ("fit", "val")
    blocked_reasons: list[str] = []
    underpowered_reasons: list[str] = []

    if shared_mids > 0:
        blocked_reasons.append(f"shared_measurement_ids:{shared_mids}")
    if shared_corridors_fit_val > 0:
        blocked_reasons.append(f"shared_corridors_fit_val:{shared_corridors_fit_val}")

    for ch in req_bands:
        for sname in active_check_splits:
            entry = counts_by_earfcn[ch][sname]
            if entry["rows"] == 0:
                blocked_reasons.append(f"empty_carrier_in_{sname}:{ch}")
            elif entry["tiles_10m"] < 20 or entry["corridors"] < 5:
                underpowered_reasons.append(
                    f"{sname}:earfcn={ch}:tiles={entry['tiles_10m']},corridors={entry['corridors']}"
                )

    audit = {
        "strategy": "road_segment",
        "mode": mode,
        "buffer_m": float(buffer_m),
        "n_snapshots": int(len(snaps)),
        "n_raw_segments": int(len(np.unique(snap_seg_ids))) if len(snap_seg_ids) > 0 else 0,
        "n_corridors": int(len(set(seg_to_corridor.values()))),
        "status": "BLOCKED" if blocked_reasons else "OK",
        "blocked_reasons": blocked_reasons,
        "adequacy": "UNDERPOWERED" if (underpowered_reasons or blocked_reasons) else "ADEQUATE",
        "underpowered_reasons": underpowered_reasons,
        "buffer_excluded_total": int(counts_overall["buffer_excluded"]["rows"]),
        "buffer_excluded_by_earfcn": {int(k): int(v) for k, v in buffer_excluded_by_earfcn.items()},
        "pairwise_min_dist_raw_m": raw_min_dists,
        "pairwise_min_dist_tile_m": tile_min_dists,
        "shared_measurement_ids": int(shared_mids),
        "shared_corridors_fit_val": int(shared_corridors_fit_val),
        "shared_corridors_all_active": int(len(shared_grp_all)),
        "counts_overall": counts_overall,
        "counts_by_earfcn": {str(k): v for k, v in counts_by_earfcn.items()},
    }
    return road_df, audit


def _apply_symmetric_buffer(
    splits: np.ndarray,
    raw_xy: np.ndarray,
    tile_xy: np.ndarray,
    *,
    buffer_m: float,
    measurement_ids: np.ndarray | None,
) -> np.ndarray:
    """Apply simultaneous symmetric Euclidean separation buffer across all 3 active split pairs."""
    if buffer_m <= 0.0 or len(splits) == 0:
        return splits

    active = ("fit", "val", "outer_holdout")
    out = splits.copy()
    violated = np.zeros(len(splits), dtype=bool)

    trees_raw: dict[str, cKDTree] = {}
    trees_tile: dict[str, cKDTree] = {}
    masks: dict[str, np.ndarray] = {}
    for s in active:
        m = splits == s
        masks[s] = m
        if np.any(m):
            trees_raw[s] = cKDTree(raw_xy[m])
            trees_tile[s] = cKDTree(tile_xy[m])

    for sa in active:
        ma = masks[sa]
        if not np.any(ma):
            continue
        idx_a = np.flatnonzero(ma)
        for sb in active:
            if sb == sa or sb not in trees_raw:
                continue
            d_raw, _ = trees_raw[sb].query(raw_xy[idx_a], k=1)
            d_tile, _ = trees_tile[sb].query(tile_xy[idx_a], k=1)
            bad = (d_raw < buffer_m) | (d_tile < buffer_m)
            violated[idx_a[bad]] = True

    out[violated] = "buffer_excluded"

    if measurement_ids is not None and np.any(violated):
        excl_mids = set(measurement_ids[violated].tolist())
        if excl_mids:
            out[np.isin(measurement_ids, list(excl_mids))] = "buffer_excluded"

    return out


# ---------------------------------------------------------------------------
# 4. Strategy 3 — independent_region (external Vienna region selection)
# ---------------------------------------------------------------------------


def _resolve_city_xy(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract CRS (x, y) coordinates in meters from city-wide DataFrame."""
    if {"x", "y"}.issubset(df.columns):
        return df["x"].to_numpy(dtype=np.float64), df["y"].to_numpy(dtype=np.float64)
    if {"crs_x", "crs_y"}.issubset(df.columns):
        return df["crs_x"].to_numpy(dtype=np.float64), df["crs_y"].to_numpy(dtype=np.float64)
    if {"local_x", "local_y"}.issubset(df.columns):
        dom = cfg["domain"]
        return (
            df["local_x"].to_numpy(dtype=np.float64) + float(dom["center_x"]),
            df["local_y"].to_numpy(dtype=np.float64) + float(dom["center_y"]),
        )
    if {"longitude", "latitude"}.issubset(df.columns):
        import pyproj  # lazy import only when unprojected WGS84 coordinates are passed

        tr = pyproj.Transformer.from_crs("EPSG:4326", cfg["project"]["crs"], always_xy=True)
        x, y = tr.transform(
            df["longitude"].to_numpy(dtype=np.float64),
            df["latitude"].to_numpy(dtype=np.float64),
        )
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    raise ValueError("City DataFrame must provide ('x', 'y'), ('crs_x', 'crs_y'), ('local_x', 'local_y'), or ('longitude', 'latitude').")


def _in_tif_bounds(
    tif_bounds: dict[str, float],
    cx: float,
    cy: float,
    sim_half_m: float,
) -> bool:
    """Check [cx +/- sim_half_m] x [cy +/- sim_half_m] lies strictly inside tif_bounds."""
    return (
        (cx - sim_half_m) >= float(tif_bounds["x_min"])
        and (cx + sim_half_m) <= float(tif_bounds["x_max"])
        and (cy - sim_half_m) >= float(tif_bounds["y_min"])
        and (cy + sim_half_m) <= float(tif_bounds["y_max"])
    )


def _grid_axis(lo: float, hi: float, step: float) -> list[float]:
    if lo > hi:
        return []
    start = math.ceil(lo / step) * step
    vals = np.arange(start, hi + 1e-9, step, dtype=np.float64)
    if len(vals) == 0:
        return [0.5 * (lo + hi)]
    return [float(v) for v in vals]


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def select_independent_region(
    scanner_city_df: pd.DataFrame,
    cells_city_df: pd.DataFrame,
    cfg: dict[str, Any],
    tif_bounds: dict[str, float],
    *,
    min_chebyshev_m: float | None = None,
    candidate_step_m: float = 1000.0,
    required_earfcns: list[int] | None = None,
    candidate_centers: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Strategy 3 (`independent_region`): select highest-coverage disjoint external Vienna region."""
    dom = cfg["domain"]
    ref_x = float(dom["center_x"])
    ref_y = float(dom["center_y"])
    sim_half_m = float(dom["sim_half_m"])
    eval_half_m = float(dom["eval_half_m"])
    cell_size_m = float(dom.get("cell_size_m", 10.0))
    req_cheb = float(min_chebyshev_m) if min_chebyshev_m is not None else float(2.0 * sim_half_m)
    if req_cheb < 2.0 * sim_half_m:
        raise ValueError(
            f"min_chebyshev_m ({req_cheb}) must be >= 2 * sim_half_m ({2.0 * sim_half_m}) to guarantee disjoint guard domains."
        )

    req_bands = (
        [int(e) for e in required_earfcns]
        if required_earfcns is not None
        else [int(e) for e in cfg.get("rf", {}).get("earfcns", DEFAULT_REQUIRED_EARFCNS)]
    )

    sx, sy = _resolve_city_xy(scanner_city_df, cfg)
    cx_cells, cy_cells = _resolve_city_xy(cells_city_df, cfg)
    scan_row_ids = _resolve_row_ids(scanner_city_df, "city_scanner").to_numpy(dtype=object)
    scan_earfcns_s = _resolve_earfcn_series(scanner_city_df)
    cell_earfcns_s = _resolve_earfcn_series(cells_city_df)
    if scan_earfcns_s is None or cell_earfcns_s is None:
        raise ValueError("Both scanner_city_df and cells_city_df must contain 'earfcn' or 'channel_number'.")
    if "cell_id" not in cells_city_df.columns:
        raise ValueError("cells_city_df must contain 'cell_id'.")

    if "cell_id" not in scanner_city_df:
        raise ValueError("scanner_city_df must contain cell_id for transmitter matching.")
    scan_cells = scanner_city_df["cell_id"].to_numpy(dtype=np.int64)
    scan_earfcns = scan_earfcns_s.to_numpy(dtype=np.int64)
    cell_earfcns = cell_earfcns_s.to_numpy(dtype=np.int64)
    cell_ids = cells_city_df["cell_id"].to_numpy(dtype=np.int64)

    # Region A (reference) 4 km guard-domain sets
    in_a_cells = (np.abs(cx_cells - ref_x) <= sim_half_m) & (np.abs(cy_cells - ref_y) <= sim_half_m)
    in_a_scan = (np.abs(sx - ref_x) <= sim_half_m) & (np.abs(sy - ref_y) <= sim_half_m)
    cells_a = set(cell_ids[in_a_cells].tolist())
    rows_a = set(scan_row_ids[in_a_scan].tolist())

    if candidate_centers is not None:
        candidates = [(float(x), float(y)) for x, y in candidate_centers]
    else:
        xs = _grid_axis(float(tif_bounds["x_min"]) + sim_half_m, float(tif_bounds["x_max"]) - sim_half_m, candidate_step_m)
        ys = _grid_axis(float(tif_bounds["y_min"]) + sim_half_m, float(tif_bounds["y_max"]) - sim_half_m, candidate_step_m)
        candidates = [(x, y) for x in xs for y in ys]

    rejected_counts: dict[str, int] = {
        "tif_bounds": 0,
        "chebyshev": 0,
        "shared_cells": 0,
        "shared_rows": 0,
        "missing_earfcn": 0,
    }
    valid_records: list[tuple[tuple[float, ...], dict[str, Any]]] = []

    for cand_x, cand_y in candidates:
        if not _in_tif_bounds(tif_bounds, cand_x, cand_y, sim_half_m):
            rejected_counts["tif_bounds"] += 1
            continue

        cheb_m = max(abs(cand_x - ref_x), abs(cand_y - ref_y))
        l2_m = math.hypot(cand_x - ref_x, cand_y - ref_y)
        if not (cheb_m > req_cheb):
            rejected_counts["chebyshev"] += 1
            continue

        in_b_cells_guard = (np.abs(cx_cells - cand_x) <= sim_half_m) & (np.abs(cy_cells - cand_y) <= sim_half_m)
        in_b_cells_eval = (np.abs(cx_cells - cand_x) <= eval_half_m) & (np.abs(cy_cells - cand_y) <= eval_half_m)
        in_b_scan_guard = (np.abs(sx - cand_x) <= sim_half_m) & (np.abs(sy - cand_y) <= sim_half_m)
        in_b_scan_eval = (np.abs(sx - cand_x) <= eval_half_m) & (np.abs(sy - cand_y) <= eval_half_m)

        cells_b = set(cell_ids[in_b_cells_guard].tolist())
        rows_b_guard = set(scan_row_ids[in_b_scan_guard].tolist())

        if len(cells_a & cells_b) > 0:
            rejected_counts["shared_cells"] += 1
            continue
        if len(rows_a & rows_b_guard) > 0:
            rejected_counts["shared_rows"] += 1
            continue

        # 4-EARFCN coverage check inside 2 km eval window + TX cells in 4 km guard domain
        per_earfcn: dict[str, dict[str, int]] = {}
        missing_any = False
        eval_local_x = sx[in_b_scan_eval] - cand_x
        eval_local_y = sy[in_b_scan_eval] - cand_y
        eval_earfcns = scan_earfcns[in_b_scan_eval]
        eval_cells = scan_cells[in_b_scan_eval]
        t_col = np.floor((eval_local_x + eval_half_m) / cell_size_m).astype(np.int64)
        t_row = np.floor((eval_local_y + eval_half_m) / cell_size_m).astype(np.int64)

        tile_counts: list[int] = []
        for ch in req_bands:
            m_cell_g = in_b_cells_guard & (cell_earfcns == ch)
            m_scan = (eval_earfcns == ch) & np.isin(eval_cells, cell_ids[m_cell_g])
            m_cell_e = in_b_cells_eval & (cell_earfcns == ch)
            n_eval_rows = int(np.sum(m_scan))
            n_eval_tiles = _count_unique_tiles(t_row[m_scan], t_col[m_scan])
            n_guard_cells = int(np.sum(m_cell_g))
            n_eval_cells = int(np.sum(m_cell_e))
            per_earfcn[str(ch)] = {
                "eval_rows": n_eval_rows,
                "eval_tiles_10m": n_eval_tiles,
                "guard_cells": n_guard_cells,
                "eval_cells": n_eval_cells,
            }
            tile_counts.append(n_eval_tiles)
            if n_eval_rows == 0 or n_guard_cells == 0:
                missing_any = True

        if missing_any:
            rejected_counts["missing_earfcn"] += 1
            continue

        min_tiles = float(min(tile_counts)) if tile_counts else 0.0
        geo_mean_tiles = (
            float(math.exp(sum(math.log(max(1, tc)) for tc in tile_counts) / len(tile_counts)))
            if tile_counts
            else 0.0
        )
        total_tiles = float(sum(tile_counts))
        total_eval_rows = sum(b["eval_rows"] for b in per_earfcn.values())

        # Higher coverage & better balance wins; deterministic coordinate tie-break
        rank_key = (
            -min_tiles,
            -round(geo_mean_tiles, 9),
            -total_tiles,
            -float(total_eval_rows),
            round(cand_x, 3),
            round(cand_y, 3),
        )
        record = {
            "center_x": float(cand_x),
            "center_y": float(cand_y),
            "chebyshev_m": float(cheb_m),
            "euclidean_m": float(l2_m),
            "n_cells_b": int(len(cells_b)),
            "n_cells_b_eval": int(np.sum(in_b_cells_eval)),
            "n_rows_b_guard": int(len(rows_b_guard)),
            "n_rows_b_eval": int(total_eval_rows),
            "per_earfcn": per_earfcn,
            "score": {
                "min_earfcn_tiles_10m": int(min_tiles),
                "geo_mean_tiles_10m": round(geo_mean_tiles, 4),
                "total_eval_tiles_10m": int(total_tiles),
            },
        }
        valid_records.append((rank_key, record))

    base_payload: dict[str, Any] = {
        "strategy": "independent_region",
        "split": "external_region",
        "reference_region": {
            "center_x": ref_x,
            "center_y": ref_y,
            "sim_half_m": sim_half_m,
            "eval_half_m": eval_half_m,
        },
        "tif_bounds": {k: float(v) for k, v in tif_bounds.items()},
        "required_earfcns": req_bands,
        "n_candidates_evaluated": int(len(candidates)),
        "n_candidates_valid": int(len(valid_records)),
        "rejected_counts": rejected_counts,
    }

    if not valid_records:
        base_payload["status"] = "BLOCKED"
        base_payload["blocked_reason"] = (
            "No candidate region satisfies Chebyshev > 2*sim_half_m, tif_bounds, "
            "cell/row disjointness, and full required-EARFCN coverage."
        )
        base_payload["selected_region"] = None
        base_payload["tif_bounds_valid"] = False
        base_payload["region_hash"] = _canonical_json_sha256(base_payload)
        return base_payload

    valid_records.sort(key=lambda item: item[0])
    best = valid_records[0][1]
    bx, by = best["center_x"], best["center_y"]

    base_payload.update(
        {
            "status": "OK",
            "selected_region": {
                "center_x": bx,
                "center_y": by,
                "sim_half_m": sim_half_m,
                "eval_half_m": eval_half_m,
                "x_min_guard": bx - sim_half_m,
                "x_max_guard": bx + sim_half_m,
                "y_min_guard": by - sim_half_m,
                "y_max_guard": by + sim_half_m,
            },
            "separation": {
                "chebyshev_m": best["chebyshev_m"],
                "euclidean_m": best["euclidean_m"],
                "min_chebyshev_m": req_cheb,
                "strictly_disjoint": True,
            },
            "tif_bounds_valid": True,
            "disjointness_proof": {
                "n_cells_region_a": int(len(cells_a)),
                "n_cells_region_b": best["n_cells_b"],
                "shared_cells_count": 0,
                "n_rows_region_a": int(len(rows_a)),
                "n_rows_region_b_guard": best["n_rows_b_guard"],
                "n_rows_region_b_eval": best["n_rows_b_eval"],
                "shared_rows_count": 0,
            },
            "per_earfcn": best["per_earfcn"],
            "tx_count_guard": best["n_cells_b"],
            "tx_count_eval": best["n_cells_b_eval"],
            "selection_score": best["score"],
        }
    )
    base_payload["region_hash"] = _canonical_json_sha256(base_payload)
    return base_payload


def make_region_split_table(
    scanner_region_df: pd.DataFrame,
    region_spec: dict[str, Any],
    *,
    source_digest: str = "region_b",
) -> pd.DataFrame:
    """Build unified 5-column split DataFrame (`split='external_region'`) for an isolated external region."""
    sel = region_spec.get("selected_region")
    if not sel:
        raise ValueError("region_spec does not contain a valid selected_region.")
    row_ids = _resolve_row_ids(scanner_region_df, source_digest)
    earfcns = _resolve_earfcn_series(scanner_region_df)
    n = len(scanner_region_df)
    gid = f"region:{float(sel['center_x']):.1f}:{float(sel['center_y']):.1f}"
    out: dict[str, Any] = {
        "row_id": row_ids.to_numpy(dtype=object),
        "strategy": np.full(n, "independent_region", dtype=object),
        "split": np.full(n, "external_region", dtype=object),
        "group_id": np.full(n, gid, dtype=object),
        "buffer_m": np.zeros(n, dtype=np.float64),
    }
    if earfcns is not None:
        out["earfcn"] = earfcns.to_numpy(dtype=np.int64)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 5. Deterministic split hashing & atomic persistence helpers
# ---------------------------------------------------------------------------


def compute_split_hash(split_df: pd.DataFrame) -> str:
    """Order-invariant SHA-256 hash over canonical `(row_id, strategy, split, group_id, buffer_m)` records."""
    missing = [c for c in UNIFIED_SPLIT_COLUMNS if c not in split_df.columns]
    if missing:
        raise ValueError(f"split_df missing unified columns: {missing}")
    validate_join_integrity(split_df)

    ordered = split_df.loc[:, list(UNIFIED_SPLIT_COLUMNS)].copy()
    ordered["row_id"] = ordered["row_id"].astype(str)
    ordered = ordered.sort_values("row_id", kind="mergesort")

    h = hashlib.sha256()
    for rid, strat, sp, gid, buf in zip(
        ordered["row_id"].tolist(),
        ordered["strategy"].astype(str).tolist(),
        ordered["split"].astype(str).tolist(),
        ordered["group_id"].astype(str).tolist(),
        ordered["buffer_m"].astype(np.float64).tolist(),
    ):
        h.update(f"{rid}\t{strat}\t{sp}\t{gid}\t{buf:.6f}\n".encode("utf-8"))
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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
            json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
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


def _format_buffer_tag(buffer_m: float) -> str:
    if abs(buffer_m - round(buffer_m)) < 1e-9:
        return f"{int(round(buffer_m))}m"
    return f"{buffer_m:g}m"


def save_split_artifacts(
    out_dir: str | Path,
    *,
    spatial_split_df: pd.DataFrame | None = None,
    spatial_counts: dict[str, Any] | None = None,
    road_splits: dict[float, tuple[pd.DataFrame, dict[str, Any]]] | None = None,
    region_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write split artifacts (`tmp + fsync + os.replace`) and return deterministic `split_hash`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, str] = {}
    logical_hashes: dict[str, str] = {}

    if spatial_split_df is not None:
        p = _atomic_write_parquet(target_dir / "split.parquet", spatial_split_df)
        saved_paths["split.parquet"] = str(p)
        logical_hashes["split.parquet"] = compute_split_hash(spatial_split_df)

    if spatial_counts is not None:
        p = _atomic_write_json(target_dir / "split_counts.json", spatial_counts)
        saved_paths["split_counts.json"] = str(p)
        logical_hashes["split_counts.json"] = _canonical_json_sha256(spatial_counts)

    if road_splits is not None:
        for buf_val in sorted(road_splits):
            r_df, r_audit = road_splits[buf_val]
            tag = _format_buffer_tag(float(buf_val))
            pq_name = f"split_road_segment_{tag}.parquet"
            js_name = f"split_road_segment_{tag}_counts.json"
            p_pq = _atomic_write_parquet(target_dir / pq_name, r_df)
            p_js = _atomic_write_json(target_dir / js_name, r_audit)
            saved_paths[pq_name] = str(p_pq)
            saved_paths[js_name] = str(p_js)
            logical_hashes[pq_name] = compute_split_hash(r_df)
            logical_hashes[js_name] = _canonical_json_sha256(r_audit)

    if region_split is not None:
        p = _atomic_write_json(target_dir / "region_split.json", region_split)
        saved_paths["region_split.json"] = str(p)
        logical_hashes["region_split.json"] = str(
            region_split.get("region_hash") or _canonical_json_sha256(region_split)
        )

    split_hash = _canonical_json_sha256(logical_hashes)
    return {
        "out_dir": str(target_dir),
        "split_hash": split_hash,
        "artifact_hashes": logical_hashes,
        "paths": saved_paths,
    }
