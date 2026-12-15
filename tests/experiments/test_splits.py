"""Unit and edge-case tests for W1-02 three-strategy spatial splits and leakage prevention."""

from __future__ import annotations

import builtins
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from src.experiments.splits import (
    UNIFIED_SPLIT_COLUMNS,
    VALID_SPLITS,
    assign_spatial_train_mask,
    assign_stable_row_ids,
    audit_spatial_splits,
    compute_split_hash,
    make_dev_views,
    make_region_split_table,
    make_road_segment_splits,
    make_splits,
    save_split_artifacts,
    select_independent_region,
    validate_join_integrity,
)

REQUIRED_EARFCNS = [6250, 1700, 1871, 2850]


def _default_cfg() -> dict[str, Any]:
    return {
        "project": {"operator": "A", "crs": "EPSG:31287"},
        "domain": {
            "center_x": 622408.0,
            "center_y": 482129.0,
            "sim_half_m": 2000.0,
            "eval_half_m": 1000.0,
            "cell_size_m": 10.0,
        },
        "rf": {"earfcns": list(REQUIRED_EARFCNS)},
    }


def _legacy_mask_formula(
    local_x: np.ndarray, local_y: np.ndarray, block_size_m: float = 50.0
) -> np.ndarray:
    """Exact copy of src/calibrate.py:31-34 for reference verification."""
    bx = np.floor(np.asarray(local_x, dtype=np.float64) / block_size_m).astype(np.int64)
    by = np.floor(np.asarray(local_y, dtype=np.float64) / block_size_m).astype(np.int64)
    hashed = ((bx * np.int64(73856093)) ^ (by * np.int64(19349663))) & np.int64(0x7FFFFFFF)
    return (hashed % 10) < 7


def _make_grid_scanner(
    xs: np.ndarray,
    ys: np.ndarray,
    earfcns: list[int] | None = None,
    *,
    include_rsrp: bool = True,
) -> pd.DataFrame:
    """Build a synthetic scanner DataFrame over a grid of (x, y) coordinates."""
    bands = earfcns if earfcns is not None else REQUIRED_EARFCNS
    rows: list[dict[str, Any]] = []
    mid = 1
    t = 0.0
    for y in ys:
        for x in xs:
            for idx, ch in enumerate(bands):
                row: dict[str, Any] = {
                    "measurement_id": mid,
                    "time": t,
                    "local_x": float(x),
                    "local_y": float(y),
                    "channel_number": int(ch),
                    "cell_id": 1000 * (idx + 1) + (mid % 7),
                }
                if include_rsrp:
                    row["rsrp_dbm"] = -90.0 - float(idx)
                rows.append(row)
            mid += 1
            t += 1.0
    return pd.DataFrame(rows)


def _min_dist_between(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    tree = cKDTree(b_xy)
    dists, _ = tree.query(a_xy, k=1)
    return float(np.min(dists))


def _tile_centers(df: pd.DataFrame, eval_half_m: float = 1000.0, cell_size_m: float = 10.0) -> np.ndarray:
    col = np.floor((df["local_x"].to_numpy(dtype=np.float64) + eval_half_m) / cell_size_m)
    row = np.floor((df["local_y"].to_numpy(dtype=np.float64) + eval_half_m) / cell_size_m)
    cx = -eval_half_m + (col + 0.5) * cell_size_m
    cy = -eval_half_m + (row + 0.5) * cell_size_m
    return np.column_stack([cx, cy])


# ---------------------------------------------------------------------------
# 0. CPU-only import & legacy formula parity
# ---------------------------------------------------------------------------


def test_cpu_only_import_without_gpu_libs(monkeypatch: pytest.MonkeyPatch) -> None:
    """src.experiments.splits must import cleanly on CPU-only hosts without GPU libs."""
    blocked = ("mitsuba", "sionna", "sionna.rt", "drjit")
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if any(name == b or name.startswith(f"{b}.") for b in blocked):
            raise ImportError(f"Blocked GPU library import in CPU test: {name}")
        return real_import(name, *args, **kwargs)

    for mod in list(sys.modules):
        if mod == "src.experiments.splits" or any(mod == b or mod.startswith(f"{b}.") for b in blocked):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    reloaded = importlib.import_module("src.experiments.splits")
    assert hasattr(reloaded, "assign_spatial_train_mask")
    assert hasattr(reloaded, "make_splits")
    assert hasattr(reloaded, "make_road_segment_splits")
    assert hasattr(reloaded, "select_independent_region")


def test_assign_spatial_train_mask_exact_parity_negative_coords() -> None:
    """Bit-exact parity with src/calibrate.py:25-34 including negative and boundary coords."""
    rng = np.random.default_rng(12345)
    boundary = np.array(
        [-1000.0, -500.0, -50.0001, -50.0, -49.9999, -0.0001, 0.0, 0.0001, 49.9999, 50.0, 50.0001, 999.9]
    )
    gx, gy = np.meshgrid(boundary, boundary)
    lx = np.concatenate([gx.ravel(), rng.uniform(-2500.0, 2500.0, size=5000)])
    ly = np.concatenate([gy.ravel(), rng.uniform(-2500.0, 2500.0, size=5000)])

    got = assign_spatial_train_mask(lx, ly, block_size_m=50.0)
    expected = _legacy_mask_formula(lx, ly, block_size_m=50.0)
    assert got.dtype == np.bool_
    assert np.array_equal(got, expected)

    # Verify src/calibrate.py still carries the exact same integer formula constants.
    cal_src = (Path(__file__).resolve().parents[2] / "src" / "calibrate.py").read_text(encoding="utf-8")
    assert "73856093" in cal_src
    assert "19349663" in cal_src
    assert "0x7FFFFFFF" in cal_src


# ---------------------------------------------------------------------------
# 1. Strategy 1 — spatial_block
# ---------------------------------------------------------------------------


def test_spatial_block_order_invariance_with_persisted_row_id() -> None:
    """Shuffling rows after attaching stable row_id yields identical split & hash."""
    cfg = _default_cfg()
    xs = np.arange(-950.0, 951.0, 100.0)
    ys = np.arange(-950.0, 951.0, 100.0)
    scanner = _make_grid_scanner(xs, ys)
    scanner["row_id"] = assign_stable_row_ids(scanner, source_digest="abcdef0123456789ffff")

    split_orig = make_splits(scanner, cfg, seed=42, source_digest="abcdef0123456789ffff")
    hash_orig = compute_split_hash(split_orig)

    for perm_seed in (7, 99, 2026):
        shuffled = scanner.sample(frac=1.0, random_state=perm_seed).reset_index(drop=True)
        split_shuf = make_splits(shuffled, cfg, seed=42, source_digest="abcdef0123456789ffff")
        assert compute_split_hash(split_shuf) == hash_orig

        m_orig = split_orig.set_index("row_id")[["split", "group_id", "block_50m_id"]].sort_index()
        m_shuf = split_shuf.set_index("row_id")[["split", "group_id", "block_50m_id"]].sort_index()
        pd.testing.assert_frame_equal(m_orig, m_shuf)


def test_spatial_block_zero_shared_50m_blocks_and_legacy_outer() -> None:
    """Verify exact legacy 50m outer holdout, zero shared 50m blocks, unified schema, and no labels."""
    cfg = _default_cfg()
    xs = np.arange(-975.0, 976.0, 50.0)
    ys = np.arange(-975.0, 976.0, 50.0)
    scanner = _make_grid_scanner(xs, ys)

    split_df = make_splits(scanner, cfg, seed=42)
    for col in UNIFIED_SPLIT_COLUMNS:
        assert col in split_df.columns
    assert "rsrp_dbm" not in split_df.columns
    assert set(split_df["split"].unique()).issubset(set(VALID_SPLITS))
    assert (split_df["strategy"] == "spatial_block").all()
    assert (split_df["buffer_m"] == 0.0).all()

    legacy_train = assign_spatial_train_mask(scanner["local_x"], scanner["local_y"], 50.0)
    assert np.array_equal((split_df["split"] != "outer_holdout").to_numpy(), legacy_train)

    fit_blocks = set(split_df.loc[split_df["split"] == "fit", "block_50m_id"])
    val_blocks = set(split_df.loc[split_df["split"] == "val", "block_50m_id"])
    outer_blocks = set(split_df.loc[split_df["split"] == "outer_holdout", "block_50m_id"])
    assert fit_blocks.isdisjoint(val_blocks)
    assert fit_blocks.isdisjoint(outer_blocks)
    assert val_blocks.isdisjoint(outer_blocks)

    audit = audit_spatial_splits(split_df, scanner, REQUIRED_EARFCNS, cfg=cfg)
    assert audit["status"] == "OK"
    assert audit["shared_50m_blocks"] == 0


def test_spatial_block_rejects_non_multiple_inner_block_and_join_errors() -> None:
    """inner_block_m must be an exact multiple of 50m; join integrity rejects bad keys."""
    cfg = _default_cfg()
    scanner = _make_grid_scanner(np.array([-100.0, 100.0]), np.array([-100.0, 100.0]))
    with pytest.raises(ValueError, match="multiple"):
        make_splits(scanner, cfg, seed=42, inner_block_m=75.0)

    dup_df = scanner.copy()
    dup_df["row_id"] = "same_id"
    with pytest.raises(ValueError, match="duplicate"):
        validate_join_integrity(dup_df)

    bad_earfcn = scanner.copy()
    bad_earfcn["earfcn"] = bad_earfcn["channel_number"] + 1
    with pytest.raises(ValueError, match="channel_number"):
        validate_join_integrity(bad_earfcn)

    dup_manifest = pd.DataFrame({"earfcn": [6250, 6250], "cell_id": [1, 1]})
    with pytest.raises(ValueError, match="manifest"):
        validate_join_integrity(scanner, manifest_df=dup_manifest)


def test_spatial_block_audit_empty_carrier_blocked_and_cluster_warning() -> None:
    """Empty required band -> BLOCKED; low val cluster count -> cluster_warning=True."""
    cfg = _default_cfg()
    # Missing 2850 completely -> BLOCKED
    xs_small = np.arange(-400.0, 401.0, 200.0)
    ys_small = np.arange(-400.0, 401.0, 200.0)
    scanner_missing = _make_grid_scanner(xs_small, ys_small, earfcns=[6250, 1700, 1871])
    split_missing = make_splits(scanner_missing, cfg, seed=42)
    audit_missing = audit_spatial_splits(split_missing, scanner_missing, REQUIRED_EARFCNS, cfg=cfg)
    assert audit_missing["status"] == "BLOCKED"
    assert any("2850" in r for r in audit_missing["blocked_reasons"])

    # All 4 carriers present, small area (25 groups of 200m -> ~5 val clusters < 30 and < 12)
    scanner_low_g = _make_grid_scanner(xs_small, ys_small, earfcns=REQUIRED_EARFCNS)
    split_low_g = make_splits(scanner_low_g, cfg, seed=42)
    audit_low_g = audit_spatial_splits(split_low_g, scanner_low_g, REQUIRED_EARFCNS, cfg=cfg)
    assert audit_low_g["status"] == "OK"
    assert audit_low_g["cluster_warning"] is True
    assert audit_low_g["cluster_recommendation"] is not None

    # Dense 100m inner blocks over 4 km -> >= 30 val clusters overall and >= 12 per carrier
    xs_big = np.arange(-1500.0, 1501.0, 100.0)
    ys_big = np.arange(-1500.0, 1501.0, 100.0)
    scanner_big = _make_grid_scanner(xs_big, ys_big, earfcns=REQUIRED_EARFCNS)
    split_big = make_splits(scanner_big, cfg, seed=42, inner_block_m=100.0)
    audit_big = audit_spatial_splits(split_big, scanner_big, REQUIRED_EARFCNS, cfg=cfg)
    assert audit_big["status"] == "OK"
    assert audit_big["cluster_warning"] is False


def test_make_dev_views_strictly_excludes_outer_holdout_and_buffers() -> None:
    """make_dev_views returns strictly (fit_df, val_df) excluding outer_holdout/buffer_excluded."""
    cfg = _default_cfg()
    scanner = _make_grid_scanner(np.arange(-500.0, 501.0, 100.0), np.arange(-500.0, 501.0, 100.0))
    scanner["row_id"] = assign_stable_row_ids(scanner, "devtest")
    split_df = make_splits(scanner, cfg, seed=42, source_digest="devtest")

    fit_df, val_df = make_dev_views(split_df, scanner)
    expected_fit = set(split_df.loc[split_df["split"] == "fit", "row_id"])
    expected_val = set(split_df.loc[split_df["split"] == "val", "row_id"])
    outer_ids = set(split_df.loc[split_df["split"] == "outer_holdout", "row_id"])

    assert set(fit_df["row_id"]) == expected_fit
    assert set(val_df["row_id"]) == expected_val
    assert set(fit_df["row_id"]).isdisjoint(outer_ids)
    assert set(val_df["row_id"]).isdisjoint(outer_ids)
    assert set(fit_df["row_id"]).isdisjoint(set(val_df["row_id"]))


# ---------------------------------------------------------------------------
# 2. Strategy 2 — road_segment
# ---------------------------------------------------------------------------


def _build_track_rows(
    points: list[tuple[float, float, float]],
    *,
    start_mid: int = 1,
    earfcns: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Expand (t, x, y) snapshots into multi-cell scanner rows sharing measurement_id."""
    bands = earfcns if earfcns is not None else REQUIRED_EARFCNS
    out: list[dict[str, Any]] = []
    for i, (t, x, y) in enumerate(points):
        mid = start_mid + i
        for b_idx, ch in enumerate(bands):
            out.append(
                {
                    "measurement_id": mid,
                    "time": float(t),
                    "local_x": float(x),
                    "local_y": float(y),
                    "channel_number": int(ch),
                    "cell_id": 5000 + b_idx,
                    "rsrp_dbm": -95.0,
                }
            )
    return out


def test_road_segment_snapshot_dedup_keeps_multicell_together() -> None:
    """Multi-cell rows sharing (measurement_id, time) never split across corridors or splits."""
    cfg = _default_cfg()
    rows: list[dict[str, Any]] = []
    mid = 1
    t = 0.0
    # 6 well-separated corridors (each 200 m apart in y)
    for c_idx in range(6):
        y = -500.0 + c_idx * 200.0
        pts = [(t + k, -100.0 + k * 15.0, y) for k in range(12)]
        rows.extend(_build_track_rows(pts, start_mid=mid))
        mid += len(pts)
        t += 100.0  # time break between corridors

    scanner = pd.DataFrame(rows)
    road_df, audit = make_road_segment_splits(scanner, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")
    assert audit["n_snapshots"] == 6 * 12
    assert audit["n_corridors"] == 6
    assert audit["shared_measurement_ids"] == 0

    merged = scanner[["measurement_id"]].copy()
    merged["split"] = road_df["split"].to_numpy()
    merged["group_id"] = road_df["group_id"].to_numpy()
    assert (merged.groupby("measurement_id")["split"].nunique() == 1).all()
    assert (merged.groupby("measurement_id")["group_id"].nunique() == 1).all()


def test_road_segment_stationary_red_light_jitter_does_not_split() -> None:
    """Stationary GPS jitter (ds < 5 m with large jitter angles) must NOT split a segment."""
    cfg = _default_cfg()
    pts: list[tuple[float, float, float]] = []
    t = 0.0
    # Move East 80 m (10 m steps)
    for k in range(9):
        pts.append((t, k * 10.0, 0.0))
        t += 1.0
    # Red-light stop: 10 samples jittering < 3 m in wild directions (90/180 deg angles)
    jitter = [
        (0.0, 1.5),
        (-1.2, -1.0),
        (1.0, -1.4),
        (-1.5, 1.2),
        (0.5, 1.8),
        (-1.0, -1.2),
        (1.3, 0.2),
        (-0.8, 1.1),
        (0.4, -0.9),
        (0.0, 0.0),
    ]
    for jx, jy in jitter:
        pts.append((t, 80.0 + jx, jy))
        t += 1.0
    # Resume moving East another 80 m
    for k in range(1, 9):
        pts.append((t, 80.0 + k * 10.0, 0.0))
        t += 1.0

    scanner = pd.DataFrame(_build_track_rows(pts, start_mid=1))
    _, audit = make_road_segment_splits(scanner, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")
    assert audit["n_raw_segments"] == 1
    assert audit["n_corridors"] == 1


def test_road_segment_90deg_intersection_and_consecutive_250m_no_collapse() -> None:
    """4-way 90-deg intersection and consecutive 250 m road pieces must NOT collapse into 1 corridor."""
    cfg = _default_cfg()

    # (a) 4-way 90-degree intersection centered at (0, 0)
    ew_pts = [(float(k), -100.0 + k * 10.0, 0.0) for k in range(21)]
    ns_pts = [(200.0 + float(k), 0.0, -100.0 + k * 10.0) for k in range(21)]
    inter_df = pd.DataFrame(
        _build_track_rows(ew_pts, start_mid=1) + _build_track_rows(ns_pts, start_mid=100)
    )
    _, inter_audit = make_road_segment_splits(inter_df, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")
    assert inter_audit["n_raw_segments"] == 2
    assert inter_audit["n_corridors"] == 2

    # (b) Long straight 1000 m road -> 4 consecutive <= 250 m segments must stay 4 distinct corridors
    straight_pts = [(float(k), float(k * 20.0), 0.0) for k in range(51)]  # 0 .. 1000 m
    straight_df = pd.DataFrame(_build_track_rows(straight_pts, start_mid=1))
    _, straight_audit = make_road_segment_splits(
        straight_df, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full", max_seg_len_m=250.0
    )
    assert straight_audit["n_raw_segments"] >= 4
    assert straight_audit["n_corridors"] == straight_audit["n_raw_segments"]


def test_road_segment_parallel_outbound_return_merges_and_non_transitive() -> None:
    """Parallel outbound+return within 25 m merges; angled chain 0->20->40->60 does NOT chain."""
    cfg = _default_cfg()

    # (a) Parallel outbound East (y=0) and return West (y=12 m) after a time gap
    out_pts = [(float(k), float(k * 10.0), 0.0) for k in range(20)]
    ret_pts = [(200.0 + float(k), float((19 - k) * 10.0), 12.0) for k in range(20)]
    par_df = pd.DataFrame(
        _build_track_rows(out_pts, start_mid=1) + _build_track_rows(ret_pts, start_mid=100)
    )
    _, par_audit = make_road_segment_splits(par_df, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")
    assert par_audit["n_raw_segments"] == 2
    assert par_audit["n_corridors"] == 1

    # (b) Parallel outbound+return right after an immediate U-turn (no time gap)
    uturn_pts = [(float(k), float(k * 10.0), 0.0) for k in range(20)] + [
        (20.0 + float(k), float((19 - k) * 10.0), 10.0) for k in range(20)
    ]
    uturn_df = pd.DataFrame(_build_track_rows(uturn_pts, start_mid=1))
    _, uturn_audit = make_road_segment_splits(uturn_df, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")
    assert uturn_audit["n_raw_segments"] == 2
    assert uturn_audit["n_corridors"] == 1

    # (c) Non-transitivity: 4 segments through origin at 0°, 20°, 40°, 60° (short enough that adjacent
    # pairs overlap >= 50% within 25m, while 0° and 60° differ by 60° > 25°) -> cannot collapse to 1!
    rows_chain: list[dict[str, Any]] = []
    mid = 1
    for idx, deg in enumerate((0.0, 20.0, 40.0, 60.0)):
        rad = np.radians(deg)
        pts = [
            (idx * 200.0 + k, float(s * np.cos(rad)), float(s * np.sin(rad)))
            for k, s in enumerate(np.linspace(-50.0, 50.0, 11))
        ]
        rows_chain.extend(_build_track_rows(pts, start_mid=mid))
        mid += len(pts)
    chain_df = pd.DataFrame(rows_chain)
    road_chain, chain_audit = make_road_segment_splits(
        chain_df, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full"
    )
    assert chain_audit["n_corridors"] >= 2
    # Segment at 0° (first 11*4 rows) and segment at 60° (last 11*4 rows) must have different corridors
    assert road_chain["group_id"].iloc[0] != road_chain["group_id"].iloc[-1]


def test_road_segment_mode_2b_full_symmetric_buffer_all_3_pairs() -> None:
    """Symmetric buffer >= buffer_m verified across all 3 pairs on BOTH raw & 10m tiles."""
    cfg = _default_cfg()
    rows: list[dict[str, Any]] = []
    mid = 1
    t = 0.0
    # 12 parallel East-West corridors spaced 35 m apart in Y (so neighbors are within 50 m!)
    # plus 6 more spaced 80 m apart so plenty survive buffering.
    y_coords = [-800.0 + i * 35.0 for i in range(8)] + [-300.0 + i * 120.0 for i in range(10)]
    for y in y_coords:
        pts = [(t + k, -200.0 + k * 10.0, y) for k in range(20)]
        rows.extend(_build_track_rows(pts, start_mid=mid))
        mid += len(pts)
        t += 100.0

    scanner = pd.DataFrame(rows)
    for buf in (50.0, 100.0):
        road_df, audit = make_road_segment_splits(
            scanner, cfg, seed=42, buffer_m=buf, mode="mode_2b_full"
        )
        assert audit["shared_measurement_ids"] == 0
        assert audit["shared_corridors_all_active"] == 0
        assert audit["buffer_excluded_total"] == int((road_df["split"] == "buffer_excluded").sum())
        assert sum(audit["buffer_excluded_by_earfcn"].values()) == audit["buffer_excluded_total"]

        # Verify ALL 3 active pairs satisfy min_dist >= buffer_m on BOTH raw points AND 10m tiles
        for s1, s2 in (("fit", "val"), ("fit", "outer_holdout"), ("val", "outer_holdout")):
            m1 = (road_df["split"] == s1).to_numpy()
            m2 = (road_df["split"] == s2).to_numpy()
            assert m1.any() and m2.any(), f"Expected non-empty splits {s1}, {s2} for buffer={buf}"
            raw_d = _min_dist_between(
                scanner.loc[m1, ["local_x", "local_y"]].to_numpy(),
                scanner.loc[m2, ["local_x", "local_y"]].to_numpy(),
            )
            tile_d = _min_dist_between(_tile_centers(scanner.loc[m1]), _tile_centers(scanner.loc[m2]))
            assert raw_d >= buf - 1e-9
            assert tile_d >= buf - 1e-9
            key = f"{s1}__{s2}"
            assert audit["pairwise_min_dist_raw_m"][key] >= buf - 1e-9
            assert audit["pairwise_min_dist_tile_m"][key] >= buf - 1e-9


def test_road_segment_mode_2b_week2_and_mode_2a_leakage_invariants() -> None:
    """Mode 2B Week 2 enforces symmetric 3-pair buffer; Mode 2A has zero overlap with S1.fit & S1.outer."""
    cfg = _default_cfg()
    rows: list[dict[str, Any]] = []
    mid = 1
    t = 0.0
    # Create 24 distinct short corridors spread across the 2 km window
    for ix in range(-3, 3):
        for iy in range(-2, 2):
            base_x = ix * 300.0 + 10.0
            base_y = iy * 300.0 + 10.0
            pts = [(t + k, base_x + k * 10.0, base_y) for k in range(15)]
            rows.extend(_build_track_rows(pts, start_mid=mid))
            mid += len(pts)
            t += 100.0

    scanner = pd.DataFrame(rows)
    scanner["row_id"] = assign_stable_row_ids(scanner, "mode2test")
    s1_df = make_splits(scanner, cfg, seed=42, source_digest="mode2test")

    # Mode 2B Week 2
    r2b_df, a2b = make_road_segment_splits(
        scanner, cfg, seed=42, source_digest="mode2test", buffer_m=50.0, mode="mode_2b_week2", spatial_split_df=s1_df
    )
    assert a2b["shared_measurement_ids"] == 0
    assert a2b["shared_corridors_fit_val"] == 0
    for s1, s2 in (("fit", "val"), ("fit", "outer_holdout"), ("val", "outer_holdout")):
        m1 = (r2b_df["split"] == s1).to_numpy()
        m2 = (r2b_df["split"] == s2).to_numpy()
        if m1.any() and m2.any():
            assert _min_dist_between(
                scanner.loc[m1, ["local_x", "local_y"]].to_numpy(),
                scanner.loc[m2, ["local_x", "local_y"]].to_numpy(),
            ) >= 50.0 - 1e-9
            assert _min_dist_between(
                _tile_centers(scanner.loc[m1]), _tile_centers(scanner.loc[m2])
            ) >= 50.0 - 1e-9

    # Mode 2A
    r2a_df, a2a = make_road_segment_splits(
        scanner, cfg, seed=42, source_digest="mode2test", buffer_m=50.0, mode="mode_2a", spatial_split_df=s1_df
    )
    s1_fit_ids = set(s1_df.loc[s1_df["split"] == "fit", "row_id"])
    s1_val_ids = set(s1_df.loc[s1_df["split"] == "val", "row_id"])
    s1_outer_ids = set(s1_df.loc[s1_df["split"] == "outer_holdout", "row_id"])

    m2a_val_ids = set(r2a_df.loc[r2a_df["split"] == "val", "row_id"])
    assert m2a_val_ids.issubset(s1_val_ids)
    assert m2a_val_ids.isdisjoint(s1_fit_ids)
    assert m2a_val_ids.isdisjoint(s1_outer_ids)
    assert a2a["shared_corridors_fit_val"] == 0
    if m2a_val_ids:
        m_val = (r2a_df["split"] == "val").to_numpy()
        m_fit = (r2a_df["split"] == "fit").to_numpy()
        assert _min_dist_between(
            scanner.loc[m_val, ["local_x", "local_y"]].to_numpy(),
            scanner.loc[m_fit, ["local_x", "local_y"]].to_numpy(),
        ) >= 50.0 - 1e-9
        assert _min_dist_between(
            _tile_centers(scanner.loc[m_val]), _tile_centers(scanner.loc[m_fit])
        ) >= 50.0 - 1e-9


def test_road_segment_blocked_and_underpowered_flags() -> None:
    """Huge buffer wiping out active split -> BLOCKED; <20 tiles or <5 corridors -> UNDERPOWERED."""
    cfg = _default_cfg()
    rows: list[dict[str, Any]] = []
    mid = 1
    t = 0.0
    # 4 short corridors (100 m apart, 5 points each -> < 20 tiles and < 5 corridors per split)
    for idx in range(4):
        pts = [(t + k, float(k * 15.0), float(idx * 150.0)) for k in range(5)]
        rows.extend(_build_track_rows(pts, start_mid=mid))
        mid += len(pts)
        t += 100.0
    scanner = pd.DataFrame(rows)

    _, audit_under = make_road_segment_splits(scanner, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")
    assert audit_under["status"] == "OK"
    assert audit_under["adequacy"] == "UNDERPOWERED"

    # Huge buffer (1000 m) wipes out all pairwise points -> BLOCKED
    _, audit_blocked = make_road_segment_splits(scanner, cfg, seed=42, buffer_m=1000.0, mode="mode_2b_full")
    assert audit_blocked["status"] == "BLOCKED"
    assert len(audit_blocked["blocked_reasons"]) > 0


# ---------------------------------------------------------------------------
# 3. Strategy 3 — independent_region
# ---------------------------------------------------------------------------


def _make_city_cluster(
    cx: float,
    cy: float,
    *,
    cell_id_start: int,
    row_id_prefix: str,
    earfcns: list[int] | None = None,
    n_grid: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic city-wide scanner and cell DataFrames around (cx, cy)."""
    bands = earfcns if earfcns is not None else REQUIRED_EARFCNS
    cells_rows: list[dict[str, Any]] = []
    scan_rows: list[dict[str, Any]] = []
    cid = cell_id_start
    rid = 0
    for b_idx, ch in enumerate(bands):
        cells_rows.append(
            {
                "cell_id": cid,
                "enb_id": cell_id_start // 100,
                "channel_number": int(ch),
                "x": cx + b_idx * 25.0,
                "y": cy + b_idx * 25.0,
            }
        )
        for gx in range(n_grid):
            for gy in range(n_grid):
                scan_rows.append(
                    {
                        "row_id": f"{row_id_prefix}:{rid}",
                        "cell_id": cid,
                        "channel_number": int(ch),
                        "x": cx - 200.0 + gx * 40.0,
                        "y": cy - 200.0 + gy * 40.0,
                        "rsrp_dbm": -92.0,
                    }
                )
                rid += 1
        cid += 1
    return pd.DataFrame(scan_rows), pd.DataFrame(cells_rows)


def test_independent_region_rejects_diagonal_2830_2830() -> None:
    """Explicitly reject diagonal (ref_x+2830, ref_y+2830): L2=4002m > 4000m but L_inf=2830m <= 4000m."""
    cfg = _default_cfg()
    ref_x = cfg["domain"]["center_x"]
    ref_y = cfg["domain"]["center_y"]
    tif_bounds = {
        "x_min": ref_x - 10000.0,
        "x_max": ref_x + 10000.0,
        "y_min": ref_y - 10000.0,
        "y_max": ref_y + 10000.0,
    }

    scan_a, cells_a = _make_city_cluster(ref_x, ref_y, cell_id_start=100, row_id_prefix="regA")
    diag_x, diag_y = ref_x + 2830.0, ref_y + 2830.0
    scan_diag, cells_diag = _make_city_cluster(diag_x, diag_y, cell_id_start=200, row_id_prefix="diag")

    scanner_city = pd.concat([scan_a, scan_diag], ignore_index=True)
    cells_city = pd.concat([cells_a, cells_diag], ignore_index=True)

    result = select_independent_region(
        scanner_city,
        cells_city,
        cfg,
        tif_bounds,
        candidate_centers=[(diag_x, diag_y)],
    )
    assert result["status"] == "BLOCKED"
    assert result["selected_region"] is None
    assert result["rejected_counts"]["chebyshev"] == 1


def test_independent_region_accepts_valid_chebyshev_and_enforces_all_gates() -> None:
    """Accept valid L_inf > 4000 m region; reject out-of-bounds, missing EARFCN, and shared cells."""
    cfg = _default_cfg()
    ref_x = cfg["domain"]["center_x"]
    ref_y = cfg["domain"]["center_y"]
    tif_bounds = {
        "x_min": ref_x - 6000.0,
        "x_max": ref_x + 9000.0,
        "y_min": ref_y - 6000.0,
        "y_max": ref_y + 9000.0,
    }

    scan_a, cells_a = _make_city_cluster(ref_x, ref_y, cell_id_start=100, row_id_prefix="regA")
    # Candidate 1: diagonal (2830, 2830) -> rejected by Chebyshev
    c_diag = (ref_x + 2830.0, ref_y + 2830.0)
    # Candidate 2: outside tif_bounds (x_max is ref_x+9000, guard needs +2000 -> center > ref_x+7000 invalid)
    c_oob = (ref_x + 7500.0, ref_y)
    # Candidate 3: missing EARFCN 2850 at (ref_x + 5000, ref_y - 3000)
    c_miss = (ref_x + 5000.0, ref_y - 3000.0)
    scan_miss, cells_miss = _make_city_cluster(
        c_miss[0], c_miss[1], cell_id_start=300, row_id_prefix="miss", earfcns=[6250, 1700, 1871]
    )
    # Candidate 4: valid Chebyshev > 4000 m, all 4 EARFCNs, lower coverage (3x3 grid)
    c_ok1 = (ref_x + 5000.0, ref_y + 1000.0)
    scan_ok1, cells_ok1 = _make_city_cluster(
        c_ok1[0], c_ok1[1], cell_id_start=400, row_id_prefix="ok1", n_grid=3
    )
    # Candidate 5: valid Chebyshev > 4000 m, all 4 EARFCNs, higher coverage (5x5 grid)
    c_ok2 = (ref_x + 6000.0, ref_y + 5000.0)
    scan_ok2, cells_ok2 = _make_city_cluster(
        c_ok2[0], c_ok2[1], cell_id_start=500, row_id_prefix="ok2", n_grid=5
    )

    scanner_city = pd.concat([scan_a, scan_miss, scan_ok1, scan_ok2], ignore_index=True)
    cells_city = pd.concat([cells_a, cells_miss, cells_ok1, cells_ok2], ignore_index=True)

    res = select_independent_region(
        scanner_city,
        cells_city,
        cfg,
        tif_bounds,
        candidate_centers=[c_diag, c_oob, c_miss, c_ok1, c_ok2],
    )
    assert res["status"] == "OK"
    assert res["selected_region"]["center_x"] == pytest.approx(c_ok2[0])
    assert res["selected_region"]["center_y"] == pytest.approx(c_ok2[1])
    assert res["separation"]["chebyshev_m"] > 4000.0
    assert res["tif_bounds_valid"] is True
    assert res["disjointness_proof"]["shared_cells_count"] == 0
    assert res["disjointness_proof"]["shared_rows_count"] == 0
    assert res["rejected_counts"]["chebyshev"] == 1
    assert res["rejected_counts"]["tif_bounds"] == 1
    assert res["rejected_counts"]["missing_earfcn"] == 1
    assert set(res["per_earfcn"].keys()) == {str(ch) for ch in REQUIRED_EARFCNS}
    assert isinstance(res["region_hash"], str) and len(res["region_hash"]) == 64

    # Shared cell_id gate test: clone a Region A cell_id into Candidate 4
    cells_shared = cells_ok1.copy()
    cells_shared.loc[0, "cell_id"] = int(cells_a["cell_id"].iloc[0])
    res_shared = select_independent_region(
        pd.concat([scan_a, scan_ok1], ignore_index=True),
        pd.concat([cells_a, cells_shared], ignore_index=True),
        cfg,
        tif_bounds,
        candidate_centers=[c_ok1],
    )
    assert res_shared["status"] == "BLOCKED"
    assert res_shared["rejected_counts"]["shared_cells"] == 1

    # Unified table helper for Region B
    reg_tbl = make_region_split_table(scan_ok2, res)
    assert list(reg_tbl.columns[:5]) == list(UNIFIED_SPLIT_COLUMNS)
    assert (reg_tbl["strategy"] == "independent_region").all()
    assert (reg_tbl["split"] == "external_region").all()


# ---------------------------------------------------------------------------
# 4. Atomic save helpers
# ---------------------------------------------------------------------------


def test_save_split_artifacts_atomic_and_deterministic_hash(tmp_path: Path) -> None:
    """Atomic save writes parquet & json artifacts cleanly with deterministic split_hash."""
    cfg = _default_cfg()
    scanner = _make_grid_scanner(np.arange(-400.0, 401.0, 100.0), np.arange(-400.0, 401.0, 100.0))
    scanner["row_id"] = assign_stable_row_ids(scanner, "atomictest")

    s1_df = make_splits(scanner, cfg, seed=42, source_digest="atomictest")
    s1_audit = audit_spatial_splits(s1_df, scanner, REQUIRED_EARFCNS, cfg=cfg)
    r_df, r_audit = make_road_segment_splits(
        scanner, cfg, seed=42, source_digest="atomictest", buffer_m=50.0, mode="mode_2b_full"
    )
    region_spec = {
        "strategy": "independent_region",
        "split": "external_region",
        "status": "OK",
        "selected_region": {"center_x": 627408.0, "center_y": 482129.0},
        "region_hash": "0" * 64,
    }

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    manifest_a = save_split_artifacts(
        dir_a,
        spatial_split_df=s1_df,
        spatial_counts=s1_audit,
        road_splits={50.0: (r_df, r_audit)},
        region_split=region_spec,
    )
    manifest_b = save_split_artifacts(
        dir_b,
        spatial_split_df=s1_df.sample(frac=1.0, random_state=13).reset_index(drop=True),
        spatial_counts=s1_audit,
        road_splits={50.0: (r_df.sample(frac=1.0, random_state=17).reset_index(drop=True), r_audit)},
        region_split=region_spec,
    )

    assert manifest_a["split_hash"] == manifest_b["split_hash"]
    assert (dir_a / "split.parquet").exists()
    assert (dir_a / "split_counts.json").exists()
    assert (dir_a / "split_road_segment_50m.parquet").exists()
    assert (dir_a / "region_split.json").exists()
    assert not any(p.suffix == ".tmp" for p in dir_a.iterdir())

    loaded_s1 = pd.read_parquet(dir_a / "split.parquet")
    assert len(loaded_s1) == len(s1_df)
    loaded_counts = json.loads((dir_a / "split_counts.json").read_text(encoding="utf-8"))
    assert loaded_counts["status"] == s1_audit["status"]


# ---------------------------------------------------------------------------
# 5. Additional edge cases (datetime64 units, tile-center buffer, grid search)
# ---------------------------------------------------------------------------


def test_road_segment_datetime64_units_and_no_measurement_id_fallback() -> None:
    """Handle datetime64[us] and datetime64[ns] accurately and fall back when measurement_id absent."""
    cfg = _default_cfg()
    base = pd.Timestamp("2024-06-01 10:00:00")
    # Two segments separated by a 25 s time break (dt_break_s = 10 s)
    t_seg1 = [base + pd.Timedelta(seconds=k) for k in range(6)]
    t_seg2 = [base + pd.Timedelta(seconds=30 + k) for k in range(6)]
    times = t_seg1 + t_seg2
    xs = [float(k * 10.0) for k in range(6)] + [float(k * 10.0) for k in range(6)]
    ys = [0.0] * 6 + [200.0] * 6

    for unit in ("us", "ns"):
        df = pd.DataFrame(
            {
                "time": pd.Series(times).astype(f"datetime64[{unit}]"),
                "local_x": xs,
                "local_y": ys,
                "channel_number": [6250] * len(times),
            }
        )
        _, audit = make_road_segment_splits(
            df, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full", required_earfcns=[6250]
        )
        assert audit["n_snapshots"] == 12
        assert audit["n_raw_segments"] == 2
        assert audit["n_corridors"] == 2


def test_road_segment_tile_center_buffer_enforced_even_when_raw_dist_ge_buffer() -> None:
    """Exclude points whose raw distance is >= 50 m (50.2 m) when 10 m tile-center distance is < 50 m (40 m)."""
    cfg = _default_cfg()
    # Two corridors separated in Y:
    # Corridor A at y = 0.1 (tile row center y = 5.0)
    # Corridor B at y = 50.3 (wait: tile row [50, 60) has center 55.0 -> tile dist = 50.0).
    # Instead: Corridor A at y = 0.2 (tile [0, 10) center = 5.0)
    # Corridor B at y = 49.8 -> raw dist = 49.6 < 50.
    # For raw >= 50 AND tile < 50:
    # Corridor A at y = 0.05 (tile [0, 10) -> center 5.0),
    # wait: tile center dist is |cy_b - cy_a|. If cy_a = 5.0 and cy_b = 45.0 (tile [40, 50)), max raw y in [40,50) is 49.99 -> raw_y - 0.05 = 49.94 < 50.
    # Diagonal case achieves raw >= 50 while tile < 50!
    # Point A at (0.1, 0.1) -> tile center (5.0, 5.0).
    # Point B at (39.9, 39.9) -> tile [30, 40) x [30, 40) -> tile center (35.0, 35.0)!
    # Raw distance = hypot(39.8, 39.8) = 56.286 m >= 50.0 m!
    # Tile center distance = hypot(30.0, 30.0) = 42.426 m < 50.0 m!
    rows = (
        _build_track_rows([(float(k), 0.1 - k * 10.0, 0.1) for k in range(6)], start_mid=1)
        + _build_track_rows([(200.0 + float(k), 39.9 + k * 10.0, 39.9) for k in range(6)], start_mid=100)
        + _build_track_rows([(400.0 + float(k), -400.0 + k * 10.0, -400.0) for k in range(6)], start_mid=200)
    )
    scanner = pd.DataFrame(rows)
    road_df, _ = make_road_segment_splits(scanner, cfg, seed=42, buffer_m=50.0, mode="mode_2b_full")

    # Verify post-buffer tile-center distance >= 50 m across ALL active split pairs
    for s1, s2 in (("fit", "val"), ("fit", "outer_holdout"), ("val", "outer_holdout")):
        m1 = (road_df["split"] == s1).to_numpy()
        m2 = (road_df["split"] == s2).to_numpy()
        if m1.any() and m2.any():
            assert _min_dist_between(_tile_centers(scanner.loc[m1]), _tile_centers(scanner.loc[m2])) >= 50.0 - 1e-9
    # Confirm the diagonal close pair (raw=56.3m >= 50m, tile=42.4m < 50m) triggered buffer_excluded!
    assert (road_df["split"] == "buffer_excluded").any()


def test_road_segment_order_invariance_under_shuffling() -> None:
    """Shuffling scanner rows with persisted row_id produces identical Strategy 2 split & hash."""
    cfg = _default_cfg()
    rows: list[dict[str, Any]] = []
    mid = 1
    t = 0.0
    for idx in range(8):
        pts = [(t + k, -200.0 + k * 15.0, -500.0 + idx * 140.0) for k in range(10)]
        rows.extend(_build_track_rows(pts, start_mid=mid))
        mid += len(pts)
        t += 100.0
    scanner = pd.DataFrame(rows)
    scanner["row_id"] = assign_stable_row_ids(scanner, "roadshuf")

    r_orig, _ = make_road_segment_splits(
        scanner, cfg, seed=42, source_digest="roadshuf", buffer_m=50.0, mode="mode_2b_full"
    )
    h_orig = compute_split_hash(r_orig)

    shuffled = scanner.sample(frac=1.0, random_state=314).reset_index(drop=True)
    r_shuf, _ = make_road_segment_splits(
        shuffled, cfg, seed=42, source_digest="roadshuf", buffer_m=50.0, mode="mode_2b_full"
    )
    assert compute_split_hash(r_shuf) == h_orig


def test_independent_region_automatic_grid_search_without_explicit_candidates() -> None:
    """select_independent_region discovers valid region via automatic grid search over tif_bounds."""
    cfg = _default_cfg()
    ref_x = cfg["domain"]["center_x"]
    ref_y = cfg["domain"]["center_y"]
    tif_bounds = {
        "x_min": ref_x - 3000.0,
        "x_max": ref_x + 9000.0,
        "y_min": ref_y - 3000.0,
        "y_max": ref_y + 9000.0,
    }
    scan_a, cells_a = _make_city_cluster(ref_x, ref_y, cell_id_start=100, row_id_prefix="regA")
    # Place a diagonal trap at (ref_x + 3000, ref_y + 3000) (L2=4243m > 4000m, L_inf=3000m <= 4000m)
    scan_diag, cells_diag = _make_city_cluster(
        ref_x + 3000.0, ref_y + 3000.0, cell_id_start=200, row_id_prefix="diagTrap", n_grid=6
    )
    # Place a genuine Chebyshev-disjoint cluster at (ref_x + 5600, ref_y + 5900) -> grid point (628000, 488000)
    target_x = float(np.round((ref_x + 5600.0) / 1000.0) * 1000.0)
    target_y = float(np.round((ref_y + 5900.0) / 1000.0) * 1000.0)
    scan_b, cells_b = _make_city_cluster(
        target_x, target_y, cell_id_start=300, row_id_prefix="regB", n_grid=4
    )

    res = select_independent_region(
        pd.concat([scan_a, scan_diag, scan_b], ignore_index=True),
        pd.concat([cells_a, cells_diag, cells_b], ignore_index=True),
        cfg,
        tif_bounds,
        candidate_step_m=1000.0,
    )
    assert res["status"] == "OK"
    assert res["separation"]["chebyshev_m"] > 4000.0
    assert res["disjointness_proof"]["shared_cells_count"] == 0
    assert res["disjointness_proof"]["shared_rows_count"] == 0
    assert res["rejected_counts"]["chebyshev"] >= 1



def test_review_authoritative_split_and_invalid_road_parent():
    cfg = _default_cfg()
    scanner = _make_grid_scanner(np.arange(-500, 500, 50), np.array([0, 200, 400]))
    scanner["row_id"] = assign_stable_row_ids(scanner, "review")
    split = make_splits(scanner, cfg)
    fit, val = make_dev_views(split, scanner.assign(split="fit", group_id="stale"))
    assert set(fit.row_id) == set(split.query('split == "fit"').row_id)
    assert "stale" not in set(val.group_id)
    with pytest.raises(ValueError, match="row_id"):
        make_dev_views(split.iloc[::-1], scanner.drop(columns="row_id"))
    for bad in [pd.concat([split, split.iloc[:1]]), split.assign(split="unknown")]:
        with pytest.raises(ValueError):
            make_road_segment_splits(scanner, cfg, spatial_split_df=bad)


def test_review_unmatched_external_transmitters():
    cfg = _default_cfg()
    x, y = cfg["domain"]["center_x"] + 6000, cfg["domain"]["center_y"]
    scan, cells = _make_city_cluster(x, y, cell_id_start=123, row_id_prefix="b")
    bounds = dict(x_min=x-3000, x_max=x+3000, y_min=y-3000, y_max=y+3000)
    spec = select_independent_region(scan.assign(cell_id=99999), cells, cfg, bounds,
                                     candidate_centers=[(x, y)])
    assert spec["status"] == "BLOCKED"
