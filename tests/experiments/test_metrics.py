"""Unit and edge-case tests for W1-04 matched-support scoring, link tiles, losses, and bootstrap."""

from __future__ import annotations

import builtins
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.experiments.metrics import (
    DEFAULT_SCORING_POLICY,
    PREDICTION_COLUMNS,
    aggregate_link_tiles,
    bootstrap_paired_diff,
    build_predictions_table,
    build_support_table,
    compute_legacy_penalized_loss,
    compute_smooth_monotonic_loss,
    save_scoring_artifacts,
    score,
)

REQUIRED_EARFCNS = [6250, 1700, 1871, 2850]


def _default_cfg(
    *,
    feeder_loss_db: float = 0.0,
    exclude_indoor_gnss: bool = True,
    min_measured_rsrp_dbm: float = -125.0,
    min_simulated_rsrp_dbm: float = -135.0,
) -> dict[str, Any]:
    return {
        "domain": {
            "eval_half_m": 1000.0,
            "cell_size_m": 10.0,
        },
        "rf": {
            "earfcns": list(REQUIRED_EARFCNS),
            "feeder_loss_db": feeder_loss_db,
        },
        "validation": {
            "exclude_indoor_gnss": exclude_indoor_gnss,
            "min_measured_rsrp_dbm": min_measured_rsrp_dbm,
            "min_simulated_rsrp_dbm": min_simulated_rsrp_dbm,
        },
    }


def _make_pred_df(
    rows: list[dict[str, Any]],
) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col, default in [
        ("cell_id", 101),
        ("local_x", 0.0),
        ("local_y", 0.0),
        ("grid_row", 100),
        ("grid_col", 100),
        ("block_id", "b50:0:0"),
        ("group_id", "sb200:0:0"),
        ("split", "val"),
        ("miss_reason", ""),
    ]:
        if col not in df.columns:
            df[col] = default
    return df.loc[:, list(PREDICTION_COLUMNS)]


# ---------------------------------------------------------------------------
# 1. CPU-only import isolation test
# ---------------------------------------------------------------------------


def test_metrics_imports_without_gpu_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    """src.experiments.metrics must import cleanly when GPU packages are unavailable."""
    blocked = ("mitsuba", "sionna", "drjit")
    real_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if any(name == pkg or name.startswith(f"{pkg}.") for pkg in blocked):
            raise ImportError(f"Blocked GPU import in CPU test: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    sys.modules.pop("src.experiments.metrics", None)
    mod = importlib.import_module("src.experiments.metrics")
    assert hasattr(mod, "score")
    assert hasattr(mod, "build_predictions_table")
    assert hasattr(mod, "compute_smooth_monotonic_loss")


# ---------------------------------------------------------------------------
# 2. Exact START_HERE.md scoring fixture & support-drop gaming guard
# ---------------------------------------------------------------------------


def test_start_here_example_fixture_exact_values() -> None:
    """Exact START_HERE.md fixture: [-90,-100,-110] vs [-88,-104,missing]."""
    meas = np.array([-90.0, -100.0, -110.0], dtype=np.float64)
    pred = np.array([-88.0, -104.0, np.nan], dtype=np.float64)
    valid = np.array([True, True, False], dtype=bool)

    legacy = compute_legacy_penalized_loss(meas, pred, valid, miss_penalty_db=30.0)
    assert legacy == pytest.approx(12.0, abs=1e-12)

    ref_df = _make_pred_df(
        [
            {
                "row_id": "r0",
                "earfcn": 6250,
                "grid_row": 10,
                "grid_col": 10,
                "group_id": "g0",
                "measured_dbm": -90.0,
                "predicted_dbm": -88.0,
                "valid": True,
                "miss_reason": "",
            },
            {
                "row_id": "r1",
                "earfcn": 6250,
                "grid_row": 11,
                "grid_col": 10,
                "group_id": "g1",
                "measured_dbm": -100.0,
                "predicted_dbm": -104.0,
                "valid": True,
                "miss_reason": "",
            },
            {
                "row_id": "r2",
                "earfcn": 6250,
                "grid_row": 12,
                "grid_col": 10,
                "group_id": "g1",
                "measured_dbm": -110.0,
                "predicted_dbm": np.nan,
                "valid": False,
                "miss_reason": "zero_path_gain",
            },
        ]
    )

    # Candidate drops row r1: unpenalized MAE looks like 2 dB, but matched-support diff is 0 dB!
    cand_df = ref_df.copy()
    cand_df.loc[cand_df["row_id"] == "r1", "predicted_dbm"] = np.nan
    cand_df.loc[cand_df["row_id"] == "r1", "valid"] = False
    cand_df.loc[cand_df["row_id"] == "r1", "miss_reason"] = "zero_path_gain"

    report = score(
        ref_df,
        cand_df,
        ref_df,
        policy={"required_earfcns": [6250], "bootstrap_samples": 200, "bootstrap_seed": 7},
    )
    assert report["status"] == "OK"

    ref_b = report["reference"]["by_earfcn"]["6250"]
    assert ref_b["n_eligible"] == 3
    assert ref_b["n_valid"] == 2
    assert ref_b["valid_pct"] == pytest.approx(200.0 / 3.0, rel=1e-9)
    assert ref_b["mae_db"] == pytest.approx(3.0, abs=1e-12)
    assert ref_b["bias_db"] == pytest.approx(-1.0, abs=1e-12)
    assert ref_b["rmse_db"] == pytest.approx(math.sqrt(10.0), abs=1e-12)
    assert ref_b["legacy_penalized_loss_db"] == pytest.approx(12.0, abs=1e-12)

    # Candidate gaming check: surviving MAE is 2.0 dB, but matched-support diff MUST be 0.0 dB
    cand_b = report["candidate"]["by_earfcn"]["6250"]
    assert cand_b["mae_db"] == pytest.approx(2.0, abs=1e-12)
    assert cand_b["legacy_penalized_loss_db"] == pytest.approx((2.0 + 30.0 + 30.0) / 3.0, abs=1e-12)

    ms_b = report["matched_support"]["by_earfcn"]["6250"]
    assert ms_b["kept_valid"] == 1
    assert ms_b["lost_valid"] == 1
    assert ms_b["gained_valid"] == 0
    assert ms_b["both_missing"] == 1
    assert ms_b["ref_common_mae_db"] == pytest.approx(2.0, abs=1e-12)
    assert ms_b["cand_common_mae_db"] == pytest.approx(2.0, abs=1e-12)
    assert ms_b["paired_mae_diff_db"] == pytest.approx(0.0, abs=1e-12)
    assert ms_b["support_delta_pp"] == pytest.approx(-100.0 / 3.0, abs=1e-9)
    assert cand_b["smooth_monotonic_loss_db"] > ref_b["smooth_monotonic_loss_db"]


# ---------------------------------------------------------------------------
# 3. Unequal carrier counts -> equal 4-carrier weighting
# ---------------------------------------------------------------------------


def test_equal_four_carrier_weighting_with_unequal_counts() -> None:
    """Equal 4-carrier average must NOT be distorted by unequal sample counts."""
    counts = {6250: 4, 1700: 12, 1871: 80, 2850: 8}
    ref_errs = {6250: 2.0, 1700: 4.0, 1871: 10.0, 2850: 6.0}
    cand_errs = {6250: 1.0, 1700: 3.0, 1871: 9.5, 2850: 4.5}

    ref_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    idx = 0
    for ch in REQUIRED_EARFCNS:
        for k in range(counts[ch]):
            meas = -95.0 - 0.1 * k
            gid = f"g:{k % 4}"
            rid = f"row:{idx}"
            idx += 1
            ref_rows.append(
                {
                    "row_id": rid,
                    "earfcn": ch,
                    "cell_id": ch + 1,
                    "grid_row": k,
                    "grid_col": 0,
                    "group_id": gid,
                    "measured_dbm": meas,
                    "predicted_dbm": meas + ref_errs[ch],
                    "valid": True,
                    "miss_reason": "",
                }
            )
            cand_rows.append(
                {
                    "row_id": rid,
                    "earfcn": ch,
                    "cell_id": ch + 1,
                    "grid_row": k,
                    "grid_col": 0,
                    "group_id": gid,
                    "measured_dbm": meas,
                    "predicted_dbm": meas + cand_errs[ch],
                    "valid": True,
                    "miss_reason": "",
                }
            )

    ref_df = _make_pred_df(ref_rows)
    cand_df = _make_pred_df(cand_rows)
    rep = score(ref_df, cand_df, ref_df, policy={"bootstrap_samples": 200, "bootstrap_seed": 42})

    assert rep["status"] == "OK"
    expected_ref_mae = (2.0 + 4.0 + 10.0 + 6.0) / 4.0  # 5.5 dB (row-weighted would be ~8.42 dB)
    expected_cand_mae = (1.0 + 3.0 + 9.5 + 4.5) / 4.0  # 4.5 dB
    expected_diff = expected_cand_mae - expected_ref_mae  # -1.0 dB

    assert rep["reference"]["equal_weighted"]["mae_db"] == pytest.approx(expected_ref_mae, abs=1e-12)
    assert rep["candidate"]["equal_weighted"]["mae_db"] == pytest.approx(expected_cand_mae, abs=1e-12)
    assert rep["matched_support"]["equal_weighted"]["paired_mae_diff_db"] == pytest.approx(
        expected_diff, abs=1e-12
    )
    assert rep["reference"]["equal_weighted"]["legacy_penalized_loss_db"] == pytest.approx(
        expected_ref_mae, abs=1e-12
    )


# ---------------------------------------------------------------------------
# 4. Join integrity failures: duplicate row_id, duplicate manifest keys, channel_number != earfcn
# ---------------------------------------------------------------------------


def test_duplicate_row_id_and_channel_mismatch_raise() -> None:
    """Duplicate row_id or channel_number != earfcn must fail fast with ValueError."""
    base_rows = [
        {
            "row_id": "r0",
            "earfcn": 6250,
            "measured_dbm": -90.0,
            "predicted_dbm": -89.0,
            "valid": True,
        },
        {
            "row_id": "r0",  # duplicate!
            "earfcn": 6250,
            "measured_dbm": -92.0,
            "predicted_dbm": -91.0,
            "valid": True,
        },
    ]
    dup_df = _make_pred_df(base_rows)
    unique_df = dup_df.iloc[[0]].copy()

    with pytest.raises(ValueError, match="duplicate row_id"):
        score(dup_df, unique_df, unique_df, policy={"required_earfcns": [6250]})
    with pytest.raises(ValueError, match="duplicate row_id"):
        score(unique_df, dup_df, unique_df, policy={"required_earfcns": [6250]})
    with pytest.raises(ValueError, match="duplicate row_id"):
        score(unique_df, unique_df, dup_df, policy={"required_earfcns": [6250]})

    # In build_predictions_table: channel_number != earfcn in scanner_df
    cfg = _default_cfg()
    manifest_df = pd.DataFrame(
        [{"earfcn": 6250, "cell_id": 101, "slice_idx": 0, "rs_power_dbm": 15.0}]
    )
    pg_by_earfcn = {6250: np.full((1, 200, 200), 1e-11, dtype=np.float32)}

    bad_scanner_cols = pd.DataFrame(
        [
            {
                "row_id": "s0",
                "cell_id": 101,
                "channel_number": 6250,
                "earfcn": 1700,  # mismatch!
                "local_x": 0.0,
                "local_y": 0.0,
                "rsrp_dbm": -95.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            }
        ]
    )
    with pytest.raises(ValueError, match="channel_number"):
        build_predictions_table(bad_scanner_cols, pg_by_earfcn, manifest_df, cfg)

    # channel_number disagrees with tx_manifest earfcn for known cell_id
    bad_scanner_manifest = bad_scanner_cols.drop(columns=["earfcn"]).copy()
    bad_scanner_manifest["channel_number"] = 1700
    with pytest.raises(ValueError, match="channel_number"):
        build_predictions_table(bad_scanner_manifest, pg_by_earfcn, manifest_df, cfg)

    # Duplicate (earfcn, cell_id) in manifest_df
    dup_manifest = pd.concat([manifest_df, manifest_df], ignore_index=True)
    good_scanner = bad_scanner_cols.drop(columns=["earfcn"]).copy()
    with pytest.raises(ValueError, match="duplicate"):
        build_predictions_table(good_scanner, pg_by_earfcn, dup_manifest, cfg)


# ---------------------------------------------------------------------------
# 5. Edge cases: missing band -> BLOCKED, zero hits, constant vectors, all-invalid rows
# ---------------------------------------------------------------------------


def test_missing_required_band_blocked() -> None:
    """Missing any required carrier sets status=BLOCKED with explicit reason."""
    rows = [
        {
            "row_id": f"r{i}",
            "earfcn": ch,
            "grid_row": i,
            "grid_col": 0,
            "group_id": f"g{i}",
            "measured_dbm": -95.0 - i,
            "predicted_dbm": -94.0 - i,
            "valid": True,
        }
        for i, ch in enumerate([6250, 1700, 1871])  # missing 2850!
    ]
    df = _make_pred_df(rows)
    rep = score(df, df, df)
    assert rep["status"] == "BLOCKED"
    assert any("2850" in r for r in rep["blocked_reasons"])
    assert rep["reference"]["by_earfcn"]["2850"]["n_eligible"] == 0
    assert rep["reference"]["equal_weighted"]["mae_db"] is None


def test_zero_hits_constant_vectors_and_all_invalid_rows() -> None:
    """Zero hits, constant vectors, and all-invalid rows return null metrics with reasons."""
    # Case A: constant vectors on 6250, zero hits on 1700
    rows = [
        {
            "row_id": "c0",
            "earfcn": 6250,
            "grid_row": 0,
            "grid_col": 0,
            "group_id": "g0",
            "measured_dbm": -95.0,
            "predicted_dbm": -90.0,
            "valid": True,
        },
        {
            "row_id": "c1",
            "earfcn": 6250,
            "grid_row": 1,
            "grid_col": 0,
            "group_id": "g1",
            "measured_dbm": -95.0,
            "predicted_dbm": -92.0,
            "valid": True,
        },
        {
            "row_id": "z0",
            "earfcn": 1700,
            "grid_row": 0,
            "grid_col": 1,
            "group_id": "g0",
            "measured_dbm": -100.0,
            "predicted_dbm": np.nan,
            "valid": False,
            "miss_reason": "zero_path_gain",
        },
    ]
    df = _make_pred_df(rows)
    rep = score(df, df, df, policy={"required_earfcns": [6250, 1700], "bootstrap_samples": 100})
    assert rep["status"] == "OK"

    b6250 = rep["reference"]["by_earfcn"]["6250"]
    assert b6250["mae_db"] == pytest.approx(4.0)
    assert b6250["pearson_r"] is None
    assert b6250["pearson_r_reason"] == "constant_measured"

    b1700 = rep["reference"]["by_earfcn"]["1700"]
    assert b1700["n_eligible"] == 1
    assert b1700["n_valid"] == 0
    assert b1700["valid_pct"] == pytest.approx(0.0)
    assert b1700["mae_db"] is None
    assert b1700["mae_reason"] == "zero_valid_predictions"
    assert b1700["pearson_r"] is None
    assert b1700["pearson_r_reason"] == "zero_valid_predictions"
    assert b1700["legacy_penalized_loss_db"] == pytest.approx(30.0)
    assert math.isfinite(b1700["smooth_monotonic_loss_db"])

    # Case B: all-invalid across all 4 carriers
    all_inv = _make_pred_df(
        [
            {
                "row_id": f"inv_{ch}_{k}",
                "earfcn": ch,
                "grid_row": k,
                "grid_col": 0,
                "group_id": f"g{k}",
                "measured_dbm": -95.0 - k,
                "predicted_dbm": np.nan,
                "valid": False,
                "miss_reason": "zero_path_gain",
            }
            for ch in REQUIRED_EARFCNS
            for k in range(2)
        ]
    )
    rep_inv = score(all_inv, all_inv, all_inv, policy={"bootstrap_samples": 100})
    assert rep_inv["status"] == "OK"
    assert rep_inv["reference"]["equal_weighted"]["mae_db"] is None
    assert rep_inv["reference"]["equal_weighted"]["valid_pct"] == pytest.approx(0.0)
    assert rep_inv["reference"]["equal_weighted"]["legacy_penalized_loss_db"] == pytest.approx(30.0)
    assert rep_inv["bootstrap"]["bootstrap_status"] == "insufficient_support"
    assert rep_inv["bootstrap"]["ci"] is None
    # Verify strict JSON serializability (zero NaN/Inf)
    json.dumps(rep_inv, allow_nan=False)


# ---------------------------------------------------------------------------
# 6. Feeder loss applied exactly once & negative/nonfinite path gain rejection
# ---------------------------------------------------------------------------


def test_feeder_loss_applied_once_and_path_gain_validation() -> None:
    """+2 dB feeder loss shifts predicted RSRP by -2 dB; negative/nonfinite/zero/below-min handled."""
    manifest_df = pd.DataFrame(
        [{"earfcn": 6250, "cell_id": 101, "slice_idx": 0, "rs_power_dbm": 15.0}]
    )
    pg_grid = np.zeros((1, 200, 200), dtype=np.float64)
    # Valid hit: pg = 1e-11 -> -110 dB + 15 dBm = -95 dBm
    pg_grid[0, 100, 100] = 1e-11
    # Below min sim RSRP (-135 dBm): pg = 1e-16 -> -160 + 15 = -145 dBm
    pg_grid[0, 100, 101] = 1e-16
    # Zero path gain
    pg_grid[0, 100, 102] = 0.0
    # Negative path gain (corrupt)
    pg_grid[0, 100, 103] = -1e-11
    # Nonfinite path gain (corrupt)
    pg_grid[0, 100, 104] = np.nan

    scanner_df = pd.DataFrame(
        [
            # (local_x, local_y) -> col = floor((x+1000)/10), row = floor((y+1000)/10)
            {
                "row_id": "valid_hit",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 5.0,
                "local_y": 5.0,
                "rsrp_dbm": -95.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "below_min",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 15.0,
                "local_y": 5.0,
                "rsrp_dbm": -120.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "zero_pg",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 25.0,
                "local_y": 5.0,
                "rsrp_dbm": -105.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "neg_pg",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 35.0,
                "local_y": 5.0,
                "rsrp_dbm": -105.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "nan_pg",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 45.0,
                "local_y": 5.0,
                "rsrp_dbm": -105.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "unmatched",
                "cell_id": 99999,
                "channel_number": 6250,
                "local_x": 5.0,
                "local_y": 5.0,
                "rsrp_dbm": -100.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "ineligible_low_meas",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 5.0,
                "local_y": 5.0,
                "rsrp_dbm": -126.0,  # < -125 dBm
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
            {
                "row_id": "ineligible_indoor",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 5.0,
                "local_y": 5.0,
                "rsrp_dbm": -95.0,
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": True,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            },
        ]
    )

    p0 = build_predictions_table(scanner_df, {6250: pg_grid}, manifest_df, _default_cfg(feeder_loss_db=0.0))
    p2 = build_predictions_table(scanner_df, {6250: pg_grid}, manifest_df, _default_cfg(feeder_loss_db=2.0))

    assert tuple(p0.columns) == PREDICTION_COLUMNS
    assert set(p0["row_id"]) == {"valid_hit", "below_min", "zero_pg", "neg_pg", "nan_pg", "unmatched"}

    by_id0 = p0.set_index("row_id")
    by_id2 = p2.set_index("row_id")

    assert bool(by_id0.loc["valid_hit", "valid"]) is True
    assert by_id0.loc["valid_hit", "miss_reason"] == ""
    assert by_id0.loc["valid_hit", "predicted_dbm"] == pytest.approx(-95.0, abs=1e-4)
    # +2 dB feeder loss applied ONCE -> -97.0 dBm
    assert by_id2.loc["valid_hit", "predicted_dbm"] == pytest.approx(-97.0, abs=1e-4)

    assert bool(by_id0.loc["below_min", "valid"]) is False
    assert by_id0.loc["below_min", "miss_reason"] == "below_min_sim_rsrp"
    assert by_id0.loc["below_min", "predicted_dbm"] == pytest.approx(-145.0, abs=1e-3)

    assert bool(by_id0.loc["zero_pg", "valid"]) is False
    assert by_id0.loc["zero_pg", "miss_reason"] == "zero_path_gain"
    assert np.isnan(by_id0.loc["zero_pg", "predicted_dbm"])

    assert bool(by_id0.loc["neg_pg", "valid"]) is False
    assert by_id0.loc["neg_pg", "miss_reason"] == "negative_path_gain"
    assert np.isnan(by_id0.loc["neg_pg", "predicted_dbm"])

    assert bool(by_id0.loc["nan_pg", "valid"]) is False
    assert by_id0.loc["nan_pg", "miss_reason"] == "nonfinite_prediction"
    assert np.isnan(by_id0.loc["nan_pg", "predicted_dbm"])

    assert bool(by_id0.loc["unmatched", "valid"]) is False
    assert by_id0.loc["unmatched", "miss_reason"] == "unmatched_cell"
    assert np.isnan(by_id0.loc["unmatched", "predicted_dbm"])


# ---------------------------------------------------------------------------
# 7. Bootstrap: single-group insufficient_support, fixed seed determinism, duplicate preservation
# ---------------------------------------------------------------------------


def test_bootstrap_single_group_and_duplicate_preservation() -> None:
    """Single group returns insufficient_support; multi-group is deterministic and preserves duplicates."""
    single_df = pd.DataFrame(
        [
            {"earfcn": 6250, "group_id": "only_group", "measured_dbm": -90.0, "ref_predicted_dbm": -85.0, "cand_predicted_dbm": -87.0},
            {"earfcn": 6250, "group_id": "only_group", "measured_dbm": -95.0, "ref_predicted_dbm": -90.0, "cand_predicted_dbm": -92.0},
        ]
    )
    res_single = bootstrap_paired_diff(single_df, required_earfcns=[6250], n_samples=500, seed=42)
    assert res_single["bootstrap_status"] == "insufficient_support"
    assert res_single["ci"] is None
    assert res_single["ci_low_db"] is None
    assert res_single["ci_high_db"] is None

    # Multi-group determinism + exact duplicate-preserving check against brute-force concatenation
    rows = []
    # Cluster g0: 1 row with diff = -10.0 dB
    rows.append({"earfcn": 6250, "group_id": "g0", "abs_err_diff_db": -10.0})
    # Cluster g1: 1 row with diff = 0.0 dB
    rows.append({"earfcn": 6250, "group_id": "g1", "abs_err_diff_db": 0.0})
    # Cluster g2: 10 rows with diff = +10.0 dB
    for _ in range(10):
        rows.append({"earfcn": 6250, "group_id": "g2", "abs_err_diff_db": 10.0})
    multi_df = pd.DataFrame(rows)

    r1 = bootstrap_paired_diff(multi_df, required_earfcns=[6250], n_samples=1000, seed=123)
    r2 = bootstrap_paired_diff(multi_df, required_earfcns=[6250], n_samples=1000, seed=123)
    assert r1["bootstrap_status"] == "OK"
    assert r1 == r2
    assert r1["ci"] == [r1["ci_low_db"], r1["ci_high_db"]]

    # Brute-force reference with exact duplicate cluster concatenation using identical RNG stream
    rng = np.random.default_rng(123)
    groups = ["g0", "g1", "g2"]
    vals_by_g = {
        "g0": np.array([-10.0]),
        "g1": np.array([0.0]),
        "g2": np.full(10, 10.0),
    }
    draws = rng.integers(0, 3, size=(1000, 3))
    brute = np.array([np.mean(np.concatenate([vals_by_g[groups[i]] for i in row])) for row in draws])
    assert r1["mean_db"] == pytest.approx(float(np.mean(brute)), abs=1e-12)
    assert r1["ci_low_db"] == pytest.approx(float(np.percentile(brute, 2.5)), abs=1e-12)
    assert r1["ci_high_db"] == pytest.approx(float(np.percentile(brute, 97.5)), abs=1e-12)


# ---------------------------------------------------------------------------
# 8. DEC-003 Monotonicity under support drop & overflow safety
# ---------------------------------------------------------------------------


def test_smooth_monotonic_loss_never_rewards_support_drop() -> None:
    """DEC-003: pushing a link below -135 dBm or to pg==0 strictly increases loss for all m in [-125, -60]."""
    measured_grid = np.linspace(-125.0, -60.0, 66)
    # Decreasing predictions crossing -135 dBm floor, ending at true miss (pg == 0)
    pred_levels = [-130.0, -134.0, -135.0, -136.0, -140.0, -155.0, -200.0]

    for m in measured_grid:
        losses = []
        for r in pred_levels:
            val = compute_smooth_monotonic_loss(
                np.array([m]),
                np.array([r]),
                np.array([1e-14]),
            )
            assert np.isfinite(val[0])
            losses.append(float(val[0]))

        # Strictly non-decreasing (in fact strictly increasing!) as predicted RSRP drops
        for a, b in zip(losses[:-1], losses[1:]):
            assert b >= a, f"Monotonicity violated at m={m}: {losses}"

        # Dropping to pg == 0 (true miss) must be strictly >= every finite low prediction!
        miss_loss = float(
            compute_smooth_monotonic_loss(
                np.array([m]),
                np.array([np.nan]),
                np.array([0.0]),
            )[0]
        )
        assert miss_loss > losses[-1], f"True miss rewarded at m={m}: miss={miss_loss} <= hit={losses[-1]}"
        assert miss_loss == pytest.approx(max(30.0, abs(-135.0 - m)), abs=1e-12)

    # Overflow safety on extreme positive and negative predictions
    extreme = compute_smooth_monotonic_loss(
        np.array([-90.0, -90.0]),
        np.array([1e4, -1e4]),
        np.array([1.0, 1e-20]),
    )
    assert np.all(np.isfinite(extreme))

    # Negative path gain rejected cleanly
    with pytest.raises(ValueError, match="non-negative"):
        compute_smooth_monotonic_loss(np.array([-90.0]), np.array([-90.0]), np.array([-1e-10]))


# ---------------------------------------------------------------------------
# 9. Strategy 2 buffer_excluded transparent exclusion & group_id bootstrap clustering
# ---------------------------------------------------------------------------


def test_strategy2_buffer_excluded_and_corridor_bootstrap() -> None:
    """buffer_excluded rows are excluded transparently with exact counts; bootstrap uses group_id."""
    cfg = _default_cfg()
    manifest_df = pd.DataFrame(
        [{"earfcn": ch, "cell_id": ch + 1, "slice_idx": 0, "rs_power_dbm": 15.0} for ch in REQUIRED_EARFCNS]
    )
    pg_by_earfcn = {ch: np.full((1, 200, 200), 1e-11, dtype=np.float64) for ch in REQUIRED_EARFCNS}

    rows = []
    idx = 0
    for ch in REQUIRED_EARFCNS:
        for c_idx in range(3):
            rows.append(
                {
                    "row_id": f"val_{idx}",
                    "cell_id": ch + 1,
                    "channel_number": ch,
                    "local_x": 10.0 * c_idx + 5.0,
                    "local_y": 5.0,
                    "rsrp_dbm": -93.0 - c_idx,
                    "in_2km": True,
                    "in_sim_cells": True,
                    "is_indoor_gnss": False,
                    "split": "val",
                    "group_id": f"cor:{c_idx:05d}",
                    "block_50m_id": "b50:0:0",  # all share same 50 m block!
                }
            )
            idx += 1
        # Add 2 buffer_excluded rows per carrier with extreme RSRP to verify invariance
        for b_idx in range(2):
            rows.append(
                {
                    "row_id": f"buf_{idx}",
                    "cell_id": ch + 1,
                    "channel_number": ch,
                    "local_x": 55.0 + 10.0 * b_idx,
                    "local_y": 5.0,
                    "rsrp_dbm": -60.0,
                    "in_2km": True,
                    "in_sim_cells": True,
                    "is_indoor_gnss": False,
                    "split": "buffer_excluded",
                    "group_id": "cor:99999",
                    "block_50m_id": "b50:1:0",
                }
            )
            idx += 1

    scanner_df = pd.DataFrame(rows)
    ref_pred, meta = build_predictions_table(
        scanner_df, pg_by_earfcn, manifest_df, cfg, return_metadata=True
    )
    assert meta["buffer_excluded_counts"]["total"] == 8
    for ch in REQUIRED_EARFCNS:
        assert meta["buffer_excluded_counts"]["by_earfcn"][str(ch)] == 2
    assert not (ref_pred["split"] == "buffer_excluded").any()

    # Also test score() directly excluding buffer_excluded rows passed in tables!
    buf_pred_rows = _make_pred_df(
        [
            {
                "row_id": f"buf_extra_{ch}",
                "earfcn": ch,
                "cell_id": ch + 1,
                "grid_row": 50,
                "grid_col": 50,
                "block_id": "b50:1:0",
                "group_id": "cor:99999",
                "split": "buffer_excluded",
                "measured_dbm": -60.0,
                "predicted_dbm": -120.0,  # huge 60 dB error that must be ignored!
                "valid": True,
            }
            for ch in REQUIRED_EARFCNS
        ]
    )
    ref_with_buf = pd.concat([ref_pred, buf_pred_rows], ignore_index=True)
    cand_with_buf = ref_with_buf.copy()
    cand_with_buf.loc[cand_with_buf["split"] == "val", "predicted_dbm"] += 1.0

    rep_clean = score(
        ref_pred,
        cand_with_buf.loc[cand_with_buf["split"] == "val"].copy(),
        ref_pred,
        policy={"bootstrap_samples": 300, "bootstrap_seed": 42},
    )
    rep_with_buf = score(
        ref_with_buf,
        cand_with_buf,
        ref_with_buf,
        policy={"bootstrap_samples": 300, "bootstrap_seed": 42},
    )

    assert rep_with_buf["buffer_excluded_counts"]["total"] == 4
    assert rep_with_buf["reference"]["equal_weighted"]["mae_db"] == pytest.approx(
        rep_clean["reference"]["equal_weighted"]["mae_db"], abs=1e-12
    )
    # All val rows share ONE block_id ("b50:0:0") but THREE corridor group_ids ("cor:00000..00002"):
    # bootstrap MUST cluster by group_id (3 clusters -> OK, NOT single block -> insufficient_support)!
    assert rep_with_buf["bootstrap"]["bootstrap_status"] == "OK"
    assert rep_with_buf["bootstrap"]["n_clusters"] == 3


# ---------------------------------------------------------------------------
# 10. 10 m link-tile aggregation (min_samples=1, 3, 20) + raw-row diagnostics + DEC-004 guard
# ---------------------------------------------------------------------------


def test_link_tile_aggregation_and_min_samples_diagnostics() -> None:
    """Verify median/mean_dbm/mean_mw tile aggregation, n_obs, min_samples=1,3,20, and raw-row companion."""
    rows = []
    idx = 0
    for ch in REQUIRED_EARFCNS:
        # Tile A: 1 observation
        rows.append(
            {
                "row_id": f"r{idx}",
                "earfcn": ch,
                "cell_id": ch + 1,
                "grid_row": 10,
                "grid_col": 10,
                "group_id": "g0",
                "block_id": "b50:0:0",
                "split": "val",
                "measured_dbm": -90.0,
                "predicted_dbm": -92.0,
                "valid": True,
            }
        )
        idx += 1
        # Tile B: 5 observations (median = -100.0)
        for m in [-102.0, -101.0, -100.0, -99.0, -98.0]:
            rows.append(
                {
                    "row_id": f"r{idx}",
                    "earfcn": ch,
                    "cell_id": ch + 1,
                    "grid_row": 20,
                    "grid_col": 20,
                    "group_id": "g1",
                    "block_id": "b50:1:1",
                    "split": "val",
                    "measured_dbm": m,
                    "predicted_dbm": -100.0,
                    "valid": True,
                }
            )
            idx += 1
        # Tile C: 25 observations (24 at -80.0 and 1 extreme outlier at -120.0 -> median = -80.0!)
        for k in range(25):
            rows.append(
                {
                    "row_id": f"r{idx}",
                    "earfcn": ch,
                    "cell_id": ch + 1,
                    "grid_row": 30,
                    "grid_col": 30,
                    "group_id": "g2",
                    "block_id": "b50:2:2",
                    "split": "val",
                    "measured_dbm": -120.0 if k == 0 else -80.0,
                    "predicted_dbm": -80.0,
                    "valid": True,
                }
            )
            idx += 1

    df = _make_pred_df(rows)
    t_med = aggregate_link_tiles(df, agg="median", min_samples=1)
    t_mean_dbm = aggregate_link_tiles(df, agg="mean_dbm", min_samples=1)
    t_mean_mw = aggregate_link_tiles(df, agg="mean_mw", min_samples=1)

    assert len(t_med) == 12  # 3 tiles * 4 carriers
    c_tile_med = t_med[(t_med["earfcn"] == 6250) & (t_med["grid_row"] == 30)].iloc[0]
    c_tile_dbm = t_mean_dbm[(t_mean_dbm["earfcn"] == 6250) & (t_mean_dbm["grid_row"] == 30)].iloc[0]
    c_tile_mw = t_mean_mw[(t_mean_mw["earfcn"] == 6250) & (t_mean_mw["grid_row"] == 30)].iloc[0]
    assert int(c_tile_med["n_obs"]) == 25
    assert c_tile_med["measured_dbm"] == pytest.approx(-80.0, abs=1e-12)
    assert c_tile_dbm["measured_dbm"] == pytest.approx((-120.0 + 24.0 * (-80.0)) / 25.0, abs=1e-12)
    expected_mw = 10.0 * math.log10((10.0 ** (-12.0) + 24.0 * 10.0 ** (-8.0)) / 25.0)
    assert c_tile_mw["measured_dbm"] == pytest.approx(expected_mw, abs=1e-9)

    assert len(aggregate_link_tiles(df, agg="median", min_samples=3)) == 8
    assert len(aggregate_link_tiles(df, agg="median", min_samples=20)) == 4

    rep = score(
        df,
        df,
        df,
        policy={"primary_unit": "link_tile", "bootstrap_samples": 100, "bootstrap_seed": 42},
    )
    assert rep["primary_unit"] == "link_tile"
    assert set(rep["link_tiles"].keys()) == {"1", "3", "20"}
    assert rep["link_tiles"]["1"]["reference"]["by_earfcn"]["6250"]["n_eligible"] == 3
    assert rep["link_tiles"]["3"]["reference"]["by_earfcn"]["6250"]["n_eligible"] == 2
    assert rep["link_tiles"]["20"]["reference"]["by_earfcn"]["6250"]["n_eligible"] == 1
    assert rep["raw_row"]["reference"]["by_earfcn"]["6250"]["n_eligible"] == 31
    # On link_tiles min_samples=1: 3 tiles with errors |2|, |0|, |0| -> MAE = 2/3 dB
    assert rep["reference"]["equal_weighted"]["mae_db"] == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_dec004_noise_calibrated_support_guard_and_artifacts(tmp_path: Path) -> None:
    """DEC-004 support guard uses max(0.5, 200/N, 2*repeat_std) and artifacts write atomically."""
    # Sparse carrier N=140 -> 200/140 = 1.42857 pp
    rows = [
        {
            "row_id": f"r{i}",
            "earfcn": 2850,
            "cell_id": 2851,
            "grid_row": i,
            "grid_col": 0,
            "group_id": f"g{i % 10}",
            "measured_dbm": -95.0,
            "predicted_dbm": -94.0,
            "valid": True,
        }
        for i in range(140)
    ]
    ref_df = _make_pred_df(rows)

    # Lose 1 tile (0.714 pp > 0.5 pp, but <= 1.4286 pp) -> MUST PASS
    cand_1lost = ref_df.copy()
    cand_1lost.loc[0, "valid"] = False
    cand_1lost.loc[0, "predicted_dbm"] = np.nan
    cand_1lost.loc[0, "miss_reason"] = "zero_path_gain"
    rep_1 = score(ref_df, cand_1lost, ref_df, policy={"required_earfcns": [2850], "bootstrap_samples": 100})
    assert rep_1["support_guard"]["passed"] is True
    assert rep_1["matched_support"]["by_earfcn"]["2850"]["support_guard_limit_pp"] == pytest.approx(
        200.0 / 140.0, abs=1e-9
    )

    # Lose 3 tiles (2.143 pp > 1.4286 pp) -> FAILS at std=0, PASSES at repeat_std=1.2 (2*1.2=2.4 pp)
    cand_3lost = ref_df.copy()
    cand_3lost.loc[[0, 1, 2], "valid"] = False
    cand_3lost.loc[[0, 1, 2], "predicted_dbm"] = np.nan
    cand_3lost.loc[[0, 1, 2], "miss_reason"] = "zero_path_gain"

    rep_3_fail = score(ref_df, cand_3lost, ref_df, policy={"required_earfcns": [2850], "bootstrap_samples": 100})
    assert rep_3_fail["support_guard"]["passed"] is False

    rep_3_pass = score(
        ref_df,
        cand_3lost,
        ref_df,
        policy={
            "required_earfcns": [2850],
            "bootstrap_samples": 100,
            "repeat_seed_support_std_pp": {2850: 1.2},
        },
    )
    assert rep_3_pass["support_guard"]["passed"] is True
    assert rep_3_pass["matched_support"]["by_earfcn"]["2850"]["support_guard_limit_pp"] == pytest.approx(2.4)

    # Separate Tier-2 / phone summaries & atomic artifact writing
    rep_with_comp = score(
        ref_df,
        cand_1lost,
        ref_df,
        policy={"required_earfcns": [2850], "bootstrap_samples": 100},
        tier2_summary={"mae_db": 9.8, "total_points": 500},
        phone_summary={"mae_db": 11.2, "total_points": 300},
        outdoor_hit_pct=89.5,
    )
    assert rep_with_comp["companion_summaries"]["tier2_scanner"]["mae_db"] == 9.8
    assert rep_with_comp["companion_summaries"]["phone_drive_test"]["mae_db"] == 11.2
    assert rep_with_comp["companion_summaries"]["map_outdoor_hit_pct"] == 89.5

    saved = save_scoring_artifacts(
        tmp_path / "exp",
        metrics_report=rep_with_comp,
        predictions_df=cand_1lost,
    )
    assert Path(saved["paths"]["metrics.json"]).exists()
    assert Path(saved["paths"]["support.csv"]).exists()
    assert Path(saved["paths"]["predictions.parquet"]).exists()

    loaded_metrics = json.loads(Path(saved["paths"]["metrics.json"]).read_text(encoding="utf-8"))
    assert loaded_metrics["status"] == "OK"
    loaded_support = pd.read_csv(saved["paths"]["support.csv"])
    assert list(loaded_support["earfcn"]) == [2850]
    assert int(loaded_support.loc[0, "lost_valid"]) == 1
    loaded_preds = pd.read_parquet(saved["paths"]["predictions.parquet"])
    assert len(loaded_preds) == 140
    # Zero leftover temp files
    assert not list((tmp_path / "exp").glob("*.tmp"))


def test_tier2_or_phone_rows_rejected_from_tier1_scoring() -> None:
    """Tier-2 or phone rows must never contaminate Tier-1 cell_id scoring."""
    df = _make_pred_df(
        [
            {
                "row_id": "p0",
                "earfcn": 6250,
                "measured_dbm": -95.0,
                "predicted_dbm": -94.0,
                "valid": True,
            }
        ]
    )
    df["measurement_source"] = "phone"
    with pytest.raises(ValueError, match="Tier-1"):
        score(df, df, df, policy={"required_earfcns": [6250]})


def test_pearson_r_edge_cases_and_minimal_nonspatial_fixture() -> None:
    """Verify pearson_r reasons for <2 valid, constant pred, both constant, and exact +/-1.0."""
    # Single valid row -> fewer_than_two_valid_rows
    minimal_1 = pd.DataFrame(
        [{"row_id": "a0", "earfcn": 6250, "measured_dbm": -90.0, "predicted_dbm": -88.0, "valid": True}]
    )
    r1 = score(minimal_1, None, minimal_1, policy={"required_earfcns": [6250]})
    assert r1["status"] == "OK"
    assert r1["candidate"] is None
    assert r1["link_tiles"]["status"] == "unavailable"
    assert r1["reference"]["by_earfcn"]["6250"]["pearson_r"] is None
    assert r1["reference"]["by_earfcn"]["6250"]["pearson_r_reason"] == "fewer_than_two_valid_rows"

    # Constant predicted -> constant_predicted
    const_pred = pd.DataFrame(
        [
            {"row_id": "p0", "earfcn": 6250, "measured_dbm": -90.0, "predicted_dbm": -95.0, "valid": True},
            {"row_id": "p1", "earfcn": 6250, "measured_dbm": -100.0, "predicted_dbm": -95.0, "valid": True},
        ]
    )
    rp = score(const_pred, None, const_pred, policy={"required_earfcns": [6250]})
    assert rp["reference"]["by_earfcn"]["6250"]["pearson_r"] is None
    assert rp["reference"]["by_earfcn"]["6250"]["pearson_r_reason"] == "constant_predicted"

    # Both constant -> constant_measured_and_predicted
    both_const = pd.DataFrame(
        [
            {"row_id": "b0", "earfcn": 6250, "measured_dbm": -95.0, "predicted_dbm": -95.0, "valid": True},
            {"row_id": "b1", "earfcn": 6250, "measured_dbm": -95.0, "predicted_dbm": -95.0, "valid": True},
        ]
    )
    rb = score(both_const, None, both_const, policy={"required_earfcns": [6250]})
    assert rb["reference"]["by_earfcn"]["6250"]["pearson_r"] is None
    assert rb["reference"]["by_earfcn"]["6250"]["pearson_r_reason"] == "constant_measured_and_predicted"

    # Perfect positive correlation -> +1.0
    perf = pd.DataFrame(
        [
            {"row_id": "c0", "earfcn": 6250, "measured_dbm": -80.0, "predicted_dbm": -82.0, "valid": True},
            {"row_id": "c1", "earfcn": 6250, "measured_dbm": -90.0, "predicted_dbm": -92.0, "valid": True},
            {"row_id": "c2", "earfcn": 6250, "measured_dbm": -100.0, "predicted_dbm": -102.0, "valid": True},
        ]
    )
    rc = score(perf, None, perf, policy={"required_earfcns": [6250]})
    assert rc["reference"]["by_earfcn"]["6250"]["pearson_r"] == pytest.approx(1.0, abs=1e-12)
    assert rc["reference"]["by_earfcn"]["6250"]["pearson_r_reason"] is None

    # Requesting primary_unit='link_tile' without spatial columns raises ValueError
    with pytest.raises(ValueError, match="spatial tile columns"):
        score(perf, None, perf, policy={"required_earfcns": [6250], "primary_unit": "link_tile"})


def test_missing_candidate_row_ids_and_empty_eligible_table() -> None:
    """Candidate omitting eligible row_ids treats them as misses; empty eligibility returns canonical schema."""
    ref_df = _make_pred_df(
        [
            {"row_id": "m0", "earfcn": 6250, "grid_row": 0, "grid_col": 0, "group_id": "g0", "measured_dbm": -90.0, "predicted_dbm": -88.0, "valid": True},
            {"row_id": "m1", "earfcn": 6250, "grid_row": 1, "grid_col": 0, "group_id": "g1", "measured_dbm": -100.0, "predicted_dbm": -96.0, "valid": True},
        ]
    )
    # Candidate omits m1 entirely
    cand_partial = ref_df.iloc[[0]].copy()
    rep = score(ref_df, cand_partial, ref_df, policy={"required_earfcns": [6250], "bootstrap_samples": 100})
    ms = rep["matched_support"]["by_earfcn"]["6250"]
    assert ms["kept_valid"] == 1
    assert ms["lost_valid"] == 1
    assert rep["candidate"]["by_earfcn"]["6250"]["n_valid"] == 1

    # Empty eligible scanner_df in build_predictions_table
    cfg = _default_cfg()
    manifest_df = pd.DataFrame(
        [{"earfcn": 6250, "cell_id": 101, "slice_idx": 0, "rs_power_dbm": 15.0}]
    )
    scanner_inelig = pd.DataFrame(
        [
            {
                "row_id": "out0",
                "cell_id": 101,
                "channel_number": 6250,
                "local_x": 0.0,
                "local_y": 0.0,
                "rsrp_dbm": -130.0,  # below -125 dBm
                "in_2km": True,
                "in_sim_cells": True,
                "is_indoor_gnss": False,
                "split": "val",
                "group_id": "g0",
                "block_50m_id": "b50:0:0",
            }
        ]
    )
    empty_pred, meta = build_predictions_table(
        scanner_inelig,
        {6250: np.zeros((1, 200, 200), dtype=np.float32)},
        manifest_df,
        cfg,
        return_metadata=True,
    )
    assert len(empty_pred) == 0
    assert tuple(empty_pred.columns) == PREDICTION_COLUMNS
    assert meta["n_eligible_rows"] == 0
    assert meta["excluded_non_buffer_rows"] == 1


def test_active_splits_filter_never_includes_buffer_excluded() -> None:
    """active_splits filters cleanly and always excludes buffer_excluded rows."""
    rows = [
        {"row_id": "f0", "earfcn": 6250, "grid_row": 0, "grid_col": 0, "group_id": "g0", "split": "fit", "measured_dbm": -90.0, "predicted_dbm": -70.0, "valid": True},
        {"row_id": "v0", "earfcn": 6250, "grid_row": 1, "grid_col": 0, "group_id": "g1", "split": "val", "measured_dbm": -90.0, "predicted_dbm": -89.0, "valid": True},
        {"row_id": "v1", "earfcn": 6250, "grid_row": 2, "grid_col": 0, "group_id": "g2", "split": "val", "measured_dbm": -95.0, "predicted_dbm": -94.0, "valid": True},
        {"row_id": "b0", "earfcn": 6250, "grid_row": 3, "grid_col": 0, "group_id": "g3", "split": "buffer_excluded", "measured_dbm": -90.0, "predicted_dbm": -120.0, "valid": True},
    ]
    df = _make_pred_df(rows)
    rep = score(
        df,
        df,
        df,
        policy={
            "required_earfcns": [6250],
            "active_splits": ["val", "buffer_excluded"],  # buffer_excluded MUST still be excluded!
            "bootstrap_samples": 100,
        },
    )
    assert rep["reference"]["by_earfcn"]["6250"]["n_eligible"] == 2
    assert rep["reference"]["by_earfcn"]["6250"]["mae_db"] == pytest.approx(1.0, abs=1e-12)
    assert rep["buffer_excluded_counts"]["total"] == 1



def test_review_prediction_identity_and_missing_split():
    ref = _make_pred_df([dict(row_id="a", earfcn=6250, measured_dbm=-85, predicted_dbm=-84, valid=True)])
    for other in [ref.assign(earfcn=1700), ref.assign(cell_id=1234)]:
        with pytest.raises(ValueError):
            score(ref, other)
    with pytest.raises(ValueError):
        score(ref.drop(columns="split"), policy={"active_splits": ["val"]})


def test_review_support_floor_overrides_stale_valid_flag():
    ref = _make_pred_df([dict(row_id="a", earfcn=6250, measured_dbm=-85, predicted_dbm=-160, valid=True)])
    report = score(ref, ref, policy={"required_earfcns": [6250]})
    for side in ("reference", "candidate"):
        assert report[side]["by_earfcn"]["6250"]["n_valid"] == 0
