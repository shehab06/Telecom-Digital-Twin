"""Tests for the dynamic multi-band What-If engine."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.whatif import WhatIfEngine


@pytest.fixture(scope="module")
def engine() -> WhatIfEngine:
    """Shared WhatIfEngine loaded once for all Phase 6 tests."""
    return WhatIfEngine()


def test_noop_scenario_identity(engine: WhatIfEngine) -> None:
    """Empty edits should run instantaneously with zero grid delta."""
    res = engine.evaluate({"name": "noop", "edits": []})
    assert res["execution"]["mode"] == "instant_power_recompute"
    assert res["execution"]["retrace_cells_count"] == 0
    assert res["edit_report"]["modified_cells_count"] == 0

    m = engine.outdoor_mask
    dr = res["_grids"]["delta_rsrp"][m]
    ds = res["_grids"]["delta_sinr"][m]
    assert np.nanmax(np.abs(dr)) < 1e-5
    assert np.nanmax(np.abs(ds)) < 1e-5


def test_instant_power_edit_band_isolation(engine: WhatIfEngine) -> None:
    """Power edit on EARFCN 6250 must increase 6250 RSRP by +2 dB and leave other EARFCNs untouched."""
    t0 = time.perf_counter()
    res = engine.evaluate(
        {
            "name": "b20_boost",
            "edits": [{"scope": "earfcn", "earfcn": 6250, "delta_rs_power_dbm": 2.0}],
        }
    )
    dt = time.perf_counter() - t0
    assert res["execution"]["mode"] == "instant_power_recompute"
    assert res["execution"]["retrace_cells_count"] == 0
    assert dt < 1.0

    d_6250 = res["per_earfcn_deltas"]["6250"]["delta"]["rsrp_median_dbm"]
    assert d_6250 == pytest.approx(2.0, abs=0.05)

    m = engine.outdoor_mask
    for untouched in (1700, 1871, 2850):
        g = res["_grids"]["per_earfcn"][untouched]
        dr = g["delta_rsrp"][m]
        ds = g["delta_sinr"][m]
        assert np.nanmax(np.abs(dr)) == pytest.approx(0.0, abs=1e-6)
        assert np.nanmax(np.abs(ds)) == pytest.approx(0.0, abs=1e-6)


def test_sector_outage_instant(engine: WhatIfEngine) -> None:
    """Disabling eNB 416 must run instantaneously, drop its footprint RSRP, and trigger handover."""
    res = engine.evaluate(
        {
            "name": "enb416_outage",
            "edits": [{"scope": "enb", "enb_id": 416, "enabled": False}],
        }
    )
    assert res["execution"]["mode"] == "instant_power_recompute"
    assert res["execution"]["retrace_cells_count"] == 0

    base_cid = engine.base_kpis["composite"]["serving_cell_id"]
    enb416_cids = set(
        int(c) for c in engine.base_manifest.loc[engine.base_manifest["enb_id"] == 416, "cell_id"]
    )
    footprint = engine.outdoor_mask & np.isin(base_cid, list(enb416_cids))
    assert np.any(footprint)

    wi_cid = res["_grids"]["serving_cell_id"]
    assert not np.any(np.isin(wi_cid[footprint], list(enb416_cids)))

    dr_foot = res["_grids"]["delta_rsrp"][footprint]
    assert np.nanmean(dr_foot) < -0.5


def test_mentor_bounds_enforcement(engine: WhatIfEngine) -> None:
    """Mentor bounds enforcement must clip excessive power, azimuth, tilt, and height edits."""
    from src.whatif import apply_scenario_edits

    mod_df, report = apply_scenario_edits(
        engine.base_manifest,
        {
            "name": "bounds_clip",
            "enforce_mentor_bounds": True,
            "edits": [
                {
                    "scope": "enb",
                    "enb_id": 416,
                    "delta_azimuth_deg": 40.0,
                    "delta_rs_power_dbm": 5.0,
                    "delta_electrical_tilt_deg": 5.0,
                    "delta_height_m": 4.0,
                }
            ],
        },
        engine.cfg["calibration_bounds"],
    )
    sub = mod_df[mod_df["enb_id"] == 416]
    assert np.allclose(sub["delta_azimuth_deg"], 25.0)
    assert np.allclose(sub["delta_rs_power_dbm"], 2.0)
    assert np.allclose(sub["delta_electrical_tilt_deg"], 2.0)
    assert np.allclose(sub["delta_height_m"], 2.0)
    assert len(report["bounds_exceeded_warnings"]) == len(sub)


def test_selective_gpu_retrace_single_sector(engine: WhatIfEngine) -> None:
    """Azimuth edit on one sector must selectively re-trace only that sector's cells quickly."""
    sub_416 = engine.base_manifest[engine.base_manifest["enb_id"] == 416]
    target_az = float(sub_416["azimuth_deg"].iloc[0])
    n_sector_cells = int(
        (np.abs(((sub_416["azimuth_deg"] - target_az + 180.0) % 360.0) - 180.0) <= 1.0).sum()
    )

    t0 = time.perf_counter()
    res = engine.evaluate(
        {
            "name": "enb416_sec1_az",
            "edits": [
                {
                    "scope": "sector",
                    "enb_id": 416,
                    "azimuth_deg": target_az,
                    "delta_azimuth_deg": 10.0,
                }
            ],
        }
    )
    dt = time.perf_counter() - t0
    assert res["execution"]["mode"] == "selective_gpu_retrace"
    assert res["execution"]["retrace_cells_count"] == n_sector_cells
    assert n_sector_cells <= 4
    assert dt < 15.0

    m = engine.outdoor_mask
    assert np.nanmax(np.abs(res["_grids"]["delta_rsrp"][m])) > 0.1
    assert np.nanmax(np.abs(res["_grids"]["delta_sinr"][m])) > 0.1
    assert len(res["neighbor_impact"]) >= 5


def test_whatif_sector_azimuth_and_cell_tilt_rules(engine: WhatIfEngine) -> None:
    """Sector allows azimuth only (rejects tilt); Cell allows tilt only (rejects azimuth)."""
    sub_416 = engine.base_manifest[engine.base_manifest["enb_id"] == 416]
    target_az = float(sub_416["azimuth_deg"].iloc[0])
    target_cid = int(sub_416["cell_id"].iloc[0])

    # Cell scope allows electrical tilt on 1 cell
    res_cell = engine.evaluate(
        {
            "name": "cell_tilt_ok",
            "edits": [{"scope": "cell", "cell_id": target_cid, "delta_electrical_tilt_deg": 2.0}],
        }
    )
    assert res_cell["execution"]["mode"] == "selective_gpu_retrace"
    assert res_cell["execution"]["retrace_cells_count"] == 1

    # Sector scope rejects tilt
    with pytest.raises(ValueError, match="Tilt changes are not allowed"):
        engine.evaluate(
            {
                "name": "sector_tilt_bad",
                "edits": [
                    {
                        "scope": "sector",
                        "enb_id": 416,
                        "azimuth_deg": target_az,
                        "delta_electrical_tilt_deg": 2.0,
                    }
                ],
            }
        )

    # Cell scope rejects azimuth
    with pytest.raises(ValueError, match="Azimuth changes are not allowed"):
        engine.evaluate(
            {
                "name": "cell_az_bad",
                "edits": [{"scope": "cell", "cell_id": target_cid, "delta_azimuth_deg": 5.0}],
            }
        )
