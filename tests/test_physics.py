"""Automated physics, orientation, material, and link-budget unit tests."""

from __future__ import annotations

import sys
from pathlib import Path

import mitsuba as mi
import numpy as np
import pytest
import sionna.rt as rt
from sionna.rt.utils.geometry import rotation_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.rf_model import (
    configure_scene_rf,
    earfcn_to_band_info,
    fspl_db,
    path_gain_to_rsrp_dbm,
    sector_orientation_rad,
)
from src.simulator import auto_batch_size_for_grid


def test_earfcn_mapping() -> None:
    """Verify exact 3GPP TS 36.101 band and downlink frequency for all Operator A EARFCNs."""
    assert earfcn_to_band_info(6250) == ("B20", "800 MHz", pytest.approx(801.0e6))
    assert earfcn_to_band_info(1700) == ("B3", "1800 MHz", pytest.approx(1855.0e6))
    assert earfcn_to_band_info(1871) == ("B3", "1800 MHz", pytest.approx(1872.1e6))
    assert earfcn_to_band_info(2850) == ("B7", "2600 MHz", pytest.approx(2630.0e6))

    with pytest.raises(ValueError):
        earfcn_to_band_info(99999)


def _boresight_vec(az_deg: float, tilt_deg: float) -> np.ndarray:
    """Rotate Sionna's local +x boresight vector using sector_orientation_rad."""
    yaw, pitch, roll = sector_orientation_rad(az_deg, tilt_deg)
    rot = rotation_matrix(mi.Point3f(yaw, pitch, roll))
    vec = rot @ mi.Vector3f(1.0, 0.0, 0.0)
    return np.array([float(vec.x[0]), float(vec.y[0]), float(vec.z[0])], dtype=np.float64)


def test_orientation_boresight_vectors() -> None:
    """Verify compass azimuths map to ENU axes and positive downtilt points downward (-z)."""
    np.testing.assert_allclose(_boresight_vec(0.0, 0.0), [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(_boresight_vec(90.0, 0.0), [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(_boresight_vec(180.0, 0.0), [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(_boresight_vec(270.0, 0.0), [-1.0, 0.0, 0.0], atol=1e-6)

    v_east_down = _boresight_vec(90.0, 10.0)
    np.testing.assert_allclose(
        v_east_down,
        [np.cos(np.radians(10.0)), 0.0, -np.sin(np.radians(10.0))],
        atol=1e-6,
    )
    assert v_east_down[2] < 0.0

    v_north_down = _boresight_vec(0.0, 12.0)
    np.testing.assert_allclose(
        v_north_down,
        [0.0, np.cos(np.radians(12.0)), -np.sin(np.radians(12.0))],
        atol=1e-6,
    )
    assert v_north_down[2] < 0.0


def test_free_space_link_budget_and_array_gain(tmp_path: Path) -> None:
    """Verify Sionna free-space path gain matches analytical FSPL + antenna array gain."""
    empty_xml = tmp_path / "empty.xml"
    empty_xml.write_text('<scene version="2.1.0"></scene>', encoding="utf-8")

    freq_hz = 1.855e9
    dist_m = 100.0
    expected_fspl_db = fspl_db(dist_m, freq_hz)

    cfg = load_config()
    rf_iso = {
        "tx_array": {
            "num_rows": 1,
            "num_cols": 1,
            "vertical_spacing": 0.5,
            "horizontal_spacing": 0.5,
            "pattern": "iso",
            "polarization": "V",
        },
        "rx_array": cfg["rf"]["rx_array"],
    }

    scene = rt.load_scene(str(empty_xml))
    solver = rt.RadioMapSolver()

    # 1) 1x1 isotropic antenna -> exact FSPL
    configure_scene_rf(scene, freq_hz, rf_iso)
    scene.add(rt.Transmitter(name="tx_iso", position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0]))
    rm_iso = solver(
        scene=scene,
        center=[dist_m, 0.0, 0.0],
        orientation=[0.0, float(np.pi / 2.0), 0.0],
        size=[4.0, 4.0],
        cell_size=[4.0, 4.0],
        samples_per_tx=500_000,
        max_depth=0,
        los=True,
        specular_reflection=False,
        diffuse_reflection=False,
        refraction=False,
        diffraction=False,
    )
    pg_iso_db = float(10.0 * np.log10(rm_iso.path_gain.numpy()[0, 0, 0]))
    assert pg_iso_db == pytest.approx(expected_fspl_db, abs=0.5)

    # 2) Configured 4x1 tr38901 sector array -> FSPL + 14.02 dBi (8 dBi element + 6.02 dB array)
    configure_scene_rf(scene, freq_hz, cfg["rf"])
    scene.add(rt.Transmitter(name="tx_sec", position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0]))
    rm_sec = solver(
        scene=scene,
        center=[dist_m, 0.0, 0.0],
        orientation=[0.0, float(np.pi / 2.0), 0.0],
        size=[4.0, 4.0],
        cell_size=[4.0, 4.0],
        samples_per_tx=500_000,
        max_depth=0,
        los=True,
        specular_reflection=False,
        diffuse_reflection=False,
        refraction=False,
        diffraction=False,
    )
    pg_sec = rm_sec.path_gain.numpy()[0, 0, 0]
    pg_sec_db = float(10.0 * np.log10(pg_sec))
    assert pg_sec_db == pytest.approx(expected_fspl_db + 14.02, abs=0.5)

    rs_power = 15.4
    rsrp_dbm = float(path_gain_to_rsrp_dbm(np.array([pg_sec]), rs_power)[0])
    assert rsrp_dbm == pytest.approx(rs_power + expected_fspl_db + 14.02, abs=0.5)


def test_itu_material_sub_1ghz() -> None:
    """Verify scene loads and configures cleanly at 801.0 MHz (B20) via ITU extrapolation."""
    cfg = load_config()
    scene = rt.load_scene(str(cfg["paths"]["scene_xml"]), merge_shapes=False)
    configure_scene_rf(scene, 801.0e6, cfg["rf"])
    freq_val = float(scene.frequency[0] if hasattr(scene.frequency, "__len__") else scene.frequency)
    assert freq_val == pytest.approx(801.0e6)


def test_auto_batch_size_ray_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ray-budget batching caps total rays per OptiX launch across grid and sample counts."""
    monkeypatch.delenv("VDT_BATCH_SIZE", raising=False)
    assert auto_batch_size_for_grid((200, 200), samples_per_tx=3_000_000) == 65
    assert auto_batch_size_for_grid((200, 200), samples_per_tx=2_000_000) == 65
    assert auto_batch_size_for_grid((200, 200), samples_per_tx=10_000_000) == 20
    assert auto_batch_size_for_grid((400, 400), samples_per_tx=2_000_000) == 16
    assert auto_batch_size_for_grid((200, 200), samples_per_tx=4_000_000, refraction=True, max_depth=5) == 7
    assert auto_batch_size_for_grid((200, 200), samples_per_tx=2_000_000, refraction=True, max_depth=5) == 14
