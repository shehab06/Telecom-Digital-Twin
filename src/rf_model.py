"""Radio-frequency modeling: EARFCN mapping, orientation, arrays, materials, link budget."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import sionna.rt as rt

SPEED_OF_LIGHT_MPS = 299_792_458.0

# 3GPP TS 36.101 downlink EARFCN ranges relevant to Vienna LTE deployments
LTE_BAND_TABLE: tuple[tuple[str, str, int, int, float, int], ...] = (
    ("B20", "800 MHz", 6150, 6449, 791.0, 6150),
    ("B8", "900 MHz", 3450, 3799, 925.0, 3450),
    ("B3", "1800 MHz", 1200, 1949, 1805.0, 1200),
    ("B1", "2100 MHz", 0, 599, 2110.0, 0),
    ("B7", "2600 MHz", 2750, 3449, 2620.0, 2750),
)


def earfcn_to_band_info(earfcn: int) -> tuple[str, str, float]:
    """Map a 3GPP LTE downlink EARFCN to (band_name, band_label, exact_freq_hz)."""
    if earfcn is None or (isinstance(earfcn, float) and np.isnan(earfcn)):
        raise ValueError("EARFCN cannot be None or NaN.")
    ch = int(earfcn)
    for band_name, band_label, e_min, e_max, f_low_mhz, n_offs in LTE_BAND_TABLE:
        if e_min <= ch <= e_max:
            freq_hz = (f_low_mhz + 0.1 * (ch - n_offs)) * 1e6
            return band_name, band_label, float(freq_hz)
    raise ValueError(f"Unsupported or unknown LTE downlink EARFCN: {earfcn}")


def sector_orientation_rad(
    azimuth_deg: float,
    total_tilt_deg: float,
    roll_deg: float = 0.0,
) -> list[float]:
    """Convert compass azimuth (CW from North) and downtilt (>0 down) to Sionna [yaw, pitch, roll]."""
    yaw_rad = float(np.radians(90.0 - float(azimuth_deg)))
    pitch_rad = float(np.radians(+float(total_tilt_deg)))
    roll_rad = float(np.radians(float(roll_deg)))
    return [yaw_rad, pitch_rad, roll_rad]


def extend_itu_materials(scene: rt.Scene) -> None:
    """Extrapolate ITU-R P.2040 material curves outside [1, 10/100] GHz for sub-1 GHz bands."""
    from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES

    for name, mat in scene.radio_materials.items():
        if getattr(mat, "_extended_itu", False):
            continue
        itu_type = getattr(mat, "itu_type", None) or getattr(mat, "_itu_type", None) or name
        props = ITU_MATERIALS_PROPERTIES.get(itu_type)
        if props is None:
            continue
        ranges = sorted(props.items())

        def cb(f: Any, ranges: list[Any] = ranges) -> tuple[float, float]:
            f_ghz = float(f[0] if hasattr(f, "__len__") else f) / 1e9
            params = ranges[0][1] if f_ghz < ranges[0][0][0] else ranges[-1][1]
            for (lo, hi), p in ranges:
                if lo <= f_ghz <= hi:
                    params = p
                    break
            a, b, c, d = params
            return a * (f_ghz**b), c * (f_ghz**d)

        mat.frequency_update_callback = cb
        mat._extended_itu = True


def _build_planar_array(arr_cfg: dict[str, Any]) -> Any:
    """Construct a Sionna PlanarArray from YAML array configuration."""
    import sionna.rt as rt

    return rt.PlanarArray(
        num_rows=int(arr_cfg["num_rows"]),
        num_cols=int(arr_cfg["num_cols"]),
        vertical_spacing=float(arr_cfg["vertical_spacing"]),
        horizontal_spacing=float(arr_cfg["horizontal_spacing"]),
        pattern=str(arr_cfg["pattern"]),
        polarization=str(arr_cfg["polarization"]),
    )


def apply_scattering_coefficients(scene: rt.Scene, scene_cfg: dict[str, Any]) -> None:
    """Apply configured scattering coefficients to building and terrain radio materials."""
    b_scat = float(scene_cfg.get("building_scattering_coefficient", 0.0))
    g_scat = float(scene_cfg.get("ground_scattering_coefficient", 0.0))
    for name, mat in scene.radio_materials.items():
        lname = name.lower()
        if "building" in lname or "concrete" in lname:
            mat.scattering_coefficient = b_scat
        elif "terrain" in lname or "ground" in lname:
            mat.scattering_coefficient = g_scat


def apply_material_state_for_freq(
    scene: rt.Scene,
    freq_hz: float,
    material_state: dict[str, Any],
) -> None:
    """Bind per-group (εr, σ, S) from a portable material state by exact material ID.

    Must be called *after* ``scene.frequency = freq_hz`` because ITU frequency
    callbacks can overwrite fitted values on every carrier switch.
    """
    earfcn_key: str | None = None
    best_diff = float("inf")
    for ch_str in material_state.get("resolved_by_earfcn", {}):
        try:
            _, _, ch_freq = earfcn_to_band_info(int(ch_str))
            diff = abs(ch_freq - float(freq_hz))
            if diff < best_diff:
                best_diff = diff
                earfcn_key = ch_str
        except Exception:
            continue
    if earfcn_key is None or best_diff > 1e5:
        raise ValueError(f"No resolved material state found for frequency {freq_hz:.1f} Hz.")

    overrides = material_state["resolved_by_earfcn"][earfcn_key]
    for mat_id, props in overrides.items():
        if mat_id not in scene.radio_materials:
            raise KeyError(f"Material ID {mat_id!r} from state not found in scene.radio_materials.")
        mat = scene.radio_materials[mat_id]
        mat.relative_permittivity = float(props["relative_permittivity"])
        mat.conductivity = float(props["conductivity"])
        if "scattering_coefficient" in props:
            mat.scattering_coefficient = float(props["scattering_coefficient"])


def configure_scene_rf(
    scene: rt.Scene,
    freq_hz: float,
    rf_cfg: dict[str, Any],
    scene_cfg: dict[str, Any] | None = None,
    material_state: dict[str, Any] | None = None,
) -> None:
    """Clear transmitters and configure carrier frequency, materials, and TX/RX arrays."""
    if hasattr(scene, "transmitters"):
        for tx_name in list(scene.transmitters.keys()):
            scene.remove(tx_name)

    extend_itu_materials(scene)
    if scene_cfg is not None:
        apply_scattering_coefficients(scene, scene_cfg)
    scene.frequency = float(freq_hz)
    if material_state is not None:
        apply_material_state_for_freq(scene, float(freq_hz), material_state)
    if hasattr(scene, "synthetic_array"):
        scene.synthetic_array = True

    scene.tx_array = _build_planar_array(rf_cfg["tx_array"])
    scene.rx_array = _build_planar_array(rf_cfg["rx_array"])


def path_gain_to_rsrp_dbm(
    path_gain: np.ndarray,
    rs_power_dbm: np.ndarray | float,
    feeder_loss_db: float = 0.0,
    floor_mw: float = 1e-25,
) -> np.ndarray:
    """Convert linear Sionna path_gain and conducted RS power (dBm) to RSRP (dBm)."""
    pg = np.asarray(path_gain, dtype=np.float64)
    p_tx_dbm = np.asarray(rs_power_dbm, dtype=np.float64) - float(feeder_loss_db)
    p_tx_mw = 10.0 ** (p_tx_dbm / 10.0)
    if pg.ndim == 3 and p_tx_mw.ndim == 1:
        p_tx_mw = p_tx_mw[:, None, None]
    p_rx_mw = np.maximum(pg * p_tx_mw, floor_mw)
    return (10.0 * np.log10(p_rx_mw)).astype(np.float32)


def fspl_db(distance_m: float, freq_hz: float) -> float:
    """Analytical Friis free-space path gain in dB (negative value) for isotropic antennas."""
    if distance_m <= 0.0 or freq_hz <= 0.0:
        raise ValueError("distance_m and freq_hz must be positive.")
    wavelength = SPEED_OF_LIGHT_MPS / float(freq_hz)
    return float(20.0 * math.log10(wavelength / (4.0 * math.pi * float(distance_m))))
