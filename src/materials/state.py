"""Portable material state schema, latent transforms, ITU curves, and atomic checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

STATE_SCHEMA_VERSION = 1

# Standard 4-category (oneTwin-style) and proposed 9-category Vienna libraries
FOUR_CATEGORY_LIBRARY: tuple[str, ...] = ("concrete", "brick", "glass", "marble")
NINE_CATEGORY_LIBRARY: tuple[str, ...] = (
    "concrete",
    "brick",
    "glass",
    "marble",
    "wood",
    "metal",
    "plasterboard",
    "chipboard",
    "plywood",
)

# Fallback ITU-R P.2040 coefficients (a, b, c, d) for CPU tests when Sionna is not installed.
# Format: tuple of ((f_min_ghz, f_max_ghz), (a, b, c, d)) matching εr = a*f^b, σ = c*f^d.
_FALLBACK_ITU_COEFFS: dict[str, tuple[tuple[tuple[float, float], tuple[float, float, float, float]], ...]] = {
    "concrete": (((1.0, 100.0), (5.24, 0.0, 0.0462, 0.7822)),),
    "brick": (((1.0, 40.0), (3.91, 0.0, 0.0238, 0.16)),),
    "glass": (((0.1, 100.0), (6.31, 0.0, 0.0036, 1.3394)),),
    "marble": (((1.0, 60.0), (7.074, 0.0, 0.0055, 0.9262)),),
    "wood": (((0.001, 100.0), (1.99, 0.0, 0.0047, 1.0718)),),
    "metal": (((1.0, 100.0), (1.0, 0.0, 1e7, 0.0)),),
    "plasterboard": (((1.0, 100.0), (2.73, 0.0, 0.0085, 0.9395)),),
    "chipboard": (((1.0, 100.0), (2.58, 0.0, 0.0217, 0.78)),),
    "plywood": (((1.0, 40.0), (2.71, 0.0, 0.33, 0.0)),),
    "very_dry_ground": (((1.0, 10.0), (3.0, 0.0, 0.00015, 2.52)),),
}

S_MIN_LIMIT = 0.01
S_MAX_LIMIT = 0.95
U_LIMIT = math.log(4.0)
V_LIMIT = math.log(10.0)


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def atomic_write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> Path:
    """Atomically write JSON with UTF-8 encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    tmp.replace(path)
    return path


def canonical_sha256(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable structure."""
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_itu_material(itu_type: str, freq_hz: float) -> dict[str, Any]:
    """Evaluate (εr, σ) for an ITU material at ``freq_hz`` with sub-1 GHz extrapolation.

    Prefers Sionna RT's installed ``ITU_MATERIALS_PROPERTIES`` table when importable,
    and falls back to the built-in ITU-R P.2040 coefficients for lightweight CPU tests.
    """
    f_ghz = float(freq_hz) / 1e9
    if f_ghz <= 0.0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz}")

    source = "fallback_itu_p2040"
    ranges: list[tuple[tuple[float, float], tuple[float, float, float, float]]] | None = None
    try:
        from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES  # type: ignore

        props = ITU_MATERIALS_PROPERTIES.get(itu_type)
        if props is not None:
            ranges = sorted((tuple(k), tuple(v)) for k, v in props.items())
            source = "sionna_itu"
    except Exception:
        ranges = None

    if ranges is None:
        if itu_type not in _FALLBACK_ITU_COEFFS:
            raise ValueError(f"Unknown ITU material type: {itu_type!r}")
        ranges = list(_FALLBACK_ITU_COEFFS[itu_type])

    extrapolated = False
    params = None
    for (lo, hi), p in ranges:
        if lo <= f_ghz <= hi:
            params = p
            break
    if params is None:
        extrapolated = True
        params = ranges[0][1] if f_ghz < ranges[0][0][0] else ranges[-1][1]

    a, b, c, d = params
    eps_r = float(a) * (f_ghz ** float(b))
    sigma = float(c) * (f_ghz ** float(d))
    return {
        "itu_type": str(itu_type),
        "freq_hz": float(freq_hz),
        "freq_ghz": float(f_ghz),
        "relative_permittivity": float(eps_r),
        "conductivity": float(sigma),
        "extrapolated": bool(extrapolated),
        "source": source,
    }


def validate_material_library(
    categories: tuple[str, ...] | list[str],
    earfcns: list[int],
) -> dict[str, Any]:
    """Validate an ITU material library across all requested LTE EARFCNs."""
    from src.rf_model import earfcn_to_band_info

    report: dict[str, Any] = {
        "categories": list(categories),
        "earfcns": [int(e) for e in earfcns],
        "valid": True,
        "materials": {},
        "errors": [],
    }
    for cat in categories:
        cat_entry: dict[str, Any] = {}
        for ch in earfcns:
            try:
                band_name, band_label, freq_hz = earfcn_to_band_info(int(ch))
                vals = eval_itu_material(str(cat), freq_hz)
                if not (math.isfinite(vals["relative_permittivity"]) and math.isfinite(vals["conductivity"])):
                    raise ValueError("Nonfinite ITU property")
                if vals["relative_permittivity"] < 1.0 or vals["conductivity"] < 0.0:
                    raise ValueError("Unphysical ITU property")
                vals["band_name"] = band_name
                vals["band_label"] = band_label
                cat_entry[str(int(ch))] = vals
            except Exception as exc:
                report["valid"] = False
                report["errors"].append({"category": str(cat), "earfcn": int(ch), "error": str(exc)})
        report["materials"][str(cat)] = cat_entry
    return report


def latent_bounds_for_groups(
    n_groups: int,
    prior_scattering: float,
    *,
    freeze_scattering: bool = False,
    freeze_conductivity: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """Return ordered (lower, upper, frozen_mask) arrays for 3 * n_groups latents (u, v, w per group)."""
    s0 = float(prior_scattering)
    if s0 <= S_MIN_LIMIT or s0 >= S_MAX_LIMIT:
        w_lo, w_hi = 0.0, 0.0
        w_frozen = True
    else:
        w_lo = _logit(S_MIN_LIMIT) - _logit(s0)
        w_hi = _logit(S_MAX_LIMIT) - _logit(s0)
        w_frozen = bool(freeze_scattering)

    lowers: list[float] = []
    uppers: list[float] = []
    frozen: list[bool] = []
    for _ in range(int(n_groups)):
        lowers.extend([-U_LIMIT, 0.0 if freeze_conductivity else -V_LIMIT, 0.0 if w_frozen else w_lo])
        uppers.extend([U_LIMIT, 0.0 if freeze_conductivity else V_LIMIT, 0.0 if w_frozen else w_hi])
        frozen.extend([False, bool(freeze_conductivity), bool(w_frozen)])

    return np.asarray(lowers, dtype=np.float64), np.asarray(uppers, dtype=np.float64), frozen


def decode_latent_to_properties(
    u: float,
    v: float,
    w: float,
    prior_eps_r: float,
    prior_sigma: float,
    prior_scattering: float,
) -> dict[str, float]:
    """Decode dimensionless (u, v, w) corrections into physical (εr, σ, S)."""
    eps0 = max(float(prior_eps_r), 1.0)
    sig0 = float(prior_sigma)
    s0 = float(prior_scattering)

    eps_r = 1.0 + (eps0 - 1.0) * math.exp(float(u))
    sigma = sig0 * math.exp(float(v)) if sig0 > 0.0 else 0.0
    if s0 <= 0.0:
        scat = 0.0
    elif s0 >= 1.0:
        scat = 1.0
    else:
        scat = _sigmoid(_logit(s0) + float(w))
    return {
        "relative_permittivity": float(eps_r),
        "conductivity": float(sigma),
        "scattering_coefficient": float(scat),
    }


def resolve_per_carrier_properties(
    group_ids: list[str],
    earfcns: list[int],
    *,
    prior_material: str = "concrete",
    prior_scattering: float = 0.4,
    latent_vector: np.ndarray | list[float] | None = None,
    categories_by_group: dict[str, str] | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Resolve concrete per-EARFCN, per-group (εr, σ, S) dictionaries.

    Supports either continuous ``latent_vector`` (length 3*len(group_ids)) or
    discrete ``categories_by_group`` (for ``bo_categorical``).
    """
    from src.rf_model import earfcn_to_band_info

    resolved: dict[str, dict[str, dict[str, float]]] = {}
    z = np.asarray(latent_vector, dtype=np.float64).ravel() if latent_vector is not None else None
    if z is not None and len(z) != 3 * len(group_ids):
        raise ValueError(f"Expected latent_vector length {3 * len(group_ids)}, got {len(z)}.")

    for ch in earfcns:
        _, _, freq_hz = earfcn_to_band_info(int(ch))
        base = eval_itu_material(prior_material, freq_hz)
        ch_entry: dict[str, dict[str, float]] = {}
        for gi, gid in enumerate(group_ids):
            mat_id = f"bldg_group_{gid}_mat"
            if categories_by_group is not None:
                cat = categories_by_group.get(gid, prior_material)
                cat_vals = eval_itu_material(cat, freq_hz)
                ch_entry[mat_id] = {
                    "relative_permittivity": float(cat_vals["relative_permittivity"]),
                    "conductivity": float(cat_vals["conductivity"]),
                    "scattering_coefficient": float(prior_scattering),
                    "category": str(cat),
                }
            else:
                u, v, w = (float(z[3 * gi]), float(z[3 * gi + 1]), float(z[3 * gi + 2])) if z is not None else (0.0, 0.0, 0.0)
                props = decode_latent_to_properties(
                    u,
                    v,
                    w,
                    base["relative_permittivity"],
                    base["conductivity"],
                    prior_scattering,
                )
                ch_entry[mat_id] = props
        resolved[str(int(ch))] = ch_entry
    return resolved


def build_material_state(
    *,
    method: str,
    group_ids: list[str],
    earfcns: list[int],
    prior_material: str,
    prior_scattering: float,
    latent_vector: list[float] | np.ndarray | None = None,
    categories_by_group: dict[str, str] | None = None,
    scene_xml_rel: str = "materials/shared/scene/scene.xml",
    split_sha256: str = "",
    tx_source: str = "baseline",
    scene_sha256: str = "",
    tx_sha256: str = "",
    selected_checkpoint: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a portable, hashed ``state.json`` dictionary for inference and resume."""
    z_list = (
        [float(v) for v in np.asarray(latent_vector, dtype=np.float64).ravel()]
        if latent_vector is not None
        else None
    )
    resolved = resolve_per_carrier_properties(
        group_ids=group_ids,
        earfcns=earfcns,
        prior_material=prior_material,
        prior_scattering=prior_scattering,
        latent_vector=z_list,
        categories_by_group=categories_by_group,
    )
    state: dict[str, Any] = {
        "schema_version": STATE_SCHEMA_VERSION,
        "method": str(method),
        "tx_source": str(tx_source),
        "prior_material": str(prior_material),
        "prior_scattering": float(prior_scattering),
        "group_ids": [str(g) for g in group_ids],
        "earfcns": [int(e) for e in earfcns],
        "latent_vector": z_list,
        "categories_by_group": dict(categories_by_group) if categories_by_group is not None else None,
        "resolved_by_earfcn": resolved,
        "scene_xml_rel": str(scene_xml_rel),
        "split_sha256": str(split_sha256),
        "scene_sha256": str(scene_sha256),
        "tx_sha256": str(tx_sha256),
        "selected_checkpoint": selected_checkpoint or {},
    }
    if extra:
        state["extra"] = extra
    state["state_sha256"] = canonical_sha256(
        {k: v for k, v in state.items() if k != "state_sha256"}
    )
    return state


def save_material_state(state: dict[str, Any], path: Path) -> Path:
    """Persist ``state.json`` atomically."""
    return atomic_write_json(path, state)


def load_material_state(path: Path) -> dict[str, Any]:
    """Load and verify ``state.json`` checksum integrity."""
    with Path(path).open("r", encoding="utf-8") as f:
        state = json.load(f)
    if state.get("schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported material state schema version: {state.get('schema_version')}")
    expected = state.get("state_sha256")
    if expected:
        actual = canonical_sha256({k: v for k, v in state.items() if k != "state_sha256"})
        if actual != expected:
            raise ValueError(f"Material state checksum mismatch in {path}: expected {expected}, got {actual}")
    return state
