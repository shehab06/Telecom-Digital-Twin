"""Dynamic windowed GeoTIFF cropping and city-wide Vienna Operator A overview."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyproj
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

NOTABLE_VIENNA_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "westbahnhof", "name": "Westbahnhof (eNB 416 — Default)", "x": 622408.0, "y": 482129.0},
    {"id": "innere_stadt", "name": "Innere Stadt / Stephansplatz", "x": 625600.0, "y": 482900.0},
    {"id": "hauptbahnhof", "name": "Hauptbahnhof / Favoriten", "x": 625350.0, "y": 480250.0},
    {"id": "ottakring", "name": "Ottakring / West Vienna", "x": 619800.0, "y": 482800.0},
)


def inspect_geotiff_meta(path: Path) -> dict[str, Any]:
    """Read GeoTIFF tiepoint, scale, endianness, nodata, and strip offsets without decoding full image."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GeoTIFF not found: {path}")

    with Image.open(path) as im:
        tags = im.tag_v2
        tp = tags.get(33922)
        sc = tags.get(33550)
        offsets = tags.get(273)
        compression = int(tags.get(259, 1))
        rows_per_strip = int(tags.get(278, 1))
        bps = tags.get(258, (32,))
        sample_fmt = tags.get(339, (3,))
        nodata_raw = tags.get(42113)
        w, h = im.size
        endian = "<" if getattr(tags, "_endian", "<") == "<" else ">"

    if tp is None or sc is None or offsets is None:
        raise ValueError(f"Unsupported GeoTIFF layout in {path.name}: missing GeoTIFF tags or StripOffsets.")
    if compression != 1 or rows_per_strip != 1:
        raise ValueError(
            f"Unsupported GeoTIFF compression/strip layout in {path.name}: "
            f"compression={compression}, rows_per_strip={rows_per_strip}"
        )
    if tuple(bps)[0] != 32 or tuple(sample_fmt)[0] != 3:
        raise ValueError(f"Expected 32-bit float GeoTIFF in {path.name}, got bps={bps}, fmt={sample_fmt}.")

    x0, y0 = float(tp[3]), float(tp[4])
    sx, sy = float(sc[0]), float(sc[1])
    nodata = float(nodata_raw) if nodata_raw is not None else None
    return {
        "path": str(path),
        "width": int(w),
        "height": int(h),
        "x0": x0,
        "y0": y0,
        "sx": sx,
        "sy": sy,
        "x_min": x0,
        "x_max": x0 + w * sx,
        "y_min": y0 - h * sy,
        "y_max": y0,
        "endian": endian,
        "nodata": nodata,
        "offsets": [int(o) for o in offsets],
    }


def validate_domain_in_tif_bounds(
    meta: dict[str, Any],
    center_x: float,
    center_y: float,
    sim_half_m: float,
    label: str = "GeoTIFF",
) -> None:
    """Validate that [center_x ± sim_half_m] x [center_y ± sim_half_m] falls inside raster bounds."""
    req_x0, req_x1 = center_x - sim_half_m, center_x + sim_half_m
    req_y0, req_y1 = center_y - sim_half_m, center_y + sim_half_m
    if (
        req_x0 < meta["x_min"]
        or req_x1 > meta["x_max"]
        or req_y0 < meta["y_min"]
        or req_y1 > meta["y_max"]
    ):
        raise ValueError(
            f"Requested guard domain X=[{req_x0:.1f}, {req_x1:.1f}], Y=[{req_y0:.1f}, {req_y1:.1f}] "
            f"exceeds {label} bounds X=[{meta['x_min']:.1f}, {meta['x_max']:.1f}], "
            f"Y=[{meta['y_min']:.1f}, {meta['y_max']:.1f}]."
        )


def crop_geotiff_exact_1m(
    path: Path,
    center_x: float,
    center_y: float,
    sim_half_m: float,
    nodata_fill: str = "zero",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read only the target window from an uncompressed float32 GeoTIFF and resample to exact 1 m north-up."""
    meta = inspect_geotiff_meta(path)
    validate_domain_in_tif_bounds(meta, center_x, center_y, sim_half_m, label=Path(path).name)

    req_x0 = float(center_x) - float(sim_half_m)
    req_x1 = float(center_x) + float(sim_half_m)
    req_y0 = float(center_y) - float(sim_half_m)
    req_y1 = float(center_y) + float(sim_half_m)
    n = int(round(2.0 * float(sim_half_m)))

    x0, y0, sx, sy = meta["x0"], meta["y0"], meta["sx"], meta["sy"]
    w, h = meta["width"], meta["height"]
    offsets = meta["offsets"]

    pad = 2
    c0 = max(0, int(np.floor((req_x0 - x0) / sx)) - pad)
    c1 = min(w, int(np.ceil((req_x1 - x0) / sx)) + pad)
    r0 = max(0, int(np.floor((y0 - req_y1) / sy)) - pad)
    r1 = min(h, int(np.ceil((y0 - req_y0) / sy)) + pad)

    win = np.empty((r1 - r0, c1 - c0), dtype=np.float32)
    dt = np.dtype(meta["endian"] + "f4")
    count = c1 - c0
    with Path(path).open("rb") as f:
        for i, r in enumerate(range(r0, r1)):
            f.seek(offsets[r] + c0 * 4)
            win[i] = np.fromfile(f, dtype=dt, count=count)

    # Clean nodata / non-finite cells before interpolation
    if nodata_fill == "median":
        bad = (~np.isfinite(win)) | (win <= -9000.0)
        if np.any(bad):
            valid_vals = win[~bad]
            fill_val = float(np.median(valid_vals)) if len(valid_vals) else 0.0
            win[bad] = fill_val
    else:
        bad = (~np.isfinite(win)) | (win < 0.0)
        if np.any(bad):
            win[bad] = 0.0

    # Exact integer-aligned 1.0 m raster fast path (bit-exact with legacy BKM crop)
    is_exact_1m = abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9
    dc = req_x0 - x0
    dr = y0 - req_y1
    if is_exact_1m and abs(dc - round(dc)) < 1e-6 and abs(dr - round(dr)) < 1e-6:
        ic0 = int(round(dc)) - c0
        ir0 = int(round(dr)) - r0
        out = np.ascontiguousarray(win[ir0 : ir0 + n, ic0 : ic0 + n], dtype=np.float32)
    else:
        col_coords = ((req_x0 + np.arange(n, dtype=np.float64) + 0.5 - x0) / sx) - 0.5 - c0
        row_coords = ((y0 - (req_y1 - np.arange(n, dtype=np.float64) - 0.5)) / sy) - 0.5 - r0
        map_x = np.broadcast_to(col_coords.astype(np.float32)[None, :], (n, n))
        map_y = np.broadcast_to(row_coords.astype(np.float32)[:, None], (n, n))
        out = cv2.remap(
            win,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)

    return out, meta


def _meta_matches(meta: dict[str, Any], center_x: float, center_y: float, sim_half_m: float) -> bool:
    return (
        abs(float(meta.get("center_x", -1e18)) - center_x) < 0.1
        and abs(float(meta.get("center_y", -1e18)) - center_y) < 0.1
        and abs(float(meta.get("sim_half_m", -1e18)) - sim_half_m) < 0.1
    )


def crop_area_rasters(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Crop BKM + GLM 1 m rasters for cfg['domain'] into cfg['paths']['processed_dir']."""
    paths = cfg["paths"]
    dom = cfg["domain"]
    cx = float(dom["center_x"])
    cy = float(dom["center_y"])
    sim_half = float(dom["sim_half_m"])
    eval_half = float(dom["eval_half_m"])
    n = int(round(2.0 * sim_half))

    proc_dir = Path(paths["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    bkm_out = proc_dir / "bkm_crop.npy"
    glm_out = proc_dir / "glm_crop.npy"
    meta_out = proc_dir / "raster_meta.json"

    if not force and bkm_out.exists() and glm_out.exists() and meta_out.exists():
        with meta_out.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if _meta_matches(existing, cx, cy, sim_half) and existing.get("shape") == [n, n]:
            return existing

    bkm_tif = Path(paths["raw_bkm_tif"])
    glm_tif = Path(paths["raw_glm_tif"])

    if bkm_tif.exists() and glm_tif.exists():
        t0 = time.perf_counter()
        bkm_1m, _ = crop_geotiff_exact_1m(bkm_tif, cx, cy, sim_half, nodata_fill="zero")
        glm_1m, _ = crop_geotiff_exact_1m(glm_tif, cx, cy, sim_half, nodata_fill="median")
        center_elev = float(glm_1m[n // 2, n // 2])
        np.save(bkm_out, bkm_1m)
        np.save(glm_out, glm_1m)
        meta = {
            "source": "geotiff_window",
            "center_x": cx,
            "center_y": cy,
            "sim_half_m": sim_half,
            "eval_half_m": eval_half,
            "center_elev_m": center_elev,
            "shape": [n, n],
            "crop_runtime_s": float(time.perf_counter() - t0),
        }
        with meta_out.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(
            f"Cropped GeoTIFFs -> {n}x{n} in {meta['crop_runtime_s']:.2f}s | "
            f"center=({cx:.1f}, {cy:.1f}) | center_elev={center_elev:.2f} m"
        )
        return meta

    # Fallback: legacy pre-cropped 4km numpy files when GeoTIFFs are absent
    raw_meta_p = Path(paths["raw_raster_meta_json"])
    if raw_meta_p.exists():
        with raw_meta_p.open("r", encoding="utf-8") as f:
            raw_meta = json.load(f)
        if _meta_matches(raw_meta, cx, cy, sim_half):
            return raw_meta

    raise FileNotFoundError(
        f"Full Vienna GeoTIFFs not found ({bkm_tif}, {glm_tif}) and requested area does not match legacy 4 km crop."
    )


def load_active_rasters(cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load the active run's BKM, GLM, and raster metadata (crop first, legacy fallback second)."""
    paths = cfg["paths"]
    proc_dir = Path(paths["processed_dir"])
    bkm_crop = proc_dir / "bkm_crop.npy"
    glm_crop = proc_dir / "glm_crop.npy"
    meta_crop = proc_dir / "raster_meta.json"

    if bkm_crop.exists() and glm_crop.exists() and meta_crop.exists():
        with meta_crop.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        return np.load(bkm_crop), np.load(glm_crop), meta

    with Path(paths["raw_raster_meta_json"]).open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return np.load(paths["raw_bkm_npy"]), np.load(paths["raw_glm_npy"]), meta


def resolve_center_from_enb(cfg: dict[str, Any], enb_id: int) -> tuple[float, float]:
    """Return (center_x, center_y) in project CRS for an Operator A eNB ID."""
    operator = cfg["project"]["operator"]
    df = pd.read_excel(cfg["paths"]["raw_cell_info_xlsx"], sheet_name="cell_info_final_lte_A")
    df = df[(df["operator"] == operator) & (pd.to_numeric(df["enb_id"], errors="coerce") == int(enb_id))]
    if len(df) == 0:
        raise ValueError(f"Operator {operator} eNB {enb_id} not found in cell_info_final_lte.xlsx.")

    lon = float(df["longitude"].mean())
    lat = float(df["latitude"].mean())
    return resolve_center_from_latlon(cfg, lat, lon)


def resolve_center_from_latlon(cfg: dict[str, Any], lat: float, lon: float) -> tuple[float, float]:
    """Project WGS84 (lat, lon) into cfg['project']['crs'] meters."""
    tr = pyproj.Transformer.from_crs("EPSG:4326", cfg["project"]["crs"], always_xy=True)
    x, y = tr.transform(float(lon), float(lat))
    return round(float(x), 1), round(float(y), 1)


def build_vienna_overview(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build city-wide Operator A tower coordinates, scanner density grid, and valid raster bounds."""
    paths = cfg["paths"]
    crs = cfg["project"]["crs"]
    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    tr_inv = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    # GeoTIFF safe intersection bounds
    bkm_tif = Path(paths["raw_bkm_tif"])
    glm_tif = Path(paths["raw_glm_tif"])
    if bkm_tif.exists() and glm_tif.exists():
        bm = inspect_geotiff_meta(bkm_tif)
        gm = inspect_geotiff_meta(glm_tif)
        tif_bounds = {
            "x_min": float(max(bm["x_min"], gm["x_min"])),
            "x_max": float(min(bm["x_max"], gm["x_max"])),
            "y_min": float(max(bm["y_min"], gm["y_min"])),
            "y_max": float(min(bm["y_max"], gm["y_max"])),
        }
    else:
        dom = cfg["domain"]
        tif_bounds = {
            "x_min": float(dom["center_x"]) - float(dom["sim_half_m"]),
            "x_max": float(dom["center_x"]) + float(dom["sim_half_m"]),
            "y_min": float(dom["center_y"]) - float(dom["sim_half_m"]),
            "y_max": float(dom["center_y"]) + float(dom["sim_half_m"]),
        }

    # All Operator A towers
    df_c = pd.read_excel(paths["raw_cell_info_xlsx"], sheet_name="cell_info_final_lte_A")
    df_c = df_c[df_c["operator"] == cfg["project"]["operator"]].copy()
    cx, cy = tr.transform(df_c["longitude"].to_numpy(), df_c["latitude"].to_numpy())
    df_c["x"] = cx
    df_c["y"] = cy

    towers: list[dict[str, Any]] = []
    for enb_id, grp in df_c.groupby("enb_id", sort=True):
        tx = float(grp["x"].mean())
        ty = float(grp["y"].mean())
        tlon = float(grp["longitude"].mean())
        tlat = float(grp["latitude"].mean())
        earfcns = sorted(int(v) for v in grp["channel_number"].dropna().unique())
        towers.append(
            {
                "enb_id": int(enb_id),
                "x": round(tx, 1),
                "y": round(ty, 1),
                "lat": round(tlat, 6),
                "lon": round(tlon, 6),
                "n_cells": int(len(grp)),
                "earfcns": earfcns,
            }
        )

    # Scanner drive-test density binned across Operator A study extent
    df_s = pd.read_parquet(paths["raw_scanner_parquet"], columns=["operator", "longitude", "latitude"])
    df_s = df_s[df_s["operator"] == cfg["project"]["operator"]]
    sx, sy = tr.transform(df_s["longitude"].to_numpy(), df_s["latitude"].to_numpy())

    all_x = np.concatenate([cx, sx])
    all_y = np.concatenate([cy, sy])
    pad_m = 600.0
    gx0 = float(np.floor((all_x.min() - pad_m) / 100.0) * 100.0)
    gx1 = float(np.ceil((all_x.max() + pad_m) / 100.0) * 100.0)
    gy0 = float(np.floor((all_y.min() - pad_m) / 100.0) * 100.0)
    gy1 = float(np.ceil((all_y.max() + pad_m) / 100.0) * 100.0)

    nx, ny = 120, 96
    hist, _, _ = np.histogram2d(
        sy,
        sx,
        bins=[ny, nx],
        range=[[gy0, gy1], [gx0, gx1]],
    )

    presets: list[dict[str, Any]] = []
    for p in NOTABLE_VIENNA_PRESETS:
        plon, plat = tr_inv.transform(p["x"], p["y"])
        presets.append({**p, "lat": round(float(plat), 6), "lon": round(float(plon), 6)})

    dom = cfg["domain"]
    dom_lon, dom_lat = tr_inv.transform(float(dom["center_x"]), float(dom["center_y"]))
    return {
        "crs": crs,
        "tif_bounds": tif_bounds,
        "extent": {"x_min": gx0, "x_max": gx1, "y_min": gy0, "y_max": gy1},
        "scanner_grid": {
            "nx": nx,
            "ny": ny,
            "total_rows": int(len(sx)),
            "counts": hist.astype(np.int32).ravel().tolist(),
        },
        "towers": towers,
        "presets": presets,
        "active_domain": {
            "center_x": float(dom["center_x"]),
            "center_y": float(dom["center_y"]),
            "center_lat": round(float(dom_lat), 6),
            "center_lon": round(float(dom_lon), 6),
            "eval_km": round(2.0 * float(dom["eval_half_m"]) / 1000.0, 3),
            "guard_km": round(2.0 * float(dom["sim_half_m"]) / 1000.0, 3),
            "cell_size_m": float(dom["cell_size_m"]),
        },
    }
