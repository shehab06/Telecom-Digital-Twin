"""Prepare cleaned Operator A cells, towers, drive-test logs, and outdoor mask."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import Point

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.area_crop import crop_area_rasters, load_active_rasters
from src.config import ensure_dirs, load_config

REQUIRED_TX_COLS = (
    "height_m",
    "azimuth_deg",
    "electrical_tilt_deg",
    "mechanical_tilt_deg",
    "rs_power_dbm",
    "channel_number",
)
INT_CELL_COLS = ("enb_id", "sector_id", "cell_id", "pci", "channel_number")
FLOAT_CELL_COLS = (
    "height_m",
    "azimuth_deg",
    "electrical_tilt_deg",
    "mechanical_tilt_deg",
    "rs_power_dbm",
)


def sample_raster_local(
    arr: np.ndarray,
    local_x: np.ndarray | pd.Series,
    local_y: np.ndarray | pd.Series,
    sim_half_m: float,
) -> np.ndarray:
    """Sample a 1 m north-up raster at local (East=+x, North=+y) coordinates."""
    lx = np.asarray(local_x, dtype=np.float64)
    ly = np.asarray(local_y, dtype=np.float64)
    col = np.clip(np.floor(lx + sim_half_m).astype(int), 0, arr.shape[1] - 1)
    row = np.clip(np.floor(sim_half_m - ly).astype(int), 0, arr.shape[0] - 1)
    return arr[row, col]


def project_and_filter(
    df: pd.DataFrame,
    transformer: pyproj.Transformer,
    center_x: float,
    center_y: float,
    sim_half_m: float,
    eval_half_m: float,
) -> pd.DataFrame:
    """Project WGS84 coordinates to local meters and filter to the 4 km domain."""
    x, y = transformer.transform(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    local_x = x - center_x
    local_y = y - center_y
    in_4km = (np.abs(local_x) <= sim_half_m) & (np.abs(local_y) <= sim_half_m)

    out = df.loc[in_4km].copy()
    out["local_x"] = local_x[in_4km]
    out["local_y"] = local_y[in_4km]
    out["in_2km"] = (out["local_x"].abs() <= eval_half_m) & (out["local_y"].abs() <= eval_half_m)
    return out


def _attach_terrain_and_building(
    df: pd.DataFrame,
    glm: np.ndarray,
    bkm: np.ndarray,
    center_elev_m: float,
    sim_half_m: float,
    building_min_height_m: float,
) -> pd.DataFrame:
    """Attach terrain_z (relative to study center) and BKM height at each point."""
    out = df.copy()
    glm_elev = sample_raster_local(glm, out["local_x"], out["local_y"], sim_half_m)
    bkm_h = sample_raster_local(bkm, out["local_x"], out["local_y"], sim_half_m)
    out["terrain_z"] = (glm_elev - center_elev_m).astype(np.float64)
    out["bkm_height_m"] = bkm_h.astype(np.float64)
    out["is_indoor_bkm"] = out["bkm_height_m"] > building_min_height_m
    return out


def prepare_cells(
    cfg: dict[str, Any],
    transformer: pyproj.Transformer,
    glm: np.ndarray,
    bkm: np.ndarray,
    center_elev_m: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load, filter, clean, and enrich Operator A cell deployment records."""
    dom = cfg["domain"]
    scene_cfg = cfg["scene"]
    operator = cfg["project"]["operator"]
    allowed_earfcns = set(int(e) for e in cfg["rf"]["earfcns"])

    raw_df = pd.read_excel(cfg["paths"]["raw_cell_info_xlsx"], sheet_name="cell_info_final_lte_A")
    raw_df = raw_df[raw_df["operator"] == operator].copy()
    df = project_and_filter(
        raw_df,
        transformer,
        float(dom["center_x"]),
        float(dom["center_y"]),
        float(dom["sim_half_m"]),
        float(dom["eval_half_m"]),
    )

    df = df.rename(
        columns={
            "electrical tilt": "electrical_tilt_deg",
            "mechanical tilt": "mechanical_tilt_deg",
            "tx rs power (dBm)": "rs_power_dbm",
        }
    )

    dropped_rows: list[dict[str, Any]] = []
    missing_mask = df[list(REQUIRED_TX_COLS)].isna().any(axis=1)
    if missing_mask.any():
        for _, row in df.loc[missing_mask].iterrows():
            missing_cols = [c for c in REQUIRED_TX_COLS if pd.isna(row[c])]
            dropped_rows.append(
                {
                    "enb_id": int(row["enb_id"]),
                    "sector_id": int(row["sector_id"]),
                    "cell_id": int(row["cell_id"]),
                    "channel_number": None if pd.isna(row["channel_number"]) else int(row["channel_number"]),
                    "in_2km": bool(row["in_2km"]),
                    "reason": f"Missing required TX field(s): {', '.join(missing_cols)}",
                }
            )
        df = df.loc[~missing_mask].copy()

    df["channel_number"] = pd.to_numeric(df["channel_number"], errors="raise").astype(np.int64)
    unexpected_mask = ~df["channel_number"].isin(allowed_earfcns)
    if unexpected_mask.any():
        unexpected_vals = sorted(df.loc[unexpected_mask, "channel_number"].unique().tolist())
        print(f"  [Warn] Dropping {int(unexpected_mask.sum())} cell(s) with unexpected EARFCNs: {unexpected_vals}")
        for _, row in df.loc[unexpected_mask].iterrows():
            dropped_rows.append(
                {
                    "enb_id": int(row["enb_id"]),
                    "sector_id": int(row["sector_id"]),
                    "cell_id": int(row["cell_id"]),
                    "channel_number": int(row["channel_number"]),
                    "in_2km": bool(row["in_2km"]),
                    "reason": "EARFCN not in configured rf.earfcns",
                }
            )
        df = df.loc[~unexpected_mask].copy()

    for col in INT_CELL_COLS:
        df[col] = df[col].astype(np.int64)
    for col in FLOAT_CELL_COLS:
        df[col] = df[col].astype(np.float64)

    df["total_tilt_deg"] = df["electrical_tilt_deg"] + df["mechanical_tilt_deg"]
    df = _attach_terrain_and_building(
        df,
        glm,
        bkm,
        center_elev_m,
        float(dom["sim_half_m"]),
        float(scene_cfg["building_min_height_m"]),
    )
    df["tx_z_m"] = df["terrain_z"] + df["height_m"]
    df["below_bkm_roof"] = df["is_indoor_bkm"] & (df["height_m"] <= df["bkm_height_m"])
    df = df.drop(columns=["is_indoor_bkm"])

    assert not df[list(REQUIRED_TX_COLS)].isna().any().any(), "Unexpected NaNs in required TX columns"
    assert not df.duplicated(["cell_id"]).any(), "Duplicate cell_id entries found"
    assert not df.duplicated(["enb_id", "sector_id", "channel_number"]).any(), (
        "Duplicate (enb_id, sector_id, channel_number) entries found"
    )

    df = df.sort_values(["channel_number", "enb_id", "azimuth_deg"]).reset_index(drop=True)
    df.to_parquet(cfg["paths"]["cells_parquet"], index=False)
    return df, dropped_rows


def _join_sorted_unique(series: pd.Series, fmt: Any = str) -> str:
    vals = sorted(pd.unique(series.dropna()))
    return ", ".join(str(fmt(v)) for v in vals)


def prepare_towers(cfg: dict[str, Any], cells_df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Aggregate cleaned Operator A cells into one GeoPackage feature per eNB tower."""
    dom = cfg["domain"]
    cx = float(dom["center_x"])
    cy = float(dom["center_y"])

    towers = (
        cells_df.groupby("enb_id", as_index=False)
        .agg(
            operator=("operator", "first"),
            longitude=("longitude", "first"),
            latitude=("latitude", "first"),
            local_x=("local_x", "first"),
            local_y=("local_y", "first"),
            in_2km=("in_2km", "first"),
            terrain_z=("terrain_z", "first"),
            bkm_height_m=("bkm_height_m", "first"),
            height_min_m=("height_m", "min"),
            height_max_m=("height_m", "max"),
            height_mean_m=("height_m", "mean"),
            tx_z_max_m=("tx_z_m", "max"),
            n_sectors=("azimuth_deg", "nunique"),
            n_cells=("cell_id", "count"),
            earfcns=("channel_number", lambda s: _join_sorted_unique(s, int)),
            azimuths=("azimuth_deg", lambda s: _join_sorted_unique(s, lambda v: f"{v:g}")),
            electrical_tilt_mean_deg=("electrical_tilt_deg", "mean"),
            rs_power_mean_dbm=("rs_power_dbm", "mean"),
            any_below_bkm_roof=("below_bkm_roof", "any"),
        )
        .sort_values("enb_id")
        .reset_index(drop=True)
    )

    geom = [Point(cx + lx, cy + ly) for lx, ly in zip(towers["local_x"], towers["local_y"])]
    gdf = gpd.GeoDataFrame(towers, geometry=geom, crs=cfg["project"]["crs"])
    out_path = cfg["paths"]["towers_gpkg"]
    if out_path.exists():
        out_path.unlink()
    gdf.to_file(out_path, driver="GPKG")
    return gdf


def _prepare_measurements(
    raw_path: Path,
    out_path: Path,
    cfg: dict[str, Any],
    transformer: pyproj.Transformer,
    glm: np.ndarray,
    bkm: np.ndarray,
    center_elev_m: float,
    valid_cell_ids: set[int],
) -> pd.DataFrame:
    """Filter drive-test measurements to Operator A inside 4 km and add terrain/indoor flags."""
    dom = cfg["domain"]
    scene_cfg = cfg["scene"]
    operator = cfg["project"]["operator"]

    raw_df = pd.read_parquet(raw_path)
    op_df = raw_df[raw_df["operator"] == operator].copy()
    df = project_and_filter(
        op_df,
        transformer,
        float(dom["center_x"]),
        float(dom["center_y"]),
        float(dom["sim_half_m"]),
        float(dom["eval_half_m"]),
    )
    df = _attach_terrain_and_building(
        df,
        glm,
        bkm,
        center_elev_m,
        float(dom["sim_half_m"]),
        float(scene_cfg["building_min_height_m"]),
    )
    df["rx_z_m"] = df["terrain_z"] + float(dom["rx_height_m"])
    df = df.rename(columns={"is_indoor_bkm": "is_indoor_gnss"})
    df["in_sim_cells"] = df["cell_id"].isin(valid_cell_ids)
    df = df.reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    return df


def prepare_scanner(
    cfg: dict[str, Any],
    transformer: pyproj.Transformer,
    glm: np.ndarray,
    bkm: np.ndarray,
    center_elev_m: float,
    valid_cell_ids: set[int],
) -> pd.DataFrame:
    """Prepare Operator A scanner drive-test measurements."""
    return _prepare_measurements(
        cfg["paths"]["raw_scanner_parquet"],
        cfg["paths"]["scanner_parquet"],
        cfg,
        transformer,
        glm,
        bkm,
        center_elev_m,
        valid_cell_ids,
    )


def prepare_phone(
    cfg: dict[str, Any],
    transformer: pyproj.Transformer,
    glm: np.ndarray,
    bkm: np.ndarray,
    center_elev_m: float,
    valid_cell_ids: set[int],
) -> pd.DataFrame:
    """Prepare Operator A smartphone drive-test measurements."""
    return _prepare_measurements(
        cfg["paths"]["raw_phone_parquet"],
        cfg["paths"]["phone_parquet"],
        cfg,
        transformer,
        glm,
        bkm,
        center_elev_m,
        valid_cell_ids,
    )


def build_outdoor_mask(cfg: dict[str, Any], bkm: np.ndarray) -> np.ndarray:
    """Build (200, 200) origin='lower' boolean outdoor mask for the 2 km evaluation grid."""
    dom = cfg["domain"]
    min_h = float(cfg["scene"]["building_min_height_m"])
    sim_half = int(round(float(dom["sim_half_m"])))
    eval_half = int(round(float(dom["eval_half_m"])))
    step = int(round(float(dom["cell_size_m"])))

    i0 = sim_half - eval_half
    i1 = sim_half + eval_half
    bkm_2km_south_up = bkm[i0:i1, i0:i1][::-1, :]

    ny = bkm_2km_south_up.shape[0] // step
    nx = bkm_2km_south_up.shape[1] // step
    is_bldg = (bkm_2km_south_up > min_h).reshape(ny, step, nx, step)
    building_frac = is_bldg.mean(axis=(1, 3))
    outdoor_mask = (building_frac < 0.5).astype(bool)

    np.save(cfg["paths"]["outdoor_mask_npy"], outdoor_mask)
    return outdoor_mask


def run_prepare(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run full Phase 2 Operator A data preparation and write prepare_summary.json."""
    cfg = cfg or load_config(write_processed=True)
    ensure_dirs(cfg)
    paths = cfg["paths"]
    dom = cfg["domain"]
    eval_km = 2.0 * float(dom["eval_half_m"]) / 1000.0
    sim_km = 2.0 * float(dom["sim_half_m"]) / 1000.0

    crop_area_rasters(cfg)
    bkm, glm, raster_meta = load_active_rasters(cfg)
    center_elev_m = float(raster_meta["center_elev_m"])
    transformer = pyproj.Transformer.from_crs("EPSG:4326", cfg["project"]["crs"], always_xy=True)

    print("=" * 75)
    run_label = cfg.get("run_name") or "default"
    print(f"PHASE 2: DATA PREPARATION (Operator {cfg['project']['operator']} | run={run_label} | eval={eval_km:g}km, guard={sim_km:g}km)")
    print("=" * 75)

    cells_df, dropped_rows = prepare_cells(cfg, transformer, glm, bkm, center_elev_m)
    if len(cells_df) == 0:
        raise ValueError(
            f"No valid Operator {cfg['project']['operator']} cells found inside {sim_km:g} km guard domain "
            f"around ({dom['center_x']}, {dom['center_y']}). Choose a larger area or closer center."
        )
    towers_gdf = prepare_towers(cfg, cells_df)
    valid_cell_ids = set(int(c) for c in cells_df["cell_id"].unique())

    scanner_df = prepare_scanner(cfg, transformer, glm, bkm, center_elev_m, valid_cell_ids)
    phone_df = prepare_phone(cfg, transformer, glm, bkm, center_elev_m, valid_cell_ids)
    outdoor_mask = build_outdoor_mask(cfg, bkm)

    scan_2km = scanner_df[scanner_df["in_2km"]]
    phone_2km = phone_df[phone_df["in_2km"]]
    below_roof_cells = cells_df[cells_df["below_bkm_roof"]]

    summary: dict[str, Any] = {
        "run_name": run_label,
        "operator": cfg["project"]["operator"],
        "domain": {
            "center_x": float(dom["center_x"]),
            "center_y": float(dom["center_y"]),
            "eval_km": eval_km,
            "sim_km": sim_km,
            "cell_size_m": float(dom["cell_size_m"]),
        },
        "center_elev_m": center_elev_m,
        "towers": {
            "total_4km": int(len(towers_gdf)),
            "in_2km": int(towers_gdf["in_2km"].sum()),
        },
        "cells": {
            "total_4km": int(len(cells_df)),
            "in_2km": int(cells_df["in_2km"].sum()),
            "unique_sectors_4km": int(cells_df.groupby(["enb_id", "azimuth_deg"]).ngroups),
            "by_earfcn": {str(k): int(v) for k, v in cells_df["channel_number"].value_counts().sort_index().items()},
            "dropped_count": len(dropped_rows),
            "dropped_rows": dropped_rows,
            "below_bkm_roof_count": int(len(below_roof_cells)),
            "below_bkm_roof_enbs": sorted(int(e) for e in below_roof_cells["enb_id"].unique()),
        },
        "scanner": {
            "rows_4km": int(len(scanner_df)),
            "rows_2km": int(len(scan_2km)),
            "matched_cell_id_2km_pct": float(100.0 * scan_2km["in_sim_cells"].mean()) if len(scan_2km) else 0.0,
            "indoor_gnss_2km_pct": float(100.0 * scan_2km["is_indoor_gnss"].mean()) if len(scan_2km) else 0.0,
        },
        "phone": {
            "rows_4km": int(len(phone_df)),
            "rows_2km": int(len(phone_2km)),
            "matched_cell_id_2km_pct": float(100.0 * phone_2km["in_sim_cells"].mean()) if len(phone_2km) else 0.0,
            "indoor_gnss_2km_pct": float(100.0 * phone_2km["is_indoor_gnss"].mean()) if len(phone_2km) else 0.0,
        },
        "outdoor_mask_2km": {
            "shape": list(outdoor_mask.shape),
            "outdoor_cells": int(outdoor_mask.sum()),
            "total_cells": int(outdoor_mask.size),
            "outdoor_pct": float(100.0 * outdoor_mask.mean()),
        },
    }

    summary_path = paths["processed_dir"] / "prepare_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Towers:   {summary['towers']['total_4km']} in {sim_km:g} km ({summary['towers']['in_2km']} in {eval_km:g} km)")
    print(f"Cells:    {summary['cells']['total_4km']} valid across {summary['cells']['unique_sectors_4km']} sectors | EARFCNs: {summary['cells']['by_earfcn']}")
    print(f"Dropped:  {summary['cells']['dropped_count']} cell(s) -> {dropped_rows}")
    print(f"BKM flag: {summary['cells']['below_bkm_roof_count']} cell(s) at/below exact BKM pixel (eNBs {summary['cells']['below_bkm_roof_enbs']})")
    print(f"Scanner:  {summary['scanner']['rows_4km']:,} in {sim_km:g} km | {summary['scanner']['rows_2km']:,} in {eval_km:g} km "
          f"(matched cell_id: {summary['scanner']['matched_cell_id_2km_pct']:.1f}%, indoor GNSS: {summary['scanner']['indoor_gnss_2km_pct']:.1f}%)")
    print(f"Phone:    {summary['phone']['rows_4km']:,} in {sim_km:g} km | {summary['phone']['rows_2km']:,} in {eval_km:g} km "
          f"(matched cell_id: {summary['phone']['matched_cell_id_2km_pct']:.1f}%, indoor GNSS: {summary['phone']['indoor_gnss_2km_pct']:.1f}%)")
    print(f"Mask ({eval_km:g}km): {outdoor_mask.shape}, {summary['outdoor_mask_2km']['outdoor_pct']:.1f}% outdoor cells")
    print(f"Saved summary -> {summary_path}")
    return summary


if __name__ == "__main__":
    run_prepare()
