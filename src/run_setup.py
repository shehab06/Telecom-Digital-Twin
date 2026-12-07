"""CLI helper to configure named runs, validate area selections, and snapshot YAML configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.area_crop import (
    inspect_geotiff_meta,
    resolve_center_from_enb,
    resolve_center_from_latlon,
    validate_domain_in_tif_bounds,
)
from src.config import (
    DEFAULT_CONFIG_PATH,
    ROOT_DIR,
    list_saved_runs,
    load_config,
    sanitize_run_name,
    save_config_snapshot,
)


def _auto_run_name(
    center_enb: int | None,
    center_x: float,
    center_y: float,
    eval_half_m: float,
) -> str:
    eval_km = 2.0 * eval_half_m / 1000.0
    km_tag = f"{eval_km:g}".replace(".", "p") + "km"
    if center_enb is not None:
        return sanitize_run_name(f"enb{int(center_enb)}_{km_tag}")
    return sanitize_run_name(f"area_{int(round(center_x))}_{int(round(center_y))}_{km_tag}")


def configure_named_run(
    run_name: str | None = None,
    config_path: str | Path | None = None,
    center_x: float | None = None,
    center_y: float | None = None,
    center_lat: float | None = None,
    center_lon: float | None = None,
    center_enb: int | None = None,
    eval_km: float | None = None,
    guard_km: float | None = None,
    cell_size_m: float | None = None,
    gui_only: bool = False,
) -> dict[str, Any]:
    """Resolve and validate named-run parameters and persist config_snapshot.yaml when applicable."""
    has_area_override = any(
        v is not None
        for v in (center_x, center_y, center_lat, center_lon, center_enb, eval_km, guard_km, cell_size_m)
    )

    clean_run = sanitize_run_name(run_name) if run_name else None

    if gui_only and clean_run and config_path is None and not has_area_override:
        run_dir = ROOT_DIR / "outputs" / "runs" / clean_run
        snap_path = run_dir / "config_snapshot.yaml"
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Named run {clean_run!r} not found at {run_dir}. Run -Simulate first or pick another -RunName."
            )
        cfg = load_config(config_path=snap_path if snap_path.exists() else DEFAULT_CONFIG_PATH, run_name=clean_run)
        return {
            "run_name": clean_run,
            "snapshot_path": str(snap_path if snap_path.exists() else DEFAULT_CONFIG_PATH),
            "cfg": cfg,
        }

    base_cfg_file = Path(config_path).resolve() if config_path else DEFAULT_CONFIG_PATH
    cfg = load_config(config_path=base_cfg_file, run_name=clean_run)
    dom = cfg["domain"]

    if (center_lat is None) != (center_lon is None):
        raise ValueError("Provide both --center-lat and --center-lon together.")
    if (center_x is None) != (center_y is None):
        raise ValueError("Provide both --center-x and --center-y together.")

    if center_enb is not None:
        cx, cy = resolve_center_from_enb(cfg, int(center_enb))
        dom["center_x"] = cx
        dom["center_y"] = cy
    elif center_lat is not None and center_lon is not None:
        cx, cy = resolve_center_from_latlon(cfg, float(center_lat), float(center_lon))
        dom["center_x"] = cx
        dom["center_y"] = cy
    elif center_x is not None and center_y is not None:
        dom["center_x"] = float(center_x)
        dom["center_y"] = float(center_y)

    if eval_km is not None:
        if float(eval_km) <= 0.0:
            raise ValueError("--eval-km must be > 0.")
        dom["eval_half_m"] = float(eval_km) * 500.0
        if guard_km is None:
            dom["sim_half_m"] = float(dom["eval_half_m"]) + 1000.0

    if guard_km is not None:
        if float(guard_km) <= 0.0:
            raise ValueError("--guard-km must be > 0.")
        dom["sim_half_m"] = float(guard_km) * 500.0

    if cell_size_m is not None:
        if float(cell_size_m) <= 0.0:
            raise ValueError("--cell-size-m must be > 0.")
        dom["cell_size_m"] = float(cell_size_m)

    sim_half = float(dom["sim_half_m"])
    eval_half = float(dom["eval_half_m"])
    step_m = float(dom["cell_size_m"])
    if sim_half < eval_half:
        raise ValueError(
            f"Guard box ({2*sim_half/1000:.2f} km) must be >= evaluation box ({2*eval_half/1000:.2f} km)."
        )
    grid_ratio = (2.0 * eval_half) / step_m
    if abs(grid_ratio - round(grid_ratio)) > 1e-6:
        raise ValueError(
            f"Evaluation width {2*eval_half:.1f} m must be cleanly divisible by cell_size_m={step_m:.1f} m."
        )

    # Validate against full GeoTIFF bounds if available
    bkm_tif = cfg["paths"]["raw_bkm_tif"]
    glm_tif = cfg["paths"]["raw_glm_tif"]
    if bkm_tif.exists() and glm_tif.exists():
        validate_domain_in_tif_bounds(inspect_geotiff_meta(bkm_tif), float(dom["center_x"]), float(dom["center_y"]), sim_half, "BKM GeoTIFF")
        validate_domain_in_tif_bounds(inspect_geotiff_meta(glm_tif), float(dom["center_x"]), float(dom["center_y"]), sim_half, "GLM GeoTIFF")

    if clean_run is None and has_area_override:
        clean_run = _auto_run_name(center_enb, float(dom["center_x"]), float(dom["center_y"]), eval_half)

    if clean_run is not None:
        cfg["run_name"] = clean_run
        snap_path = ROOT_DIR / "outputs" / "runs" / clean_run / "config_snapshot.yaml"
        save_config_snapshot(cfg, snap_path)
        cfg = load_config(
            config_path=snap_path,
            run_name=clean_run,
            write_processed=has_area_override,
            write_scene=has_area_override,
        )
        return {
            "run_name": clean_run,
            "snapshot_path": str(snap_path),
            "cfg": cfg,
        }

    return {
        "run_name": "",
        "snapshot_path": str(base_cfg_file),
        "cfg": cfg,
    }


def _print_runs_table() -> None:
    runs = list_saved_runs()
    print("=" * 95)
    print(f"{'RUN NAME':<24} {'CENTER (X, Y)':<20} {'EVAL':>7} {'GUARD':>7} {'BASE':>6} {'CAL':>6} {'T1 MAE (B -> C)':<18}")
    print("-" * 95)
    for r in runs:
        ctr = f"{r['center_x']:.0f}, {r['center_y']:.0f}"
        ev = f"{r['eval_km']:g}km"
        gd = f"{r['sim_km']:g}km"
        b_flag = "yes" if r["has_baseline"] else "no"
        c_flag = "yes" if r["has_calibrated"] else "no"
        b_mae = f"{r['baseline_mae_db']:.2f}" if r["baseline_mae_db"] is not None else "-"
        c_mae = f"{r['calibrated_mae_db']:.2f}" if r["calibrated_mae_db"] is not None else "-"
        print(f"{r['run_name']:<24} {ctr:<20} {ev:>7} {gd:>7} {b_flag:>6} {c_flag:>6} {b_mae + ' -> ' + c_mae:<18}")
    print("=" * 95)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Configure named run and optional custom Vienna study area.")
    p.add_argument("--list-runs", action="store_true", help="Print saved runs and exit.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--center-x", type=float, default=None)
    p.add_argument("--center-y", type=float, default=None)
    p.add_argument("--center-lat", type=float, default=None)
    p.add_argument("--center-lon", type=float, default=None)
    p.add_argument("--center-enb", type=int, default=None)
    p.add_argument("--eval-km", type=float, default=None)
    p.add_argument("--guard-km", type=float, default=None)
    p.add_argument("--cell-size-m", type=float, default=None)
    p.add_argument("--gui-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.list_runs:
        if args.json:
            print(json.dumps(list_saved_runs(), indent=2))
        else:
            _print_runs_table()
        sys.exit(0)

    res = configure_named_run(
        run_name=args.run_name,
        config_path=args.config,
        center_x=args.center_x,
        center_y=args.center_y,
        center_lat=args.center_lat,
        center_lon=args.center_lon,
        center_enb=args.center_enb,
        eval_km=args.eval_km,
        guard_km=args.guard_km,
        cell_size_m=args.cell_size_m,
        gui_only=bool(args.gui_only),
    )
    dom = res["cfg"]["domain"]
    if args.json:
        print(
            json.dumps(
                {
                    "run_name": res["run_name"] or "default",
                    "snapshot_path": res["snapshot_path"],
                    "domain": dom,
                },
                indent=2,
            )
        )
    else:
        print(f"RUN_NAME={res['run_name']}")
        print(f"SNAPSHOT_PATH={res['snapshot_path']}")
        print(
            f"AREA: center=({dom['center_x']:.1f}, {dom['center_y']:.1f}) | "
            f"eval={2*float(dom['eval_half_m'])/1000:.2f} km | "
            f"guard={2*float(dom['sim_half_m'])/1000:.2f} km | "
            f"grid_step={float(dom['cell_size_m']):g} m"
        )
