"""Compare raw and optionally calibrated predictions across four validation strategies."""
import argparse
import json
import yaml

import pandas as pd

from src.area_crop import inspect_geotiff_meta
from src.config import ROOT_DIR, load_config, save_config_snapshot
from src.experiments import reports, runs, splits
from src.experiments.development import run_development
from src.experiments.metrics import build_predictions_table
from src.kpi_engine import load_simulation_cache

PROFILE = ROOT_DIR / "results" / "archive" / "phase2_fit_earfcn6250_mae8_88.yaml"
OUT = ROOT_DIR / "outputs" / "split_comparison" / PROFILE.stem
CAL = OUT / "calibrated"


def area_config(name):
    cfg = load_config(PROFILE, run_name="split_phase2_" + name,
                      write_processed=True, write_scene=True)
    paths = cfg["paths"]
    raw = ROOT_DIR / "data" / "raw"
    for key in ("raw_cell_info_xlsx", "raw_bkm_tif", "raw_glm_tif"):
        if not paths[key].is_file():
            paths[key], = (p for p in raw.rglob(paths[key].name) if p.is_file())
    return cfg


def simulate(cfg):
    from src.prepare_data import run_prepare
    from src.build_scene import run_build_scene
    from src.simulator import run_simulation

    snapshot = save_config_snapshot(cfg)
    run_prepare(cfg)
    run_build_scene(cfg)
    run_simulation(cfg, explicit_config_path=snapshot, experiment_mode=True, batch_size=12)


def select_area(cfg):
    paths = cfg["paths"]
    metas = [inspect_geotiff_meta(paths[k]) for k in ("raw_bkm_tif", "raw_glm_tif")]
    bounds = {k: (max if k.endswith("min") else min)(m[k] for m in metas)
              for k in ("x_min", "x_max", "y_min", "y_max")}
    scanner = pd.read_parquet(paths["raw_scanner_parquet"])
    cells = pd.read_excel(paths["raw_cell_info_xlsx"], sheet_name="cell_info_final_lte_A")
    op = cfg["project"]["operator"]
    region = splits.select_independent_region(
        scanner.loc[scanner.operator == op], cells.loc[cells.operator == op], cfg, bounds)
    if not region.get("selected_region"):
        raise ValueError(f"No independent area: {region}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "region.json").write_text(json.dumps(region, indent=2))
    print(region["selected_region"], flush=True)
    return region


def external_config(region):
    cfg = area_config("b")
    for key in ("center_x", "center_y"):
        cfg["domain"][key] = region["selected_region"][key]
    return cfg


def local_splits(scanner, cfg):
    """Keep the legacy outer holdout sealed; compare inner validation groups."""
    spatial = splits.make_splits(scanner, cfg, inner_block_m=150)
    # Conflicting GPS fixes can put one snapshot on both sides of a boundary.
    # Never release any part of such a snapshot into development.
    labels = spatial.groupby(scanner.measurement_id.to_numpy()).split
    spatial.loc[labels.transform("nunique") > 1, "split"] = "outer_holdout"
    yield "spatial_150m", spatial, None
    for name, mode, buffer in (("road", "mode_2b_week2", 0),
                               ("hybrid_150m_50m", "mode_2a", 50)):
        table, audit = splits.make_road_segment_splits(
            scanner, cfg, spatial_split_df=spatial, buffer_m=buffer, mode=mode)
        if audit["status"] != "OK":
            raise ValueError(audit["blocked_reasons"])
        if buffer and any(audit[key]["fit__val"] < buffer for key in
                          ("pairwise_min_dist_raw_m", "pairwise_min_dist_tile_m")):
            raise ValueError("Hybrid separation violated")
        yield name, table, audit


def summarize(name, pred):
    valid = pred.loc[pred.valid]
    if valid.empty:
        raise ValueError(f"No valid predictions for {name}")
    return dict(strategy=name, eligible=len(pred), scored=len(valid),
                mae_db=(valid.predicted_dbm - valid.measured_dbm).abs().mean())


def score_area(cfg, region=None):
    paths = cfg["paths"]
    snapshot = yaml.safe_load(paths["config_snapshot_yaml"].read_text())
    if snapshot != {k: v for k, v in cfg.items() if k not in ("paths", "run_name")}:
        raise ValueError("Baseline configuration changed; rerun with --simulate")
    gains, manifest = load_simulation_cache(paths["baseline_dir"])
    if set(gains) != set(cfg["rf"]["earfcns"]):
        raise ValueError("Incomplete baseline")
    scanner = pd.read_parquet(paths["scanner_parquet"])
    scanner["row_id"] = splits.assign_stable_row_ids(scanner, cfg["run_name"])
    if region is None:
        partitions = local_splits(scanner, cfg)
    else:
        partitions = [("independent_region", splits.make_region_split_table(scanner, region), None)]

    rows = []
    for name, table, audit in partitions:
        if audit:
            (OUT / f"{name}_audit.json").write_text(json.dumps(audit, indent=2))
        selected = table.loc[table.split.isin(["val", "external_region"]),
                             ["row_id", "split", "group_id"]]
        validation = scanner.merge(selected, on="row_id", validate="one_to_one")
        pred = build_predictions_table(validation, gains, manifest, cfg)
        rows.append(summarize(name, pred))
        print(rows[-1], flush=True)
        pred.to_parquet(OUT / f"{name}_predictions.parquet", index=False)
    return rows


def run_baselines(rebuild):
    a = area_config("a")
    region = select_area(a) if rebuild else json.loads((OUT / "region.json").read_text())
    b = external_config(region)
    if rebuild:
        simulate(a)
        simulate(b)
    results = pd.DataFrame(score_area(a) + score_area(b, region))
    results["delta_vs_spatial_db"] = results.mae_db - results.mae_db.iloc[0]
    results.to_csv(OUT / "mae.csv", index=False)
    print(results.to_string(index=False))
    reports.publish_comparison(PROFILE, results)


def profile_search(cfg, cal_dir, stage_tag, sector_specs, candidates_by_sec,
                   rt_search, min_meas, min_sim, feeder_loss, batch_size):
    """Use the selected Sionna settings instead of the generic 500k search budget."""
    from src.calibrate import _trace_and_score_stage
    return _trace_and_score_stage(
        cfg, cal_dir, stage_tag, sector_specs, candidates_by_sec,
        dict(cfg["ray_tracing"]), min_meas, min_sim, feeder_loss, batch_size=12)


def full_trace(cfg, **kwargs):
    from src.simulator import run_simulation
    return run_simulation(cfg=cfg, explicit_config_path=cfg["paths"]["fit_snapshot"],
                          experiment_mode=True, batch_size=12, **kwargs)


def fit_models():
    cfg = area_config("a")
    paths = cfg["paths"]
    scanner = pd.read_parquet(paths["scanner_parquet"])
    scanner["row_id"] = splits.assign_stable_row_ids(scanner, cfg["run_name"])
    sources = [paths[k] for k in ("config_file", "cells_parquet", "scanner_parquet",
                                  "scene_xml", "meas_surface_ply")]
    sources.extend(sorted(paths["scene_dir"].glob("*.ply")))
    inputs = [runs.sha256_file(path) for path in sources]
    for name, table, _ in local_splits(scanner, cfg):
        fit, val = splits.make_dev_views(table, scanner)
        key = runs.sha256_json(["profile-search-v1", inputs, sorted(fit.row_id.tolist())])
        folder = CAL / key[:16]
        marker = folder / "complete.json"
        if not marker.exists():
            print("Calibrating", name, len(fit), "training rows", flush=True)
            run_development(cfg, fit, splits.compute_split_hash(table),
                            out_dir=folder, stage_tracer=profile_search, full_simulator=full_trace)
            runs.atomic_write_json(marker, {"fit_key": key})
        if json.loads(marker.read_text())["fit_key"] != key:
            raise ValueError("Fit cache mismatch")
        yield name, cfg, val, folder


def compare(name, raw, calibrated):
    """Report both all-valid MAEs and a like-for-like change on common valid rows."""
    before = summarize(name, raw)
    after = summarize(name, calibrated)
    a = raw.set_index("row_id").sort_index()
    b = calibrated.set_index("row_id").sort_index()
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Duplicate validation row IDs")
    for field in ("cell_id", "earfcn", "measured_dbm"):
        pd.testing.assert_series_equal(a[field], b[field], check_exact=True)
    common = a.valid & b.valid
    if not common.any():
        raise ValueError(f"No common valid predictions for {name}")
    raw_error = (a.predicted_dbm - a.measured_dbm).abs()
    cal_error = (b.predicted_dbm - b.measured_dbm).abs()
    return dict(strategy=name, eligible=len(a), raw_valid=before["scored"],
                raw_mae_db=before["mae_db"], calibrated_valid=after["scored"],
                calibrated_mae_db=after["mae_db"], common_valid=int(common.sum()),
                common_raw_mae_db=raw_error[common].mean(),
                common_calibrated_mae_db=cal_error[common].mean(),
                paired_delta_db=(cal_error[common] - raw_error[common]).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true",
                        help="Build both raw baselines first; otherwise rescore existing ones")
    parser.add_argument("--calibrated", action="store_true", help="Fit each training set and compare paired errors")
    args = parser.parse_args()
    print("Propagation profile:", PROFILE, flush=True)
    run_baselines(args.simulate)
    if not args.calibrated:
        return
    results = []
    bands = []
    for name, cfg, val, folder in fit_models():
        gains, manifest = load_simulation_cache(folder / "calibration_work")
        pred = build_predictions_table(val, gains, manifest, cfg)
        raw = pd.read_parquet(OUT / f"{name}_predictions.parquet")
        results.append(dict(compare(name, raw, pred), fit_id=folder.name))
        for ch in cfg["rf"]["earfcns"]:
            band = compare(name, raw.loc[raw.earfcn == ch], pred.loc[pred.earfcn == ch])
            bands.append(dict(band, earfcn=ch, fit_id=folder.name))
        pred.to_parquet(CAL / f"{name}_predictions.parquet", index=False)
        print(results[-1], flush=True)

    # The mentor estimator has only site/cell-specific parameters. There is no
    # global parameter to apply to an entirely unseen transmitter inventory.
    region = json.loads((OUT / "region.json").read_text())
    external = external_config(region)
    a, b = [pd.read_parquet(c["paths"]["cells_parquet"]) for c in (cfg, external)]
    if set(a.cell_id) & set(b.cell_id) or set(a.enb_id) & set(b.enb_id):
        raise ValueError("Expected independent sites and cells")
    raw = pd.read_parquet(OUT / "independent_region_predictions.parquet")
    for ch in [None, *cfg["rf"]["earfcns"]]:
        subset = raw if ch is None else raw.loc[raw.earfcn == ch]
        baseline = summarize("independent_region", subset)
        row = dict(strategy="independent_region", eligible=len(subset),
                   raw_valid=baseline["scored"], raw_mae_db=baseline["mae_db"],
                   fit_id="not applicable: no shared sites or cells")
        if ch is None:
            results.append(row)
        else:
            bands.append(dict(row, earfcn=ch))
    report = pd.DataFrame(results)
    report.to_csv(CAL / "mae.csv", index=False)
    per_band = pd.DataFrame(bands)
    per_band.to_csv(CAL / "mae_by_earfcn.csv", index=False)
    print("All carriers (validation MAE in dB)")
    print(report.to_string(index=False))
    print("EARFCN 6250 (validation, not the 8.88 dB fit diagnostic)")
    print(per_band.loc[per_band.earfcn == 6250].to_string(index=False))
    reports.publish_comparison(PROFILE, report, per_band)
    print("Results:", CAL)


if __name__ == "__main__":
    main()
