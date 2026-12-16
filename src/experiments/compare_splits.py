"""Compare scanner validation MAE under four partitions of a fixed raw RT baseline."""
import argparse
import json
import yaml

import pandas as pd

from src.area_crop import inspect_geotiff_meta
from src.config import ROOT_DIR, load_config, save_config_snapshot
from src.experiments import splits

PROFILE = ROOT_DIR / "config" / "phase2_fit_earfcn6250_mae8_88.yaml"
OUT = ROOT_DIR / "outputs" / "split_comparison" / PROFILE.stem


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
    from src.experiments.metrics import build_predictions_table
    from src.kpi_engine import load_simulation_cache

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true",
                        help="Build both dedicated raw baselines before scoring")
    run_baselines(parser.parse_args().simulate)
