"""Fit the existing mentor calibration separately for each distinct training set."""
import argparse
import json

import pandas as pd

from src.experiments import runs, splits
from src.experiments.compare_splits import (
    OUT, PROFILE, area_config, local_splits, summarize, external_config, run_baselines,
)
from src.calibrate import _trace_and_score_stage
from src.experiments.development import run_development
from src.experiments.metrics import build_predictions_table
from src.kpi_engine import load_simulation_cache
from src.simulator import run_simulation

CAL = OUT / "calibrated"


def profile_search(cfg, cal_dir, stage_tag, sector_specs, candidates_by_sec,
                   rt_search, min_meas, min_sim, feeder_loss, batch_size):
    """Use the selected Sionna settings instead of the generic 500k search budget."""
    return _trace_and_score_stage(
        cfg, cal_dir, stage_tag, sector_specs, candidates_by_sec,
        dict(cfg["ray_tracing"]), min_meas, min_sim, feeder_loss, batch_size=12)


def full_trace(cfg, **kwargs):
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
    args = parser.parse_args()
    print("Propagation profile:", PROFILE, flush=True)
    run_baselines(args.simulate)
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
    print("Results:", CAL)


if __name__ == "__main__":
    main()
