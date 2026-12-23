"""Calibrate, fit joint or independent full-scene models, then trace and compare them."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import assign_spatial_train_mask, run_calibration
from src.config import load_config, resolve_material_optimization_config
from src.experiments.metrics import build_predictions_table
from src.experiments.phase2 import _filter_eligible_scanner
from src.experiments.splits import compute_split_hash, make_dev_views, make_splits
from src.kpi_engine import load_simulation_cache
from src.materials.joint import fit_joint
from src.materials.prepare import prepare_inputs
from src.materials.report import evaluate_acceptance_gate, select_winning_method, write_comparison_artifacts
from src.materials.state import (
    NINE_CATEGORY_LIBRARY, atomic_write_json, canonical_sha256, file_sha256,
    load_material_state, validate_material_library,
)
from src.save_results import sync_run
from src.simulator import run_simulation
from src.validate import run_validation
from src.workers import run_jobs, worker_count

# The standalone fit CLI also supports L-BFGS-B. Keep it out of this pipeline.
METHODS = ("bo", "adam", "pso", "bo_categorical", "pso_adam")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fit_methods(root: Path, run_name: str) -> list[str]:
    def launch(method: str, parallel: bool) -> str | None:
        folder = root / method
        folder.mkdir(exist_ok=True)
        command = [sys.executable, "-u", "-m", "src.materials", "fit",
                   "--run-name", run_name, "--method", method, "--resume"]
        log = folder / "fit.log"
        print(f"[fit] {method} -> {log}", flush=True)
        with log.open("a") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            if parallel:
                raise subprocess.CalledProcessError(proc.returncode, command)
            print(f"[fit] {method} failed (exit {proc.returncode}). See {log}", flush=True)
            sync_run(root.parent)
            return method
        summary = _read(folder / "summary.json")
        score = summary.get("best_val_j")
        if (summary.get("status", "completed") != "completed" or score is None or not np.isfinite(score)
                or summary.get("stop_reason") in {"missing_gradient", "nonfinite_gradient"}):
            print(f"[fit] {method} returned an invalid fit. See {log}", flush=True)
            sync_run(root.parent)
            return method
        state = load_material_state(folder / "state.json")
        atomic_write_json(folder / "fit_done.json", {"state_sha256": state["state_sha256"]})
        sync_run(root.parent)
        print(f"[fit] {method} complete", flush=True)
        return None

    pending = []
    for method in METHODS:
        done = root / method / "fit_done.json"
        if not done.exists():
            pending.append(method)
        elif _read(done)["state_sha256"] != load_material_state(done.parent / "state.json")["state_sha256"]:
            raise ValueError(f"{method} changed since the completed fit")
    return [m for m in run_jobs(pending, launch) if m]


def _validation_config(cfg: dict, val: pd.DataFrame, work: Path) -> dict:
    """Keep the comparison views separate from the full scanner and phone inputs."""
    paths = cfg["paths"]
    val.drop(columns="earfcn", errors="ignore").to_parquet(work / "val.parquet", index=False)
    phone = pd.read_parquet(paths["phone_parquet"]).dropna(subset=["local_x", "local_y"])

    def blocks(frame):
        return pd.MultiIndex.from_arrays([np.floor(frame.local_x / 150), np.floor(frame.local_y / 150)])

    take = assign_spatial_train_mask(phone.local_x, phone.local_y) & blocks(phone).isin(blocks(val))
    phone.loc[take].to_parquet(work / "phone.parquet", index=False)
    return {**cfg, "paths": {**paths, "scanner_parquet": work / "val.parquet",
                             "phone_parquet": work / "phone.parquet"}}


def _production(cfg, eval_cfg, tx, val, inputs, method, seed, primary):
    paths = cfg["paths"]
    folder = paths["materials_dir"] / method
    state_path = folder / "state.json"
    state = load_material_state(state_path)
    if (state["method"] != method or state["tx_source"] != "calibrated"
            or state["tx_sha256"] != inputs["frozen_tx_sha256"]
            or state["split_sha256"] != inputs["split"]["split_sha256"]
            or state["group_ids"] != inputs["group_ids"]
            or state["scene_sha256"] != inputs["partition"]["scene_sha256"]
            or file_sha256(paths["outputs_dir"] / state["scene_xml_rel"]) != state["scene_sha256"]):
        raise ValueError(f"Wrong scene, split or TX source for {method}")
    out = paths["calibrated_dir"] if method == "control" else folder / "final"
    if not primary:
        out = folder / f"seed_{seed}"
    marker = out / "trace_done.json"
    key = {"state_sha256": state["state_sha256"], "seed": seed}
    if not marker.exists():
        print(f"[production] {method}, seed {seed}", flush=True)
        run_simulation(cfg=cfg, save_dir=out, cells_df_override=tx, material_state_path=state_path,
                       explicit_config_path=paths["config_snapshot_yaml"], rt_overrides={"seed": seed})
        if primary:
            # The full --all GUI dashboard also serves the calibrated plots.
            dashboard = method == "control" and (paths["baseline_dir"] / "tx_manifest.parquet").exists()
            run_validation(eval_cfg, out, generate_plots=dashboard)
    elif _read(marker) != key:
        raise ValueError(f"Stale trace for {method}, seed {seed}")

    gains, manifest = load_simulation_cache(out)
    actual = manifest.set_index("cell_id").sort_index()
    expected = tx.set_index("cell_id").sort_index()
    fields = ["local_x", "local_y", "tx_z_m", "azimuth_deg", "total_tilt_deg", "rs_power_dbm"]
    if (not actual.index.is_unique or not actual.index.equals(expected.index)
            or not np.array_equal(actual.earfcn, expected.channel_number)
            or not np.allclose(actual[fields], expected[fields], rtol=0, atol=1e-7)):
        raise ValueError(f"Production transmitters changed for {method}")
    pred = build_predictions_table(val, gains, manifest, cfg).set_index("row_id")
    if not pred.index.is_unique or len(pred) != len(val) or pred.miss_reason.isin(
        ["unmatched_cell", "negative_path_gain", "nonfinite_prediction"]
    ).any():
        raise ValueError(f"Incomplete or invalid simulation for {method}")
    floor = cfg["validation"]["min_simulated_rsrp_dbm"]
    pred["error"] = pred.predicted_dbm.where(pred.valid, floor) - pred.measured_dbm
    if not marker.exists():
        atomic_write_json(marker, key)
    return pred


def _score(pred, seed):
    # Carrier-balanced MAE on a fixed denominator, including misses at the floor.
    return {"seed": seed, "j_db": float(pred.error.abs().groupby(pred.earfcn).mean().mean()),
            "hit_rate_pct": float(100 * pred.valid.mean())}


def _paired_rows(before, after, method, seed):
    after = after.loc[before.index]
    if not before[["earfcn", "cell_id", "measured_dbm"]].equals(after[["earfcn", "cell_id", "measured_dbm"]]):
        raise ValueError("Validation row identities differ between simulations")
    matched = before.valid & after.valid
    if not matched.any():
        raise ValueError("No valid pairs for material comparison")
    for band in ["All", *sorted(before.earfcn.unique())]:
        mask = before.earfcn.notna() if band == "All" else before.earfcn == band
        for scope, take in (("paired", mask & matched), ("all_with_floor", mask)):
            row = dict(method=method, seed=seed, earfcn=band, scope=scope, eligible=int(mask.sum()),
                       n=int(take.sum()), lost=int((mask & before.valid & ~after.valid).sum()),
                       recovered=int((mask & ~before.valid & after.valid).sum()))
            for label, data in (("before", before), ("after", after)):
                errors = data.loc[take, "error"]
                row[label + "_mae"] = errors.abs().mean()
                row[label + "_rmse"] = np.sqrt((errors ** 2).mean())
            for metric in ("mae", "rmse"):
                row[metric + "_gain"] = row["before_" + metric] - row["after_" + metric]
            yield row


def _freeze_inputs(cfg, fit, split, opt, regions, resume):
    paths = cfg["paths"]
    work = paths["outputs_dir"] / "paired_study"
    work.mkdir(exist_ok=True)
    shared = paths["materials_dir"] / "shared"
    scene = paths["scene_dir"]
    files = [paths[k] for k in ("config_snapshot_yaml", "cells_parquet", "scanner_parquet",
                                "phone_parquet", "outdoor_mask_npy", "scene_xml")]
    files += [scene / "building_index.parquet", *sorted(scene.glob("*.ply"))]
    identity = {"regions": regions, "split": compute_split_hash(split),
                "inputs": canonical_sha256([file_sha256(f) for f in files]), "options": opt}
    marker = work / "campaign.json"
    if resume:
        if _read(marker) != identity:
            raise ValueError("Campaign inputs changed. Start with a fresh --run-name.")
    else:
        if marker.exists() or shared.exists() or paths["calibrated_dir"].exists():
            raise FileExistsError("Use a fresh --run-name or --resume for this campaign")
        atomic_write_json(marker, identity)
    split.to_parquet(work / "split.parquet", index=False)
    sync_run(paths["outputs_dir"])

    cal = paths["calibrated_dir"]
    cal.mkdir(exist_ok=True)
    frozen = cal / "calibrated_cells_4km.parquet"
    tx_marker = work / "calibration.json"
    if not tx_marker.exists():
        # Match the archived calibration protocol. Apply configured loss only at evaluation and fitting.
        fit_cfg = {**cfg, "rf": {**cfg["rf"], "feeder_loss_db": 0.0}}
        report = run_calibration(cfg=fit_cfg, fit_scanner_df=fit, save_dir=work / "fit_tx",
                                 suppress_validation=True)
        shutil.copyfile(work / "fit_tx" / frozen.name, frozen)
        shutil.copyfile(work / "fit_tx" / "calibration_offsets.csv", cal / "calibration_offsets.csv")
        atomic_write_json(tx_marker, {"tx_sha256": file_sha256(frozen), "report": report})
    sync_run(paths["outputs_dir"])
    digest = file_sha256(frozen)
    if _read(tx_marker)["tx_sha256"] != digest:
        raise ValueError("Frozen transmitter table changed")
    print(f"[calibration] Frozen TX SHA-256 {digest}", flush=True)

    prepared = work / "prepared.json"
    if not prepared.exists():
        prepare_inputs(cfg, opt, fit, regions=regions)
        artifacts = [shared / "inputs.json", shared / "groups.parquet", shared / "observations.parquet",
                     shared.parent / "control" / "state.json", *sorted((shared / "scene").glob("*"))]
        atomic_write_json(prepared, {str(f.relative_to(shared.parent)): file_sha256(f) for f in artifacts})
        sync_run(paths["outputs_dir"])
    for name, expected in _read(prepared).items():
        if file_sha256(shared.parent / name) != expected:
            raise ValueError(f"Material input changed: {name}")
    inputs = _read(shared / "inputs.json")
    if inputs["frozen_tx_sha256"] != digest:
        raise ValueError("Material inputs reference a different calibration")
    return pd.read_parquet(frozen), inputs


def run_pipeline(cfg: dict, regions: int | None = None, resume: bool = False,
                 validate_baseline: bool = False, joint: bool = False):
    if not cfg.get("run_name"):
        raise ValueError("Use a named material run")
    paths = cfg["paths"]
    root = paths["materials_dir"]
    work = paths["outputs_dir"] / "paired_study"
    if resume:
        campaign = _read(work / "campaign.json")
        if regions is None:
            regions = campaign["regions"]
        validate_baseline = ((paths["baseline_dir"] / "tx_manifest.parquet").exists()
                             and not (paths["baseline_dir"] / "validation_metrics.json").exists())
    if regions is None:
        regions = 6
    if regions < 1:
        raise ValueError("Choose a positive number of regions")
    opt = resolve_material_optimization_config(cfg)
    opt.update(enabled=True, tx_source="calibrated")
    opt["selection"].update(mode="joint" if joint else "regions", max_groups=regions)
    if joint:
        settings = {"cycles": 2, "generations": 5, "min_delta": 0.05,
                    "samples": [250000, 500000], "depths": [3, 5], **opt.get("joint", {})}
        if (min(settings["cycles"], settings["generations"], opt["pso"]["particles"]) < 1
                or settings["min_delta"] < 0 or not settings["samples"] or not settings["depths"]
                or min(settings["samples"]) < 1 or min(settings["depths"]) < 0):
            raise ValueError("Invalid joint cycles, particles, generations or evaluation profiles")
        opt["joint"] = settings
    if "tx_per_earfcn" not in cfg.get("material_optimization", {}).get("search", {}):
        opt["search"]["tx_per_earfcn"] = 8
    opt["bo_categorical"]["categories"] = list(NINE_CATEGORY_LIBRARY)
    gate = opt["acceptance"]
    seeds = gate["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct production seeds")
    methods = ("joint",) if joint else METHODS
    print(f"[materials] workers={worker_count()}, regions={regions}, methods={methods}, seeds={seeds}")
    scanner = _filter_eligible_scanner(pd.read_parquet(paths["scanner_parquet"]), cfg)
    split = make_splits(scanner, cfg, inner_block_m=150)
    fit, val = make_dev_views(split, scanner)
    if fit.empty or set(val.channel_number) != set(cfg["rf"]["earfcns"]):
        raise ValueError("Need training observations and validation coverage for every carrier")
    tx, inputs = _freeze_inputs(cfg, fit, split, opt, regions, resume)
    eval_cfg = _validation_config(cfg, val, work)
    if validate_baseline:
        run_validation(eval_cfg, paths["baseline_dir"])
        sync_run(paths["outputs_dir"])
    library = validate_material_library(NINE_CATEGORY_LIBRARY, cfg["rf"]["earfcns"])
    atomic_write_json(root / "shared" / "library_validation.json", library)
    if not library["valid"]:
        raise ValueError(library["errors"])

    def trace(method, cells=tx, metadata=inputs):
        predictions = []
        for i, seed in enumerate(seeds):
            predictions.append(_production(cfg, eval_cfg, cells, val, metadata, method, seed, i == 0))
            sync_run(paths["outputs_dir"])
        scores = [_score(pred, seed) for pred, seed in zip(predictions, seeds)]
        atomic_write_json(root / method / "production_scores.json", scores)
        return predictions, scores

    before, reference = trace("control")
    valid = before[0].loc[before[0].valid, "error"]
    if valid.empty:
        raise ValueError("No valid calibrated predictions for the comparison split")
    print(f"[before] Calibrated MAE={valid.abs().mean():.4f} RMSE={np.sqrt((valid**2).mean()):.4f} "
          f"dB, n={len(valid)}", flush=True)
    def gate_scores(control, candidate):
        return evaluate_acceptance_gate(
            control, candidate, min_improvement_db=gate["min_improvement_db"],
            max_hit_rate_drop_pp=gate["max_hit_rate_drop_pp"])

    candidate_tx, metadata = tx, inputs
    matched_before, matched_scores = before, reference
    if joint:
        failed = []
        selected = fit_joint(cfg, inputs, fit)
        digest = file_sha256(selected)
        if digest != inputs["frozen_tx_sha256"]:
            # Compare the same selected TX table with and without fitted materials.
            # Keep the original calibration intact for the end-to-end comparison.
            candidate_tx = pd.read_parquet(selected)
            metadata = {**inputs, "frozen_tx_sha256": digest}
            matched_before, matched_scores = trace("joint_control", candidate_tx, metadata)
    else:
        failed = _fit_methods(root, cfg["run_name"])
    rows, entries = [], []
    for method in methods:
        if method in failed:
            entries.append({"method": method, "status": "failed", "tx_source": "calibrated"})
            continue
        after, scores = trace(method, candidate_tx, metadata)
        comparisons = {"overall": before}
        gate_result = gate_scores(reference, scores)
        if joint:
            comparisons["materials_only"] = matched_before
            material_gate = gate_scores(matched_scores, scores)
            gate_result["materials_only"] = material_gate
            if not material_gate["accepted"]:
                gate_result["accepted"] = False
                gate_result["reason"] = "Fixed-TX material comparison: " + material_gate["reason"]
        paired = []
        for label, control in comparisons.items():
            for seed, base, candidate in zip(seeds, control, after):
                for row in _paired_rows(base, candidate, method, seed):
                    if joint:
                        row["comparison"] = label
                    rows.append(row)
                    if row["earfcn"] == "All" and row["scope"] == "paired":
                        paired.append(row)
        entries.append({**_read(root / method / "summary.json"), "method": method, "paired": paired,
                        "tx_source": "calibrated", "acceptance": gate_result})
        pd.DataFrame(rows).to_csv(work / "comparison.csv", index=False)

    winner = select_winning_method(entries)
    write_comparison_artifacts(root, entries, winner=winner, control_entry={"scores": reference})
    sync_run(paths["outputs_dir"])
    if rows:
        results = pd.DataFrame(rows)
        print(results[(results.earfcn == "All") & (results.scope == "paired")].round(4).to_string(index=False))
        print(f"Paired MAE/RMSE (dB), positive gain means improvement: {work / 'comparison.csv'}")
    if failed:
        raise RuntimeError(f"Failed fits: {failed}. Inspect fit.log and use --resume with fewer workers.")
    print(f"Selected model: {winner['method'] if winner else 'calibrated control'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--regions", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-baseline", action="store_true")
    args = parser.parse_args()
    run_pipeline(load_config(), args.regions, args.resume, args.validate_baseline, args.joint)
