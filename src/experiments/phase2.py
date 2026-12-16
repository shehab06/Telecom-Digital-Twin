"""Phase 2 experiments on a named run's read-only scene and raw inventory."""
import argparse
import json
import os
import subprocess
import threading
from contextlib import contextmanager
import time


import numpy as np
import pandas as pd

from src.config import load_config
from src.experiments import runs
from src.experiments.development import run_development
from src.experiments.metrics import build_predictions_table, score, build_support_table
from src.experiments.solver_matrix import factorial_profiles, ROOT
from src.experiments.splits import make_splits, make_dev_views, save_split_artifacts


def prepare(source, side):
    cfg = load_config(run_name=source)
    if not cfg.get("run_name") or cfg["run_name"] != source:
        raise ValueError("Use the exact name of a prepared run")
    paths = cfg["paths"]
    scanner = pd.read_parquet(paths["scanner_parquet"])
    split = make_splits(scanner, cfg, inner_block_m=side)
    fit, val = make_dev_views(split, scanner)
    inputs = [paths[k] for k in ("cells_parquet", "scanner_parquet", "config_file")]
    inputs += sorted(paths["scene_dir"].glob("*.*"))
    identity = runs.sha256_json([side, *[runs.sha256_file(f) for f in inputs],
                                 *[runs.sha256_file(ROOT / "src" / f) for f in
                                   ("calibrate.py", "simulator.py", "rf_model.py", "experiments/development.py")]])
    out = ROOT / "outputs" / "phase2" / source / identity[:16]
    digest = save_split_artifacts(out, spatial_split_df=split)["split_hash"]
    print(out, len(fit), "fit before eligibility filters,", len(val), "validation before filters", flush=True)
    frozen = out / "frozen_cells.parquet"
    marker = out / "fit.json"
    if not marker.exists():
        run_development(cfg, fit, digest, out_dir=out)
        runs.atomic_write_json(marker, dict(split=digest, cells=runs.sha256_file(frozen)))
    if json.loads(marker.read_text()) != dict(split=digest, cells=runs.sha256_file(frozen)):
        raise ValueError("Frozen inventory or split changed. Use a fresh experiment directory.")
    return cfg, out, pd.read_parquet(frozen), fit, val


def panel_cells(cells, fit, cfg, count):
    eligible = fit[fit.in_2km & fit.in_sim_cells &
                   (fit.rsrp_dbm >= cfg["validation"]["min_measured_rsrp_dbm"])]
    if cfg["validation"]["exclude_indoor_gnss"]:
        eligible = eligible[~eligible.is_indoor_gnss]
    ranked = cells.assign(n=cells.cell_id.map(eligible.cell_id.value_counts()).fillna(0))
    ranked = ranked[ranked.n > 0].sort_values(["n", "cell_id"], ascending=[False, True])
    subset = ranked.groupby("channel_number").head(count)
    if set(subset.channel_number) != set(cfg["rf"]["earfcns"]):
        raise ValueError("Fit panel must cover every carrier")
    return subset.drop(columns="n")


@contextmanager
def gpu_memory():
    """Sample device-wide VRAM, including unrelated GPU processes, when available."""
    stop = threading.Event()
    samples = []
    def monitor():
        while not stop.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=3, stderr=subprocess.DEVNULL)
                samples.append(int(value.splitlines()[0]))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                return
            stop.wait(.5)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join(timeout=4)


def trace(cfg, folder, cells, rt, scene, batch):
    from src.simulator import _trace_earfcn_in_subprocess
    local = {**cfg, "scene": {**cfg["scene"], **scene}, "ray_tracing": rt}
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = runs.atomic_save_config_snapshot(local, folder / "config_snapshot.yaml")
    pg, parts, stats = {}, [], []
    for ch, group in cells.groupby("channel_number"):
        ch = int(ch)
        group = group.reset_index(drop=True)
        parts.append(group.assign(earfcn=ch, slice_idx=np.arange(len(group))))
        path = folder / f"pg_{ch}.npy"
        meta = path.with_suffix(".json")
        if meta.exists() and path.exists():
            pg[ch] = np.load(path, mmap_mode="r")
        else:
            retry = [0]
            start = time.monotonic()
            with gpu_memory() as samples:
                pg[ch] = _trace_earfcn_in_subprocess(
                    local, group, ch, path, batch, rt, explicit_config_path=snapshot,
                    experiment_mode=True, retry_counter=retry)
                elapsed = time.monotonic() - start
            runs.atomic_write_json(meta, dict(seconds=elapsed, retries=retry[0],
                                             device_peak_mib=max(samples, default=None)))
        stats.append(json.loads(meta.read_text()))
        if len(pg[ch]) != len(group) or not np.isfinite(pg[ch]).all() or (pg[ch] < 0).any():
            raise ValueError(f"Invalid gains for {ch}")
    totals = {key: sum(item[key] for item in stats) for key in ("seconds", "retries")}
    totals["device_peak_mib"] = max((s["device_peak_mib"] for s in stats if s.get("device_peak_mib")), default=None)
    return pg, pd.concat(parts, ignore_index=True), totals


def diagnostics(pred):
    from src.experiments.metrics import compute_smooth_monotonic_loss
    rows = []
    for ch, band in pred.groupby("earfcn"):
        valid = band[band.valid]
        err = valid.predicted_dbm - valid.measured_dbm
        loss = compute_smooth_monotonic_loss(band.measured_dbm, band.predicted_dbm, band.path_gain)
        rows.append(dict(earfcn=int(ch), n=len(band), support=100*len(valid)/len(band),
                         mae=err.abs().mean(), bias=err.mean(), rmse=np.sqrt((err**2).mean()),
                         r=valid.predicted_dbm.corr(valid.measured_dbm),
                         centered_mae=(err-err.mean()).abs().mean(), loss=np.mean(loss)))
    return pd.DataFrame(rows).set_index("earfcn")


def measure(data, name, settings, seed, rays, count, batch, scene=None, validation=False):
    cfg, out, cells, fit, val = data
    if rays:
        cells = panel_cells(cells, fit, cfg, count)
        fit = fit[fit.cell_id.isin(cells.cell_id)]
    rt = {**cfg["ray_tracing"], **settings, "seed": seed}
    if rays:
        rt["samples_per_tx"] = rays
    key = runs.sha256_json([rt, scene, cells.cell_id.tolist(), runs.sha256_file(out/"fit.json"), batch])
    folder = out / "traces" / key[:20]
    gains, manifest, stats = trace(cfg, folder, cells, rt, scene or {}, batch)
    pred = build_predictions_table(val if validation else fit, gains, manifest, cfg, include_path_gain=True)
    bands = diagnostics(pred)
    if set(bands.index) != set(cfg["rf"]["earfcns"]):
        raise ValueError("Insufficient carrier support")
    tag = "val" if validation else "fit"
    runs.atomic_write_text(folder / f"{tag}.csv", bands.to_csv())
    summary = dict(profile=name, seed=seed, subset=tag, panel=bool(rays), tx=len(cells),
                   trace=folder.name, **rt_without_seed(rt), **(scene or {}), **stats,
                   **bands.drop(columns="n").mean().to_dict())
    return summary, pred


def rt_without_seed(rt):
    return {k: v for k, v in rt.items() if k != "seed"}


def bias_report(data):
    from src.kpi_engine import load_simulation_cache
    cfg, out, _, fit, _ = data
    pg, manifest = load_simulation_cache(out / "calibration_work")
    pred = build_predictions_table(fit, pg, manifest, cfg, include_path_gain=True)
    rows = []
    for offset in range(5):
        for ch, band in pred.groupby("earfcn"):
            valid = band[band.valid]
            shifted = valid.predicted_dbm - offset
            err = shifted - valid.measured_dbm
            rows.append(dict(earfcn=ch, extra_loss_db=offset, fixed_n=len(err),
                             retained=int((shifted >= cfg["validation"]["min_simulated_rsrp_dbm"]).sum()),
                             bias=err.mean(), mae=err.abs().mean()))
    runs.atomic_write_text(out / "bias_fit.csv", pd.DataFrame(rows).to_csv(index=False))
    points = pred[pred.valid].merge(manifest[["cell_id", "local_x", "local_y", "enb_id", "sector_id"]],
                                    on="cell_id", suffixes=("", "_tx"), validate="many_to_one")
    points["distance_m"] = pd.cut(np.hypot(points.local_x-points.local_x_tx, points.local_y-points.local_y_tx),
                                  [0, 100, 250, 500, 1000, 2000, np.inf], include_lowest=True)
    points["signal_dbm"] = pd.cut(points.measured_dbm, [-np.inf, -110, -100, -90, -80, -70, np.inf])
    points["error"] = points.predicted_dbm - points.measured_dbm
    points["absolute"] = points.error.abs()
    for fields in (["distance_m"], ["signal_dbm"], ["enb_id", "sector_id"]):
        table = points.groupby(["earfcn", *fields], observed=True).agg(
            n=("error", "size"), bias=("error", "mean"), mae=("absolute", "mean"))
        runs.atomic_write_text(out / f"error_by_{fields[-1]}.csv", table.to_csv())


def compare(ref, candidate):
    paired = ref.merge(candidate[["row_id", "valid", "predicted_dbm"]], on="row_id",
                       suffixes=("", "_new"), validate="one_to_one")
    if len(paired) != len(ref) or len(ref) != len(candidate):
        raise ValueError("Different evaluation rows")
    changes = []
    for _, band in paired.groupby("earfcn"):
        common = band[band.valid & band.valid_new]
        if len(common) < 2:
            raise ValueError("Insufficient common support")
        def metrics(values):
            e = values - common.measured_dbm
            return (e-e.mean()).abs().mean(), values.corr(common.measured_dbm)
        old, new = metrics(common.predicted_dbm), metrics(common.predicted_dbm_new)
        changes.append((new[0]-old[0], new[1]-old[1]))
    return np.mean(changes, axis=0)


def validate(run, data, winner, profiles, dest):
    cfg = data[0]
    refs = {s: run("A", seed=s, validation=True)[1] for s in (42, 101, 202)}
    bands = pd.concat([diagnostics(p) for p in refs.values()])
    noise = bands.groupby(level=0).std()[["mae", "support", "bias"]]
    runs.atomic_write_json(dest / "repeat_noise.json", noise.to_dict("index"))
    accepted = winner != "A"
    for seed, ref in refs.items():
        if winner == "A":
            break
        _, pred = run(winner, seed=seed, validation=True)
        policy = dict(repeat_seed_support_std_pp=noise.support.to_dict(),
                      required_earfcns=cfg["rf"]["earfcns"],
                      min_simulated_rsrp_dbm=cfg["validation"]["min_simulated_rsrp_dbm"])
        result = score(ref, pred, policy=policy)
        runs.atomic_write_json(dest / f"paired_{winner}_{seed}.json", result)
        support = build_support_table(result)
        centered, corr = compare(ref, pred)
        high = result["bootstrap"]["ci_high_db"]
        accepted &= bool(result["status"] == "OK" and result["support_guard"]["passed"]
                         and high is not None and high < 0
                         and support.paired_mae_diff_db.mean() <= -0.5
                         and centered <= 0 and corr >= 0)
    chosen = winner if accepted else "A"
    runs.atomic_write_yaml(dest / "provisional_profile.yaml",
                           dict(profile=chosen, challenger=winner, validated_advantage=accepted,
                                ray_tracing={**profiles[chosen], "seed": 42}))


def search(data, args):
    cfg, out, *_ = data
    profiles = {k: rt for k, group, rt in factorial_profiles()
                if args.full or group != "extended"}
    if args.profiles:
        profiles = {name: profiles[name] for name in args.profiles}
    options = {k: v for k, v in vars(args).items() if k != "profiles" or v}
    dest = out / runs.sha256_json(options)[:12]
    dest.mkdir(exist_ok=True)
    runs.atomic_write_json(dest / "settings.json", options)
    print("Study", dest, flush=True)
    # Preserve previous attempts, including failures, on resumed invocations.
    ledger_path = dest / "solver_matrix.csv"
    ledger = pd.read_csv(ledger_path).to_dict("records") if ledger_path.exists() else []
    started = time.monotonic()
    class BudgetExpired(TimeoutError):
        pass
    def run(name, rays=None, seed=42, validation=False, scene=None):
        if (pause := os.getenv("VDT_PHASE2_PAUSE")) and os.path.isfile(pause):
            print("Paused before next profile.", flush=True)
            raise SystemExit(76)
        if args.minutes and time.monotonic()-started >= args.minutes*60:
            raise BudgetExpired("Study budget reached. Resume with the same command to reuse completed carriers.")
        try:
            print(f"Profile {name} | seed {seed} | {rays or profiles[name]['samples_per_tx']:,} rays", flush=True)
            item, pred = measure(data, name, profiles[name], seed, rays, args.panel,
                                 args.batch, scene, validation)
            if not any(row.get("trace") == item["trace"] and row.get("subset") == item["subset"]
                       and row.get("profile") == name for row in ledger):
                ledger.append(dict(status="OK", **item))
            print(name, rays, seed, item["loss"], flush=True)
            return item, pred
        except Exception as e:
            ledger.append(dict(status="FAILED", profile=name, seed=seed, rays=rays,
                               subset="val" if validation else "fit", error=str(e), **(scene or {})))
            raise
        finally:
            runs.atomic_write_text(dest / "solver_matrix.csv", pd.DataFrame(ledger).to_csv(index=False))

    if args.stage == "pilot":
        for name in "AB":
            run(name, 500_000)
        return
    if args.stage == "sensitivity":
        run("A", 500_000)
        for key, levels in [("building_scattering_coefficient", [.1, .25, .6, .8]),
                            ("ground_scattering_coefficient", [.1, .2, .4])]:
            for level in levels:
                run("A", 500_000, scene={key: level})
        return

    if args.stage == "factorial":
        for name in profiles:
            try:
                run(name)
            except BudgetExpired:
                raise
            except Exception as exc:
                print("Failed", name, exc, flush=True)
        return

    # Fixed ray counts collapse A/C and B/D. Compare distinct flag/depth pairs.
    anchors = ["A", "B", "A_111010", "B_111010", "A_110011", "B_110011",
               "A_111111", "B_111111"]
    quality = {}
    for name in anchors + ["C", "D"]:
        try:
            quality[name] = run(name)[0]["loss"]
        except BudgetExpired:
            raise
        except Exception:
            if name == "A":
                raise
            quality[name] = np.nan
    ranks = {}
    proxy = None
    for rays in (250_000, 500_000, 1_000_000):
        low = {}
        for n in anchors:
            try:
                low[n] = run(n, rays)[0]["loss"]
            except BudgetExpired:
                raise
            except Exception:
                low[n] = np.nan
        high = pd.Series(quality).reindex(anchors)
        rho = np.nan
        if high.notna().all() and pd.Series(low).notna().all():
            rho = pd.Series(low).corr(high, method="spearman")
        ranks[str(rays)] = float(rho) if np.isfinite(rho) else None
        runs.atomic_write_json(dest / "rank.json", ranks)
        if proxy is None and rho >= args.rho:
            proxy = rays
    # If no proxy passes, evaluate all settings at their actual ray counts.
    eligible = [n for n in profiles if profiles[n]["los"] and profiles[n]["specular_reflection"]]
    pool = [n for n in profiles if not proxy or n[0] in "AB"]
    if args.stage == "tpe":
        import optuna
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=5))
        pool = [n for n in pool if n in eligible]
    values = {}
    ref = run("A", proxy)[0]
    seen = set()
    for i in range(len(pool) if args.stage == "matrix" else args.trials * 20):
        if args.stage == "matrix":
            name = pool[i]
        else:
            if len(seen) >= min(args.trials, len(pool)):
                break
            trial = study.ask()
            samples = 2_000_000 if proxy else trial.suggest_categorical("rays", [2_000_000, 3_000_000])
            depth = trial.suggest_categorical("depth", [3, 5])
            diffuse = trial.suggest_categorical("diffuse", [True, False])
            refract = trial.suggest_categorical("refract", [True, False])
            diff = trial.suggest_categorical("diffraction_mode", [0, 1, 2])
            name = next(n for n in pool if profiles[n] == dict(
                samples_per_tx=samples, max_depth=depth, los=True, specular_reflection=True,
                diffuse_reflection=diffuse, refraction=refract,
                diffraction=diff > 0, edge_diffraction=diff == 2))
            if name in seen:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                continue
        seen.add(name)
        try:
            item, _ = run(name, proxy)
            value = item["loss"] + args.cost * item["seconds"] / ref["seconds"]
            if name in eligible:
                values[name] = value
        except BudgetExpired:
            raise
        except Exception:
            if args.stage == "tpe":
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        if args.stage == "tpe":
            study.tell(trial, value)
    if args.stage == "tpe":
        runs.atomic_write_text(dest / "tpe_trials.csv", study.trials_dataframe().to_csv(index=False))
    if not values:
        raise RuntimeError("No eligible profile completed")
    shortlist = set("ABCD")
    for n in sorted(values, key=values.get)[:3]:
        shortlist.add(n)
        if proxy:
            shortlist.add({"A":"C", "B":"D"}[n[0]] + n[1:])
    results = []
    for name in sorted(shortlist):
        try:
            results.append(run(name)[0])
        except BudgetExpired:
            raise
        except Exception:
            if name == "A":
                raise
    best = min(row["loss"] for row in results)
    winner = min((row for row in results if row["loss"] <= best + .2),
                 key=lambda row: row["seconds"])["profile"]
    validate(run, data, winner, profiles, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("stage", choices=["fit", "pilot", "factorial", "matrix", "tpe", "sensitivity", "gradient"])
    parser.add_argument("--side", type=int, default=150)
    parser.add_argument("--panel", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--cost", type=float, default=.1)
    parser.add_argument("--rho", type=float, default=.8)
    parser.add_argument("--minutes", type=float, default=0, help="Wall clock cap per invocation, checked between profiles")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--profiles", nargs="+", choices=[k for k, _, _ in factorial_profiles()])
    args = parser.parse_args()
    if args.profiles:
        if args.stage != "factorial":
            parser.error("--profiles requires factorial")
        args.full = True
    if min(args.panel, args.batch, args.trials) < 1 or not 0 < args.rho <= 1 or args.cost < 0 or args.minutes < 0:
        parser.error("Invalid panel, batch, trial count, cost or rank threshold")
    if args.stage == "tpe":
        from importlib.util import find_spec
        if find_spec("optuna") is None:
            parser.error("Install requirements-experiments.txt for TPE")
    data = prepare(args.source, args.side)
    bias_report(data)
    if args.stage == "gradient":
        from src.experiments.gradient_probe import probe
        probe(data)
    elif args.stage != "fit":
        try:
            search(data, args)
        except TimeoutError as exc:
            print(str(exc), flush=True)
            raise SystemExit(75) from exc


if __name__ == "__main__":
    main()

