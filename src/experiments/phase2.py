"""Phase 2 experiments on a named run's read-only scene and raw inventory."""
import argparse
import json
import math
import os
import subprocess
import threading
from contextlib import contextmanager
import time

import numpy as np
import pandas as pd

from src.config import load_config, sanitize_run_name
from src.experiments import reports, runs
from src.experiments.development import run_development
from src.experiments.metrics import (
    aggregate_link_tiles,
    build_predictions_table,
    compute_smooth_monotonic_loss,
    score,
)
from src.experiments.solver_matrix import factorial_profiles, ROOT
from src.experiments.splits import make_splits, make_dev_views, save_split_artifacts

DIAGNOSTIC_COLUMNS = ("n", "support", "mae", "bias", "rmse", "r", "centered_mae", "loss")

# Ten physically distinct anchors spanning depths {5, 3}, diffuse {on, off},
# refraction {off, on}, and diffraction {on, off} without no-op edge_diffraction duplicates.
PROXY_ANCHORS = (
    "A",
    "B",
    "A_110011",
    "B_110011",
    "A_111111",
    "B_111111",
    "A_111000",
    "B_111000",
    "A_111100",
    "B_111100",
)


def _filter_eligible_scanner(scanner: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Filter scanner table to canonical eligible evaluation rows (matches reports.audit_run)."""
    eligible = (
        scanner.in_2km
        & scanner.in_sim_cells
        & (scanner.rsrp_dbm >= cfg["validation"]["min_measured_rsrp_dbm"])
    )
    if cfg["validation"]["exclude_indoor_gnss"]:
        eligible &= ~scanner.is_indoor_gnss
    return scanner.loc[eligible].reset_index(drop=True)


def _has_tile_columns(frame: pd.DataFrame) -> bool:
    return (
        "cell_id" in frame.columns
        and (
            {"grid_row", "grid_col"}.issubset(frame.columns)
            or {"local_x", "local_y"}.issubset(frame.columns)
        )
    )


def _floor_dbm(cfg: dict | None) -> float:
    if cfg and "validation" in cfg and "min_simulated_rsrp_dbm" in cfg["validation"]:
        return float(cfg["validation"]["min_simulated_rsrp_dbm"])
    return -135.0


def _to_eval_unit(pred: pd.DataFrame, cfg: dict | None = None, primary_unit: str = "link_tile") -> pd.DataFrame:
    """Enforce simulated RSRP floor and deduplicate to 10 m link tiles when requested (DEC-009)."""
    if pred.empty:
        return pred.copy()
    work = pred.copy()
    floor = _floor_dbm(cfg)
    if "predicted_dbm" in work.columns and "valid" in work.columns:
        below = work["predicted_dbm"] < floor
        work.loc[below, "valid"] = False
    if primary_unit == "link_tile" and _has_tile_columns(work):
        dom = (cfg or {}).get("domain", {})
        return aggregate_link_tiles(
            work,
            agg="median",
            min_samples=1,
            eval_half_m=float(dom.get("eval_half_m", 1000.0)),
            cell_size_m=float(dom.get("cell_size_m", 10.0)),
        )
    return work


def prepare(source, side):
    clean = sanitize_run_name(source)
    snapshot = ROOT / "outputs" / "runs" / clean / "config_snapshot.yaml"
    if not snapshot.is_file():
        raise ValueError(f"Prepared run '{clean}' not found (missing {snapshot}).")
    cfg = load_config(snapshot, run_name=clean, write_processed=True, write_scene=True)
    if not cfg.get("run_name") or cfg["run_name"] != clean:
        raise ValueError("Use the exact name of a prepared run")
    paths = cfg["paths"]
    scanner_raw = pd.read_parquet(paths["scanner_parquet"])
    scanner = _filter_eligible_scanner(scanner_raw, cfg)
    split = make_splits(scanner, cfg, inner_block_m=side)
    fit, val = make_dev_views(split, scanner)
    inputs = [paths[k] for k in ("cells_parquet", "scanner_parquet", "config_file")]
    if paths["outdoor_mask_npy"].is_file():
        inputs.append(paths["outdoor_mask_npy"])
    inputs += sorted(paths["scene_dir"].glob("*.*"))
    code_files = (
        "config.py",
        "kpi_engine.py",
        "calibrate.py",
        "simulator.py",
        "rf_model.py",
        "experiments/splits.py",
        "experiments/metrics.py",
        "experiments/development.py",
        "experiments/phase2.py",
    )
    identity = runs.sha256_json([
        side,
        "eligible_v2",
        *[runs.sha256_file(f) for f in inputs],
        *[runs.sha256_file(ROOT / "src" / f) for f in code_files],
    ])
    out = ROOT / "outputs" / "phase2" / clean / identity[:16]
    digest = save_split_artifacts(out, spatial_split_df=split)["split_hash"]
    print(out, len(fit), "eligible fit rows,", len(val), "eligible validation rows", flush=True)
    frozen = out / "frozen_cells.parquet"
    marker = out / "fit.json"
    if not marker.exists() or not frozen.exists():
        run_development(cfg, fit, digest, out_dir=out)
        runs.atomic_write_json(marker, dict(split=digest, cells=runs.sha256_file(frozen)))
    if json.loads(marker.read_text()) != dict(split=digest, cells=runs.sha256_file(frozen)):
        raise ValueError("Frozen inventory or split changed. Use a fresh experiment directory.")
    git_sha, dirty_diff_hash = runs.compute_git_provenance(ROOT)
    runs.atomic_write_json(
        out / "provenance.json",
        dict(
            schema_version="phase2_manifest_v1",
            source=clean,
            side=side,
            split_hash=digest,
            cells_hash=runs.sha256_file(frozen),
            config_hash=runs.sha256_file(snapshot),
            code_digest=runs.compute_code_digest(ROOT),
            git_sha=git_sha,
            dirty_diff_hash=dirty_diff_hash,
            versions=runs.collect_versions(),
            device=runs.detect_device_info(),
        ),
    )
    return cfg, out, pd.read_parquet(frozen), fit, val


def panel_cells(cells, fit, cfg, count):
    eligible = _filter_eligible_scanner(fit, cfg)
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


def _validate_gains(arr: np.ndarray, expected_len: int, ch: int) -> None:
    if len(arr) != expected_len or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f"Invalid gains for {ch}")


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
            cached = np.load(path, mmap_mode="r")
            _validate_gains(cached, len(group), ch)
            pg[ch] = cached
            stats.append(json.loads(meta.read_text()))
        else:
            retry = [0]
            start = time.monotonic()
            with gpu_memory() as samples:
                arr = _trace_earfcn_in_subprocess(
                    local, group, ch, path, batch, rt, explicit_config_path=snapshot,
                    experiment_mode=True, retry_counter=retry)
                elapsed = time.monotonic() - start
            try:
                _validate_gains(arr, len(group), ch)
            except ValueError:
                path.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                raise
            pg[ch] = arr
            meta_payload = dict(seconds=elapsed, retries=retry[0],
                                device_peak_mib=max(samples, default=None))
            runs.atomic_write_json(meta, meta_payload)
            stats.append(meta_payload)
    totals = {key: sum(item[key] for item in stats) for key in ("seconds", "retries")}
    totals["device_peak_mib"] = max((s["device_peak_mib"] for s in stats if s.get("device_peak_mib")), default=None)
    return pg, pd.concat(parts, ignore_index=True), totals


def _safe_corr(pred_vals: pd.Series, meas_vals: pd.Series) -> float:
    if len(pred_vals) < 2:
        return float("nan")
    if float(pred_vals.std(ddof=0)) == 0.0 or float(meas_vals.std(ddof=0)) == 0.0:
        return float("nan")
    val = float(pred_vals.corr(meas_vals))
    return val if math.isfinite(val) else float("nan")


def diagnostics(pred, cfg=None, primary_unit="link_tile"):
    if pred is None or pred.empty or "earfcn" not in pred.columns:
        return pd.DataFrame(columns=list(DIAGNOSTIC_COLUMNS)).rename_axis("earfcn")
    unit = _to_eval_unit(pred, cfg=cfg, primary_unit=primary_unit)
    if unit.empty:
        return pd.DataFrame(columns=list(DIAGNOSTIC_COLUMNS)).rename_axis("earfcn")
    floor = _floor_dbm(cfg)
    rows = []
    for ch, band in unit.groupby("earfcn"):
        valid = band[band.valid]
        loss = compute_smooth_monotonic_loss(
            band.measured_dbm, band.predicted_dbm, band.path_gain, floor_dbm=floor
        )
        if len(valid) > 0:
            err = valid.predicted_dbm - valid.measured_dbm
            mae = float(err.abs().mean())
            bias = float(err.mean())
            rmse = float(np.sqrt((err ** 2).mean()))
            r_val = _safe_corr(valid.predicted_dbm, valid.measured_dbm)
            centered_mae = float((err - err.mean()).abs().mean())
        else:
            mae = bias = rmse = r_val = centered_mae = float("nan")
        rows.append(dict(
            earfcn=int(ch),
            n=len(band),
            support=100.0 * len(valid) / len(band),
            mae=mae,
            bias=bias,
            rmse=rmse,
            r=r_val,
            centered_mae=centered_mae,
            loss=float(np.mean(loss)),
        ))
    return pd.DataFrame(rows).set_index("earfcn")


def measure(data, name, settings, seed, rays, count, batch, scene=None, validation=False):
    cfg, out, cells, fit, val = data
    if rays:
        cells = panel_cells(cells, fit, cfg, count)
        fit = fit[fit.cell_id.isin(cells.cell_id)]
    rt = {**cfg["ray_tracing"], **settings, "seed": seed}
    if rays:
        rt["samples_per_tx"] = rays
    effective_scene = {**cfg["scene"], **(scene or {})}
    mask_path = cfg.get("paths", {}).get("outdoor_mask_npy")
    mask_hash = runs.sha256_file(mask_path) if mask_path and mask_path.is_file() else None
    key = runs.sha256_json([
        rt,
        effective_scene,
        cells.cell_id.tolist(),
        runs.sha256_file(out / "fit.json"),
        mask_hash,
        batch,
    ])
    folder = out / "traces" / key[:20]
    gains, manifest, stats = trace(cfg, folder, cells, rt, scene or {}, batch)
    pred = build_predictions_table(val if validation else fit, gains, manifest, cfg, include_path_gain=True)
    bands = diagnostics(pred, cfg=cfg, primary_unit="link_tile")
    if set(bands.index) != set(cfg["rf"]["earfcns"]):
        raise ValueError("Insufficient carrier support")
    tag = "val" if validation else "fit"
    runs.atomic_write_text(folder / f"{tag}.csv", bands.to_csv())
    summary = dict(
        profile=name,
        seed=seed,
        subset=tag,
        panel=bool(rays),
        tx=len(cells),
        trace=folder.name,
        **rt_without_seed(rt),
        **(scene or {}),
        **stats,
        **bands.drop(columns="n").mean(skipna=False).to_dict(),
    )
    return summary, pred


def rt_without_seed(rt):
    return {k: v for k, v in rt.items() if k != "seed"}


def bias_report(data):
    from src.kpi_engine import load_simulation_cache
    cfg, out, _, fit, _ = data
    pg, manifest = load_simulation_cache(out / "calibration_work")
    pred = build_predictions_table(fit, pg, manifest, cfg, include_path_gain=True)
    floor = _floor_dbm(cfg)
    rows = []
    for offset in range(5):
        for ch, band in pred.groupby("earfcn"):
            valid = band[band.valid]
            shifted = valid.predicted_dbm - offset
            err = shifted - valid.measured_dbm
            retained_mask = shifted >= floor
            retained_err = err[retained_mask]
            rows.append(dict(
                earfcn=ch,
                extra_loss_db=offset,
                fixed_n=len(err),
                retained=int(retained_mask.sum()),
                bias=float(err.mean()) if len(err) else float("nan"),
                mae=float(err.abs().mean()) if len(err) else float("nan"),
                retained_mae=float(retained_err.abs().mean()) if len(retained_err) else float("nan"),
            ))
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


def compare(ref, candidate, cfg=None, primary_unit="link_tile"):
    if ref is None or candidate is None or ref.empty or candidate.empty:
        raise ValueError("Different evaluation rows")
    ref_u = _to_eval_unit(ref, cfg=cfg, primary_unit=primary_unit)
    cand_u = _to_eval_unit(candidate, cfg=cfg, primary_unit=primary_unit)
    if ref_u.empty or cand_u.empty:
        raise ValueError("Different evaluation rows")
    paired = ref_u.merge(
        cand_u[["row_id", "valid", "predicted_dbm"]],
        on="row_id",
        suffixes=("", "_new"),
        validate="one_to_one",
    )
    if len(paired) != len(ref_u) or len(ref_u) != len(cand_u):
        raise ValueError("Different evaluation rows")
    changes = []
    for _, band in paired.groupby("earfcn"):
        common = band[band.valid & band.valid_new]
        if len(common) < 2:
            raise ValueError("Insufficient common support")

        def metrics(values):
            e = values - common.measured_dbm
            return float((e - e.mean()).abs().mean()), _safe_corr(values, common.measured_dbm)

        old, new = metrics(common.predicted_dbm), metrics(common.predicted_dbm_new)
        changes.append((new[0] - old[0], new[1] - old[1]))
    if not changes:
        raise ValueError("Insufficient common support")
    arr = np.asarray(changes, dtype=np.float64)
    return float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))


def validate(run, data, winner, profiles, dest):
    cfg = data[0]
    candidates = [winner] if isinstance(winner, str) else list(dict.fromkeys(winner))
    refs = {}
    ref_times = []
    for s in (42, 101, 202):
        item, pred = run("A", seed=s, validation=True)
        refs[s] = pred
        ref_times.append(float(item.get("seconds", 0.0)))

    use_tiles = all(_has_tile_columns(p) for p in refs.values())
    unit_name = "link_tile" if use_tiles else "raw_row"
    bands = pd.concat([diagnostics(p, cfg=cfg, primary_unit=unit_name) for p in refs.values()])
    noise = bands.groupby(level=0).std()[["mae", "support", "bias"]]
    runs.atomic_write_json(dest / "repeat_noise.json", noise.to_dict("index"))

    passing = []
    rejected_reasons = {}
    for cand in candidates:
        if cand == "A":
            continue
        accepted = True
        cand_diffs = []
        cand_times = []
        reason = None
        for seed, ref in refs.items():
            try:
                item, pred = run(cand, seed=seed, validation=True)
                cand_times.append(float(item.get("seconds", 0.0)))
                policy = dict(
                    primary_unit=unit_name,
                    repeat_seed_support_std_pp=noise.support.to_dict(),
                    required_earfcns=cfg["rf"]["earfcns"],
                    min_simulated_rsrp_dbm=_floor_dbm(cfg),
                )
                result = score(ref, pred, policy=policy)
                runs.atomic_write_json(dest / f"paired_{cand}_{seed}.json", result)
                centered, corr = compare(ref, pred, cfg=cfg, primary_unit=unit_name)
                eq = result.get("matched_support", {}).get("equal_weighted", {})
                paired_diff = eq.get("paired_mae_diff_db")
                high = result.get("bootstrap", {}).get("ci_high_db")
                seed_ok = bool(
                    result.get("status") == "OK"
                    and result.get("support_guard", {}).get("passed")
                    and high is not None and math.isfinite(high) and high < 0.0
                    and paired_diff is not None and math.isfinite(paired_diff) and paired_diff <= -0.5
                    and math.isfinite(centered) and centered <= 0.0
                    and math.isfinite(corr) and corr >= 0.0
                )
                if not seed_ok:
                    accepted = False
                    reason = reason or f"failed_gate_seed_{seed}"
                if paired_diff is not None and math.isfinite(paired_diff):
                    cand_diffs.append(float(paired_diff))
            except (ValueError, KeyError, RuntimeError) as exc:
                accepted = False
                reason = f"validation_error_seed_{seed}: {exc}"
                break
        if accepted and len(cand_diffs) == len(refs):
            passing.append(dict(
                profile=cand,
                mean_paired_mae_diff_db=float(np.mean(cand_diffs)),
                mean_seconds=float(np.mean(cand_times)),
            ))
        else:
            rejected_reasons[cand] = reason or "rejected"

    if passing:
        # DEC-004: prefer faster validated candidate within 0.2 dB paired link-tile validation MAE.
        best_diff = min(row["mean_paired_mae_diff_db"] for row in passing)
        chosen_row = min(
            (row for row in passing if row["mean_paired_mae_diff_db"] <= best_diff + 0.2),
            key=lambda row: (row["mean_seconds"], row["mean_paired_mae_diff_db"], row["profile"]),
        )
        chosen = chosen_row["profile"]
        accepted_flag = True
    else:
        chosen = "A"
        accepted_flag = False

    challenger_label = candidates[0] if len(candidates) == 1 else chosen if accepted_flag else candidates[0]
    runs.atomic_write_yaml(
        dest / "provisional_profile.yaml",
        dict(
            profile=chosen,
            challenger=challenger_label,
            finalists=candidates,
            primary_unit=unit_name,
            validated_advantage=accepted_flag,
            rejected_reasons=rejected_reasons,
            ray_tracing={**profiles[chosen], "seed": 42},
        ),
    )


def _dedupe_shortlist(ranked_names: list[str], scores: dict[str, float], limit: int = 3, tol: float = 1e-3) -> list[str]:
    """Select up to `limit` functionally distinct profiles (avoiding tied flag twins)."""
    chosen: list[str] = []
    chosen_scores: list[float] = []
    for name in ranked_names:
        val = float(scores[name])
        if any(abs(val - prev) < tol for prev in chosen_scores):
            continue
        chosen.append(name)
        chosen_scores.append(val)
        if len(chosen) >= limit:
            break
    return chosen


def search(data, args):
    cfg, out, *_ = data
    profiles = {k: rt for k, group, rt in factorial_profiles()
                if args.full or group != "extended"}
    if args.profiles:
        profiles = {name: profiles[name] for name in args.profiles}
    options = vars(args)
    dest = out / reports.study_key(options)
    dest.mkdir(exist_ok=True)
    runs.atomic_write_json(dest / "settings.json", options)
    print("Study", dest, flush=True)
    # Preserve previous attempts, including failures, on resumed invocations.
    ledger_path = dest / "solver_matrix.csv"
    ledger = (
        pd.read_csv(ledger_path, dtype={"trace": str}).to_dict("records")
        if ledger_path.exists() and ledger_path.stat().st_size > 1
        else []
    )
    started = time.monotonic()

    class BudgetExpired(TimeoutError):
        pass

    def run(name, rays=None, seed=42, validation=False, scene=None):
        if (pause := os.getenv("VDT_PHASE2_PAUSE")) and os.path.isfile(pause):
            print("Paused before next profile.", flush=True)
            raise SystemExit(76)
        if args.minutes and time.monotonic() - started >= args.minutes * 60:
            raise BudgetExpired("Study budget reached. Resume with the same command to reuse completed carriers.")
        try:
            print(f"Profile {name} | seed {seed} | {rays or profiles[name]['samples_per_tx']:,} rays", flush=True)
            item, pred = measure(data, name, profiles[name], seed, rays, args.panel,
                                 args.batch, scene, validation)
            trace_str = str(item["trace"])
            item["trace"] = trace_str
            if not any(str(row.get("trace")) == trace_str and row.get("subset") == item["subset"]
                       and row.get("profile") == name for row in ledger):
                ledger.append(dict(status="OK", **item))
            print(name, rays, seed, item["loss"], flush=True)
            return item, pred
        except Exception as e:
            ledger.append(dict(status="FAILED", profile=name, seed=seed, rays=rays,
                               subset="val" if validation else "fit", error=str(e), **(scene or {})))
            raise
        finally:
            if ledger:
                runs.atomic_write_text(ledger_path, pd.DataFrame(ledger).to_csv(index=False))

    if args.stage == "materials":
        run("A", 500_000)
        for key, levels in [("building_scattering_coefficient", [.1, .25, .6, .8]),
                            ("ground_scattering_coefficient", [.1, .2, .4])]:
            for level in levels:
                run("A", 500_000, scene={key: level})
        return

    if args.sweep:
        for name in profiles:
            try:
                run(name)
            except BudgetExpired:
                raise
            except Exception as exc:
                print("Failed", name, exc, flush=True)
        return

    # Fixed ray counts collapse A/C and B/D. Compare distinct flag/depth anchors.
    anchors = [name for name in PROXY_ANCHORS if name in profiles]
    quality = {}
    for name in [*anchors, "C", "D"]:
        if name not in profiles:
            continue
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
            if high.nunique() > 1 and pd.Series(low).nunique() > 1:
                rho = pd.Series(low).corr(high, method="spearman")
        ranks[str(rays)] = float(rho) if np.isfinite(rho) else None
        runs.atomic_write_json(dest / "rank.json", ranks)
        if np.isfinite(rho) and rho >= args.rho:
            proxy = rays
            break

    # If no proxy passes, evaluate all settings at their actual ray counts.
    eligible = [n for n in profiles if profiles[n]["los"] and profiles[n]["specular_reflection"]]
    pool = [n for n in eligible if not proxy or n[0] in "AB"]
    values = {}
    ref = run("A", proxy)[0]
    ref_seconds = max(float(ref.get("seconds", 0.0)), 1e-9)
    for name in pool:
        try:
            item, _ = run(name, proxy)
            if proxy:
                # On small TX proxy panels subprocess startup dominates timing; rank by fit loss only.
                value = float(item["loss"])
            else:
                value = float(item["loss"]) + args.cost * float(item["seconds"]) / ref_seconds
            if math.isfinite(value):
                values[name] = value
        except BudgetExpired:
            raise
        except Exception:
            continue
    if not values:
        raise RuntimeError("No eligible profile completed")

    ranked_pool = sorted(values, key=lambda k: (values[k], k))
    top_distinct = _dedupe_shortlist(ranked_pool, values, limit=3)
    shortlist = set(n for n in ("A", "B", "C", "D") if n in profiles)
    for n in top_distinct:
        shortlist.add(n)
        if proxy and n[0] in ("A", "B"):
            promoted = {"A": "C", "B": "D"}[n[0]] + n[1:]
            if promoted in profiles:
                shortlist.add(promoted)
    results = []
    for name in sorted(shortlist):
        try:
            results.append(run(name)[0])
        except BudgetExpired:
            raise
        except Exception:
            if name == "A":
                raise
    results = [row for row in results if math.isfinite(float(row["loss"]))]
    if not results:
        raise RuntimeError("No native shortlist profile completed")
    # Promote best fit-loss profile AND fastest distinct profile within 0.2 smooth loss to validation
    # so DEC-004 speed tie-breaking is resolved strictly on paired link-tile validation MAE.
    best_row = min(results, key=lambda row: (float(row["loss"]), float(row["seconds"]), row["profile"]))
    fast_row = min(
        (row for row in results if float(row["loss"]) <= float(best_row["loss"]) + 0.2),
        key=lambda row: (float(row["seconds"]), float(row["loss"]), row["profile"]),
    )
    finalists = list(dict.fromkeys([best_row["profile"], fast_row["profile"]]))
    validate(run, data, finalists, profiles, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=sanitize_run_name)
    parser.add_argument("stage", choices=reports.CATEGORIES)
    parser.add_argument("--side", type=int, choices=(100, 150, 200), default=150)
    parser.add_argument("--panel", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cost", type=float, default=.1)
    parser.add_argument("--rho", type=float, default=.8)
    parser.add_argument("--minutes", type=float, default=0, help="Budget between profiles, 0 for unlimited")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--profiles", nargs="+", metavar="PROFILE", choices=[k for k, _, _ in factorial_profiles()])
    parser.add_argument("--sweep", action="store_true", help="Evaluate solver profiles on fit rows only")
    parser.add_argument("--gradient", action="store_true", help="Check material derivatives instead of scattering")
    args = parser.parse_args()
    if (args.sweep or args.profiles or args.full) and args.stage != "solver":
        parser.error("Sweep and profile options require solver")
    if args.gradient and args.stage != "materials":
        parser.error("--gradient requires materials")
    if args.profiles:
        args.sweep = args.full = True
        args.profiles = list(dict.fromkeys(args.profiles))
    if (min(args.panel, args.batch) < 1 or not 0 < args.rho <= 1
            or not 0 <= args.cost < np.inf or not 0 <= args.minutes < np.inf):
        parser.error("Invalid panel, batch, cost, budget or rank threshold")
    if args.stage == "validation":
        reports.audit_run(args.source, args.side)
        return
    data = prepare(args.source, args.side)
    out = data[1]
    if args.stage == "calibration":
        bias_report(data)
    elif args.gradient:
        from src.experiments.gradient_probe import probe
        probe(data)
    else:
        try:
            search(data, args)
        except TimeoutError as exc:
            print(str(exc), flush=True)
            raise SystemExit(75) from exc
    reports.publish_run(out, vars(args))


if __name__ == "__main__":
    main()
