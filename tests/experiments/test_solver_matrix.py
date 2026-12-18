"""CPU-only unit and regression tests for Phase 2 solver matrix, runner, and process control (W1-06)."""
from __future__ import annotations

import builtins
import importlib
import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.experiments import phase2, reports, runs, solver_matrix
from src.whatif import _kill_process_tree, apply_scenario_edits


def _make_pred_df(
    seed_shift: float = 0.0,
    *,
    drop_1700_tiles: int = 0,
    extra_stationary_rows: int = 0,
    err_shift_db: float = 0.0,
    drop_2850_all: bool = False,
) -> pd.DataFrame:
    """Build a synthetic 4-carrier prediction table with explicit 10 m spatial tiles and clusters."""
    rows = []
    rid = 0
    for ch_idx, ch in enumerate((6250, 1700, 1871, 2850)):
        for g in range(10):  # 10 distinct clusters per band
            for t in range(4):  # 4 distinct 10 m tiles per cluster -> 40 tiles/band
                cid = 1000 * (ch_idx + 1) + (g % 3)
                rr = g * 20 + t
                cc = g * 20 + ch_idx
                lx = -1000.0 + (cc + 0.5) * 10.0
                ly = -1000.0 + (rr + 0.5) * 10.0
                meas = -85.0 - 1.5 * g - 0.5 * t
                tile_idx = g * 4 + t
                is_miss = (
                    (drop_2850_all and ch == 2850)
                    or (ch == 1700 and tile_idx < drop_1700_tiles)
                )
                pred = float("nan") if is_miss else meas + 4.0 + err_shift_db + seed_shift * ((t % 2) - 0.5)
                pg = 0.0 if is_miss else float(10.0 ** ((pred - 15.0) / 10.0))
                n_reps = 1 + (extra_stationary_rows if (ch == 1700 and tile_idx == 0) else 0)
                for rep in range(n_reps):
                    rows.append(
                        dict(
                            row_id=f"r_{rid}",
                            cell_id=cid,
                            earfcn=ch,
                            local_x=lx,
                            local_y=ly,
                            grid_row=rr,
                            grid_col=cc,
                            block_id=f"blk_{g}",
                            group_id=f"grp_{g}",
                            split="val",
                            measured_dbm=meas,
                            predicted_dbm=pred,
                            valid=not is_miss,
                            miss_reason="no_ray_hit" if is_miss else "",
                            path_gain=pg,
                        )
                    )
                    rid += 1
    return pd.DataFrame(rows)


def test_solver_matrix_profiles_parity_and_atomic_pruning(tmp_path, monkeypatch):
    profs = list(solver_matrix.factorial_profiles())
    assert len(profs) == 188
    groups = pd.Series([g for _, g, _ in profs]).value_counts().to_dict()
    assert groups == {"reference": 4, "factorial": 44, "diagnostic": 8, "extended": 132}
    # Zero illegal edge_diffraction without diffraction, zero all-off combos
    for name, _, rt in profs:
        assert not (rt["edge_diffraction"] and not rt["diffraction"]), name
        assert any((rt["los"], rt["specular_reflection"], rt["diffuse_reflection"], rt["refraction"], rt["diffraction"]))

    csv_ref = pd.read_csv(solver_matrix.ROOT / "docs/implementation/PHASE_2_PROFILES.csv")
    assert len(csv_ref) == 188
    assert [f"rt_{p}_s42" for p, _, _ in profs] == csv_ref["run_name"].tolist()

    # Running --full then standard into the same dir must prune stale extended YAMLs
    out_dir = tmp_path / "cfgs"
    monkeypatch.setattr(sys, "argv", ["solver_matrix", "--full", "--out", str(out_dir)])
    solver_matrix.main()
    assert len(list(out_dir.glob("rt_*.yaml"))) == 188

    monkeypatch.setattr(sys, "argv", ["solver_matrix", "--out", str(out_dir)])
    solver_matrix.main()
    assert len(list(out_dir.glob("rt_*.yaml"))) == 56
    assert len(pd.read_csv(out_dir / "profiles.csv")) == 56


def test_phase2_cpu_import_without_gpu_packages(monkeypatch):
    blocked = {"mitsuba", "sionna", "drjit"}
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError(f"Blocked GPU module {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for mod in ("src.experiments.solver_matrix", "src.experiments.phase2", "src.experiments.phase2_gui"):
        importlib.reload(importlib.import_module(mod))


def test_trace_validates_before_writing_meta_and_prevents_cache_poison(tmp_path, monkeypatch):
    calls = {"n": 0}

    def bad_then_good_tracer(local, group, ch, path, batch, rt, **kwargs):
        calls["n"] += 1
        arr = np.array([np.nan]) if calls["n"] == 1 else np.array([1e-9])
        np.save(path, arr)
        return arr

    monkeypatch.setattr("src.simulator._trace_earfcn_in_subprocess", bad_then_good_tracer)
    cfg = {"scene": {"building_scattering_coefficient": 0.4}, "ray_tracing": {"seed": 42}}
    cells = pd.DataFrame([dict(cell_id=101, channel_number=6250)])

    with pytest.raises(ValueError, match="Invalid gains for 6250"):
        phase2.trace(cfg, tmp_path / "tr", cells, {"seed": 42}, {}, 8)
    assert not (tmp_path / "tr" / "pg_6250.json").exists()
    assert not (tmp_path / "tr" / "pg_6250.npy").exists()

    pg, manifest, stats = phase2.trace(cfg, tmp_path / "tr", cells, {"seed": 42}, {}, 8)
    assert calls["n"] == 2
    assert (tmp_path / "tr" / "pg_6250.json").exists()
    assert len(pg[6250]) == 1 and len(manifest) == 1

    # Third call hits valid cache without re-running tracer
    phase2.trace(cfg, tmp_path / "tr", cells, {"seed": 42}, {}, 8)
    assert calls["n"] == 2


def test_diagnostics_and_compare_use_link_tiles_and_handle_edge_cases():
    # Empty DataFrame does not raise KeyError
    empty_diag = phase2.diagnostics(pd.DataFrame())
    assert empty_diag.empty and empty_diag.index.name == "earfcn"

    with pytest.raises(ValueError, match="Different evaluation rows"):
        phase2.compare(pd.DataFrame(), pd.DataFrame())

    # Stationary stop inflation on tile 0 must NOT inflate tile count or change link-tile metrics
    base_df = _make_pred_df()
    inflated_df = _make_pred_df(extra_stationary_rows=200)
    d_base = phase2.diagnostics(base_df, primary_unit="link_tile")
    d_infl = phase2.diagnostics(inflated_df, primary_unit="link_tile")
    assert d_base.loc[1700, "n"] == 40
    assert d_infl.loc[1700, "n"] == 40
    assert d_base.loc[1700, "mae"] == pytest.approx(d_infl.loc[1700, "mae"], abs=1e-9)

    # Custom simulated floor marks predictions below floor as invalid
    custom_cfg = {"validation": {"min_simulated_rsrp_dbm": -75.0}}
    d_strict = phase2.diagnostics(base_df, cfg=custom_cfg, primary_unit="link_tile")
    assert (d_strict["support"] < 100.0).all()

    # Zero-valid carrier produces NaN mae (not silently skipped in skipna=False mean)
    dropped = _make_pred_df(drop_2850_all=True)
    d_drop = phase2.diagnostics(dropped, primary_unit="link_tile")
    assert d_drop.loc[2850, "support"] == 0.0
    assert np.isnan(d_drop.loc[2850, "mae"])
    assert np.isnan(d_drop.drop(columns="n").mean(skipna=False)["mae"])


def test_validate_enforces_link_tile_support_guard_and_retains_A_on_error(tmp_path):
    cfg = {"rf": {"earfcns": [6250, 1700, 1871, 2850]}, "validation": {"min_simulated_rsrp_dbm": -135.0}}
    profiles = {k: rt for k, _, rt in solver_matrix.factorial_profiles()}

    # Case 1: Candidate drops 3/40 (7.5 pp) tiles on EARFCN 1700 -> MUST FAIL link-tile support guard
    # even though 200 stationary rows on tile 0 would have distorted raw-row statistics.
    def run_guard_fail(name, seed=42, validation=True):
        shift = {42: 0.0, 101: 0.02, 202: -0.02}[seed]
        if name == "A":
            return {"seconds": 100.0}, _make_pred_df(seed_shift=shift, extra_stationary_rows=200)
        return {"seconds": 80.0}, _make_pred_df(
            seed_shift=shift, err_shift_db=-2.0, drop_1700_tiles=3, extra_stationary_rows=200
        )

    dest1 = tmp_path / "v1"
    dest1.mkdir()
    phase2.validate(run_guard_fail, (cfg,), "C_111100", profiles, dest1)
    prof1 = yaml.safe_load((dest1 / "provisional_profile.yaml").read_text())
    assert prof1["primary_unit"] == "link_tile"
    assert prof1["validated_advantage"] is False
    assert prof1["profile"] == "A"
    paired_42 = json.loads((dest1 / "paired_C_111100_42.json").read_text())
    assert paired_42["primary_unit"] == "link_tile"
    assert paired_42["support_guard"]["passed"] is False

    # Case 2: Candidate drops all 2850 tiles -> compare() raises ValueError, validate() catches & retains A
    def run_empty_band(name, seed=42, validation=True):
        if name == "A":
            return {"seconds": 100.0}, _make_pred_df()
        return {"seconds": 80.0}, _make_pred_df(drop_2850_all=True)

    dest2 = tmp_path / "v2"
    dest2.mkdir()
    phase2.validate(run_empty_band, (cfg,), "C_111100", profiles, dest2)
    prof2 = yaml.safe_load((dest2 / "provisional_profile.yaml").read_text())
    assert prof2["validated_advantage"] is False
    assert prof2["profile"] == "A"
    assert "C_111100" in prof2["rejected_reasons"]

    # Case 3: Two passing finalists within 0.2 dB paired validation MAE -> faster finalist wins (DEC-004)
    def run_two_finalists(name, seed=42, validation=True):
        shift = {42: 0.0, 101: 0.01, 202: -0.01}[seed]
        if name == "A":
            return {"seconds": 100.0}, _make_pred_df(seed_shift=shift)
        if name == "C_111110":
            return {"seconds": 130.0}, _make_pred_df(seed_shift=shift, err_shift_db=-1.6)
        if name == "C_111100":
            return {"seconds": 90.0}, _make_pred_df(seed_shift=shift, err_shift_db=-1.5)
        raise AssertionError(name)

    dest3 = tmp_path / "v3"
    dest3.mkdir()
    phase2.validate(run_two_finalists, (cfg,), ["C_111110", "C_111100"], profiles, dest3)
    prof3 = yaml.safe_load((dest3 / "provisional_profile.yaml").read_text())
    assert prof3["validated_advantage"] is True
    assert prof3["profile"] == "C_111100"  # 0.10 dB <= 0.20 dB gap, 90 s < 130 s


def test_study_key_resume_invariance_numeric_trace_and_zero_seconds(tmp_path, monkeypatch):
    opts_a = dict(source="demo", stage="solver", side=150, panel=2, batch=8, cost=0.1, rho=0.8, minutes=60.0, full=False, profiles=None, sweep=False, gradient=False)
    opts_b = {**opts_a, "minutes": 120.0, "batch": 4}
    opts_c = {**opts_a, "minutes": 0}
    assert reports.study_key(opts_a) == reports.study_key(opts_b) == reports.study_key(opts_c)

    # Numeric-only trace ID must not duplicate rows on resume, and ref["seconds"]==0 must not divide by zero
    out = tmp_path / ("a" * 16)
    out.mkdir()
    args = Namespace(source="demo", stage="solver", side=150, panel=2, batch=8, cost=0.1, rho=0.8,
                     minutes=0.0, full=False, profiles=["A", "B"], sweep=True, gradient=False)
    calls = []

    def fake_measure(data, name, settings, seed, rays, count, batch, scene=None, validation=False):
        calls.append(name)
        return (
            dict(
                profile=name,
                seed=seed,
                subset="fit",
                panel=bool(rays),
                tx=2,
                trace="00001234567890123456" if name == "A" else "00001234567890123457",
                **phase2.rt_without_seed({**settings, "seed": seed}),
                seconds=0.0,
                retries=0,
                device_peak_mib=None,
                support=80.0,
                mae=10.0,
                bias=0.0,
                rmse=11.0,
                r=0.7,
                centered_mae=9.5,
                loss=12.0,
            ),
            None,
        )

    monkeypatch.setattr(phase2, "measure", fake_measure)
    phase2.search(({}, out), args)
    # Resume with different minutes/batch -> same dest, zero duplicate rows
    args_resume = Namespace(**{**vars(args), "minutes": 45.0, "batch": 4})
    phase2.search(({}, out), args_resume)
    dest = out / reports.study_key(vars(args))
    ledger = pd.read_csv(dest / "solver_matrix.csv", dtype={"trace": str})
    assert len(ledger) == 2
    assert set(ledger["trace"]) == {"00001234567890123456", "00001234567890123457"}


def test_search_proxy_breaks_early_and_falls_back_on_reversed_ranks(tmp_path, monkeypatch):
    out = tmp_path / ("b" * 16)
    out.mkdir()
    cfg = {"rf": {"earfcns": [6250, 1700, 1871, 2850]}, "validation": {"min_simulated_rsrp_dbm": -135.0}}

    # Verify PROXY_ANCHORS has no edge_diffraction duplicates
    assert "A_111010" not in phase2.PROXY_ANCHORS
    assert "B_111010" not in phase2.PROXY_ANCHORS
    assert len(phase2.PROXY_ANCHORS) == 10

    # 1. When 250k matches full order perfectly, loop breaks and NEVER runs 500k or 1M
    seen_proxy_rays = set()
    anchor_rank = {name: float(i + 1) for i, name in enumerate(phase2.PROXY_ANCHORS)}

    def measure_perfect_250k(data, name, settings, seed, rays, count, batch, scene=None, validation=False):
        if rays:
            seen_proxy_rays.add(rays)
        loss = anchor_rank.get(name, 20.0 if name[0] in "AC" else 25.0)
        return (
            dict(
                profile=name, seed=seed, subset="val" if validation else "fit",
                panel=bool(rays), tx=8 if rays else 237, trace=f"t_{name}_{rays}_{seed}",
                **phase2.rt_without_seed({**settings, "seed": seed}),
                seconds=0.0, retries=0, device_peak_mib=None,
                support=80.0, mae=10.0, bias=0.0, rmse=11.0, r=0.7, centered_mae=9.5, loss=loss,
            ),
            _make_pred_df(),
        )

    monkeypatch.setattr(phase2, "measure", measure_perfect_250k)
    monkeypatch.setattr(phase2, "validate", lambda *a, **kw: None)
    args = Namespace(source="demo", stage="solver", side=150, panel=2, batch=8, cost=0.1, rho=0.8,
                     minutes=0.0, full=False, profiles=None, sweep=False, gradient=False)
    phase2.search((cfg, out), args)
    assert seen_proxy_rays == {250_000}

    # 2. When proxy ranks are reversed across all ray counts, falls back to native (rank.json records negative rho)
    out2 = tmp_path / ("c" * 16)
    out2.mkdir()
    native_seen = []

    def measure_reversed(data, name, settings, seed, rays, count, batch, scene=None, validation=False):
        base = anchor_rank.get(name, 15.0)
        loss = (20.0 - base) if rays else base
        if not rays:
            native_seen.append(name)
        return (
            dict(
                profile=name, seed=seed, subset="val" if validation else "fit",
                panel=bool(rays), tx=8 if rays else 237, trace=f"r_{name}_{rays}_{seed}",
                **phase2.rt_without_seed({**settings, "seed": seed}),
                seconds=1.0, retries=0, device_peak_mib=None,
                support=80.0, mae=10.0, bias=0.0, rmse=11.0, r=0.7, centered_mae=9.5, loss=loss,
            ),
            _make_pred_df(),
        )

    monkeypatch.setattr(phase2, "measure", measure_reversed)
    phase2.search((cfg, out2), args)
    rank_data = json.loads((out2 / reports.study_key(vars(args)) / "rank.json").read_text())
    assert all(v < 0 for v in rank_data.values())
    assert "C_111100" in native_seen  # fell back to native pool including C/D profiles


def test_pause_and_budget_exit_codes(tmp_path, monkeypatch):
    out = tmp_path / ("d" * 16)
    out.mkdir()
    pause_file = tmp_path / ".pause"
    pause_file.touch()
    monkeypatch.setenv("VDT_PHASE2_PAUSE", str(pause_file))
    args = Namespace(source="demo", stage="solver", side=150, panel=2, batch=8, cost=0.1, rho=0.8,
                     minutes=0.0, full=False, profiles=["A"], sweep=True, gradient=False)
    with pytest.raises(SystemExit) as exc:
        phase2.search(({}, out), args)
    assert exc.value.code == 76
    # Empty ledger must not leave a broken empty CSV
    assert not (out / reports.study_key(vars(args)) / "solver_matrix.csv").exists()


def test_whatif_360_azimuth_wrap_and_posix_process_tree_kill(tmp_path):
    # eNB 460 regression: raw azimuth_deg == 360.0 must NOT be flagged as geometry_changed on noop
    base_manifest = pd.DataFrame([
        dict(
            cell_id=117766, enb_id=460, earfcn=6250,
            rs_power_dbm=15.2, azimuth_deg=360.0,
            electrical_tilt_deg=11.0, mechanical_tilt_deg=0.0,
            height_m=31.0, terrain_z=200.0, local_x=0.0, local_y=0.0,
        )
    ])
    bounds = dict(rs_power_dbm=2.0, azimuth_deg=25.0, electrical_tilt_deg=2.0, height_m=2.0)
    _, rep = apply_scenario_edits(base_manifest, {"name": "noop", "edits": []}, bounds)
    assert rep["geometry_changed_count"] == 0
    assert rep["modified_cells_count"] == 0

    # POSIX process-group kill must terminate grandchild holding stdout open
    if sys.platform != "win32":
        script = (
            "import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print('READY', flush=True); time.sleep(30)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        t0 = time.monotonic()
        _kill_process_tree(proc.pid)
        proc.wait(timeout=3.0)
        rest = proc.stdout.read()
        elapsed = time.monotonic() - t0
        assert rest == ""
        assert elapsed < 2.0


def test_prepare_filters_eligible_matching_audit_and_rejects_missing_run(tmp_path, monkeypatch):
    monkeypatch.setenv("VDT_CONFIG", str(tmp_path / "poison.yaml"))
    monkeypatch.setattr(phase2, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Prepared run 'missing_run' not found"):
        phase2.prepare("missing_run", 150)

    # _filter_eligible_scanner matches reports.audit_run eligibility filter identically
    cfg = {"validation": {"min_measured_rsrp_dbm": -125.0, "exclude_indoor_gnss": True}}
    df = pd.DataFrame([
        dict(in_2km=True, in_sim_cells=True, rsrp_dbm=-90.0, is_indoor_gnss=False),
        dict(in_2km=False, in_sim_cells=True, rsrp_dbm=-90.0, is_indoor_gnss=False),
        dict(in_2km=True, in_sim_cells=True, rsrp_dbm=-130.0, is_indoor_gnss=False),
        dict(in_2km=True, in_sim_cells=True, rsrp_dbm=-90.0, is_indoor_gnss=True),
    ])
    filtered = phase2._filter_eligible_scanner(df, cfg)
    assert len(filtered) == 1


def test_pause_phase2_rejects_when_job_cancelled(tmp_path):
    import ast
    import asyncio
    import threading

    # Load real src/app.py definitions without triggering module-level `app = create_app()` on CPU hosts
    app_path = solver_matrix.ROOT / "src/app.py"
    src_text = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(app_path))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare))
    ]
    ns = {"__file__": str(app_path), "__name__": "src._test_app_ns", "__package__": "src"}
    exec(compile(tree, str(app_path), "exec"), ns)

    def fake_init(self, cfg=None):
        self.cfg = cfg or {"paths": {"web_dir": solver_matrix.ROOT / "web", "runs_dir": tmp_path / "runs"}}
        self.lock = threading.Lock()
        self.job_lock = threading.Lock()
        self.job_proc = None
        self.job_cancelled = True
        self.pause_file = tmp_path / ".pause-test"
        self.area_job = {
            "status": "running",
            "phase2": {"stage": "solver", "gradient": False},
            "error": "Stopping job...",
        }

    ns["AppState"].__init__ = fake_init
    api_app = ns["create_app"]({"paths": {"web_dir": solver_matrix.ROOT / "web", "runs_dir": tmp_path / "runs"}})

    messages = []

    async def send(event):
        messages.append(event)

    async def receive():
        return {"type": "http.request", "body": b"{}"}

    scope = dict(
        asgi={"spec_version": "2.4"},
        type="http",
        method="POST",
        path="/api/phase2/pause",
        headers=[(b"content-type", b"application/json")],
        query_string=b"",
        scheme="http",
        root_path="",
        http_version="1.1",
        server=("localhost", 80),
    )
    asyncio.run(api_app(scope, receive, send))
    assert messages[0]["status"] == 409
    assert not (tmp_path / ".pause-test").exists()
    assert 'start_new_session=(sys.platform != "win32")' in src_text

