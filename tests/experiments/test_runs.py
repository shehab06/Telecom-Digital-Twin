"""Unit, isolation, crash-recovery, and cache-identity tests for W1-03 (runs & worker isolation)."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import list_saved_runs, load_config
from src.experiments.runs import (
    MANIFEST_REQUIRED_FIELDS,
    MANIFEST_SCHEMA_VERSION,
    TrialContext,
    TrialSpec,
    append_event,
    atomic_save_npy,
    atomic_write_json,
    atomic_write_text,
    atomic_write_yaml,
    can_reuse_completed,
    compute_cache_identity,
    compute_code_digest,
    create_trial,
    hash_cell_table,
    read_events,
    stage_self_contained_processed,
    stage_self_contained_scene,
    verify_build_paths_consistency,
)
from src.simulator import _trace_earfcn_in_subprocess, build_worker_env


def _make_sample_cells_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "enb_id": 416,
                "sector_id": 1,
                "cell_id": 1001,
                "pci": 10,
                "channel_number": 6250,
                "local_x": 10.0,
                "local_y": 20.0,
                "in_2km": True,
                "azimuth_deg": 90.0,
                "height_m": 25.0,
                "terrain_z": 180.0,
                "tx_z_m": 205.0,
                "electrical_tilt_deg": 4.0,
                "mechanical_tilt_deg": 2.0,
                "total_tilt_deg": 6.0,
                "rs_power_dbm": 15.2,
            },
            {
                "enb_id": 416,
                "sector_id": 2,
                "cell_id": 1002,
                "pci": 11,
                "channel_number": 6250,
                "local_x": -15.0,
                "local_y": 35.0,
                "in_2km": True,
                "azimuth_deg": 210.0,
                "height_m": 25.0,
                "terrain_z": 180.0,
                "tx_z_m": 205.0,
                "electrical_tilt_deg": 5.0,
                "mechanical_tilt_deg": 2.0,
                "total_tilt_deg": 7.0,
                "rs_power_dbm": 15.2,
            },
        ]
    )


def _make_fake_scene_and_processed(base_dir: Path) -> tuple[Path, Path]:
    scene_dir = base_dir / "src_scene"
    proc_dir = base_dir / "src_processed"
    scene_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    (scene_dir / "scene.xml").write_text('<scene version="2.1.0"></scene>\n', encoding="utf-8")
    (scene_dir / "terrain.ply").write_bytes(b"ply\nterrain-v1\n")
    (scene_dir / "buildings.ply").write_bytes(b"ply\nbuildings-v1\n")
    (scene_dir / "meas_2km.ply").write_bytes(b"ply\nmeas-v1\n")

    cells_df = _make_sample_cells_df()
    cells_df.to_parquet(proc_dir / "opA_cells_4km.parquet", index=False)
    np.save(proc_dir / "outdoor_mask_2km.npy", np.ones((4, 4), dtype=bool))
    (proc_dir / "raster_meta.json").write_text('{"shape": [4, 4]}\n', encoding="utf-8")
    return scene_dir, proc_dir


def test_cpu_only_import_blocks_gpu_libraries() -> None:
    """Importing src.simulator and src.experiments.runs must succeed when GPU libs are blocked."""
    probe = r"""
import importlib.abc
import sys

BLOCKED = ("mitsuba", "sionna", "drjit")

class _BlockGPU(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED:
            raise ImportError(f"Blocked GPU library in CPU smoke test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockGPU())

import src.simulator as sim
import src.experiments.runs as runs

assert hasattr(sim, "auto_batch_size_for_grid")
assert hasattr(sim, "build_worker_env")
assert hasattr(sim, "_trace_earfcn_in_subprocess")
assert hasattr(runs, "create_trial")
assert hasattr(runs, "compute_cache_identity")

for mod in list(sys.modules):
    assert mod.split(".")[0] not in BLOCKED, f"Unexpected GPU module loaded: {mod}"
print("CPU_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CPU_IMPORT_OK" in proc.stdout


def test_build_worker_env_blocks_poisoned_env(tmp_path: Path) -> None:
    """Poisoned parent VDT_* env vars cannot leak into experiment worker env."""
    snap = tmp_path / "trial_a" / "config_snapshot.yaml"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text("ray_tracing:\n  seed: 42\n", encoding="utf-8")

    poisoned = {
        "PATH": os.environ.get("PATH", ""),
        "VDT_CONFIG": "/stale/wrong.yaml",
        "VDT_RUN_NAME": "stale_parent_run",
        "VDT_BATCH_SIZE": "999",
    }

    # Experiment mode with run_name set: overrides VDT_CONFIG & VDT_RUN_NAME, clears VDT_BATCH_SIZE
    cfg_named = {
        "run_name": "exp_clean_01",
        "paths": {
            "outputs_dir": snap.parent,
            "config_snapshot_yaml": snap,
        },
    }
    env_named = build_worker_env(
        cfg_named,
        snap.parent / "pg.npy",
        explicit_config_path=snap,
        experiment_mode=True,
        base_env=poisoned,
    )
    assert env_named["VDT_CONFIG"] == str(snap.resolve())
    assert env_named["VDT_RUN_NAME"] == "exp_clean_01"
    assert "VDT_BATCH_SIZE" not in env_named

    # Experiment mode with run_name=None: explicitly pops stale VDT_RUN_NAME
    cfg_unnamed = {
        "run_name": None,
        "paths": {
            "outputs_dir": snap.parent,
            "config_snapshot_yaml": snap,
        },
    }
    env_unnamed = build_worker_env(
        cfg_unnamed,
        snap.parent / "pg.npy",
        experiment_mode=True,
        base_env=poisoned,
    )
    assert env_unnamed["VDT_CONFIG"] == str(snap.resolve())
    assert "VDT_RUN_NAME" not in env_unnamed
    assert "VDT_BATCH_SIZE" not in env_unnamed

    # Legacy mode: resolves config_snapshot_yaml (fixing old missing "run_dir" key) and pops stale VDT_RUN_NAME
    legacy_env_no_cfg = {
        "PATH": os.environ.get("PATH", ""),
        "VDT_RUN_NAME": "stale_parent_run",
        "VDT_BATCH_SIZE": "12",
    }
    env_legacy = build_worker_env(
        cfg_unnamed,
        tmp_path / "other" / "pg.npy",
        experiment_mode=False,
        base_env=legacy_env_no_cfg,
    )
    assert env_legacy["VDT_CONFIG"] == str(snap.resolve())
    assert "VDT_RUN_NAME" not in env_legacy
    assert env_legacy["VDT_BATCH_SIZE"] == "12"


def test_subprocess_worker_loads_explicit_config_and_rt_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actual child process loader reads --worker-config and --rt-overrides under poisoned parent env."""
    scene_dir, proc_dir = _make_fake_scene_and_processed(tmp_path)
    runs_root = tmp_path / "runs"

    # Nested eval inside a campaign verifies --worker-config works for nested evals too
    spec = TrialSpec(
        run_id="camp_01",
        parent_id="camp_01",
        eval_id="eval_007",
        runs_root=runs_root,
        rt_overrides={"samples_per_tx": 123456, "max_depth": 3, "seed": 77},
        scene_overrides={"building_scattering_coefficient": 0.77},
        custom_scene_dir=scene_dir,
        custom_processed_dir=proc_dir,
        cells_df=_make_sample_cells_df(),
        rt_seed=77,
    )
    ctx = create_trial(spec)
    assert ctx.config_snapshot_path == runs_root / "camp_01" / "experiment" / "evals" / "eval_007" / "config_snapshot.yaml"

    # Poison parent process env
    monkeypatch.setenv("VDT_CONFIG", "/nonexistent/poisoned.yaml")
    monkeypatch.setenv("VDT_RUN_NAME", "poison_run")
    monkeypatch.setenv("VDT_BATCH_SIZE", "999")

    child_env = ctx.build_worker_env(ctx.experiment_dir / "pg.npy")
    assert child_env["VDT_CONFIG"] == str(ctx.config_snapshot_path.resolve())
    assert child_env["VDT_RUN_NAME"] == "camp_01"
    assert "VDT_BATCH_SIZE" not in child_env

    # Launch an actual child Python process that parses simulator CLI args and calls load_config(args.worker_config)
    rt_overrides_cli = {"max_depth": 2, "seed": 99}
    child_code = r"""
import json, os, sys
from src.config import load_config
from src.simulator import _parse_args

args = _parse_args()
cfg = load_config(config_path=args.worker_config)
overrides = json.loads(args.rt_overrides) if args.rt_overrides else {}
merged_rt = dict(cfg["ray_tracing"])
merged_rt.update(overrides)
print(json.dumps({
    "worker_config": str(args.worker_config),
    "loaded_config_file": str(cfg["paths"]["config_file"]),
    "run_name": cfg["run_name"],
    "building_scattering_coefficient": cfg["scene"]["building_scattering_coefficient"],
    "samples_per_tx": merged_rt["samples_per_tx"],
    "max_depth": merged_rt["max_depth"],
    "seed": merged_rt["seed"],
    "batch_size": args.batch_size,
    "env_vdt_batch_size": os.environ.get("VDT_BATCH_SIZE"),
    "env_vdt_config": os.environ.get("VDT_CONFIG"),
    "env_vdt_run_name": os.environ.get("VDT_RUN_NAME"),
}))
"""
    cmd = [
        sys.executable,
        "-c",
        child_code,
        "--worker-earfcn",
        "6250",
        "--worker-cells",
        str(tmp_path / "dummy.parquet"),
        "--worker-out",
        str(tmp_path / "dummy.npy"),
        "--worker-config",
        str(ctx.config_snapshot_path),
        "--batch-size",
        "2",
        "--rt-overrides",
        json.dumps(rt_overrides_cli),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=child_env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["loaded_config_file"] == str(ctx.config_snapshot_path.resolve())
    assert payload["run_name"] == "camp_01"
    assert payload["building_scattering_coefficient"] == pytest.approx(0.77)
    assert payload["samples_per_tx"] == 123456
    assert payload["max_depth"] == 2
    assert payload["seed"] == 99
    assert payload["batch_size"] == 2
    assert payload["env_vdt_batch_size"] is None
    assert payload["env_vdt_config"] == str(ctx.config_snapshot_path.resolve())
    assert payload["env_vdt_run_name"] == "camp_01"


def test_trace_earfcn_subprocess_passes_worker_config_and_tracks_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_trace_earfcn_in_subprocess passes --worker-config, clean env, and counts adaptive retries."""
    snap = tmp_path / "config_snapshot.yaml"
    snap.write_text("ray_tracing:\n  seed: 42\n", encoding="utf-8")
    cfg = {
        "run_name": "exp_retry_test",
        "paths": {"outputs_dir": tmp_path, "config_snapshot_yaml": snap},
    }
    sub_df = _make_sample_cells_df()
    pg_path = tmp_path / "path_gain_earfcn_6250.npy"

    monkeypatch.setenv("VDT_CONFIG", "/stale/bad.yaml")
    monkeypatch.setenv("VDT_RUN_NAME", "stale_name")
    monkeypatch.setenv("VDT_BATCH_SIZE", "999")

    observed_calls: list[dict[str, Any]] = []

    def _fake_run(cmd: list[str], env: dict[str, str] | None = None, check: bool = False) -> Any:
        observed_calls.append({"cmd": list(cmd), "env": dict(env or {})})
        out_idx = cmd.index("--worker-out") + 1
        batch_idx = cmd.index("--batch-size") + 1
        n_cells = int(cmd[batch_idx])
        # First call (2 cells) simulates an OptiX crash -> forces adaptive split into 1 + 1
        if len(observed_calls) == 1:
            return subprocess.CompletedProcess(cmd, returncode=1)
        arr = np.full((n_cells, 4, 4), 1e-10, dtype=np.float32)
        atomic_save_npy(Path(cmd[out_idx]), arr)
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr("src.simulator.subprocess.run", _fake_run)
    retries = [0]
    pg = _trace_earfcn_in_subprocess(
        cfg,
        sub_df,
        6250,
        pg_path,
        batch_size=2,
        rt_overrides={"max_depth": 3},
        explicit_config_path=snap,
        experiment_mode=True,
        retry_counter=retries,
    )
    assert pg.shape == (2, 4, 4)
    assert pg_path.exists()
    assert retries[0] == 1
    assert len(observed_calls) == 3  # 1 failed 2-cell call + 2 split 1-cell calls
    for call in observed_calls:
        assert "--worker-config" in call["cmd"]
        assert call["cmd"][call["cmd"].index("--worker-config") + 1] == str(snap.resolve())
        assert "--rt-overrides" in call["cmd"]
        assert call["env"]["VDT_CONFIG"] == str(snap.resolve())
        assert call["env"]["VDT_RUN_NAME"] == "exp_retry_test"
        assert "VDT_BATCH_SIZE" not in call["env"]


def test_atomic_io_and_npy_no_double_extension_and_torn_events(tmp_path: Path) -> None:
    """Atomic writes leave no temp files, atomic_save_npy creates exact .npy, and read_events tolerates torn tail."""
    txt_path = tmp_path / "note.txt"
    atomic_write_text(txt_path, "hello\n")
    assert txt_path.read_text(encoding="utf-8") == "hello\n"

    js_path = tmp_path / "data.json"
    atomic_write_json(js_path, {"a": 1, "b": None})
    assert json.loads(js_path.read_text(encoding="utf-8")) == {"a": 1, "b": None}

    yml_path = tmp_path / "snap.yaml"
    atomic_write_yaml(yml_path, {"domain": {"cell_size_m": 10.0}, "ray_tracing": {"seed": 42}})
    assert yaml.safe_load(yml_path.read_text(encoding="utf-8"))["ray_tracing"]["seed"] == 42

    npy_dir = tmp_path / "npy_test"
    npy_path = npy_dir / "path_gain.npy"
    expected = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    atomic_save_npy(npy_path, expected)
    assert npy_path.exists()
    np.testing.assert_array_equal(np.load(npy_path), expected)
    # No .tmp or .tmp.npy files left behind
    assert [p.name for p in npy_dir.iterdir()] == ["path_gain.npy"]

    # Events JSONL: tolerate truncated trailing line after simulated worker crash
    ev_path = tmp_path / "events.jsonl"
    append_event(ev_path, {"event": "start", "step": 0})
    append_event(ev_path, {"event": "trace_done", "step": 1})
    with ev_path.open("a", encoding="utf-8") as f:
        f.write('{"event": "partial_crash", "step": ')  # torn tail without closing brace/newline
    recovered = read_events(ev_path)
    assert len(recovered) == 2
    assert [e["event"] for e in recovered] == ["start", "trace_done"]

    # Corrupt interior line must raise ValueError
    bad_ev = tmp_path / "bad_events.jsonl"
    bad_ev.write_text('{"ok": 1}\n{corrupt interior\n{"ok": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL"):
        read_events(bad_ev)


def test_manifest_v1_schema_complete(tmp_path: Path) -> None:
    """Manifest v1 persists all 22 required fields + chunk_retries with peak_vram_mib=None when unknown."""
    scene_dir, proc_dir = _make_fake_scene_and_processed(tmp_path)
    ctx = create_trial(
        TrialSpec(
            run_id="manifest_schema_check",
            runs_root=tmp_path / "runs",
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=_make_sample_cells_df(),
            material_vector={"buildings_mat": [5.31, 0.0326, 0.4], "terrain_mat": [3.0, 0.00015, 0.0]},
            rt_seed=42,
            optimizer_seed=123,
            batch_size=16,
            loop_mode="evaluated",
        )
    )
    ctx.record_trace_call(n=3, chunk_retries=2)
    ctx.finalize("COMPLETED", reason="ok")

    on_disk = json.loads(ctx.manifest_path.read_text(encoding="utf-8"))
    assert set(on_disk.keys()) == set(MANIFEST_REQUIRED_FIELDS)
    assert on_disk["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert on_disk["run_id"] == "manifest_schema_check"
    assert on_disk["parent_id"] is None
    assert on_disk["peak_vram_mib"] is None
    assert on_disk["trace_calls"] == 3
    assert on_disk["chunk_retries"] == 2
    assert on_disk["status"] == "COMPLETED"
    assert on_disk["reason"] == "ok"
    assert isinstance(on_disk["duration_s"], float) and on_disk["duration_s"] >= 0.0
    assert on_disk["rt_seed"] == 42
    assert on_disk["optimizer_seed"] == 123
    assert isinstance(on_disk["versions"], dict) and "python" in on_disk["versions"]
    assert on_disk["resolved_settings"]["cache_identity"] == ctx.identity


def test_cache_identity_invalidation_and_reuse(tmp_path: Path) -> None:
    """Changed material, seed, rt_overrides, mesh, TX order, or code invalidates cache; docs edit does not."""
    scene_dir, proc_dir = _make_fake_scene_and_processed(tmp_path)
    cells_df = _make_sample_cells_df()
    runs_root = tmp_path / "runs"

    base_spec = TrialSpec(
        run_id="cache_base",
        runs_root=runs_root,
        custom_scene_dir=scene_dir,
        custom_processed_dir=proc_dir,
        cells_df=cells_df,
        material_vector=[5.31, 0.0326, 0.4],
        rt_seed=42,
        batch_size=16,
        split_hash="split-hash-v1",
    )
    base_ctx = create_trial(base_spec)
    base_ctx.finalize("COMPLETED")
    assert can_reuse_completed(base_ctx.run_dir, base_ctx.identity) is True

    # Explicit resume with identical identity succeeds without overwriting
    resumed = create_trial(
        TrialSpec(
            run_id="cache_base",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
            material_vector=[5.31, 0.0326, 0.4],
            rt_seed=42,
            batch_size=16,
            split_hash="split-hash-v1",
            resume_if_completed=True,
        )
    )
    assert resumed.reused is True
    assert resumed.identity == base_ctx.identity

    # Colliding run_id without resume_if_completed raises FileExistsError
    with pytest.raises(FileExistsError):
        create_trial(base_spec)

    # 1) Changed material invalidates identity & blocks reuse
    mat_ctx = create_trial(
        TrialSpec(
            run_id="cache_mat",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
            material_vector=[6.0, 0.05, 0.5],
            rt_seed=42,
            batch_size=16,
            split_hash="split-hash-v1",
        )
    )
    assert mat_ctx.identity != base_ctx.identity
    assert can_reuse_completed(base_ctx.run_dir, mat_ctx.identity) is False

    # 2) Changed rt_seed invalidates identity
    seed_ctx = create_trial(
        TrialSpec(
            run_id="cache_seed",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
            material_vector=[5.31, 0.0326, 0.4],
            rt_seed=101,
            batch_size=16,
            split_hash="split-hash-v1",
        )
    )
    assert seed_ctx.identity != base_ctx.identity
    assert can_reuse_completed(base_ctx.run_dir, seed_ctx.identity) is False

    # 3) Change the effective depth even when the default profile changes.
    baseline = yaml.safe_load(base_ctx.config_snapshot_path.read_text(encoding="utf-8"))
    rt_ctx = create_trial(
        TrialSpec(
            run_id="cache_rt",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
            material_vector=[5.31, 0.0326, 0.4],
            rt_overrides={"max_depth": baseline["ray_tracing"]["max_depth"] + 1},
            rt_seed=42,
            batch_size=16,
            split_hash="split-hash-v1",
        )
    )
    assert rt_ctx.identity != base_ctx.identity
    assert can_reuse_completed(base_ctx.run_dir, rt_ctx.identity) is False

    # 4) Reordered cell table invalidates cell_table_hash & identity (order-sensitive)
    reordered_df = cells_df.iloc[::-1].reset_index(drop=True)
    assert hash_cell_table(reordered_df) != hash_cell_table(cells_df)
    order_ctx = create_trial(
        TrialSpec(
            run_id="cache_order",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=reordered_df,
            material_vector=[5.31, 0.0326, 0.4],
            rt_seed=42,
            batch_size=16,
            split_hash="split-hash-v1",
        )
    )
    assert order_ctx.identity != base_ctx.identity
    assert can_reuse_completed(base_ctx.run_dir, order_ctx.identity) is False

    # 5) Changed mesh file invalidates scene_hashes & identity
    scene_dir_v2 = tmp_path / "src_scene_v2"
    shutil.copytree(scene_dir, scene_dir_v2)
    (scene_dir_v2 / "buildings.ply").write_bytes(b"ply\nbuildings-v2-modified\n")
    mesh_ctx = create_trial(
        TrialSpec(
            run_id="cache_mesh",
            runs_root=runs_root,
            custom_scene_dir=scene_dir_v2,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
            material_vector=[5.31, 0.0326, 0.4],
            rt_seed=42,
            batch_size=16,
            split_hash="split-hash-v1",
        )
    )
    assert mesh_ctx.identity != base_ctx.identity
    assert can_reuse_completed(base_ctx.run_dir, mesh_ctx.identity) is False

    # Attempt to resume base_ctx with a different seed must fail with FileExistsError
    with pytest.raises(FileExistsError):
        create_trial(
            TrialSpec(
                run_id="cache_base",
                runs_root=runs_root,
                custom_scene_dir=scene_dir,
                custom_processed_dir=proc_dir,
                cells_df=cells_df,
                material_vector=[5.31, 0.0326, 0.4],
                rt_seed=999,
                batch_size=16,
                split_hash="split-hash-v1",
                resume_if_completed=True,
            )
        )

    # 6) Code digest ignores docs/ edits but changes on src/ or config/ edits
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "src").mkdir(parents=True)
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "docs").mkdir(parents=True)
    (fake_repo / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (fake_repo / "config" / "default.yaml").write_text("seed: 42\n", encoding="utf-8")
    (fake_repo / "docs" / "notes.md").write_text("v1\n", encoding="utf-8")

    d1 = compute_code_digest(fake_repo)
    (fake_repo / "docs" / "notes.md").write_text("v2 edited docs\n", encoding="utf-8")
    d2 = compute_code_digest(fake_repo)
    assert d1 == d2  # doc edit does NOT bust cache

    (fake_repo / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    d3 = compute_code_digest(fake_repo)
    assert d3 != d1


def test_unfinalized_and_failed_trial_cannot_publish_or_reuse(tmp_path: Path) -> None:
    """Killed/unfinalized or failed trial leaves INCOMPLETE/FAILED, refuses publish_metrics, and blocks reuse."""
    scene_dir, proc_dir = _make_fake_scene_and_processed(tmp_path)
    runs_root = tmp_path / "runs"

    # Simulated killed worker: never calls finalize()
    killed_ctx = create_trial(
        TrialSpec(
            run_id="killed_worker",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=_make_sample_cells_df(),
        )
    )
    on_disk = json.loads(killed_ctx.manifest_path.read_text(encoding="utf-8"))
    assert on_disk["status"] == "INCOMPLETE"
    assert can_reuse_completed(killed_ctx.run_dir, killed_ctx.identity) is False
    with pytest.raises(RuntimeError, match="COMPLETED"):
        killed_ctx.publish_metrics({"mae_db": 9.5})
    assert not killed_ctx.metrics_path.exists()

    # Explicitly failed trial via context manager exception
    with pytest.raises(ZeroDivisionError):
        with create_trial(
            TrialSpec(
                run_id="failed_worker",
                runs_root=runs_root,
                custom_scene_dir=scene_dir,
                custom_processed_dir=proc_dir,
                cells_df=_make_sample_cells_df(),
            )
        ) as fail_ctx:
            fail_ctx.log_event({"event": "started"})
            _ = 1 / 0

    failed_disk = json.loads(fail_ctx.manifest_path.read_text(encoding="utf-8"))
    assert failed_disk["status"] == "FAILED"
    assert "ZeroDivisionError" in failed_disk["reason"]
    events = read_events(fail_ctx.events_path)
    assert any(e.get("event") == "failure" for e in events)
    assert can_reuse_completed(fail_ctx.run_dir, fail_ctx.identity) is False
    with pytest.raises(RuntimeError, match="COMPLETED"):
        fail_ctx.publish_metrics({"mae_db": 9.5})

    # Completed trial CAN publish metrics
    ok_ctx = create_trial(
        TrialSpec(
            run_id="completed_worker",
            runs_root=runs_root,
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=_make_sample_cells_df(),
        )
    )
    ok_ctx.finalize("COMPLETED", reason="done")
    metrics_path = ok_ctx.publish_metrics({"mae_db": 10.12, "valid_pct": 94.5})
    assert metrics_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["mae_db"] == pytest.approx(10.12)


def test_nested_evals_list_saved_runs_unpolluted_and_staging(tmp_path: Path) -> None:
    """Nested experiment/evals/ never pollute list_saved_runs(); staged scene/processed match _build_paths."""
    scene_dir, proc_dir = _make_fake_scene_and_processed(tmp_path)
    unique_campaign = f"_pytest_w103_{uuid.uuid4().hex[:8]}"
    real_runs_root = ROOT / "outputs" / "runs"
    campaign_dir = real_runs_root / unique_campaign

    try:
        # Stage custom scene & processed into the campaign directory via symlinks + override
        staged_scene = stage_self_contained_scene(
            campaign_dir,
            scene_dir,
            overrides={"buildings.ply": b"ply\ncustom-roof-edit\n"},
        )
        staged_proc = stage_self_contained_processed(
            campaign_dir,
            proc_dir,
            overrides={"outdoor_mask_2km.npy": (proc_dir / "outdoor_mask_2km.npy")},
        )
        assert (staged_scene / "terrain.ply").is_symlink()
        assert (staged_scene / "buildings.ply").read_bytes() == b"ply\ncustom-roof-edit\n"
        assert (staged_proc / "opA_cells_4km.parquet").exists()

        # Create campaign top-level trial (verifies _build_paths consistency against staged dirs!)
        camp_ctx = create_trial(
            TrialSpec(
                run_id=unique_campaign,
                cells_df=_make_sample_cells_df(),
            )
        )
        resolved = verify_build_paths_consistency(
            camp_ctx.cfg,
            expected_scene_dir=staged_scene,
            expected_processed_dir=staged_proc,
        )
        assert resolved["scene_dir"].resolve() == staged_scene.resolve()
        assert resolved["processed_dir"].resolve() == staged_proc.resolve()

        # Create nested evals inside campaign/experiment/evals/ (one INCOMPLETE, one FAILED, one COMPLETED)
        e1 = create_trial(TrialSpec(run_id=unique_campaign, parent_id=unique_campaign, eval_id="eval_001"))
        e2 = create_trial(TrialSpec(run_id=unique_campaign, parent_id=unique_campaign, eval_id="eval_002"))
        e2.finalize("FAILED", reason="simulated_failure")
        e3 = create_trial(TrialSpec(run_id=unique_campaign, parent_id=unique_campaign, eval_id="eval_003"))
        e3.finalize("COMPLETED")
        e3.publish_metrics({"mae_db": 10.5})

        assert e1.manifest["status"] == "INCOMPLETE"
        assert e3.config_snapshot_path.parent == campaign_dir / "experiment" / "evals" / "eval_003"

        # list_saved_runs() must be crash-free, include the campaign once, and NEVER include nested evals
        saved = list_saved_runs()
        names = [r["run_name"] for r in saved]
        assert names.count(unique_campaign) == 1
        assert "eval_001" not in names
        assert "eval_002" not in names
        assert "eval_003" not in names
        # can_reuse_completed also works on nested eval directories
        assert can_reuse_completed(e3.run_dir, e3.identity) is True
        assert can_reuse_completed(e1.run_dir, e1.identity) is False
        assert can_reuse_completed(e2.run_dir, e2.identity) is False
    finally:
        if campaign_dir.exists():
            shutil.rmtree(campaign_dir, ignore_errors=True)


def test_poisoned_parent_env_does_not_affect_create_trial_identity_or_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Poisoned VDT_CONFIG, VDT_RUN_NAME, and VDT_BATCH_SIZE in parent env must not alter trial identity."""
    scene_dir, proc_dir = _make_fake_scene_and_processed(tmp_path)
    cells_df = _make_sample_cells_df()

    monkeypatch.delenv("VDT_CONFIG", raising=False)
    monkeypatch.delenv("VDT_RUN_NAME", raising=False)
    monkeypatch.delenv("VDT_BATCH_SIZE", raising=False)
    clean_ctx = create_trial(
        TrialSpec(
            run_id="env_clean",
            runs_root=tmp_path / "runs_a",
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
        )
    )

    monkeypatch.setenv("VDT_CONFIG", "/nonexistent/stale.yaml")
    monkeypatch.setenv("VDT_RUN_NAME", "stale_run")
    monkeypatch.setenv("VDT_BATCH_SIZE", "999")
    poisoned_ctx = create_trial(
        TrialSpec(
            run_id="env_clean",
            runs_root=tmp_path / "runs_b",
            custom_scene_dir=scene_dir,
            custom_processed_dir=proc_dir,
            cells_df=cells_df,
        )
    )

    assert poisoned_ctx.identity == clean_ctx.identity
    assert poisoned_ctx.manifest["resolved_settings"]["batch_size"] == clean_ctx.manifest["resolved_settings"]["batch_size"]
    assert poisoned_ctx.manifest["resolved_settings"]["batch_size"] != 999


def test_atomic_write_failure_preserves_existing_file_and_cleans_tmp(tmp_path: Path) -> None:
    """Failed atomic write leaves original target untouched and cleans up temp files."""
    target = tmp_path / "important.json"
    atomic_write_json(target, {"status": "COMPLETED", "value": 1})

    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})

    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "COMPLETED", "value": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["important.json"]


def test_verify_build_paths_consistency_detects_mismatch(tmp_path: Path) -> None:
    """verify_build_paths_consistency raises ValueError when _build_paths would select a different scene."""
    cfg = load_config()
    wrong_scene = tmp_path / "other_scene"
    wrong_scene.mkdir()
    with pytest.raises(ValueError, match="scene_dir mismatch"):
        verify_build_paths_consistency(cfg, expected_scene_dir=wrong_scene)


def test_simulator_cli_help_runs_on_cpu_without_gpu_libs() -> None:
    """Running src/simulator.py --help succeeds cleanly without importing mitsuba/sionna/drjit."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "src" / "simulator.py"), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "Run multi-band Sionna RT simulation" in proc.stdout



def test_review_metrics_failure_and_seed_identity(tmp_path):
    scene, proc = _make_fake_scene_and_processed(tmp_path)
    def trial(name, seed):
        return create_trial(TrialSpec(run_id=name, optimizer_seed=seed, runs_root=tmp_path / "runs",
                                      custom_scene_dir=scene, custom_processed_dir=proc))
    ctx = trial("first", 1)
    with pytest.raises(TypeError):
        ctx.finalize("COMPLETED", metrics={"bad": object()})
    assert not can_reuse_completed(ctx.run_dir, ctx.identity)
    assert ctx.identity != trial("second", 2).identity
    with pytest.raises(FileNotFoundError):
        build_worker_env({}, tmp_path / "pg.npy", experiment_mode=True)


def test_review_worker_assets_follow_custom_trial(tmp_path, monkeypatch):
    from src.simulator import _load_worker_config
    scene, proc = _make_fake_scene_and_processed(tmp_path)
    ctx = create_trial(TrialSpec(run_id="custom", runs_root=tmp_path / "runs",
                                 custom_scene_dir=scene, custom_processed_dir=proc))
    observed = []
    def fake_worker(cmd, **kwargs):
        child = _load_worker_config(Path(cmd[cmd.index("--worker-config")+1]),
                                    cmd[cmd.index("--worker-assets")+1])
        observed.append(child["paths"])
        np.save(cmd[cmd.index("--worker-out")+1], np.ones((1, 4, 4)))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr("src.simulator.subprocess.run", fake_worker)
    _trace_earfcn_in_subprocess(ctx.cfg, _make_sample_cells_df().iloc[:1], 6250,
                               tmp_path / "test.npy", batch_size=1, rt_overrides={},
                               experiment_mode=True)
    assert observed[0]["scene_xml"] == scene / "scene.xml"
    assert observed[0]["cells_parquet"] == proc / "opA_cells_4km.parquet"
    assert observed[0]["meas_surface_ply"] == ctx.cfg["paths"]["meas_surface_ply"]


def test_review_concurrent_trial_reservation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    scene, proc = _make_fake_scene_and_processed(tmp_path)
    def reserve(_):
        try:
            create_trial(TrialSpec(run_id="race", runs_root=tmp_path / "runs",
                                   custom_scene_dir=scene, custom_processed_dir=proc))
            return True
        except FileExistsError:
            return False
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sum(executor.map(reserve, range(2))) == 1
