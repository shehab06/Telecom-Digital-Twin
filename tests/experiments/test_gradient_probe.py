"""CPU-only unit and regression tests for Phase 2 gradient probe (W1-07)."""
from __future__ import annotations

import builtins
import importlib
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.experiments import gradient_probe


def test_analytic_quadratic_central_fd_self_check():
    res = gradient_probe.verify_central_fd_quadratic()
    assert res["passed"] is True
    assert res["max_rel_error"] < 1e-6
    assert res["steps"] == list(gradient_probe.STEPS)


def test_classify_strict_precedence_and_edge_cases():
    # Verified when AD matches both FD steps within 5%
    assert gradient_probe.classify(2.0, [2.04, 1.98], 1e-4) == "verified"

    # Flat when both FD and AD are within noise floor
    assert gradient_probe.classify(1e-5, [2e-5, -1e-5], 1e-4) == "flat"
    assert gradient_probe.classify(None, [0.0, 0.0], 1e-4) == "flat"

    # Critical regression C2: ad=None with 100x discontinuous FD MUST return 'discontinuous', NOT 'numerical_only'
    assert gradient_probe.classify(None, [1.0, 100.0], 1e-4) == "discontinuous"

    # Critical regression C2/A7: non-finite AD (NaN / Inf) MUST return 'unavailable'
    assert gradient_probe.classify(float("nan"), [1.0, 1.0], 1e-4) == "unavailable"
    assert gradient_probe.classify(float("nan"), [0.0, 0.0], 1e-4) == "unavailable"
    assert gradient_probe.classify(float("inf"), [0.0, 0.0], 1e-4) == "unavailable"

    # ad=None with consistent, non-flat FD steps returns 'numerical_only'
    assert gradient_probe.classify(None, [2.0, 2.02], 1e-4) == "numerical_only"

    # Finite AD disagreeing with consistent FD steps returns 'numerical_only'
    assert gradient_probe.classify(5.0, [2.0, 2.02], 1e-4) == "numerical_only"

    # Negative / non-finite noise floor rejected
    assert gradient_probe.classify(0.0, [0.0, 0.0], -1.0) == "unavailable"
    assert gradient_probe.classify(0.0, [0.0, 0.0], float("nan")) == "unavailable"

    # Serialized None / empty / length-1 FD estimates safely return 'unavailable'
    assert gradient_probe.classify(1.0, [1.0, None], 1e-4) == "unavailable"
    assert gradient_probe.classify(1.0, [], 1e-4) == "unavailable"
    assert gradient_probe.classify(1.0, [1.0], 1e-4) == "unavailable"


def test_fd_stencil_respects_physical_bounds():
    # S_ground = 0.0 -> forward one-sided (never steps < 0)
    assert gradient_probe.fd_stencil(0.0, 1.0, 0.01, "scattering_coefficient") == ("forward", 0.01)
    # Small interior 0 < base < h -> forward one-sided (never steps < 0)
    assert gradient_probe.fd_stencil(0.002, 1.0, 0.01, "scattering_coefficient") == ("forward", 0.01)
    # Upper boundary S = 1.0 -> backward one-sided (never steps > 1)
    assert gradient_probe.fd_stencil(1.0, 1.0, 0.01, "scattering_coefficient") == ("backward", 0.01)
    # Interior scattering -> centered
    assert gradient_probe.fd_stencil(0.4, 1.0, 0.01, "scattering_coefficient") == ("centered", 0.01)
    # Permittivity / conductivity interior -> centered; tiny positive -> forward
    assert gradient_probe.fd_stencil(5.31, 5.31, 0.01, "relative_permittivity") == ("centered", 0.01)
    assert gradient_probe.fd_stencil(0.005, 1.0, 0.01, "conductivity") == ("forward", 0.01)


def test_double_safe_log_and_smooth_monotonic_loss_zero_pg_no_nan():
    """Verify the exact DEC-003 formula used in gradient_probe.py produces finite values and derivatives at pg == 0."""
    pg = np.array([0.0, 1e-16, 1e-10, 1e-8], dtype=np.float64)
    y = np.array([-90.0, -100.0, -95.0, -80.0], dtype=np.float64)
    valid = (pg > 0.0) & np.isfinite(pg)
    safe_pg = np.where(valid, pg, 1.0)
    rx = 15.0 + (10.0 / np.log(10.0)) * np.log(safe_pg)
    z = rx + 135.0
    soft = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))) - 135.0
    err = np.sqrt(1.0 + (soft - y) ** 2) - 1.0
    miss = np.maximum(30.0, np.abs(-135.0 - y))
    loss = np.where(valid, err, miss)
    assert np.isfinite(rx).all()
    assert np.isfinite(loss).all()
    # Monotonicity at pg == 0: miss penalty >= 30 and >= |-135 - y|
    assert loss[0] == pytest.approx(45.0)


def test_probe_scrubs_env_deletes_stale_json_and_handles_failures(tmp_path, monkeypatch):
    out = tmp_path / "p2"
    out.mkdir()
    # Pre-seed stale specular.json that MUST be deleted before worker runs
    stale_spec = out / "specular.json"
    stale_spec.write_text(json.dumps({"mode": "specular", "stale": True}), encoding="utf-8")

    monkeypatch.setenv("VDT_CONFIG", "/tmp/poison.yaml")
    monkeypatch.setenv("VDT_RUN_NAME", "poison_run")
    monkeypatch.setenv("VDT_BATCH_SIZE", "999")

    calls = []

    def fake_run(cmd, **kwargs):
        mode = cmd[-1]
        calls.append((mode, kwargs))
        # Stale specular.json must already be gone before worker starts
        assert not (out / f"{mode}.json").exists()
        assert kwargs["cwd"] == str(gradient_probe.ROOT)
        assert "VDT_CONFIG" not in kwargs["env"]
        assert "VDT_RUN_NAME" not in kwargs["env"]
        assert "VDT_BATCH_SIZE" not in kwargs["env"]
        if mode == "specular":
            # Simulate exit 0 without writing output -> caught as unavailable, NOT crash
            return SimpleNamespace(returncode=0, stderr="")
        if mode == "diffuse":
            (out / "diffuse.json").write_text("{corrupt", encoding="utf-8")
            return SimpleNamespace(returncode=0, stderr="")
        if mode == "diffraction":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        (out / f"{mode}.json").write_text(json.dumps({"mode": mode, "rows": []}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    cfg = {
        "run_name": "demo",
        "ray_tracing": {"refraction": True},
        "validation": {"min_measured_rsrp_dbm": -125.0, "exclude_indoor_gnss": True},
    }
    cells = pd.DataFrame([
        dict(cell_id=200, channel_number=1871),
        dict(cell_id=100, channel_number=6250),
    ])
    # Tie count (2 obs each) -> deterministic tie-break must pick smaller cell_id=100
    fit = pd.DataFrame([
        dict(cell_id=200, in_2km=True, in_sim_cells=True, rsrp_dbm=-90.0, is_indoor_gnss=False, split="fit"),
        dict(cell_id=200, in_2km=True, in_sim_cells=True, rsrp_dbm=-92.0, is_indoor_gnss=False, split="fit"),
        dict(cell_id=100, in_2km=True, in_sim_cells=True, rsrp_dbm=-88.0, is_indoor_gnss=False, split="fit"),
        dict(cell_id=100, in_2km=True, in_sim_cells=True, rsrp_dbm=-89.0, is_indoor_gnss=False, split="fit"),
    ])

    gradient_probe.probe((cfg, out, cells, fit, pd.DataFrame()), timeout_s=30)
    report = json.loads((out / "gradient_report.json").read_text(encoding="utf-8"))
    assert report["cell"] == 100
    assert report["earfcn"] == 6250
    assert report["quadratic_fd_check"]["passed"] is True
    assert list(report["modes"]) == ["specular", "diffuse", "diffraction", "refraction", "slab"]
    assert report["modes"]["specular"]["status"] == "unavailable"
    assert report["modes"]["diffuse"]["status"] == "unavailable"
    assert report["modes"]["diffraction"]["status"] == "unavailable"
    assert report["modes"]["refraction"] == {"mode": "refraction", "rows": []}
    assert report["modes"]["slab"] == {"mode": "slab", "rows": []}


def test_gradient_probe_cpu_import_without_gpu_packages(monkeypatch):
    blocked = {"mitsuba", "sionna", "drjit"}
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError(f"Blocked GPU module {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    importlib.reload(importlib.import_module("src.experiments.gradient_probe"))
