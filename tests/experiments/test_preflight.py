"""Unit and edge-case tests for W1-01 preflight inventory and reference replay reporting."""

from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import json
import sys
from pathlib import Path
from typing import Any

import pytest

GPU_MODULES = ("mitsuba", "sionna", "drjit")
RAW_KEYS = (
    "raw_cell_info_xlsx",
    "raw_scanner_parquet",
    "raw_phone_parquet",
    "raw_bkm_tif",
    "raw_glm_tif",
)
LEGACY_SUITES = (
    "tests/test_physics.py",
    "tests/test_runs_and_area.py",
    "tests/test_whatif.py",
    "tests/test_app.py",
)
REQUIRED_TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "openpyxl",
    "scipy",
    "scikit-learn",
    "optuna",
    "trimesh",
    "geopandas",
    "fastapi",
    "pytest",
    "sionna",
    "mitsuba",
    "drjit",
)


class _BlockGpuImportsFinder(importlib.abc.MetaPathFinder):
    """MetaPathFinder that blocks GPU library imports to emulate a CPU-only host."""

    def __init__(self, blocked_roots: tuple[str, ...] = GPU_MODULES) -> None:
        self._blocked_roots = blocked_roots
        self.attempted: list[str] = []

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        root = fullname.split(".", 1)[0]
        if root in self._blocked_roots:
            self.attempted.append(fullname)
            raise ModuleNotFoundError(f"Blocked GPU module in CPU-only test: {fullname}")
        return None


def _make_synthetic_cfg(tmp_path: Path, *, create_keys: tuple[str, ...] = RAW_KEYS) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Build a synthetic cfg['paths'] dict with optional created raw files."""
    raw_dir = tmp_path / "data" / "raw"
    mapping = {
        "raw_cell_info_xlsx": raw_dir / "cell_info" / "cell_info_final_lte V2.xlsx",
        "raw_scanner_parquet": raw_dir / "scanner" / "scanner_data_lte.parquet",
        "raw_phone_parquet": raw_dir / "phone" / "phone_data_lte.parquet",
        "raw_bkm_tif": raw_dir / "city_model" / "bkm_complete_31287.tif",
        "raw_glm_tif": raw_dir / "city_model" / "glm_complete_31287.tif",
    }
    payloads: dict[str, bytes] = {}
    for idx, key in enumerate(RAW_KEYS):
        p = mapping[key]
        if key in create_keys:
            p.parent.mkdir(parents=True, exist_ok=True)
            data = f"synthetic-raw-payload-{key}-{idx}-" .encode("utf-8") * 64
            p.write_bytes(data)
            payloads[key] = data

    cfg: dict[str, Any] = {
        "paths": {
            "root": tmp_path,
            "raw_dir": raw_dir,
            **mapping,
        }
    }
    return cfg, payloads


@pytest.fixture
def block_gpu_imports(monkeypatch: pytest.MonkeyPatch) -> _BlockGpuImportsFinder:
    """Block mitsuba, sionna, and drjit via sys.meta_path and purge any cached entries."""
    finder = _BlockGpuImportsFinder()
    for mod in list(sys.modules):
        if mod.split(".", 1)[0] in GPU_MODULES:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    return finder


def test_cpu_import_and_probe_with_gpu_libs_blocked(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """src.experiments.preflight imports and runs cleanly on CPU-only hosts with GPU libs blocked."""
    monkeypatch.delitem(sys.modules, "src.experiments.preflight", raising=False)
    preflight = importlib.import_module("src.experiments.preflight")
    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)

    cfg, _ = _make_synthetic_cfg(tmp_path, create_keys=RAW_KEYS)
    inv = preflight.inspect_host(cfg)

    assert inv["gpu"]["nvidia_smi_available"] is False
    assert inv["gpu"]["cuda_available"] is False
    assert inv["gpu"]["rt_stack_available"] is False
    assert inv["gpu"]["gpu_rt_ready"] is False
    assert inv["gpu_launch_allowed"] is False
    assert inv["status"] == "BLOCKED"
    assert "no_cuda_gpu" in inv["blockers"]
    for mod in ("drjit", "mitsuba", "sionna.rt"):
        assert inv["gpu"]["rt_modules"][mod]["available"] is False
        assert f"missing_rt_module:{mod}" in inv["blockers"]
    # GPU libraries must never be loaded into sys.modules
    for mod in GPU_MODULES:
        assert mod not in sys.modules


def test_missing_raw_files_exact_blockers_and_zero_gpu_launches(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing raw files emit exact blocker names and forbid GPU launch with zero GPU calls."""
    import src.experiments.preflight as preflight

    # Even if a host had a GPU, missing raw files must still block GPU launches.
    monkeypatch.setattr(
        preflight,
        "_probe_gpu_and_rt_stack",
        lambda: {
            "nvidia_smi_available": True,
            "cuda_available": True,
            "driver_version": "550.00",
            "gpus": [{"name": "Mock GPU", "memory_total_mib": 16384}],
            "rt_modules": {
                "drjit": {"available": True, "error": None},
                "mitsuba": {"available": True, "error": None},
                "sionna.rt": {"available": True, "error": None},
            },
            "rt_stack_available": True,
            "gpu_rt_ready": True,
        },
    )

    # Case 1: all 5 raw files missing
    cfg_all_missing, _ = _make_synthetic_cfg(tmp_path / "case_all", create_keys=())
    inv_all = preflight.inspect_host(cfg_all_missing)

    assert inv_all["raw_files_complete"] is False
    assert inv_all["missing_raw_files"] == list(RAW_KEYS)
    assert inv_all["gpu_launch_allowed"] is False
    assert inv_all["status"] == "BLOCKED"
    for key in RAW_KEYS:
        assert f"missing_raw_file:{key}" in inv_all["blockers"]
        assert inv_all["raw_files"][key]["exists"] is False
        assert inv_all["raw_files"][key]["sha256"] is None

    # Case 2: subset missing (scanner + glm missing)
    present_subset = ("raw_cell_info_xlsx", "raw_phone_parquet", "raw_bkm_tif")
    cfg_partial, _ = _make_synthetic_cfg(tmp_path / "case_partial", create_keys=present_subset)
    inv_partial = preflight.inspect_host(cfg_partial)

    assert inv_partial["raw_files_complete"] is False
    assert inv_partial["missing_raw_files"] == ["raw_scanner_parquet", "raw_glm_tif"]
    assert "missing_raw_file:raw_scanner_parquet" in inv_partial["blockers"]
    assert "missing_raw_file:raw_glm_tif" in inv_partial["blockers"]
    assert "missing_raw_file:raw_cell_info_xlsx" not in inv_partial["blockers"]
    assert inv_partial["gpu_launch_allowed"] is False
    for mod in GPU_MODULES:
        assert mod not in sys.modules


def test_present_synthetic_files_deterministic_sha256_symlink_redaction_and_sampling(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Present 5 raw files produce deterministic SHA-256 digests, support sampling, and redact symlink targets."""
    import src.experiments.preflight as preflight

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)

    project_root = tmp_path / "repo"
    external_secret_dir = tmp_path / "private_user_home_secret"
    external_secret_dir.mkdir(parents=True)

    cfg, payloads = _make_synthetic_cfg(project_root, create_keys=RAW_KEYS)

    # Replace raw_scanner_parquet with a symlink pointing outside the repo root
    scanner_path = Path(cfg["paths"]["raw_scanner_parquet"])
    external_target = external_secret_dir / "scanner_data_lte.parquet"
    external_target.write_bytes(payloads["raw_scanner_parquet"])
    scanner_path.unlink()
    scanner_path.symlink_to(external_target)

    inv1 = preflight.inspect_host(cfg, compute_sha256=True)
    inv2 = preflight.inspect_host(cfg, compute_sha256=True)

    assert inv1["raw_files_complete"] is True
    assert inv1["missing_raw_files"] == []
    for key in RAW_KEYS:
        entry = inv1["raw_files"][key]
        expected_sha = hashlib.sha256(payloads[key]).hexdigest()
        assert entry["exists"] is True
        assert entry["size_bytes"] == len(payloads[key])
        assert entry["sha256"] == expected_sha
        assert entry["sha256"] == inv2["raw_files"][key]["sha256"]
        assert entry["hash_mode"] == "full_sha256"
        assert entry["mtime_utc"] is not None

    # Symlink metadata preserved without leaking external absolute host path
    assert inv1["raw_files"]["raw_scanner_parquet"]["is_symlink"] is True
    serialized = json.dumps(inv1)
    assert "private_user_home_secret" not in serialized

    # Host and package inventory fields present
    for pkg in REQUIRED_TRACKED_PACKAGES:
        assert pkg in inv1["packages"]
    assert inv1["host"]["python_version"]
    assert inv1["host"]["cpu_count"] is None or inv1["host"]["cpu_count"] >= 1
    assert inv1["host"]["disk_root_free_bytes"] is not None and inv1["host"]["disk_root_free_bytes"] >= 0

    # compute_sha256=False mode
    inv_no_hash = preflight.inspect_host(cfg, compute_sha256=False)
    for key in RAW_KEYS:
        assert inv_no_hash["raw_files"][key]["sha256"] is None
        assert inv_no_hash["raw_files"][key]["hash_mode"] == "skipped"

    # fast_large_file_bytes sampling mode
    inv_sampled_a = preflight.inspect_host(cfg, compute_sha256=True, fast_large_file_bytes=64)
    inv_sampled_b = preflight.inspect_host(cfg, compute_sha256=True, fast_large_file_bytes=64)
    for key in RAW_KEYS:
        assert inv_sampled_a["raw_files"][key]["hash_mode"] == "sampled_head_tail"
        assert inv_sampled_a["raw_files"][key]["sha256"] is not None
        assert inv_sampled_a["raw_files"][key]["sha256"] == inv_sampled_b["raw_files"][key]["sha256"]
        assert inv_sampled_a["raw_files"][key]["sha256"] != inv1["raw_files"][key]["sha256"]


def test_write_inventory_atomic_and_redaction_guard(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """write_inventory writes valid redacted JSON atomically and rejects raw measurement payloads."""
    import src.experiments.preflight as preflight

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)
    cfg, _ = _make_synthetic_cfg(tmp_path / "repo", create_keys=RAW_KEYS)
    inv = preflight.inspect_host(cfg)

    out_path = tmp_path / "out" / "inventory.json"
    written = preflight.write_inventory(inv, out_path)

    assert written == out_path
    assert out_path.exists()
    # No stray temp files left behind
    assert [p.name for p in out_path.parent.iterdir()] == ["inventory.json"]

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["redacted"] is True
    assert loaded["raw_files_complete"] is True
    assert set(loaded["raw_files"].keys()) == set(RAW_KEYS)

    # Redaction guard must reject leaked raw rows or coordinates
    poisoned = dict(inv)
    poisoned["scanner_rows"] = [{"local_x": 123.4, "local_y": 567.8, "rsrp": -95.0}]
    with pytest.raises(ValueError, match="Redaction violation"):
        preflight.write_inventory(poisoned, tmp_path / "out" / "bad_inventory.json")


def test_reference_replay_report_blocked_state(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build/write_reference_replay_report cleanly renders BLOCKED status, README reference, and 4 legacy suites."""
    import src.experiments.preflight as preflight

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)
    cfg, _ = _make_synthetic_cfg(tmp_path / "repo", create_keys=RAW_KEYS)
    inv = preflight.inspect_host(cfg)

    out_md = tmp_path / "out" / "reference_replay.md"
    written = preflight.write_reference_replay_report(inv, out_md, archive_metrics=None, suite_results=None)

    assert written == out_md
    assert out_md.exists()
    assert [p.name for p in out_md.parent.iterdir()] == ["reference_replay.md"]

    report = out_md.read_text(encoding="utf-8")
    assert "BLOCKED" in report
    assert "no_cuda_gpu" in report
    assert "vienna_archive_001" in report
    # README historical figures are cited clearly
    for token in ("12.15", "10.84", "11.87", "10.72", "+3.35", "+1.86", "0.634", "0.667"):
        assert token in report
    # All 4 legacy suites accounted for
    for suite in LEGACY_SUITES:
        assert suite in report


def test_reference_replay_report_measured_state_reconciles_diffs(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured archive metrics are compared against README historical values with signed diffs and run hashes."""
    import src.experiments.preflight as preflight

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)
    cfg, _ = _make_synthetic_cfg(tmp_path / "repo", create_keys=RAW_KEYS)
    inv = preflight.inspect_host(cfg)

    archive_metrics = {
        "run_name": "vienna_archive_001",
        "baseline": {
            "tier1_mae_db": 12.30,
            "holdout_mae_db": 12.01,
            "tier1_bias_db": 3.50,
            "tier1_r": 0.629,
            "holdout_r": 0.650,
            "outdoor_hit_rate_pct": 86.2,
        },
        "calibrated": {
            "tier1_mae_db": 10.95,
            "holdout_mae_db": 10.60,
            "tier1_bias_db": 1.95,
            "tier1_r": 0.672,
            "holdout_r": 0.675,
            "outdoor_hit_rate_pct": 86.8,
        },
        "artifact_hashes": {
            "config_snapshot.yaml": "a" * 64,
            "baseline/validation_metrics.json": "b" * 64,
            "calibrated/validation_metrics.json": "c" * 64,
        },
    }
    suite_results = {
        "tests/test_physics.py": {"status": "PASSED", "exit_code": 0, "summary": "6 passed"},
        "tests/test_runs_and_area.py": {"status": "PASSED", "exit_code": 0, "summary": "8 passed"},
        "tests/test_whatif.py": {"status": "PASSED", "exit_code": 0, "summary": "5 passed"},
        "tests/test_app.py": {"status": "PASSED", "exit_code": 0, "summary": "11 passed"},
    }

    report = preflight.build_reference_replay_report(
        inv,
        archive_metrics=archive_metrics,
        suite_results=suite_results,
    )

    assert "MEASURED" in report
    assert "vienna_archive_001" in report
    # Measured values and exact signed diffs vs README (12.30 - 12.15 = +0.15, 10.60 - 10.72 = -0.12)
    assert "12.30" in report
    assert "+0.15" in report
    assert "10.60" in report
    assert "-0.12" in report
    assert "+0.005" in report  # 0.672 - 0.667
    # Archive hashes included
    assert "a" * 64 in report
    assert "b" * 64 in report
    assert "c" * 64 in report
    # All 4 legacy suites recorded as PASSED
    for suite in LEGACY_SUITES:
        assert suite in report
    assert report.count("PASSED") >= 4


def test_cli_writes_inventory_and_report_without_gpu(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI writes inventory.json and reference_replay.md cleanly without launching any GPU code."""
    import src.experiments.preflight as preflight

    cfg, _ = _make_synthetic_cfg(tmp_path / "repo", create_keys=RAW_KEYS)
    monkeypatch.setattr(preflight, "load_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)

    out_dir = tmp_path / "artifacts"
    rc = preflight.main(["--out-dir", str(out_dir), "--no-sha256"])

    assert rc == 0
    assert (out_dir / "inventory.json").exists()
    assert (out_dir / "reference_replay.md").exists()
    data = json.loads((out_dir / "inventory.json").read_text(encoding="utf-8"))
    assert data["raw_files_complete"] is True
    assert data["gpu_launch_allowed"] is False
    for mod in GPU_MODULES:
        assert mod not in sys.modules

    # --fail-on-blocked returns exit code 2 on CPU-only / blocked host
    rc_blocked = preflight.main(["--out-dir", str(out_dir), "--no-sha256", "--fail-on-blocked"])
    assert rc_blocked == 2


def test_broken_symlink_directory_and_invalid_sample_size(
    tmp_path: Path,
    block_gpu_imports: _BlockGpuImportsFinder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broken symlinks and directories are flagged missing; non-positive sample threshold raises ValueError."""
    import src.experiments.preflight as preflight

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)
    cfg, _ = _make_synthetic_cfg(tmp_path / "repo", create_keys=RAW_KEYS)

    # Replace raw_bkm_tif with a broken symlink
    bkm = Path(cfg["paths"]["raw_bkm_tif"])
    bkm.unlink()
    bkm.symlink_to(tmp_path / "nonexistent_target.tif")

    # Replace raw_glm_tif with a directory
    glm = Path(cfg["paths"]["raw_glm_tif"])
    glm.unlink()
    glm.mkdir()

    inv = preflight.inspect_host(cfg)
    assert inv["missing_raw_files"] == ["raw_bkm_tif", "raw_glm_tif"]
    assert inv["raw_files"]["raw_bkm_tif"]["exists"] is False
    assert inv["raw_files"]["raw_bkm_tif"]["is_symlink"] is True
    assert inv["raw_files"]["raw_glm_tif"]["exists"] is False
    assert "missing_raw_file:raw_bkm_tif" in inv["blockers"]
    assert "missing_raw_file:raw_glm_tif" in inv["blockers"]
    assert inv["gpu_launch_allowed"] is False

    # Non-positive fast_large_file_bytes raises ValueError
    cfg_ok, _ = _make_synthetic_cfg(tmp_path / "repo_ok", create_keys=RAW_KEYS)
    with pytest.raises(ValueError, match="fast_large_file_bytes must be positive"):
        preflight.inspect_host(cfg_ok, fast_large_file_bytes=0)


def test_nvidia_smi_ready_and_failure_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mocked CUDA + RT stack yields READY; mocked nvidia-smi timeout degrades safely to BLOCKED."""
    import subprocess
    import src.experiments.preflight as preflight

    cfg, _ = _make_synthetic_cfg(tmp_path / "repo", create_keys=RAW_KEYS)

    # Ready CUDA host mock (no real GPU calls)
    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)

    class _FakeProc:
        returncode = 0
        stdout = "NVIDIA RTX A6000, 550.54.15, 49140\n"
        stderr = ""

    monkeypatch.setattr(preflight.subprocess, "run", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(preflight, "_safe_find_spec", lambda mod: (True, None))

    inv_ready = preflight.inspect_host(cfg, compute_sha256=False)
    assert inv_ready["status"] == "READY"
    assert inv_ready["gpu_launch_allowed"] is True
    assert inv_ready["blockers"] == []
    assert inv_ready["gpu"]["driver_version"] == "550.54.15"
    assert inv_ready["gpu"]["gpus"] == [{"name": "NVIDIA RTX A6000", "memory_total_mib": 49140}]

    # Timeout from nvidia-smi must degrade gracefully
    def _raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5)

    monkeypatch.setattr(preflight.subprocess, "run", _raise_timeout)
    inv_timeout = preflight.inspect_host(cfg, compute_sha256=False)
    assert inv_timeout["gpu"]["cuda_available"] is False
    assert inv_timeout["gpu_launch_allowed"] is False
    assert "no_cuda_gpu" in inv_timeout["blockers"]

