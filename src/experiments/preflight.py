"""Preflight host inventory, raw-input fingerprinting, and archival reference replay reporting (W1-01).

CPU-only importable module: never imports GPU libraries (`mitsuba`, `sionna.rt`, `drjit`)
at import time and never triggers ray-tracing or CUDA kernel launches.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR, load_config

SCHEMA_VERSION: str = "1.0"
SHA256_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB streaming buffer

RAW_PATH_KEYS: tuple[str, ...] = (
    "raw_cell_info_xlsx",
    "raw_scanner_parquet",
    "raw_phone_parquet",
    "raw_bkm_tif",
    "raw_glm_tif",
)

TRACKED_PACKAGES: tuple[str, ...] = (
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
    "sionna-rt",
    "mitsuba",
    "drjit",
)

GPU_PROBE_MODULES: tuple[str, ...] = (
    "drjit",
    "mitsuba",
    "sionna.rt",
)

LEGACY_TEST_SUITES: tuple[str, ...] = (
    "tests/test_physics.py",
    "tests/test_runs_and_area.py",
    "tests/test_whatif.py",
    "tests/test_app.py",
)

START_HERE_COMMANDS: tuple[str, ...] = (
    r".\run.ps1 -Setup",
    r".\run.ps1 -Test",
    r".\run.ps1 -RunName vienna_archive_001 -Config config/default.yaml -Prepare -BuildScene -Simulate -Validate -Calibrate",
)

README_REFERENCE_METRICS: dict[str, dict[str, float]] = {
    "baseline": {
        "tier1_mae_db": 12.15,
        "holdout_mae_db": 11.87,
        "tier1_bias_db": 3.35,
        "tier1_r": 0.634,
        "holdout_r": 0.654,
        "outdoor_hit_rate_pct": 86.5,
    },
    "calibrated": {
        "tier1_mae_db": 10.84,
        "holdout_mae_db": 10.72,
        "tier1_bias_db": 1.86,
        "tier1_r": 0.667,
        "holdout_r": 0.669,
        "outdoor_hit_rate_pct": 86.6,
    },
}

_FORBIDDEN_REDACTION_KEYS: frozenset[str] = frozenset(
    {
        "raw_rows",
        "scanner_rows",
        "phone_rows",
        "measurements",
        "records",
        "local_x",
        "local_y",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "rsrp",
        "rsrp_dbm",
        "sinr_db",
    }
)


def _redact_path(path: Path, root_dir: Path) -> str:
    """Return a repository-relative POSIX path or bare filename without leaking host user directories."""
    try:
        rel = path.relative_to(root_dir)
        return rel.as_posix()
    except ValueError:
        return path.name


def _sha256_file(path: Path, *, fast_large_file_bytes: int | None = None) -> tuple[str, str]:
    """Compute streaming SHA-256 (or deterministic head+tail sampled SHA-256 for large files)."""
    if fast_large_file_bytes is not None and fast_large_file_bytes <= 0:
        raise ValueError(f"fast_large_file_bytes must be positive, got {fast_large_file_bytes}")

    size_bytes = path.stat().st_size
    hasher = hashlib.sha256()

    if fast_large_file_bytes is not None and size_bytes > fast_large_file_bytes:
        half = max(1, fast_large_file_bytes // 2)
        hasher.update(f"sampled_head_tail:{size_bytes}:{fast_large_file_bytes}:".encode("ascii"))
        with path.open("rb") as fh:
            remaining = half
            while remaining > 0:
                chunk = fh.read(min(SHA256_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                hasher.update(chunk)
                remaining -= len(chunk)

            tail_offset = max(0, size_bytes - half)
            fh.seek(tail_offset)
            remaining = half
            while remaining > 0:
                chunk = fh.read(min(SHA256_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                hasher.update(chunk)
                remaining -= len(chunk)
        return hasher.hexdigest(), "sampled_head_tail"

    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest(), "full_sha256"


def _fingerprint_raw_file(
    raw_path: Path | None,
    *,
    root_dir: Path,
    compute_sha256: bool = True,
    fast_large_file_bytes: int | None = None,
) -> dict[str, Any]:
    """Inspect existence, size, mtime, and digest of a single raw data file without reading rows."""
    if raw_path is None:
        return {
            "exists": False,
            "path": None,
            "is_symlink": False,
            "size_bytes": None,
            "mtime_utc": None,
            "sha256": None,
            "hash_mode": "missing",
        }

    path = Path(raw_path)
    redacted_path = _redact_path(path, root_dir)
    is_symlink = path.is_symlink()

    if not path.exists() or not path.is_file():
        return {
            "exists": False,
            "path": redacted_path,
            "is_symlink": is_symlink,
            "size_bytes": None,
            "mtime_utc": None,
            "sha256": None,
            "hash_mode": "missing",
        }

    st = path.stat()
    size_bytes = int(st.st_size)
    mtime_utc = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()

    if not compute_sha256:
        digest: str | None = None
        hash_mode = "skipped"
    else:
        digest, hash_mode = _sha256_file(path, fast_large_file_bytes=fast_large_file_bytes)

    return {
        "exists": True,
        "path": redacted_path,
        "is_symlink": is_symlink,
        "size_bytes": size_bytes,
        "mtime_utc": mtime_utc,
        "sha256": digest,
        "hash_mode": hash_mode,
    }


def _get_ram_total_bytes() -> int | None:
    """Return total physical host RAM in bytes without external dependencies."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            pass

    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return pages * page_size
        except (ValueError, OSError):
            pass

    return None


def _collect_host_info(root_dir: Path) -> dict[str, Any]:
    """Collect redacted host hardware, OS, Python, and disk-space telemetry."""
    disk_target = root_dir if root_dir.exists() else Path.cwd()
    disk_total: int | None = None
    disk_free: int | None = None
    try:
        usage = shutil.disk_usage(disk_target)
        disk_total = int(usage.total)
        disk_free = int(usage.free)
    except OSError:
        pass

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os_system": platform.system(),
        "os_release": platform.release(),
        "os_platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": _get_ram_total_bytes(),
        "disk_root_total_bytes": disk_total,
        "disk_root_free_bytes": disk_free,
    }


def _safe_find_spec(module_name: str) -> tuple[bool, str | None]:
    """Safely check whether a Python module spec exists without importing or executing GPU code."""
    parts = module_name.split(".")
    try:
        # Check root package first so dotted names (e.g., sionna.rt) never raise on missing parent.
        root_spec = importlib.util.find_spec(parts[0])
        if root_spec is None:
            return False, f"ModuleNotFoundError: No module named {parts[0]!r}"
        if len(parts) == 1:
            return True, None
        spec = importlib.util.find_spec(module_name)
        if spec is None:
            return False, f"ModuleNotFoundError: No module named {module_name!r}"
        return True, None
    except Exception as exc:  # noqa: BLE001 — intentionally catch any import/meta_path/driver error
        return False, f"{type(exc).__name__}: {exc}"


def _probe_gpu_and_rt_stack() -> dict[str, Any]:
    """Probe NVIDIA GPU presence via nvidia-smi and RT module availability without launching kernels."""
    nvidia_smi_path = shutil.which("nvidia-smi")
    nvidia_smi_available = False
    cuda_available = False
    driver_version: str | None = None
    gpus: list[dict[str, Any]] = []

    if nvidia_smi_path:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi_path,
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                nvidia_smi_available = True
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        gpu_name, drv, mem_str = parts[0], parts[1], parts[2]
                        if driver_version is None and drv:
                            driver_version = drv
                        try:
                            mem_mib: int | None = int(float(mem_str))
                        except ValueError:
                            mem_mib = None
                        gpus.append({"name": gpu_name, "memory_total_mib": mem_mib})
                cuda_available = len(gpus) > 0
        except (OSError, subprocess.TimeoutExpired):
            nvidia_smi_available = False
            cuda_available = False

    rt_modules: dict[str, dict[str, Any]] = {}
    for mod in GPU_PROBE_MODULES:
        available, error = _safe_find_spec(mod)
        rt_modules[mod] = {"available": available, "error": error}

    rt_stack_available = all(entry["available"] for entry in rt_modules.values())
    return {
        "nvidia_smi_available": nvidia_smi_available,
        "cuda_available": cuda_available,
        "driver_version": driver_version,
        "gpus": gpus,
        "rt_modules": rt_modules,
        "rt_stack_available": rt_stack_available,
        "gpu_rt_ready": bool(cuda_available and rt_stack_available),
    }


def _collect_package_versions() -> dict[str, str | None]:
    """Return installed distribution versions for tracked project packages."""
    versions: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _collect_git_info(root_dir: Path) -> dict[str, Any]:
    """Collect current git HEAD SHA, branch name, and dirty status without exporting file diffs."""
    git_bin = shutil.which("git")
    if not git_bin or not root_dir.exists():
        return {
            "available": False,
            "head": None,
            "branch": None,
            "dirty": None,
            "dirty_file_count": None,
        }

    try:
        head_proc = subprocess.run(
            [git_bin, "-C", str(root_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head_proc.returncode != 0:
            return {
                "available": False,
                "head": None,
                "branch": None,
                "dirty": None,
                "dirty_file_count": None,
            }
        head_sha = head_proc.stdout.strip()

        branch_proc = subprocess.run(
            [git_bin, "-C", str(root_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else None

        status_proc = subprocess.run(
            [git_bin, "-C", str(root_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status_proc.returncode == 0:
            dirty_lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
            dirty = len(dirty_lines) > 0
            dirty_count: int | None = len(dirty_lines)
        else:
            dirty = None
            dirty_count = None

        return {
            "available": True,
            "head": head_sha,
            "branch": branch,
            "dirty": dirty,
            "dirty_file_count": dirty_count,
        }
    except (OSError, subprocess.TimeoutExpired):
        return {
            "available": False,
            "head": None,
            "branch": None,
            "dirty": None,
            "dirty_file_count": None,
        }


def inspect_host(
    cfg: dict[str, Any] | None = None,
    *,
    compute_sha256: bool = True,
    fast_large_file_bytes: int | None = None,
) -> dict[str, Any]:
    """Inspect raw input files, host hardware, GPU/RT stack, package versions, and git state.

    Parameters
    ----------
    cfg:
        Optional configuration dictionary from ``src.config.load_config()``. If ``None``,
        the default repository configuration is loaded.
    compute_sha256:
        When ``True`` (default), compute streaming SHA-256 digests over each present raw file.
        Set ``False`` to skip hashing in quick metadata checks.
    fast_large_file_bytes:
        Optional byte threshold above which a deterministic head+tail sample digest is computed
        instead of hashing the entire file. Defaults to ``None`` (full streaming SHA-256).

    Returns
    -------
    dict[str, Any]
        Redacted host and input inventory dictionary suitable for ``write_inventory()``.
    """
    resolved_cfg = cfg if cfg is not None else load_config()
    paths = resolved_cfg.get("paths", {})
    root_dir = Path(paths.get("root", ROOT_DIR))

    raw_files: dict[str, dict[str, Any]] = {}
    missing_raw_files: list[str] = []
    blockers: list[str] = []

    for key in RAW_PATH_KEYS:
        raw_val = paths.get(key)
        raw_path = Path(raw_val) if raw_val is not None else None
        entry = _fingerprint_raw_file(
            raw_path,
            root_dir=root_dir,
            compute_sha256=compute_sha256,
            fast_large_file_bytes=fast_large_file_bytes,
        )
        raw_files[key] = entry
        if not entry["exists"]:
            missing_raw_files.append(key)
            blockers.append(f"missing_raw_file:{key}")

    host_info = _collect_host_info(root_dir)
    gpu_info = _probe_gpu_and_rt_stack()
    packages = _collect_package_versions()
    git_info = _collect_git_info(root_dir)

    if not gpu_info["cuda_available"]:
        blockers.append("no_cuda_gpu")
    for mod in GPU_PROBE_MODULES:
        if not gpu_info["rt_modules"][mod]["available"]:
            blockers.append(f"missing_rt_module:{mod}")

    raw_files_complete = len(missing_raw_files) == 0
    gpu_launch_allowed = bool(raw_files_complete and gpu_info["gpu_rt_ready"])
    status = "READY" if gpu_launch_allowed else "BLOCKED"

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "gpu_launch_allowed": gpu_launch_allowed,
        "raw_files_complete": raw_files_complete,
        "missing_raw_files": missing_raw_files,
        "blockers": blockers,
        "raw_files": raw_files,
        "host": host_info,
        "gpu": gpu_info,
        "packages": packages,
        "git": git_info,
        "redacted": True,
    }


def _assert_inventory_redacted(obj: Any, _path: str = "root") -> None:
    """Recursively verify that no raw measurement rows or coordinate fields appear in inventory."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            lower_key = str(key).lower()
            if lower_key in _FORBIDDEN_REDACTION_KEYS:
                raise ValueError(
                    f"Redaction violation: forbidden raw-data key {key!r} found at {_path}.{key}"
                )
            _assert_inventory_redacted(value, f"{_path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_inventory_redacted(item, f"{_path}[{idx}]")


def _atomic_write_text(content: str, out_path: Path) -> Path:
    """Atomically write UTF-8 text via temporary file + fsync + os.replace."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_inventory(inventory: dict[str, Any], out_path: Path) -> Path:
    """Validate redaction and atomically write ``inventory.json``."""
    _assert_inventory_redacted(inventory)
    payload = json.dumps(inventory, indent=2, sort_keys=False) + "\n"
    return _atomic_write_text(payload, Path(out_path))


def _format_metric(val: float | None, *, unit: str = "", signed: bool = False, decimals: int = 2) -> str:
    """Format an optional float metric with consistent precision and optional unit."""
    if val is None:
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    rendered = fmt.format(val)
    return f"{rendered} {unit}".strip() if unit else rendered


def _format_delta(measured: float | None, ref: float, *, unit: str = "", decimals: int = 2) -> str:
    """Format signed difference (measured - reference) without forcing a match."""
    if measured is None:
        return "N/A"
    return _format_metric(measured - ref, unit=unit, signed=True, decimals=decimals)


def _normalize_suite_entry(
    suite: str,
    raw_entry: Any,
    *,
    cuda_available: bool,
) -> tuple[str, str, str]:
    """Return ``(status, summary, command)`` for one legacy test suite."""
    default_cmd = f"python -m pytest -q {suite}"
    if raw_entry is None:
        if not cuda_available and suite != "tests/test_runs_and_area.py":
            return "BLOCKED", "Blocked: CUDA / Sionna RT stack unavailable on host", default_cmd
        return "BLOCKED", "Not executed in this preflight pass", default_cmd

    if isinstance(raw_entry, str):
        return raw_entry.upper(), "-", default_cmd

    if isinstance(raw_entry, dict):
        status = str(raw_entry.get("status", "BLOCKED")).upper()
        summary = str(raw_entry.get("summary") or raw_entry.get("reason") or "-")
        exit_code = raw_entry.get("exit_code")
        if exit_code is not None and f"exit={exit_code}" not in summary:
            summary = f"{summary} (exit={exit_code})" if summary != "-" else f"exit={exit_code}"
        cmd = str(raw_entry.get("command") or default_cmd)
        return status, summary, cmd

    return "BLOCKED", str(raw_entry), default_cmd


def build_reference_replay_report(
    inventory: dict[str, Any],
    archive_metrics: dict[str, Any] | None = None,
    suite_results: dict[str, Any] | None = None,
) -> str:
    """Build the Markdown ``reference_replay.md`` report separating MEASURED vs BLOCKED evidence."""
    cuda_available = bool(inventory.get("gpu", {}).get("cuda_available", False))
    gpu_launch_allowed = bool(inventory.get("gpu_launch_allowed", False))
    blockers: list[str] = list(inventory.get("blockers", []))
    git_info = inventory.get("git", {})
    host_info = inventory.get("host", {})
    raw_files = inventory.get("raw_files", {})

    is_measured = archive_metrics is not None and str(archive_metrics.get("status", "MEASURED")).upper() != "BLOCKED"
    replay_status = "MEASURED" if is_measured else "BLOCKED"
    run_name = str(archive_metrics.get("run_name", "vienna_archive_001")) if archive_metrics else "vienna_archive_001"

    lines: list[str] = [
        "# W1-01 Reference Replay & Preflight Report",
        "",
        f"- **Replay Status:** `{replay_status}`",
        f"- **Host GPU Launch Allowed:** `{gpu_launch_allowed}`",
        f"- **Archive Run Name:** `{run_name}`",
        f"- **Git Revision:** `{git_info.get('head') or 'unknown'}` (branch: `{git_info.get('branch') or 'unknown'}`, dirty: `{git_info.get('dirty')}`)",
        f"- **Python / Platform:** `{host_info.get('python_version', 'unknown')}` on `{host_info.get('os_platform', 'unknown')}`",
        f"- **Generated (UTC):** `{inventory.get('generated_utc', 'unknown')}`",
        "",
    ]

    if blockers:
        lines.append("## Active Blockers")
        lines.append("")
        for blocker in blockers:
            lines.append(f"- `{blocker}`")
        lines.append("")

    # Raw files table
    lines.extend(
        [
            "## Raw Input Fingerprints (Redacted)",
            "",
            "| Config Key | Exists | Size (bytes) | Hash Mode | SHA-256 |",
            "|---|---|---:|---|---|",
        ]
    )
    for key in RAW_PATH_KEYS:
        entry = raw_files.get(key, {})
        exists_str = "YES" if entry.get("exists") else "MISSING"
        size_str = str(entry["size_bytes"]) if entry.get("size_bytes") is not None else "-"
        hash_mode = str(entry.get("hash_mode", "missing"))
        sha = f"`{entry['sha256']}`" if entry.get("sha256") else "-"
        lines.append(f"| `{key}` | {exists_str} | {size_str} | `{hash_mode}` | {sha} |")
    lines.append("")

    # Legacy 4 test suites table
    lines.extend(
        [
            "## Legacy Test Suite Status",
            "",
            "| Suite | Status | Summary | Command |",
            "|---|---|---|---|",
        ]
    )
    suites_map = suite_results or {}
    for suite in LEGACY_TEST_SUITES:
        status, summary, cmd = _normalize_suite_entry(
            suite,
            suites_map.get(suite),
            cuda_available=cuda_available,
        )
        lines.append(f"| `{suite}` | `{status}` | {summary} | `{cmd}` |")
    lines.append("")

    # Historical README Reference Table (always shown clearly, separate from measured)
    b_ref = README_REFERENCE_METRICS["baseline"]
    c_ref = README_REFERENCE_METRICS["calibrated"]
    lines.extend(
        [
            "## README Historical Reference Values",
            "",
            "Historical benchmark values recorded in `README.md` (shown for comparison only; never substituted for measured evidence):",
            "",
            "| Metric | README Baseline | README Calibrated |",
            "|---|---:|---:|",
            f"| Tier-1 Per-`cell_id` Scanner MAE | `{b_ref['tier1_mae_db']:.2f} dB` | `{c_ref['tier1_mae_db']:.2f} dB` |",
            f"| 30% Unseen Spatial Holdout MAE | `{b_ref['holdout_mae_db']:.2f} dB` | `{c_ref['holdout_mae_db']:.2f} dB` |",
            f"| Tier-1 Per-`cell_id` Bias | `{b_ref['tier1_bias_db']:+.2f} dB` | `{c_ref['tier1_bias_db']:+.2f} dB` |",
            f"| Tier-1 Per-`cell_id` Corr `R` | `{b_ref['tier1_r']:.3f}` | `{c_ref['tier1_r']:.3f}` |",
            f"| 30% Holdout Corr `R` | `{b_ref['holdout_r']:.3f}` | `{c_ref['holdout_r']:.3f}` |",
            f"| Outdoor 2 km Hit-Rate | `{b_ref['outdoor_hit_rate_pct']:.1f}%` | `{c_ref['outdoor_hit_rate_pct']:.1f}%` |",
            "",
        ]
    )

    # Archival replay section: MEASURED vs BLOCKED
    lines.append(f"## Archival Replay Reconciliation (`{replay_status}`)")
    lines.append("")

    if is_measured and archive_metrics is not None:
        b_meas = archive_metrics.get("baseline", {}) or {}
        c_meas = archive_metrics.get("calibrated", {}) or {}
        lines.extend(
            [
                f"Isolated archival replay `{run_name}` was measured and compared against `README.md` historical values. "
                "Differences are logged directly without forcing a match. This archival replay is strictly isolated from "
                "Week 1–2 development tuning (`W1-05` uses fit-only calibration).",
                "",
                "| Metric | README Historical | Measured Archive | Delta (Measured - README) |",
                "|---|---:|---:|---:|",
                f"| Baseline Tier-1 MAE | `{b_ref['tier1_mae_db']:.2f} dB` | `{_format_metric(b_meas.get('tier1_mae_db'), unit='dB')}` | `{_format_delta(b_meas.get('tier1_mae_db'), b_ref['tier1_mae_db'], unit='dB')}` |",
                f"| Calibrated Tier-1 MAE | `{c_ref['tier1_mae_db']:.2f} dB` | `{_format_metric(c_meas.get('tier1_mae_db'), unit='dB')}` | `{_format_delta(c_meas.get('tier1_mae_db'), c_ref['tier1_mae_db'], unit='dB')}` |",
                f"| Baseline Holdout MAE | `{b_ref['holdout_mae_db']:.2f} dB` | `{_format_metric(b_meas.get('holdout_mae_db'), unit='dB')}` | `{_format_delta(b_meas.get('holdout_mae_db'), b_ref['holdout_mae_db'], unit='dB')}` |",
                f"| Calibrated Holdout MAE | `{c_ref['holdout_mae_db']:.2f} dB` | `{_format_metric(c_meas.get('holdout_mae_db'), unit='dB')}` | `{_format_delta(c_meas.get('holdout_mae_db'), c_ref['holdout_mae_db'], unit='dB')}` |",
                f"| Baseline Tier-1 Bias | `{b_ref['tier1_bias_db']:+.2f} dB` | `{_format_metric(b_meas.get('tier1_bias_db'), unit='dB', signed=True)}` | `{_format_delta(b_meas.get('tier1_bias_db'), b_ref['tier1_bias_db'], unit='dB')}` |",
                f"| Calibrated Tier-1 Bias | `{c_ref['tier1_bias_db']:+.2f} dB` | `{_format_metric(c_meas.get('tier1_bias_db'), unit='dB', signed=True)}` | `{_format_delta(c_meas.get('tier1_bias_db'), c_ref['tier1_bias_db'], unit='dB')}` |",
                f"| Baseline Tier-1 Corr `R` | `{b_ref['tier1_r']:.3f}` | `{_format_metric(b_meas.get('tier1_r'), decimals=3)}` | `{_format_delta(b_meas.get('tier1_r'), b_ref['tier1_r'], decimals=3)}` |",
                f"| Calibrated Tier-1 Corr `R` | `{c_ref['tier1_r']:.3f}` | `{_format_metric(c_meas.get('tier1_r'), decimals=3)}` | `{_format_delta(c_meas.get('tier1_r'), c_ref['tier1_r'], decimals=3)}` |",
                f"| Baseline Holdout Corr `R` | `{b_ref['holdout_r']:.3f}` | `{_format_metric(b_meas.get('holdout_r'), decimals=3)}` | `{_format_delta(b_meas.get('holdout_r'), b_ref['holdout_r'], decimals=3)}` |",
                f"| Calibrated Holdout Corr `R` | `{c_ref['holdout_r']:.3f}` | `{_format_metric(c_meas.get('holdout_r'), decimals=3)}` | `{_format_delta(c_meas.get('holdout_r'), c_ref['holdout_r'], decimals=3)}` |",
                "",
            ]
        )

        hashes = archive_metrics.get("artifact_hashes") or archive_metrics.get("run_hashes") or {}
        lines.append("### Archive Run Artifact Hashes")
        lines.append("")
        if hashes:
            lines.append("| Artifact | SHA-256 |")
            lines.append("|---|---|")
            for artifact_name, digest in sorted(hashes.items()):
                lines.append(f"| `{artifact_name}` | `{digest}` |")
        else:
            lines.append("- No archive artifact hashes supplied.")
        lines.append("")

        if archive_metrics.get("notes"):
            lines.append("### Notes")
            lines.append("")
            lines.append(str(archive_metrics["notes"]))
            lines.append("")
    else:
        reason_list = ", ".join(f"`{b}`" for b in blockers) if blockers else "`archive_metrics_not_provided`"
        lines.extend(
            [
                f"Status: **`BLOCKED`** — archival GPU replay was not executed ({reason_list}).",
                "",
                "Run the three `START_HERE.md` commands in a clean shell (without stale `VDT_CONFIG` or `VDT_RUN_NAME`) "
                "on an authorized CUDA data host to generate measured archival evidence isolated from development tuning:",
                "",
                "```powershell",
                *START_HERE_COMMANDS,
                "```",
                "",
                "Linux equivalent (`./run.sh`):",
                "",
                "```bash",
                "./run.sh --setup",
                "./run.sh --test",
                "./run.sh --run-name vienna_archive_001 --config config/default.yaml --prepare --build-scene --simulate --validate --calibrate",
                "```",
                "",
            ]
        )

    return "\n".join(lines)


def write_reference_replay_report(
    inventory: dict[str, Any],
    out_path: Path,
    archive_metrics: dict[str, Any] | None = None,
    suite_results: dict[str, Any] | None = None,
) -> Path:
    """Build and atomically write ``reference_replay.md``."""
    report = build_reference_replay_report(
        inventory,
        archive_metrics=archive_metrics,
        suite_results=suite_results,
    )
    return _atomic_write_text(report, Path(out_path))


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.experiments.preflight",
        description="W1-01 preflight host inventory and reference replay reporter (CPU-safe, zero GPU launches).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory where inventory.json and reference_replay.md will be written atomically.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config path (defaults to config/default.yaml).",
    )
    parser.add_argument(
        "--no-sha256",
        action="store_true",
        help="Skip SHA-256 hashing of raw files for rapid metadata inspection.",
    )
    parser.add_argument(
        "--fast-large-file-bytes",
        type=int,
        default=None,
        help="Optional byte threshold for deterministic head+tail sampled hashing of large files.",
    )
    parser.add_argument(
        "--fail-on-blocked",
        action="store_true",
        help="Exit with code 2 if host status is BLOCKED.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for CPU-safe preflight inventory and report generation."""
    args = _build_arg_parser().parse_args(argv)
    cfg = load_config(config_path=args.config) if args.config is not None else load_config()
    inventory = inspect_host(
        cfg,
        compute_sha256=not args.no_sha256,
        fast_large_file_bytes=args.fast_large_file_bytes,
    )
    inv_path = write_inventory(inventory, args.out_dir / "inventory.json")
    rep_path = write_reference_replay_report(inventory, args.out_dir / "reference_replay.md")

    summary = {
        "status": inventory["status"],
        "gpu_launch_allowed": inventory["gpu_launch_allowed"],
        "raw_files_complete": inventory["raw_files_complete"],
        "missing_raw_files": inventory["missing_raw_files"],
        "blockers": inventory["blockers"],
        "inventory_path": str(inv_path),
        "report_path": str(rep_path),
    }
    print(json.dumps(summary, indent=2))
    if args.fail_on_blocked and not inventory["gpu_launch_allowed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
