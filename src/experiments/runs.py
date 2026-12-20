"""Isolated experiment trial management, atomic persistence, cache identity, and Manifest v1."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from src.config import DEFAULT_CONFIG_PATH, ROOT_DIR, _build_paths, sanitize_run_name
from src.simulator import auto_batch_size_for_grid, build_worker_env

MANIFEST_SCHEMA_VERSION: str = "1.0"
VALID_TRIAL_STATUSES: frozenset[str] = frozenset({"RUNNING", "COMPLETED", "FAILED", "INCOMPLETE"})
MANIFEST_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "run_id",
    "parent_id",
    "git_sha",
    "dirty_diff_hash",
    "input_hashes",
    "scene_hashes",
    "split_hash",
    "config_hash",
    "resolved_settings",
    "material_vector",
    "cell_table_hash",
    "rt_seed",
    "optimizer_seed",
    "device",
    "versions",
    "start_utc",
    "duration_s",
    "trace_calls",
    "peak_vram_mib",
    "status",
    "reason",
    "chunk_retries",
)

_STANDARD_SCENE_FILES: tuple[str, ...] = (
    "scene.xml",
    "terrain.ply",
    "buildings.ply",
    "meas_2km.ply",
)
_STANDARD_PROCESSED_FILES: tuple[str, ...] = (
    "opA_cells_4km.parquet",
    "outdoor_mask_2km.npy",
    "raster_meta.json",
    "opA_scanner_4km.parquet",
    "opA_phone_4km.parquet",
    "opA_towers_4km.gpkg",
)
_CODE_IGNORE_PARTS: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache"})
_CODE_IGNORE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".pyd", ".so", ".egg-info"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _canonicalize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "__NaN__"
        if math.isinf(obj):
            return "__+Inf__" if obj > 0 else "__-Inf__"
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return _canonicalize_for_json(float(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_canonicalize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_json(x) for x in obj]
    return str(obj)


def _atomic_tmp_path(target: Path) -> Path:
    return target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write raw bytes using temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(target)
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _fsync_directory(target.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text using temp file + fsync + os.replace."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(
    path: Path,
    payload: dict[str, Any] | list[Any],
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> Path:
    """Atomically serialize JSON to disk using temp file + fsync + os.replace."""
    rendered = json.dumps(payload, indent=indent, sort_keys=sort_keys, default=_json_default) + "\n"
    return atomic_write_text(path, rendered)


def atomic_write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically serialize YAML to disk using temp file + fsync + os.replace."""
    rendered = yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)
    return atomic_write_text(path, rendered)


def atomic_save_config_snapshot(cfg: Mapping[str, Any], out_path: Path | None = None) -> Path:
    """Atomically persist a clean YAML snapshot (excluding runtime paths/run_name)."""
    target = Path(out_path) if out_path is not None else Path(cfg["paths"]["config_snapshot_yaml"])
    clean_cfg = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ("paths", "run_name")}
    return atomic_write_yaml(target, clean_cfg)


def atomic_save_npy(path: Path, arr: np.ndarray) -> Path:
    """Atomically save a NumPy array via an open binary file handle (preventing .tmp.npy)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(target)
    try:
        with tmp.open("wb") as f:
            np.save(f, np.asarray(arr))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _fsync_directory(target.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_parquet(path: Path, df: pd.DataFrame, *, index: bool = False) -> Path:
    """Atomically save a Parquet table using temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(target)
    try:
        with tmp.open("wb") as f:
            df.to_parquet(f, index=index)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _fsync_directory(target.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def append_event(events_path: Path, event: Mapping[str, Any]) -> None:
    """Append a single JSON event line with flush + fsync."""
    target = Path(events_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = dict(event)
    record.setdefault("ts_utc", _utc_now_iso())
    line = json.dumps(record, separators=(",", ":"), default=_json_default) + "\n"
    with target.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_events(events_path: Path) -> list[dict[str, Any]]:
    """Read JSONL events, tolerating and skipping a truncated/corrupt trailing line."""
    target = Path(events_path)
    if not target.exists():
        return []
    raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    non_empty = [ln for ln in raw_lines if ln.strip()]
    events: list[dict[str, Any]] = []
    last_idx = len(non_empty) - 1
    for idx, line in enumerate(non_empty):
        try:
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError("JSONL event must be a JSON object.")
        except Exception as exc:
            if idx == last_idx:
                # Tolerate truncated/corrupt trailing line after a hard worker crash
                break
            raise ValueError(f"Corrupt JSONL line {idx + 1} in {target}: {exc}") from exc
        events.append(parsed)
    return events


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-hash a file on disk using SHA-256."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Hash an arbitrary JSON-compatible structure deterministically."""
    canonical = _canonicalize_for_json(obj)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(payload.encode("utf-8"))


def hash_files(paths: Mapping[str, Path | str | None]) -> dict[str, str | None]:
    """Hash a mapping of artifact names to file paths (None if missing)."""
    out: dict[str, str | None] = {}
    for key in sorted(paths.keys()):
        raw = paths[key]
        if raw is None:
            out[key] = None
            continue
        p = Path(raw)
        out[key] = sha256_file(p) if p.is_file() else None
    return out


def hash_cell_table(cells: pd.DataFrame | Path | str | None) -> str | None:
    """Compute an order-sensitive canonical SHA-256 digest of a cell table."""
    if cells is None:
        return None
    if isinstance(cells, (str, Path)):
        p = Path(cells)
        if not p.is_file():
            return None
        df = pd.read_parquet(p)
    else:
        df = cells

    h = hashlib.sha256()
    cols = [str(c) for c in df.columns]
    h.update(json.dumps({"columns": cols, "nrows": int(len(df))}, separators=(",", ":")).encode("utf-8"))
    for row in df.itertuples(index=False, name=None):
        norm_row = [_canonicalize_for_json(None if pd.isna(v) else v) for v in row]
        h.update(b"\n")
        h.update(json.dumps(norm_row, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    return h.hexdigest()


def compute_code_digest(repo_root: Path = ROOT_DIR) -> str:
    """Compute a deterministic SHA-256 digest scoped to src/ and config/ only."""
    root = Path(repo_root).resolve()
    h = hashlib.sha256()
    for subdir in ("src", "config"):
        base = root / subdir
        if not base.exists():
            continue
        files: list[Path] = []
        for candidate in base.rglob("*"):
            if not candidate.is_file():
                continue
            rel_parts = candidate.relative_to(root).parts
            if any(part in _CODE_IGNORE_PARTS for part in rel_parts):
                continue
            if candidate.suffix in _CODE_IGNORE_SUFFIXES or candidate.name == ".DS_Store":
                continue
            files.append(candidate)
        for fpath in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
            rel = fpath.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(sha256_file(fpath).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def get_git_provenance(repo_root: Path = ROOT_DIR) -> tuple[str, str]:
    """Return (git_sha, dirty_diff_hash) for the repository without raising on non-git dirs."""
    root = Path(repo_root).resolve()
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        git_sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 and sha_proc.stdout.strip() else "unknown"
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        diff_proc = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(root),
            capture_output=True,
            check=False,
        )
        h = hashlib.sha256()
        if status_proc.returncode == 0:
            h.update(status_proc.stdout.encode("utf-8"))
        h.update(b"\x00")
        if diff_proc.returncode == 0:
            h.update(diff_proc.stdout)
        return git_sha, h.hexdigest()
    except OSError:
        return "unknown", sha256_bytes(b"")


def collect_library_versions() -> dict[str, str | None]:
    """Collect installed library versions purely via importlib.metadata (zero GPU imports)."""
    pkg_names = ("numpy", "pandas", "pyyaml", "pyarrow", "sionna-rt", "mitsuba", "drjit")
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in pkg_names:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def compute_cache_identity(
    *,
    code_digest: str,
    input_hashes: Mapping[str, str | None],
    scene_hashes: Mapping[str, str | None],
    outdoor_mask_hash: str | None,
    split_hash: str | None,
    ray_tracing: Mapping[str, Any],
    rf_config: Mapping[str, Any],
    material_vector: Any,
    cell_table_hash: str | None,
    carriers: Sequence[int] | int | None,
    grid_resolution: Mapping[str, Any],
    batch_size: int | None,
    rt_seed: int | None,
    loop_mode: str | None,
    versions: Mapping[str, str | None],
    device: str,
    scoring_config: Mapping[str, Any] | None = None,
    optimizer_seed: int | None = None,
    scene_materials: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 cache identity hashing all effective numerical inputs."""
    carrier_list: list[int] | None
    if carriers is None:
        carrier_list = None
    elif isinstance(carriers, int):
        carrier_list = [int(carriers)]
    else:
        carrier_list = [int(c) for c in carriers]

    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "code_digest": str(code_digest),
        "input_hashes": dict(input_hashes),
        "scene_hashes": dict(scene_hashes),
        "outdoor_mask_hash": outdoor_mask_hash,
        "split_hash": split_hash,
        "ray_tracing": dict(ray_tracing),
        "rf_config": dict(rf_config),
        "material_vector": material_vector,
        "scene_materials": dict(scene_materials) if scene_materials is not None else None,
        "cell_table_hash": cell_table_hash,
        "carriers": carrier_list,
        "grid_resolution": dict(grid_resolution),
        "batch_size": int(batch_size) if batch_size is not None else None,
        "rt_seed": int(rt_seed) if rt_seed is not None else None,
        "loop_mode": str(loop_mode) if loop_mode is not None else None,
        "versions": {
            k: versions.get(k)
            for k in sorted(versions.keys())
            if k in ("sionna-rt", "mitsuba", "drjit", "numpy", "python")
        },
        "device": str(device),
        "optimizer_seed": optimizer_seed,
        "scoring_config": dict(scoring_config) if scoring_config is not None else None,
        "extra": dict(extra) if extra is not None else None,
    }
    return sha256_json(payload)


def _stage_directory_with_symlinks(
    dest_dir: Path,
    source_dir: Path,
    *,
    standard_names: Sequence[str],
    overrides: Mapping[str, Path | str | bytes] | None = None,
) -> Path:
    dest = Path(dest_dir)
    src = Path(source_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    override_map = dict(overrides or {})

    candidate_names: set[str] = set(standard_names)
    if src.is_dir():
        for entry in src.iterdir():
            if entry.is_file():
                candidate_names.add(entry.name)
    candidate_names.update(override_map.keys())

    for name in sorted(candidate_names):
        target = dest / name
        if target.exists() or target.is_symlink():
            target.unlink()
        if name in override_map:
            val = override_map[name]
            if isinstance(val, (bytes, bytearray)):
                atomic_write_bytes(target, bytes(val))
            else:
                src_override = Path(val).resolve()
                if not src_override.is_file():
                    raise FileNotFoundError(f"Override source file does not exist: {src_override}")
                try:
                    os.symlink(src_override, target)
                except OSError:
                    shutil.copy2(src_override, target)
        else:
            src_file = src / name
            if not src_file.is_file():
                continue
            try:
                os.symlink(src_file.resolve(), target)
            except OSError:
                shutil.copy2(src_file, target)
    return dest


def stage_self_contained_scene(
    run_dir: Path,
    source_scene_dir: Path,
    *,
    overrides: Mapping[str, Path | str | bytes] | None = None,
) -> Path:
    """Populate a self-contained run_dir/scene/ using read-only symlinks for unchanged files."""
    dest = _stage_directory_with_symlinks(
        Path(run_dir) / "scene",
        source_scene_dir,
        standard_names=_STANDARD_SCENE_FILES,
        overrides=overrides,
    )
    if not (dest / "scene.xml").exists():
        raise FileNotFoundError(f"Staged scene directory {dest} is missing required scene.xml.")
    return dest


def stage_self_contained_processed(
    run_dir: Path,
    source_processed_dir: Path,
    *,
    overrides: Mapping[str, Path | str | bytes] | None = None,
) -> Path:
    """Populate a self-contained run_dir/processed/ using read-only symlinks for unchanged files."""
    dest = _stage_directory_with_symlinks(
        Path(run_dir) / "processed",
        source_processed_dir,
        standard_names=_STANDARD_PROCESSED_FILES,
        overrides=overrides,
    )
    if not ((dest / "opA_cells_4km.parquet").exists() or (dest / "raster_meta.json").exists()):
        raise FileNotFoundError(
            f"Staged processed directory {dest} must contain opA_cells_4km.parquet or raster_meta.json "
            "so _build_paths resolves it inside subprocess workers."
        )
    return dest


def verify_build_paths_consistency(
    cfg: Mapping[str, Any],
    *,
    expected_scene_dir: Path | None = None,
    expected_processed_dir: Path | None = None,
    check_snapshot_path: bool = True,
) -> dict[str, Path]:
    """Verify that src.config._build_paths resolves the exact scene and processed dirs for this trial."""
    paths = cfg["paths"]
    resolved = _build_paths(
        Path(paths["config_file"]),
        run_name=cfg.get("run_name"),
    )
    target_scene = Path(expected_scene_dir if expected_scene_dir is not None else paths["scene_dir"]).resolve()
    target_proc = Path(
        expected_processed_dir if expected_processed_dir is not None else paths["processed_dir"]
    ).resolve()

    if resolved["scene_dir"].resolve() != target_scene:
        raise ValueError(
            f"_build_paths scene_dir mismatch: resolved {resolved['scene_dir'].resolve()} != expected {target_scene}"
        )
    if resolved["processed_dir"].resolve() != target_proc:
        raise ValueError(
            f"_build_paths processed_dir mismatch: resolved {resolved['processed_dir'].resolve()} != expected {target_proc}"
        )
    if check_snapshot_path and resolved["config_snapshot_yaml"].resolve() != Path(paths["config_snapshot_yaml"]).resolve():
        raise ValueError(
            f"_build_paths config_snapshot_yaml mismatch: "
            f"resolved {resolved['config_snapshot_yaml'].resolve()} != expected {Path(paths['config_snapshot_yaml']).resolve()}"
        )
    return resolved


def _resolve_manifest_path(run_dir: Path) -> Path:
    exp_manifest = Path(run_dir) / "experiment" / "manifest.json"
    if exp_manifest.exists():
        return exp_manifest
    return Path(run_dir) / "manifest.json"


def can_reuse_completed(run_dir: Path, expected_identity: str) -> bool:
    """Return True iff run_dir holds a COMPLETED Manifest v1 with an identical cache identity."""
    manifest_path = _resolve_manifest_path(run_dir)
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(manifest, dict):
        return False
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        return False
    if manifest.get("status") != "COMPLETED":
        return False
    if any(field not in manifest for field in MANIFEST_REQUIRED_FIELDS):
        return False
    resolved = manifest.get("resolved_settings")
    if not isinstance(resolved, dict):
        return False
    return resolved.get("cache_identity") == expected_identity


@dataclass
class TrialSpec:
    """Specification for creating an isolated top-level trial or nested campaign evaluation."""

    run_id: str
    config_path: Path | str | None = None
    base_cfg: dict[str, Any] | None = None
    parent_id: str | None = None
    eval_id: str | None = None
    runs_root: Path | None = None
    rt_overrides: dict[str, Any] | None = None
    scene_overrides: dict[str, Any] | None = None
    rf_overrides: dict[str, Any] | None = None
    domain_overrides: dict[str, Any] | None = None
    validation_overrides: dict[str, Any] | None = None
    material_vector: Any = None
    cells_df: pd.DataFrame | None = None
    cells_path: Path | str | None = None
    input_files: dict[str, Path | str] | None = None
    scene_files: dict[str, Path | str] | None = None
    split_files: dict[str, Path | str] | None = None
    split_hash: str | None = None
    carriers: list[int] | None = None
    batch_size: int | None = None
    rt_seed: int | None = None
    optimizer_seed: int | None = None
    loop_mode: str = "symbolic"
    device: str | None = None
    scoring_config: dict[str, Any] | None = None
    resume_if_completed: bool = False
    custom_scene_dir: Path | str | None = None
    custom_processed_dir: Path | str | None = None
    repo_root: Path | None = None


class TrialContext:
    """Active isolated experiment trial with atomic manifest, event logging, and metric gating."""

    def __init__(
        self,
        *,
        cfg: dict[str, Any],
        run_dir: Path,
        experiment_dir: Path,
        config_snapshot_path: Path,
        manifest: dict[str, Any],
        identity: str,
        reused: bool = False,
    ) -> None:
        self.cfg: dict[str, Any] = cfg
        self.run_dir: Path = Path(run_dir)
        self.experiment_dir: Path = Path(experiment_dir)
        self.config_snapshot_path: Path = Path(config_snapshot_path)
        self.manifest_path: Path = self.experiment_dir / "manifest.json"
        self.metrics_path: Path = self.experiment_dir / "metrics.json"
        self.events_path: Path = self.experiment_dir / "events.jsonl"
        self.predictions_path: Path = self.experiment_dir / "predictions.parquet"
        self.manifest: dict[str, Any] = manifest
        self.identity: str = identity
        self.reused: bool = reused
        self._start_mono: float = time.monotonic()
        self._finalized: bool = reused and manifest.get("status") == "COMPLETED"

    def log_event(self, event: Mapping[str, Any]) -> None:
        """Append a structured event to events.jsonl."""
        append_event(self.events_path, event)

    def read_events(self) -> list[dict[str, Any]]:
        """Read all valid events from events.jsonl (tolerating a torn trailing line)."""
        return read_events(self.events_path)

    def record_trace_call(self, n: int = 1, chunk_retries: int = 0) -> None:
        """Increment manifest trace call and chunk retry counters."""
        self.manifest["trace_calls"] = int(self.manifest.get("trace_calls", 0)) + int(n)
        self.manifest["chunk_retries"] = int(self.manifest.get("chunk_retries", 0)) + int(chunk_retries)

    def set_peak_vram_mib(self, vram_mib: float | None) -> None:
        """Update peak VRAM measurement in MiB (None when unknown)."""
        self.manifest["peak_vram_mib"] = float(vram_mib) if vram_mib is not None else None

    def record_failure(self, reason: str, detail: str | Mapping[str, Any] | None = None) -> None:
        """Log a failure event to events.jsonl and record the failure reason on the manifest."""
        self.manifest["reason"] = str(reason)
        self.log_event(
            {
                "event": "failure",
                "run_id": self.manifest["run_id"],
                "reason": str(reason),
                "detail": detail,
            }
        )

    def publish_metrics(self, metrics: Mapping[str, Any]) -> Path:
        """Atomically publish metrics.json; refuses unless the trial is finalized as COMPLETED."""
        if self.manifest.get("status") != "COMPLETED":
            raise RuntimeError(
                f"Cannot publish metrics for trial {self.manifest['run_id']!r} with status="
                f"{self.manifest.get('status')!r}; trial must be finalized as 'COMPLETED'."
            )
        if self.manifest_path.is_file():
            disk_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if disk_manifest.get("status") != "COMPLETED":
                raise RuntimeError(
                    f"Cannot publish metrics: on-disk manifest status is {disk_manifest.get('status')!r}, not 'COMPLETED'."
                )
        out = atomic_write_json(self.metrics_path, dict(metrics))
        self.log_event({"event": "metrics_published", "run_id": self.manifest["run_id"], "path": str(out)})
        return out

    def finalize(
        self,
        status: str,
        reason: str = "",
        *,
        metrics: Mapping[str, Any] | None = None,
        peak_vram_mib: float | None = None,
    ) -> Path:
        """Atomically finalize manifest.json with terminal status, duration, and optional metrics."""
        if status not in VALID_TRIAL_STATUSES:
            raise ValueError(f"Invalid trial status {status!r}; expected one of {sorted(VALID_TRIAL_STATUSES)}.")
        if metrics is not None:
            if status != "COMPLETED":
                raise RuntimeError("Only COMPLETED trials can publish metrics.")
            # The terminal manifest is the commit marker for readers.
            atomic_write_json(self.metrics_path, dict(metrics))
        self.manifest["status"] = status
        self.manifest["reason"] = str(reason) if reason else ("" if status == "COMPLETED" else self.manifest.get("reason", ""))
        self.manifest["duration_s"] = round(max(0.0, time.monotonic() - self._start_mono), 6)
        if peak_vram_mib is not None:
            self.manifest["peak_vram_mib"] = float(peak_vram_mib)

        out = atomic_write_json(self.manifest_path, self.manifest)
        self._finalized = status in ("COMPLETED", "FAILED", "INCOMPLETE")
        self.log_event(
            {
                "event": "trial_finalized",
                "run_id": self.manifest["run_id"],
                "status": status,
                "reason": self.manifest["reason"],
                "duration_s": self.manifest["duration_s"],
                "trace_calls": self.manifest["trace_calls"],
                "chunk_retries": self.manifest["chunk_retries"],
            }
        )
        if metrics is not None:
            self.log_event({"event": "metrics_published", "run_id": self.manifest["run_id"], "path": str(self.metrics_path)})
        return out

    def build_worker_env(self, pg_path: Path | None = None) -> dict[str, str]:
        """Build a clean subprocess worker environment bound to this trial's atomic snapshot."""
        return build_worker_env(
            self.cfg,
            pg_path if pg_path is not None else (self.experiment_dir / "path_gain.npy"),
            explicit_config_path=self.config_snapshot_path,
            experiment_mode=True,
        )

    def __enter__(self) -> TrialContext:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if not self._finalized:
            if exc_type is not None:
                if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
                    self.record_failure(exc_type.__name__, str(exc_val))
                    self.finalize("INCOMPLETE", reason=f"{exc_type.__name__}: {exc_val}")
                else:
                    self.record_failure(exc_type.__name__, str(exc_val))
                    self.finalize("FAILED", reason=f"{exc_type.__name__}: {exc_val}")
            else:
                self.finalize("INCOMPLETE", reason="context_exited_without_finalize")
        return False


def _build_trial_paths(
    *,
    config_snapshot_path: Path,
    run_name: str | None,
    outputs_dir: Path,
    runs_root: Path,
    scene_dir: Path,
    processed_dir: Path,
) -> dict[str, Path]:
    data_dir = ROOT_DIR / "data"
    raw_dir = data_dir / "raw"
    return {
        "root": ROOT_DIR,
        "config_file": config_snapshot_path,
        "config_snapshot_yaml": config_snapshot_path,
        "data_dir": data_dir,
        "raw_dir": raw_dir,
        "processed_dir": processed_dir,
        "scene_dir": scene_dir,
        "outputs_dir": outputs_dir,
        "runs_dir": runs_root,
        "baseline_dir": outputs_dir / "baseline",
        "calibrated_dir": outputs_dir / "calibrated",
        "whatif_dir": outputs_dir / "whatif",
        "web_dir": ROOT_DIR / "web",
        "raw_cell_info_xlsx": raw_dir / "cell_info" / "cell_info_final_lte V2.xlsx",
        "raw_scanner_parquet": raw_dir / "scanner" / "scanner_data_lte.parquet",
        "raw_phone_parquet": raw_dir / "phone" / "phone_data_lte.parquet",
        "raw_bkm_tif": raw_dir / "city_model" / "bkm_complete_31287.tif",
        "raw_glm_tif": raw_dir / "city_model" / "glm_complete_31287.tif",
        "cells_parquet": processed_dir / "opA_cells_4km.parquet",
        "towers_gpkg": processed_dir / "opA_towers_4km.gpkg",
        "scanner_parquet": processed_dir / "opA_scanner_4km.parquet",
        "phone_parquet": processed_dir / "opA_phone_4km.parquet",
        "outdoor_mask_npy": processed_dir / "outdoor_mask_2km.npy",
        "scene_xml": scene_dir / "scene.xml",
        "meas_surface_ply": scene_dir / "meas_2km.ply",
    }


def _collect_scene_hashes(scene_dir: Path, explicit_scene_files: Mapping[str, Path | str] | None) -> dict[str, str | None]:
    if explicit_scene_files is not None:
        return hash_files(explicit_scene_files)
    mapping: dict[str, Path | str | None] = {name: scene_dir / name for name in _STANDARD_SCENE_FILES}
    return hash_files(mapping)


def _collect_input_hashes(
    cfg: Mapping[str, Any],
    explicit_input_files: Mapping[str, Path | str] | None,
) -> dict[str, str | None]:
    if explicit_input_files is not None:
        return hash_files(explicit_input_files)
    paths = cfg["paths"]
    defaults = {
        "cells_parquet": paths["cells_parquet"],
        "outdoor_mask_npy": paths["outdoor_mask_npy"],
        "scanner_parquet": paths["scanner_parquet"],
        "phone_parquet": paths["phone_parquet"],
    }
    return hash_files(defaults)


def create_trial(spec: TrialSpec) -> TrialContext:
    """Create and initialize an isolated trial (top-level or nested eval) with atomic Manifest v1."""
    repo_root = Path(spec.repo_root).resolve() if spec.repo_root is not None else ROOT_DIR
    default_runs_root = (ROOT_DIR / "outputs" / "runs").resolve()
    runs_root = Path(spec.runs_root).resolve() if spec.runs_root is not None else default_runs_root
    using_default_runs_root = runs_root == default_runs_root

    is_nested_eval = spec.eval_id is not None
    if is_nested_eval:
        campaign_id = sanitize_run_name(spec.parent_id or spec.run_id)
        eval_id = sanitize_run_name(spec.eval_id)
        campaign_dir = runs_root / campaign_id
        run_dir = campaign_dir / "experiment" / "evals" / eval_id
        experiment_dir = run_dir
        config_snapshot_path = run_dir / "config_snapshot.yaml"
        effective_run_name = campaign_id
        manifest_run_id = eval_id
        manifest_parent_id: str | None = campaign_id
        outputs_dir = campaign_dir
    else:
        clean_run_id = sanitize_run_name(spec.run_id)
        run_dir = runs_root / clean_run_id
        experiment_dir = run_dir / "experiment"
        config_snapshot_path = run_dir / "config_snapshot.yaml"
        effective_run_name = clean_run_id
        manifest_run_id = clean_run_id
        manifest_parent_id = sanitize_run_name(spec.parent_id) if spec.parent_id else None
        outputs_dir = run_dir

    # Load base configuration cleanly (never inheriting stale VDT_CONFIG/VDT_RUN_NAME!)
    if spec.base_cfg is not None:
        cfg = {k: copy.deepcopy(v) for k, v in spec.base_cfg.items() if k not in ("paths", "run_name")}
    else:
        cfg_src = Path(spec.config_path).resolve() if spec.config_path is not None else DEFAULT_CONFIG_PATH
        with cfg_src.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    # Apply explicit overrides cleanly
    if spec.domain_overrides:
        cfg.setdefault("domain", {}).update(copy.deepcopy(spec.domain_overrides))
    if spec.scene_overrides:
        cfg.setdefault("scene", {}).update(copy.deepcopy(spec.scene_overrides))
    if spec.rf_overrides:
        cfg.setdefault("rf", {}).update(copy.deepcopy(spec.rf_overrides))
    if spec.rt_overrides:
        cfg.setdefault("ray_tracing", {}).update(copy.deepcopy(spec.rt_overrides))
    if spec.validation_overrides:
        cfg.setdefault("validation", {}).update(copy.deepcopy(spec.validation_overrides))
    if spec.rt_seed is not None:
        cfg.setdefault("ray_tracing", {})["seed"] = int(spec.rt_seed)
    if spec.carriers is not None:
        cfg.setdefault("rf", {})["earfcns"] = [int(c) for c in spec.carriers]

    # Resolve scene_dir and processed_dir consistent with _build_paths semantics
    default_scene = ROOT_DIR / "data" / "scene"
    default_proc = ROOT_DIR / "data" / "processed"
    staged_scene = outputs_dir / "scene"
    staged_proc = outputs_dir / "processed"

    if spec.custom_scene_dir is not None:
        scene_dir = Path(spec.custom_scene_dir).resolve()
    elif (staged_scene / "scene.xml").exists():
        scene_dir = staged_scene.resolve()
    else:
        scene_dir = default_scene.resolve()

    if spec.custom_processed_dir is not None:
        processed_dir = Path(spec.custom_processed_dir).resolve()
    elif (staged_proc / "opA_cells_4km.parquet").exists() or (staged_proc / "raster_meta.json").exists():
        processed_dir = staged_proc.resolve()
    else:
        processed_dir = default_proc.resolve()

    cfg["run_name"] = effective_run_name
    cfg["paths"] = _build_trial_paths(
        config_snapshot_path=config_snapshot_path,
        run_name=effective_run_name,
        outputs_dir=outputs_dir,
        runs_root=runs_root,
        scene_dir=scene_dir,
        processed_dir=processed_dir,
    )

    # Verify _build_paths consistency when operating inside the canonical repo runs directory
    if using_default_runs_root and spec.custom_scene_dir is None and spec.custom_processed_dir is None:
        verify_build_paths_consistency(
            cfg,
            expected_scene_dir=scene_dir,
            expected_processed_dir=processed_dir,
            check_snapshot_path=not is_nested_eval,
        )

    # Compute provenance & canonical cache identity BEFORE creating/modifying any files on disk
    code_digest = compute_code_digest(repo_root)
    git_sha, dirty_diff_hash = get_git_provenance(repo_root)
    versions = collect_library_versions()
    device = str(spec.device) if spec.device is not None else "cpu"

    input_hashes = _collect_input_hashes(cfg, spec.input_files)
    scene_hashes = _collect_scene_hashes(scene_dir, spec.scene_files)
    outdoor_mask_path = cfg["paths"]["outdoor_mask_npy"]
    outdoor_mask_hash = sha256_file(outdoor_mask_path) if outdoor_mask_path.is_file() else None

    if spec.split_hash is not None:
        split_hash: str | None = str(spec.split_hash)
    elif spec.split_files is not None:
        split_hash = sha256_json(hash_files(spec.split_files))
    else:
        split_hash = None

    if spec.cells_df is not None:
        cell_table_hash = hash_cell_table(spec.cells_df)
    elif spec.cells_path is not None:
        cell_table_hash = hash_cell_table(Path(spec.cells_path))
    else:
        cell_table_hash = hash_cell_table(cfg["paths"]["cells_parquet"])

    rt_effective = dict(cfg.get("ray_tracing", {}))
    rt_seed = int(spec.rt_seed if spec.rt_seed is not None else rt_effective.get("seed", 42))
    rt_effective["seed"] = rt_seed

    dom = cfg.get("domain", {})
    n_cells = int(round((2.0 * float(dom.get("eval_half_m", 1000.0))) / float(dom.get("cell_size_m", 10.0))))
    if spec.batch_size is not None:
        eff_batch_size = int(spec.batch_size)
    else:
        eff_batch_size = auto_batch_size_for_grid(
            (n_cells, n_cells),
            int(rt_effective.get("samples_per_tx", 2_000_000)),
            refraction=bool(rt_effective.get("refraction", False)),
            max_depth=int(rt_effective.get("max_depth", 5)),
            ignore_env=True,
        )

    carriers = [int(c) for c in cfg.get("rf", {}).get("earfcns", [])]
    rf_section = cfg.get("rf", {})
    rf_identity = {
        "tx_array": rf_section.get("tx_array"),
        "rx_array": rf_section.get("rx_array"),
        "feeder_loss_db": rf_section.get("feeder_loss_db"),
        "noise_floor_dbm": rf_section.get("noise_floor_dbm"),
        "vehicle_loss_db": rf_section.get("vehicle_loss_db"),
    }
    scene_section = cfg.get("scene", {})
    scene_materials_identity = {
        "building_material": scene_section.get("building_material"),
        "building_thickness_m": scene_section.get("building_thickness_m"),
        "building_scattering_coefficient": scene_section.get("building_scattering_coefficient"),
        "ground_material": scene_section.get("ground_material"),
        "ground_thickness_m": scene_section.get("ground_thickness_m"),
        "ground_scattering_coefficient": scene_section.get("ground_scattering_coefficient"),
        "material_overrides": scene_section.get("material_overrides"),
    }
    grid_resolution = {
        "center_x": dom.get("center_x"),
        "center_y": dom.get("center_y"),
        "sim_half_m": dom.get("sim_half_m"),
        "eval_half_m": dom.get("eval_half_m"),
        "cell_size_m": dom.get("cell_size_m"),
        "rx_height_m": dom.get("rx_height_m"),
        "grid_shape": [n_cells, n_cells],
    }
    scoring_config = (
        dict(spec.scoring_config)
        if spec.scoring_config is not None
        else dict(cfg.get("validation", {}))
    )

    identity = compute_cache_identity(
        code_digest=code_digest,
        input_hashes=input_hashes,
        scene_hashes=scene_hashes,
        outdoor_mask_hash=outdoor_mask_hash,
        split_hash=split_hash,
        ray_tracing=rt_effective,
        rf_config=rf_identity,
        material_vector=spec.material_vector,
        scene_materials=scene_materials_identity,
        cell_table_hash=cell_table_hash,
        carriers=carriers,
        grid_resolution=grid_resolution,
        batch_size=eff_batch_size,
        rt_seed=rt_seed,
        loop_mode=spec.loop_mode,
        versions=versions,
        device=device,
        scoring_config=scoring_config,
        optimizer_seed=spec.optimizer_seed,
    )

    # Collision & explicit resume check
    manifest_file = experiment_dir / "manifest.json"
    trial_already_exists = manifest_file.exists() or config_snapshot_path.exists() or experiment_dir.exists()
    if trial_already_exists:
        if spec.resume_if_completed and can_reuse_completed(run_dir, identity):
            existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            return TrialContext(
                cfg=cfg,
                run_dir=run_dir,
                experiment_dir=experiment_dir,
                config_snapshot_path=config_snapshot_path,
                manifest=existing_manifest,
                identity=identity,
                reused=True,
            )
        reason_hint = (
            "existing trial is not COMPLETED or its cache identity does not match"
            if spec.resume_if_completed
            else "unique output directory is required (pass resume_if_completed=True to reuse a matching COMPLETED trial)"
        )
        raise FileExistsError(f"Trial directory collision at {run_dir}: {reason_hint}.")

    # Create directories and atomically persist config_snapshot.yaml + initial Manifest v1
    experiment_dir.mkdir(parents=True, exist_ok=False)
    atomic_save_config_snapshot(cfg, config_snapshot_path)

    clean_cfg = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ("paths", "run_name")}
    config_hash = sha256_json(clean_cfg)

    resolved_settings: dict[str, Any] = {
        "cache_identity": identity,
        "code_digest": code_digest,
        "config_snapshot_path": str(config_snapshot_path.resolve()),
        "scene_dir": str(scene_dir),
        "processed_dir": str(processed_dir),
        "outdoor_mask_hash": outdoor_mask_hash,
        "ray_tracing": rt_effective,
        "rt_overrides": copy.deepcopy(spec.rt_overrides) if spec.rt_overrides else {},
        "rf": rf_identity,
        "scene_materials": scene_materials_identity,
        "carriers": carriers,
        "grid_resolution": grid_resolution,
        "batch_size": eff_batch_size,
        "loop_mode": str(spec.loop_mode),
        "scoring_config": scoring_config,
    }

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": manifest_run_id,
        "parent_id": manifest_parent_id,
        "git_sha": git_sha,
        "dirty_diff_hash": dirty_diff_hash,
        "input_hashes": input_hashes,
        "scene_hashes": scene_hashes,
        "split_hash": split_hash,
        "config_hash": config_hash,
        "resolved_settings": resolved_settings,
        "material_vector": copy.deepcopy(spec.material_vector),
        "cell_table_hash": cell_table_hash,
        "rt_seed": rt_seed,
        "optimizer_seed": int(spec.optimizer_seed) if spec.optimizer_seed is not None else None,
        "device": device,
        "versions": versions,
        "start_utc": _utc_now_iso(),
        "duration_s": None,
        "trace_calls": 0,
        "peak_vram_mib": None,
        "status": "INCOMPLETE",
        "reason": "trial_in_progress",
        "chunk_retries": 0,
    }

    atomic_write_json(manifest_file, manifest)
    ctx = TrialContext(
        cfg=cfg,
        run_dir=run_dir,
        experiment_dir=experiment_dir,
        config_snapshot_path=config_snapshot_path,
        manifest=manifest,
        identity=identity,
        reused=False,
    )
    ctx.log_event(
        {
            "event": "trial_created",
            "run_id": manifest_run_id,
            "parent_id": manifest_parent_id,
            "cache_identity": identity,
        }
    )
    return ctx
