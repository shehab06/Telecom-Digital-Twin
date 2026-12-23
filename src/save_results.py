"""Export compact reports and persist resumable named Colab studies."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import threading
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/content/drive")
EXTENSIONS = {".csv", ".json", ".yaml", ".yml", ".png", ".svg", ".pdf", ".md"}


def destination():
    override = os.getenv("VDT_RESULTS_DIR")
    target = Path(override).expanduser().resolve() if override else DRIVE / "MyDrive/Telecom-Digital-Twin/results"
    if target.is_relative_to(DRIVE) and not (DRIVE.is_mount() and (DRIVE / "MyDrive").is_dir()):
        raise SystemExit(
            "Google Drive is not mounted. In a Colab notebook cell on this runtime, run:\n"
            "from google.colab import drive\ndrive.mount('/content/drive')\n"
            "Then rerun the SSH command. Use --no-save-results only for an ephemeral run."
        )
    target.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target):
        pass
    return target


def prepare_run(target, name, mode):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) or ".." in name or name.lower() == "default":
        raise SystemExit("Invalid material run name")
    local = ROOT / "outputs/runs" / name
    remote = target / "runs" / name
    if remote.resolve().is_relative_to(local.resolve()) or remote.is_symlink() or local.is_symlink():
        raise SystemExit("Use a separate results directory outside the local run")
    if mode == "start":
        if remote.exists() and any(remote.iterdir()):
            raise SystemExit(f"Drive run {name} exists. Use --resume or a new --run-name.")
        remote.mkdir(parents=True, exist_ok=True)
    elif not local.exists():
        if not (remote / "config_snapshot.yaml").is_file():
            raise SystemExit(f"No saved run found at {remote}")
        local.parent.mkdir(parents=True, exist_ok=True)
        print(f"Restoring {name} from {remote}", file=sys.stderr)
        with TemporaryDirectory(dir=local.parent) as tmp:
            staging = Path(tmp) / name
            shutil.copytree(remote, staging, ignore=shutil.ignore_patterns("*.partial"))
            staging.rename(local)
    elif not remote.exists():
        remote.mkdir(parents=True)
    print(remote)


# Only the orchestrator writes the backup. Never put GPU scratch files on Drive.
_synced = {}
_sync_lock = threading.Lock()


def sync_run(run_dir):
    backup = os.getenv("VDT_PERSIST_DIR")
    if not backup:
        return
    run_dir = Path(run_dir)
    target = Path(backup)
    if run_dir.resolve() != (ROOT / "outputs/runs" / target.name).resolve():
        return
    resolved_target = target.resolve()
    if not target.is_dir() or (
        resolved_target.is_relative_to(DRIVE)
        and not (DRIVE.is_mount() and (DRIVE / "MyDrive").is_dir())
    ):
        raise RuntimeError(f"Results storage disconnected: {target}")
    # Publish completion markers after the files that they certify.
    markers = {"prepared.json", "history.json", "calibration.json", "comparison.json"}
    def priority(p):
        if p.name in markers or p.name.endswith("_done.json"):
            return 2
        return int(p.suffix == ".json")

    with _sync_lock:
        for path in sorted(run_dir.rglob("*"), key=priority):
            if (not path.is_file() or path.is_symlink() or path.name.startswith((".", "_worker_", "_cal_"))
                    or ".tmp" in path.name or path.name.endswith(".partial")):
                continue
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            stamp = (info.st_mtime_ns, info.st_size)
            if _synced.get(path) == stamp:
                continue
            dest = target / path.relative_to(run_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, suffix=".partial", delete=False) as stream:
                partial = Path(stream.name)
            try:
                shutil.copyfile(path, partial)
                if partial.stat().st_size != info.st_size:
                    raise OSError(f"Incomplete copy of {path}")
                partial.replace(dest)
            except FileNotFoundError:
                continue
            finally:
                partial.unlink(missing_ok=True)
            _synced[path] = stamp


def files(root):
    for folder in ("baseline", "calibrated", "whatif", "runs", "phase2", "split_comparison", "materials"):
        base = root / "outputs" / folder
        for parent, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d not in {"traces", "processed", "scene"}]
            for name in names:
                path = Path(parent) / name
                history = "materials" in path.relative_to(root / "outputs").parts and path.suffix == ".jsonl"
                if not name.startswith(".") and (path.suffix.lower() in EXTENSIONS or history):
                    yield path
    for path in (root / "results").glob("*/runs/**/*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            yield path


def export(root, target, stage):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    final = target / f"Vienna-{stamp}-{stage}.zip"
    with NamedTemporaryFile(dir=target, suffix=".partial", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            for path in files(root):
                if path.resolve().is_relative_to(root) and not path.is_symlink():
                    archive.write(path, path.relative_to(root))
            if not archive.namelist():
                raise SystemExit("No generated results found to save.")
            for path in (root / "config").glob("*.yaml"):
                if not path.is_symlink():
                    archive.write(path, path.relative_to(root))
        partial.replace(final)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved results to {final}")


if __name__ == "__main__":
    target = destination()
    stage = sys.argv[1]
    if stage in ("start", "restore"):
        prepare_run(target, sys.argv[2], stage)
    elif stage == "sync":
        name = sys.argv[2]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) or ".." in name or name.lower() == "default":
            raise SystemExit("Invalid run name")
        local = ROOT / "outputs/runs" / name
        remote = target / "runs" / name
        if remote.resolve().is_relative_to(local.resolve()) or remote.is_symlink() or local.is_symlink():
            raise SystemExit("Use a separate results directory outside the local run")
        if local.is_dir():
            remote.mkdir(parents=True, exist_ok=True)
            os.environ["VDT_PERSIST_DIR"] = str(remote)
            sync_run(local)
    elif stage != "check":
        export(ROOT, target, stage)
