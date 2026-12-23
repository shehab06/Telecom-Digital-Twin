"""Export compact, portable result snapshots without copying ray caches."""
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/content/drive")
EXTENSIONS = {".csv", ".json", ".yaml", ".yml", ".png", ".svg", ".pdf", ".md"}


def destination():
    override = os.getenv("VDT_RESULTS_DIR")
    target = Path(override).expanduser().resolve() if override else DRIVE / "MyDrive/Telecom-Digital-Twin/results"
    if target.is_relative_to(DRIVE) and not (DRIVE.is_mount() and (DRIVE / "MyDrive").is_dir()):
        raise SystemExit("Mount Google Drive at /content/drive first or set VDT_RESULTS_DIR.")
    target.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target):
        pass
    return target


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
    if sys.argv[1] != "check":
        export(ROOT, target, sys.argv[1])
