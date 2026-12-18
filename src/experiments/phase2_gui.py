"""Translate Studio choices to CLI arguments and serve published experiment tables."""
import csv
import json
import re
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.config import PHASE2_INPUTS, ROOT_DIR, sanitize_run_name
from src.experiments.reports import CATEGORIES, NOTES, RESULTS
from src.experiments.solver_matrix import factorial_profiles

PROFILES = {name: {"group": group, **rt} for name, group, rt in factorial_profiles()}
TABLES = ("results", "fit", "screening", "failures", "per_carrier", "offsets", "gradients", "slab")
DOWNLOADS = {"report.md", "plots/overview.png", "configs/settings.json", "configs/source.yaml",
             *(name + ".csv" for name in TABLES)}


class Phase2Request(BaseModel, extra="forbid"):
    source: str
    stage: Literal["validation", "calibration", "solver", "materials"]
    side: Literal[100, 150, 200] = 150
    panel: int = Field(2, ge=1, le=64)
    batch: int = Field(8, ge=1, le=96)
    cost: float = Field(.1, ge=0, le=100, allow_inf_nan=False)
    rho: float = Field(.8, gt=0, le=1, allow_inf_nan=False)
    minutes: float = Field(60, ge=0, le=1440, allow_inf_nan=False)
    full: bool = False
    sweep: bool = False
    gradient: bool = False
    profiles: list[str] = Field(default_factory=list, max_length=188)

    @field_validator("source")
    @classmethod
    def validate_source(cls, value):
        return sanitize_run_name(value)

    def command(self):
        if self.gradient and self.stage != "materials":
            raise ValueError("Gradient checks require Materials.")
        if (self.sweep or self.full or self.profiles) and self.stage != "solver":
            raise ValueError("Profile selection requires Solver.")
        if self.profiles and (not self.sweep or not set(self.profiles) <= PROFILES.keys()):
            raise ValueError("Choose valid profiles for a solver sweep.")
        folder = ROOT_DIR / "outputs" / "runs" / self.source
        inputs = ("config_snapshot.yaml", "processed/opA_scanner_4km.parquet") if self.stage == "validation" else PHASE2_INPUTS
        missing = [path for path in inputs if not (folder / path).is_file()]
        if missing:
            raise ValueError(f"Run {self.source} is missing {', '.join(missing)}. Prepare the run first.")
        args = ["-m", "src.experiments.phase2", self.source, self.stage]
        for key in ("side", "panel", "batch", "cost", "rho", "minutes"):
            args.extend(["--" + key, str(getattr(self, key))])
        for key in ("full", "sweep", "gradient"):
            if getattr(self, key):
                args.append("--" + key)
        if self.profiles:
            args.extend(["--profiles", *dict.fromkeys(self.profiles)])
        return self.source, folder / "config_snapshot.yaml", tuple(args)


def saved_settings():
    """Recover solver or scattering settings even when a paused study has no report."""
    root = ROOT_DIR / "outputs/phase2"
    saved = []
    for path in root.glob("*/*/*/settings.json"):
        try:
            if (path.resolve() != path or not re.fullmatch("[a-f0-9]{12}", path.parent.name)
                    or not re.fullmatch("[a-f0-9]{16}", path.parents[1].name)):
                continue
            fields = json.loads(path.read_text(encoding="utf-8"))
            if fields.get("profiles") is None:
                fields["profiles"] = []
            request = Phase2Request(**fields)
            if request.source != path.parents[2].name:
                continue
            request.command()
            saved.append(dict(modified=path.stat().st_mtime, options=request.model_dump(), key=path.parent.name))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return sorted(saved, key=lambda s: s["modified"], reverse=True)


def report_file(study, file):
    parts = study.split("/")
    if parts[0] not in CATEGORIES.values() or file not in DOWNLOADS:
        raise ValueError("Unknown report or file.")
    if len(parts) != 1:
        if (len(parts) != 4 or parts[1] != "runs" or sanitize_run_name(parts[2]) != parts[2]
                or not re.fullmatch(r"[a-f0-9]{16}(-[a-f0-9]{12})?", parts[3])):
            raise ValueError("Unknown study.")
    path = RESULTS / study / file
    if path.resolve() != path or not path.is_file():
        raise ValueError("Report file unavailable.")
    return path


def catalog():
    entries = []
    for stage, directory in CATEGORIES.items():
        root = RESULTS / directory
        for folder in [root, *root.glob("runs/*/*")]:
            key = folder.relative_to(RESULTS).as_posix()
            try:
                path = report_file(key, "configs/settings.json")
                meta = json.loads(path.read_text(encoding="utf-8"))
                report_file(key, "report.md")
                tables = [t for t in meta["tables"] if t in TABLES and (folder / f"{t}.csv").is_file()]
                if "results" not in tables:
                    continue
                entries.append(dict(key=key, stage=stage, title=meta["title"], tables=tables,
                                    context=meta["context"].replace("**", "") + " " + meta.get("note", NOTES[stage]),
                                    modified=path.stat().st_mtime if folder != root else 0))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue  # One incomplete local report must not hide the other studies.
    return sorted(entries, key=lambda entry: entry["modified"], reverse=True)


def reports(study="", table="results"):
    if not study:
        return {"profiles": PROFILES, "studies": catalog(), "saved": saved_settings()}
    if table not in TABLES:
        raise ValueError("Unknown experiment table.")
    path = report_file(study, table + ".csv")
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            rows = list(reader)
            if not rows or any(None in row or None in row.values() for row in rows):
                raise ValueError("Incomplete result table.")
            return {"rows": rows}
    except (OSError, csv.Error, UnicodeError) as exc:
        raise ValueError("Cannot read this result table.") from exc


report_routes = APIRouter()


@report_routes.get("/api/phase2")
def get_phase2(study: str = "", table: str = "results") -> dict:
    try:
        return reports(study, table)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@report_routes.get("/api/phase2/file")
def download_experiment(study: str, file: str) -> FileResponse:
    try:
        path = report_file(study, file)
        return FileResponse(path, filename=path.name, headers={"Cache-Control": "no-store"},
                            content_disposition_type="inline" if file.endswith(".png") else "attachment")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# Read-only entry point for machines with no prepared simulation or GPU.
viewer = FastAPI(title="Vienna experiment reports")
viewer.include_router(report_routes)
viewer.mount("/static", StaticFiles(directory=ROOT_DIR / "web"), name="static")


@viewer.get("/")
def view_results():
    return FileResponse(ROOT_DIR / "web/results.html")
