"""Studio adapter for named Phase 2 experiments and their saved reports."""
import csv
import json
import re
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from src.config import ROOT_DIR, sanitize_run_name
from src.experiments.solver_matrix import factorial_profiles

PROFILES = {name: {"group": group, **rt} for name, group, rt in factorial_profiles()}


class Phase2Request(BaseModel):
    source: str
    stage: Literal["fit", "pilot", "factorial", "matrix", "tpe", "sensitivity", "gradient"]
    side: Literal[100, 150, 200] = 150
    panel: int = Field(2, ge=1, le=64)
    batch: int = Field(8, ge=1, le=96)
    trials: int = Field(12, ge=1, le=48)
    cost: float = Field(.1, ge=0, le=100, allow_inf_nan=False)
    rho: float = Field(.8, gt=0, le=1, allow_inf_nan=False)
    minutes: int = Field(60, ge=0, le=1440)
    full: bool = False
    profiles: list[str] = Field(default_factory=list, max_length=188)

    def command(self):
        name = sanitize_run_name(self.source)
        folder = ROOT_DIR / "outputs" / "runs" / name
        required = ["config_snapshot.yaml", "scene/scene.xml", "scene/meas_2km.ply",
                    "processed/opA_cells_4km.parquet", "processed/opA_scanner_4km.parquet",
                    "processed/outdoor_mask_2km.npy"]
        if not all((folder / path).is_file() for path in required):
            raise ValueError("Select a named run with prepared data and a built scene.")
        args = ["-m", "src.experiments.phase2", name, self.stage]
        for key in ("side", "panel", "batch", "trials", "cost", "rho", "minutes"):
            args.extend(["--" + key, str(getattr(self, key))])
        if self.full:
            args.append("--full")
        if self.profiles:
            if self.stage != "factorial" or not set(self.profiles) <= PROFILES.keys():
                raise ValueError("Select valid profiles for the factorial experiment.")
            args.extend(["--profiles", *dict.fromkeys(self.profiles)])
        return name, folder / required[0], tuple(args)


def reports(source, study):
    root = ROOT_DIR / "outputs" / "phase2" / sanitize_run_name(source)
    entries = {}
    for folder in root.glob("*"):
        if not re.fullmatch("[0-9a-f]{16}", folder.name):
            continue
        for path in [folder / "bias_fit.csv", folder / "gradient_report.json",
                     *folder.glob("*/settings.json")]:
            if not path.is_file():
                continue
            if path.name == "settings.json":
                if not re.fullmatch("[0-9a-f]{12}", path.parent.name):
                    continue
                settings = json.loads(path.read_text(encoding="utf-8"))
                key = folder.name + "/" + path.parent.name
                ledger = path.parent / "solver_matrix.csv"
                stage = settings["stage"]
                modified = (ledger if ledger.exists() else path).stat().st_mtime
            else:
                stage = "fit" if path.suffix == ".csv" else "gradient"
                key = folder.name + "/" + stage
                settings = {}
                modified = path.stat().st_mtime
            entries[key] = dict(key=key, stage=stage, modified=modified, settings=settings)
    studies = sorted(entries.values(), key=lambda row: row["modified"], reverse=True)
    result = dict(studies=studies, rows=[])
    if not studies:
        return result
    if study not in entries:
        study = studies[0]["key"]
    digest, suffix = study.split("/")
    result["key"] = study
    folder = root / digest
    if suffix == "gradient":
        result["gradient"] = json.loads((folder/"gradient_report.json").read_text(encoding="utf-8"))
        return result
    if suffix == "fit":
        path = folder / "bias_fit.csv"
    else:
        folder = folder / suffix
        path = folder / "solver_matrix.csv"
        for key in ("rank", "repeat_noise"):
            meta = folder / (key + ".json")
            if meta.exists():
                result[key] = json.loads(meta.read_text(encoding="utf-8"))
        profile = folder / "provisional_profile.yaml"
        if profile.exists():
            result["decision"] = yaml.safe_load(profile.read_text(encoding="utf-8"))
            config = yaml.safe_load((folder.parent/"config_snapshot.yaml").read_text(encoding="utf-8"))
            config["ray_tracing"] = result["decision"]["ray_tracing"]
            result["config"] = config
            result["yaml"] = yaml.safe_dump(config, sort_keys=False)
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            result["rows"] = list(csv.DictReader(f))
    return result
