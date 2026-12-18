"""CPU-only regression checks for the migrated evidence, report UI and runner."""
import asyncio
import json
import shutil
import sys
from urllib.parse import urlencode
from zipfile import ZipFile

import pandas as pd
import pytest

from src.config import PHASE2_INPUTS
from src.experiments import phase2, phase2_gui as gui, reports


def test_archive_rebuild_is_independent_of_ignored_outputs(tmp_path):
    shutil.copytree(reports.RESULTS / "archive", tmp_path / "archive")
    reports.rebuild_archive(tmp_path)
    for directory in reports.CATEGORIES.values():
        dest = tmp_path / directory
        assert (dest / "plots/overview.png").read_bytes().startswith(b"\x89PNG")
        for path in [dest / "report.md", *dest.glob("*.csv")]:
            assert path.read_text() == (reports.RESULTS / directory / path.name).read_text()
    with ZipFile(tmp_path / "archive/evidence.zip") as archive:
        assert archive.testzip() is None
        with archive.open("carriers.csv") as handle:
            evidence = pd.read_csv(handle)
    bands = pd.concat([pd.read_csv(p) for p in tmp_path.glob("*/per_carrier.csv")])
    keys = ["trace", "subset", "earfcn"]
    assert len(bands) == 292  # A is reused in both the scattering and solver studies.
    pd.testing.assert_frame_equal(
        bands.drop_duplicates(keys).set_index(keys).sort_index()[evidence.columns.drop(keys)],
        evidence.set_index(keys).sort_index())
    solver = tmp_path / "03_solver"
    val = pd.read_csv(solver / "results.csv")
    assert len(val) == 6 and val.subset.eq("val").all()
    assert val.loc[val.profile == "C_111100", "decision"].eq("Rejected").all()
    assert len(pd.read_csv(solver / "fit.csv")) == 15
    assert len(pd.read_csv(solver / "screening.csv")) == 44
    assert len(pd.read_csv(tmp_path / "04_materials/gradients.csv")) == 36


def test_sort_deduplicates_within_one_split_only():
    a = dict(status="OK", profile="A", trace="a", tx=2, samples_per_tx=500000,
             panel=False, seed=42, seconds=10., subset="fit", mae=12.)
    frame = pd.DataFrame([a, a, dict(a, subset="val"), dict(a, trace="b", profile="B", mae=9.),
                          dict(a, status="FAILED", error="timeout"), dict(a, panel=True, trace="c")])
    tables = reports.solver_tables(frame)
    assert tables["results"].subset.tolist() == ["val"]
    assert tables["fit"].profile.tolist() == ["B", "A"]
    assert len(tables["failures"]) == len(tables["screening"]) == 1


@pytest.mark.parametrize("stage,options,flags", [
    ("validation", {}, []), ("calibration", {}, []), ("solver", {}, []),
    ("solver", {"sweep": True, "profiles": ["A", "A", "B"]}, ["--sweep", "--profiles", "A", "B"]),
    ("materials", {}, []), ("materials", {"gradient": True}, ["--gradient"]),
])
def test_gui_cli_round_trip_without_gpu(tmp_path, monkeypatch, stage, options, flags):
    monkeypatch.setattr(gui, "ROOT_DIR", tmp_path)
    folder = tmp_path / "outputs/runs/demo"
    inputs = PHASE2_INPUTS if stage != "validation" else ["config_snapshot.yaml", "processed/opA_scanner_4km.parquet"]
    for file in inputs:
        path = folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    req = gui.Phase2Request(source=" demo ", stage=stage, **options)
    source, snapshot, cmd = req.command()
    assert source == "demo" and snapshot == folder / "config_snapshot.yaml"
    assert cmd[:4] == ("-m", "src.experiments.phase2", "demo", stage)
    assert list(cmd[16:]) == flags
    calls = []
    monkeypatch.setattr(sys, "argv", list(cmd[1:]))
    monkeypatch.setattr(phase2, "prepare", lambda *args: ({}, tmp_path))
    monkeypatch.setattr(reports, "audit_run", lambda *args: calls.append("audit"))
    monkeypatch.setattr(phase2, "bias_report", lambda data: calls.append("fit"))
    monkeypatch.setattr(phase2, "search", lambda data, args: calls.append("sweep" if args.sweep else args.stage))
    monkeypatch.setattr("src.experiments.gradient_probe.probe", lambda data: calls.append("probe"))
    monkeypatch.setattr(reports, "publish_run", lambda out, args: calls.append("publish"))
    phase2.main()
    if stage == "validation":
        assert calls == ["audit"]
    else:
        first = "probe" if req.gradient else "sweep" if req.sweep else "fit" if stage == "calibration" else stage
        assert calls == [first, "publish"]


@pytest.mark.parametrize("stage,options", [
    ("pilot", {}), ("tpe", {}), ("calibration", {"gradient": True}),
    ("materials", {"sweep": True}), ("solver", {"sweep": True, "profiles": ["ZZ"]}),
    ("solver", {"cost": float("nan")}), ("validation", {"trials": 3}),
])
def test_invalid_requests_do_not_launch(stage, options):
    with pytest.raises(ValueError):
        gui.Phase2Request(source="demo", stage=stage, **options).command()


def test_published_run_is_visible_and_survives_missing_neighbors(tmp_path, monkeypatch):
    for module in (gui, reports):
        monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    out = tmp_path / ("d" * 16)
    out.mkdir()
    (out / "fit.json").write_text('{"split":"test"}')
    (out / "config_snapshot.yaml").write_text("project: {}")
    opts = dict(source="demo", stage="solver", side=150, sweep=True, gradient=False)
    study = out / reports.runs.sha256_json(opts)[:12]
    study.mkdir()
    row = dict(profile="A", trace="abcdef", seed=42, status="OK", panel=False, subset="fit",
               tx=1, samples_per_tx=500000, seconds=10, mae=11., support=68.)
    pd.DataFrame([row]).to_csv(study / "solver_matrix.csv", index=False)
    traces = out / "traces/abcdef"
    traces.mkdir(parents=True)
    (traces / "fit.csv").write_text("earfcn,mae\n6250,11\n")
    reports.publish_run(out, opts)
    folder = gui.RESULTS / "03_solver/runs/demo" / ("a" * 16)
    (folder / "configs").mkdir(parents=True)
    (folder / "configs/settings.json").write_text("{")
    entry, = gui.catalog()
    assert entry["tables"] == ["results", "per_carrier"]
    assert gui.reports(entry["key"])["rows"][0]["profile"] == "A"
    assert gui.reports(entry["key"], "per_carrier")["rows"][0]["earfcn"] == "6250"
    path = gui.report_file(entry["key"], "results.csv")
    path.write_text("a,b\n1\n")
    with pytest.raises(ValueError, match="Incomplete"):
        gui.reports(entry["key"])


def request(path, **params):
    """Small ASGI client for the viewer, with no external server or browser."""
    messages = []
    async def send(event):
        messages.append(event)
    async def receive():
        return {"type": "http.request", "body": b""}
    scope = dict(asgi={"spec_version": "2.4"}, type="http", method="GET", path=path, headers=[], query_string=urlencode(params).encode(),
                 scheme="http", root_path="", http_version="1.1", server=("localhost", 80))
    asyncio.run(gui.viewer(scope, receive, send))
    return messages[0]["status"], b"".join(m.get("body", b"") for m in messages)


def test_read_only_routes_without_baseline():
    assert b"experiment-results.js" in request("/")[1]
    assert request("/static/experiment-results.js")[0] == 200
    status, body = request("/api/phase2")
    assert status == 200
    catalog = json.loads(body)
    assert len(catalog["profiles"]) == 188
    for category in reports.CATEGORIES.values():
        study = next(s for s in catalog["studies"] if s["key"] == category)
        for table in study["tables"]:
            assert request("/api/phase2", study=category, table=table)[0] == 200
        for file in ("report.md", "plots/overview.png", "results.csv", "configs/settings.json"):
            status, content = request("/api/phase2/file", study=category, file=file)
            assert status == 200 and content == (reports.RESULTS / category / file).read_bytes()
    for key, file in (("03_solver", "../archive/evidence.zip"), ("../config", "source.yaml"),
                      ("03_solver/runs/../" + "a"*16, "report.md")):
        assert request("/api/phase2/file", study=key, file=file)[0] == 404


def test_saved_settings_recover_incomplete_study_after_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "ROOT_DIR", tmp_path)
    folder = tmp_path / "outputs/runs/demo"
    for file in PHASE2_INPUTS:
        path = folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    base = tmp_path / "outputs/phase2/demo" / ("a" * 16)
    for key, payload in [("b", '{"source":"demo","stage":"solver","profiles":null,"minutes":12.5}'),
                         ("c", '{"source":"demo","stage":"pilot"}'), ("d", "{")]:
        dest = base / (key * 12)
        dest.mkdir(parents=True)
        (dest / "settings.json").write_text(payload)
    entry, = gui.saved_settings()
    assert entry["options"]["stage"] == "solver"
    assert entry["options"]["minutes"] == 12.5
    assert entry["options"]["profiles"] == []


def test_sweep_preserves_failures_and_publishes_successes(tmp_path, monkeypatch):
    from argparse import Namespace

    monkeypatch.setattr(reports, "RESULTS", tmp_path / "results")
    args = Namespace(source="demo", stage="solver", sweep=True, full=True, profiles=["A", "B"],
                     minutes=0, batch=8, panel=2, side=150, gradient=False)
    out = tmp_path / ("1" * 16)
    out.mkdir()
    (out / "config_snapshot.yaml").write_text("project: {}")
    (out / "fit.json").write_text('{"split":"fixed"}')
    def measure(data, name, settings, seed, *rest):
        if name == "A":
            raise ValueError("incomplete")
        trace = out / "traces/b"
        trace.mkdir(parents=True)
        (trace / "fit.csv").write_text("earfcn,mae\n1700,10\n")
        return dict(profile=name, **settings, subset="fit", seed=seed, panel=False, tx=20,
                    trace="b", mae=10, loss=11, seconds=1, support=80), None
    monkeypatch.setattr(phase2, "measure", measure)
    phase2.search(({}, out), args)
    reports.publish_run(out, vars(args))
    folder = next(reports.RESULTS.glob("03_solver/runs/demo/*"))
    assert pd.read_csv(folder / "results.csv").profile.tolist() == ["B"]
    assert pd.read_csv(folder / "failures.csv").profile.tolist() == ["A"]


def test_gradient_unavailable_and_failed_solver_have_honest_reports(tmp_path):
    probe = {"cell": 42, "modes": {"diffraction": {"reason": "unavailable"}}}
    data = reports.material_tables(probe=probe)
    assert data["results"].status.tolist() == ["unavailable"]
    solver = reports.solver_tables(pd.DataFrame([dict(status="FAILED", profile="B", subset="fit")]))
    reports.publish(tmp_path, "solver", solver, {"source": "demo"}, reports.ROOT_DIR / "config/default.yaml")
    assert "Failed" in (tmp_path / "report.md").read_text()
