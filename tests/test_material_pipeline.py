"""CPU tests for isolated workers and the calibration-first run.sh workflow."""

import json
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import trimesh

from src import config, simulator
from src.materials import pipeline
from src.materials.scene import group_all_buildings
from src.materials.state import atomic_write_json, build_material_state, load_material_state
from src.workers import run_jobs


@pytest.mark.parametrize("workers", [4, 8])
def test_parallel_chunks_keep_order_and_clean_up(tmp_path, monkeypatch, workers):
    monkeypatch.setenv("VDT_WORKERS", str(workers))
    barrier = threading.Barrier(workers, timeout=10)
    paths = set()

    def fake_child(cmd, **kwargs):
        cells = Path(cmd[cmd.index("--worker-cells") + 1])
        out = Path(cmd[cmd.index("--worker-out") + 1])
        paths.add(out)
        ids = pd.read_parquet(cells).cell_id.to_numpy()
        barrier.wait()
        np.save(out, ids[:, None, None])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(simulator.subprocess, "run", fake_child)
    cells = pd.DataFrame({"cell_id": np.arange(2 * workers)})
    result = simulator._trace_earfcn_in_subprocess(
        {"paths": {}}, cells, 6250, tmp_path / "gain.npy", 2, {"seed": 43},
    )
    np.testing.assert_array_equal(result[:, 0, 0], cells.cell_id)
    assert len(paths) == workers
    assert list(tmp_path.iterdir()) == [tmp_path / "gain.npy"]


def test_worker_retry_after_draining(monkeypatch):
    monkeypatch.setenv("VDT_WORKERS", "2")
    done = threading.Event()
    calls = []

    def launch(i, parallel):
        calls.append((i, parallel))
        if parallel and i == 0:
            raise subprocess.CalledProcessError(1, "fake GPU job")
        if i == 1:
            done.set()
        if not parallel:
            assert done.is_set()
        return i

    assert run_jobs(range(4), launch) == [0, 1, 2, 3]
    assert calls.count((0, False)) == 1
    assert calls.count((1, True)) == 1
    assert calls[-2:] == [(2, False), (3, False)]


def test_shell_dispatch(tmp_path, monkeypatch):
    """Use a fake interpreter so the actual Bash entry point runs without a GPU."""
    monkeypatch.setenv("VDT_COLAB", "0")
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "run.sh"
    script.write_bytes((root / "run.sh").read_bytes())
    for name in ("prepare_data", "build_scene", "simulator", "calibrate", "validate"):
        path = tmp_path / "src" / (name + ".py")
        path.parent.mkdir(exist_ok=True)
        path.touch()
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("""#!/bin/bash
echo "CMD $VDT_WORKERS $VDT_RUN_NAME $*"
if [[ "$1" == */run_setup.py ]]; then
  echo RUN_NAME=fresh
  echo SNAPSHOT_PATH=/tmp/fresh.yaml
fi
""", newline="\n")
    python.chmod(0o755)

    def invoke(*args):
        return subprocess.run(["bash", script.name, "--no-save-results", *args], cwd=tmp_path, capture_output=True, text=True)

    for invalid in ["0", "-1", "2.5", "auto"]:
        assert invoke("--workers", invalid, "--all").returncode != 0
    assert invoke("--resume", "--materials").returncode != 0
    assert invoke("--material-regions", "0", "--materials").returncode != 0
    result = invoke("--run-name", "fresh", "--workers=4", "--all", "--materials")
    assert result.returncode == 0, result.stderr
    assert "CMD 4 fresh -m src.materials.pipeline --validate-baseline" in result.stdout
    assert "simulator.py" in result.stdout and "calibrate.py" not in result.stdout
    result = invoke("--run-name", "fresh", "--materials", "--resume", "--workers", "2")
    assert "CMD 2 fresh -m src.materials.pipeline --resume" in result.stdout
    assert "--gui-only" in result.stdout and "prepare_data.py" not in result.stdout
    result = invoke("--joint", "--workers", "4", "--material-regions", "8", "--run-name", "fresh")
    assert "CMD 4 fresh -m src.materials.pipeline --joint --regions 8" in result.stdout
    assert "prepare_data.py" in result.stdout and "build_scene.py" in result.stdout
    assert "calibrate.py" not in result.stdout and "src.materials.joint" not in result.stdout
    result = invoke("--joint", "--materials", "--all", "--workers=4")
    assert result.stdout.count("src.materials.pipeline") == 1
    assert "--joint --validate-baseline" in result.stdout and "calibrate.py" not in result.stdout
    result = invoke("--joint", "--run-name", "fresh", "--resume", "--workers=2")
    assert "CMD 2 fresh -m src.materials.pipeline --joint --resume" in result.stdout
    assert "prepare_data.py" not in result.stdout
    result = invoke("--workers", "8", "--all")
    assert "CMD 8" in result.stdout and "calibrate.py" in result.stdout
    assert "src.materials.pipeline" not in result.stdout


def _fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    cfg = config.load_config(config.DEFAULT_CONFIG_PATH, "study", write_scene=True, write_processed=True)
    cfg["domain"].update(eval_half_m=500, cell_size_m=10)
    paths = cfg["paths"]
    config.ensure_dirs(cfg)
    config.save_config_snapshot(cfg)
    cells = pd.DataFrame({"channel_number": cfg["rf"]["earfcns"], "cell_id": range(4),
                          "local_x": 1., "local_y": 2., "rs_power_dbm": 5., "azimuth_deg": 30.,
                          "total_tilt_deg": 5., "tx_z_m": 15., "enb_id": 1, "in_2km": True})
    cells.to_parquet(paths["cells_parquet"])
    points = np.arange(-490, 500, 50)
    scan = pd.DataFrame([(cid, band, x, y) for cid, band in enumerate(cfg["rf"]["earfcns"])
                         for x in points for y in points],
                        columns=["cell_id", "channel_number", "local_x", "local_y"])
    scan = scan.assign(in_2km=True, in_sim_cells=True, is_indoor_gnss=False,
                       latitude=scan.local_x, longitude=scan.local_y, rsrp_dbm=-90.)
    scan.to_parquet(paths["scanner_parquet"])
    scan.to_parquet(paths["phone_parquet"])
    np.save(paths["outdoor_mask_npy"], np.ones((100, 100), bool))
    scene = paths["scene_dir"]
    paths["scene_xml"].write_text("<scene/>")
    coords = [(x, y, 0) for x in range(-400, 500, 200) for y in range(-400, 500, 200)]
    boxes = [trimesh.creation.box().apply_translation(center) for center in coords]
    trimesh.util.concatenate(boxes).export(scene / "buildings.ply")
    boxes[0].export(scene / "terrain.ply")
    i = np.arange(len(coords))
    pd.DataFrame(dict(building_id=i, face_start=i*12, face_end=i*12+12, vertex_start=i*8,
                      vertex_end=i*8+8, centroid_x=np.array(coords)[:, 0],
                      centroid_y=np.array(coords)[:, 1], roof_height_m=10., area_m2=100.)).to_parquet(
        scene / "building_index.parquet")
    return cfg


def test_calibrate_fit_trace_resume(tmp_path, monkeypatch):
    cfg = _fixture(tmp_path, monkeypatch)
    paths = cfg["paths"]
    root = paths["materials_dir"]
    work = paths["outputs_dir"] / "paired_study"
    events = []
    monkeypatch.setenv("VDT_WORKERS", "4")
    monkeypatch.setattr("src.validate.gpd.read_file", lambda *_: None)

    def calibrate(cfg, fit_scanner_df, save_dir, suppress_validation):
        assert cfg["rf"]["feeder_loss_db"] == 0 and suppress_validation
        assert set(fit_scanner_df.split) == {"fit"}
        events.append("calibrate")
        save_dir.mkdir()
        cells = pd.read_parquet(paths["cells_parquet"]).assign(rs_power_dbm=6.)
        cells.to_parquet(save_dir / "calibrated_cells_4km.parquet")
        (save_dir / "calibration_offsets.csv").touch()
        return {"fit_samples": len(fit_scanner_df)}

    def fit(cmd, **kwargs):
        method = cmd[cmd.index("--method")+1]
        events.append(method)
        ctrl = load_material_state(root / "control/state.json")
        assert ctrl["tx_source"] == "calibrated"
        state = build_material_state(method=method, group_ids=ctrl["group_ids"], earfcns=ctrl["earfcns"],
                                     prior_material="concrete", prior_scattering=0.4,
                                     latent_vector=[0.1] * (3 * len(ctrl["group_ids"])),
                                     tx_sha256=ctrl["tx_sha256"], scene_sha256=ctrl["scene_sha256"],
                                     split_sha256=ctrl["split_sha256"], tx_source="calibrated")
        atomic_write_json(root / method / "state.json", state)
        atomic_write_json(root / method / "summary.json", {"best_val_j": 8.})
        return subprocess.CompletedProcess(cmd, 0)

    def simulate(cfg, save_dir, cells_df_override, material_state_path, rt_overrides, **kwargs):
        method = load_material_state(material_state_path)["method"]
        events.append((method, rt_overrides["seed"]))
        assert cfg["rf"]["feeder_loss_db"] == 4 and cells_df_override.rs_power_dbm.eq(6).all()
        save_dir.mkdir(exist_ok=True)
        cells_df_override.assign(slice_idx=0, earfcn=cells_df_override.channel_number).to_parquet(
            save_dir / "tx_manifest.parquet")
        for band in cfg["rf"]["earfcns"]:
            pg = 1e-9 if method == "control" else 10 ** (-9.1)
            np.save(save_dir / f"path_gain_earfcn_{band}.npy", np.full((1, 100, 100), pg))

    monkeypatch.setattr(pipeline, "run_calibration", calibrate)
    monkeypatch.setattr(pipeline, "run_simulation", simulate)
    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=fit, STDOUT=subprocess.STDOUT))
    pipeline.run_pipeline(cfg)
    assert events[:3] == ["calibrate", ("control", 42), ("control", 43)]
    assert set(events[3:8]) == {"bo", "adam", "pso", "pso_adam", "bo_categorical"}
    assert len(events) == 18
    groups = pd.read_parquet(root / "shared/groups.parquet")
    assert len(groups) == 25 and groups.group_id.nunique() == 6 and "frozen" not in set(groups.group_id)
    obs = pd.read_parquet(root / "shared/split.parquet")
    assert obs.row_id.isin(pd.read_parquet(work / "split.parquet").query("split == 'fit'").row_id).all()
    assert obs.tx_rs_power_dbm.eq(6).all()
    settings = json.loads((root / "shared/inputs.json").read_text())["resolved_config"]
    assert len(settings["bo_categorical"]["categories"]) == 9
    result = pd.read_csv(work / "comparison.csv")
    assert len(result) == 5 * 2 * 5 * 2
    np.testing.assert_allclose(result.mae_gain, 1., atol=1e-4)
    np.testing.assert_allclose(result.rmse_gain, 1., atol=1e-4)
    assert (root / "bo/final/validation_metrics.json").exists()
    assert json.loads((root / "comparison.json").read_text())["winner_method"] in pipeline.METHODS
    events.clear()
    pipeline.run_pipeline(cfg, resume=True)
    assert events == []
    with pytest.raises(ValueError, match="inputs changed"):
        pipeline.run_pipeline(cfg, regions=1, resume=True)
    (paths["calibrated_dir"] / "calibrated_cells_4km.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="transmitter table changed"):
        pipeline.run_pipeline(cfg, resume=True)


def test_global_group_and_no_gaps():
    buildings = pd.DataFrame(dict(centroid_x=[0, 1000], centroid_y=[0, 1000], building_id=[1, 2],
                                  face_start=[0, 5], face_end=[5, 10]))
    tiles = pd.DataFrame(dict(local_x=[1], local_y=[1], grid_row=[1], grid_col=[1]))
    groups, ids, _ = group_all_buildings(buildings, tiles, 1, 42)
    assert ids == ["g0"] and groups.group_id.eq("g0").all()
    buildings.loc[1, "face_start"] = 6
    with pytest.raises(ValueError, match="contiguous"):
        group_all_buildings(buildings, tiles, 1, 42)


def test_paired_comparison_counts_lost_and_recovered_links():
    before = pd.DataFrame({"cell_id": [1, 1, 2], "earfcn": [6250] * 3, "measured_dbm": [-85.] * 3,
                           "valid": [True, True, False], "error": [-3., 8., -50.]})
    after = before.assign(valid=[True, False, True], error=[2., -50., 10.]).iloc[::-1]
    paired, all_rows, *_ = pipeline._paired_rows(before, after, "adam", 42)
    assert paired["n"] == 1 and paired["mae_gain"] == 1 and paired["rmse_gain"] == 1
    assert paired["lost"] == paired["recovered"] == 1
    assert all_rows["n"] == 3 and all_rows["mae_gain"] < 0


def test_failed_fit_does_not_cancel_other_methods(tmp_path, monkeypatch):
    monkeypatch.setenv("VDT_WORKERS", "2")
    calls = []

    def failed_child(cmd, **kwargs):
        calls.append(cmd[cmd.index("--method") + 1])
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(pipeline.subprocess, "run", failed_child)
    assert pipeline._fit_methods(tmp_path, "test") == list(pipeline.METHODS)
    assert set(calls) == set(pipeline.METHODS)
    assert calls.count("bo") == 2 and calls.count("pso_adam") == 1
    assert not list(tmp_path.rglob("fit_done.json"))


@pytest.mark.parametrize("material_gain", [3., 0.])
def test_joint_production_and_gui(tmp_path, monkeypatch, material_gain):
    """Keep the first calibration separate from the TX-matched material control."""
    from src.materials import joint
    from src.materials.forward import EvalResult

    cfg = _fixture(tmp_path, monkeypatch)
    cfg["material_optimization"] = {"joint": {"cycles": 2, "generations": 1}}
    paths = cfg["paths"]
    root = paths["materials_dir"]
    work = paths["outputs_dir"] / "paired_study"
    monkeypatch.setenv("VDT_WORKERS", "1")
    monkeypatch.setattr("src.validate.gpd.read_file", lambda *_: None)
    events = []

    def calibrate(cfg, fit_scanner_df, save_dir, suppress_validation, material_state_path=None):
        assert cfg["rf"]["feeder_loss_db"] == 0 and suppress_validation
        assert fit_scanner_df.split.eq("fit").all()
        events.append("recalibrate" if material_state_path else "initial")
        if material_state_path:
            assert any(load_material_state(material_state_path)["latent_vector"])
        save_dir.mkdir(parents=True)
        cells = pd.read_parquet(paths["cells_parquet"]).assign(rs_power_dbm=5. if material_state_path else 6.)
        dest = save_dir / "calibrated_cells_4km.parquet"
        cells.to_parquet(dest)
        (save_dir / "calibration_offsets.csv").touch()
        return {"calibrated_cells_path": str(dest)}

    class FakePanel:
        def __init__(self, cfg, *, group_ids, obs_df, cells_df, **kw):
            self.rt_cfg = cfg["ray_tracing"].copy()
            self.val_by_e = self.fit_by_e = {6250: obs_df}
            self.power = cells_df.rs_power_dbm.iloc[0]
            assert obs_df.rs_power_dbm.eq(self.power).all()
            assert cfg["rf"]["feeder_loss_db"] == 4
            assert len(group_ids) == 6

        def evaluate_fit(self, z):
            assert self.rt_cfg["samples_per_tx"] == 250000
            return EvalResult(loss_f=20 - float(np.linalg.norm(z)))

        def evaluate_val(self, z, seed):
            assert seed in (42, 43)
            # Default profile alone rejects every material change.
            sign = 1 if seed == 42 and self.rt_cfg["max_depth"] == 3 else -1
            score = self.power + sign * float(np.linalg.norm(z))
            return EvalResult(loss_f=score, val_j=score, hit_rate_pct=95)

    def simulate(cfg, save_dir, cells_df_override, material_state_path, rt_overrides, **kwargs):
        state = load_material_state(material_state_path)
        method, seed = state["method"], rt_overrides["seed"]
        events.append((method, seed))
        assert cells_df_override.rs_power_dbm.eq(6. if method == "control" else 5.).all()
        assert bool(any(state["latent_vector"])) == (method == "joint")
        save_dir.mkdir(exist_ok=True)
        cells_df_override.assign(slice_idx=0, earfcn=cells_df_override.channel_number).to_parquet(
            save_dir / "tx_manifest.parquet")
        for band in cfg["rf"]["earfcns"]:
            pg = 1e-8 * (10 ** (-material_gain / 10) if method == "joint" else 1.)
            np.save(save_dir / f"path_gain_earfcn_{band}.npy", np.full((1, 100, 100), pg))

    monkeypatch.setattr(pipeline, "run_calibration", calibrate)
    monkeypatch.setattr(joint, "run_calibration", calibrate)
    monkeypatch.setattr(joint, "SionnaMaterialEvaluator", FakePanel)
    monkeypatch.setattr(pipeline, "run_simulation", simulate)
    pipeline.run_pipeline(cfg, joint=True)
    assert events == ["initial", ("control", 42), ("control", 43), "recalibrate",
                      ("joint_control", 42), ("joint_control", 43), ("joint", 42), ("joint", 43)]
    rows = pd.read_csv(work / "comparison.csv").query("earfcn == 'All' and scope == 'paired'")
    for name, gain in [("overall", material_gain + 1), ("materials_only", material_gain)]:
        part = rows[rows.comparison == name]
        assert set(part.seed) == {42, 43}
        np.testing.assert_allclose(part.mae_gain, gain, atol=1e-5)
        np.testing.assert_allclose(part.rmse_gain, gain, atol=1e-5)
    report = json.loads((root / "comparison.json").read_text())
    assert report["winner_method"] == ("joint" if material_gain else "control")
    assert report["holdout_unlocked"] is False
    assert (root / "joint/final/validation_metrics.json").exists()
    assert pd.read_csv(root / "joint/groups.csv").group_id.nunique() == 6
    assert pd.read_csv(root / "joint/sweep.csv").groupby("stage").size().eq(8).all()
    events.clear()
    pipeline.run_pipeline(cfg, joint=True, resume=True)
    assert events == []
    with pytest.raises(ValueError, match="inputs changed"):
        pipeline.run_pipeline(cfg, resume=True)
    monkeypatch.setenv("VDT_RUN_NAME", "study")
    paths["web_dir"].mkdir(exist_ok=True)
    from src.app import AppState
    state = AppState(cfg)
    assert state.base_source == ("materials_joint" if material_gain else "calibrated")
    assert "materials_joint_control" in state.available_sources()
    state.switch_base("materials_joint")
    assert state.engine.material_state["method"] == "joint"
    stats = state.compute_comparison("simulated", "materials_joint_control", "rsrp", "all")
    assert stats["mae_db"] == pytest.approx(material_gain, abs=1e-4)


def test_drive_persistence_sync_and_restore(tmp_path, monkeypatch):
    from src import save_results

    monkeypatch.setattr(save_results, "ROOT", tmp_path)
    save_results._synced.clear()
    drive_dir = tmp_path / "fake_drive"
    monkeypatch.setenv("VDT_RESULTS_DIR", str(drive_dir))
    target = save_results.destination()
    save_results.prepare_run(target, "joint_v1", "start")
    remote = target / "runs" / "joint_v1"
    monkeypatch.setenv("VDT_PERSIST_DIR", str(remote))

    local = tmp_path / "outputs" / "runs" / "joint_v1"
    (local / "paired_study").mkdir(parents=True)
    (local / "config_snapshot.yaml").write_text("domain: {}\n")
    (local / "paired_study" / "comparison.csv").write_text("a,b\n1,2\n")
    (local / "paired_study" / "prepared.json").write_text("{}")
    (local / "paired_study" / "_worker_0.npy").write_bytes(b"scratch")
    (local / "paired_study" / "state.json.tmp.123").write_text("tmp")
    save_results.sync_run(local)

    assert (remote / "config_snapshot.yaml").is_file()
    assert (remote / "paired_study" / "comparison.csv").is_file()
    assert (remote / "paired_study" / "prepared.json").is_file()
    assert not (remote / "paired_study" / "_worker_0.npy").exists()
    assert not (remote / "paired_study" / "state.json.tmp.123").exists()

    # Fresh VM restore ignores stale .partial files and restores the run folder.
    (remote / "paired_study" / "aborted.partial").write_text("partial")
    import shutil
    shutil.rmtree(local)
    save_results.prepare_run(target, "joint_v1", "restore")
    assert (local / "config_snapshot.yaml").is_file()
    assert (local / "paired_study" / "comparison.csv").read_text() == "a,b\n1,2\n"
    assert not (local / "paired_study" / "aborted.partial").exists()
