"""CPU regression tests for alternating calibration and matched physics sweeps."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.materials import joint
from src.materials.scene import cluster_buildings
from src.materials.state import load_material_state


def test_clusters_cover_all_buildings_and_reject_leakage():
    buildings = pd.DataFrame({
        "building_id": list(range(12)), "centroid_x": np.arange(12) * 200,
        "centroid_y": 0, "roof_height_m": np.arange(12) + 5, "area_m2": 100,
    })
    fit = pd.DataFrame({"split": ["fit"], "local_x": [20], "local_y": [0]})
    a, groups = cluster_buildings(buildings, fit, 6, 42)
    b, _ = cluster_buildings(buildings.iloc[::-1], fit, 6, 42)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 12 and set(a.group_id) == set(groups) and len(groups) == 6
    with pytest.raises(ValueError, match="fit"):
        cluster_buildings(buildings, fit.assign(split="holdout"), 6, 42)


def test_joint_feedback_and_profile_isolation(tmp_path, monkeypatch):
    paths = dict(outputs_dir=tmp_path, materials_dir=tmp_path / "materials", scene_dir=tmp_path,
                 cells_parquet=tmp_path / "cells.parquet", scanner_parquet=tmp_path / "scanner.parquet")
    cfg = dict(paths=paths, ray_tracing={"samples_per_tx": 900, "max_depth": 9, "diffuse_reflection": True},
               domain={}, rf={"earfcns": [6250]}, scene={"building_material": "concrete",
               "building_scattering_coefficient": 0.4})
    cells = pd.DataFrame({"cell_id": [1], "rs_power_dbm": [10.]})
    cells.to_parquet(paths["cells_parquet"])
    rows = pd.DataFrame({"split": ["fit", "val", "holdout"], "cell_id": 1,
                         "tx_channel_number": 6250, "tx_earfcn": 6250})
    rows.to_parquet(paths["scanner_parquet"])
    monkeypatch.setattr(joint, "prepare_observations", lambda *a, **kw: (rows, rows, {"split_sha256": "s"}))
    monkeypatch.setattr(joint, "load_building_index", lambda path: None)
    monkeypatch.setattr(joint, "cluster_buildings", lambda *a: (pd.DataFrame({"group_id": ["a","b"]}), ["a","b"]))
    monkeypatch.setattr(joint, "export_partitioned_scene", lambda **kw: {"scene_sha256": "m"})
    received = []

    def calibrate(cfg, *, fit_scanner_df, save_dir, suppress_validation, material_state_path):
        assert fit_scanner_df.split.tolist() == ["fit"] and suppress_validation
        received.append(load_material_state(material_state_path)["latent_vector"])
        save_dir.mkdir(parents=True)
        path = save_dir / "tx.parquet"
        cells.assign(rs_power_dbm=10 + len(received)).to_parquet(path)
        return {"calibrated_cells_path": path}

    class Panel:
        def __init__(self, cfg, *, group_ids, obs_df, **kw):
            assert set(obs_df.split) == {"fit", "val"}
            self.power = obs_df.rs_power_dbm.iloc[0]
            self.group_ids = group_ids
            self.rt_cfg = cfg["ray_tracing"].copy()
            self.tx_by_e = {6250: cells}
            self.val_by_e = self.fit_by_e = {6250: obs_df}

        def evaluate_val(self, z, seed=None):
            if seed is None:
                assert self.rt_cfg["samples_per_tx"] == 250000
            return SimpleNamespace(val_j=30 - self.power - sum(z), hit_rate_pct=95, gpu_seconds=1, forward_rays=5)

    starts = []

    def pso(fit, val, lo, hi, *, z0, **kw):
        starts.append(z0.tolist())
        return {"best_val_z": (z0 + 0.1).tolist()}

    monkeypatch.setattr(joint, "run_calibration", calibrate)
    monkeypatch.setattr(joint, "SionnaMaterialEvaluator", Panel)
    monkeypatch.setattr(joint, "run_pso", pso)
    args = argparse.Namespace(samples=[100, 200], depths=[2, 3], regions=2, cycles=2, generations=1,
                              min_delta=0.05, sweep_only=False)
    root = joint.run(cfg, args)
    assert starts[0] == [0.] * 3
    assert starts[1] == [0.1] * 6 and starts[3] == [0.2] * 6
    assert received == [[0.] * 6, [0.2] * 6]
    history = json.loads((root / "history.json").read_text())
    assert history[0]["after_tx_db"] == 19 and history[1]["selected_db"] < history[0]["selected_db"]
    sweep = pd.read_csv(root / "sweep.csv")
    assert set(sweep.seed) == {42, 43}
    assert sweep.groupby("stage").size().eq(8).all()


class SpawnedPanel:
    """Picklable CPU stand-in to exercise spawn, ordering and worker isolation."""

    def __init__(self, barrier):
        self.barrier = barrier
        self.rt_cfg = {"samples_per_tx": 10, "max_depth": 1}

    def evaluate_fit(self, z):
        import os
        from src.materials.forward import EvalResult

        assert self.rt_cfg == {"samples_per_tx": 10, "max_depth": 1}
        self.barrier.wait(timeout=20)
        return EvalResult(loss_f=float(z[0]), extra={"pid": os.getpid()})

    def evaluate_val(self, z, seed):
        from src.materials.forward import EvalResult

        score = self.rt_cfg["samples_per_tx"] + self.rt_cfg["max_depth"] + seed
        return EvalResult(loss_f=score, val_j=score, hit_rate_pct=90.)


def test_joint_spawn_isolation_and_order(monkeypatch):
    import multiprocessing
    import os

    from src.materials.joint_workers import JointPanel

    monkeypatch.setenv("VDT_WORKERS", "2")
    barrier = multiprocessing.get_context("spawn").Barrier(2)
    with JointPanel(SpawnedPanel, (barrier,), ["g0"], [(100, 2), (200, 4)], [42, 43], 2) as ev:
        score = ev.evaluate_val(np.zeros(3))
        assert score.val_j == pytest.approx(195.5)
        results = ev.evaluate_batch([np.array([3.]), np.array([1.])])
        assert [r.loss_f for r in results] == [3., 1.]
        workers = {r.extra["pid"] for r in results}
        assert len(workers) == 2 and os.getpid() not in workers


def test_particle_resume_with_different_worker_count(tmp_path):
    from src.materials.forward import EvalResult
    from src.materials.pso import run_pso

    def score(x):
        loss = float(np.square(x - 0.4).sum())
        return EvalResult(loss_f=loss, val_j=loss, forward_rays=1)

    def run(**kwargs):
        return run_pso(score, score, -np.ones(3), np.ones(3), n_particles=5,
                       max_generations=4, stagnation_generations=10, **kwargs)

    serial = run()
    batches = []

    def interrupt(batch):
        batches.append(len(batch))
        if len(batches) == 2:
            raise RuntimeError("simulated interruption")
        return list(map(score, batch))

    with pytest.raises(RuntimeError, match="interruption"):
        run(out_dir=tmp_path, batch_size=3, evaluate_batch=interrupt)
    assert batches == [3, 2]
    resumed = run(out_dir=tmp_path, resume=True, batch_size=2, evaluate_batch=lambda xs: list(map(score, xs)))
    for key in ("generations", "best_fit_z", "best_val_z", "best_val_j", "forward_rays"):
        assert resumed[key] == serial[key]
