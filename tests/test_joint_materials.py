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
