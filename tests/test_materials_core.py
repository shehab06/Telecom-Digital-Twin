"""CPU unit tests for src/materials/ covering Milestones 1-7."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calibrate import assign_spatial_train_mask
from src.config import resolve_material_optimization_config
from src.materials.adam import run_adam
from src.materials.bayes import run_categorical_bo, run_continuous_bo
from src.materials.forward import EvalResult, run_gradient_probe, verify_forward_parity_numpy
from src.materials.lbfgsb import run_lbfgsb
from src.materials.observations import (
    assign_three_way_spatial_split,
    average_two_face_path_gain,
    compute_carrier_balanced_mae_j,
    compute_link_errors,
    compute_smooth_fit_loss_f,
    path_gain_to_rsrp_exact_dbm,
    prepare_observations,
)
from src.materials.pso import pso_step_particle, run_pso
from src.materials.pso_adam import run_pso_adam
from src.materials.report import (
    evaluate_acceptance_gate,
    paired_block_bootstrap,
    select_winning_method,
    write_comparison_artifacts,
)
from src.materials.scene import rank_buildings_by_proximity_residuals, select_building_groups
from src.materials.state import (
    FOUR_CATEGORY_LIBRARY,
    NINE_CATEGORY_LIBRARY,
    build_material_state,
    decode_latent_to_properties,
    latent_bounds_for_groups,
    load_material_state,
    save_material_state,
    validate_material_library,
)


def test_colab_material_comparison_and_export(tmp_path, monkeypatch):
    from argparse import Namespace
    from zipfile import ZipFile
    from src import save_results
    from src.materials import __main__ as cli, forward

    root = tmp_path / "outputs" / "materials"
    shared = root / "shared"
    (shared / "scene").mkdir(parents=True)
    (shared / "scene" / "mesh.json").write_text("{}")
    inputs = {"group_ids": ["g0"], "tx_source": "baseline",
              "split": {"split_sha256": "a"}, "partition": {"scene_sha256": "b"}}
    (shared / "inputs.json").write_text(json.dumps(inputs))
    calls = []

    class Panel:
        val_by_e = {6250: True}

        def __init__(self, cfg, **kwargs):
            assert kwargs["mat_cfg"]["search"]["samples_per_tx"] is None

        def evaluate_val(self, z, *, seed):
            calls.append(seed)
            return EvalResult(0, val_j=10 - z[0], hit_rate_pct=80)

        def evaluate_val_cats(self, categories, *, seed):
            assert categories == {"g0": "brick"}
            calls.append(seed)
            return EvalResult(0, val_j=9.5, hit_rate_pct=80)

    monkeypatch.setattr(forward, "SionnaMaterialEvaluator", Panel)
    monkeypatch.setattr(cli, "load_config", lambda **kw: {"paths": {"materials_dir": root}})
    monkeypatch.setattr(cli, "resolve_tx_table", lambda *_: (None, "baseline"))
    monkeypatch.setattr(pd, "read_parquet", lambda *_: pd.DataFrame())
    for method in ("control", "bo", "bo_categorical"):
        state = build_material_state(
            method=method, group_ids=["g0"], earfcns=[6250], prior_material="concrete",
            prior_scattering=0.4, split_sha256="a", scene_sha256="b", tx_source="baseline",
            latent_vector=[float(method == "bo"), 0, 0] if method != "bo_categorical" else None,
            categories_by_group={"g0": "brick"} if method == "bo_categorical" else None,
        )
        save_material_state(state, root / method / "state.json")
    (root / "bo" / "trials.jsonl").write_text("{}\n")
    args = Namespace(run_name=None, methods=["bo", "bo_categorical"], score_production=True)
    assert cli.cmd_finalize(args)["winner"] == "bo"
    assert calls == [42, 43] * 3
    save_results.export(tmp_path, tmp_path, "remote")
    with ZipFile(next(tmp_path.glob("*.zip"))) as archive:
        assert "outputs/materials/comparison.csv" in archive.namelist()
        assert "outputs/materials/bo/trials.jsonl" in archive.namelist()
        assert "outputs/materials/control/production_scores.json" in archive.namelist()
        assert "outputs/materials/shared/scene/mesh.json" not in archive.namelist()


def _dummy_cfg() -> dict:
    return {
        "domain": {"eval_half_m": 100.0, "cell_size_m": 10.0},
        "validation": {"min_measured_rsrp_dbm": -125.0, "min_simulated_rsrp_dbm": -135.0, "exclude_indoor_gnss": True},
        "rf": {"earfcns": [6250, 1700, 1871, 2850], "feeder_loss_db": 4.0},
        "scene": {"building_material": "concrete", "building_scattering_coefficient": 0.4},
    }


def test_config_material_defaults_override() -> None:
    cfg = {"material_optimization": {"selection": {"max_groups": 6}}}
    res = resolve_material_optimization_config(cfg)
    assert res["selection"]["max_groups"] == 6
    assert res["selection"]["mode"] == "paths"
    assert res["observations"]["radius_m"] == 100.0


def test_three_way_split_preserves_holdout_and_no_leakage() -> None:
    rng = np.random.default_rng(7)
    lx = rng.uniform(-100, 100, size=200)
    ly = rng.uniform(-100, 100, size=200)
    is_dev = assign_spatial_train_mask(lx, ly, block_size_m=50.0)
    labels, blocks = assign_three_way_spatial_split(lx, ly, block_size_m=50.0, validation_fraction=0.20, seed=42)

    # Exact outer holdout preserved
    assert np.array_equal(labels == "holdout", ~is_dev)
    # Zero block leakage
    df = pd.DataFrame({"block": blocks, "split": labels})
    assert (df.groupby("block")["split"].nunique() == 1).all()


def test_prepare_observations_and_loss_contract() -> None:
    cfg = _dummy_cfg()
    cells = pd.DataFrame(
        [
            {"cell_id": 101, "channel_number": 6250, "earfcn": 6250, "rs_power_dbm": 18.0},
            {"cell_id": 202, "channel_number": 1871, "earfcn": 1871, "rs_power_dbm": 20.0},
        ]
    )
    scanner = pd.DataFrame(
        [
            {"row_id": 1, "cell_id": 101, "channel_number": 6250, "local_x": 5.0, "local_y": 5.0, "rsrp_dbm": -90.0, "in_2km": True, "in_sim_cells": True, "is_indoor_gnss": False},
            {"row_id": 2, "cell_id": 101, "channel_number": 6250, "local_x": 6.0, "local_y": 6.0, "rsrp_dbm": -94.0, "in_2km": True, "in_sim_cells": True, "is_indoor_gnss": False},
            {"row_id": 3, "cell_id": 202, "channel_number": 1871, "local_x": -15.0, "local_y": -15.0, "rsrp_dbm": -100.0, "in_2km": True, "in_sim_cells": True, "is_indoor_gnss": False},
        ]
    )
    rows, obs, meta = prepare_observations(scanner, cells, cfg, sensitivity_counts=(2, 3))
    assert len(rows) == 3
    assert len(obs) == 2
    assert meta["sensitivity_counts"]["min_2"]["fit"] + meta["sensitivity_counts"]["min_2"]["val"] + meta["sensitivity_counts"]["min_2"]["holdout"] == 1

    # Linear two-face gain averaging
    fg = np.array([[1e-10, 3e-10, 0.0, 0.0]], dtype=np.float64)
    g = average_two_face_path_gain(fg, np.array([0]), np.array([0]))
    assert math.isclose(float(g[0]), 2e-10, rel_tol=1e-12)

    pred = path_gain_to_rsrp_exact_dbm(np.array([0.0, 1e-10]), np.array([20.0, 20.0]), feeder_loss_db=4.0)
    err = compute_link_errors(pred, np.array([-100.0, -90.0]), min_simulated_rsrp_dbm=-135.0)
    assert math.isclose(float(err[0]), -35.0, abs_tol=1e-9)

    j_val = compute_carrier_balanced_mae_j(np.array([2.0, 4.0, 10.0]), np.array([6250, 6250, 1871]))
    assert math.isclose(j_val, 0.5 * (3.0 + 10.0), abs_tol=1e-9)

    f_val = compute_smooth_fit_loss_f(np.array([0.0]), np.array([6250]), np.array([1.0, 0.0, 0.0]), n_groups=1)
    assert math.isclose(f_val, 0.01, abs_tol=1e-9)


def test_state_checksum_and_nine_category_library(tmp_path: Path) -> None:
    lo, hi, frozen = latent_bounds_for_groups(2, prior_scattering=0.4)
    assert len(lo) == 6 and len(hi) == 6 and not any(frozen)

    p0 = decode_latent_to_properties(0.0, 0.0, 0.0, 5.24, 0.0462, 0.4)
    assert math.isclose(p0["relative_permittivity"], 5.24, rel_tol=1e-9)
    assert math.isclose(p0["conductivity"], 0.0462, rel_tol=1e-9)
    assert math.isclose(p0["scattering_coefficient"], 0.4, rel_tol=1e-9)

    state = build_material_state(
        method="bo",
        group_ids=["g0"],
        earfcns=[6250, 1700, 1871, 2850],
        prior_material="concrete",
        prior_scattering=0.4,
        latent_vector=[0.1, -0.2, 0.3],
    )
    sp = tmp_path / "state.json"
    save_material_state(state, sp)
    loaded = load_material_state(sp)
    assert loaded["state_sha256"] == state["state_sha256"]

    # Tamper check
    bad = dict(loaded)
    bad["prior_scattering"] = 0.9
    sp.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_material_state(sp)

    # Validate 9-category ITU library across all 4 Vienna EARFCNs (incl. 801 MHz extrapolation)
    rep = validate_material_library(NINE_CATEGORY_LIBRARY, [6250, 1700, 1871, 2850])
    assert rep["valid"] is True
    assert rep["materials"]["concrete"]["6250"]["extrapolated"] is True


def test_group_selection_and_radius_configurability() -> None:
    bldg = pd.DataFrame(
        [
            {"building_id": f"b{i}", "face_start": i * 2, "face_end": (i + 1) * 2, "vertex_start": i * 4, "vertex_end": (i + 1) * 4, "centroid_x": float(i * 40), "centroid_y": 0.0, "roof_height_m": 15.0}
            for i in range(6)
        ]
    )
    obs = pd.DataFrame([{"local_x": 0.0, "local_y": 0.0}])
    ranked_100 = rank_buildings_by_proximity_residuals(bldg, obs, radius_m=100.0)
    gdf_100, gids_100 = select_building_groups(ranked_100, max_groups=4, radius_m=100.0)
    assert len(gids_100) == 3  # b0 (0m), b1 (40m), b2 (80m)

    ranked_inf = rank_buildings_by_proximity_residuals(bldg, obs, radius_m=None)
    _, gids_inf = select_building_groups(ranked_inf, max_groups=4, radius_m=None)
    assert len(gids_inf) == 4


def test_gradient_probe_and_forward_parity() -> None:
    def f(x: np.ndarray) -> float:
        return float(np.sum((x - np.array([0.3, -0.2])) ** 2))

    def ad_good(x: np.ndarray) -> tuple[float, np.ndarray]:
        return f(x), 2.0 * (x - np.array([0.3, -0.2]))

    def ad_bad(x: np.ndarray) -> tuple[float, np.ndarray]:
        return f(x), np.array([10.0, -10.0])

    lo, hi = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    p_ok = run_gradient_probe(ad_good, f, np.zeros(2), lo, hi)
    assert p_ok["passed"] is True
    assert p_ok["recommended_grad_mode"] == "ad"

    p_bad = run_gradient_probe(ad_bad, f, np.zeros(2), lo, hi)
    assert p_bad["passed"] is False
    assert p_bad["recommended_grad_mode"] == "fd_fallback"

    vp = verify_forward_parity_numpy(
        np.array([[1e-10, 3e-10]]),
        np.array([20.0]),
        np.array([-90.0]),
        np.array([6250]),
        feeder_loss_db=4.0,
    )
    assert vp["hit_rate_pct"] == 100.0


def test_pso_exact_move_and_all_five_optimizers(tmp_path: Path) -> None:
    # Exact worked example from materials/plan.md section 8
    xn, vn = pso_step_particle(
        np.array([0.30]),
        np.array([0.10]),
        np.array([0.40]),
        np.array([0.80]),
        np.array([0.5]),
        np.array([0.5]),
    )
    assert math.isclose(float(xn[0]), 0.50, abs_tol=1e-9)
    assert math.isclose(float(vn[0]), 0.20, abs_tol=1e-9)

    # Toy quadratic optimum at target = [1.2, -0.5] -> bounded optimum [1.0, -0.5]
    target = np.array([1.2, -0.5])
    lo, hi = np.array([-1.0, -1.0]), np.array([1.0, 1.0])

    def _fit_val(z: np.ndarray) -> EvalResult:
        loss = float(np.sum((z - target) ** 2))
        return EvalResult(loss_f=loss, val_j=loss, hit_rate_pct=100.0, gpu_seconds=0.1, forward_rays=100)

    def _fit_grad(z: np.ndarray, need_grad: bool = False) -> EvalResult:
        loss = float(np.sum((z - target) ** 2))
        g = 2.0 * (z - target) if need_grad else None
        return EvalResult(loss_f=loss, val_j=loss, grad=g, hit_rate_pct=100.0, gpu_seconds=0.1, forward_rays=100, backward_passes=1 if need_grad else 0)

    r_bo = run_continuous_bo(_fit_val, _fit_val, lo, hi, warm_starts=4, guided_trials=4, out_dir=tmp_path / "bo")
    assert r_bo["best_val_j"] is not None and r_bo["n_trials"] == 9

    r_adam = run_adam(_fit_grad, _fit_val, lo, hi, learning_rate=0.1, steps=20, validate_every=5, out_dir=tmp_path / "adam")
    assert r_adam["best_val_j"] < 0.2

    r_adam_fd = run_adam(_fit_grad, _fit_val, lo, hi, grad_mode="fd", learning_rate=0.1, steps=10, validate_every=5, out_dir=tmp_path / "adam_fd")
    assert r_adam_fd["method"] == "adam_fd"

    r_lbfgs = run_lbfgsb(_fit_grad, _fit_val, lo, hi, out_dir=tmp_path / "lbfgsb")
    assert math.isclose(r_lbfgs["best_fit_z"][0], 1.0, abs_tol=1e-3)
    assert math.isclose(r_lbfgs["best_fit_z"][1], -0.5, abs_tol=1e-3)

    r_pso = run_pso(_fit_val, _fit_val, lo, hi, n_particles=6, max_generations=5, out_dir=tmp_path / "pso")
    assert r_pso["best_val_j"] < 0.5

    r_hyb = run_pso_adam(_fit_val, _fit_grad, _fit_val, lo, hi, n_particles=6, max_generations=3, adam_steps=15, learning_rate=0.1, out_dir=tmp_path / "pso_adam")
    assert r_hyb["status"] == "completed"
    assert r_hyb["best_val_j"] <= r_hyb["handoff"]["handoff_val_j"]

    # Categorical BO exhaustive smoke on 1 group x 4 categories
    scores = {"concrete": 5.0, "brick": 3.0, "glass": 1.2, "marble": 4.0}
    r_cat = run_categorical_bo(
        lambda m: EvalResult(loss_f=scores[m["g0"]], val_j=scores[m["g0"]], hit_rate_pct=100.0),
        lambda m: EvalResult(loss_f=scores[m["g0"]], val_j=scores[m["g0"]], hit_rate_pct=100.0),
        group_ids=["g0"],
        categories=list(FOUR_CATEGORY_LIBRARY),
        out_dir=tmp_path / "bo_cat",
    )
    assert r_cat["exhaustive"] is True
    assert r_cat["best_val_categories"]["g0"] == "glass"


def test_acceptance_gate_and_bootstrap_report(tmp_path: Path) -> None:
    ctrl = [{"j_db": 5.0, "hit_rate_pct": 80.0}, {"j_db": 5.2, "hit_rate_pct": 80.0}]
    good = [{"j_db": 4.7, "hit_rate_pct": 79.5}, {"j_db": 4.9, "hit_rate_pct": 79.5}]
    drop_hit = [{"j_db": 4.5, "hit_rate_pct": 78.0}, {"j_db": 4.5, "hit_rate_pct": 78.0}]

    acc_ok = evaluate_acceptance_gate(ctrl, good, min_improvement_db=0.2, max_hit_rate_drop_pp=1.0)
    assert acc_ok["accepted"] is True

    acc_bad = evaluate_acceptance_gate(ctrl, drop_hit, min_improvement_db=0.2, max_hit_rate_drop_pp=1.0)
    assert acc_bad["accepted"] is False

    boot = paired_block_bootstrap(np.array([1.0, 1.0, 2.0, 2.0]), np.array([2.0, 2.0, 3.0, 3.0]), np.array(["a", "a", "b", "b"]), n_resamples=200)
    assert math.isclose(boot["mean_diff_db"], -1.0, abs_tol=1e-9)

    entries = [{"method": "bo", "acceptance": acc_ok, "gpu_seconds": 100.0}]
    winner = select_winning_method(entries)
    assert winner is not None and winner["method"] == "bo"

    jp, cp = write_comparison_artifacts(tmp_path, entries, winner=winner)
    assert jp.exists() and cp.exists()


def test_high_dim_adam_fd_uses_spsa_and_respects_budget(tmp_path: Path) -> None:
    target = np.full(18, 0.25)
    lo, hi = -np.ones(18), np.ones(18)
    eval_calls = 0

    def _fit(z: np.ndarray, need_grad: bool = False) -> EvalResult:
        nonlocal eval_calls
        eval_calls += 1
        loss = float(np.sum((z - target) ** 2))
        return EvalResult(loss_f=loss, val_j=loss, hit_rate_pct=100.0, gpu_seconds=0.1, forward_rays=10)

    def _val(z: np.ndarray) -> EvalResult:
        loss = float(np.sum((z - target) ** 2))
        return EvalResult(loss_f=loss, val_j=loss, hit_rate_pct=100.0)

    res = run_adam(
        _fit, _val, lo, hi, grad_mode="fd", learning_rate=0.01,
        steps=10, validate_every=5, seed=42, out_dir=tmp_path / "adam_spsa",
    )
    assert res["method"] == "adam_fd"
    assert res["steps"] == 10
    # 3 evals/step (base + SPSA plus/minus) instead of 37 evals/step for 18D centered FD
    assert eval_calls == 30
    assert res["best_val_j"] < float(np.sum(target ** 2))
