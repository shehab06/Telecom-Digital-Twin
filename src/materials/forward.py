"""Differentiable forward evaluation, pre-flight AD/FD gradient probe, and *_fd fallback."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np


@dataclass
class EvalResult:
    """Standardized return object from any forward/backward material evaluation."""

    loss_f: float
    val_j: float | None = None
    grad: np.ndarray | None = None
    hit_rate_pct: float = 0.0
    below_floor_pct: float = 0.0
    gpu_seconds: float = 0.0
    forward_rays: int = 0
    backward_passes: int = 0
    grad_mode: str = "none"
    extra: dict[str, Any] = field(default_factory=dict)


class MaterialEvaluator(Protocol):
    """Protocol implemented by both Sionna RT evaluators and CPU unit-test fixtures."""

    def evaluate_fit(
        self,
        latent_vector: np.ndarray,
        *,
        need_grad: bool = False,
        seed: int | None = None,
    ) -> EvalResult: ...

    def evaluate_val(
        self,
        latent_vector: np.ndarray,
        *,
        seed: int | None = None,
    ) -> EvalResult: ...


def compute_centered_fd_gradient(
    loss_fn: Callable[[np.ndarray], float],
    z: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    step: float = 1e-2,
    frozen_mask: list[bool] | None = None,
) -> tuple[np.ndarray, int]:
    """Compute bounded finite-difference gradient using matched seeds.

    Uses centered differences in interior coordinates and one-sided differences
    when a coordinate sits too close to a bound. Returns ``(grad, n_evals)``.
    """
    x = np.asarray(z, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    grad = np.zeros_like(x)
    n_evals = 0

    for i in range(len(x)):
        if frozen_mask is not None and frozen_mask[i]:
            continue
        if hi[i] - lo[i] <= 1e-12:
            continue
        h = min(float(step), 0.25 * (hi[i] - lo[i]))
        can_plus = x[i] + h <= hi[i]
        can_minus = x[i] - h >= lo[i]

        if can_plus and can_minus:
            xp = x.copy()
            xm = x.copy()
            xp[i] += h
            xm[i] -= h
            grad[i] = (float(loss_fn(xp)) - float(loss_fn(xm))) / (2.0 * h)
            n_evals += 2
        elif can_plus:
            xp = x.copy()
            xp[i] += h
            grad[i] = (float(loss_fn(xp)) - float(loss_fn(x))) / h
            n_evals += 2
        elif can_minus:
            xm = x.copy()
            xm[i] -= h
            grad[i] = (float(loss_fn(x)) - float(loss_fn(xm))) / h
            n_evals += 2

    return grad, n_evals


def run_gradient_probe(
    ad_eval_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    fwd_eval_fn: Callable[[np.ndarray], float],
    z0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    frozen_mask: list[bool] | None = None,
    fd_step_large: float = 1e-2,
    fd_step_small: float = 2e-3,
    rel_tol: float = 0.10,
    noise_floor: float = 1e-4,
) -> dict[str, Any]:
    """Compare AD gradients against centered finite differences at two step sizes.

    Marks each parameter as ``verified``, ``flat``, or ``discontinuous``.
    The overall probe passes only when every non-frozen parameter is ``verified`` or ``flat``.
    """
    x0 = np.asarray(z0, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()

    t0 = time.perf_counter()
    try:
        base_loss, ad_grad = ad_eval_fn(x0)
        ad_grad = np.asarray(ad_grad, dtype=np.float64).ravel()
        if not np.isfinite(base_loss) or not np.all(np.isfinite(ad_grad)):
            raise ValueError("AD returned nonfinite loss or gradient.")
    except Exception as exc:
        return {
            "passed": False,
            "recommended_grad_mode": "fd_fallback",
            "reason": f"AD evaluation failed: {exc}",
            "parameters": [],
            "elapsed_s": float(time.perf_counter() - t0),
        }

    fd_large, evals_l = compute_centered_fd_gradient(
        fwd_eval_fn, x0, lo, hi, step=fd_step_large, frozen_mask=frozen_mask
    )
    fd_small, evals_s = compute_centered_fd_gradient(
        fwd_eval_fn, x0, lo, hi, step=fd_step_small, frozen_mask=frozen_mask
    )

    params: list[dict[str, Any]] = []
    all_ok = True
    for i in range(len(x0)):
        if frozen_mask is not None and frozen_mask[i]:
            params.append({"index": i, "status": "frozen", "ad": 0.0, "fd_large": 0.0, "fd_small": 0.0})
            continue
        g_ad = float(ad_grad[i])
        g_l = float(fd_large[i])
        g_s = float(fd_small[i])
        denom = max(abs(g_s), abs(g_l), abs(g_ad))
        if denom < noise_floor:
            status = "flat"
        else:
            same_sign = (g_ad * g_s > 0.0) and (g_l * g_s > 0.0)
            rel_err_s = abs(g_ad - g_s) / max(abs(g_s), noise_floor)
            rel_err_l = abs(g_ad - g_l) / max(abs(g_l), noise_floor)
            if same_sign and min(rel_err_s, rel_err_l) <= float(rel_tol):
                status = "verified"
            else:
                status = "discontinuous"
                all_ok = False
        params.append(
            {
                "index": i,
                "status": status,
                "ad": g_ad,
                "fd_large": g_l,
                "fd_small": g_s,
            }
        )

    return {
        "passed": bool(all_ok),
        "recommended_grad_mode": "ad" if all_ok else "fd_fallback",
        "reason": "all active derivatives verified" if all_ok else "one or more active derivatives discontinuous",
        "base_loss": float(base_loss),
        "fd_evals": int(evals_l + evals_s),
        "parameters": params,
        "elapsed_s": float(time.perf_counter() - t0),
    }


def verify_forward_parity_numpy(
    gain_faces: np.ndarray,
    rs_power_dbm: np.ndarray,
    measured_rsrp_dbm: np.ndarray,
    earfcns: np.ndarray,
    *,
    feeder_loss_db: float = 0.0,
    min_simulated_rsrp_dbm: float = -135.0,
    huber_delta_db: float = 1.0,
    prior_lambda_db: float = 0.01,
    latent_vector: np.ndarray | None = None,
    n_groups: int | None = None,
) -> dict[str, Any]:
    """Compute exact NumPy reference forward metrics from raw face gains."""
    from src.materials.observations import (
        compute_carrier_balanced_mae_j,
        compute_link_errors,
        compute_smooth_fit_loss_f,
        path_gain_to_rsrp_exact_dbm,
    )

    g = np.asarray(gain_faces, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 2:
        raise ValueError(f"Expected per-link two-face gain shape (N, 2), got {g.shape}.")
    g_lin = 0.5 * (g[:, 0] + g[:, 1])
    pred = path_gain_to_rsrp_exact_dbm(g_lin, rs_power_dbm, feeder_loss_db=feeder_loss_db)
    err = compute_link_errors(pred, measured_rsrp_dbm, min_simulated_rsrp_dbm=min_simulated_rsrp_dbm)
    loss_f = compute_smooth_fit_loss_f(
        err,
        earfcns,
        latent_vector,
        n_groups=n_groups,
        huber_delta_db=huber_delta_db,
        prior_lambda_db=prior_lambda_db,
    )
    score_j = compute_carrier_balanced_mae_j(err, earfcns)
    return {
        "linear_gain": g_lin,
        "pred_rsrp_dbm": pred,
        "errors_db": err,
        "loss_f": float(loss_f),
        "val_j": float(score_j),
        "hit_rate_pct": float(100.0 * np.mean(g_lin > 0.0)) if len(g_lin) else 0.0,
        "below_floor_pct": float(100.0 * np.mean(pred < float(min_simulated_rsrp_dbm))) if len(pred) else 0.0,
    }


def _drjit_loss_and_grad(
    dr: Any,
    mi: Any,
    scene: Any,
    meas_surface: Any,
    solver: Any,
    tx_df: Any,
    obs_df: Any,
    latent_z: np.ndarray,
    group_ids: list[str],
    freq_hz: float,
    prior_eps_r: float,
    prior_sigma: float,
    prior_scattering: float,
    rt_cfg: dict[str, Any],
    *,
    feeder_loss_db: float = 0.0,
    min_simulated_rsrp_dbm: float = -135.0,
    huber_delta_db: float = 1.0,
    prior_lambda_db: float = 0.01,
    compute_grad: bool = False,
) -> tuple[float, np.ndarray | None, dict[str, Any]]:
    """Run one Sionna RT RadioMapSolver call in ``loop_mode='evaluated'`` with optional Dr.Jit AD."""
    from sionna.rt.scene_utils import extend_scene_with_mesh  # type: ignore

    solver.loop_mode = "evaluated"
    z_dr = [mi.Float(float(v)) for v in latent_z]
    if compute_grad:
        for zv in z_dr:
            dr.enable_grad(zv)

    # Bind group material properties as Dr.Jit expressions after frequency setup
    s0 = min(max(float(prior_scattering), 1e-6), 1.0 - 1e-6)
    logit_s0 = math.log(s0 / (1.0 - s0))
    for gi, gid in enumerate(group_ids):
        mat_id = f"bldg_group_{gid}_mat"
        mat = scene.radio_materials[mat_id]
        u_dr, v_dr, w_dr = z_dr[3 * gi], z_dr[3 * gi + 1], z_dr[3 * gi + 2]
        mat.relative_permittivity = mi.Float(1.0) + mi.Float(max(prior_eps_r - 1.0, 0.0)) * dr.exp(u_dr)
        mat.conductivity = mi.Float(prior_sigma) * dr.exp(v_dr)
        if prior_scattering > 0.0:
            mat.scattering_coefficient = dr.rcp(mi.Float(1.0) + dr.exp(-(mi.Float(logit_s0) + w_dr)))

    mod_scene = extend_scene_with_mesh(scene.mi_scene, meas_surface)
    rm = solver(
        scene=scene,
        measurement_surface=meas_surface,
        modified_scene=mod_scene,
        check_cells_area=True,
        samples_per_tx=int(rt_cfg["samples_per_tx"]),
        max_depth=int(rt_cfg["max_depth"]),
        los=bool(rt_cfg["los"]),
        specular_reflection=bool(rt_cfg["specular_reflection"]),
        diffuse_reflection=bool(rt_cfg["diffuse_reflection"]),
        refraction=bool(rt_cfg["refraction"]),
        diffraction=bool(rt_cfg["diffraction"]),
        edge_diffraction=bool(rt_cfg["edge_diffraction"]),
        seed=int(rt_cfg["seed"]),
    )

    n_tiles = len(obs_df)
    n_faces = int(meas_surface.face_count())
    tx_idx = mi.UInt32(obs_df["tx_local_idx"].to_numpy(dtype=np.uint32))
    flat_j = obs_df["tile_flat_idx"].to_numpy(dtype=np.uint32)
    f0 = mi.UInt32(tx_idx * n_faces + 2 * flat_j)
    f1 = mi.UInt32(tx_idx * n_faces + 2 * flat_j + 1)

    pg_flat = dr.ravel(rm.path_gain)
    g_lin = mi.Float(0.5) * (dr.gather(mi.Float, pg_flat, f0) + dr.gather(mi.Float, pg_flat, f1))
    p_tx_mw = mi.Float(
        np.power(10.0, (obs_df["rs_power_dbm"].to_numpy(dtype=np.float64) - float(feeder_loss_db)) / 10.0).astype(
            np.float32
        )
    )
    p_rx_mw = dr.maximum(g_lin * p_tx_mw, mi.Float(1e-25))
    pred_dbm = mi.Float(10.0 / math.log(10.0)) * dr.log(p_rx_mw)
    pred_clamped = dr.maximum(pred_dbm, mi.Float(float(min_simulated_rsrp_dbm)))
    meas_dbm = mi.Float(obs_df["measured_rsrp_dbm"].to_numpy(dtype=np.float32))
    err = pred_clamped - meas_dbm
    delta = mi.Float(float(huber_delta_db))
    smooth_abs = dr.sqrt(err * err + delta * delta) - delta
    data_loss = dr.mean(smooth_abs)

    reg = mi.Float(0.0)
    k = max(1, len(group_ids))
    if prior_lambda_db != 0.0:
        for zv in z_dr:
            reg = reg + zv * zv
        reg = reg * mi.Float(float(prior_lambda_db) / float(k))

    total_loss = data_loss + reg
    loss_val = float(total_loss.numpy()[0])

    grad_np: np.ndarray | None = None
    if compute_grad:
        dr.backward(total_loss)
        grad_np = np.array([float(dr.grad(zv).numpy()[0]) for zv in z_dr], dtype=np.float64)

    g_np = np.asarray(g_lin.numpy(), dtype=np.float64)
    p_np = np.asarray(pred_dbm.numpy(), dtype=np.float64)
    info = {
        "n_tiles": int(n_tiles),
        "hit_rate_pct": float(100.0 * np.mean(g_np > 0.0)) if n_tiles else 0.0,
        "below_floor_pct": float(100.0 * np.mean(p_np < float(min_simulated_rsrp_dbm))) if n_tiles else 0.0,
    }
    return loss_val, grad_np, info


def select_search_panel(
    obs_df: Any,
    cells_df: Any,
    *,
    tx_per_earfcn: int = 2,
) -> tuple[dict[int, Any], dict[int, Any], dict[int, Any]]:
    """Select up to ``tx_per_earfcn`` fit-supported TXs per EARFCN for fast panel evaluation.

    Returns ``(panel_tx_by_earfcn, fit_obs_by_earfcn, val_obs_by_earfcn)`` with
    ``tx_local_idx`` attached to each observation frame.
    """
    fit_all = obs_df[obs_df["split"] == "fit"].copy()
    val_all = obs_df[obs_df["split"] == "val"].copy()

    tx_by_e: dict[int, Any] = {}
    fit_by_e: dict[int, Any] = {}
    val_by_e: dict[int, Any] = {}

    for earfcn in sorted(int(e) for e in fit_all["earfcn"].unique()):
        f_sub = fit_all[fit_all["earfcn"] == earfcn]
        counts = f_sub.groupby("cell_id").size().reset_index(name="n_fit")
        c_sub = cells_df[cells_df["channel_number"] == earfcn].merge(counts, on="cell_id", how="inner")
        if len(c_sub) == 0:
            continue
        c_sub = c_sub.sort_values(["n_fit", "cell_id"], ascending=[False, True]).head(int(tx_per_earfcn)).reset_index(drop=True)
        idx_map = {int(cid): i for i, cid in enumerate(c_sub["cell_id"].to_numpy())}
        tx_by_e[earfcn] = c_sub

        fp = f_sub[f_sub["cell_id"].isin(idx_map)].copy()
        fp["tx_local_idx"] = fp["cell_id"].map(idx_map).astype(np.int64)
        fit_by_e[earfcn] = fp.reset_index(drop=True)

        vp = val_all[(val_all["earfcn"] == earfcn) & (val_all["cell_id"].isin(idx_map))].copy()
        if len(vp) > 0:
            vp["tx_local_idx"] = vp["cell_id"].map(idx_map).astype(np.int64)
            val_by_e[earfcn] = vp.reset_index(drop=True)

    return tx_by_e, fit_by_e, val_by_e


class SionnaMaterialEvaluator:
    """Live CUDA/Dr.Jit Sionna RT evaluator for all 5 continuous optimizers and bo_categorical."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        scene_xml_path: Any,
        obs_df: Any,
        cells_df: Any,
        group_ids: list[str],
        mat_cfg: dict[str, Any],
    ) -> None:
        import drjit as dr  # type: ignore
        import mitsuba as mi  # type: ignore
        import sionna.rt as rt  # type: ignore

        self._dr = dr
        self._mi = mi
        self._rt = rt
        self.cfg = cfg
        self.mat_cfg = mat_cfg
        self.group_ids = list(group_ids)
        self.prior_material = str(cfg["scene"]["building_material"])
        self.prior_scattering = float(cfg["scene"]["building_scattering_coefficient"])
        self.feeder_loss_db = float(cfg["rf"].get("feeder_loss_db", 0.0))
        self.min_sim_dbm = float(cfg["validation"]["min_simulated_rsrp_dbm"])
        self.huber_delta_db = float(mat_cfg["loss"]["huber_delta_db"])
        self.prior_lambda_db = float(mat_cfg["loss"]["prior_lambda_db"])

        search_cfg = mat_cfg["search"]
        # Respect current config/default.yaml physics profile while letting search.samples_per_tx control cost
        rt_cfg = dict(cfg["ray_tracing"])
        if search_cfg.get("samples_per_tx") is not None:
            rt_cfg["samples_per_tx"] = int(search_cfg["samples_per_tx"])
        self.rt_cfg = rt_cfg

        self.scene = rt.load_scene(str(scene_xml_path), merge_shapes=False)
        self.meas_surface = mi.load_dict(
            {"type": "ply", "filename": str(cfg["paths"]["meas_surface_ply"]), "face_normals": True}
        )
        self.solver = rt.RadioMapSolver()

        tx_per_e = int(search_cfg.get("tx_per_earfcn", 2))
        self.tx_by_e, self.fit_by_e, self.val_by_e = select_search_panel(obs_df, cells_df, tx_per_earfcn=tx_per_e)
        if not self.tx_by_e:
            raise ValueError("No fit-supported transmitters found for the selected search panel.")

    def _setup_carrier(self, earfcn: int, tx_df: Any, seed: int | None = None) -> tuple[float, dict[str, Any]]:
        from src.rf_model import configure_scene_rf, earfcn_to_band_info, sector_orientation_rad

        _, _, freq_hz = earfcn_to_band_info(int(earfcn))
        configure_scene_rf(self.scene, freq_hz, self.cfg["rf"], scene_cfg=self.cfg.get("scene"))
        for i, (_, r) in enumerate(tx_df.iterrows()):
            self.scene.add(
                self._rt.Transmitter(
                    name=f"tx_{i}_cid_{int(r['cell_id'])}",
                    position=[float(r["local_x"]), float(r["local_y"]), float(r["tx_z_m"])],
                    orientation=sector_orientation_rad(
                        float(r["azimuth_deg"]),
                        float(r["total_tilt_deg"]),
                    ),
                    power_dbm=float(r["rs_power_dbm"]),
                    display_radius=6.0,
                )
            )
        rt_run = dict(self.rt_cfg)
        if seed is not None:
            rt_run["seed"] = int(seed)
        return float(freq_hz), rt_run

    def _eval_split(
        self,
        obs_by_e: dict[int, Any],
        *,
        latent_z: np.ndarray | None = None,
        categories_by_group: dict[str, str] | None = None,
        need_grad: bool = False,
        apply_penalty: bool = True,
        seed: int | None = None,
    ) -> EvalResult:
        from src.materials.state import eval_itu_material, resolve_per_carrier_properties
        from sionna.rt.scene_utils import extend_scene_with_mesh  # type: ignore

        if not obs_by_e:
            return EvalResult(loss_f=float("nan"), val_j=float("nan"), hit_rate_pct=0.0)

        t0 = time.perf_counter()
        n_carriers = len(obs_by_e)
        total_loss = 0.0
        total_hit = 0.0
        total_below = 0.0
        total_rays = 0
        total_bwd = 0
        grad_accum = np.zeros(3 * len(self.group_ids), dtype=np.float64) if need_grad else None

        for earfcn, sub_obs in sorted(obs_by_e.items()):
            tx_df = self.tx_by_e[earfcn]
            freq_hz, rt_run = self._setup_carrier(earfcn, tx_df, seed=seed)
            total_rays += int(len(tx_df)) * int(rt_run["samples_per_tx"])

            # Compare every finalist with the same unpenalized MAE, including
            # continuous candidates whose training objective is smoothed.
            if categories_by_group is not None or not apply_penalty:
                resolved = resolve_per_carrier_properties(
                    group_ids=self.group_ids,
                    earfcns=[earfcn],
                    prior_material=self.prior_material,
                    prior_scattering=self.prior_scattering,
                    latent_vector=latent_z,
                    categories_by_group=categories_by_group,
                )[str(earfcn)]
                for mat_id, props in resolved.items():
                    mat = self.scene.radio_materials[mat_id]
                    mat.relative_permittivity = float(props["relative_permittivity"])
                    mat.conductivity = float(props["conductivity"])
                    mat.scattering_coefficient = float(props["scattering_coefficient"])

                mod_scene = extend_scene_with_mesh(self.scene.mi_scene, self.meas_surface)
                rm = self.solver(
                    scene=self.scene,
                    measurement_surface=self.meas_surface,
                    modified_scene=mod_scene,
                    check_cells_area=True,
                    samples_per_tx=int(rt_run["samples_per_tx"]),
                    max_depth=int(rt_run["max_depth"]),
                    los=bool(rt_run["los"]),
                    specular_reflection=bool(rt_run["specular_reflection"]),
                    diffuse_reflection=bool(rt_run["diffuse_reflection"]),
                    refraction=bool(rt_run["refraction"]),
                    diffraction=bool(rt_run["diffraction"]),
                    edge_diffraction=bool(rt_run["edge_diffraction"]),
                    seed=int(rt_run["seed"]),
                )
                pg_faces = np.asarray(rm.path_gain.numpy(), dtype=np.float64)
                tx_i = sub_obs["tx_local_idx"].to_numpy(dtype=np.int64)
                flat_j = sub_obs["tile_flat_idx"].to_numpy(dtype=np.int64)
                g_pair = np.column_stack([pg_faces[tx_i, 2 * flat_j], pg_faces[tx_i, 2 * flat_j + 1]])
                vp = verify_forward_parity_numpy(
                    g_pair,
                    sub_obs["rs_power_dbm"].to_numpy(dtype=np.float64),
                    sub_obs["measured_rsrp_dbm"].to_numpy(dtype=np.float64),
                    sub_obs["earfcn"].to_numpy(dtype=np.int64),
                    feeder_loss_db=self.feeder_loss_db,
                    min_simulated_rsrp_dbm=self.min_sim_dbm,
                    huber_delta_db=self.huber_delta_db,
                    prior_lambda_db=0.0,
                )
                total_loss += float(vp["val_j"])
                total_hit += float(vp["hit_rate_pct"])
                total_below += float(vp["below_floor_pct"])
            else:
                base = eval_itu_material(self.prior_material, freq_hz)
                z = np.zeros(3 * len(self.group_ids), dtype=np.float64) if latent_z is None else np.asarray(latent_z, dtype=np.float64)
                lv, g_vec, info = _drjit_loss_and_grad(
                    self._dr,
                    self._mi,
                    self.scene,
                    self.meas_surface,
                    self.solver,
                    tx_df,
                    sub_obs,
                    z,
                    self.group_ids,
                    freq_hz,
                    float(base["relative_permittivity"]),
                    float(base["conductivity"]),
                    self.prior_scattering,
                    rt_run,
                    feeder_loss_db=self.feeder_loss_db,
                    min_simulated_rsrp_dbm=self.min_sim_dbm,
                    huber_delta_db=self.huber_delta_db,
                    prior_lambda_db=(self.prior_lambda_db if apply_penalty else 0.0),
                    compute_grad=need_grad,
                )
                total_loss += float(lv)
                total_hit += float(info["hit_rate_pct"])
                total_below += float(info["below_floor_pct"])
                if need_grad and g_vec is not None and grad_accum is not None:
                    grad_accum += g_vec
                    total_bwd += 1

        elapsed = float(time.perf_counter() - t0)
        mean_loss = float(total_loss / float(n_carriers))
        mean_grad = (grad_accum / float(n_carriers)) if grad_accum is not None else None
        return EvalResult(
            loss_f=mean_loss,
            val_j=mean_loss,
            grad=mean_grad,
            hit_rate_pct=float(total_hit / float(n_carriers)),
            below_floor_pct=float(total_below / float(n_carriers)),
            gpu_seconds=elapsed,
            forward_rays=int(total_rays),
            backward_passes=int(total_bwd),
            grad_mode="ad" if need_grad else "none",
        )

    def evaluate_fit(self, z: np.ndarray, need_grad: bool = False, *, seed: int | None = None) -> EvalResult:
        return self._eval_split(self.fit_by_e, latent_z=z, need_grad=need_grad, apply_penalty=True, seed=seed)

    def evaluate_val(self, z: np.ndarray, *, seed: int | None = None) -> EvalResult:
        target = self.val_by_e if self.val_by_e else self.fit_by_e
        return self._eval_split(target, latent_z=z, need_grad=False, apply_penalty=False, seed=seed)

    def evaluate_fit_cats(self, cat_map: dict[str, str], *, seed: int | None = None) -> EvalResult:
        return self._eval_split(self.fit_by_e, categories_by_group=cat_map, need_grad=False, apply_penalty=False, seed=seed)

    def evaluate_val_cats(self, cat_map: dict[str, str], *, seed: int | None = None) -> EvalResult:
        target = self.val_by_e if self.val_by_e else self.fit_by_e
        return self._eval_split(target, categories_by_group=cat_map, need_grad=False, apply_penalty=False, seed=seed)

    def run_preflight_probe(self, lower: np.ndarray, upper: np.ndarray, frozen_mask: list[bool]) -> dict[str, Any]:
        z0 = np.zeros(len(lower), dtype=np.float64)

        def _ad(x: np.ndarray) -> tuple[float, np.ndarray]:
            r = self.evaluate_fit(x, need_grad=True)
            if r.grad is None:
                raise RuntimeError("AD returned no gradient.")
            return float(r.loss_f), np.asarray(r.grad, dtype=np.float64)

        def _fwd(x: np.ndarray) -> float:
            return float(self.evaluate_fit(x, need_grad=False).loss_f)

        return run_gradient_probe(_ad, _fwd, z0, lower, upper, frozen_mask=frozen_mask)
