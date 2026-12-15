"""Fit-only mentor baseline calibration and post-freeze validation reference (W1-05).

100% pure-CPU importable module with zero GPU library imports (`mitsuba`, `sionna`, `drjit`).

Responsibilities:
- Enforce strict anti-leakage guards: only `split == "fit"` rows may enter calibration;
  `val`, `outer_holdout`, `buffer_excluded`, and `external_region` rows are rejected from fitting.
- Delegate mentor-bounded calibration to `src.calibrate.run_calibration` in isolated fit-only mode
  (`suppress_validation=True`, custom `save_dir`) without ever touching `outputs/calibrated/`.
- Verify cumulative mentor bounds (`±2 m` height, `±25°` azimuth, `±2°` electrical tilt, `±2 dB` RS
  power) against the original raw cell inventory and enforce exact RS-power parity between
  `frozen_cells.parquet` and `tx_manifest.parquet`.
- Atomically freeze `frozen_cells.parquet`, `offsets.csv`, and `config_snapshot.yaml` strictly
  *before* invoking `src.experiments.metrics.score` on optional inner-validation rows (`val_rows`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.calibrate import run_calibration
from src.config import ROOT_DIR
from src.experiments.metrics import build_predictions_table, save_scoring_artifacts, score
from src.experiments.runs import (
    TrialContext,
    atomic_save_config_snapshot,
    atomic_write_parquet,
    atomic_write_text,
    hash_cell_table,
)
from src.experiments.splits import validate_join_integrity
from src.kpi_engine import load_simulation_cache

VALID_DEVELOPMENT_STATUSES: frozenset[str] = frozenset({"MEASURED", "FIXTURE", "BLOCKED"})
_ALLOWED_VAL_SPLITS: frozenset[str] = frozenset({"val", "buffer_excluded"})


@dataclass(frozen=True)
class FrozenCells:
    """Immutable descriptor of a fit-only calibrated cell table and optional validation reference."""

    cells_path: Path
    offsets_path: Path
    metrics_path: Path | None
    split_hash: str
    cell_table_hash: str
    n_cells: int
    n_sectors_calibrated: int
    status: str
    reference_metrics: dict[str, Any] | None
    run_dir: Path

    def to_dict(self) -> dict[str, Any]:
        """Serialize FrozenCells metadata into a JSON-compatible dictionary."""
        return {
            "cells_path": str(self.cells_path),
            "offsets_path": str(self.offsets_path),
            "metrics_path": str(self.metrics_path) if self.metrics_path is not None else None,
            "split_hash": self.split_hash,
            "cell_table_hash": self.cell_table_hash,
            "n_cells": int(self.n_cells),
            "n_sectors_calibrated": int(self.n_sectors_calibrated),
            "status": self.status,
            "has_reference_metrics": self.reference_metrics is not None,
            "run_dir": str(self.run_dir),
        }


def _circular_angle_diff_deg(a_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
    """Signed circular angular difference `(a - b)` wrapped to `[-180, 180)` degrees."""
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


def _guard_fit_rows(fit_rows: pd.DataFrame) -> None:
    """Reject any non-'fit' split labels or join integrity errors before calibration begins."""
    if not isinstance(fit_rows, pd.DataFrame):
        raise TypeError(f"fit_rows must be a pandas DataFrame, got {type(fit_rows).__name__}.")
    if not {"split", "row_id"}.issubset(fit_rows.columns):
        raise ValueError("fit_rows requires explicit split and row_id columns.")
    raw_splits = fit_rows["split"]
    if raw_splits.isna().any():
        raise ValueError("Anti-leakage violation: fit_rows contains null split labels.")
    split_vals = raw_splits.astype(str)
    bad_mask = split_vals != "fit"
    if bool(bad_mask.any()):
        bad_counts = split_vals[bad_mask].value_counts().to_dict()
        raise ValueError(
            "Anti-leakage violation: fit_rows must contain strictly 'fit' rows; "
            f"found forbidden split label(s): {bad_counts}."
        )
    validate_join_integrity(fit_rows)


def _guard_val_rows(val_rows: pd.DataFrame, fit_rows: pd.DataFrame) -> None:
    """Ensure inner-validation rows never contain outer_holdout, external_region, or fit rows."""
    if not isinstance(val_rows, pd.DataFrame):
        raise TypeError(f"val_rows must be a pandas DataFrame, got {type(val_rows).__name__}.")
    if not {"split", "row_id"}.issubset(val_rows.columns):
        raise ValueError("val_rows requires explicit split and row_id columns.")
    raw_splits = val_rows["split"]
    if raw_splits.isna().any():
        raise ValueError("Anti-leakage violation: val_rows contains null split labels.")
    split_vals = raw_splits.astype(str)
    bad_labels = sorted(set(split_vals.unique()) - _ALLOWED_VAL_SPLITS)
    if bad_labels:
        raise ValueError(
            "Anti-leakage violation: val_rows may only contain inner-validation splits "
            f"{sorted(_ALLOWED_VAL_SPLITS)}; found forbidden split(s): {bad_labels}."
        )
    validate_join_integrity(val_rows)
    if "row_id" in fit_rows.columns and "row_id" in val_rows.columns:
        fit_ids = set(fit_rows["row_id"].astype(str))
        val_ids = set(val_rows["row_id"].astype(str))
        overlap = fit_ids & val_ids
        if overlap:
            raise ValueError(
                f"Anti-leakage violation: fit_rows and val_rows share {len(overlap)} row_id(s)."
            )


def _resolve_development_run_dir(
    cfg: Mapping[str, Any],
    *,
    trial_ctx: TrialContext | None,
    out_dir: Path | None,
    split_hash: str,
) -> Path:
    """Resolve an isolated output directory guaranteed never to overwrite outputs/calibrated/."""
    if out_dir is not None:
        run_dir = Path(out_dir)
    elif trial_ctx is not None:
        run_dir = Path(trial_ctx.experiment_dir)
    else:
        paths = cfg.get("paths") or {}
        if cfg.get("run_name") and paths.get("outputs_dir") is not None:
            run_dir = Path(paths["outputs_dir"]) / "experiment"
        elif paths.get("runs_dir") is not None:
            run_dir = Path(paths["runs_dir"]) / f"dev_{split_hash[:12]}" / "experiment"
        else:
            raise ValueError("Must supply out_dir, trial_ctx, or cfg['paths']['runs_dir'].")

    protected_paths = {(ROOT_DIR / "outputs" / "calibrated").resolve()}
    cfg_cal = (cfg.get("paths") or {}).get("calibrated_dir")
    if cfg_cal is not None:
        protected_paths.add(Path(cfg_cal).resolve())

    resolved_run = run_dir.resolve()
    resolved_work = (run_dir / "calibration_work").resolve()
    if any(p.is_relative_to(root) for root in protected_paths for p in (resolved_run, resolved_work)):
        raise ValueError(
            f"Refusing to write development outputs into protected calibrated_dir: {resolved_run}."
        )
    return run_dir


def _verify_cumulative_bounds(
    fitted_cells: pd.DataFrame,
    raw_cells: pd.DataFrame,
    bounds: Mapping[str, Any],
) -> None:
    """Verify fitted cells obey all mentor bounds relative to original raw cell inventory."""
    b_height = float(bounds["height_m"])
    b_az = float(bounds["azimuth_deg"])
    b_etilt = float(bounds["electrical_tilt_deg"])
    b_power = float(bounds["rs_power_dbm"])
    tol = 1e-9

    if len(fitted_cells) != len(raw_cells):
        raise ValueError(
            f"Fitted cell count ({len(fitted_cells)}) != raw inventory count ({len(raw_cells)})."
        )

    merged = raw_cells[
        [
            "cell_id",
            "height_m",
            "tx_z_m",
            "azimuth_deg",
            "electrical_tilt_deg",
            "mechanical_tilt_deg",
            "rs_power_dbm",
        ]
    ].merge(
        fitted_cells[
            [
                "cell_id",
                "height_m",
                "tx_z_m",
                "azimuth_deg",
                "electrical_tilt_deg",
                "mechanical_tilt_deg",
                "rs_power_dbm",
            ]
        ],
        on="cell_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_raw", "_fit"),
    )
    if len(merged) != len(raw_cells):
        raise ValueError("Fitted cell table cell_id set does not match raw inventory.")

    dh = np.abs(merged["height_m_fit"].to_numpy(dtype=np.float64) - merged["height_m_raw"].to_numpy(dtype=np.float64))
    dtz = np.abs(merged["tx_z_m_fit"].to_numpy(dtype=np.float64) - merged["tx_z_m_raw"].to_numpy(dtype=np.float64))
    daz = np.abs(
        _circular_angle_diff_deg(
            merged["azimuth_deg_fit"].to_numpy(dtype=np.float64),
            merged["azimuth_deg_raw"].to_numpy(dtype=np.float64),
        )
    )
    det = np.abs(
        merged["electrical_tilt_deg_fit"].to_numpy(dtype=np.float64)
        - merged["electrical_tilt_deg_raw"].to_numpy(dtype=np.float64)
    )
    dmt = np.abs(
        merged["mechanical_tilt_deg_fit"].to_numpy(dtype=np.float64)
        - merged["mechanical_tilt_deg_raw"].to_numpy(dtype=np.float64)
    )
    dp = np.abs(
        merged["rs_power_dbm_fit"].to_numpy(dtype=np.float64)
        - merged["rs_power_dbm_raw"].to_numpy(dtype=np.float64)
    )

    if np.any(dh > b_height + tol) or np.any(dtz > b_height + tol):
        raise ValueError(f"Cumulative height bound (±{b_height} m) exceeded (max={float(max(dh.max(), dtz.max())):.4f} m).")
    if np.any(daz > b_az + tol):
        raise ValueError(f"Cumulative azimuth bound (±{b_az}°) exceeded (max={float(daz.max()):.4f}°).")
    if np.any(det > b_etilt + tol):
        raise ValueError(f"Cumulative electrical tilt bound (±{b_etilt}°) exceeded (max={float(det.max()):.4f}°).")
    if np.any(merged["electrical_tilt_deg_fit"].to_numpy(dtype=np.float64) < -tol):
        raise ValueError("Fitted electrical_tilt_deg dropped below 0.0°.")
    if np.any(dmt > tol):
        raise ValueError("Mechanical tilt must remain locked during mentor calibration.")
    if np.any(dp > b_power + tol):
        raise ValueError(f"Cumulative RS power bound (±{b_power} dB) exceeded (max={float(dp.max()):.4f} dB).")


def _verify_manifest_power_parity(fitted_cells: pd.DataFrame, manifest_path: Path) -> None:
    """Assert tx_manifest.parquet and frozen_cells.parquet agree on post-power rs_power_dbm & earfcn."""
    manifest_df = pd.read_parquet(manifest_path)
    if (not manifest_df.cell_id.is_unique or not fitted_cells.cell_id.is_unique
            or manifest_df.cell_id.isna().any() or fitted_cells.cell_id.isna().any()
            or set(manifest_df.cell_id) != set(fitted_cells.cell_id)):
        raise ValueError("Manifest/cells cell_id mismatch or duplicate cell_id.")

    cell_cols = ["cell_id", "rs_power_dbm", "channel_number"]
    merged = manifest_df[["cell_id", "earfcn", "rs_power_dbm"]].merge(
        fitted_cells[cell_cols],
        on="cell_id",
        how="inner",
        suffixes=("_manifest", "_cells"),
    )
    if len(merged) != len(manifest_df):
        raise ValueError(
            f"Manifest/cells cell_id mismatch: matched {len(merged)} of {len(manifest_df)} manifest rows."
        )
    if np.any(
        pd.to_numeric(merged["earfcn"], errors="raise").to_numpy(dtype=np.int64)
        != pd.to_numeric(merged["channel_number"], errors="raise").to_numpy(dtype=np.int64)
    ):
        raise ValueError("Manifest/cells join integrity violation: earfcn != channel_number.")

    if not np.allclose(
        merged["rs_power_dbm_manifest"].to_numpy(dtype=np.float64),
        merged["rs_power_dbm_cells"].to_numpy(dtype=np.float64),
        atol=1e-9,
        rtol=0.0,
    ):
        max_diff = float(
            np.max(
                np.abs(
                    merged["rs_power_dbm_manifest"].to_numpy(dtype=np.float64)
                    - merged["rs_power_dbm_cells"].to_numpy(dtype=np.float64)
                )
            )
        )
        raise ValueError(
            f"RS power mismatch between tx_manifest.parquet and frozen_cells.parquet (max_diff={max_diff:.6f} dB)."
        )


def run_development(
    cfg: dict[str, Any],
    fit_rows: pd.DataFrame,
    split_hash: str,
    *,
    trial_ctx: TrialContext | None = None,
    out_dir: Path | None = None,
    roof_z_override: dict[Any, float] | Callable[[pd.DataFrame], dict[Any, float]] | None = None,
    stage_tracer: Callable[..., list[list[dict[str, Any]]]] | None = None,
    full_simulator: Callable[..., dict[str, Any]] | None = None,
    val_rows: pd.DataFrame | None = None,
    score_policy: dict[str, Any] | None = None,
    status_mode: str = "MEASURED",
) -> FrozenCells:
    """Refit the mentor baseline strictly on `fit_rows`, freeze cells, then optionally score `val_rows`.

    Args:
        cfg: Resolved project/trial configuration dictionary.
        fit_rows: Inner-fit scanner observations (`split == "fit"` only).
        split_hash: Deterministic SHA-256 hash of the active split artifact.
        trial_ctx: Optional isolated `TrialContext` for event logging and manifest hash updates.
        out_dir: Optional explicit output directory (overrides `trial_ctx.experiment_dir`).
        roof_z_override: Optional roof-elevation dict or callable for pure-CPU execution.
        stage_tracer: Optional injectable candidate tracer replacing GPU search subprocesses.
        full_simulator: Optional injectable full simulator replacing GPU ray tracing.
        val_rows: Optional inner-validation observations scored strictly *after* freezing cells.
        score_policy: Optional policy overrides forwarded to `src.experiments.metrics.score`.
        status_mode: Evidence tag (`"MEASURED"`, `"FIXTURE"`, or `"BLOCKED"`).

    Returns:
        `FrozenCells` pointing to atomically persisted `frozen_cells.parquet`, `offsets.csv`,
        and optional post-freeze validation `metrics.json`.
    """
    if status_mode not in VALID_DEVELOPMENT_STATUSES:
        raise ValueError(
            f"Invalid status_mode {status_mode!r}; expected one of {sorted(VALID_DEVELOPMENT_STATUSES)}."
        )
    clean_split_hash = str(split_hash or "").strip()
    if not clean_split_hash:
        raise ValueError("split_hash must be a non-empty string.")

    # 1. Strict anti-leakage guards BEFORE any calibration work
    _guard_fit_rows(fit_rows)
    if val_rows is not None:
        _guard_val_rows(val_rows, fit_rows)

    run_dir = _resolve_development_run_dir(
        cfg,
        trial_ctx=trial_ctx,
        out_dir=out_dir,
        split_hash=clean_split_hash,
    )
    work_dir = run_dir / "calibration_work"
    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    raw_cells_df = pd.read_parquet(cfg["paths"]["cells_parquet"])

    # 2. Fit-only mentor calibration with validation completely suppressed
    cal_report = run_calibration(
        cfg,
        fit_scanner_df=fit_rows,
        save_dir=work_dir,
        suppress_validation=True,
        roof_z_override=roof_z_override,
        stage_tracer=stage_tracer,
        full_simulator=full_simulator,
    )

    fitted_cells = pd.read_parquet(Path(cal_report["calibrated_cells_path"]))
    offsets_df = pd.read_csv(Path(cal_report["offsets_path"]))
    manifest_path = Path(cal_report["manifest_path"])

    # 3. Verify cumulative mentor bounds & post-power manifest consistency
    _verify_cumulative_bounds(fitted_cells, raw_cells_df, cfg["calibration_bounds"])
    _verify_manifest_power_parity(fitted_cells, manifest_path)

    # 4. Atomically freeze cells, offsets, and config snapshot BEFORE any validation scoring
    cells_path = atomic_write_parquet(run_dir / "frozen_cells.parquet", fitted_cells, index=False)
    offsets_path = atomic_write_text(run_dir / "offsets.csv", offsets_df.to_csv(index=False))
    atomic_save_config_snapshot(cfg, run_dir / "config_snapshot.yaml")

    cell_table_hash = hash_cell_table(cells_path)
    if not cell_table_hash:
        raise RuntimeError(f"Failed to compute cell_table_hash for {cells_path}.")

    n_cells = int(len(fitted_cells))
    n_sectors_calibrated = int(cal_report["sectors_geometry_tuned"])

    if trial_ctx is not None:
        trial_ctx.manifest["cell_table_hash"] = cell_table_hash
        trial_ctx.manifest["split_hash"] = clean_split_hash
        trial_ctx.log_event(
            {
                "event": "development_frozen",
                "split_hash": clean_split_hash,
                "cell_table_hash": cell_table_hash,
                "n_cells": n_cells,
                "n_sectors_calibrated": n_sectors_calibrated,
                "cells_power_tuned": int(cal_report["cells_power_tuned"]),
                "status": status_mode,
                "cells_path": str(cells_path),
                "offsets_path": str(offsets_path),
            }
        )

    # 5. Strictly post-freeze inner-validation scoring (when val_rows and sim cache exist)
    metrics_path: Path | None = None
    reference_metrics: dict[str, Any] | None = None

    if val_rows is not None and manifest_path.is_file():
        pg_by_earfcn, manifest_df = load_simulation_cache(work_dir)
        val_eval_df = val_rows.copy()
        preds_df = build_predictions_table(
            val_eval_df,
            pg_by_earfcn,
            manifest_df,
            cfg,
            include_path_gain=True,
        )

        post_kpis = cal_report.get("post_power_kpis")
        outdoor_hit_pct: float | None = None
        if isinstance(post_kpis, Mapping):
            comp_stats = post_kpis.get("composite")
            if isinstance(comp_stats, Mapping) and comp_stats.get("outdoor_hit_pct") is not None:
                outdoor_hit_pct = float(comp_stats["outdoor_hit_pct"])

        eff_policy: dict[str, Any] = {
            "required_earfcns": [int(ch) for ch in cfg.get("rf", {}).get("earfcns", [6250, 1700, 1871, 2850])],
            "min_measured_rsrp_dbm": float(cfg.get("validation", {}).get("min_measured_rsrp_dbm", -125.0)),
            "min_simulated_rsrp_dbm": float(cfg.get("validation", {}).get("min_simulated_rsrp_dbm", -135.0)),
        }
        if score_policy:
            eff_policy.update(score_policy)

        scored = score(
            preds_df,
            candidate=None,
            eligible=preds_df,
            policy=eff_policy,
            outdoor_hit_pct=outdoor_hit_pct,
        )
        scored["post_power_kpis"] = post_kpis
        scored["development_summary"] = {
            "status": status_mode,
            "split_hash": clean_split_hash,
            "cell_table_hash": cell_table_hash,
            "n_cells": n_cells,
            "sectors_total": int(cal_report["sectors_total"]),
            "sectors_active_ge30_train": int(cal_report["sectors_active_ge30_train"]),
            "n_sectors_calibrated": n_sectors_calibrated,
            "cells_power_tuned": int(cal_report["cells_power_tuned"]),
            "fit_samples": int(cal_report["fit_samples"]),
        }

        # Keep TrialContext's top-level metrics.json gated by finalize("COMPLETED") when trial is open
        if (
            trial_ctx is not None
            and out_dir is None
            and trial_ctx.manifest.get("status") != "COMPLETED"
        ):
            scoring_out_dir = run_dir / "validation"
        else:
            scoring_out_dir = run_dir

        saved = save_scoring_artifacts(
            scoring_out_dir,
            metrics_report=scored,
            predictions_df=preds_df,
        )
        metrics_path = Path(saved["paths"]["metrics.json"])
        reference_metrics = scored

        if trial_ctx is not None:
            trial_ctx.log_event(
                {
                    "event": "development_scored",
                    "metrics_path": str(metrics_path),
                    "val_status": scored.get("status"),
                    "val_equal_weighted_mae_db": (
                        scored.get("reference", {}).get("equal_weighted", {}).get("mae_db")
                    ),
                }
            )

    return FrozenCells(
        cells_path=cells_path,
        offsets_path=offsets_path,
        metrics_path=metrics_path,
        split_hash=clean_split_hash,
        cell_table_hash=cell_table_hash,
        n_cells=n_cells,
        n_sectors_calibrated=n_sectors_calibrated,
        status=status_mode,
        reference_metrics=reference_metrics,
        run_dir=run_dir,
    )
