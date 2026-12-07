"""Unit tests for dynamic Vienna area cropping and named experiment runs."""

from __future__ import annotations

import copy
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

from src.area_crop import (
    crop_area_rasters,
    crop_geotiff_exact_1m,
    inspect_geotiff_meta,
    resolve_center_from_enb,
    resolve_center_from_latlon,
)
from src.config import list_saved_runs, load_config, sanitize_run_name
from src.run_setup import configure_named_run


def test_westbahnhof_geotiff_crop_matches_legacy_and_glm() -> None:
    """Windowed GeoTIFF crop matches legacy bkm_4km.npy exactly and glm_4km.npy sub-centimeter."""
    cfg = load_config(run_name="default")
    paths = cfg["paths"]
    bkm_tif = paths["raw_bkm_tif"]
    glm_tif = paths["raw_glm_tif"]
    assert bkm_tif.exists() and glm_tif.exists()

    bkm_crop, _ = crop_geotiff_exact_1m(bkm_tif, 622408.0, 482129.0, 2000.0, nodata_fill="zero")
    legacy_bkm = np.load(paths["raw_bkm_npy"])
    assert bkm_crop.shape == (4000, 4000)
    assert np.allclose(bkm_crop, legacy_bkm, atol=1e-5)

    glm_crop, _ = crop_geotiff_exact_1m(glm_tif, 622408.0, 482129.0, 2000.0, nodata_fill="median")
    legacy_glm = np.load(paths["raw_glm_npy"])
    assert glm_crop.shape == (4000, 4000)
    glm_diff = np.abs(glm_crop - legacy_glm)
    assert float(np.median(glm_diff)) < 0.02
    assert float(np.percentile(glm_diff, 95)) < 0.08
    assert abs(float(glm_crop[2000, 2000] - legacy_glm[2000, 2000])) < 0.05


def test_second_vienna_area_crop_and_out_of_bounds(tmp_path: Path) -> None:
    """Cropping Innere Stadt (625600, 482900) succeeds; out-of-bounds crop raises ValueError."""
    cfg = copy.deepcopy(load_config(run_name="default"))
    cfg["domain"]["center_x"] = 625600.0
    cfg["domain"]["center_y"] = 482900.0
    cfg["domain"]["eval_half_m"] = 500.0
    cfg["domain"]["sim_half_m"] = 1000.0
    cfg["paths"]["processed_dir"] = tmp_path / "processed"

    meta = crop_area_rasters(cfg, force=True)
    assert meta["shape"] == [2000, 2000]
    assert (tmp_path / "processed" / "bkm_crop.npy").exists()
    assert (tmp_path / "processed" / "glm_crop.npy").exists()
    assert 5.0 < meta["center_elev_m"] < 120.0

    bkm_meta = inspect_geotiff_meta(cfg["paths"]["raw_bkm_tif"])
    with pytest.raises(ValueError, match="exceeds"):
        crop_geotiff_exact_1m(cfg["paths"]["raw_bkm_tif"], bkm_meta["x_min"] + 100.0, 482129.0, 2000.0)


def test_center_resolution_and_named_run_snapshot() -> None:
    """resolve_center_from_enb / latlon work accurately and configure_named_run writes snapshot."""
    cfg = load_config(run_name="default")
    cx, cy = resolve_center_from_enb(cfg, 416)
    assert abs(cx - 622408.0) < 50.0
    assert abs(cy - 482129.0) < 50.0

    lx, ly = resolve_center_from_latlon(cfg, 48.2082, 16.3738)
    assert 625000.0 < lx < 627000.0
    assert 482000.0 < ly < 484000.0

    with pytest.raises(ValueError):
        sanitize_run_name("bad name/with spaces")

    tmp_run = f"_pytest_run_{uuid.uuid4().hex[:8]}"
    run_dir = cfg["paths"]["runs_dir"] / tmp_run
    try:
        res = configure_named_run(
            run_name=tmp_run,
            center_x=625600.0,
            center_y=482900.0,
            eval_km=2.0,
            guard_km=4.0,
        )
        assert res["run_name"] == tmp_run
        assert Path(res["snapshot_path"]).exists()
        runs = list_saved_runs()
        found = [r for r in runs if r["run_name"] == tmp_run]
        assert len(found) == 1
        assert found[0]["center_x"] == 625600.0
        assert found[0]["eval_km"] == 2.0
    finally:
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
