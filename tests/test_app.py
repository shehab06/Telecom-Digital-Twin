"""End-to-end API tests for the FastAPI 3D & What-If GUI server."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate the spawned server and any Windows venv stub descendants."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


@pytest.fixture(scope="module")
def gui_base_url() -> str:
    """Launch the FastAPI server in an isolated subprocess to avoid cross-thread CUDA context conflicts."""
    port = _find_free_port()
    log_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "src" / "app.py"), "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _read_logs() -> str:
        log_file.flush()
        log_file.seek(0)
        return log_file.read()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            logs = _read_logs()
            log_file.close()
            pytest.fail(f"GUI server exited prematurely (code {proc.returncode}):\n{logs}")
        try:
            with urllib.request.urlopen(f"{base_url}/api/state", timeout=2.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        _terminate_process_tree(proc)
        logs = _read_logs()
        log_file.close()
        pytest.fail(f"FastAPI test server failed to become ready in time:\n{logs}")

    yield base_url

    _terminate_process_tree(proc)
    log_file.close()


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_index_and_state(gui_base_url: str) -> None:
    """GET / serves HTML and GET /api/state returns cells, towers, EARFCNs, and bounds."""
    with urllib.request.urlopen(f"{gui_base_url}/", timeout=5.0) as resp:
        assert resp.status == 200
        assert resp.headers.get("Cache-Control") == "no-store"
        html = resp.read().decode("utf-8")
        assert "Vienna Operator A" in html
        assert "color-popover" in html
        assert "wrap-sl-power" in html
        assert "wrap-sl-az" in html
        assert "btn-results-dashboard" in html
        assert "results-modal" in html

    st = _get_json(f"{gui_base_url}/api/state")
    assert st["run_name"] == ACTIVE_RUN
    if "materials_joint" in st["available_sources"]:
        report = _get_json(f"{gui_base_url}/api/materials/comparison")
        expected = "materials_joint" if report["winner_method"] == "joint" else "calibrated"
        assert st["base_source"] == expected
        assert st["validation_summary"]["joint_paired"]
    assert len(st["available_runs"]) >= 1
    assert len(st["cells"]) == 237
    assert len(st["towers"]) == 24
    assert [e["earfcn"] for e in st["earfcns"]] == [1700, 1871, 2850, 6250]
    assert st["calibration_bounds"] == {
        "height_m": 2.0,
        "azimuth_deg": 25.0,
        "rs_power_dbm": 2.0,
        "electrical_tilt_deg": 2.0,
    }

    runs_payload = _get_json(f"{gui_base_url}/api/runs")
    assert runs_payload["current_run"] == ACTIVE_RUN
    assert any(r["run_name"] == ACTIVE_RUN for r in runs_payload["runs"])

    overview = _get_json(f"{gui_base_url}/api/vienna_overview")
    assert len(overview["towers"]) == 63
    assert overview["scanner_grid"]["total_rows"] > 300_000
    assert len(overview["presets"]) >= 4


def test_geometry_and_heatmap(gui_base_url: str) -> None:
    """GET /api/geometry returns 101x101 terrain + buildings; /api/heatmap returns valid PNG."""
    geom = _get_json(f"{gui_base_url}/api/geometry")
    assert geom["terrain"]["nx"] == 101
    assert geom["terrain"]["ny"] == 101
    assert geom["buildings"]["vertex_count"] > 1000
    assert geom["buildings"]["face_count"] > 1000

    with urllib.request.urlopen(
        f"{gui_base_url}/api/heatmap?metric=rsrp&view=baseline&earfcn=all", timeout=10.0
    ) as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type") == "image/png"
        png = resp.read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

    with urllib.request.urlopen(
        f"{gui_base_url}/api/heatmap?metric=rsrp&view=measured&earfcn=all", timeout=10.0
    ) as resp:
        assert resp.status == 200
        assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    with urllib.request.urlopen(
        f"{gui_base_url}/api/heatmap?metric=rsrp&view=delta&earfcn=all&source_a=simulated&source_b=measured",
        timeout=10.0,
    ) as resp:
        assert resp.status == 200
        assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    # Custom colormap, custom range, and custom nan_color
    with urllib.request.urlopen(
        f"{gui_base_url}/api/heatmap?metric=rsrp&view=baseline&earfcn=all&cmap=viridis&vmin=-110&vmax=-60&nan_color=%23112233",
        timeout=10.0,
    ) as resp:
        assert resp.status == 200
        assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    # Invalid colormap / scale range rejected with HTTP 400
    for bad_q in [
        "metric=rsrp&view=baseline&earfcn=all&cmap=notacmap",
        "metric=rsrp&view=baseline&earfcn=all&vmin=10&vmax=5",
        "metric=rsrp&view=baseline&earfcn=all&nan_color=badhex",
    ]:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{gui_base_url}/api/heatmap?{bad_q}", timeout=10.0)
        assert exc_info.value.code == 400

    # All ordered delta pairs return valid PNGs + compare metrics (including per-EARFCN)
    for src_a, src_b in [
        ("simulated", "measured"),
        ("measured", "simulated"),
        ("whatif", "simulated"),
        ("whatif", "measured"),
    ]:
        with urllib.request.urlopen(
            f"{gui_base_url}/api/heatmap?metric=rsrp&view=delta&earfcn=6250&source_a={src_a}&source_b={src_b}&cmap=PuOr",
            timeout=10.0,
        ) as resp:
            assert resp.status == 200
            assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"
        cmp_res = _get_json(
            f"{gui_base_url}/api/compare?source_a={src_a}&source_b={src_b}&metric=rsrp&earfcn=6250"
        )
        assert cmp_res["paired_pixels"] > 20

    # Config Studio endpoints & 3-way compare endpoints
    cfgs = _get_json(f"{gui_base_url}/api/configs")
    assert "default.yaml" in cfgs["config_files"]
    one_cfg = _get_json(f"{gui_base_url}/api/config?filename=default.yaml")
    assert "domain" in one_cfg["config"]
    assert "center_x" in one_cfg["raw_yaml"]

    cmp_sm = _get_json(f"{gui_base_url}/api/compare?source_a=simulated&source_b=measured&metric=rsrp&earfcn=all")
    assert cmp_sm["paired_pixels"] > 100
    assert cmp_sm["mae_db"] is not None
    cmp_sinr = _get_json(f"{gui_base_url}/api/compare?source_a=simulated&source_b=measured&metric=sinr&earfcn=all")
    assert cmp_sinr["paired_pixels"] > 100

    # Explicit Baseline vs Calibrated comparison & individual heatmap views
    cmp_cb = _get_json(f"{gui_base_url}/api/compare?source_a=calibrated&source_b=baseline&metric=rsrp&earfcn=all")
    assert cmp_cb["paired_pixels"] > 10_000
    assert cmp_cb["mae_db"] > 0.01
    assert cmp_cb["validation_a"] is not None and cmp_cb["validation_b"] is not None
    assert cmp_cb["validation_a"]["mae_db"] < cmp_cb["validation_b"]["mae_db"]

    for view_name in ("calibrated", "baseline"):
        with urllib.request.urlopen(
            f"{gui_base_url}/api/heatmap?metric=rsrp&view={view_name}&earfcn=all", timeout=10.0
        ) as resp:
            assert resp.status == 200
            assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    with urllib.request.urlopen(
        f"{gui_base_url}/api/heatmap?metric=rsrp&view=delta&source_a=calibrated&source_b=baseline&earfcn=all",
        timeout=10.0,
    ) as resp:
        assert resp.status == 200
        assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    # Run Results & Validation Dashboard endpoints
    results_payload = _get_json(f"{gui_base_url}/api/results")
    assert results_payload["active_run"] == ACTIVE_RUN
    def_row = next(r for r in results_payload["runs"] if r["run_name"] == ACTIVE_RUN)
    assert def_row["baseline"]["tier1_mae_db"] is not None
    assert def_row["calibrated"]["tier1_mae_db"] is not None
    assert def_row["calibrated"]["sinr_mean_db"] is not None
    sel_run = results_payload["selected_run"]
    assert sel_run["baseline_validation"] is not None
    assert sel_run["calibrated_validation"] is not None
    assert sel_run["calibration_report"] is not None
    assert "validation_dashboard.png" in sel_run["calibrated_plots"]

    with urllib.request.urlopen(
        f"{gui_base_url}/api/results/plot?run_name={ACTIVE_RUN}&source=calibrated&filename=validation_dashboard.png",
        timeout=10.0,
    ) as resp:
        assert resp.status == 200
        assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(
            f"{gui_base_url}/api/results/plot?run_name={ACTIVE_RUN}&source=calibrated&filename=../secret.png",
            timeout=5.0,
        )
    assert exc_info.value.code == 400


def test_whatif_instant_selective_export_and_reset(gui_base_url: str) -> None:
    """Test instant power What-If, consecutive selective GPU re-traces, delta PNG, export, and reset."""
    # 1. Instant power edit (+2 dBm on EARFCN 6250)
    res1 = _post_json(
        f"{gui_base_url}/api/whatif",
        {
            "name": "test_instant_b20",
            "enforce_mentor_bounds": True,
            "edits": [{"scope": "earfcn", "earfcn": 6250, "delta_rs_power_dbm": 2.0}],
        },
    )
    assert res1["execution"]["mode"] == "instant_power_recompute"
    assert res1["execution"]["retrace_cells_count"] == 0
    assert res1["per_earfcn_deltas"]["6250"]["delta"]["rsrp_median_dbm"] == pytest.approx(2.0, abs=0.05)

    with urllib.request.urlopen(
        f"{gui_base_url}/api/heatmap?metric=rsrp&view=delta&earfcn=6250", timeout=10.0
    ) as resp:
        assert resp.status == 200
        assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

    # 2. Selective GPU re-trace #1 (+2 deg tilt on single cell of eNB 416)
    c416 = next(c for c in res1["cells"] if c["enb_id"] == 416)
    res2 = _post_json(
        f"{gui_base_url}/api/whatif",
        {
            "name": "test_selective_cell_416",
            "enforce_mentor_bounds": True,
            "edits": [
                {
                    "scope": "cell",
                    "cell_id": c416["cell_id"],
                    "delta_electrical_tilt_deg": 2.0,
                }
            ],
        },
    )
    assert res2["execution"]["mode"] == "selective_gpu_retrace"
    assert res2["execution"]["retrace_cells_count"] == 1
    assert len(res2["neighbor_impact"]) >= 5

    # Check 3-way compare on What-If vs Measured & What-If vs Simulated
    cmp_wm = _get_json(f"{gui_base_url}/api/compare?source_a=whatif&source_b=measured&metric=rsrp&earfcn=all")
    assert cmp_wm["has_whatif"] is True
    assert cmp_wm["paired_pixels"] > 100
    cmp_ws = _get_json(f"{gui_base_url}/api/compare?source_a=whatif&source_b=simulated&metric=rsrp&earfcn=all")
    assert cmp_ws["has_whatif"] is True
    assert cmp_ws["paired_pixels"] > 100

    # 3. Selective GPU re-trace #2 (azimuth change per sector)
    res3 = _post_json(
        f"{gui_base_url}/api/whatif",
        {
            "name": "test_selective_416_az",
            "enforce_mentor_bounds": True,
            "edits": [
                {
                    "scope": "sector",
                    "enb_id": 416,
                    "azimuth_deg": c416["base_azimuth_deg"],
                    "delta_azimuth_deg": 5.0,
                }
            ],
        },
    )
    assert res3["execution"]["mode"] == "selective_gpu_retrace"
    assert 1 <= res3["execution"]["retrace_cells_count"] <= 4

    # 4. Whole-tower 4-band geometry edit (12 cells across all 4 EARFCNs, batch_size=32)
    res4 = _post_json(
        f"{gui_base_url}/api/whatif",
        {
            "name": "test_enb416_all_bands",
            "enforce_mentor_bounds": True,
            "edits": [
                {
                    "scope": "enb",
                    "enb_id": 416,
                    "delta_electrical_tilt_deg": 2.0,
                }
            ],
        },
    )
    assert res4["execution"]["mode"] == "selective_gpu_retrace"
    assert res4["execution"]["retrace_cells_count"] == 12
    assert sorted(res4["execution"]["retrace_earfcns"]) == [1700, 1871, 2850, 6250]

    # 5. Malformed edits return HTTP 400 cleanly (missing azimuth, tilt on sector, azimuth on cell)
    for bad_payload, expected_msg in [
        ({"name": "bad_sector", "edits": [{"scope": "sector", "enb_id": 416, "delta_rs_power_dbm": 1.0}]}, "azimuth_deg"),
        ({"name": "bad_sector_tilt", "edits": [{"scope": "sector", "enb_id": 416, "azimuth_deg": c416["base_azimuth_deg"], "delta_electrical_tilt_deg": 2.0}]}, "Tilt changes"),
        ({"name": "bad_cell_az", "edits": [{"scope": "cell", "cell_id": c416["cell_id"], "delta_azimuth_deg": 5.0}]}, "Azimuth changes"),
    ]:
        bad_req = urllib.request.Request(
            f"{gui_base_url}/api/whatif",
            data=json.dumps(bad_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=10.0)
        assert exc_info.value.code == 400
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert expected_msg in err_body["detail"]

    res_outage = _post_json(
        f"{gui_base_url}/api/whatif",
        {
            "name": "test_earfcn_outage",
            "edits": [{"scope": "earfcn", "earfcn": 6250, "enabled": False}],
        },
    )
    assert res_outage["per_earfcn_deltas"]["6250"]["whatif"]["outdoor_hit_pct"] == 0.0
    assert res_outage["per_earfcn_deltas"]["6250"]["whatif"]["rsrp_median_dbm"] is None

    # 6. Export into temporary name and clean up immediately
    export_name = "_pytest_temp_gui_export"
    exp = _post_json(f"{gui_base_url}/api/export", {"name": export_name})
    exp_dir = Path(exp["export_dir"])
    try:
        assert exp_dir.exists()
        assert "whatif_metrics.json" in exp["files"]
        assert "whatif_rsrp_comparison.png" in exp["files"]
    finally:
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)

    # 5. Reset to baseline
    rst = _post_json(f"{gui_base_url}/api/reset", {})
    assert rst["execution"] is None
    assert rst["whatif_stats"] is None
