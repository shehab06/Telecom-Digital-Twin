"""End-to-end API tests for the FastAPI 3D & What-If GUI server."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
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
    clean_env = os.environ.copy()
    clean_env["VDT_RUN_NAME"] = ""
    clean_env["VDT_CONFIG"] = ""
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "src" / "app.py"), "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            logs = proc.stdout.read() if proc.stdout else ""
            pytest.fail(f"GUI server exited prematurely (code {proc.returncode}):\n{logs}")
        try:
            with urllib.request.urlopen(f"{base_url}/api/state", timeout=2.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        _terminate_process_tree(proc)
        logs = proc.stdout.read() if proc.stdout else ""
        pytest.fail(f"FastAPI test server failed to become ready in time:\n{logs}")

    yield base_url

    _terminate_process_tree(proc)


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
        html = resp.read().decode("utf-8")
        assert "Vienna Operator A" in html

    st = _get_json(f"{gui_base_url}/api/state")
    assert st["run_name"] == "default"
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
    assert runs_payload["current_run"] == "default"
    assert any(r["run_name"] == "default" for r in runs_payload["runs"])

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

    # 2. Selective GPU re-trace #1 (+2 deg tilt on first sector of eNB 416)
    c416 = next(c for c in res1["cells"] if c["enb_id"] == 416)
    res2 = _post_json(
        f"{gui_base_url}/api/whatif",
        {
            "name": "test_selective_416",
            "enforce_mentor_bounds": True,
            "edits": [
                {
                    "scope": "sector",
                    "enb_id": 416,
                    "azimuth_deg": c416["base_azimuth_deg"],
                    "delta_electrical_tilt_deg": 2.0,
                }
            ],
        },
    )
    assert res2["execution"]["mode"] == "selective_gpu_retrace"
    assert 1 <= res2["execution"]["retrace_cells_count"] <= 4
    assert len(res2["neighbor_impact"]) >= 5

    # 3. Selective GPU re-trace #2 (consecutive GPU request)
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

    # 5. Malformed sector edit missing azimuth_deg returns 400 cleanly; disabling full EARFCN returns valid JSON
    bad_req = urllib.request.Request(
        f"{gui_base_url}/api/whatif",
        data=json.dumps({"name": "bad_sector", "edits": [{"scope": "sector", "enb_id": 416, "delta_rs_power_dbm": 1.0}]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(bad_req, timeout=10.0)
    assert exc_info.value.code == 400
    err_body = json.loads(exc_info.value.read().decode("utf-8"))
    assert "azimuth_deg" in err_body["detail"]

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
