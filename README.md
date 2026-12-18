# Vienna Operator A Digital Network Twin

Standalone ray-tracing digital network twin of a **2 km × 2 km** urban window centered on **Wien Westbahnhof (`eNB 416`)** with a **4 km × 4 km** guard-band simulation domain, built on **NVIDIA Sionna RT 2.2.0** and validated against real LTE scanner and phone drive-test logs.

[Experiment results](results/SUMMARY.md) · [Run an experiment](docs/implementation/PHASE_2.md) · [Browse reports without a GPU](results/SUMMARY.md#open-the-viewer)

## Key Engineering Features
- **True 3D Terrain + Cleaned Buildings:** Triangulated `GLM` terrain relief (`9.1–100.2 m`, `EPSG:31287`) with within-contour 90th-percentile `BKM` building extrusions (`2,244` footprints) and `0` trapped transmitters.
- **Terrain-Following Measurement Surface:** `200 × 200` (`10 m` resolution) `MeshRadioMap` positioned strictly `1.5 m` above local street terrain.
- **Verified Antenna & Link Budget:** Corrected downtilt sign (`+pitch` downward), `4×1` `tr38901` sector arrays (`14.02 dBi` boresight gain verified against analytical FSPL), and conducted RS power (`15.2–15.7 dBm`) with no ad-hoc calibration offset.
- **All 4 Operator A EARFCNs Preserved:** `6250` (`801.0 MHz`), `1700` (`1855.0 MHz`), `1871` (`1872.1 MHz`), and `2850` (`2630.0 MHz`) simulated independently with per-EARFCN co-channel SINR.
- **Two-Tier Validation & Mentor-Bounded Calibration:** Per-`cell_id` + best-server evaluation against outdoor scanner/phone logs, plus spatially held-out calibration strictly bounded to `±2.0 m` height, `±25.0°` azimuth, `±2.0 dBm` RS power, and `±2.0°` electrical tilt.
- **Interactive 3D WebGL & Dynamic What-If GUI:** Local FastAPI + Three.js application with instant power/outage recomputation (`< 1 s`) and selective single-sector GPU re-tracing (`~1–3 s`), neighbor-cell impact tracking, and full scenario export.

## Directory Layout
```text
vienna_digital_twin/
├── config/default.yaml         # Domain, scene, RF, ray-tracing, mentor bounds & GUI config
├── data/
│   ├── raw/                    # Operator A cell_info, scanner, phone & 4km BKM/GLM rasters
│   ├── processed/              # Cleaned cells, towers, scanner/phone logs & outdoor mask
│   └── scene/                  # terrain.ply, buildings.ply, meas_2km.ply, scene.xml
├── src/
│   ├── config.py               # YAML loader & path resolver
│   ├── prepare_data.py         # Operator A data cleaning & outdoor mask
│   ├── build_scene.py          # 3D terrain/building/measurement mesh builder + clearance check
│   ├── rf_model.py             # EARFCN mapping, orientation, ITU <1 GHz callback, link budget
│   ├── simulator.py            # Shared multi-band Sionna RT engine
│   ├── kpi_engine.py           # Per-EARFCN co-channel SINR & composite outdoor KPIs
│   ├── validate.py             # Tier-1 (per-cell_id) & Tier-2 (best-server) validation
│   ├── calibrate.py            # Mentor-bounded spatial train/holdout calibration
│   ├── plots.py                # 2D coverage, SINR, per-EARFCN, difference & dashboard PNGs
│   ├── whatif.py               # Dynamic multi-band What-If engine & exporter
│   └── app.py                  # FastAPI backend for the 3D & What-If GUI
├── web/                        # Static Three.js 3D WebGL + What-If control UI
├── tests/                      # Physics, What-If & GUI API pytest suites
├── results/                    # Curated reports, tables, plots and historical evidence
├── outputs/
│   ├── baseline/               # Raw baseline grids, metrics & plots
│   ├── calibrated/             # Mentor-calibrated grids, offsets, reports & plots
│   └── whatif/                 # Exported What-If scenarios
├── requirements.txt
└── run.ps1                     # Unified PowerShell runner
```

## Google Colab

For a cloned checkout, run these cells from the repository root after setup.

```python
from google.colab import drive
drive.mount('/content/drive')
!bash run.sh --all --save-results
```

The runner saves a dated ZIP after simulation, validation and calibration, before tests. Each snapshot includes available reports, metrics, plots and YAML settings across all local runs. Raw data, ray caches, grids and Parquet files stay local. These snapshots preserve reports only.

Run `!bash run.sh --save-results` to export existing results without repeating the simulation. With `--gui --save-results`, the runner saves on normal exit or a handled interrupt. Save manually before disconnecting because a runtime reset may skip cleanup. The default destination is `My Drive/Telecom-Digital-Twin/results`. Set `VDT_RESULTS_DIR` to choose another directory.

### Alternative packaged notebook

1. Use `outputs/colab/Telecom-Digital-Twin.zip`. If missing, run `python pack_colab.py` locally with the project dependencies and the five uncompressed inputs listed below.
2. In [Google Colab](https://colab.research.google.com/), upload [Telecom-Digital-Twin.ipynb](Telecom-Digital-Twin.ipynb) and save a copy in Drive.
3. Select a GPU under **Runtime → Change runtime type**, choose **Runtime → Run all**, and approve the Drive mount. On first use, select the ZIP when prompted or place it at the top level of My Drive beforehand. Use a trusted ZIP because the project code runs with access to Drive.
4. On later runs, open the saved notebook, choose **Run all**, and approve Drive access if asked. The notebook reads the existing dataset directly and saves a dated report ZIP in `My Drive/Telecom-Digital-Twin/results/`.

Keep `My Drive/Telecom-Digital-Twin/project/data/` in place. Update code in `project/src/` independently of the data. The notebook uses the extracted project even if the original ZIP changes. The included terrain and building crops cover Westbahnhof. Switching areas requires the full city rasters.

## Quick Start (PowerShell)
```powershell
.\run.ps1 -Setup       # Create standalone Python 3.11 .venv & install requirements
.\run.ps1 -Prepare     # Clean Operator A data -> data/processed/
.\run.ps1 -BuildScene  # Build 3D terrain, buildings & meas_2km -> data/scene/
.\run.ps1 -Test        # Run all pytest suites (physics, what-if, GUI API)
.\run.ps1 -Simulate    # Run full 4-EARFCN baseline ray tracing -> outputs/baseline/
.\run.ps1 -Validate    # Compute KPIs, metrics & 2D plots -> outputs/baseline/
.\run.ps1 -Calibrate   # Run mentor-bounded calibration -> outputs/calibrated/
.\run.ps1 -Gui         # Launch interactive 3D & What-If GUI at http://127.0.0.1:8000
.\run.ps1 -ListRuns    # List default and all named experiment runs
```

### Raw Data Setup (After Cloning)
Binary dataset files are excluded from Git (exceeding GitHub's 100 MB file limit). Place these 5 files under `data/raw/` before running `.\run.ps1 -Setup -All`:
- `data/raw/cell_info/cell_info_final_lte.xlsx`
- `data/raw/scanner/scanner_data_lte.parquet`
- `data/raw/phone/phone_data_lte.parquet`
- `data/raw/city_model/bkm_complete_31287.tif`
- `data/raw/city_model/glm_complete_31287.tif`

### Named Runs & Dynamic Vienna Area Selection
Every `-RunName` creates an isolated folder under `outputs/runs/<name>/` with a frozen `config_snapshot.yaml`:
```powershell
# Save an experiment after editing config/default.yaml (or pass -Config path\to\exp.yaml)
.\run.ps1 -RunName "exp_brick_s03" -Simulate -Validate -Calibrate

# Run the entire pipeline on a custom area (by eNB ID, EPSG:31287 X/Y, or Lat/Lon)
.\run.ps1 -RunName "stephansplatz_3km" -CenterX 625600 -CenterY 482900 -EvalKm 3 -Prepare -BuildScene -Simulate -Validate -Calibrate
.\run.ps1 -RunName "enb518_focus" -CenterEnb 518 -EvalKm 2 -Prepare -BuildScene -Simulate -Validate

# Launch GUI on any saved run (you can also switch runs and pick areas directly inside the browser)
.\run.ps1 -RunName "stephansplatz_3km" -Gui
```

## Verified Baseline vs. Mentor-Bounded Calibrated Accuracy
| Metric | Raw Baseline | Calibrated (`±2m, ±25°, ±2°, ±2 dBm`) |
|---|---:|---:|
| Outdoor 2 km Hit-Rate | `86.5%` | `86.6%` |
| Outdoor Median RSRP / Mean SINR | `-70.41 dBm` / `8.63 dB` | `-70.86 dBm` / `8.93 dB` |
| Tier 1 Per-`cell_id` Scanner MAE | `12.15 dB` | `10.84 dB` |
| Tier 1 Per-`cell_id` Bias / Corr `R` | `+3.35 dB` / `0.634` | `+1.86 dB` / `0.667` |
| 30% Unseen Spatial Holdout MAE / `R` | `11.87 dB` / `0.654` | `10.72 dB` / `0.669` |
