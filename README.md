# Vienna Operator A Digital Network Twin

Standalone ray-tracing digital network twin of a **2 km × 2 km** urban window centered on **Wien Westbahnhof (`eNB 416`)** with a **4 km × 4 km** guard-band simulation domain, built on **NVIDIA Sionna RT 2.2.0** and validated against real LTE scanner and phone drive-test logs.

[Experiment results](results/SUMMARY.md) · [Run an experiment](docs/implementation/PHASE_2.md) · [Browse reports without a GPU](results/SUMMARY.md#open-the-viewer)

## Key Engineering Features
- **True 3D Terrain + Cleaned Buildings:** Triangulated `GLM` terrain relief (`9.1–100.2 m`, `EPSG:31287`) with within-contour 90th-percentile `BKM` building extrusions (`2,244` footprints) and `0` trapped transmitters.
- **Terrain-Following Measurement Surface:** `200 × 200` (`10 m` resolution) `MeshRadioMap` positioned strictly `1.5 m` above local street terrain.
- **Verified Antenna & Link Budget:** Corrected downtilt sign (`+pitch` downward), `4×1` `tr38901` sector arrays (`14.02 dBi` boresight gain verified against analytical FSPL), and conducted RS power (`15.2–15.7 dBm`) with no ad-hoc calibration offset.
- **All 4 Operator A EARFCNs Preserved:** `6250` (`801.0 MHz`), `1700` (`1855.0 MHz`), `1871` (`1872.1 MHz`), and `2850` (`2630.0 MHz`) simulated independently with per-EARFCN co-channel SINR.
- **Two-Tier Validation & Mentor-Bounded Calibration:** Per-`cell_id` + best-server evaluation against outdoor scanner/phone logs, plus spatially held-out calibration strictly bounded to `±2.0 m` height, `±25.0°` azimuth, `±2.0 dBm` RS power, and `±2.0°` electrical tilt.
- **Interactive 3D WebGL & Dynamic What-If GUI:** FastAPI + Three.js application with instant power/outage recomputation (`< 1 s`) and selective single-sector GPU re-tracing (`~1–3 s`), neighbor-cell impact tracking, and full scenario export.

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
└── run.ps1                     # PowerShell launcher for Google Colab
```

## Colab over SSH or Linux

From the repository root on a CUDA machine, start a fresh named run.

```bash
bash setup.sh
bash run.sh --run-name vienna_mat --materials --workers 4
```

`--materials` prepares data, builds the scene, calibrates transmitters on the fit split and freezes their geometry and power. It then traces a matching concrete reference before launching BO, Adam, PSO, categorical BO and PSO–Adam. L-BFGS-B remains available through the separate Python CLI. Each fitted state gets full-network traces on all four carriers with seeds 42 and 43 by default.

Every indexed building belongs to one of six spatial regions by default. Continuous methods fit permittivity, conductivity and scattering per region. Categorical BO searches nine material types. For a single shared building material, use a fresh name and add `--material-regions 1`. Ground stays fixed.

`--workers` caps concurrent Python subprocesses and defaults to 1. Simulation and calibration distribute transmitter batches within each carrier. Material fitting runs up to five independent methods at once. Production traces use the same batch scheduler after fitting finishes. Each process needs its own GPU memory. Start lower if memory is tight. A failed concurrent launch is retried alone and reduces the limit for the remaining jobs in that group.

```bash
# Include the raw simulation, validation and tests in a fresh material run
bash run.sh --run-name vienna_full --all --materials --workers 4

# Continue the first run after interruption, using fewer workers
bash run.sh --run-name vienna_mat --materials --resume --workers 2

# Open the GUI for the first run
bash run.sh --run-name vienna_mat --gui
```

Plain `--all --workers 4` keeps the original pipeline through calibration. Existing environments created before the materials dependency was added can run `.venv/bin/python -m pip install -r materials/requirements.txt`.

### Reading the material results

Under `outputs/runs/vienna_mat/`, use the following files.

- `paired_study/comparison.csv` shows before and after MAE and RMSE by seed and carrier. Filter by `earfcn=All` and `scope=paired` for identical valid scanner rows. Positive gains mean lower error. `all_with_floor` also counts missing predictions at the configured floor.
- `materials/comparison.json` records the selection decision. The existing acceptance rule uses carrier-balanced validation MAE including misses, paired seeds and a coverage check. The calibrated reference wins if no candidate qualifies.
- `materials/<method>/fit.log` records progress. The first production seed supplies the GUI caches in `calibrated/` and `materials/<method>/final/`.

The material workflow uses the 150 m development split and keeps the outer holdout sealed. It follows the archived transmitter protocol with 0 dB feeder loss during calibration and the configured loss (4 dB by default) for both sides of the comparison. Material tuning uses a separate subset drawn only from fit rows. Resume requires the original run folder, including its campaign metadata, data, scene and checkpoints. A report ZIP alone cannot restore a run.

## Google Colab from PowerShell

Run the pipeline from Windows without opening a notebook. PowerShell uses Ubuntu WSL for [Google's Colab CLI](https://github.com/googlecolab/google-colab-cli) and file transfer. Only the Colab VM runs the project, including setup, simulation, calibration and pytest. There is no local fallback.

1. Install Ubuntu WSL if needed (`wsl --install -d Ubuntu`), open Ubuntu once to finish setup, then install prerequisites there: `sudo apt update && sudo apt install -y python3-pip openssh-client`.
2. Place the five inputs below in this checkout. From PowerShell in the project directory, run:

```powershell
.\run.ps1 -All
```

On first use, the launcher installs the CLI under your WSL home directory. Follow Google's terminal sign-in prompt and approve the Drive mount when requested. A T4 is requested by default; availability and charges depend on your Colab account. Use `-Gpu L4` or another supported GPU when starting a new session.

The first run caches the five inputs as compressed files under **My Drive → Telecom-Digital-Twin → dataset**. Keep the originals in your checkout. A new VM restores matching files from Drive, verifies their SHA-256 checksums and decompresses them on the VM. An existing VM can populate Drive from its own matching files. Only missing, changed or corrupt inputs are uploaded from your PC. Changing the workbook does not resend the city rasters. Old versions remain in Drive until you remove them. Code and configs sync separately. Re-run `-All` after changing inputs.

The runner downloads a dated report ZIP to `outputs/colab/` after successful simulation, validation or calibration. Grids, scenes and ray caches stay on the VM and disappear when it stops. A new `-All` session stops automatically on exit unless you specify `-KeepSession`. **Existing and step-by-step sessions stay active and can consume credits until stopped.**

Enter Google's one-time code only in the requesting terminal. The WSL launcher uses Windows DPAPI to encrypt the saved Colab login for your Windows user under `~/.local/share/telecom-colab/keyring/` in Ubuntu. An explicit `PYTHON_KEYRING_BACKEND` overrides this default.

### Reuse a GPU for individual stages or the GUI

```powershell
.\run.ps1 -All -KeepSession
.\run.ps1 -Status
.\run.ps1 -Test        # Reuses the VM's default baseline and calibrated outputs
.\run.ps1 -Gui         # Private SSH forwarding to http://localhost:8000; Ctrl+C to exit
.\run.ps1 -ListRuns
.\run.ps1 -Stop        # Release the VM and discard its temporary files
```

Use `-Session name` consistently to target a separate runtime (default: `telecom-twin`). To run in stages, use `-Setup`, `-Prepare`, `-BuildScene`, `-Simulate`, `-Validate`, `-Calibrate`, then `-Test`. The GUI and What-If tests require default simulation results.

### Raw Data Setup (After Cloning)
Binary dataset files are excluded from Git (exceeding GitHub's 100 MB file limit). Place these 5 files under `data/raw/` before running `.\run.ps1 -Setup -All`:
- `data/raw/cell_info/cell_info_final_lte V2.xlsx`
- `data/raw/scanner/scanner_data_lte.parquet`
- `data/raw/phone/phone_data_lte.parquet`
- `data/raw/city_model/bkm_complete_31287.tif`
- `data/raw/city_model/glm_complete_31287.tif`

### Named Runs & Dynamic Vienna Area Selection
On the active Colab VM, each new `-RunName` creates an isolated folder under `outputs/runs/<name>/` with a frozen `config_snapshot.yaml`:
```powershell
# Save an experiment after editing config/default.yaml (or pass -Config config/test1.yaml)
.\run.ps1 -RunName "exp_brick_s03" -Prepare -BuildScene -Simulate -Validate -Calibrate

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
