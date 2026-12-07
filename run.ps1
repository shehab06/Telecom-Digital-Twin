<#
.SYNOPSIS
    Entry point for the standalone Vienna Operator A Digital Network Twin.

.DESCRIPTION
    Manages the standalone Python 3.11 virtual environment (.venv) and runs
    individual pipeline stages, named experiments, custom Vienna study areas,
    or the interactive 3D & What-If GUI.

.EXAMPLE
    .\run.ps1 -All
    .\run.ps1 -RunName "exp_brick_s03" -Simulate -Validate -Calibrate
    .\run.ps1 -RunName "stephansplatz_3km" -CenterX 625600 -CenterY 482900 -EvalKm 3 -Prepare -BuildScene -Simulate -Validate -Calibrate
    .\run.ps1 -RunName "enb518_focus" -CenterEnb 518 -EvalKm 2 -Prepare -BuildScene -Simulate -Validate
    .\run.ps1 -ListRuns
    .\run.ps1 -RunName "stephansplatz_3km" -Gui
#>
param(
    [switch]$Setup,
    [switch]$Prepare,
    [switch]$BuildScene,
    [switch]$Test,
    [switch]$Simulate,
    [switch]$Validate,
    [switch]$Calibrate,
    [switch]$Gui,
    [switch]$All,
    [switch]$ListRuns,
    [string]$RunName = "",
    [string]$Config = "",
    [Nullable[double]]$CenterX = $null,
    [Nullable[double]]$CenterY = $null,
    [Nullable[double]]$CenterLat = $null,
    [Nullable[double]]$CenterLon = $null,
    [Nullable[int]]$CenterEnb = $null,
    [Nullable[double]]$EvalKm = $null,
    [Nullable[double]]$GuardKm = $null,
    [Nullable[double]]$CellSizeM = $null,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$Src = Join-Path $Root "src"
$Tests = Join-Path $Root "tests"

function Write-Step($msg) {
    Write-Host "`n==> $msg" -ForegroundColor Cyan
}

function Initialize-Venv {
    if (Test-Path $VenvPy) {
        return
    }
    Write-Step "Creating standalone Python 3.11 virtual environment in .venv"
    $fallbackPy311 = "C:\Users\sheha\AppData\Local\Programs\Python\Python311\python.exe"

    if ($Python) {
        & $Python -m venv $Venv
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -m venv $Venv
    } elseif (Test-Path $fallbackPy311) {
        & $fallbackPy311 -m venv $Venv
    } else {
        & python -m venv $Venv
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create virtual environment in $Venv."
    }

    & $VenvPy -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to upgrade pip."
    }

    & $VenvPy -m pip install -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install requirements.txt."
    }
}

function Invoke-PyStep($title, $scriptName) {
    $scriptPath = Join-Path $Src $scriptName
    if (-not (Test-Path $scriptPath)) {
        Write-Host "`n[Skip] $scriptName is not implemented yet ($title)." -ForegroundColor Yellow
        return
    }

    Write-Step $title
    $t0 = Get-Date
    & $VenvPy $scriptPath
    if ($LASTEXITCODE -ne 0) {
        # Dr.Jit/OptiX can occasionally crash on first kernel compilation; retry once with cached kernels.
        Write-Host "    $scriptName failed (exit code $LASTEXITCODE) - retrying once..." -ForegroundColor Yellow
        & $VenvPy $scriptPath
        if ($LASTEXITCODE -ne 0) {
            throw "$scriptName failed (exit code $LASTEXITCODE)."
        }
    }
    Write-Host ("    finished in {0:N1} s" -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor DarkGray
}

Initialize-Venv

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:VDT_RUN_NAME = ""
$env:VDT_CONFIG = ""

try {
    if ($ListRuns) {
        & $VenvPy (Join-Path $Src "run_setup.py") --list-runs
        if ($LASTEXITCODE -ne 0) { throw "run_setup.py --list-runs failed." }
        return
    }

    $runPrepare    = $Prepare -or $All
    $runBuildScene = $BuildScene -or $All
    $runTest       = $Test -or $All
    $runSimulate   = $Simulate -or $All
    $runValidate   = $Validate -or $All
    $runCalibrate  = $Calibrate -or $All

    $hasAreaFlags = ($null -ne $CenterX) -or ($null -ne $CenterY) -or ($null -ne $CenterLat) -or ($null -ne $CenterLon) -or ($null -ne $CenterEnb) -or ($null -ne $EvalKm) -or ($null -ne $GuardKm) -or ($null -ne $CellSizeM)
    $hasConfigOrRun = ($RunName -ne "") -or ($Config -ne "") -or $hasAreaFlags

    if ($hasConfigOrRun) {
        $setupArgs = @((Join-Path $Src "run_setup.py"))
        if ($RunName -ne "") { $setupArgs += @("--run-name", $RunName) }
        if ($Config -ne "") { $setupArgs += @("--config", $Config) }
        if ($null -ne $CenterX) { $setupArgs += @("--center-x", "$CenterX") }
        if ($null -ne $CenterY) { $setupArgs += @("--center-y", "$CenterY") }
        if ($null -ne $CenterLat) { $setupArgs += @("--center-lat", "$CenterLat") }
        if ($null -ne $CenterLon) { $setupArgs += @("--center-lon", "$CenterLon") }
        if ($null -ne $CenterEnb) { $setupArgs += @("--center-enb", "$CenterEnb") }
        if ($null -ne $EvalKm) { $setupArgs += @("--eval-km", "$EvalKm") }
        if ($null -ne $GuardKm) { $setupArgs += @("--guard-km", "$GuardKm") }
        if ($null -ne $CellSizeM) { $setupArgs += @("--cell-size-m", "$CellSizeM") }
        $isGuiOnly = $Gui -and -not ($runPrepare -or $runBuildScene -or $runTest -or $runSimulate -or $runValidate -or $runCalibrate)
        if ($isGuiOnly) { $setupArgs += "--gui-only" }

        Write-Step "Configuring Run & Study Area"
        $setupOut = & $VenvPy @setupArgs
        if ($LASTEXITCODE -ne 0) {
            throw "run_setup.py failed (exit code $LASTEXITCODE)."
        }
        foreach ($line in $setupOut) {
            if ($line -match "^RUN_NAME=(.*)$") {
                $env:VDT_RUN_NAME = $Matches[1].Trim()
            } elseif ($line -match "^SNAPSHOT_PATH=(.*)$") {
                $env:VDT_CONFIG = $Matches[1].Trim()
            } else {
                Write-Host "  $line"
            }
        }
        if ($env:VDT_RUN_NAME) {
            Write-Host ("  Active Run: {0} -> outputs/runs/{0}/" -f $env:VDT_RUN_NAME) -ForegroundColor Green
        }
    }

    if ($Setup) {
        Write-Step "Environment ready ($VenvPy)"
        & $VenvPy --version
    }

    if ($runPrepare)    { Invoke-PyStep "Preparing Operator A data (prepare_data.py)" "prepare_data.py" }
    if ($runBuildScene) { Invoke-PyStep "Building 3D terrain & building scene (build_scene.py)" "build_scene.py" }
    if ($runSimulate)   { Invoke-PyStep "Running multi-band baseline simulation (simulator.py)" "simulator.py" }
    if ($runValidate)   { Invoke-PyStep "Validating baseline against measurements (validate.py)" "validate.py" }
    if ($runCalibrate)  { Invoke-PyStep "Running bounded calibration (calibrate.py)" "calibrate.py" }

    if ($runTest) {
        if (Test-Path $Tests) {
            $testFiles = Get-ChildItem -Path $Tests -Filter "test_*.py" -ErrorAction SilentlyContinue
            if ($testFiles) {
                Write-Step "Running physics & geometry tests (pytest)"
                $prevRun = $env:VDT_RUN_NAME
                $prevCfg = $env:VDT_CONFIG
                try {
                    $env:VDT_RUN_NAME = ""
                    $env:VDT_CONFIG = ""
                    & $VenvPy -m pytest $Tests -v
                    if ($LASTEXITCODE -ne 0) { throw "Tests failed." }
                }
                finally {
                    $env:VDT_RUN_NAME = $prevRun
                    $env:VDT_CONFIG = $prevCfg
                }
            } else {
                Write-Host "`n[Skip] No test_*.py files found yet in $Tests." -ForegroundColor Yellow
            }
        }
    }

    if ($Gui) {
        $appPath = Join-Path $Src "app.py"
        if (-not (Test-Path $appPath)) {
            Write-Host "`n[Skip] app.py is not implemented yet (Interactive GUI)." -ForegroundColor Yellow
        } else {
            Write-Step "Starting Interactive 3D & What-If GUI"
            $guiArgs = @($appPath)
            if ($env:VDT_RUN_NAME) { $guiArgs += @("--run-name", $env:VDT_RUN_NAME) }
            if ($env:VDT_CONFIG) { $guiArgs += @("--config", $env:VDT_CONFIG) }
            & $VenvPy @guiArgs
            if ($LASTEXITCODE -ne 0) { throw "GUI server exited with code $LASTEXITCODE." }
        }
    }

    if (-not ($Setup -or $runPrepare -or $runBuildScene -or $runTest -or $runSimulate -or $runValidate -or $runCalibrate -or $Gui)) {
        Write-Host "No action switch provided. Use -Setup, -All, -Prepare, -BuildScene, -Test, -Simulate, -Validate, -Calibrate, -ListRuns, or -Gui." -ForegroundColor Yellow
    }
}
finally {
    $env:VDT_RUN_NAME = ""
    $env:VDT_CONFIG = ""
}
