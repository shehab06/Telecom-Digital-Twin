# Launch the Linux pipeline on Google Colab through Ubuntu WSL.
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
    [switch]$Joint,
    [switch]$Materials,
    [switch]$Resume,
    [ValidateRange(1, 2147483647)][int]$Workers,
    [ValidateRange(1, 2147483647)][int]$MaterialRegions,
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
    [ValidateSet("T4","L4","A100","H100","G4")][string]$Gpu = "T4",
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')][string]$Session = "telecom-twin",
    [switch]$Stop,
    [switch]$Status,
    [switch]$KeepSession
)

$ErrorActionPreference = "Stop"
$pipeline = @()
if ($Resume -and (!$RunName -or $All -or !($Joint -or $Materials))) {
    throw 'Resume with -RunName NAME -Joint -Resume or -RunName NAME -Materials -Resume.'
}
if ($MaterialRegions -and !($All -or $Joint -or $Materials)) { throw 'Use -MaterialRegions with -All, -Joint or -Materials.' }
foreach ($name in "Setup","Prepare","BuildScene","Simulate","Validate","Calibrate","Test","All","Joint","Materials","Resume","ListRuns","Gui") {
    if ($PSBoundParameters[$name]) { $pipeline += "-$name" }
}
if ($Stop -or $Status) {
    if (($Stop -and $Status) -or $pipeline.Count) { throw "Use -Stop or -Status separately." }
    $pipeline += $(if ($Stop) { "stop" } else { "status" })
} elseif (!$pipeline.Count) {
    Write-Host 'Use .\run.ps1 -All to run on Google Colab, -Status to inspect or -Stop to release the GPU.'
    return
}
foreach ($name in "Workers","MaterialRegions","RunName","Config","CenterX","CenterY","CenterLat","CenterLon","CenterEnb","EvalKm","GuardKm","CellSizeM") {
    if (!$PSBoundParameters.ContainsKey($name)) { continue }
    $value = [string]$PSBoundParameters[$name]
    if ($name -eq "Config") {
        $value = $value.Replace('\','/') -replace '^\./',''
        if ($value -notmatch '^config/[\w.-]+\.ya?ml$' -or !(Test-Path -LiteralPath (Join-Path $PSScriptRoot $value))) {
            throw "Use a project YAML file such as -Config config/test1.yaml."
        }
    }
    if ($name -eq "RunName" -and $value -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$') { throw "Invalid run name." }
    $pipeline += @("-$name", $value)
}
Push-Location $PSScriptRoot
try {
    & wsl.exe -d Ubuntu --exec bash ./colab.sh $Session $Gpu ([int]$KeepSession.IsPresent) @pipeline
    if ($LASTEXITCODE -ne 0) { throw "Colab command failed (exit $LASTEXITCODE). No local fallback." }
} finally {
    Pop-Location
}
