param(
    [string]$Model,
    [string]$RunName,
    [string]$VecNormalize,
    [int]$Episodes = 3,
    [ValidateSet("human", "rgb_array", "none")]
    [string]$RenderMode = "human",
    [string]$Device = "cpu",
    [int]$Seed = 123,
    [Nullable[int]]$MaxSteps = $null,
    [double]$Sleep = 0.0,
    [switch]$Stochastic,
    [switch]$DisableVecNormalize
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $scriptDir ".venv\Scripts\python.exe"
$runnerScript = Join-Path $scriptDir "run_ant_model.py"

if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Python executable not found: $pythonExe"
}

if (-not (Test-Path -LiteralPath $runnerScript)) {
    throw "Runner script not found: $runnerScript"
}

if (-not $Model) {
    if ($RunName) {
        $candidate = Join-Path $scriptDir ("runs\" + $RunName + "\models\ppo_ant_v5_final.zip")
        if (-not (Test-Path -LiteralPath $candidate)) {
            throw "Model file not found for run '$RunName': $candidate"
        }
        $Model = $candidate
    }
    else {
        $latestModel = Get-ChildItem -Path (Join-Path $scriptDir "runs") -Filter "ppo_ant_v5_final.zip" -Recurse |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1

        if (-not $latestModel) {
            throw "No trained model found under '$scriptDir\runs'."
        }

        $Model = $latestModel.FullName
    }
}

$arguments = @(
    $runnerScript
    "--model"
    $Model
    "--episodes"
    $Episodes
    "--render-mode"
    $RenderMode
    "--device"
    $Device
    "--seed"
    $Seed
)

if ($VecNormalize) {
    $arguments += @("--vecnormalize", $VecNormalize)
}

if ($MaxSteps -ne $null) {
    $arguments += @("--max-steps", [string]$MaxSteps)
}

if ($Sleep -gt 0) {
    $arguments += @("--sleep", [string]$Sleep)
}

if ($Stochastic) {
    $arguments += "--stochastic"
}

if ($DisableVecNormalize) {
    $arguments += "--disable-vecnormalize"
}

Write-Host "Running model:" $Model
& $pythonExe @arguments
