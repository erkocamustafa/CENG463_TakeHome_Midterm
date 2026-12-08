# Runs every step in order from the repository root. Pass -Force to re-run the final test evaluations (logged).
param([switch]$Force)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = ".venv\Scripts\python.exe"
$finalArguments = @()
if ($Force) { $finalArguments = @("--force") }
$steps = @(
    @("src\download_data.py", "--skip-existing"),
    @("src\env_info.py"),
    @("-m", "pytest", "tests", "-q"),
    @("src\q1_data_leakage.py"),
    @("src\q2_classifiers.py"),
    (@("src\q3_regression.py") + $finalArguments),
    @("src\q4_trees_ensembles.py"),
    (@("src\q5_selection.py") + $finalArguments)
)
foreach ($step in $steps) {
    & $python @step
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $($step -join ' ')" }
}
