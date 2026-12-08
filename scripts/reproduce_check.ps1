# Reproducibility check: reruns the whole pipeline into results_reproduction\ without touching the test sets,
# then compares every table with results\. Interrupted runs resume from checkpoints; -Restart starts from scratch.
param([switch]$Restart)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = ".venv\Scripts\python.exe"
$env:CENG463_RESULTS = Join-Path $root "results_reproduction"
$env:PYTHONIOENCODING = "utf-8"
$fresh = @()
if ($Restart) {
    if (Test-Path $env:CENG463_RESULTS) { Remove-Item -Recurse -Force $env:CENG463_RESULTS }
    $fresh = @("--fresh")
}
$steps = @(
    @("src\env_info.py"),
    (@("src\q1_data_leakage.py") + $fresh),
    (@("src\q2_classifiers.py") + $fresh),
    (@("src\q3_regression.py", "--skip-final") + $fresh),
    (@("src\q4_trees_ensembles.py") + $fresh),
    (@("src\q5_selection.py", "--skip-final") + $fresh)
)
foreach ($step in $steps) {
    & $python @step
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $($step -join ' ')" }
}
Remove-Item Env:\CENG463_RESULTS
& $python src\compare_runs.py results results_reproduction | Tee-Object -FilePath results_reproduction\comparison.txt
