param([int]$Seed=42)
$env:ACOUSTIC_REVISIT_SEED="$Seed"
$python='C:/Users/windows/AppData/Local/Programs/Python/Python310/python.exe'
$base=Join-Path $PSScriptRoot '.'
foreach ($step in 'initialize.py','train_predictors.py','evaluate_predictability.py','evaluate_predicted_fusion.py','verify_replay.py') {
 & $python (Join-Path $base $step)
 if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
