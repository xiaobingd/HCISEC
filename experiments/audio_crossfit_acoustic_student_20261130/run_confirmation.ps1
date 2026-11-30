$ErrorActionPreference='Stop'
$TaskPython='C:/Users/windows/AppData/Local/Programs/Python/Python310/python.exe'
foreach ($TaskSeed in @(43,44)) {
    & $TaskPython -u experiments/audio_crossfit_acoustic_student_20261130/prepare.py --seed $TaskSeed
    if ($LASTEXITCODE -ne 0) { throw 'Preparation failed' }
    & $TaskPython -u experiments/audio_crossfit_acoustic_student_20261130/train_development.py --seed $TaskSeed --arms B0 B1 B2 B3 B4
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
    & $TaskPython -u experiments/audio_crossfit_acoustic_student_20261130/evaluate_development.py --seed $TaskSeed
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
}
