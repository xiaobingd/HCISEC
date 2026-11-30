$ErrorActionPreference='Stop'
$TaskPython='C:/Users/windows/AppData/Local/Programs/Python/Python310/python.exe'
& $TaskPython -u experiments/audio_crossfit_acoustic_student_20261130/train_development.py --arms B0 B1 B2 B3 B4
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
& $TaskPython -u experiments/audio_crossfit_acoustic_student_20261130/evaluate_development.py
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
