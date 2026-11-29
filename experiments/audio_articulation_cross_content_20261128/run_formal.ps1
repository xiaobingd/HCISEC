$ErrorActionPreference = 'Stop'
$TaskPython = if ($env:ARTICULATION_PYTHON) { $env:ARTICULATION_PYTHON } else { 'python' }
function Invoke-CheckedPython {
    param([string[]]$TaskArguments)
    & $TaskPython @TaskArguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed: $TaskArguments" }
}
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/test_model.py')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/test_formal.py')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/formal_train.py', '--threads', '4')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/formal_evaluate.py', '--phase', 'calibrate')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/formal_evaluate.py', '--phase', 'query')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/formal_verify.py')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/formal_teacher_diagnostic.py')
Invoke-CheckedPython -TaskArguments @('experiments/audio_articulation_cross_content_20261128/formal_report.py')
