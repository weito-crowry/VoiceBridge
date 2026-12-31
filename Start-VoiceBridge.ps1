$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'VoiceBridge の .venv がありません。先に .\Setup-VoiceBridge.ps1 を実行してください。'
}

$SiblingHaas = Join-Path (Split-Path -Parent $Root) 'Haas-ASR'
if (-not $env:HAAS_ASR_BACKEND_PATH -and (Test-Path -LiteralPath (Join-Path $SiblingHaas 'ondevice\onnx\run.py') -PathType Leaf)) {
    $env:HAAS_ASR_BACKEND_PATH = $SiblingHaas
}
if (-not $env:HAAS_ASR_MODEL_DIR -and (Test-Path -LiteralPath (Join-Path $SiblingHaas 'models\Haas-ja-v1.5-int8') -PathType Container)) {
    $env:HAAS_ASR_MODEL_DIR = Join-Path $SiblingHaas 'models\Haas-ja-v1.5-int8'
}
if (-not $env:VOICEBRIDGE_VAD_MODEL) {
    $env:VOICEBRIDGE_VAD_MODEL = Join-Path $Root 'models\silero_vad.onnx'
}

Push-Location $Root
try {
    & $Python -m voicebridge @args
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
