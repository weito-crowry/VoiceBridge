$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Requirements = Join-Path $Root 'requirements.txt'
$VadDirectory = Join-Path $Root 'models'
$VadModel = Join-Path $VadDirectory 'silero_vad.onnx'
$VadUrl = 'https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.3/src/silero_vad/data/silero_vad.onnx'
$ExpectedSha256 = '1A153A22F4509E292A94E67D6F9B85E8DEB25B4988682B7E174C65279D8788E3'

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $PyLauncher) {
        throw 'Python Launcher が見つかりません。Python 3.14 をインストールしてください。'
    }
    & py -3.14 -m venv (Join-Path $Root '.venv')
    if ($LASTEXITCODE -ne 0) { throw "Python 3.14 venv の作成に失敗しました (exit $LASTEXITCODE)" }
}

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip の更新に失敗しました (exit $LASTEXITCODE)" }
& $Python -m pip install -r $Requirements
if ($LASTEXITCODE -ne 0) { throw "依存関係のインストールに失敗しました (exit $LASTEXITCODE)" }

New-Item -ItemType Directory -Path $VadDirectory -Force | Out-Null
if (-not (Test-Path -LiteralPath $VadModel -PathType Leaf)) {
    Invoke-WebRequest -Uri $VadUrl -OutFile $VadModel
}
$ActualSha256 = (Get-FileHash -LiteralPath $VadModel -Algorithm SHA256).Hash
if ($ActualSha256 -ne $ExpectedSha256) {
    throw "Silero VAD ONNX の SHA-256 が一致しません: $ActualSha256"
}

Write-Host 'セットアップ完了。Haas-ASR backend と Haas-ja-v1.5-int8 は外部 checkout に配置してください。'
Write-Host 'Start-VoiceBridge.ps1 から起動できます。'
