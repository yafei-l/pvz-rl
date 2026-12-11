$python = $env:PVZ_PYTHON
if (-not $python) {
    $python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        throw '请先用 Python 3.12 创建 .venv 并安装 requirements.txt，或设置 PVZ_PYTHON。'
    }
}

$windowsLocal = Join-Path $PSScriptRoot '../configs/windows.local.json'
if (-not $env:PVZ_RUNTIME -and -not $env:PVZ_MSYS2_ROOT -and (Test-Path -LiteralPath $windowsLocal)) {
    $env:PVZ_RUNTIME = (Get-Content -LiteralPath $windowsLocal -Raw | ConvertFrom-Json).runtime
}
