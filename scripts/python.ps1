$python = $env:PVZ_PYTHON
if (-not $python) {
    $python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        throw '请先用 Python 3.12 创建 .venv 并安装 requirements.txt，或设置 PVZ_PYTHON。'
    }
}
