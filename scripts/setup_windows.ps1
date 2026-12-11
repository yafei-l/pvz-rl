[CmdletBinding()]
param(
    [string]$GameResources,
    [string]$Msys2Root = $env:PVZ_MSYS2_ROOT,
    [switch]$SourcesOnly,
    [switch]$VideoOnly,
    [switch]$SkipPythonInstall,
    [ValidateRange(1, 16)][int]$Jobs = 6
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
function Get-PinnedArchive([string]$Url, [string]$RelativePath, [string]$Sha256) {
    $file = Join-Path $root $RelativePath
    if (Test-Path -LiteralPath $file -PathType Leaf) {
        if ((Get-FileHash -LiteralPath $file).Hash -ne $Sha256) { throw "源码归档校验失败 $file" }
        return
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $file) -Force | Out-Null
    $temporary = "$file.$([guid]::NewGuid().ToString('N')).part"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $temporary
        if ((Get-FileHash -LiteralPath $temporary).Hash -ne $Sha256) { throw "下载文件校验失败 $Url" }
        Move-Item -LiteralPath $temporary -Destination $file
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
}
if (-not $VideoOnly) {
    Get-PinnedArchive 'https://codeload.github.com/wszqkzqk/PvZ-Portable/tar.gz/refs/tags/0.3.0' 'third_party/PvZ-Portable-0.3.0.tar.gz' '2b758cc17c13c21414bbf23c5ced8deabc1ca03c81a4cde87c4ac0a9d79c680c'
}
Get-PinnedArchive 'https://codeload.github.com/Megvii-BaseDetection/YOLOX/tar.gz/refs/tags/0.3.0' 'build/v17/upstream/yolox-0.3.0.tar.gz' '972ddb9cb13d508fac3738e814449327cec29bc55fbd8a125c67d9080edfc02d'
if ($SourcesOnly) { return }

if (-not $VideoOnly) {
    if (-not $GameResources) { $GameResources = $env:PVZ_GAME_RESOURCES }
    if (-not $GameResources -or -not (Test-Path -LiteralPath (Join-Path $GameResources 'main.pak') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $GameResources 'properties') -PathType Container)) {
        throw '请用 -GameResources 指向含 main.pak 和 properties 的正版 Steam GOTY 目录。'
    }
    if (-not $Msys2Root -or -not (Test-Path -LiteralPath (Join-Path $Msys2Root 'ucrt64/bin/g++.exe'))) {
        throw '请先安装运行手册中的 MSYS2 UCRT64 依赖，并传入 -Msys2Root。'
    }
}
$python = $env:PVZ_PYTHON
if (-not $python) {
    $venv = Join-Path $root '.venv'
    $python = Join-Path $venv 'Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        & py -3.12 -m venv $venv
        if ($LASTEXITCODE) { throw '创建 Python 3.12 环境失败。' }
    }
}
if (-not $SkipPythonInstall) {
    & $python -m pip install torch torchvision --index-url 'https://download.pytorch.org/whl/cpu'
    if ($LASTEXITCODE) { throw '安装 CPU PyTorch 失败。' }
    & $python -m pip install -r (Join-Path $root 'requirements.txt')
    if ($LASTEXITCODE) { throw '安装 Python 依赖失败。' }
}
if ($VideoOnly) { return }

foreach ($variant in @('V10Workbench', 'V11Diagnostics', 'NativeData')) {
    $options = @{ Msys2Root = $Msys2Root; Python = $python; Jobs = $Jobs; $variant = $true }
    & (Join-Path $root 'portable/build.ps1') @options
}
# Preserve the same runtime for subsequent launcher invocations in a new shell.
$runtime = (Join-Path (Resolve-Path -LiteralPath $Msys2Root).Path 'ucrt64/bin')
@{ steam_game_dir = (Resolve-Path -LiteralPath $GameResources).Path } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'configs/steam.local.json') -Encoding utf8
@{ runtime = $runtime } | ConvertTo-Json |
    Set-Content -LiteralPath (Join-Path $root 'configs/windows.local.json') -Encoding utf8
