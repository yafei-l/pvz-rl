[CmdletBinding()]
param(
    [string]$Msys2Root = $env:PVZ_MSYS2_ROOT,
    [string]$Python,
    [switch]$NativeData,
    [ValidateRange(1, 16)][int]$Jobs = 6,
    [switch]$Stock,
    [switch]$ExpertTelemetry,
    [switch]$V8Diagnostics,
    [switch]$V9Diagnostics,
    [switch]$V10Workbench,
    [switch]$V11Diagnostics,
    [switch]$V12Diagnostics,
    [switch]$V13Diagnostics,
    [switch]$V14Diagnostics,
    [switch]$V15Diagnostics,
    [switch]$V17Diagnostics,
    [switch]$V171Diagnostics,
    [ValidatePattern('^pvz-portable-v8(?:-[a-z0-9]+)?\.exe$')][string]$V8OutputName = 'pvz-portable-v8-study.exe'
)

$ErrorActionPreference = 'Stop'
$NativeDataCount = @($Stock, $ExpertTelemetry, $V8Diagnostics, $V9Diagnostics, $V10Workbench, $V11Diagnostics, $V12Diagnostics, $V13Diagnostics, $V14Diagnostics, $V15Diagnostics, $V17Diagnostics, $V171Diagnostics, $NativeData).Where({ $_ }).Count
if ($NativeDataCount -gt 1) { throw 'Choose one build variant' }
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if (-not $Msys2Root) { $Msys2Root = Join-Path $root 'third_party/msys64' }
if (-not $Python) { $Python = Join-Path $root '.venv/Scripts/python.exe' }
$ucrt = [IO.Path]::GetFullPath((Join-Path $Msys2Root 'ucrt64/bin'))
$cmake = Join-Path $ucrt 'cmake.exe'
$compiler = Join-Path $ucrt 'g++.exe'
foreach ($tool in $python, $cmake, $compiler, (Join-Path $ucrt 'ninja.exe')) {
    if (-not (Test-Path -LiteralPath $tool -PathType Leaf)) { throw "Missing build tool: $tool" }
}

$prepare = @((Join-Path $PSScriptRoot 'prepare.py'))
if ($Stock) { $prepare += '--stock' }
if ($V8Diagnostics) { $prepare += '--v8' }
if ($V9Diagnostics -or $V10Workbench) { $prepare += '--v9' }
if ($V11Diagnostics) { $prepare += '--v11' }
if ($V12Diagnostics) { $prepare += '--v12' }
if ($V13Diagnostics) { $prepare += '--v13' }
if ($V14Diagnostics) { $prepare += '--v14' }
if ($V15Diagnostics) { $prepare += '--v15' }
if ($V17Diagnostics) { $prepare += '--v17' }
if ($V171Diagnostics) { $prepare += '--v17-1' }
if ($NativeData) { $prepare += '--v17-5' }
$source = & $python @prepare
if ($LASTEXITCODE -ne 0) { throw 'Source preparation failed' }

$priorPath = $env:Path
try {
    $env:Path = "$ucrt;$priorPath"
    $build = Join-Path $root 'build/portable-native'
    if ($V171Diagnostics) { $build = Join-Path $root 'build/v17.1/native' }
    if ($NativeData) { $build = Join-Path $root 'build/v17.5/native' }
    & $cmake -S $source -B $build -G Ninja '-DCMAKE_BUILD_TYPE=Release' '-DBUILD_STATIC=OFF' '-DDO_FIX_BUGS=OFF' '-DPVZ_DEBUG=OFF' "-DCMAKE_CXX_COMPILER=$compiler" "-DCMAKE_C_COMPILER=$(Join-Path $ucrt 'gcc.exe')" "-DCMAKE_PREFIX_PATH=$(Split-Path -Parent $ucrt)"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
    & $cmake --build $build --parallel $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'Portable build failed' }
    $exe = Join-Path $build 'pvz-portable.exe'
    if ($Stock) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-stock.exe')
    } elseif ($V10Workbench) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v10.exe')
    } elseif ($V11Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v11.exe')
    } elseif ($V12Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v12.exe')
    } elseif ($V13Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v13.exe')
    } elseif ($V14Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v14.exe')
    } elseif ($V15Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v15.exe')
    } elseif ($V17Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v17.exe')
    } elseif ($V171Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v17.1.exe')
    } elseif ($V9Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v9-diagnostics.exe')
    } elseif ($V8Diagnostics) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build $V8OutputName)
    } elseif ($ExpertTelemetry) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-v7-expert.exe')
    } elseif (-not $NativeData) {
        Copy-Item -LiteralPath $exe -Destination (Join-Path $build 'pvz-portable-controlled.exe')
    }
} finally {
    $env:Path = $priorPath
}
