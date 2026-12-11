param([switch]$Generate, [switch]$DryRun, [string]$OutputRoot = 'runs')
$ErrorActionPreference = 'Stop'
$example = Join-Path $PSScriptRoot '../examples/private/data/index.html'
if (-not ($Generate -or $DryRun)) {
    if (-not (Test-Path -LiteralPath $example)) { $example = Join-Path $PSScriptRoot '../docs/examples.html' }
    Invoke-Item -LiteralPath $example
    return
}
. "$PSScriptRoot/python.ps1"
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $stamp = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + ([guid]::NewGuid().ToString('N').Substring(0,8))
    $launch = @('-m','video_data.v175.generate','--supplement','configs/native-demo.json',
                '--select','v176-process-plant_land','--storage','ffv1','--retries',0)
    if ($DryRun) { $launch += @('--dry-run','--output',(Join-Path $OutputRoot "native-plan-$stamp.json")) }
    else { $launch += @('--output',(Join-Path $OutputRoot "native-demo-$stamp")) }
    & $python @launch
    exit $LASTEXITCODE
} finally { Pop-Location }
