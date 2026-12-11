param(
    [ValidateSet('V16.2','Z-M')][string]$Mode = 'V16.2',
    [string]$Video,
    [string]$Calibration,
    [double]$At = 0,
    [switch]$CheckLoad
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/python.ps1"
$launch = @('-m','video_data.studio','--mode',$Mode)
if ($Video) { $launch += @('--input',(Resolve-Path -LiteralPath $Video).Path,'--at',$At.ToString([cultureinfo]::InvariantCulture)) }
if ($Calibration) { $launch += @('--calibration',(Resolve-Path -LiteralPath $Calibration).Path) }
if ($CheckLoad) { $launch += '--check-load' }
Push-Location (Join-Path $PSScriptRoot '..')
try { & $python @launch; exit $LASTEXITCODE } finally { Pop-Location }
