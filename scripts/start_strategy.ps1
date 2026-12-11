param(
    [ValidateSet('v11-3c-eight-normal','v11-classic-eight','ppo-v2-best','manual','full','mature','ppo')]
    [string]$Strategy = 'v11-3c-eight-normal',
    [uint32]$Seed = 42,
    [switch]$Visible,
    [switch]$CheckPanel
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/python.ps1"
$aliases = @{ full = 'v11-3c-eight-normal'; mature = 'v11-classic-eight'; ppo = 'ppo-v2-best' }
if ($aliases.ContainsKey($Strategy)) { $Strategy = $aliases[$Strategy] }
$launch = @('-m','portable.studio','--strategy',$Strategy,'--seed',$Seed)
if ($Visible -and $CheckPanel) { throw 'Choose either -Visible or -CheckPanel.' }
if ($Visible) { $launch += @('--render','visible') }
elseif ($CheckPanel) { $launch += @('--render','hidden-draw','--check-panel') }
else { $launch += @('--render','hidden-draw','--ticks',20) }
Push-Location (Join-Path $PSScriptRoot '..')
try { & $python @launch; exit $LASTEXITCODE } finally { Pop-Location }
