$ErrorActionPreference = 'Stop'
$asset = 'pvz-spatial-ppo-best.pt'
$expected = 'ca779b067fd989f7516a67eaf513b7ff406b31fc713e02bd6f245fc5ed732ff2'
$directory = Join-Path $PSScriptRoot '../checkpoints/advanced-v2/ppo'
$target = Join-Path $directory 'best.pt'
if (Test-Path -LiteralPath $target) {
    if ((Get-FileHash -LiteralPath $target).Hash -ne $expected) { throw "现有文件哈希不同 $target" }
    Get-Item -LiteralPath $target
    return
}
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw '请安装 GitHub CLI 并用有仓库访问权的账号执行 gh auth login，或使用模型清单中的下载链接。'
}
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$temporary = Join-Path $directory "$asset.$([guid]::NewGuid().ToString('N')).part"
try {
    & gh release download research-demo-v1 --repo yafei-l/pvz-rl --pattern $asset --output $temporary
    if ($LASTEXITCODE) { throw '下载失败。请检查 GitHub 登录及仓库的访问权限。' }
    if ((Get-FileHash -LiteralPath $temporary).Hash -ne $expected) { throw 'PPO 下载文件校验失败。' }
    Move-Item -LiteralPath $temporary -Destination $target
    Get-Item -LiteralPath $target
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
}
