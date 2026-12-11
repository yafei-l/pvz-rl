# Runtime artifacts

Place trusted, authorized copies at the paths below. The V16.2 ONNX files form a pair,
and their metadata is provided at checkpoint model.json. For Z-M, put a line with the
SHA-256 below, two spaces and the filename z-m.pt in models/private/SHA256SUMS.
The plant loader verifies the encoder against model.json and the PPO catalog verifies
its checkpoint. Check each downloaded or supplied file against this table.

| Checkout-relative path | SHA-256 |
| --- | --- |
| models/private/z-m.pt | 6509b034634f6a49f373ff3e250adc3ad3ab08359ea07042b8cc3479e0ea4057 |
| checkpoints/v16.2-space-e8072fda/model.onnx | afe9ce38f8083d25082d56cec735d5229d5a762faf798833ba879e5c791a3b2c |
| checkpoints/v16.2-space-e8072fda/encoder.onnx | 572e981dfefbd25cbe888c44bffb6274dc14dab83fc8ac6acb5ec76d7d2aca02 |
| checkpoints/advanced-v2/ppo/best.pt | ca779b067fd989f7516a67eaf513b7ff406b31fc713e02bd6f245fc5ed732ff2 |


## 下载和授权取得

空间 PPO 的原最佳推理 checkpoint 为 1,609,896 字节。脚本 scripts/get_ppo.ps1 使用已登录的 GitHub CLI 下载并核对上表 SHA-256。也可登录有仓库权限的账号下载该附件，保存为 checkpoints/advanced-v2/ppo/best.pt。续训文件另行在本地保管，仍需匹配训练引擎。 [空间 PPO Release](https://github.com/yafei-l/pvz-rl/releases/tag/research-demo-v1)

Z-M 与植物空间权重由维护者保管。获得允许使用的副本后按上表放置，植物的两个 ONNX 要使用同一导出，Z-M 的本地权重须附固定校验文件。视觉工作台可以独立安装。如果暂缺权重，离线示例包含实际预计算结果。 [离线示例](../docs/examples.html) · [权限依据](../docs/THIRD_PARTY.md)
