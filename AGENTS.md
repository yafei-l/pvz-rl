# PVZ-RL 接手导航

这是泳池无尽策略与录像学习研究。先读 [README](README.md) 和 [当前状态](PROJECT_STATUS.md)，再读 [架构](docs/ARCHITECTURE.md)、[研究证据](docs/RESEARCH.md)、[数据与模型](docs/DATA_AND_MODELS.md)。继续研究前读 [恢复指南](docs/RESUME.md)。逐层设计见 [模型档案](docs/models/README.md)，并配合 [专家规则](docs/STRATEGY.md) 和 [标签与数据](docs/DATA.md)。

- 原生桥与环境在 portable/env.py、portable/rl_env.py。正版资源只读，Portable 存档按会话隔离。原始历史仓库是只读档案。
- 完整专家用 configs/studio-strategies.json 中的 v11-3c-eight-normal，成熟专家用 v11-classic-eight。保留开局、种子、炮位条件和截断规则。可见演示从 scripts/start_strategy.ps1 -Strategy full -Visible 打开。
- 最佳空间 PPO 登记为 ppo-v2-best。使用 portable.advanced_train --check-resume 检查完整 checkpoint 和引擎指纹。训练与验证须使用同一引擎。训练需明确授权。
- 默认识别为植物 V16.2 与僵尸 Z-M。运行 scripts/start_perception.ps1，相关模型及哈希见 models/ARTIFACTS.md。人工校正和格位状态沿用原始帧时间戳及棋盘校准。保留遮挡和未知状态。
- 采集入口 video_data.v175.generate，配置 configs/native-demo.json、configs/v17.5/scenes.json，监督合同 configs/v17.4/data-contract.json。入口 scripts/start_data_demo.ps1 支持 -DryRun。保持 RGBA 原生绘制、可见性掩码、固定种子和分组。状态不等价的高速无渲染实验以及历史失败路线均保留在研究档案。
- ACT 正式动作识别、HUD 和证据模型的正式部署、P-r2 对照和实录学习闭环仍待完成。使用真实记录分别注明正常或预置开局、辅助、样本和截断。
- 小改动先运行 python -m portable.advanced_train --help 和 python -m video_data.v175.generate --help。涉及相关模块且本地具备测试目录时，运行 python -m unittest discover -s tests。结合受影响入口做短程验收。修改接口、数据合同或模型登记后，同步更新 README、ARCHITECTURE、DATA_AND_MODELS 或 RESUME 对应段落。
