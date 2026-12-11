# 研究恢复指南

保持原实验的种子、预算、奖励、动作掩码、训练与留出划分。使用新的运行目录，记录配置、源码、引擎及权重哈希。下列训练命令用于恢复时查阅。启动长局、训练或重建大批数据前先确认研究授权。

## 专家策略

从 scripts/start_strategy.ps1 -Strategy full -Visible 或 -Strategy mature -Visible 打开。用同一个种子和原生引擎核对目标格、炮位、冷却和补种。完整专家的建设逻辑在 portable/v11_build.py，成熟调度在 portable/v11_expert.py。冻结验证的起始条件和逐局结果见 [研究记录](RESEARCH.md)。本地研究快照另保留历史专家评估入口。

## 空间 PPO

训练和评估都要求兼容的固定卡组、观察张量、奖励和合法动作。恢复正式快照时要提供与 checkpoint 精确匹配的 Portable 引擎。先核对权重目录和模型登记里的引擎哈希，再执行：

~~~powershell
python -m portable.advanced_train --resume checkpoints/advanced-v2/ppo/validated-12288.pt --engine private/ppo-training-engine.exe --check-resume
~~~

只有预检通过且实验获准才使用登记的 resume_command。原条件下引擎匹配仍有缺口，现有 Portable 可做短程推理演示。若以后改用新引擎，应先建立独立实验并重新验证可比性。行为克隆入口用 python -m portable.advanced_bc --help，PPO 留出评价用 python -m portable.advanced_evaluate --help。


## 视觉与动作研究

源码展示版提供[数据合同与采集配置](DATA_AND_MODELS.md)。完整研究恢复依赖本地研究版里保管的冻结索引和 checkpoint。重建时先核对光学可见性和划分，再恢复植物、HUD 和视觉事件训练。ACT 需等冻结视觉预测及人工签收后，才能抽取特征、训练和评估。录像候选须保留来源和原始 PTS，按来源划分并人工复核。
