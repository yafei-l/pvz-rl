# 数据、模型与运行资源

| 能力 | 数据、模型与入口 |
| --- | --- |
| 完整与成熟规则专家 | 读取原生状态。参数来自 [策略目录](../configs/studio-strategies.json)、[阵型](../configs/v11-lineups.json) 和 [战术](../configs/v11-tactics.json)。Windows 需要 Portable 构建与正版资源，可直接用源码构建。 |
| 空间 PPO | SpatialActorCritic 的输入、动作和奖励见[架构](ARCHITECTURE.md)；训练采样来自原生游戏，初始策略由同接口教师的行为克隆获得。最优推理权重和完整续训状态由[登记表](../models/registry.json)定位。入口为 portable.advanced_bc、portable.advanced_train、portable.advanced_evaluate 和策略工作台。续训严格验证原引擎。 |
| Z-M 与 Z-S | 整帧实例检测。Z-M 从 C 的主体分支初始化，C 的训练链上游使用 YOLOX。实验数据为原生合成场景。Z-S 是本地对照。权重位置见[资产清单](../models/ARTIFACTS.md)。推理依赖 YOLOX 固定源码归档和 PyTorch。 |
| V16.2 | 双 ONNX 图分别编码棋盘裁剪和分层解码，元数据定义输出头、阈值与编码器指纹。来自原生合成数据的植物空间训练，录像人工核验用于实际工作台选型。使用 CPU ONNX Runtime。 |
| P 与 P-r2 | P 继承早期空间植物模型，合成数据训练可读取层级及可读性。P-r2 加入南瓜损伤比较，保存初始化与准入证据。旧 P 保留暂停状态，P-r2 仅有恢复接口与准备材料。 |
| H-Digit、H-Card 与 E | H-Digit 负责 HUD 阳光数字，H-Card 负责卡槽识别与可用性，E 负责可见操作证据。训练接口使用合成监督与可见性掩码，尚缺已签收的正式部署权重。 |
| ACT | 使用冻结的视觉预测与连续输入记录恢复动作类别、位置、时间和结果。标签和时间对齐代码已有，正式动作模型尚待完成。 |
| 自动标注 | 原生 RGB、可见层级、实例和零件、HUD、视觉事件与动作侧车均由 [采集器](../video_data/v175/generate.py) 导出。需自备同一组游戏资源与 NativeData 构建。演示页和统计可直接打开。 |

发布版提供核心源码、模型元数据、评价数据、实际结果转绘和空间 PPO 推理附件。视觉权重由研究版保管。获得授权的用户可向维护者取得副本，再按[资产清单](../models/ARTIFACTS.md)核对放置。规则专家、原生采集和离线示例都可独立于视觉权重使用。

两台原服务器已释放，原完整训练语料已不在可用研究副本中。本地留有代表性录像、已标注分片、冻结索引、权重和采集配置。重建时按场景和种子保留训练、验证、测试组间隔离，同时核对可见性与动作掩码、帧时间戳和文件哈希。冻结索引只能验证它所绑定的数据，单个示例分片不能代替训练集。

[监督定义](../configs/v17.4/data-contract.json) · [训练与推理参数](../configs/v17.4/pipeline.json) · [场景配置](../configs/v17.5/scenes.json) · [上游源码与许可](THIRD_PARTY.md)
