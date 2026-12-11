# 空间 PPO · PPO

~~~mermaid
flowchart LR
 A["植物网格、卡片、阳光、全局状态"] --> D["棋盘卷积与全局融合"]
 B["128 槽僵尸列表及掩码"] --> C["实体注意力、行和格威胁"]
 C --> D
 D --> E["10×54 种植 + 等待"]
 E --> F["合法掩码和采样"]
 D --> G["状态价值"]
~~~

## 状态、动作与网络

策略每 50 个战斗帧读一次结构化观察。植物是 6×9×3×4 连续值和配套离散编码；僵尸至多 128 槽，每槽 16 个连续值和类型、阶段两个离散码，有有效槽掩码。另有 10×4 卡槽、64×4 阳光、6×3 草坪车、9 维全局量及各自离散编码。环境按量纲裁剪归一化。试验使用固定卡组、自动收阳光。实体输入 30→48，两个四头注意力块内含 48→96→48 前馈层。16 维威胁依行和距离散射。棋盘输入以 1×1 映到 64 通道，接 3×3、1×1 残差块；卡槽特征为 32 维。融合层输出 64 维，局部、卡槽和全局各到 24 维再打分。Actor 为等待和 10×54 种植，合法掩码在动作概率上生效。Critic 64→64→1。种植编号为 1+卡槽×54+行×9+列，位置索引从零起。

## 奖励与训练

奖励 = 新旗×1 + 存活秒×.002 + 新波×.02 + 本体伤害×.000006（每波预算 .01）− 自然失守×2。GAE 计算 δ=r+γV(next)−V，终止时 next value 为零，时间限制则 bootstrap，优势累加止于重置边界。优势归一化后最小化负裁剪策略收益 + .5×价值均方损失 − .02×熵。概率比裁剪 [.8,1.2]，梯度范数 .5，近似 KL 阈值 .035。

实际配置是 Adam 3e-4、ε=1e-5，4 进程各采样 384 决策，小批 128，2 轮更新，γ=.999、λ=.97，种子 5000000。初始化为原生规则教师的行为克隆，训练种子 211817、6 轮、batch 128。最佳策略在 12,288 决策处，从 50 个留出种子 8000000–8000049 采样测试得到平均 4.90、中位 6、最高 8 旗。续训 checkpoint 包含优化器、RNG 和 worker 分段状态，恢复要求原引擎的 SHA-256。

[模型](../../portable/advanced_model.py) · [环境](../../portable/rl_env.py) · [PPO 训练](../../portable/advanced_train.py) · [GAE 与更新](../../portable/ppo_train.py) · [评估](../../portable/advanced_evaluate.py) · [已用配置](evidence/ppo-training.json) · [权重](../../models/ARTIFACTS.md)


## 本轮 CPU 核对

总参数 **126,717**，构造时 requires_grad 参数 **126,717**。训练入口对特定阶段另有冻结控制。

- 输入 plants 1×6×9×3×4，plant_codes 1×6×9×3×4，zombies 1×128×16，zombie_codes 1×128×2，zombie_mask 1×128，cards 1×10×4，card_codes 1×10×2，global 1×9，mowers 1×6×3，mower_codes 1×6×2，pool_rows 1×6，sun 1×64×4，sun_mask 1×64，sun_motion 1×64
- 输出 1×541，1

| 模块 | 参数量 |
| --- | ---: |
| null_entity | 48 |
| plant | 528 |
| plant_state | 520 |
| bungee | 36 |
| zombie | 528 |
| phase | 1,548 |
| mower_kind | 54 |
| mower_state | 54 |
| sun_motion | 102 |
| entity_input | 1,488 |
| attention | 37,920 |
| threat | 784 |
| board_input | 8,000 |
| board_residual | 41,088 |
| card | 960 |
| fuse | 24,832 |
| cell_score | 1,560 |
| card_score | 792 |
| global_score | 1,560 |
| score | 25 |
| wait | 65 |
| value | 4,225 |

逐层卷积核、步长、归一化、通道数、精确输入输出形状及 ACT 列索引见 [CPU 实例统计](evidence/architecture.json)。数据划分和恢复依赖见 [数据生成](../DATA.md)、[恢复说明](../RESUME.md)和 [权重附件](../../models/ARTIFACTS.md)。
