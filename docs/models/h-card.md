# 卡槽类别与冷却 · H-Card

逐槽读取 128×128 RGB 裁剪，用 ImageNet 均值方差归一化。MobileNetV3-Small 输出 576 维均值池化特征，五个头分别给 49 类身份、就绪、冷却进度、选中、可读性。只有进度在模型内用 sigmoid。运行层再把已知阳光、价格和冷却合成可购买及可用状态，因交互或遮挡缺失时保留未知。

有效身份 CE、就绪 BCE、进度 Smooth L1、选中 BCE、可读性 BCE 权重为 1、1、.5、1、.5。可继承旧卡片头，原冷却 logit 取反初始化就绪。计划 AdamW 3e-4、128 ROI/更新、25 轮。评价按槽逐项核对身份、进度和联合可用性。归档保留旧卡片初始化和正式标签方法，正式部署权重仍待完成。

[结构](../../video_data/v174/models.py) · [标签](../../video_data/v174/data.py) · [损失](../../video_data/v174/losses.py)


## 本轮 CPU 核对

总参数 **957,589**，构造时 requires_grad 参数 **957,589**。训练入口对特定阶段另有冻结控制。

- 输入 1×3×128×128
- 输出 identity 1×49，ready 1×1，progress 1×1，selected 1×1，readable 1×1

| 模块 | 参数量 |
| --- | ---: |
| features | 927,008 |
| heads | 30,581 |

逐层卷积核、步长、归一化、通道数、精确输入输出形状及 ACT 列索引见 [CPU 实例统计](evidence/architecture.json)。数据划分和恢复依赖见 [数据生成](../DATA.md)、[恢复说明](../RESUME.md)和 [权重附件](../../models/ARTIFACTS.md)。
