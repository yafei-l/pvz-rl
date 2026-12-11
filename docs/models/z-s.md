# 轻量僵尸检测对照 · Z-S

~~~mermaid
flowchart LR
 A["整帧 RGB · 736×960／608×800"] --> B["CSPDarknet 与 PAN/FPN"]
 B --> C["P2 至 P5 · 步长 4、8、16、32"]
 C --> D["主体头：每位置 78 通道"]
 C --> M["P2：32 张掩码原型"]
 D --> E["解码与重叠消解"]
 M --> E
 E --> F["类别、行、盒、掩码、可见性"]
~~~

## 整帧检测和输出

保持宽高比例缩放并补边，整帧张量布局 NCHW。CSPDarknet 和 PAN/FPN 提取多尺度特征，保留 dark2 和上采样 P3 融出 P2。P2 经过两个卷积到 128 通道，P3–P5 复用 YOLOX 解耦头。各尺度头由四个框参数、一项前景、27 个类别及 46 个属性通道组成。属性依次定义在 ENTITY_FIELDS 中，包括掩码系数、完整框、地面锚点、行、可见比例和可辨性。P2 提供 32 张掩码原型。解码恢复补边前的坐标，再消解重叠。低可辨性保留类别未知。零件原生标签由模拟器另行生成，正式权重只有主体头与掩码原型。

## 损失、训练与复现

正样本用 SimOTA 的位置候选、分类代价和 IoU 动态匹配。总损失权重依次为前景 1、IoU 5、类别 1、完整框 .5、锚点 .5、行 .5、可见性 .25、可辨性 .25、掩码 2。掩码在目标区域用 BCE 与 Dice，其余采用适用的 CE、BCE 或 Smooth L1。每项按本批真实有效计数归一化，跨微批可累计分子与有效量。遮住的类别与未标注属性不充当负样本。标签来自原生合成种子划分。计划为有效批 16 的 SGD，momentum .9、weight decay .0005，前两轮线性预热后余弦衰减，增强包括亮度、对比度、尺寸扰动和 JPEG。关闭翻转与 Mosaic。

[主体损失](../../video_data/zombies/part_loss.py) · [模型源码](../../video_data/v174/models.py) · [解码](../../video_data/v174/decode.py) · [训练配置](../../configs/v17.4/training.json)
宽 .50、深 .33。标准配置 lr .0025、30 轮。继承官方 YOLOX-S 兼容主干和检测头，同形状之外的实验头另行初始化。采用与整帧模型相同的定位、分类和可辨性评价；最佳权重保留作资源约束下的对照。正式工作台默认使用 Z-M。

类别索引依次为 normal、flag、cone、pole、bucket、newspaper、screen、football、dancer、backup、duck、snorkel、zamboni、bobsled、dolphin、jack、balloon、digger、pogo、bungee、ladder、catapult、gargantuar、imp、redeye、duck_cone、duck_bucket。


## 本轮 CPU 核对

总参数 **9,907,480**，构造时 requires_grad 参数 **9,907,480**。训练入口对特定阶段另有冻结控制。

- 输入 1×3×608×800
- 输出 entity_4 1×78×152×200，entity_8 1×78×76×100，entity_16 1×78×38×50，entity_32 1×78×19×25，prototypes 1×32×152×200

| 模块 | 参数量 |
| --- | ---: |
| backbone | 7,047,360 |
| head | 1,900,384 |
| p2 | 172,544 |
| entity_p2 | 611,616 |
| entity_aux | 23,736 |
| prototypes | 151,840 |

逐层卷积核、步长、归一化、通道数、精确输入输出形状及 ACT 列索引见 [CPU 实例统计](evidence/architecture.json)。数据划分和恢复依赖见 [数据生成](../DATA.md)、[恢复说明](../RESUME.md)和 [权重附件](../../models/ARTIFACTS.md)。
