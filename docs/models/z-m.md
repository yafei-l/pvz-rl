# 整帧僵尸检测 · Z-M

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
宽 .75、深 .67。标准配置 lr .0005、15 轮；正式运行较晚调到物理批 4。初始化完整继承 C 的主体支路，C 上游为官方 YOLOX COCO 权重。正式最佳第 6 轮，合成验证 0.87891、测试 0.87714。真实录像经过人工定性选择，暂无真实录像总体准确率。CPU 工作台以 0.5 检测门限核对主体。

类别索引依次为 normal、flag、cone、pole、bucket、newspaper、screen、football、dancer、backup、duck、snorkel、zamboni、bobsled、dolphin、jack、balloon、digger、pogo、bungee、ladder、catapult、gargantuar、imp、redeye、duck_cone、duck_bucket。


## 本轮 CPU 核对

总参数 **26,276,664**，构造时 requires_grad 参数 **26,276,664**。训练入口对特定阶段另有冻结控制。

- 输入 1×3×736×960
- 输出 entity_4 1×78×184×240，entity_8 1×78×92×120，entity_16 1×78×46×60，entity_32 1×78×23×30，prototypes 1×32×184×240

| 模块 | 参数量 |
| --- | ---: |
| backbone | 21,032,160 |
| head | 4,263,648 |
| p2 | 184,832 |
| entity_p2 | 611,616 |
| entity_aux | 32,568 |
| prototypes | 151,840 |

逐层卷积核、步长、归一化、通道数、精确输入输出形状及 ACT 列索引见 [CPU 实例统计](evidence/architecture.json)。数据划分和恢复依赖见 [数据生成](../DATA.md)、[恢复说明](../RESUME.md)和 [权重附件](../../models/ARTIFACTS.md)。
