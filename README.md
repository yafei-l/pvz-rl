# PVZ-RL

这个项目尝试让程序自主游玩《植物大战僵尸》的泳池无尽。从 50 阳光和空棋盘开始，程序要决定先攒多少阳光、哪条路需要救场、什么时候可以换阵。建好八门玉米炮之后，还要轮流开炮，在冷却间隙守住缺口。泳池有两条水路，睡莲、主植物和南瓜可以叠在一格，防线既要管位置，也要管层级。

一种做法是直接从模拟器读取棋盘和僵尸状态，研究自动游玩的策略。另一种做法是让模拟器生成带标注的画面，训练程序读懂高手录像，再把录像整理成将来可以学习的操作记录。

## 看看实际结果

下面两张图由**同一段真实录像第 7 秒**的运行结果转绘。第一张显示模型对 54 个格位及层叠植物的判断，第二张保留实际检测框。可以打开示例页查看逐框结果和已记录的操作时间线。

![实际植物识别结果](docs/assets/recorded-plant-board.png)

![实际僵尸检测框](docs/assets/recorded-zombie-detections.png)

[打开离线示例](docs/examples.html)

## 自动游玩

**从空棋盘开始的自动建阵专家**先护住最危险的路，用相对安全的位置积累阳光，再补主力植物和水路炮位。组炮时要给前置植物留空位，还要判断现有火力是否允许铲除过渡植物。目标的八炮阵型建好后，策略按出怪和冷却轮流开炮。它在 **10 局独立测试中都达到 200 旗上限**，进一步的长局复测有 **两局达到 500 旗上限**。

**成熟八炮阵型维护专家**从已经架好梯子的经典八炮开始，专门研究运阵。它参考出怪波次和原生事件，优先安排能够完成瞄准的两门炮，遇到炮位和冷却冲突时按规则重新选择。日常维护包括补南瓜、补种、唤醒植物和处理漏网气球。三局测试均达到 **200 旗上限，玉米炮和梯子都没有损失**。 [专家策略](docs/STRATEGY.md) · [逐局条件与结果](docs/RESULTS.md)

![完整与成熟专家的实际逐局旗数](docs/assets/expert-results.png)

## 用强化学习选种植位置

空间 PPO 策略读取植物、僵尸、阳光、卡槽和冷却。它先用注意力算出每行和每格的威胁，再把威胁与棋盘、卡片一起送入网络。Actor 给 10 张卡在 54 格的种植位置以及「等待」打分，程序先按当前规则屏蔽不能执行的动作。Critic 估计当前局面的后续收益，供训练时判断一次选择是否有用。旗数、存活时间、过波和失守用于计算奖励。

模型在 12,288 个训练决策后选出，固定卡组且自动收阳光的 50 局测试中，**平均 4.90 旗、中位 6 旗、最高 8 旗**。 [空间 PPO 设计](docs/models/ppo.md)

发布版附上本项目训练的空间 PPO。两种视觉权重暂由本地研究版保管，公开展示使用真实推理结果转绘。
![空间 PPO 的 50 局旗数分布](docs/assets/ppo-distribution.png)

~~~mermaid
flowchart LR
 A["植物网格、卡片、阳光、全局状态"] --> D["棋盘卷积与全局融合"]
 B["128 槽僵尸列表及掩码"] --> C["实体注意力、行和格威胁"]
 C --> D
 D --> E["10×54 种植 + 等待"]
 E --> F["合法掩码和采样"]
 D --> G["状态价值"]
~~~

## 看懂植物与僵尸

植物识别先在录像里标定泳池，再把画面分为六行九列。每格取两张图，一张看格内细节，一张带上周围背景。共享编码器读两张图，棋盘网络在相邻格之间交换信息，分别预测主体、底座、南瓜、梯子及可辨认的状态。看不清的格位保留未知，可以对照左侧录像逐帧检查并校正。 [植物棋盘模型](docs/models/plant-spatial.md)
~~~mermaid
flowchart LR
 A["校准后 54 格"] --> B["每格两张 128×128 裁剪"]
 B --> C["共享 MobileNetV3-Small · 各 576 维"]
 C --> D["两路各 128 维 + 9 维几何"]
 D --> E["128 通道 6×9 残差卷积"]
 E --> F["植物层级、状态与未知标记"]
~~~

僵尸模型直接读取整帧，在四种大小的特征图上找主体。细层特征帮助定位小目标，较粗层看较大的轮廓。每个主体输出类别、行、几何和可见性，再按置信度处理重叠。模型可以把不够清楚的类别留空。部件级标签由模拟器自动采集。 [僵尸模型](docs/models/z-m.md)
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


## 模拟器怎样生成标注

模拟器能同时读出游戏中的对象和它们实际画到屏幕上的部分。比如南瓜下面可能有一片睡莲，原生棋盘知道它存在，画面却可能完全看不见。数据会同时保留占位和可见性，让训练只使用有足够画面证据的标签。除了植物和僵尸，也可以记录掩码、僵尸零件、选取植物、铲除补种和玉米炮瞄准。固定六场景的对照中，按需采集让有效帧吞吐从 13,986 提到 23,757 帧/小时。

![从原生采集样本转绘的分层监督](docs/assets/board-supervision.png)

![原生单炮操作的实际时间记录](docs/assets/recorded-cannon-timeline.gif)

这段动画显示真实操作记录的时间，离线页可以按开始、提交和确认跳转。 [数据和标签设计](docs/DATA.md)

## 研究路线

~~~mermaid
flowchart LR
 A["固定种子、场景和操作"] --> B["Portable 运行"]
 B --> C["植物、僵尸、部件原生真值"]
 B --> D["RGB 帧与绘制贡献"]
 C --> E["可见标签和有效掩码"]
 D --> E
 B --> S["操作事件与时间线"]
 E --> F["训练视觉识别"]
 F --> G["录像植物和僵尸"]
 S -.-> H["玩家动作模型 · 研究中"]
 G -.-> H
~~~


## 怎样体验

| 想试什么 | 需要准备什么 |
| --- | --- |
| 查看识别结果、分层标注和炮击时间线 | 直接打开离线示例，浏览器即可 |
| 试玩或运行两套专家 | Windows、Python 3.12、MSYS2 UCRT64、自己的正版 Steam GOTY 游戏资源 |
| 运行空间 PPO | 同上，再取得本项目的 PPO 权重 |
| 用自己的录像检测僵尸或植物 | 安装 Python 依赖并放入对应权重。无需安装游戏或构建模拟器。 |
| 生成带标签的操作示例 | 构建 NativeData 并配置正版资源。Windows 脚本支持，Linux 入口见运行手册。 |
| 从真实录像自动提取玩家操作 | ACT 仍处于研究阶段，已有训练设计及带时间线的原生操作数据。 |

在安装好 Python 3.12 和 UCRT64 依赖后，从项目根目录执行：

~~~powershell
.\scripts\setup_windows.ps1 -GameResources 'E:/SteamLibrary/steamapps/common/Plants Vs Zombies' -Msys2Root 'C:/msys64'
.\scripts\start_strategy.ps1 -Strategy full -Visible
.\scripts\start_strategy.ps1 -Strategy mature -Visible
.\scripts\start_strategy.ps1 -Strategy manual -Visible
.\scripts\get_ppo.ps1
.\scripts\start_strategy.ps1 -Strategy ppo -Visible
~~~

只处理视频可以用 setup_windows.ps1 -VideoOnly。取得授权权重后，用录像工作台打开视频并校准棋盘。画面边缘较干净时可直接选对应游泳池校准，校准后可逐帧、暂停、跳转和做人工修订。

~~~powershell
.\scripts\start_perception.ps1 -Mode V16.2 -Video '.\my-video.mp4'
.\scripts\start_perception.ps1 -Mode Z-M -Video '.\my-video.mp4'
.\scripts\start_data_demo.ps1
.\scripts\start_data_demo.ps1 -Generate
~~~

[Windows 与 Linux 运行手册](docs/RUNTIME.md) · [权重位置及下载](models/ARTIFACTS.md)

## 技术文档

[系统架构](docs/ARCHITECTURE.md) · [十个模型的设计说明](docs/models/README.md) · [专家策略](docs/STRATEGY.md) · [数据生成](docs/DATA.md) · [实验结果](docs/RESULTS.md) · [恢复指南](docs/RESUME.md)

从高手录像中可靠提取动作、配对前后状态并用于模仿学习，仍是项目的后续研究。运行模拟器使用固定版本 PvZ-Portable 和使用者自己的正版游戏资源。YOLOX 与 Portable 的源码来源及许可另见[第三方说明](docs/THIRD_PARTY.md)。

This project is not endorsed by or affiliated with EA or its licensors.
