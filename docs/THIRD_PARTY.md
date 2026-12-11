# Third-party code and private inputs

PvZ-Portable 0.3.0 is pinned at tag object 2c454bdb7fef01895b3380dc56f45c8df6bace5f.
Its code is LGPL-3.0-or-later. The retained ConstEnums.h comes from that release.
In-tree experimental changes are the bridge headers and the changes applied by portable/prepare.py
and its hook modules. The LGPL and incorporated GPL texts, PopCap SexyAppFramework
notice and fcaseopen terms are in third_party/PvZ-Portable-0.3.0.
The supplied scripts build from source. [Upstream release and notices](https://github.com/wszqkzqk/PvZ-Portable/tree/0.3.0)

YOLOX 0.3.0 source is Apache-2.0, with the license retained under third_party.
The local Z-M lineage passes through the C model and official COCO initialization.
The release rights for the supplied checkpoints and the game-derived training assets
have not been established here. Acquire the pinned source separately for the Z-M loader.
[Upstream source](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0)

| Required upstream archive | Destination | SHA-256 |
| --- | --- | --- |
| [PvZ-Portable 0.3.0 source](https://codeload.github.com/wszqkzqk/PvZ-Portable/tar.gz/refs/tags/0.3.0) | third_party/PvZ-Portable-0.3.0.tar.gz | 2b758cc17c13c21414bbf23c5ced8deabc1ca03c81a4cde87c4ac0a9d79c680c |
| [YOLOX 0.3.0 source](https://codeload.github.com/Megvii-BaseDetection/YOLOX/tar.gz/refs/tags/0.3.0) | build/v17/upstream/yolox-0.3.0.tar.gz | 972ddb9cb13d508fac3738e814449327cec29bc55fbd8a125c67d9080edfc02d |

Read-only runtime resources are the user's own Steam GOTY main.pak and properties/.
PVZ_RL sessions keep their own profiles and never launch the Steam executable.
Original game art, sound, font files and other assets belong to their respective holders.
Raw recordings, generated game screenshots, build binaries and private
configuration are kept out of the GitHub snapshot. Game assets remain subject to
their own terms. No repository-wide license has been assigned.

The classic and 3C preset grid transcriptions retain attribution and source links
in configs/v11-lineups.json. Community reference screenshots are not bundled.


## 演示和模型发布

EA 的内容政策允许符合条件的个人项目展示自录游戏内容，并要求声明关系，同时排除未许可第三方素材以及 cheats/hacks 等内容。自动策略演示来自修改过的 Portable，是否适用普通自录游戏展示条件尚待明确。该类截图和录像保留在本地图集。私人录像来源的传播授权独立核实。展示版的棋盘、检测框、时间线和模型结构是从实际预测或项目记录转绘，图中不包含原始画面、游戏音乐和原版资源包。

| 资产 | 来源及处理 |
| --- | --- |
| 空间 PPO | 项目自训练，行为克隆教师和 PPO rollout 都来自结构化游戏状态，本附件仅含项目 checkpoint，无游戏素材或第三方预训练模型。发布于现有私有仓库。 |
| Z-M | C 模型与官方 YOLOX COCO 初始化谱系。官方源码 Apache-2.0，衍生权重与游戏图像训练输入的再分发条件尚未明确。保留本地校验权重。 |
| 植物空间模型 | 项目配对 ONNX 导出和原生游戏图像训练。训练链的视觉初始化与对外再分发条件尚待核对。保留本地权重。 |
| Windows 运行附件 | 使用者通过固定上游源码、自备工具链编译。待建立对应源码和运行库 NOTICE 分发包。 |

[EA 内容政策](https://help.ea.com/en/articles/security-and-rules/ea-content-policy/) · [YOLOX 对应源码许可](https://github.com/Megvii-BaseDetection/YOLOX/blob/0.3.0/LICENSE)
