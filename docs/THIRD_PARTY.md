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
Raw recordings, generated screenshots, model weights, build binaries and private
configuration are kept out of the GitHub snapshot. Game assets remain subject to
their own terms. No repository-wide license has been assigned.

The classic and 3C preset grid transcriptions retain attribution and source links
in configs/v11-lineups.json. Community reference screenshots are not bundled.

## 模型和展示图发布核查

| 资产 | 来源与本期发布状态 |
| --- | --- |
| Z-M | 自主训练，初始化链经 C 和官方 YOLOX 权重。YOLOX 源码标明 Apache-2.0，未核实衍生权重与游戏训练输入的完整发布授权。暂留本机。 |
| V16.2 | 项目训练和导出的配对 ONNX。图像来自游戏原生数据，未找到覆盖该配对权重的对外发布授权。暂留本机。 |
| 空间 PPO | 项目在原生状态环境中训练，模型使用结构化状态和动作标签。尚无权重再分发许可记录，暂留本机。 |
| docs/assets 四幅图 | 项目实测数据转绘的纯文字、色块和统计图。只放行四个指定文件。 |
| 游戏截图及录像 | 本机研究展示使用。发行商资源条款和实录来源许可需分别核实。 |

如果维护者取得明确授权，才可办理独立的 Releases 附件和校验清单。当前没有对外下载附件。[YOLOX 许可证](https://github.com/Megvii-BaseDetection/YOLOX/blob/0.3.0/LICENSE) · [EA 用户协议](https://www.ea.com/legal/user-agreement) · [Steam 订户协议](https://store.steampowered.com/subscriber_agreement/)
