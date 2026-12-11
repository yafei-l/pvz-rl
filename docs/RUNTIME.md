# Native runtime

Python 3.12 with Tk is used for Windows workbenches. Install a matching CPU PyTorch
and torchvision pair before pip install -r requirements.txt. The dependency overlay for research is provided in [requirements-research.txt](../requirements-research.txt).

## Windows 一次性准备

在 MSYS2 UCRT64 终端安装依赖：

~~~bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-zlib mingw-w64-ucrt-x86_64-libjpeg-turbo mingw-w64-ucrt-x86_64-libpng mingw-w64-ucrt-x86_64-libopenmpt mingw-w64-ucrt-x86_64-sdl3 mingw-w64-ucrt-x86_64-sdl3_mixer
~~~

项目根目录运行 setup_windows.ps1，传入正版游戏资源目录和 MSYS2 安装根。脚本下载并校验两个固定归档，准备 Python 3.12 虚拟环境、编译策略工作台与 NativeData、写入本地运行配置。已有依赖环境可设置 PVZ_PYTHON 并显式使用 -SkipPythonInstall。-SourcesOnly 只核对源码归档。-VideoOnly 只准备录像识别依赖，游戏和编译器均无需提供。

## 手动构建 Windows 版本

Use MSYS2 UCRT64 with the CMake, Ninja, C/C++ toolchain and PvZ-Portable dependencies
listed by upstream. Supply the pinned upstream archive from THIRD_PARTY.md. Set
PVZ_MSYS2_ROOT to the MSYS2 installation root. Set PVZ_GAME_RESOURCES to a read-only
Steam GOTY directory containing main.pak and properties/. With PowerShell 7, run:

    ./portable/build.ps1
    ./portable/build.ps1 -V10Workbench
    ./portable/build.ps1 -V11Diagnostics
    ./portable/build.ps1 -NativeData

The controlled build, built separately with portable/build.ps1, supports new PPO evaluations, the V10 build for PPO
visualization, the V11 build for rule experts, and NativeData for capture. Each
launch creates a separate save directory. If using a DLL-only runtime, set
PVZ_RUNTIME to its directory, or use private/runtime as the Windows default.
The upstream archive and all generated build files stay out of Git history.
For legacy PPO continuation, use the exact engine required by the checkpoint and verify it with --check-resume. A new build can have a different SHA-256.

## Linux capture

Use Python 3.12, C++20, CMake, Ninja, the pinned source archive, Xvfb, Mesa GLX
and the upstream dependencies, including SDL 3 and SDL_mixer 3. This workflow
targets the capture engine. Strategy GUI entry points are documented for Windows.

    bash scripts/build_native.sh
    SDL_VIDEO_DRIVER=x11 SDL_AUDIODRIVER=dummy LIBGL_ALWAYS_SOFTWARE=1       xvfb-run -a -s "-screen 0 1280x800x24 +extension GLX"       .venv/bin/python -m video_data.v175.generate --supplement configs/native-demo.json       --select v176-process-plant_land --output runs/demo-01

## Generated data

The simulator saves RGB and timestamped sidecars for native state, part geometry,
effective supervision and observed actions. Capture uses the original draw path and
RGBA layers. The act_e supervision option is limited to compatible native action jobs.
采集会保留配置规定的磁盘余量。可用 -OutputRoot 'D:/pvz-runs' 指定有足够空间的盘，脚本会为每次运行生成独立目录。采集完成后可执行以下核验命令。

    python -m video_data.v175.audit --data runs/demo-01 --output runs/demo-01-audit.json --scope act --verify

The fixed scenario IDs are in configs/native-demo.json. Formal data definitions are in
configs/v17.4/data-contract.json and configs/v17.5/scenes.json. A demo shard is a
small example for inspection and verification.
