# PVZ-RL

PVZ-RL is a paused research project on visual state estimation and control in
Plants vs. Zombies Pool Endless. The workbench reviews local recordings. The
instrumented PvZ-Portable engine supplies RGB frames, state, and action labels.

| Area | Implemented |
| --- | --- |
| Video perception | CPU inference for Z-M zombie instances and the V16.2 four-layer plant board. The Chinese workbench keeps the original video beside predictions and supports frame seeking, calibration and manual review. |
| Synthetic supervision | Fixed-seed native capture with optical validity, plant layers, zombie part geometry and event labels. |
| Native player input | Sampled mouse selection, motion, placement, removal, cannon aim and fire, with engine feedback timestamps. |
| Strategy workbench | An empty-board rule expert, a preset maintenance expert, and a spatial PPO baseline. |

Python package boundaries are portable/ for the engine and policies, video_data/studio
for review, and video_data/v175 for capture. Formats and scenario definitions live in configs/.

## Setup and runs

Use Python 3.12 with Tk. In PowerShell 7, create an environment and install CPU dependencies.

    py -3.12 -m venv .venv
    ./.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    ./.venv/Scripts/python.exe -m pip install -r requirements.txt

For the native paths, download the pinned upstream source and point PVZ_GAME_RESOURCES
at your own Steam GOTY files. Follow the [Windows and Linux build instructions](docs/RUNTIME.md).
For inference, supply an authorized recording and the exact locally installed artifacts.
Z-M also needs the pinned YOLOX source archive. The artifact locations and hashes are
listed in [Runtime artifacts](models/ARTIFACTS.md).

    ./scripts/start_perception.ps1 -Mode Z-M -Video recording.mp4 -At 7
    ./scripts/start_perception.ps1 -Mode V16.2 -Video recording.mp4 -Calibration pool.json
    ./scripts/start_strategy.ps1 -Strategy v11-3c-eight-normal -Visible
    ./scripts/start_strategy.ps1 -Strategy v11-classic-eight -Visible
    ./scripts/start_strategy.ps1 -Strategy ppo-v2-best -Visible
    ./scripts/start_data_demo.ps1 -DryRun
    ./scripts/start_data_demo.ps1 -Generate

With no pool calibration file, use the workbench's manual calibration control. The
generation sample produces one 160-frame native planting sequence and its sidecars.

## Recorded results

The seed-level outcomes and synthetic scores are provided in [the evaluation records](docs/RESULTS.json).

| Policy | Start and evidence | Result |
| --- | --- | --- |
| Full rule expert | Empty board, 50 sun, 10 independent games | 10/10 reached the 200-flag cap. In a frozen follow-up, two reached the 500-flag cap and one was wall-clock truncated. |
| Preset rule expert | Established eight-cannon board with ladders, 3,000 sun, three seeds | 3/3 reached the 200-flag cap with zero cannon or ladder losses. |
| Spatial PPO | Best checkpoint selected at 12,288 decisions. Fixed deck, sampled decisions, 50 held-out seeds | Mean 4.90 flags, median 6, maximum 8. |

Z-M epoch 6 scored 0.87891 on synthetic validation and 0.87714 on the synthetic
test split using the recorded composite score. The selection of Z-M and V16.2 for
real recordings reflects manual review. Comprehensive real-video accuracy is unavailable.
Z-M predicts zombie instances, visible geometry, location and class observability.
Individual part labels come from the native annotator. ACT is a capture and supervision
format, with trained action recognition left as future work.

The repository contains source and text metadata. Rights to redistribute model
weights, datasets, gameplay recordings and screenshots are unresolved. See
[Third-party code and private inputs](docs/THIRD_PARTY.md).
