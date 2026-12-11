"""Open the Chinese video workbench in plant or zombie mode."""
import argparse
import math
from pathlib import Path
import tkinter as tk
from time import monotonic, sleep

from . import Studio
from .plant_review import PlantSession
from .review_assets import MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("V16.2", *MODELS), default="V16.2")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--at", type=float, default=0)
    parser.add_argument("--check-load", action="store_true", help="Hide the window and exercise the local controls")
    args = parser.parse_args()
    if not math.isfinite(args.at) or args.at < 0:
        parser.error("--at must be a finite nonnegative number")
    root = tk.Tk()
    if args.check_load:
        root.withdraw()
    session = PlantSession()
    view = Studio(root, plants=session, plant_model=args.mode)
    preset = session.cases[0] if session.cases else None
    if args.input or preset:
        view.open(args.input or preset.path, at=round(args.at * 1_000_000) if args.input else preset.start_us,
                  plant_calibration=args.calibration if args.input else preset.calibration)
    if not args.check_load:
        root.mainloop()
        return

    def wait(predicate):
        deadline = monotonic() + 100
        while not predicate() and monotonic() < deadline:
            root.update()
            sleep(.01)
        if not predicate():
            raise RuntimeError(view.status.get())

    try:
        wait(lambda: view.job is None and view.raw_image is not None)
        if args.mode == "V16.2":
            assert len(view.cache_view[1]) == 54 and view.board.find_withtag("cell_background")
            view.selected = (1, 2)
            view.open_details()
            assert "原始单帧" in view.detail.get("1.0", "end")
            view.close_details()
            print("V16.2 CPU · 54 格、画布与格位详情", session.result["digest"][:12])
        else:
            assert view.detection_photo and view.detection["hits"]
            view.detection_index.set(1)
            view.redraw()
            assert "#1" in view.detection_info.get()
            print(f"{args.mode} CPU · {len(view.detection['hits'])} 个检测 · 检测框及详情", view.detection["digest"][:12])
        start = view.index
        view.step(1)
        wait(lambda: view.job is None)
        assert view.index == start + 1
        view.step(-1)
        wait(lambda: view.job is None)
        assert view.index == start
        view.timeline.set(view.times[start+2] / 1e6)
        view.jump_time(float(view.timeline.get()))
        wait(lambda: view.job is None)
        assert view.index == start + 2
        view.play()
        wait(lambda: view.index > start + 2)
        view.pause()
        assert not view.running
        print("视频读取、前后逐帧、时间轴定位、播放和暂停通过")
    finally:
        view.close()


if __name__ == "__main__":
    main()
