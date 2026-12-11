"""Draw detections from a formal Z-M or Z-S best.pt on a canonical gameplay frame."""
import argparse
from inspect import signature
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from video_data.v174.decode import zombies
from video_data.v174.models import Z_SIZE, build
from video_data.zombies.part_data import Transform
from video_data.studio.review_overlay import overlay


DEFAULT_THRESHOLD = signature(zombies).parameters["score"].default


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片 {path}")
    return image


class Detector:
    def __init__(self, path, expected_name=None, best_only=False):
        torch.set_num_threads(2)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.name = checkpoint.get("name")
        if (self.name not in Z_SIZE or checkpoint.get("diagnostic")
                or (expected_name and self.name != expected_name)
                or (best_only and "score" not in checkpoint)):
            raise ValueError("请选择与当前模型对应的正式权重")
        self.epoch = checkpoint["epoch"]
        self.cursor = checkpoint.get("cursor", 0)
        self.score = checkpoint.get("score")
        self.size = Z_SIZE[self.name]
        self.model = build(self.name).eval()
        self.model.load_state_dict(checkpoint["model"])

    def predict(self, image):
        if image.shape[:2] != (600, 800):
            raise ValueError("请提供 800×600 游戏画面")
        start = perf_counter()
        pixels = Transform((0, 0, 800, 600), self.size).image(image, cv2.INTER_LINEAR, 114)
        inputs = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).float().unsqueeze(0)
        with torch.inference_mode():
            hits = zombies({key: value[0].float().numpy()
                            for key, value in self.model(inputs).items()}, self.size)
        return hits, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.image.resolve() or args.output.exists():
        parser.error("请选择一个新的 PNG 输出路径")
    detector = Detector(args.checkpoint, best_only=True)
    image = read_image(args.image)
    hits, seconds = detector.predict(image)
    picture = overlay(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
                      list(enumerate(hits, 1)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        picture.save(stream, format="PNG")
    print(f"{detector.name} 第 {detector.epoch} 轮 | Score {detector.score:.5f} | "
          f"{len(hits)} 个检测 | {seconds:.3f} 秒 | {args.output}")


if __name__ == "__main__":
    main()
