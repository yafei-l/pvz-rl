"""Single-frame V17.6 plant review using the local best checkpoint."""
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import json

import numpy as np
import torch
from pyarrow.parquet import ParquetFile

from ..calibration import Locator, load_calibrations
from ..recognition.geometry import dual_tiles, logical_rect
from ..recognition.bundles import BUNDLES
from ..recognition.spatial_model import SpatialModel
from ..recognition.states import MUSHROOMS, SPECIALS
from ..review import Review, STATUS_ZH
from ..schema import CELL_TYPES, field
from ..sources import digest
from ..v174 import decode
from ..v174.data import color_tensor
from ..v174.models import LAYERS, P_BINARY, P_CLASSES, PUMPKIN_DAMAGE, Plants
from .labels import FIELDS, value_name
from .model_review import file_version, write_review_note
from .review_assets import ROOT, RUN, Sample, published, weight_identity


CELLS = tuple((row, col) for row in range(1, 7) for col in range(1, 10))
HEADS = FIELDS | {"potato": "土豆雷准备状态", "cob": "玉米炮状态"}
ERRORS = ("漏检", "误检", "类别错误", "层叠错误", "状态错误", "可读性错误", "格位偏移")
P_WEIGHT = RUN / "P/snapshot-1e5f9cb1e03f40fde99c9f84/best.pt"
P_WEIGHT_REPLICA = RUN / "P/snapshot-0ee35c7ccb546fa1bdf2a990/best.pt"
MODELS = ("P", "V16.2", "P-r2-A", "P-r2-B")
P_R2_RUN = ROOT / "results/v17.6/p-r2-20261210"
DAMAGE_ZH = dict(intact="完好", damaged="部分破损", critical="严重破损")


def video_cases():
    clips = ROOT / "examples/private/video"
    return [Sample(video, title, video=True, start_us=seconds * 1_000_000, calibration=video.with_suffix(".json"))
            for name, seconds, title in (("v9-d-mature", 7, "成熟八炮"), ("v9-a-p3", 7, "八炮建阵"),
                                         ("v9-a-p3", 25, "建阵后段"), ("v9-d-mature", 17, "成熟八炮／交战遮挡"))
            if (video := clips / f"{name}.mp4").is_file() and video.with_suffix(".json").is_file()]


def prepare(image, calibration):
    normal = calibration.normalize(image)
    tiles, geometry = zip(*(dual_tiles(normal, calibration, *cell) for cell in CELLS))
    pixels = torch.stack([torch.stack([color_tensor(tile) for tile in pair]) for pair in tiles])
    return pixels[None], torch.as_tensor(np.asarray(geometry), dtype=torch.float32)[None]


def occupancy(cell):
    layers = [cell[key]["value"] for key in LAYERS]
    if layers[-1] is True or any(value not in (None, -1) for value in layers[:-1]):
        return "占用"
    return "未知" if None in layers else "空格"


class PlantPredictions:
    def __init__(self):
        self.weights = None
        self.frames = OrderedDict()
        config = json.loads((ROOT / "configs/v17.4/pipeline.json").read_text(encoding="utf8"))
        self.gate = config["gates"]["plant"]

    def run(self, identity, image, selection, calibration):
        path, automatic = selection
        if path is None:
            raise ValueError("找不到本地 P 最佳权重，请刷新或选取 best.pt。")
        stamp = file_version(path), automatic
        if self.weights is None or self.weights[0] != stamp:
            digest, verified = weight_identity(path, automatic)
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state.get("name") != "P" or state.get("diagnostic") is not False or "score" not in state:
                raise ValueError("请选择正式 P 训练发布的 best.pt。")
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            model = Plants(pumpkin_damage=state.get("variant") == "P-r2").eval()
            model.load_state_dict(state["model"])
            if file_version(path) != stamp[0]:
                raise ValueError("权重正在更新，请重试。")
            self.weights = stamp, model, digest, verified, state["epoch"], state["score"]
        _, model, digest, verified, epoch, score = self.weights
        key = identity, digest, calibration
        cached = key in self.frames
        if not cached:
            if calibration is None:
                raise ValueError("未找到泳池棋盘。请选取校准文件，或在原图上校准游戏区域。")
            start = perf_counter()
            with torch.inference_mode():
                output = {name: value[0].numpy() for name, value in model(*prepare(image, calibration)).items()}
            cells = decode.layers(output, self.gate, self.gate)
            for index, cell in enumerate(cells):
                cell["top"] = {name: decode.decode_class(output[name][index], None if name in P_BINARY else labels)
                               for name, labels in P_CLASSES.items()}
                for name, (_, score) in cell["top"].items():
                    cell[name]["score"] = score
                    if not cell[name]["valid"]:
                        cell[name]["uncertainty"] = (
                            "readability_below_gate" if name in LAYERS and cell[f"readable_{name}"] < self.gate
                            else "class_below_gate" if score < self.gate else "subject_gate")
                if "pumpkin_damage" in output:
                    damage = output["pumpkin_damage"][index]
                    cell["top"]["pumpkin_damage"] = decode.decode_class(damage, PUMPKIN_DAMAGE)
                    cell["pumpkin_damage"] = decode.pumpkin_damage(damage, cell["protection"], self.gate)
                    value = cell["pumpkin_damage"]["value"]
                    cell["protection_damage"] = cell["pumpkin_damage"] | {
                        "value": {"intact": "intact", "damaged": "light", "critical": "heavy"}.get(value)}
            self.frames[key] = cells, calibration, perf_counter() - start
        cells, calibration, duration = self.frames[key]
        self.frames.move_to_end(key)
        if len(self.frames) > 24:
            self.frames.popitem(last=False)
        return {"P": dict(cells=cells, calibration=calibration, duration=duration, cached=cached,
                          path=path, digest=digest, verified=verified, epoch=epoch, score=score)}, {}


def cob_labels(cells):
    sides = {loc: cell["cob_side"]["value"] for loc, cell in cells.items()
             if cell["subject"]["value"] == 47}
    result = {}
    for (row, col), side in sides.items():
        if side == "left" and sides.get((row, col+1)) == "right":
            result[row, col] = "左 · 成对"
            result[row, col+1] = "右 · 成对"
        elif (row, col) not in result and side in ("left", "right"):
            result[row, col] = ("左" if side == "left" else "右") + " · 未配对"
        elif side not in ("left", "right"):
            result[row, col] = "侧别未确认"
    return result


class PlantSession(Review):
    """Attach on-demand predictions and the existing annotation journal to Studio."""
    dual_scale = True

    def __init__(self):
        self.predictions = PlantPredictions()
        self.locator = Locator(ROOT / "build/v16/assets-final-02")
        self.old = None
        self.old_cache = OrderedDict()
        self.result = self.frame = None
        self.calibrations = []
        self.cases = video_cases()

    def attach(self, source, frames, calibration_path):
        self.result = self.frame = None
        self.path = Path(source).resolve()
        self.calibrations = load_calibrations(calibration_path)
        media = digest(self.path)
        self.source = {"source_id": media[:24], "sha256": media}
        self.dataset = SimpleNamespace(root=ROOT / "runs/perception/plants" / media)
        self.journal = sorted((row for path in (self.dataset.root / "annotations").glob("*.parquet")
                               for row in ParquetFile(path).read().to_pylist()),
                              key=lambda item: (item["created_at"], item["annotation_id"]))
        self.frames = [dict(frame, episode_id="plant-single-frame") for frame in frames]

    def predict(self, image, frame, name, override):
        now = frame["video_time_us"]
        cal = override or next((cal for lo, hi, cal in reversed(self.calibrations)
                                if lo <= now and (hi is None or now < hi)), None)
        cal = cal or self.locator.locate(image)
        if cal is None:
            return None
        identity = self.source["sha256"], frame["pts"], now
        if name != "V16.2":
            if name == "P":
                weight = P_WEIGHT if P_WEIGHT.is_file() else P_WEIGHT_REPLICA
            else:
                weight = published(name, P_R2_RUN)
            if weight is None:
                raise ValueError(f"{name} 尚无校验通过的本地发布权重。")
            results, _ = self.predictions.run(identity, image, (weight, True), cal)
            return results["P"] | {"mode": name}
        key = identity, cal
        if key not in self.old_cache:
            if self.old is None:
                model_path = ROOT / BUNDLES["V17"][0]
                if not model_path.is_file():
                    raise FileNotFoundError(f"请按 models/ARTIFACTS.md 放置植物模型：{model_path.relative_to(ROOT)}")
                self.old = SpatialModel(model_path, workers=4)
                self.old_digest = digest(model_path)
            start = perf_counter()
            coords, cells = self.old.predict(cal.normalize(image), cal, CELLS)
            self.old_cache[key] = dict(mode=name, calibration=cal, duration=perf_counter()-start,
                                        digest=self.old_digest, cells=[dict(cell,row=r,col=c)
                                                                      for (r,c), cell in zip(coords, cells, strict=True)])
        self.old_cache.move_to_end(key)
        if len(self.old_cache) > 24:
            self.old_cache.popitem(last=False)
        return self.old_cache[key]

    def accept(self, result, frame, mode):
        self.result, self.frame = result, frame
        if result is not None:
            self.model = result["digest"]
        return self.board(frame, mode)

    def board(self, frame, mode="raw"):
        if self.result is None or frame != self.frame:
            return None, {}, {}, None
        raw = self.result["cells"]
        cells = {(item["row"], item["col"]): {key: item.get(key) or field(status="not_processed")
                                              for key in CELL_TYPES} for item in raw}
        if self.result["mode"] != "V16.2":
            for cell in cells.values():
                subject = cell["subject"]["value"]
                if subject not in MUSHROOMS:
                    cell["sleep"] = field(status="not_applicable")
                special = cell["special"]
                if special["valid"] and special["value"] not in SPECIALS.get(subject, ()):
                    cell["special"] = field(status="not_applicable")
        snapshot = dict(self.source, observation_id=f"{self.model[:12]}-{frame['pts']}",
                        video_time_us=frame["video_time_us"], kind="plants")
        result = snapshot, cells, {}, self.result["calibration"]
        if mode == "manual":
            self.apply_annotations(dict(frame, episode_id="plant-single-frame"), result)
        return result

    def save_batch(self, snapshot, edits, start, end, author, *, at=None, **kwargs):
        if start != end or at is None or start != at["video_time_us"]:
            raise ValueError("单帧模型核验只保存当前帧的人工校正。")
        self.dataset.root.mkdir(parents=True, exist_ok=True)
        return super().save_batch(snapshot, edits, start, end, author,
                                  at=dict(at, episode_id="plant-single-frame"), **kwargs)

    def suggest(self, frame, positions, key):
        return (frame["video_time_us"],) * 2

    def details(self, row, col, displayed):
        cell = self.result["cells"][(row-1)*9+col-1]
        lines = [f"{self.result['mode']} 原始单帧 · 当前格 {occupancy(cell)}"]
        if self.result["mode"] == "P":
            lines.append("南瓜损伤 · 此版本不支持")
        for key, prediction in cell.items():
            if key == "top" or not isinstance(prediction, dict):
                continue
            if key == "protection_damage" and "pumpkin_damage" in cell:
                continue
            if key == "pumpkin_damage":
                stage, score = cell["top"][key]
                final = DAMAGE_ZH[prediction["value"]] if prediction["valid"] else STATUS_ZH[prediction["status"]]
                lines.append(f"南瓜损伤  候选 {DAMAGE_ZH[stage]} {score:.1%} → {final}")
                continue
            if "top" in cell:
                value, score = cell["top"][key]
                label = value_name(key, value)
                confidence = f"{score:.1%}"
            else:
                first = next(iter(prediction.get("candidates") or ()), None)
                label = value_name(key, prediction["value"] if first is None else first["class_id"])
                confidence = "—" if first is None else f"{first['score']:.1%}"
            final = displayed.get(key, prediction)
            value = value_name(key, final["value"]) if final["valid"] else STATUS_ZH[final["status"]]
            text = f"{HEADS.get(key, key)}  候选 {label} {confidence} → {value}"
            if (readable := cell.get(f"readable_{key}")) is not None:
                text += f" · 可读 {readable:.1%}"
                if readable < self.predictions.gate:
                    text += f"（低于 {self.predictions.gate:.2f}）"
            if "top" in cell and prediction.get("uncertainty") == "class_below_gate":
                text += f" · 类别置信度低于 {self.predictions.gate:.2f}"
            if final.get("method") == "manual_annotation":
                text += "（人工）"
            lines.append(text)
        summary = cob_labels({(item["row"], item["col"]): item for item in self.result["cells"]})
        if (row, col) in summary:
            lines.append(f"炮位 · {summary[row,col]}")
        return "\n".join(lines)

    def note(self, row, col, error, comment):
        cell = self.result["cells"][(row-1)*9+col-1]
        return write_review_note(dict(time=datetime.now().astimezone().isoformat(), source=str(self.path),
                                      sample=self.path.name, frame_pts_us=self.frame["video_time_us"],
                                      model=self.result["mode"], weight_sha256=self.model,
                                      error=error, cell=cell, comment=comment,
                                      box=self.result["calibration"].raw_rect(logical_rect(
                                          self.result["calibration"],row,col))))
