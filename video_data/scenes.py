"""Low-cost, evidence-based day Pool Endless screening."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import crop
from .sources import digest, read_json


@dataclass(frozen=True)
class Scene:
    kind: str
    target: bool | None
    evidence: tuple

    @property
    def battle(self):
        return self.kind == "battle" and self.target is True


UNKNOWN = Scene("unknown", None, ())
HUD_TEXT = (195, 568, 796, 600)
CHOOSER = (80, 91, 385, 116)
HUD_PHASE_TEXT = (240, 286, 568, 375)


class SceneScanner:
    def __init__(self, assets, source, profile_path=None, model=None, workers=2):
        self.source = source
        self.profiles = []
        self.reviewed_battles = []
        self.reviewed_scenes = []
        self.templates = {}
        self.mode_templates = []
        self.flag_templates = {}
        self.mode_evidence = ()
        self.current = UNKNOWN
        self.last_checked = None
        self.fallback_model = SceneModel(model, workers) if model else None
        self.fallback_stamp = None
        self.fallback_scene = UNKNOWN
        directory = Path(assets)
        for path in sorted(directory.glob("mode-endless*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.mode_templates.append((path.stem, image))
        if profile_path:
            profile = read_json(profile_path)
            if not source.get("sha256") or profile.get("sha256") != source["sha256"]:
                raise ValueError("Scene annotations belong to a different video")
            self.profiles = profile.get("verified_mode_intervals", [])
            self.reviewed_battles = profile.get("reviewed_battle_intervals", [])
            self.reviewed_scenes = profile.get("reviewed_scenes", [])
            ordered = sorted(self.reviewed_battles + self.reviewed_scenes, key=lambda item: item["start_us"])
            if any(entry["start_us"] >= entry["end_us"] for entry in ordered) or any(
                    left["end_us"] > right["start_us"] for left, right in zip(ordered, ordered[1:])):
                raise ValueError("Reviewed scene and battle intervals must have positive duration and not overlap")
            for name in ("chooser", "pause", "game_over", "menu", "preview", "wave_warning"):
                if path := profile.get("templates", {}).get(name):
                    image = cv2.imread(str(Path(profile_path).parent/path), cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        raise OSError(f"Cannot read scene template {path}")
                    self.templates[name] = image
            for count, path in profile.get("flags_templates", {}).items():
                image = cv2.imread(str(Path(profile_path).parent/path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise OSError(f"Cannot read flag template {path}")
                self.flag_templates[int(count)] = image

    def reset(self):
        self.mode_evidence = ()
        self.current = UNKNOWN
        self.last_checked = None
        self.fallback_stamp = None
        self.fallback_scene = UNKNOWN

    @staticmethod
    def similarity(image, template):
        if image.size == 0:
            return 0.
        scaled = cv2.resize(image, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
        return float(cv2.matchTemplate(scaled, template, cv2.TM_CCOEFF_NORMED)[0, 0])

    def read(self, raw, normalized, phase, stamp, changed):
        if stamp is None:
            return UNKNOWN
        scoped = next((entry for entry in self.profiles if entry["start_us"] <= stamp < entry["end_us"]), None)
        reviewed = next((entry for entry in self.reviewed_battles if entry["start_us"] <= stamp < entry["end_us"]), None)
        phase_review = next((entry for entry in self.reviewed_scenes if entry["start_us"] <= stamp < entry["end_us"]), None)
        if phase_review:
            self.last_checked = stamp
            target = phase_review.get("target", bool(scoped) or None)
            self.current = Scene(phase_review["kind"], target, tuple(phase_review["evidence"]))
            return self.current
        scene_image = normalized if normalized is not None else cv2.resize(raw, (800, 600))
        chooser = self.templates.get("chooser")
        if chooser is not None:
            # This small fixed crop can bracket the visual transition at source FPS.
            patch = cv2.cvtColor(crop(scene_image, CHOOSER), cv2.COLOR_BGR2GRAY)
            if self.similarity(patch, chooser) >= .82:
                self.current = Scene("choose_cards", bool(scoped), ("visible_seed_chooser_template",))
                self.last_checked = stamp
                return self.current
            changed |= self.current.kind == "choose_cards"
        if reviewed and self.current.kind != "battle":
            changed = True
        if self.reviewed_battles and self.current.kind == "battle" and not reviewed:
            changed = True
        if self.last_checked is not None and stamp-self.last_checked < 500_000 and not changed:
            return self.current
        self.last_checked = stamp
        phase_name = phase["value"]
        if phase_name in {"choose_cards", "zombie_preview", "paused", "menu", "game_over", "commentary", "non_game"}:
            if phase_name in {"menu", "game_over", "non_game"}:
                self.mode_evidence = ()
            self.current = Scene(phase_name, bool(scoped) or bool(self.mode_evidence) or None,
                                 (phase.get("method") or "phase_observation",))
            return self.current
        for name, phase_type in (("pause", "paused"), ("game_over", "game_over"),
                                 ("menu", "menu"), ("preview", "zombie_preview")):
            if name in self.templates:
                gray = cv2.cvtColor(scene_image, cv2.COLOR_BGR2GRAY)
                if self.similarity(gray, self.templates[name]) >= .91:
                    self.current = Scene(phase_type, bool(self.mode_evidence) or None, (name+"_template",))
                    return self.current
        if normalized is None:
            self.current = self.fallback(scene_image, stamp)
            return self.current
        # The pool must have blue water and a well-lit lawn, independent of title.
        mid = normalized[292:390, 115:702]
        lawn = normalized[135:225, 120:706]
        hsv = cv2.cvtColor(cv2.resize(mid, (74, 18)), cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        pool = np.mean((hue >= 75) & (hue <= 115) & (saturation > 70) & (value > 138)) >= .16
        day = float(np.percentile(lawn[:, :, 1], 68)) >= 117
        if (not pool or not day) and not reviewed:
            self.current = self.fallback(scene_image, stamp)
            if self.current is UNKNOWN and not day:
                self.current = Scene("other_scene", False, ("day_pool_signature_absent",))
            return self.current
        method = ("day_pool_lane_palette",) if pool and day else ("reviewed_continuous_day_pool",)
        if self.mode_templates:
            patch = cv2.cvtColor(crop(normalized, HUD_TEXT), cv2.COLOR_BGR2GRAY)
            ph, pw = patch.shape
            for name, mode in self.mode_templates:
                ch, cw = mode.shape
                if ph >= ch and pw >= cw and cv2.minMaxLoc(cv2.matchTemplate(patch, mode, cv2.TM_CCOEFF_NORMED))[1] >= .86:
                    self.mode_evidence = ("visible_survival_endless_hud", name)
                    break
        if scoped:
            self.mode_evidence = tuple(scoped["evidence"])
        elif self.profiles:
            self.mode_evidence = ()
        if self.source.get("input_kind") == "engine" and self.source.get("game_mode") == "pool_endless":
            self.mode_evidence = ("manifest_native_pool_endless",)
        # Manual framing for a known continuous sequence may substitute for anchor
        # matching, while the actual lawn signature remains mandatory.
        hud = phase_name == "battle" or scoped and phase_name is None
        if (hud or reviewed) and self.mode_evidence:
            self.current = Scene("battle", True, method+self.mode_evidence)
        else:
            self.current = Scene("pool_battle_unverified" if hud else "unknown", None, method)
        return self.current

    def fallback(self, image, stamp):
        if self.fallback_model and (self.fallback_stamp is None or stamp-self.fallback_stamp >= 500_000):
            self.fallback_stamp = stamp
            self.fallback_scene = self.fallback_model.classify(image)
        return self.fallback_scene

    def banners(self, normalized):
        if "wave_warning" not in self.templates or normalized is None:
            return None
        image = crop(normalized, HUD_PHASE_TEXT)
        red = np.uint8((image[..., 2] > 150) &
                      (image[..., 2].astype(np.int16)-image[..., 1] > 75))*255
        target = self.templates["wave_warning"]
        if red.shape[0] < target.shape[0] or red.shape[1] < target.shape[1] or red.mean() < .5:
            return False
        return cv2.minMaxLoc(cv2.matchTemplate(red, target, cv2.TM_CCOEFF_NORMED))[1] >= .80

    def flags(self, normalized):
        if not self.flag_templates or normalized is None:
            return None
        text = cv2.cvtColor(normalized[568:600, 200:795], cv2.COLOR_BGR2GRAY)
        scores = [(float(cv2.minMaxLoc(cv2.matchTemplate(text, image, cv2.TM_CCOEFF_NORMED))[1]), count)
                  for count, image in self.flag_templates.items()
                  if text.shape[0] >= image.shape[0] and text.shape[1] >= image.shape[1]]
        scores.sort(reverse=True)
        if scores and scores[0][0] >= .80 and (len(scores) == 1 or scores[0][0]-scores[1][0] >= .045):
            return scores[0]
        return None


class SceneModel:
    def __init__(self, model, workers):
        import onnxruntime as ort

        model = Path(model)
        self.meta = read_json(model.with_suffix(".json"))
        if digest(model) != self.meta["sha256"]:
            raise ValueError("Unexpected scene model hash")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = workers, 1
        self.model = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def classify(self, raw):
        image = cv2.resize(raw[:, :, ::-1], (224,224), interpolation=cv2.INTER_AREA)
        data = np.ascontiguousarray(image.transpose(2,0,1)[None], dtype=np.float32)/255.
        logits = self.model.run(None, {"images":data})[0][0]
        best = int(np.argmax(logits))
        probabilities = np.exp(logits-logits[best])
        score = 1/float(probabilities.sum())
        label = self.meta["classes"][best]
        if label in self.meta["enabled"] and score >= .80:
            return Scene(label, False if label in ("other_scene", "non_game", "commentary") else None,
                         ("mobilenet_v3_small_224",))
        return UNKNOWN
