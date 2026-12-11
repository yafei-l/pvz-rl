"""Seven V17.4 models. Outputs are named raw logits unless specified."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

from ..recognition.plants import CELL_HEADS, REGISTRY
from ..recognition.spatial import SpatialNetwork, HEADS as OLD_PLANT
from ..recognition.states import STATES
from ..sources import digest
from ..tools.train import Network
from ..zombies.part_model import ENTITY_FIELDS, PartHead, PartYOLOX, conv
from ..zombies.registry import CLASSES
from ..zombies.upstream import YOLOX, load_yolox

MODELS = ("Z-M", "Z-S", "P", "H-Digit", "H-Card", "E", "ACT")
Z_NAMES = MODELS[:2]
Z_SIZE = {"Z-M": (736, 960), "Z-S": (608, 800)}
Z_STRIDES = (4, 8, 16, 32)
Z_HEADS = tuple(f"entity_{stride}" for stride in Z_STRIDES)
LAYERS = ("subject", "base", "protection", "ladder")
P_CLASSES = {key: CELL_HEADS[key] for key in LAYERS} | {
    "sleep": CELL_HEADS["sleep"], "potato": ("unarmed", "armed"),
    "cob": ("ready", "firing", "loading"), "special": tuple(STATES),
    "cob_side": CELL_HEADS["cob_side"],
}
P_BINARY = {"ladder", "sleep", *(f"readable_{key}" for key in LAYERS)}
PUMPKIN_DAMAGE = ("intact", "damaged", "critical")
E_CLASSES = ("carried_plant", "shovel_cursor", "cob_aim", "cob_projectile", "sun")
ACTIONS = ("plant", "shovel", "fire_cob", "collect_sun", "cancel", "failed")
RESULTS = ("success", "cancelled", "rejected")
ACT_CLASSES = {"plant": len(REGISTRY), "slot": 10, "cob_source": 54, "target": 54, "success": len(RESULTS)}
ACT_HEADS = {"event": 1, "type": len(ACTIONS)} | {
    key: len(ACTIONS) * size for key, size in
    (ACT_CLASSES | {"aim": 2, "offset": 1, "observable": 1}).items()
}
C_BEST = Path("results/v17.1/C-gpu-20261206/C/best.pt")
C_HASH = "24ab46b96644b63b12bbd4329a9dab161355039d67462ab915b6d901c42476c3"
INITIAL = {"Z-M": C_BEST, "P": Path("checkpoints/v16.2-space-e8072fda/best.pt"),
           "H-Card": Path("checkpoints/v16-vision-fixed-01/best.pt")}
INITIAL_HASHES = {
    "Z-M": C_HASH,
    "P": "743e160150826799a075c53b97270092ceab55971966e9c7944150db85219c65",
    "H-Card": "20a283e1aa3fbcd56f937758c4dcd16bbbfba0189008b2e7ad6eb9ab5ab3b8fd",
}


class BodyYOLOX(PartYOLOX):
    """C subject path, with no part modules or part tensors."""
    def __init__(self, name):
        nn.Module.__init__(self)
        _, fpn, head = load_yolox(YOLOX)
        depth, width = (.67, .75) if name == "Z-M" else (.33, .50)
        self.backbone = fpn(depth, width)
        self.backbone.backbone.out_features = ("dark2", "dark3", "dark4", "dark5")
        self.head = head(len(CLASSES), width)
        self.head.initialize_biases(.01)
        self.strides = Z_STRIDES
        # Retain the historical flag used by features() and joint_loss().
        self.with_parts = True
        p2_input = int(128 * width) + int(256 * width)
        self.p2 = nn.Sequential(conv(p2_input, 128, 1), conv(128, 128))
        self.entity_p2 = PartHead(128, len(CLASSES))
        self.entity_aux = nn.ModuleList(nn.Conv2d(size, sum(ENTITY_FIELDS.values()), 1)
                                        for size in (128, *([int(256 * width)] * 3)))
        self.prototypes = nn.Sequential(conv(128, 128), nn.Conv2d(128, 32, 1))
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eps, layer.momentum = 1e-3, .03

    def forward(self, images):
        p2, *rest = self.features(images)
        entity = [self.entity_p2(p2)]
        head = self.head
        for index, feature in enumerate(rest):
            stem = head.stems[index](feature)
            cls = head.cls_preds[index](head.cls_convs[index](stem))
            reg = head.reg_convs[index](stem)
            entity.append((torch.cat((head.reg_preds[index](reg), head.obj_preds[index](reg), cls), 1), reg))
        outputs = {key: torch.cat((value, aux(reg)), 1)
                   for key, (value, reg), aux in zip(Z_HEADS, entity, self.entity_aux)}
        return outputs | {"prototypes": self.prototypes(p2)}


class Plants(SpatialNetwork):
    def __init__(self, *, pumpkin_damage=False):
        super().__init__()
        retained = {key: self.grid.heads[key] for key in P_CLASSES if key in OLD_PLANT}
        self.grid.heads = nn.ModuleDict()
        self.heads = nn.ModuleDict({key: retained[key] if key in retained else
                                   nn.Linear(128, 1 if key in P_BINARY else len(labels))
                                   for key, labels in (P_CLASSES | {f"readable_{layer}": (False, True)
                                                                   for layer in LAYERS}).items()})
        if pumpkin_damage:
            self.heads["pumpkin_damage"] = nn.Linear(128, len(PUMPKIN_DAMAGE))

    def forward(self, tiles, geometry):
        (features,) = super().forward(tiles, geometry)
        return {key: head(features) for key, head in self.heads.items()}


class Digit(nn.Module):
    def __init__(self):
        super().__init__()
        stages = []
        initial = 1
        for width, pool in zip((32, 64, 96, 128), (2, 2, 1, 1)):
            stages.extend((nn.Conv2d(initial, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d((2, pool))))
            initial = width
        self.features = nn.Sequential(*stages)
        self.text = nn.Linear(128, 11)
        self.readable = nn.Linear(128, 1)

    def forward(self, rgb):
        sequence = self.features(rgb).mean(2).transpose(1, 2)
        return {"text": self.text(sequence), "readable": self.readable(sequence.mean(1))}


class Cards(Network):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleDict({"identity": self.heads["card_plant"], "ready": self.heads["card_cooling"],
                                    **{key: nn.Linear(576, 1) for key in ("progress", "selected", "readable")}})

    def forward(self, rgb):
        features = self.pool(self.features((rgb-self.mean)/self.std)).flatten(1)
        output = {key: head(features) for key, head in self.heads.items()}
        return output | {"progress": output["progress"].sigmoid()}


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        # Torchvision MobileNetV3-Small features[1] ends at stride 4,
        # features[3] ends at stride 8 just before the next reduction.
        features = mobilenet_v3_small().features
        self.stem = features[:2]
        self.down = features[2:4]
        self.p4 = nn.Conv2d(16, 64, 1)
        self.p8 = nn.Conv2d(24, 64, 1)
        self.fusion = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.heatmap = nn.Conv2d(64, len(E_CLASSES), 1)
        self.offset = nn.Conv2d(64, 2 * len(E_CLASSES), 1)
        self.presence = nn.Linear(64, len(E_CLASSES))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        nn.init.constant_(self.heatmap.bias, -2.19)

    def forward(self, rgb):
        p4 = self.stem((rgb-self.mean)/self.std)
        coarse = F.interpolate(self.p8(self.down(p4)), scale_factor=2, mode="nearest")
        features = self.fusion(self.p4(p4) + coarse)
        return {"heatmap": self.heatmap(features), "offset": self.offset(features),
                "presence": self.presence(features.mean((-1, -2)))}


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv = nn.Conv1d(128, 128, 3, dilation=dilation, padding=dilation)
        self.norm = nn.LayerNorm(128)
        self.drop = nn.Dropout(.1)

    def forward(self, sequence):
        features = self.conv(sequence.transpose(1, 2)).transpose(1, 2)
        return sequence + self.drop(self.norm(features).relu())


class Actions(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.input = nn.Linear(features, 128)
        self.temporal = nn.Sequential(*(TemporalBlock(rate) for rate in (1, 2, 4, 8, 16, 32)))
        self.heads = nn.ModuleDict({f"predict_{key}": nn.Linear(128, count) for key, count in ACT_HEADS.items()})

    def forward(self, sequence):
        encoded = self.temporal(self.input(sequence))
        output = {key: self.heads[f"predict_{key}"](encoded) for key in ACT_HEADS}
        return {key: value if key in ("event", "type") else
                value.reshape(value.shape[0], value.shape[1], len(ACTIONS), -1)
                for key, value in output.items()}


def build(name):
    if name in Z_NAMES:
        return BodyYOLOX(name)
    if name == "ACT":
        from .timeline import FEATURES
        return Actions(len(FEATURES))
    return {"P": Plants, "H-Digit": Digit, "H-Card": Cards, "E": Evidence}[name]()


def initialize(model, name, path=None, sha256=None):
    path = Path(path) if path else INITIAL.get(name)
    if path is None:
        return {"source": None, "inherited": [], "removed": [], "new": sorted(model.state_dict())}
    actual = digest(path)
    required = INITIAL_HASHES[name] if name in INITIAL and path == INITIAL[name] else sha256
    if required is not None and actual != required:
        raise ValueError(f"Incorrect initialization hash for {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    source = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    mapped = {}
    for key, value in source.items():
        target = key
        if name == "P" and key.startswith("grid.heads."):
            target = key.removeprefix("grid.")
        if name == "H-Card" and key.startswith("heads."):
            target = key.replace("card_plant", "identity").replace("card_cooling", "ready")
            if "card_cooling" in key:
                value = -value
        if name == "E" and key.startswith("features."):
            _, layer, rest = key.split(".", 2)
            index = int(layer)
            target = f"stem.{index}.{rest}" if index < 2 else f"down.{index}.{rest}"
        mapped[key] = target, value
    expected = model.state_dict()
    inherited = {target: value for target, value in mapped.values()
                 if target in expected and expected[target].shape == value.shape}
    if not inherited or (name == "Z-M" and inherited.keys() != expected.keys()):
        raise ValueError(f"Incompatible initialization for {name}: {path}")
    if name == "Z-S" and not all(key in inherited for key in ("head.reg_preds.0.weight",
                                                             "backbone.backbone.stem.conv.conv.weight")):
        raise ValueError("Expected the pinned official YOLOX-S backbone and heads")
    if name == "E" and any(key.startswith(("stem.", "down.")) and key not in inherited for key in expected):
        raise ValueError("Expected all ImageNet MobileNetV3-Small layers used by E")
    model.load_state_dict(inherited, strict=False)
    return {"source": str(path), "sha256": actual, "epoch": checkpoint.get("epoch"),
            "inherited": sorted(inherited), "new": sorted(expected.keys() - inherited.keys()),
            "removed": sorted(key for key, (target, value) in mapped.items()
                              if target not in inherited or inherited[target].shape != value.shape),
            "loaded_parameters": sum(value.numel() for key, value in model.named_parameters() if key in inherited),
            "parameters": sum(value.numel() for value in model.parameters())}


def input_names(name):
    if name == "P":
        return ("tiles", "geometry")
    if name == "ACT":
        return ("sequence",)
    return ("images",) if name in Z_NAMES else ("rgb",)
