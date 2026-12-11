"""YOLOX-M and PVZ-Part-YOLOX-M, using the verified upstream YOLOX 0.3.0 layers."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .parts import PARTS
from .registry import CLASSES
from .upstream import YOLOX, load_yolox
from ..sources import digest


ENTITY_FIELDS = {'amodal': 4, 'anchor': 2, 'lane': 6, 'visibility': 1,
                 'observable': 1, 'coefficients': 32}
PART_FIELDS = {'offset': 2, 'ownership': 1, 'visibility': 1, 'coefficients': 32}
FULL_SIZE = (736, 960)
TILE_SIZE = (480, 640)
COCO_M_SHA256 = '60076992b32da82951c90cfa7bd6ab70eba9eda243e08b940a396f60ac2d19b6'


def conv(in_channels, out_channels, kernel=3):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(16, out_channels), nn.SiLU())


class PartHead(nn.Module):
    def __init__(self, input_channels, classes):
        super().__init__()
        self.stem = conv(input_channels, 128, 1)
        self.cls = nn.Sequential(conv(128, 128), conv(128, 128), nn.Conv2d(128, classes, 1))
        self.reg = nn.Sequential(conv(128, 128), conv(128, 128))
        self.box = nn.Conv2d(128, 4, 1)
        self.objectness = nn.Conv2d(128, 1, 1)
        nn.init.constant_(self.cls[-1].bias, -4.59512)
        nn.init.constant_(self.objectness.bias, -4.59512)

    def forward(self, x):
        stem = self.stem(x)
        reg = self.reg(stem)
        return torch.cat((self.box(reg), self.objectness(reg), self.cls(stem)), 1), reg


class PartYOLOX(nn.Module):
    def __init__(self, *, parts=True, upstream=YOLOX):
        super().__init__()
        _, fpn, head = load_yolox(Path(upstream))
        self.with_parts = parts
        self.backbone = fpn(.67, .75)
        self.head = head(len(CLASSES), .75)
        self.head.initialize_biases(.01)
        self.strides = (4, 8, 16, 32) if parts else (8, 16, 32)
        if parts:
            self.backbone.backbone.out_features = ('dark2', 'dark3', 'dark4', 'dark5')
            self.p2 = nn.Sequential(conv(96+192, 128, 1), conv(128, 128))
            self.entity_p2 = PartHead(128, len(CLASSES))
            self.entity_aux = nn.ModuleList(nn.Conv2d(c, sum(ENTITY_FIELDS.values()), 1)
                                            for c in (128, 192, 192, 192))
            self.part_heads = nn.ModuleList(PartHead(c, len(PARTS)) for c in (128, 192, 384, 768))
            self.part_aux = nn.ModuleList(nn.Conv2d(128, sum(PART_FIELDS.values()), 1) for _ in self.strides)
            self.prototypes = nn.Sequential(conv(128, 128), nn.Conv2d(128, 32, 1))
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eps, layer.momentum = 1e-3, .03

    def train(self, mode=True):
        super().train(mode)
        # All original YOLOX BN layers retain population statistics. New layers use GN.
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def features(self, x):
        if not self.with_parts:
            return self.backbone(x)
        # YOLOPAFPN 0.3.0 forward with dark2 retained. Existing modules and state
        # dict keys are identical to the official COCO network.
        fpn = self.backbone
        out = fpn.backbone(x)
        lateral = fpn.lateral_conv0(out['dark5'])
        fused = fpn.C3_p4(torch.cat((fpn.upsample(lateral), out['dark4']), 1))
        reduced = fpn.reduce_conv1(fused)
        p3 = fpn.C3_p3(torch.cat((fpn.upsample(reduced), out['dark3']), 1))
        p4 = fpn.C3_n3(torch.cat((fpn.bu_conv2(p3), reduced), 1))
        p5 = fpn.C3_n4(torch.cat((fpn.bu_conv1(p4), lateral), 1))
        p2 = self.p2(torch.cat((out['dark2'], fpn.upsample(p3)), 1))
        return p2, p3, p4, p5

    def forward(self, x):
        features = self.features(x)
        base = features[1:] if self.with_parts else features
        entity = [self.entity_p2(features[0])] if self.with_parts else []
        h = self.head
        for index, feat in enumerate(base):
            stem = h.stems[index](feat)
            cls = h.cls_preds[index](h.cls_convs[index](stem))
            reg = h.reg_convs[index](stem)
            out = torch.cat((h.reg_preds[index](reg), h.obj_preds[index](reg), cls), 1)
            entity.append((out, reg))
        if not self.with_parts:
            return {'entity': tuple(out for out, _ in entity)}
        part = [head(feat) for head, feat in zip(self.part_heads, features)]
        return dict(entity=tuple(torch.cat((out, aux(reg)), 1)
                                 for (out, reg), aux in zip(entity, self.entity_aux)),
                    part=tuple(torch.cat((out, aux(reg)), 1)
                               for (out, reg), aux in zip(part, self.part_aux)),
                    prototypes=self.prototypes(features[0]), roi_features=features[0])


def initialize_coco(model, path, expected_sha256):
    actual = digest(path)
    if actual != expected_sha256:
        raise ValueError(f'Official YOLOX-M checkpoint hash mismatch: {actual}')
    source = torch.load(path, map_location='cpu', weights_only=True)['model']
    destination = model.state_dict()
    usable = {key: tensor for key, tensor in source.items()
              if key in destination and destination[key].shape == tensor.shape}
    if not all(key in usable for key in ('backbone.backbone.stem.conv.conv.weight',
                                         'head.reg_preds.0.weight', 'head.obj_preds.0.weight')):
        raise ValueError('Pretrained checkpoint does not match YOLOX-M')
    total = sum(t.numel() for t in model.parameters())
    loaded = sum(t.numel() for name, t in model.named_parameters() if name in usable)
    model.load_state_dict(usable, strict=False)
    return dict(sha256=actual, parameters=total, loaded_parameters=loaded,
                loaded_fraction=loaded/total, loaded_tensors=len(usable),
                unmatched_target=sorted(destination.keys()-usable.keys()),
                unmatched_source=sorted(source.keys()-usable.keys()))


def flatten(levels, strides):
    flat, grids, scales = [], [], []
    for level, stride in zip(levels, strides):
        height, width = level.shape[-2:]
        y, x = torch.meshgrid(torch.arange(height, device=level.device),
                              torch.arange(width, device=level.device), indexing='ij')
        grids.append(torch.stack((x, y), -1).reshape(-1, 2).to(torch.float32))
        scales.append(level.new_full((height*width, 1), stride, dtype=torch.float32))
        flat.append(level.flatten(2).transpose(1, 2))
    raw = torch.cat(flat, 1).float()
    grid, scale = torch.cat(grids), torch.cat(scales)
    center = (raw[..., :2] + grid) * scale
    half = raw[..., 2:4].clamp(-10, 8).exp() * scale * .5
    return raw, torch.cat((center-half, center+half), -1), (grid+.5)*scale, scale
