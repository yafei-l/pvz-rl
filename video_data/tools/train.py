"""Train and export the V16 multi-head MobileNetV3-Small CPU model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import mobilenet_v3_small

from ..calibration import Calibration, WIDTH, HEIGHT
from ..recognition.geometry import card_rect, plant_tile, tile
from ..recognition.plants import CARD_HEADS, CELL_HEADS
from ..sources import atomic_json, digest, read_json
from .assets import image_file
from .truth import board_truth, card_truth

HEADS = dict(CELL_HEADS, **{"card_" + name: labels for name, labels in CARD_HEADS.items()})
BINARY = {key for key, values in HEADS.items() if values == (False, True) and isinstance(values[0], bool)}


class Network(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        backbone = mobilenet_v3_small()
        if pretrained:
            backbone.load_state_dict(torch.load(pretrained, weights_only=True, map_location="cpu"))
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.heads = nn.ModuleDict({key: nn.Linear(576, 1 if key in BINARY else len(labels))
                                    for key, labels in HEADS.items()})
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        features = self.pool(self.features((rgb-self.mean)/self.std)).flatten(1)
        return tuple(head(features) for head in self.heads.values())


def augment(image, rng, force=None):
    if force == "clear":
        return image
    h, w = image.shape[:2]
    if force in (None, "compressed"):
        scale = rng.uniform(.5, 1.5)
        resized = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, rng.randrange(35, 96)])[1]
        image = cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (w, h))
    if force is None:
        affine = np.float32([[1, 0, rng.uniform(-4, 4)], [0, 1, rng.uniform(-4, 4)]])
        image = cv2.warpAffine(image, affine, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        image = np.uint8(np.clip(image.astype(np.float32) * rng.uniform(.85, 1.15) + rng.uniform(-12, 12), 0, 255))
        if rng.random() < .25:
            image = cv2.GaussianBlur(image, (3, 3), rng.uniform(.3, .9))
    return image


class Fixtures(Dataset):
    def __init__(self, directory, seed, split="train"):
        self.rng = random.Random(seed)
        self.augment = split == "train"
        self.samples = []
        self.counts = {key: [0] * len(values) for key, values in HEADS.items()}
        manifest = read_json(directory / "manifest.json")
        if manifest["split"] != split:
            raise ValueError(f"Expected a {split} split")
        cal = Calibration((0, 0, WIDTH, HEIGHT))
        truth_bytes = (directory / "truth.jsonl").read_bytes()
        self.truth_sha256 = hashlib.sha256(truth_bytes).hexdigest()
        self.seeds = set()
        for line in truth_bytes.splitlines():
            row = json.loads(line)
            self.seeds.add(row["seed"])
            image = image_file(directory / row["image"])
            if image is None or image.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError("Training fixture is not canonical 800×600")
            for (r, c), labels in board_truth(row["board"]).items():
                if row.get("occluded"):
                    # Visibility truth requires explicit evidence per cell.
                    continue
                self.add(plant_tile(image, cal, r, c), labels)
                if labels["cob_side"] != "none" or self.rng.random() < .1:
                    self.add(plant_tile(image, cal, r, c, wide=True),
                             {k: labels[k] for k in ("cob_side", "cob_ready")})
            cards = row["board"]["cards"]
            for card in cards:
                self.add(tile(image, card_rect(card["slot"]+1, 10)), card_truth(card))
        self.weights = []
        typical = len(self.samples) / 12
        for _, labels in self.samples:
            count = [self.counts[key][idx] for key, idx in zip(HEADS, labels)
                     if idx >= 0 and key in ("subject", "card_plant", "ladder", "cob_side", "protection")]
            self.weights.append(min(6, max(.35, (typical / min(count, default=typical))**.4)))

    def add(self, image, labels):
        values = [classes.index(labels[key]) if labels.get(key) in classes and labels[key] is not None else -1
                  for key, classes in HEADS.items()]
        for key, value in zip(HEADS, values):
            if value >= 0:
                self.counts[key][value] += 1
        self.samples.append((image, values))

    def __getitem__(self, index):
        image, values = self.samples[index]
        values = values.copy()
        if self.augment and self.rng.random() < .65:
            image = augment(image, self.rng)
        if (values[list(HEADS).index("occlusion")] >= 0 and
                (self.rng.random() < .08 if self.augment else index % 13 == 0)):
            x, y = self.rng.randrange(28), self.rng.randrange(50)
            image = image.copy()
            image[y:y+72, x:x+104] = self.rng.randrange(20, 225)
            values = [-1] * len(HEADS)
            values[list(HEADS).index("occlusion")] = 2
        image = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))
        return torch.from_numpy(image), torch.tensor(values)

    def __len__(self):
        return len(self.samples)


def loss_for(logits, truth, key, counts):
    mask = truth >= 0
    if not torch.any(mask):
        return None
    truth, logits = truth[mask], logits[mask]
    if key in BINARY:
        weight = torch.tensor(max(.5, min(8., counts[0] / max(1, counts[1]))))
        return nn.functional.binary_cross_entropy_with_logits(logits[:, 0], truth.float(), pos_weight=weight)
    weights = torch.tensor([(max(counts) / max(1, count))**.3 for count in counts], dtype=torch.float32)
    return nn.functional.cross_entropy(logits, truth, weight=weights)


def validate(model, loader):
    matrices = {key: torch.zeros((len(classes),len(classes)), dtype=torch.int64)
                for key, classes in HEADS.items()}
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            for key, logits, truth in zip(HEADS, model(images.float().div(255)), labels.T):
                predicted = (logits[:,0] >= 0).long() if key in BINARY else logits.argmax(1)
                size = matrices[key].shape[0]
                valid = truth >= 0
                counts = torch.bincount(truth[valid]*size+predicted[valid], minlength=size**2)
                matrices[key] += counts.view(size,size)
    score = {}
    for key, matrix in matrices.items():
        expected = matrix.sum(1)
        mask = expected > 0
        if mask.any():
            counts = expected + matrix.sum(0)
            score[key] = float((2 * matrix.diag()[mask] / counts[mask]).mean())
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pretrained", type=Path)
    p.add_argument("--epochs", type=int, default=30, choices=range(1,31))
    p.add_argument("--samples-per-epoch", type=int)
    p.add_argument("--seed", type=int, default=16001)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    started = perf_counter()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.workers)
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    ds = Fixtures(a.dataset, a.seed)
    validation = Fixtures(a.validation, a.seed+1, "validation")
    if not ds.samples or not validation.samples or ds.seeds & validation.seeds:
        raise ValueError("Training and validation require nonempty disjoint fixtures")
    counts = ds.counts
    counts["occlusion"][2] = round(counts["occlusion"][0] * .08)
    model = Network(a.pretrained)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loader = DataLoader(ds, batch_size=128, sampler=WeightedRandomSampler(
        ds.weights, a.samples_per_epoch or len(ds), replacement=True))
    validation_loader = DataLoader(validation, batch_size=128)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs, eta_min=1e-6)
    log = []
    best, best_epoch = -1., 0
    for epoch in range(a.epochs):
        total = 0.
        model.train()
        for images, labels in loader:
            optimizer.zero_grad()
            outputs = model(images.float().div(255))
            losses = [loss_for(out, truth, key, counts[key]) for out, truth, key in zip(outputs, labels.T, HEADS)]
            used = [value * (2 if key in ("subject", "card_plant", "ladder", "protection") else 1)
                    for key, value in zip(HEADS, losses) if value is not None]
            loss = torch.stack(used).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        scores = validate(model, validation_loader)
        objective = sum(scores.values()) / len(scores)
        if objective > best:
            best, best_epoch = objective, epoch+1
            torch.save(model.state_dict(), a.output / "best.pt.tmp")
            (a.output / "best.pt.tmp").replace(a.output / "best.pt")
        log.append(dict(epoch=epoch+1, loss=total/len(loader), validation_macro_f1=scores,
                        validation_mean=objective, seconds=perf_counter()-started))
        checkpoint = a.output / "latest.pt.tmp"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1,
                        rng=torch.get_rng_state(), sampling_rng=ds.rng.getstate(), scheduler=scheduler.state_dict()),
                   checkpoint)
        checkpoint.replace(a.output / "latest.pt")
        atomic_json(a.output / "training.json", dict(samples=len(ds), seed=a.seed, epochs=log,
                    validation_samples=len(validation), best_epoch=best_epoch))
        print({k: log[-1][k] for k in ("epoch","loss","validation_mean","seconds")}, flush=True)
        if epoch+1-best_epoch >= 5:
            break
    model.load_state_dict(torch.load(a.output / "best.pt", weights_only=True, map_location="cpu"))
    model.eval()
    onnx_path = a.output / "model.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, 128, 128), onnx_path, opset_version=17,
                      input_names=["rgb"], output_names=list(HEADS),
                      dynamic_axes={"rgb": {0: "batch"}, **{key: {0: "batch"} for key in HEADS}},
                      dynamo=False)
    atomic_json(onnx_path.with_suffix(".json"), dict(heads=HEADS, counts=counts,
                losses={key: "bce" if key in BINARY else "ce" for key in HEADS},
                dataset=str(a.dataset.resolve()), truth_sha256=ds.truth_sha256, train_seeds=sorted(ds.seeds),
                pretrained_sha256=digest(a.pretrained) if a.pretrained else None,
                model_sha256=digest(onnx_path), seed=a.seed, epochs=len(log), best_epoch=best_epoch,
                validation_sha256=validation.truth_sha256, validation_seeds=sorted(validation.seeds),
                thresholds={key: .65 if key in ("subject", "card_plant") else .78 for key in HEADS}))


if __name__ == "__main__":
    main()
