"""V16.1 shared MobileNet, targeted dual crops, residual grid and optional GRU."""
import torch
from torch import nn

from .states import STATES
from .spatial_model import HEADS
from ..tools.train import Network

BINARY = {key for key, labels in HEADS.items() if labels == (False, True)}


class Encoder(Network):
    def __init__(self, initial=None):
        super().__init__()
        if initial:
            self.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
        del self.heads

    def forward(self, rgb):
        return self.pool(self.features((rgb-self.mean)/self.std)).flatten(1)


class Grid(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Linear(576, 128)
        self.context = nn.Linear(576, 128)
        self.fusion = nn.Sequential(nn.Linear(265, 128), nn.SiLU(), nn.Linear(128, 128))
        self.spatial = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
                                     nn.Conv2d(128, 128, 1))
        self.heads = nn.ModuleDict({key: nn.Linear(128, 1 if key in BINARY else len(labels))
                                    for key, labels in HEADS.items()})

    def forward(self, features, geometry):
        detail = self.detail(features[:, :, 0])
        context = self.context(features[:, :, 1])
        fused = self.fusion(torch.cat((detail, context, geometry), dim=-1))
        grid = fused.transpose(1, 2).reshape(-1, 128, 6, 9)
        spatial = (grid + self.spatial(grid)).flatten(2).transpose(1, 2)
        return tuple(head(spatial) for head in self.heads.values()) + (spatial,)


class SpatialNetwork(nn.Module):
    def __init__(self, initial=None):
        super().__init__()
        self.encoder = Encoder(initial)
        self.grid = Grid()

    def forward(self, tiles, geometry):
        features = self.encoder(tiles.reshape(-1, 3, 128, 128)).reshape(-1, 54, 2, 576)
        return self.grid(features, geometry)


class SpecialSequence(nn.Module):
    def __init__(self, states=STATES):
        super().__init__()
        self.gru = nn.GRU(130, 64, batch_first=True)
        self.classify = nn.Linear(192, len(states))

    def forward(self, features, delta, valid, current):
        hidden = current.new_zeros(1, current.shape[0], 64)
        for step in range(8):
            mask = valid[:, step].view(1, -1, 1)
            vector = torch.cat((features[:, step], delta[:, step, None], valid[:, step, None]), dim=1)
            _, updated = self.gru(vector.unsqueeze(1), hidden)
            hidden = torch.where(mask.bool(), updated, hidden)
        return self.classify(torch.cat((current, hidden[0]), dim=1))
