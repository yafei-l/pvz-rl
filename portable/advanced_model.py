"""Spatial actor-critic for the unchanged Pool Endless observation and action spaces."""

import torch
from torch import nn
from torch.nn import functional as F

from .ppo_model import ActorCritic
from .rl_env import COLS, DECK, ROWS


MODEL_VERSION = 2
WIDTH = 64
ENTITY = 48
THREAT = 16
SCORE = 24


class EntityAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(ENTITY)
        self.qkv = nn.Linear(ENTITY, 3 * ENTITY)
        self.attention_out = nn.Linear(ENTITY, ENTITY)
        self.feedforward = nn.Sequential(nn.LayerNorm(ENTITY), nn.Linear(ENTITY, 2 * ENTITY),
                                         nn.ReLU(), nn.Linear(2 * ENTITY, ENTITY))

    def forward(self, tokens, valid):
        batch, slots, _ = tokens.shape
        q, k, v = self.qkv(self.attention_norm(tokens)).reshape(batch, slots, 3, 4, ENTITY // 4).unbind(2)
        update = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                 attn_mask=valid[:, None, None, :])
        tokens = tokens + self.attention_out(update.transpose(1, 2).reshape(batch, slots, ENTITY))
        return (tokens + self.feedforward(tokens)) * valid[..., None]


class SpatialActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.plant = nn.Embedding(66, 8, padding_idx=0)
        self.plant_state = nn.Embedding(130, 4, padding_idx=0)
        self.bungee = nn.Embedding(18, 2, padding_idx=0)
        self.zombie = nn.Embedding(66, 8, padding_idx=0)
        self.phase = nn.Embedding(258, 6, padding_idx=0)
        self.mower_kind = nn.Embedding(18, 3, padding_idx=0)
        self.mower_state = nn.Embedding(18, 3, padding_idx=0)
        self.sun_motion = nn.Embedding(34, 3, padding_idx=0)
        self.entity_input = nn.Linear(30, ENTITY)
        self.attention = nn.ModuleList([EntityAttention(), EntityAttention()])
        self.null_entity = nn.Parameter(torch.zeros(1, 1, ENTITY))
        self.threat = nn.Linear(ENTITY, THREAT)
        self.board_input = nn.Conv2d(3 * 26 + 2 * (THREAT + 1) + 9 + 3, WIDTH, 1)
        self.board_residual = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.ReLU(),
                                            nn.Conv2d(WIDTH, WIDTH, 1))
        self.card = nn.Sequential(nn.Linear(4 + 2 * 8 + 9, 32), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(2 * WIDTH + THREAT + 32 + 9 + 8, 96), nn.ReLU(),
                                  nn.Linear(96, WIDTH), nn.ReLU())
        self.cell_score = nn.Linear(WIDTH, SCORE)
        self.card_score = nn.Linear(32, SCORE)
        self.global_score = nn.Linear(WIDTH, SCORE)
        self.score = nn.Linear(SCORE, 1)
        self.wait = nn.Linear(WIDTH, 1)
        self.value = nn.Sequential(nn.Linear(WIDTH, 64), nn.ReLU(), nn.Linear(64, 1))
        # Zombie left edges are splatted around plant-cell centers.
        self.register_buffer("cell_x", 80. * torch.arange(COLS) + 80., persistent=False)
        row, col = torch.meshgrid(torch.linspace(-1, 1, ROWS), torch.linspace(-1, 1, COLS), indexing="ij")
        self.register_buffer("coordinates", torch.stack((row, col), dim=-1), persistent=False)
        nn.init.normal_(self.score.weight, std=.02)
        nn.init.zeros_(self.score.bias)
        nn.init.normal_(self.wait.weight, std=.02)
        nn.init.zeros_(self.wait.bias)

    def threats(self, obs):
        mask = obs["zombie_mask"].bool()
        positions = torch.arange(mask.shape[1], device=mask.device)
        length = int((mask * (positions + 1)).max().item())
        z = obs["zombies"][:, :length]
        codes = obs["zombie_codes"][:, :length]
        mask = mask[:, :length]
        embed = ActorCritic.embed
        tokens = self.entity_input(torch.cat((z, embed(self.zombie, codes[..., 0]),
                                               embed(self.phase, codes[..., 1])), dim=-1))
        tokens = torch.cat((self.null_entity.expand(len(mask), -1, -1), tokens * mask[..., None]), dim=1)
        valid = F.pad(mask, (1, 0), value=True)
        for layer in self.attention:
            tokens = layer(tokens, valid)

        # Keep other valid entities available in Attention, but pool active hostiles as threats.
        features = self.threat(tokens[:, 1:])
        hostile = mask & ~z[..., 9].bool() & ~z[..., 11].bool()
        rows = (z[..., 0] * (ROWS - 1)).round().long().clamp(0, ROWS - 1)
        lanes = (F.one_hot(rows, ROWS).transpose(1, 2) * hostile[:, None]).to(z.dtype)
        x = (z[..., 1] * 1250 - 250).clamp(float(self.cell_x[0]), float(self.cell_x[-1]))
        columns = (1 - (x[..., None] - self.cell_x).abs() / 80).clamp_min(0)
        cell_weights = (lanes[..., None] * columns[:, None]).transpose(2, 3).flatten(1, 2)

        lane_count = lanes.sum(-1, keepdim=True)
        cell_count = cell_weights.sum(-1, keepdim=True)
        lane = torch.cat((lanes @ features / lane_count.clamp_min(1), lane_count / (lane_count + 4)), -1)
        cell = torch.cat((cell_weights @ features / cell_count.clamp_min(1), cell_count / (cell_count + 2)), -1)
        pooled = (features * hostile[..., None]).sum(1) / hostile.sum(1, keepdim=True).clamp_min(1)
        return lane, cell.reshape(len(mask), ROWS, COLS, THREAT + 1), pooled

    def forward(self, obs):
        embed = ActorCritic.embed
        pc = obs["plant_codes"]
        plants = torch.cat((obs["plants"], embed(self.plant, pc[..., 0]), embed(self.plant, pc[..., 1]),
                            embed(self.plant_state, pc[..., 2]), embed(self.bungee, pc[..., 3])), dim=-1)
        plants = (plants * obs["plants"][..., :1]).flatten(-2)
        mc = obs["mower_codes"]
        mower = torch.cat((obs["mowers"], embed(self.mower_kind, mc[..., 0]),
                           embed(self.mower_state, mc[..., 1])), -1) * obs["mowers"][..., :1]
        lane, cell, enemy_pool = self.threats(obs)
        terrain = torch.cat((obs["pool_rows"][..., None], mower, lane), -1)
        position = self.coordinates.expand(len(plants), -1, -1, -1)
        board = torch.cat((plants, cell, terrain[:, :, None].expand(-1, -1, COLS, -1), position), -1)
        h = self.board_input(board.permute(0, 3, 1, 2)).relu()
        h = (h + self.board_residual(h)).relu()

        global_obs = obs["global"]
        cards = self.card(torch.cat((obs["cards"], embed(self.plant, obs["card_codes"]).flatten(-2),
                                     global_obs[:, None].expand(-1, len(DECK), -1)), -1))
        sun_mask = obs["sun_mask"][..., None]
        sun_count = sun_mask.sum(1)
        sunlight = torch.cat((obs["sun"], embed(self.sun_motion, obs["sun_motion"])), -1)
        sun_pool = (sunlight * sun_mask).sum(1) / sun_count.clamp_min(1)
        fused = self.fuse(torch.cat((h.mean((2, 3)), h.amax((2, 3)), enemy_pool, cards.mean(1), global_obs,
                                     sun_pool, sun_count / (sun_count + 8)), -1))
        cell_scores = self.cell_score(h.permute(0, 2, 3, 1))[:, None]
        card_scores = self.card_score(cards)[:, :, None, None]
        context = self.global_score(fused)[:, None, None, None]
        planting = self.score((cell_scores + card_scores + context).relu()).flatten(1)
        return torch.cat((self.wait(fused), planting), -1), self.value(fused).squeeze(-1)
