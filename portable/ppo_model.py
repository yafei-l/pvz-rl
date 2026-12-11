"""Shared observation encoder and masked actor-critic for Pool Endless v1."""

import torch
from torch import nn
from torch.distributions import Categorical

from .rl_env import COLS, N_ACTIONS, ROWS


MODEL_VERSION = 1
FEATURES = 3407


def cpu_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def decode_action(action):
    if not action:
        return None
    slot, cell = divmod(int(action) - 1, ROWS * COLS)
    row, col = divmod(cell, COLS)
    return {"type": "plant", "slot": slot, "row": row, "col": col}


def batch_observation(obs):
    """Add a batch axis without copying a single environment observation."""
    return {name: torch.from_numpy(tensor[None]) for name, tensor in obs.items()}


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.plant_kind = nn.Embedding(66, 4, padding_idx=0)
        self.plant_state = nn.Embedding(130, 4, padding_idx=0)
        self.bungee_state = nn.Embedding(18, 2, padding_idx=0)
        self.zombie_kind = nn.Embedding(66, 4, padding_idx=0)
        self.zombie_phase = nn.Embedding(258, 4, padding_idx=0)
        self.sun_motion = nn.Embedding(34, 3, padding_idx=0)
        self.mower_kind = nn.Embedding(18, 3, padding_idx=0)
        self.mower_state = nn.Embedding(18, 3, padding_idx=0)
        self.trunk = nn.Sequential(nn.Linear(FEATURES, 192), nn.Tanh(),
                                   nn.Linear(192, 128), nn.Tanh())
        self.actor = nn.Linear(128, N_ACTIONS)
        self.critic = nn.Linear(128, 1)
        for layer in (self.trunk[0], self.trunk[2], self.actor, self.critic):
            gain = .01 if layer is self.actor else 1. if layer is self.critic else 2 ** .5
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def embed(table, codes):
        """Use index 0 for missing data and the final index for unknown codes."""
        return table(codes.clamp(-1, table.num_embeddings - 2) + 1)

    def encode(self, obs):
        plant_codes = obs["plant_codes"]
        plants = torch.cat((
            obs["plants"], self.embed(self.plant_kind, plant_codes[..., 0]),
            self.embed(self.plant_kind, plant_codes[..., 1]),
            self.embed(self.plant_state, plant_codes[..., 2]),
            self.embed(self.bungee_state, plant_codes[..., 3]),
        ), dim=-1) * obs["plants"][..., :1]
        cards = torch.cat((obs["cards"], self.embed(self.plant_kind, obs["card_codes"]).flatten(-2)), dim=-1)
        mowers = torch.cat((
            obs["mowers"], self.embed(self.mower_kind, obs["mower_codes"][..., 0]),
            self.embed(self.mower_state, obs["mower_codes"][..., 1]),
        ), dim=-1) * obs["mowers"][..., :1]

        zombies = obs["zombies"]
        zombie_features = torch.cat((
            zombies, self.embed(self.zombie_kind, obs["zombie_codes"][..., 0]),
            self.embed(self.zombie_phase, obs["zombie_codes"][..., 1]),
        ), dim=-1)
        rows = (zombies[..., 0] * (ROWS - 1)).round().to(torch.int64)
        lanes = (torch.arange(ROWS, device=rows.device)[None, :, None] == rows[:, None, :])
        lanes = lanes & obs["zombie_mask"][:, None, :].bool()
        count = lanes.sum(dim=-1, keepdim=True)
        zombie_mean = lanes.float() @ zombie_features / count.clamp_min(1)
        # Prefer the nearest active hostile. Entity order already breaks equal-x ties.
        rank = zombies[..., 1] + 2 * (zombies[..., 9].bool() | zombies[..., 11].bool())
        nearest = rank[:, None, :].masked_fill(~lanes, float("inf")).argmin(dim=-1)
        zombie_nearest = zombie_features.gather(1, nearest[..., None].expand(-1, -1, zombie_features.shape[-1]))
        zombie_nearest = zombie_nearest * (count > 0)
        zombie_lanes = torch.cat((count / (count + 8), zombie_nearest, zombie_mean), dim=-1)

        sun_mask = obs["sun_mask"][..., None]
        sun_count = sun_mask.sum(dim=1)
        sunlight = torch.cat((obs["sun"], self.embed(self.sun_motion, obs["sun_motion"])), dim=-1)
        sun_mean = (sunlight * sun_mask).sum(dim=1) / sun_count.clamp_min(1)
        flat = [array.flatten(1) for array in (plants, zombie_lanes, cards, mowers)]
        return torch.cat((*flat, sun_count / (sun_count + 8), sun_mean, obs["pool_rows"], obs["global"]), dim=-1)

    def forward(self, obs):
        hidden = self.trunk(self.encode(obs))
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def masked_distribution(logits, mask):
    """The caller supplies the mask from the observation used to produce logits."""
    return Categorical(logits=logits.masked_fill(~mask.bool(), -torch.inf))


@torch.no_grad()
def choose_action(model, obs, mask, *, greedy=False, generator=None):
    if not mask.any():
        raise ValueError("A live policy decision requires a legal action")
    logits, value = model(batch_observation(obs))
    distribution = masked_distribution(logits, torch.from_numpy(mask)[None])
    if greedy:
        action = distribution.logits.argmax(dim=-1)
    elif generator is None:
        action = distribution.sample()
    else:
        action = torch.multinomial(distribution.probs, 1, generator=generator).squeeze(-1)
    return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())


def load_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("model_version") != MODEL_VERSION:
        raise ValueError("Checkpoint model is incompatible with Pool Endless PPO v1")
    return data


def load_model(path, *, checkpoint=None):
    data = torch.load(path, map_location="cpu", weights_only=True) if checkpoint is None else checkpoint
    if data.get("model_version") == MODEL_VERSION:
        model = ActorCritic()
    else:
        from .advanced_model import MODEL_VERSION as SPATIAL_VERSION, SpatialActorCritic

        if data.get("model_version") != SPATIAL_VERSION:
            raise ValueError("Unsupported Pool Endless model version")
        model = SpatialActorCritic()
    model.load_state_dict(data["model"])
    return model.eval()


class StudioPPO:
    """Adapt the existing workbench state to the training observation."""

    @staticmethod
    def read_checkpoint(path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(data, dict) or not isinstance(data.get('model'), dict):
            raise ValueError('无效的模型权重文件')
        return data

    def __init__(self, path, seed, greedy=True, *, checkpoint=None):
        self.model = load_model(path, checkpoint=checkpoint)
        self.greedy = greedy
        self.seed = seed
        self.reset()

    def reset(self):
        self.steps = 0
        self.generator = torch.Generator().manual_seed(self.seed + 2**32)

    def __call__(self, state):
        from .rl_env import DECK, _encode, action_mask

        if state["phase"] == "choose_cards":
            return {"type": "choose_cards", "cards": DECK}
        if state["phase"] != "battle":
            return None
        if tuple(card["type"] for card in state["board"]["cards"]) != DECK:
            raise ValueError("PPO 需要固定卡组。请在策略模式下重置对局。")
        obs, _ = _encode(state, self.steps)
        action, _, _ = choose_action(self.model, obs, action_mask(state), greedy=self.greedy, generator=self.generator)
        self.steps += 1
        return decode_action(action)
