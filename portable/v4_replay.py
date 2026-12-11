"""Lossless trajectory shards with shared observations and battle-only sampling."""

from collections import Counter, OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .experiment_storage import sha256
from .storage import atomic_json, file_lock, read_json, safe_path
from .v3_env import ACTIONS, N_ACTIONS, PHASES


FORMAT = "pool-v3-replay-v1"
META_DTYPE = np.dtype([
    ("episode", "u4"), ("stage", "u2"), ("flags", "u2"), ("battle_tick", "u8"),
    ("phase", "u1"), ("action", "u2"), ("semantic", "i2", (6,)),
    ("source", "U24"), ("frames", "u4"), ("ticks", "u2"), ("reward", "f4"),
    ("reward_parts", "f4", (3,)), ("terminated", "?"), ("truncated", "?"),
    ("state", "u4"), ("next", "u4"),
])
class SparseRows:
    """Keep exact active entries and reconstruct padded rows for selected states."""

    def __init__(self, arrays, active, fills):
        self.shape = active.shape
        width = int(np.prod(active.shape[1:]))
        indices, positions = np.nonzero(active.reshape(len(active), width))
        self.position = positions.astype(np.uint16)
        self.offset = np.r_[0, np.cumsum(np.bincount(indices, minlength=len(active)))]
        self.data = {}
        for key, value in arrays.items():
            tail = value.shape[active.ndim:]
            self.data[key] = (value.reshape(len(active), width, *tail)[indices, positions], fills[key])
        self.bytes = self.offset.nbytes + self.position.nbytes + sum(v.nbytes for v, _ in self.data.values())

    def take(self, indices):
        offsets = self.offset[indices]
        counts = self.offset[indices + 1] - offsets
        batch = np.repeat(np.arange(len(indices)), counts)
        entries = np.arange(len(batch)) + np.repeat(offsets - (counts.cumsum() - counts), counts)
        positions = self.position[entries]
        width = int(np.prod(self.shape[1:]))
        result = {}
        for key, (data, fill) in self.data.items():
            value = np.full((len(indices), width, *data.shape[1:]), fill, dtype=data.dtype)
            value[batch, positions] = data[entries]
            result[key] = value.reshape(len(indices), *self.shape[1:], *data.shape[1:])
        return result


class ReplayWriter:
    """One writer owns a pool. Retention advances references to whole shards."""

    def __init__(self, root, capacity, max_bytes, shard_rows=8192, *, append=False):
        self.root = Path(root)
        self.capacity, self.max_bytes, self.shard_rows = capacity, max_bytes, shard_rows
        self.manifest = self.root / "manifest.json"
        self.root.mkdir(parents=True, exist_ok=append)
        self.data = read_json(self.manifest) if append else {
            "format": FORMAT, "shards": [], "next_shard": 0, "capacity": capacity,
            "max_bytes": max_bytes, "retired": [],
        }
        if (self.data["format"], self.data["capacity"], self.data["max_bytes"]) != (FORMAT, capacity, max_bytes):
            raise ValueError("Replay format or capacity changed")
        self.episodes = []
        self.rows = 0
        self.known_episodes = {i for shard in (*self.data["shards"], *self.data["retired"])
                               for i in shard["episodes"]}

    def add(self, trajectory, episode):
        number = episode["seed"]
        if not trajectory or number in self.known_episodes:
            raise ValueError(f"Empty or duplicate trajectory for {number}")
        if not (trajectory[-1].terminated or trajectory[-1].truncated):
            raise ValueError("Episode must end at a recorded boundary")
        self.known_episodes.add(number)
        self.episodes.append((trajectory, episode))
        self.rows += len(trajectory)
        if self.rows >= self.shard_rows:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        with file_lock(safe_path(self.root, self.root / ".writer.lock"), wait=True):
            if self.manifest.exists() and read_json(self.manifest)["next_shard"] != self.data["next_shard"]:
                raise RuntimeError("The replay advanced under another writer; reopen it before appending")
            self._flush()

    def _flush(self):
        meta = np.empty(self.rows, META_DTYPE)
        states, masks, episode_info = [], [], []
        position = 0
        for trajectory, episode in self.episodes:
            episode_info.append(episode)
            states.append(trajectory[0].state)
            masks.append(trajectory[0].action_mask)
            for t in trajectory:
                start = len(states) - 1
                if states[-1] is not t.state or masks[-1] is not t.action_mask:
                    raise ValueError("Non-contiguous trajectory observation")
                states.append(t.next_state)
                masks.append(t.next_action_mask)
                semantic = list(ACTIONS[t.action].vector())
                if ACTIONS[t.action].kind == "plant":
                    semantic[4:] = map(int, t.state["card_codes"][semantic[1]])
                meta[position] = (episode["seed"], t.stage, t.flags, t.battle_tick, PHASES.index(t.phase),
                                  t.action, semantic, t.policy_source, t.elapsed_frames, t.ticks, t.reward,
                                  t.reward_parts, t.terminated, t.truncated, start, start + 1)
                position += 1
        arrays = {key: np.stack([state[key] for state in states]) for key in states[0]}
        for key, value in arrays.items():
            if value.dtype == np.int32 and value.min() >= -32768 and value.max() <= 32767:
                arrays[key] = value.astype(np.int16)
        arrays.update(meta=meta, mask=np.packbits(np.stack(masks), axis=1))
        Shard(arrays).validate()
        serial = self.data["next_shard"]
        destination = self.root / f"shard-{serial:06d}.npz"
        while destination.exists():
            serial += 1
            destination = self.root / f"shard-{serial:06d}.npz"
        with NamedTemporaryFile(dir=self.root, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, **arrays)
                stream.close()
                growth = temporary.stat().st_size
                if self.rows > self.capacity or growth > self.max_bytes:
                    raise ValueError("One shard exceeds the entire replay budget")
                physical = sum(safe_path(self.root, path).stat().st_size for path in self.root.glob("shard-*.npz"))
                if physical + growth > self.max_bytes:
                    raise OSError("Replay disk budget exhausted; historical shards require explicit archival or removal")
                digest = sha256(temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        entry = dict(file=destination.name, sha256=digest, rows=self.rows, bytes=growth,
                     array_bytes=sum(v.nbytes for v in arrays.values()),
                     episodes=[e["seed"] for e in episode_info], games=episode_info)
        data = {**self.data, "shards": [*self.data["shards"], entry],
                "retired": list(self.data["retired"]), "next_shard": serial + 1}
        while sum(s["rows"] for s in data["shards"]) > self.capacity:
            data["retired"].append(data["shards"].pop(0))
        atomic_json(self.manifest, data)
        self.data = data
        self.rows = 0
        self.episodes.clear()


class Shard:
    def __init__(self, arrays):
        self.meta = arrays["meta"]
        self.mask = np.unpackbits(arrays["mask"], axis=1, count=N_ACTIONS).astype(bool)
        self.obs = {k: v for k, v in arrays.items() if k not in ("meta", "mask")}
        self.memory = self.mask.nbytes + self.meta.nbytes + sum(v.nbytes for v in self.obs.values())
        m = self.meta
        self.battle = np.flatnonzero(m["phase"] == PHASES.index("battle"))
        # Endpoints point through chooser rows within the episode to the next combat
        # observation. Zero-frame chooser actions have no value-network loss.
        self.end = np.arange(len(m))
        for i in range(len(m) - 2, -1, -1):
            if (not (m[i]["terminated"] or m[i]["truncated"]) and m[i]["episode"] == m[i + 1]["episode"]
                    and m[i + 1]["phase"] == PHASES.index("choose_cards")):
                self.end[i] = self.end[i + 1]
        self.next_battle = self.end + 1
        available = (self.obs["global"][m["next"][self.end], 6] == 1) | m["terminated"][self.end]
        self.battle = self.battle[available[self.battle]]
        self.trainable = np.zeros(len(m), dtype=bool)
        self.trainable[self.battle] = True

    def compact(self):
        self.sparse = []
        for keys, active in (
            ({"plant_codes": -1, "plants": 0}, self.obs["plant_codes"][..., 0] >= 0),
            ({"zombie_codes": -1, "zombies": 0}, self.obs["zombie_mask"].astype(bool)),
            ({"sun_motion": -1, "sun": 0}, self.obs["sun_mask"].astype(bool)),
        ):
            self.sparse.append(SparseRows({k: self.obs.pop(k) for k in keys}, active, keys))
        self.memory = (self.mask.nbytes + self.meta.nbytes + sum(v.nbytes for v in self.obs.values())
                       + sum(x.bytes for x in self.sparse))

    def validate(self):
        m = self.meta
        if m.dtype != META_DTYPE or len(m) == 0 or any(len(a) != len(self.mask) for a in self.obs.values()):
            raise ValueError("Invalid replay array schema")
        if not np.all(self.mask[m["state"], m["action"]]):
            raise ValueError("Illegal recorded action")
        if not np.allclose(m["reward"], m["reward_parts"].sum(1)):
            raise ValueError("Reward components do not match total")
        if np.any(m["terminated"] & m["truncated"]) or not np.array_equal(
                self.mask[m["next"]].any(1), ~m["terminated"]):
            raise ValueError("Invalid terminal or live mask")
        if not np.all(m["state"] + 1 == m["next"]):
            raise ValueError("Invalid state references")
        live = m["episode"][1:] == m["episode"][:-1]
        if (not np.array_equal(live, ~(m["terminated"] | m["truncated"])[:-1])
                or not (m[-1]["terminated"] or m[-1]["truncated"])):
            raise ValueError("Invalid game boundary")
        if (not np.array_equal(m["state"][1:][live], m["next"][:-1][live]) or
                not np.array_equal(m["battle_tick"][1:][live], (m["battle_tick"] + m["frames"])[:-1][live])):
            raise ValueError("Disconnected trajectory")
        for action in np.unique(m["action"]):
            rows = m[m["action"] == action]
            vector = ACTIONS[action].vector()
            if not np.all(rows["semantic"][:, :4] == vector[:4]):
                raise ValueError("Action semantics differ from the action table")
            expected = (self.obs["card_codes"][rows["state"], vector[1]]
                        if ACTIONS[action].kind == "plant" else vector[4:])
            if not np.all(rows["semantic"][:, 4:] == expected):
                raise ValueError("Recorded plant identity differs from the observed card slot")

    def observation(self, indices):
        result = {k: v[indices] for k, v in self.obs.items()}
        for stream in self.sparse:
            result.update(stream.take(indices))
        return result

    def transitions(self, indices, gamma):
        reward, discount, following = self.effects(indices, gamma)
        current = self.meta[indices]
        start, after = current["state"], following["next"]
        return dict(obs=self.observation(start), next_obs=self.observation(after), mask=self.mask[start],
                    next_mask=self.mask[after], action=current["action"].astype(np.int64),
                    reward=reward, discount=discount, terminated=following["terminated"],
                    truncated=following["truncated"])

    def effects(self, indices, gamma):
        m = self.meta
        end = self.end[indices]
        current, following = m[indices], m[end]
        # All full forced intervals precede the flag or terminal boundary.
        ticks = current["ticks"].astype(np.int64) - 1
        prefix = np.power(gamma, ticks)
        survival = .001 * ((1 - prefix) / (1 - gamma) if gamma < 1 else ticks)
        reward = survival + prefix * (current["reward"] - .001 * ticks)
        frames = (following["battle_tick"] + following["frames"] - current["battle_tick"]).astype(np.float64)
        has_chooser = end != indices
        if has_chooser.any():
            elapsed = current["frames"][has_chooser]
            reward[has_chooser] += gamma ** (elapsed / 50.) * (
                frames[has_chooser] - elapsed) * .00002
        return reward.astype(np.float32), (gamma ** (frames / 50.)).astype(np.float32), following


class Replay:
    """Random reads, shuffle by source/phase, and optional priority updates.

    Draw a shard proportional to its eligible population and sample within it.
    A batch has uniform transition marginals when sampling is unstratified.
    """

    def __init__(self, root, cache_bytes=1536 << 20, *, verify=True):
        self.root = Path(root)
        self.manifest = read_json(self.root / "manifest.json")
        if self.manifest["format"] != FORMAT:
            raise ValueError("Incompatible replay manifest")
        self.cache_bytes, self.cache = cache_bytes, OrderedDict()
        self.weights = []
        self.priority = {}
        for s, entry in enumerate(self.manifest["shards"]):
            shard = self.load(s, verify=verify)
            self.weights.append(len(shard.battle))
            if entry["rows"] != len(shard.meta):
                raise ValueError("Replay manifest row count mismatch")
        self.count = sum(self.weights)
        self.weights = np.asarray(self.weights) / max(1, self.count)
        if not self.count:
            raise ValueError("Replay contains no valid battle transitions")
        self.memory = sum(s.memory for s in self.cache.values())

    def load(self, s, *, verify=False):
        if s in self.cache:
            self.cache.move_to_end(s)
            return self.cache[s]
        entry = self.manifest["shards"][s]
        path = safe_path(self.root, self.root / entry["file"])
        if verify and sha256(path) != entry["sha256"]:
            raise ValueError(f"Replay checksum mismatch: {path}")
        with np.load(path, allow_pickle=False) as archive:
            shard = Shard(dict(archive))
        if verify:
            shard.validate()
        shard.compact()
        self.cache[s] = shard
        while len(self.cache) > 1 and sum(x.memory for x in self.cache.values()) > self.cache_bytes:
            self.cache.popitem(last=False)
        return shard

    def sample(self, rng, batch, *, stratified=False, prioritized=False):
        s = int(rng.choice(len(self.weights), p=self.weights))
        shard = self.load(s)
        indices = shard.battle
        probabilities = None
        if stratified:
            m = shard.meta[indices]
            keys = np.char.add(m["source"], np.minimum(m["flags"] // 2, 5).astype("U1"))
            _, group, count = np.unique(keys, return_inverse=True, return_counts=True)
            probabilities = 1. / count[group]
        if prioritized:
            values = self.priority.setdefault(s, np.ones(len(shard.meta), np.float32))[indices]
            probabilities = values if probabilities is None else probabilities * values
        if probabilities is not None:
            probabilities = probabilities / probabilities.sum()
        return s, shard, rng.choice(indices, size=batch, p=probabilities)

    def random_batch(self, rng, batch, gamma):
        """Uniform independent draws across all eligible transitions."""
        shard_ids = rng.choice(len(self.weights), size=batch, p=self.weights)
        blocks = []
        for s in np.unique(shard_ids):
            positions = np.flatnonzero(shard_ids == s)
            shard = self.load(int(s))
            indices = rng.choice(shard.battle, size=len(positions))
            blocks.append((positions, shard.transitions(indices, gamma)))
        order = np.concatenate([positions for positions, _ in blocks]).argsort()
        merged = {}
        for key, first in blocks[0][1].items():
            if isinstance(first, dict):
                merged[key] = {field: np.concatenate([block[key][field] for _, block in blocks])[order]
                               for field in first}
            else:
                merged[key] = np.concatenate([block[key] for _, block in blocks])[order]
        return merged

    def update_priorities(self, s, indices, errors, alpha=.6):
        shard = self.load(s)
        weights = self.priority.setdefault(s, np.ones(len(shard.meta), np.float32))
        weights[indices] = (np.abs(errors) + .001) ** alpha

    def coverage(self):
        from .pool import Seed
        from .v4_policy import DAMAGE

        metrics, stages, flag_bands = Counter(), Counter(), Counter()
        for index in range(len(self.weights)):
            shard = self.load(index)
            rows = shard.meta[shard.battle]
            for phase, count in zip(*np.unique(rows["stage"], return_counts=True)):
                stages[str(phase)] += int(count)
            bands = np.select([rows["flags"] == 0, rows["flags"] == 1, rows["flags"] >= 10],
                              ["0", "1", "10+"],
                              default=np.take(["0–1", "2–3", "4–5", "6–7", "8–9", "10+"],
                                              np.minimum(rows["flags"] // 2, 5)))
            for band, count in zip(*np.unique(bands, return_counts=True)):
                flag_bands[str(band)] += int(count)
            for block in np.array_split(rows, max(1, (len(rows) + 255) // 256)):
                current = shard.observation(block["state"])
                after = shard.observation(block["next"])
                plant_codes = current["plant_codes"]
                plant = np.where(plant_codes[..., 0] == Seed.IMITATER, plant_codes[..., 1], plant_codes[..., 0])
                economy = np.isin(plant, (Seed.SUNFLOWER, Seed.TWINSUNFLOWER, Seed.SUNSHROOM)).sum((1, 2, 3))
                fire = (np.isin(plant, tuple(DAMAGE)) & (current["plants"][..., 2] == 0)).any((2, 3)).sum(1)
                zombie = current["zombies"]
                hostile = current["zombie_mask"].astype(bool) & (zombie[..., 9] == 0) & (zombie[..., 11] == 0)
                lanes = np.rint(zombie[..., 0] * 5).astype(np.int8)
                active_lanes = np.stack([(hostile & (lanes == lane)).any(1) for lane in range(6)]).sum(0)
                population = (plant >= 0).sum((1, 2, 3))
                next_population = (after["plant_codes"][..., 0] >= 0).sum((1, 2, 3))
                metrics["economy_at_least_four"] += int((economy >= 4).sum())
                metrics["continuous_fire_at_least_four_lanes"] += int((fire >= 4).sum())
                metrics["twelve_hostiles_four_lanes"] += int(((active_lanes >= 4) & (hostile.sum(1) >= 12)).sum())
                metrics["board_plant_layers_lost_on_wait"] += int(
                    ((block["action"] == 0) & (next_population < population)).sum())
        return dict(stages=dict(stages), flag_bands=dict(flag_bands), context=dict(metrics),
                    cache_bytes=self.memory, eligible_battle=self.count)


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = Replay(args.replay).coverage()
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        atomic_json(args.output, data)
    print(json.dumps(data, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
