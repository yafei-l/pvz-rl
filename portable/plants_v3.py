"""Static plant mechanics from the pinned engine, separate from episode state."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .pool import Seed


CATALOG = Path(__file__).resolve().parents[1] / "configs" / "plants-v3.json"


@lru_cache(maxsize=1)
def catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    if data["version"] != 3 or [plant["key"] for plant in data["plants"]] != [seed.name for seed in Seed]:
        raise ValueError("V3 plant catalog disagrees with engine IDs")
    return tuple(data["plants"])


def plant_attributes(seed, imitates=None):
    """Resolve the card and effective plant without dropping the Imitater identity."""
    if not 0 <= seed < len(Seed):
        raise ValueError("Invalid plant")
    card = catalog()[seed]
    if seed == Seed.IMITATER:
        if imitates is None:
            return card, None
        if not 0 <= imitates < Seed.GATLINGPEA:
            raise ValueError("Imitater requires a base plant")
        return card, catalog()[imitates]
    return card, card


def attribute_matrix():
    plants = catalog()
    flags = sorted({flag for plant in plants for flag in plant["flags"]})
    fields = ("category", "terrain", "support", "projectile", "direction", "range_kind", "mechanism")
    categories = [sorted({plant[key] for plant in plants if plant[key] is not None}) for key in fields]
    vectors = [[0.] * 0]
    for p in plants:
        numbers = [(p[key], scale) for key, scale in (("cost", 500), ("refresh_ticks", 5000),
                   ("max_hp", 8000), ("cells", 2), ("launch_base_ticks", 2500))]
        damage = p["direct_damage"]
        numbers.append((max(damage) if isinstance(damage, list) else damage, 100))
        needs = p["prerequisite"]
        requisite = needs if isinstance(needs, list) else [needs]
        vectors.append([*(float(value or 0) / scale for value, scale in numbers),
                        *(float(value is not None) for value, _ in numbers),
                        float(p["dynamic_price"]), *(float(flag in p["flags"]) for flag in flags),
                        *(float(p[key] == value) for key, values in zip(fields, categories)
                          for value in [None, *values]),
                        *(float(i in requisite) for i in range(49)),
                        *(float(needs == rule) for rule in ("gravestone", "asleep_plant", "imitated_base"))])
    vectors[0] = [0.] * len(vectors[1])
    return np.asarray(vectors, np.float32)
