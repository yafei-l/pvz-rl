"""Source-backed V6 knowledge and derived facts from the public board snapshot."""

from collections import defaultdict
from dataclasses import dataclass

from .plants_v3 import catalog
from .pool import Seed as S
from .v3_env import COLS, ROWS
from .zombie_types import Zombie


@dataclass(frozen=True)
class ZombieKnowledge:
    mechanism: str
    responses: tuple = ()


# Zombie.cpp gZombieDefs and the corresponding Update* routines.
# Responses are tactical candidates, conditional on range, phase and terrain.
ZOMBIES = dict(zip(Zombie, (
    ZombieKnowledge("walk_and_bite"),
    ZombieKnowledge("flag_wave_leader"),
    ZombieKnowledge("cone_helmet"),
    ZombieKnowledge("first_vault", (S.TALLNUT,)),
    ZombieKnowledge("metal_bucket", (S.MAGNETSHROOM,)),
    ZombieKnowledge("speeds_up_after_losing_newspaper"),
    ZombieKnowledge("metal_screen_shield", (S.FUMESHROOM, S.MAGNETSHROOM, S.MELONPULT)),
    ZombieKnowledge("fast_metal_helmet", (S.MAGNETSHROOM, S.WINTERMELON)),
    ZombieKnowledge("summons_backup_dancers", (S.MELONPULT, S.CHERRYBOMB)),
    ZombieKnowledge("dancer_backup"),
    ZombieKnowledge("uses_pool_rows"),
    ZombieKnowledge("dives_until_feeding", (S.TANGLEKELP, S.MELONPULT)),
    ZombieKnowledge("crushes_and_leaves_ice", (S.SPIKEWEED, S.SPIKEROCK, S.JALAPENO)),
    ZombieKnowledge("team_slides_on_ice", (S.JALAPENO, S.CHERRYBOMB)),
    ZombieKnowledge("first_water_vault", (S.TALLNUT, S.TANGLEKELP)),
    ZombieKnowledge("local_explosion", (S.SQUASH, S.CHERRYBOMB)),
    ZombieKnowledge("airborne_bypasses_ordinary_fire", (S.BLOVER, S.CATTAIL, S.CACTUS)),
    ZombieKnowledge("tunnels_then_attacks_from_behind", (S.SPLITPEA, S.MAGNETSHROOM, S.GLOOMSHROOM)),
    ZombieKnowledge("repeated_pogo_vault", (S.TALLNUT, S.MAGNETSHROOM)),
    ZombieKnowledge("may_retreat"),
    ZombieKnowledge("descends_and_steals", (S.UMBRELLA,)),
    ZombieKnowledge("leaves_ladder_on_barrier", (S.MAGNETSHROOM,)),
    ZombieKnowledge("throws_basketballs_then_advances", (S.UMBRELLA, S.SPIKEROCK)),
    ZombieKnowledge("smash_and_throw_imp", (S.CHERRYBOMB, S.COBCANNON, S.WINTERMELON)),
    ZombieKnowledge("can_land_behind_defense", (S.GLOOMSHROOM, S.PUMPKINSHELL)),
    ZombieKnowledge("boss_special_attacks", (S.ICESHROOM, S.JALAPENO)),
    ZombieKnowledge("minigame_pea_shooter"),
    ZombieKnowledge("minigame_wallnut_armor"),
    ZombieKnowledge("minigame_jalapeno_explosion"),
    ZombieKnowledge("minigame_gatling_shooter"),
    ZombieKnowledge("minigame_squash_attack"),
    ZombieKnowledge("minigame_tallnut_armor"),
    ZombieKnowledge("high_hp_smash_and_throw_imp", (S.CHERRYBOMB, S.COBCANNON, S.WINTERMELON)),
), strict=True))

PLANTS = catalog()
FLAGS = tuple(frozenset(p["flags"]) for p in PLANTS)
UPGRADES = {S(p["id"]): tuple(S(v) for v in (p["prerequisite"] if isinstance(p["prerequisite"], list)
                                             else [p["prerequisite"]]))
            for p in PLANTS if p["category"] == "upgrade"}
BASE = frozenset((S.LILYPAD, S.FLOWERPOT))
NATURAL_WATER = frozenset((S.LILYPAD, S.TANGLEKELP, S.SEASHROOM, S.CATTAIL))
INTERACTIONS = {
    "daylight": ("nocturnal plants start asleep", "coffee only targets a sleeping subject",
                 "sun production from the sky depends on stage"),
    "upgrade": ("predecessor consumed", "endless surcharge uses current copies",
                "gloom can inherit wake state", "cob needs adjacent kernels in the same row"),
    "layers": ("lily or pot supports subject", "pumpkin intercepts bites",
               "pumpkin cannot enclose cob", "umbrella deflects bungees and basketballs nearby"),
    "projectile": ("torchwood converts compatible peas", "ice pea loses chill at torchwood",
                   "gloom hits locally around itself", "cattail can attack across rows and hit balloons"),
    "active": ("cob requires ready cannon, aim guard, target, fire and reload",
               "blover clears airborne balloons and temporarily fog", "grave buster requires a grave"),
}


def seed_of(item):
    return S(item["imitates"] if item["type"] == S.IMITATER else item["type"])


def active(plant):
    """Operational subject, before geometry, target availability and reload checks."""
    return plant["type"] != S.IMITATER and plant["grounded"] and not plant["asleep"]


class BoardFacts:
    def __init__(self, state):
        self.state = state
        self.board = state["board"]
        self.sun = self.board["sun"]
        self.night = self.board["night"]
        self.cells = defaultdict(list)
        self.cards = defaultdict(list)
        self.plants = self.board["plant_details"]
        self.enemies = [z for z in self.board["zombie_details"] if not z["dying"] and not z["hypnotized"]]
        for plant in self.plants:
            r, c = plant["row"], plant["col"]
            self.cells[r, c].append(plant)
            if seed_of(plant) == S.COBCANNON:
                self.cells[r, c + 1].append(plant)
        for card in self.board["cards"]:
            self.cards[seed_of(card)].append(card)

    def find(self, seed, row, col):
        return next((p for p in self.cells.get((row, col), ()) if seed_of(p) == seed), None)

    def subject(self, row, col):
        return next((p for p in self.cells.get((row, col), ())
                     if seed_of(p) not in BASE | {S.PUMPKINSHELL, S.INSTANT_COFFEE}), None)

    def front(self, row):
        return min((z["x"] for z in self.enemies if z["row"] == row), default=1000)

    def support(self, seed, row):
        terrain = self.board["terrain"][row]
        if terrain == "pool" and seed not in NATURAL_WATER | {S.INSTANT_COFFEE}:
            return S.LILYPAD
        if terrain == "roof" and seed not in {S.FLOWERPOT, S.INSTANT_COFFEE}:
            return S.FLOWERPOT
        return None

    def cost(self, seed):
        return min((c["cost"] for c in self.cards.get(seed, ())), default=PLANTS[seed]["cost"])


def covered_rows(plant):
    if not active(plant):
        return ()
    seed = seed_of(plant)
    if "sustained" not in FLAGS[seed] and seed != S.COBCANNON:
        return ()
    r = plant["row"]
    if seed == S.CATTAIL:
        return range(ROWS)
    if seed in {S.THREEPEATER, S.GLOOMSHROOM, S.STARFRUIT}:
        return range(max(0, r - 1), min(ROWS, r + 2))
    return (r,)


def valid_cell(state, row, col):
    return 0 <= row < ROWS and 0 <= col < COLS and state["board"]["terrain"][row] != "inactive"
