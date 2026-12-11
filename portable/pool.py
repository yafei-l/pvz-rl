"""Card IDs for the pinned Portable Pool Endless scenario."""

from enum import IntEnum


class Seed(IntEnum):
    PEASHOOTER = 0
    SUNFLOWER = 1
    CHERRYBOMB = 2
    WALLNUT = 3
    POTATOMINE = 4
    SNOWPEA = 5
    CHOMPER = 6
    REPEATER = 7
    PUFFSHROOM = 8
    SUNSHROOM = 9
    FUMESHROOM = 10
    GRAVEBUSTER = 11
    HYPNOSHROOM = 12
    SCAREDYSHROOM = 13
    ICESHROOM = 14
    DOOMSHROOM = 15
    LILYPAD = 16
    SQUASH = 17
    THREEPEATER = 18
    TANGLEKELP = 19
    JALAPENO = 20
    SPIKEWEED = 21
    TORCHWOOD = 22
    TALLNUT = 23
    SEASHROOM = 24
    PLANTERN = 25
    CACTUS = 26
    BLOVER = 27
    SPLITPEA = 28
    STARFRUIT = 29
    PUMPKINSHELL = 30
    MAGNETSHROOM = 31
    CABBAGEPULT = 32
    FLOWERPOT = 33
    KERNELPULT = 34
    INSTANT_COFFEE = 35
    GARLIC = 36
    UMBRELLA = 37
    MARIGOLD = 38
    MELONPULT = 39
    GATLINGPEA = 40
    TWINSUNFLOWER = 41
    GLOOMSHROOM = 42
    CATTAIL = 43
    WINTERMELON = 44
    GOLD_MAGNET = 45
    SPIKEROCK = 46
    COBCANNON = 47
    IMITATER = 48


def cell_allowed(rows, row, col):
    """Read one cell of a six-row legality bitmask."""
    return bool(rows[row] & (1 << col))
