"""Detector classes derived from the pinned Portable zombie enum and Pool rules."""
from dataclasses import dataclass

from portable.zombie_types import Zombie


@dataclass(frozen=True)
class Species:
    slug: str
    title: str
    kind: Zombie
    lane: str = "ground"
    gear: str | None = None
    priority: bool = False


CLASSES = (
    Species("normal", "普通僵尸", Zombie.NORMAL),
    Species("flag", "旗帜僵尸", Zombie.FLAG, gear="flag"),
    Species("cone", "路障僵尸", Zombie.CONE, gear="cone"),
    Species("pole", "撑杆僵尸", Zombie.POLE),
    Species("bucket", "铁桶僵尸", Zombie.BUCKET, gear="bucket"),
    Species("newspaper", "报纸僵尸", Zombie.NEWSPAPER),
    Species("screen", "铁栅门僵尸", Zombie.SCREEN, gear="screen"),
    Species("football", "橄榄球僵尸", Zombie.FOOTBALL),
    Species("dancer", "舞王僵尸", Zombie.DANCER),
    Species("backup", "伴舞僵尸", Zombie.BACKUP),
    Species("duck", "鸭子救生圈僵尸", Zombie.DUCKY, "water", "ducky_tube"),
    Species("snorkel", "潜水僵尸", Zombie.SNORKEL, "water"),
    Species("zamboni", "冰车僵尸", Zombie.ZAMBONI, priority=True),
    Species("bobsled", "雪橇小队", Zombie.BOBSLED, "ground", priority=True),
    Species("dolphin", "海豚骑士", Zombie.DOLPHIN, "water", priority=True),
    Species("jack", "小丑僵尸", Zombie.JACK, priority=True),
    Species("balloon", "气球僵尸", Zombie.BALLOON, "air"),
    Species("digger", "矿工僵尸", Zombie.DIGGER, "subsurface", priority=True),
    Species("pogo", "跳跳僵尸", Zombie.POGO, "air"),
    Species("bungee", "蹦极僵尸", Zombie.BUNGEE, "air", priority=True),
    Species("ladder", "梯子僵尸", Zombie.LADDER, priority=True),
    Species("catapult", "投石车僵尸", Zombie.CATAPULT, priority=True),
    Species("gargantuar", "巨人僵尸", Zombie.GARGANTUAR, priority=True),
    Species("imp", "小鬼僵尸", Zombie.IMP, "air", priority=True),
    Species("redeye", "红眼巨人", Zombie.REDEYE, priority=True),
    Species("duck_cone", "鸭子救生圈路障僵尸", Zombie.CONE, "water", "cone"),
    Species("duck_bucket", "鸭子救生圈铁桶僵尸", Zombie.BUCKET, "water", "bucket"),
)
CLASS_ID = {species.slug: i for i, species in enumerate(CLASSES)}
GROUND_ID = {species.kind: i for i, species in reversed(list(enumerate(CLASSES)))}
FRAGILE_GEAR = {Zombie.CONE, Zombie.BUCKET, Zombie.SCREEN}


def visible_class(zombie, phase=""):
    """Training labels represent currently distinguishable appearance."""
    kind = Zombie(zombie["type"])
    water = zombie.get("in_pool") or zombie["row"] in (2, 3)
    if kind in (Zombie.CONE, Zombie.BUCKET) and not zombie.get("helm"):
        kind = Zombie.NORMAL
    if kind == Zombie.SCREEN and not zombie.get("shield"):
        kind = Zombie.NORMAL
    if water and kind in (Zombie.NORMAL, Zombie.DUCKY, Zombie.CONE, Zombie.BUCKET):
        return CLASS_ID[{Zombie.NORMAL: "duck", Zombie.DUCKY: "duck",
                         Zombie.CONE: "duck_cone", Zombie.BUCKET: "duck_bucket"}[kind]]
    return GROUND_ID.get(kind)


def equipment(class_id):
    entry = CLASSES[class_id]
    gear = [entry.gear] if entry.gear else []
    if entry.slug.startswith("duck_"):
        gear += ["ducky_tube"]
    return gear


def compatible(left, right):
    a, b = CLASSES[left], CLASSES[right]
    if left == right or a.kind == b.kind:
        return True
    normal = {Zombie.NORMAL, Zombie.DUCKY}
    return bool(a.kind in normal and b.kind in FRAGILE_GEAR or b.kind in normal and a.kind in FRAGILE_GEAR)
