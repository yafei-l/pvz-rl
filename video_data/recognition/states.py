"""Applicable visible plant states keyed by the stable vanilla Seed IDs."""
from .plants import REGISTRY

MUSHROOMS = {8, 9, 10, 12, 13, 14, 15, 24, 31, 42, 45}
DAMAGE = {3, 23, 30, 36, 21, 46}
STATES = {
    "dormant": "睡眠", "waking": "苏醒中", "awake": "清醒", "attack": "攻击",
    "unarmed": "未准备", "armed": "准备完成", "triggered": "触发",
    "exploding": "爆炸", "frozen_effect": "冰冻效果", "crater": "核坑",
    "small": "幼小", "grown": "成长", "loading": "装填", "ready": "就绪",
    "firing": "发射", "recovering": "恢复", "intact": "完好",
    "light": "轻度破损", "heavy": "重度破损", "pre_transform": "变身前",
    "transforming": "变身中", "transformed": "变身后", "waiting": "等待",
    "grabbing": "抓取", "disappearing": "消失", "pulling": "吸取",
    "producing": "产阳光", "present": "存在",
}
SPECIALS = {kind: ("dormant", "waking", "awake", "attack") for kind in MUSHROOMS}
SPECIALS.update({
    1: ("present", "producing"), 2: ("present", "exploding"), 4: ("unarmed", "armed", "triggered", "exploding"),
    9: ("dormant", "waking", "small", "grown"), 14: ("dormant", "waking", "awake", "frozen_effect"),
    15: ("dormant", "waking", "awake", "exploding", "crater"),
    17: ("waiting", "triggered", "attack"), 19: ("waiting", "grabbing", "disappearing"),
    20: ("present", "triggered"), 31: ("dormant", "waking", "awake", "pulling", "recovering"),
    41: ("present", "producing"), 47: ("loading", "ready", "firing", "recovering"),
    48: ("pre_transform", "transforming", "transformed"),
})
for kind in (0, 5, 6, 7, 18, 21, 22, 26, 27, 28, 29, 32, 34, 39, 40, 43, 44, 46):
    SPECIALS[kind] = ("waiting", "attack")

# Older ONNX exports use the exact order in STATES. New protocol states may be
# annotated and evaluated before a new model head earns deployment.
STATE_NAMES = dict(STATES, rising="冒出", growing="成长中", hiding="缩头中", hidden="缩头",
                   resurfacing="探头中", landing="落地", consuming="吞食", digesting="消化",
                   swallowing="吞咽", holding="持有装备", attached="附着", jumping="跃起",
                   impact="砸击", flame="火焰", blowing="吹风", opening="展开", retracting="收回",
                   extended="伸高", low="低姿态", lighting="照明", butter="投掷黄油",
                   igniting="引燃豌豆", producing_coin="产生钱币", placed="放置")

ENGINE_VERIFIED = {"dormant", "awake", "unarmed", "armed"}
EVENTS = {"attack", "producing", "producing_coin", "triggered", "exploding", "frozen_effect", "firing",
          "grabbing", "disappearing", "impact", "flame", "blowing", "igniting", "butter", "transformed"}
SEQUENCES = EVENTS | {"rising", "growing", "waking", "recovering", "opening", "retracting",
                      "resurfacing", "hiding", "transforming", "jumping", "pulling"}

# Chains use the original Seed ids. Parenthesized details are observations
# associated with the explicit engine enum, animation, or render-side field.
CHAINS = {
    1: ("present,mSeedType > producing,Plant::UpdateProduction > present,mSeedType",),
    2: ("placed,STATE_NOTREADY > triggered,STATE_DOINGSPECIAL > exploding,Plant::DoSpecial",),
    4: ("unarmed,STATE_NOTREADY > rising,STATE_POTATO_RISING > armed,STATE_POTATO_ARMED > triggered,Plant::UpdatePotato > exploding,Plant::DoSpecial",),
    6: ("waiting,STATE_READY > consuming,STATE_CHOMPER_BITING/STATE_CHOMPER_BITING_GOT_ONE > digesting,STATE_CHOMPER_DIGESTING > swallowing,STATE_CHOMPER_SWALLOWING > waiting,STATE_READY",
        "consuming,STATE_CHOMPER_BITING_MISSED > waiting,STATE_READY"),
    9: ("small,STATE_SUNSHROOM_SMALL > growing,STATE_SUNSHROOM_GROWING > grown,STATE_SUNSHROOM_BIG",
        "small,STATE_SUNSHROOM_SMALL > producing,Plant::UpdateProduction > small,STATE_SUNSHROOM_SMALL",
        "grown,STATE_SUNSHROOM_BIG > producing,Plant::UpdateProduction > grown,STATE_SUNSHROOM_BIG"),
    11: ("landing,STATE_GRAVEBUSTER_LANDING > consuming,STATE_GRAVEBUSTER_EATING > disappearing,Plant::Die",),
    12: ("awake,!mIsAsleep > triggered,Plant::Squish/Plant::DoSpecial > disappearing,Plant::Die",),
    13: ("awake,STATE_READY > hiding,STATE_SCAREDYSHROOM_LOWERING > hidden,STATE_SCAREDYSHROOM_SCARED > resurfacing,STATE_SCAREDYSHROOM_RAISING > awake,STATE_READY",),
    14: ("awake,!mIsAsleep > triggered,STATE_DOINGSPECIAL > frozen_effect,Plant::DoSpecial",),
    15: ("awake,!mIsAsleep > triggered,STATE_DOINGSPECIAL > exploding,Plant::DoSpecial > crater,GRIDITEM_CRATER",),
    17: ("waiting,STATE_NOTREADY > triggered,STATE_SQUASH_LOOK/STATE_SQUASH_PRE_LAUNCH > jumping,STATE_SQUASH_RISING/STATE_SQUASH_FALLING > impact,STATE_SQUASH_DONE_FALLING > disappearing,Plant::Die",),
    19: ("waiting,STATE_NOTREADY > grabbing,STATE_TANGLEKELP_GRABBING > disappearing,Plant::Die",),
    20: ("placed,STATE_NOTREADY > triggered,STATE_DOINGSPECIAL > flame,Plant::DoSpecial > disappearing,Plant::Die",),
    21: ("waiting,STATE_NOTREADY > attack,STATE_SPIKEWEED_ATTACKING/STATE_SPIKEWEED_ATTACKING_2 > waiting,STATE_NOTREADY",),
    22: ("waiting,anim_idle > igniting,Projectile::ConvertToFireball > waiting,anim_idle",),
    25: ("lighting,anim_glow",),
    26: ("low,STATE_CACTUS_LOW > rising,STATE_CACTUS_RISING > extended,STATE_CACTUS_HIGH > retracting,STATE_CACTUS_LOWERING > low,STATE_CACTUS_LOW",
         "low,STATE_CACTUS_LOW > attack,Plant::Fire > low,STATE_CACTUS_LOW",
         "extended,STATE_CACTUS_HIGH > attack,Plant::Fire > extended,STATE_CACTUS_HIGH"),
    27: ("placed,STATE_NOTREADY > blowing,STATE_DOINGSPECIAL > disappearing,Plant::Die",),
    31: ("awake,STATE_READY > pulling,STATE_MAGNETSHROOM_SUCKING > holding,mMagnetItems/STATE_MAGNETSHROOM_CHARGING > recovering,STATE_MAGNETSHROOM_CHARGING > awake,STATE_READY",),
    34: ("waiting,anim_idle > butter,STATE_KERNELPULT_BUTTER/Plant::Fire > waiting,anim_idle",),
    35: ("placed,STATE_NOTREADY > attached,REANIM_COFFEEBEAN > waking,STATE_DOINGSPECIAL > disappearing,Plant::Die",),
    37: ("waiting,STATE_NOTREADY > opening,STATE_UMBRELLA_TRIGGERED > retracting,STATE_UMBRELLA_REFLECTING > waiting,STATE_NOTREADY",),
    38: ("waiting,anim_idle > producing_coin,Plant::UpdateProduction > waiting,anim_idle > disappearing,STATE_MARIGOLD_ENDING",),
    41: ("present,mSeedType > producing,Plant::UpdateProduction > present,mSeedType",),
    45: ("waiting,STATE_READY > pulling,STATE_MAGNETSHROOM_SUCKING > recovering,STATE_MAGNETSHROOM_CHARGING > waiting,STATE_READY",),
    46: ("waiting,STATE_NOTREADY > attack,STATE_SPIKEWEED_ATTACKING/STATE_SPIKEWEED_ATTACKING_2 > waiting,STATE_NOTREADY",),
    47: ("loading,STATE_COBCANNON_LOADING > ready,STATE_COBCANNON_READY > firing,STATE_COBCANNON_FIRING > recovering,STATE_COBCANNON_ARMING > loading,STATE_COBCANNON_LOADING",),
    48: ("pre_transform,mImitaterType > transforming,STATE_IMITATER_MORPHING > transformed,Plant::UpdateImitater",),
}
for kind in (0, 5, 7, 8, 10, 13, 18, 24, 28, 29, 32, 34, 39, 40, 42, 43, 44):
    idle = "awake,!mIsAsleep" if kind in MUSHROOMS else "waiting,anim_idle"
    CHAINS[kind] = (*CHAINS.get(kind, ()), f"{idle} > attack,Plant::Fire/anim_shooting > {idle}")
for kind in MUSHROOMS:
    CHAINS[kind] = (*CHAINS.get(kind, ()),
                    "dormant,mIsAsleep > waking,mWakeUpCounter/REANIM_COFFEEBEAN > awake,!mIsAsleep")
for kind in DAMAGE:
    CHAINS[kind] = (*CHAINS.get(kind, ()), "intact,mPlantHealth > light,RenderDamage > heavy,RenderDamage")

INTERNAL = {
    16: ("STATE_LILYPAD_INVULNERABLE",),
    24: ("production_countdown",),
    33: ("STATE_FLOWERPOT_INVULNERABLE",),
}


def describe(kind):
    states = {}
    for chain in CHAINS.get(kind, ()):
        names = [item.split(",", 1) for item in chain.split(" > ")]
        for index, (name, engine) in enumerate(names):
            candidate = states.setdefault(name, dict(label=STATE_NAMES[name], engine_labels=set(),
                single_frame=name not in SEQUENCES, requires_sequence=name in SEQUENCES,
                lifetime="event" if name in EVENTS else "persistent", transitions=set(),
                training_data="prior_engine_sequences" if name in ENGINE_VERIFIED else "not_established",
                verification="V16.1 engine holdout" if name in ENGINE_VERIFIED else "sample_insufficient"))
            candidate["engine_labels"].update(engine.split("/"))
            if index + 1 < len(names):
                candidate["transitions"].add(names[index + 1][0])
    return {name: dict(entry, engine_labels=sorted(entry["engine_labels"]), transitions=sorted(entry["transitions"]))
            for name, entry in states.items()}


PLANT_STATES = {
    kind: dict(entry, special=tuple(describe(kind)), states=describe(kind), sleep=kind in MUSHROOMS,
               damage=kind in DAMAGE, ladder=kind == 30, imitater_target=kind == 48,
               internal_unobservable=INTERNAL.get(kind, ()))
    for kind, entry in REGISTRY.items()
}
for kind, spec in PLANT_STATES.items():
    SPECIALS[kind] = tuple(dict.fromkeys((*SPECIALS.get(kind, ()), *spec["special"])))


def applicable(subject, name, protection=None):
    spec = PLANT_STATES.get(subject, {})
    if name == "damage":
        return bool(spec.get("damage") or protection == 30)
    if name in ("cob_ready", "cob_entity_id"):
        return subject == 47
    if name == "protection_damage":
        return protection == 30
    if name in ("sleep", "special", "imitater_target"):
        return bool(spec.get(name))
    return True
