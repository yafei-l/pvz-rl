"""Pool observation classes use Portable Seed's stable IDs."""
from portable.pool import Seed

NAMES = """
豌豆射手 向日葵 樱桃炸弹 坚果墙 土豆雷 寒冰射手 大嘴花 双发射手
小喷菇 阳光菇 大喷菇 墓碑吞噬者 魅惑菇 胆小菇 寒冰菇 毁灭菇
睡莲 窝瓜 三线射手 缠绕水草 火爆辣椒 地刺 火炬树桩 高坚果
海蘑菇 路灯花 仙人掌 三叶草 裂荚射手 杨桃 南瓜头 磁力菇
卷心菜投手 花盆 玉米投手 咖啡豆 大蒜 叶子保护伞 金盏花 西瓜投手
机枪射手 双子向日葵 忧郁菇 香蒲 冰西瓜 吸金磁 地刺王 玉米加农炮 模仿者
""".split()
REGISTRY = {int(seed): {"id": int(seed), "en": seed.name, "zh": NAMES[seed]} for seed in Seed}
EMPTY = -1
BASE = (EMPTY, Seed.LILYPAD, Seed.FLOWERPOT)
PROTECTION = (EMPTY, Seed.PUMPKINSHELL)
CELL_HEADS = {
    "subject": (EMPTY, *(int(seed) for seed in Seed if seed not in (*BASE, *PROTECTION))),
    "base": BASE,
    "protection": PROTECTION,
    "ladder": (False, True),
    "crater": (False, True),
    "sleep": (False, True),
    "imitating": (False, True),
    "damage": ("intact", "light", "heavy"),
    "cob_side": ("none", "left", "right"),
    "cob_ready": (False, True),
    "occlusion": ("clear", "partial", "heavy"),
}
CARD_HEADS = {
    "plant": tuple(REGISTRY),
    "imitater": (False, True),
    "cooling": (False, True),
    "available": (False, True),
}


def display(value):
    if value is None:
        return "未知"
    return "空" if value == EMPTY else REGISTRY[value]["zh"]
