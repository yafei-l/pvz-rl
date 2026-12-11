"""Chinese field dictionary for the video workbench."""
from ..recognition.plants import CELL_HEADS, REGISTRY, display
from ..recognition.states import PLANT_STATES, STATE_NAMES

FIELDS = dict(subject="主体植物", base="底座", protection="南瓜", ladder="梯子", crater="核坑",
              sleep="睡眠", imitating="模仿中", damage="可见损伤", cob_entity_id="玉米炮实体",
              cob_side="玉米炮左右格", cob_ready="玉米炮是否就绪", occlusion="遮挡程度",
              special="植物专属状态", temporal_special="专属时序证据", cob_pair="玉米炮联合验证", protection_damage="南瓜破损", imitater_target="模仿目标",
              sun="阳光", flags="旗数", progress="游戏进度", plant="卡片植物", imitater="模仿卡",
              cost="费用", cooling="冷却中", available="可用", selected="已选中",
              cooldown_ratio="冷却完成比例", cooldown_seconds="剩余冷却秒数",
              unavailable_reason="不可用原因", transient_objects="短时附着对象")
TERMS = dict(STATE_NAMES, clear="清晰", partial="部分遮挡", heavy="严重", left="左格", right="右格", none="无",
             coffee_bean="咖啡豆", imitater="模仿者",
             insufficient_sun="阳光不足", cooling="冷却中", other="其他原因", awake="清醒",
             battle="战斗", choose_cards="选卡", zombie_preview="敌情预览", paused="暂停",
             menu="菜单", game_over="对局结束", commentary="解说", non_game="游戏外")
PLANT_FIELDS = {"subject", "base", "protection", "plant", "imitater_target"}
PINYIN = (
    "wandousheshou xiangrikui yingtaozhadan jianguoqiang tudoulei hanbingsheshou dazuohua shuangfasheshou "
    "xiaopengu yangguanggu dapengu mubeitunshizhe meihuogu danxiaogu hanbinggu huimiegu "
    "shuilian wogua sanxiansheshou chanraoshuicao huobaolajiao dici huojushuzhuang gaojianguo "
    "haimogu ludenghua xianrenzhang sanyecao liepijiesheshou yangtao nanguatou ciligu "
    "juancaitoushou huapen yumitoushou kafeidou dasuan yezibaohusan jinzhanhua xiguatoushou "
    "jiqiangsheshou shuangzixiangrikui youyugu xiangpu bingxigua xijin ciwang yumijianongpao mofangzhe"
).split()
ALIASES = {0:"豌豆 wd", 4:"地雷 tdl", 14:"冰菇 bg", 15:"核弹 hm",
           30:"南瓜 ng", 42:"忧郁 大喷升级 yyg", 44:"冰瓜 bxg", 46:"刺王 dcw", 47:"玉米炮 炮 ymp cob"}


def value_name(key, value):
    if value is None:
        return "—"
    if key in PLANT_FIELDS:
        try:
            return display(int(value))
        except (ValueError, KeyError):
            return "未知类别"
    if key == "transient_objects":
        return "、".join(f"{TERMS.get(item['kind'], item['kind'])} · {TERMS[item['state']]}"
                        f"（{item['first_seen_us']/1e6:.3f}–{item['last_seen_us']/1e6:.3f} 秒）" for item in value)
    if value is True or str(value) == "True":
        return "是"
    if value is False or str(value) == "False":
        return "否"
    if key in ("cooldown_ratio", "progress"):
        return f"{value:.1%}"
    if key == "cob_entity_id":
        return "已配对"
    return TERMS.get(value, str(value))


def choices(key, subject=None, search=""):
    query = search.strip().lower().replace(" ", "")
    if key in PLANT_FIELDS:
        possible = CELL_HEADS.get(key, tuple(REGISTRY))
        result = []
        for plant in possible:
            if key == "subject" and plant == 35:
                continue
            title = value_name(key, plant)
            variants = (title,) if plant == -1 else (title, PINYIN[plant], REGISTRY[plant]["en"].lower(),
                                                     *ALIASES.get(plant, "").split())
            if not query or any(query in v for v in variants):
                result.append((title, int(plant)))
        return result
    if key == "special":
        return [(value_name(key, item), item) for item in PLANT_STATES.get(subject, {}).get("special", ())
                if item not in ("intact", "light", "heavy")]
    if key in CELL_HEADS:
        return [(value_name(key, item), item) for item in CELL_HEADS[key]]
    if key == "protection_damage":
        return [(value_name(key, item), item) for item in ("intact", "light", "heavy")]
    if key in ("cooling", "available", "selected", "imitater"):
        return [("是", True), ("否", False)]
    if key == "unavailable_reason":
        return [(TERMS[item], item) for item in ("insufficient_sun", "cooling", "other")]
    return []
