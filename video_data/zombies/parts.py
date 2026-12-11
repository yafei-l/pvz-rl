"""Semantic part vocabulary shared by native capture, detection, and review."""

PARTS = (
    'head', 'torso', 'legs', 'arms', 'cone', 'bucket', 'football_helmet', 'newspaper',
    'screen', 'ladder', 'pole', 'jack_box', 'balloon', 'pogo', 'dolphin', 'duck_ring',
    'ice_vehicle', 'driver', 'wheel', 'sled', 'sled_passenger', 'catapult_body',
    'catapult_arm', 'gargantuar_weapon', 'carried_imp', 'flag', 'digger_helmet',
    'pickaxe', 'snorkel', 'bungee_rope', 'propeller', 'detached_head',
    'detached_equipment', 'death_debris',
)
PART_ID = {name: index for index, name in enumerate(PARTS)}
NEGATIVE_PARTS = frozenset(('detached_head', 'detached_equipment', 'death_debris'))
PART_CAPACITY = {'arms': 2, 'legs': 2, 'wheel': 4}

# Specific tracks take precedence over anatomical tokens. Raw track and animation
# identifiers remain available for review when a mapping is ambiguous.
ANATOMY = {'head': ('head', 'jaw', 'mouth', 'hair', 'eye', 'chops', 'stash', 'glasses'),
           'legs': ('leg', 'foot', 'shoe', 'thigh', 'calf'),
           'arms': ('arm', 'hand', 'sleeve'),
           'torso': ('torso', 'body', 'pelvis', 'tie', 'collar', 'shirt', 'neck')}


def semantic_part(track, actor_type, animation, detached_animations):
    if not actor_type:
        return detached_animations.get(animation)
    name = track.casefold()
    if name.startswith('attacher__'):
        return None
    if actor_type in ('gargantuar', 'redeye') and name.startswith('zombie_imp_'):
        return 'carried_imp'
    if actor_type in ('catapult', 'zamboni'):
        if 'driver' in name or (actor_type == 'zamboni' and name in ('zombie_head', 'zombie_jaw')):
            return 'driver'
        if 'wheel' in name:
            return 'wheel'
        if actor_type == 'catapult':
            if any(token in name for token in ('basket', 'crank', '_pole', 'spring')):
                return 'catapult_arm'
            return 'catapult_body' if name.startswith('zombie_catapult_') else None
        return 'ice_vehicle' if name.startswith('zombie_zamboni_') else None
    for part, tokens in (
        ('football_helmet', ('football_helmet',)), ('cone', ('anim_cone',)),
        ('bucket', ('anim_bucket',)), ('screen', ('anim_screendoor',)),
        ('newspaper', ('paper_paper',)), ('pole', ('polevaulter_pole',)),
        ('flag', ('zombie_flagpole', 'zombie_flag')), ('ladder', ('zombie_ladder_1',)),
        ('jack_box', ('jackbox_box', 'jackbox_handle')), ('pogo', ('pogo_stick',)),
        ('dolphin', ('dolphinrider_dolphin',)), ('duck_ring', ('duckytube',)),
        ('balloon', ('balloon_top', 'balloon_bottom', 'balloon_string')),
        ('propeller', ('propeller',)), ('digger_helmet', ('digger_hardhat',)),
        ('pickaxe', ('digger_pickaxe',)), ('snorkel', ('snorkle_snorkel', 'snorkel_tube')),
        ('sled', ('bobsled_sled',)), ('bungee_rope', ('bungi_rope', 'bungee_rope')),
        ('gargantuar_weapon', ('telephonepole', 'trashcan', 'gargantuar_rope', 'gargantuar_whiterope')),
    ):
        if any(token in name for token in tokens):
            return part
    if actor_type == 'bobsled' and ('dolphinrider' in name or name.startswith('anim_head')):
        return 'sled_passenger'
    for part, tokens in ANATOMY.items():
        if any(token in name for token in tokens):
            return part
    return None
