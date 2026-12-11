"""Record native RGB and ordered alpha layers without advancing a battle tick."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
import re
from struct import Struct
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from pycocotools import mask as coco_mask

from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from ..sources import atomic_json, digest
from ..zombies.parts import semantic_part
from ..zombies.registry import CLASSES, CLASS_ID, visible_class
from .zombie_render import ROOT, install_board, phase_labels, render, spawn


ENGINE = ROOT/'build/v17.1/native/pvz-portable-v17.1.exe'
PIN = ROOT/'third_party/PvZ-Portable-0.3.0/src/ConstEnums.h'
SHAPE = (600, 800)
HEADER = Struct('<I9i')
ZOMBIE, SHADOW, PLANT, PARTICLE, REANIMATION, ICE, FOG = 2, 3, 5, 9, 10, 11, 13
MIN_ALPHA = .10
SIGNATURE = dict(flag='flag', cone='cone', bucket='bucket', pole='pole', newspaper='newspaper',
                 screen='screen', football='football_helmet', duck='duck_ring', duck_cone='cone',
                 duck_bucket='bucket', zamboni='ice_vehicle', bobsled='sled', dolphin='dolphin',
                 jack='jack_box', balloon='balloon', digger='digger_helmet', pogo='pogo',
                 ladder='ladder', catapult='catapult_body')


def enum_values(name):
    enum = PIN.read_text(encoding='utf8').split('enum '+name+' ', 1)[1].split('};', 1)[0]
    index = -1
    for token, assigned in re.findall(r'^\s*((?:REANIM|PARTICLE)_\w+)\s*(?:=\s*(-?\d+))?\s*,?', enum, re.M):
        index = int(assigned) if assigned else index+1
        yield token, index


@lru_cache(maxsize=1)
def detach_classes():
    heads = {'PARTICLE_ZOMBIE_HEAD', 'PARTICLE_ZOMBIE_HEAD_POOL', 'PARTICLE_MOWERED_ZOMBIE_HEAD',
             'PARTICLE_ZOMBIE_NEWSPAPER_HEAD', 'PARTICLE_ZOMBIE_BALLOON_HEAD', 'PARTICLE_ZOMBIE_POGO_HEAD'}
    equipment = {'PARTICLE_ZOMBIE_TRAFFIC_CONE', 'PARTICLE_ZOMBIE_PAIL', 'PARTICLE_ZOMBIE_HELMET',
                 'PARTICLE_ZOMBIE_FLAG', 'PARTICLE_ZOMBIE_DOOR', 'PARTICLE_ZOMBIE_NEWSPAPER',
                 'PARTICLE_ZOMBIE_POGO', 'PARTICLE_ZOMBIE_LADDER'}
    debris = {'PARTICLE_ZOMBIE_ARM', 'PARTICLE_MOWERED_ZOMBIE_ARM', 'PARTICLE_ZAMBONI_TIRE'}
    return {-2-value: category for token, value in enum_values('ParticleEffect')
            for names, category in [(heads, 'detached_head'), (equipment, 'detached_equipment'),
                                    (debris, 'death_debris')] if token in names}


def read_layers(path):
    with path.open('rb') as source:
        if source.read(5) != b'PVZL1':
            raise ValueError('Invalid native layer header')
        while chunk := source.read(HEADER.size):
            actor, source_id, order, animation, mode, x, y, w, h, name_size = HEADER.unpack(chunk)
            if not (0 <= x < x+w <= SHAPE[1] and 0 <= y < y+h <= SHAPE[0] and 0 <= name_size <= 512):
                raise ValueError('Layer coordinates outside the native viewport')
            track = source.read(name_size).decode('ascii')
            alpha = np.frombuffer(source.read(w*h), np.uint8).reshape(h, w)
            yield actor, source_id, order, animation, mode, x, y, track, alpha


def encode(mask):
    b = np.asfortranarray(mask, dtype=np.uint8)
    rle = coco_mask.encode(b)
    return dict(size=rle['size'], counts=rle['counts'].decode('ascii'))


def geometry(full_alpha, visible_alpha):
    full, visible = full_alpha >= MIN_ALPHA, visible_alpha >= MIN_ALPHA
    count, observed = int(full.sum()), int(visible.sum())
    return dict(amodal=encode(full), modal=encode(visible),
                amodal_box=list(cv2.boundingRect(full.astype(np.uint8))) if count else None,
                visible_box=list(cv2.boundingRect(visible.astype(np.uint8))) if observed else None,
                full_pixels=count, visible_pixels=observed, visibility=observed/count if count else None)


def local_geometry(full_alpha, visible_alpha, x, y):
    def one(mask):
        h = mask.shape[0]
        indices = np.flatnonzero(mask.T.ravel())
        if len(indices):
            pixels = (x+indices//h)*SHAPE[0]+y+indices%h
            breaks = np.flatnonzero(np.diff(pixels) != 1)+1
            lengths = np.diff(np.ravel(np.column_stack((pixels[np.r_[0, breaks]], pixels[np.r_[breaks-1, len(pixels)-1]]+1))), prepend=0, append=SHAPE[0]*SHAPE[1]).tolist()
            rle = coco_mask.frPyObjects(dict(size=list(SHAPE), counts=lengths), *SHAPE)
            l, t, w, height = cv2.boundingRect(mask.astype(np.uint8))
            box = [x+l, y+t, w, height]
        else:
            rle = coco_mask.frPyObjects(dict(size=list(SHAPE), counts=[SHAPE[0]*SHAPE[1]]), *SHAPE)
            box = None
        return dict(size=rle['size'], counts=rle['counts'].decode('ascii')), box, len(indices)

    full, full_box, count = one(full_alpha >= MIN_ALPHA)
    visible, visible_box, observed = one(visible_alpha >= MIN_ALPHA)
    return dict(amodal=full, modal=visible, amodal_box=full_box, visible_box=visible_box,
                full_pixels=count, visible_pixels=observed, visibility=observed/count if count else None)


def compose(layers, actors):
    full, modal, tracks, anchors = {}, {}, defaultdict(set), defaultdict(list)
    coverage = np.ones(SHAPE, np.float32)
    source_cover = defaultdict(lambda: np.zeros(SHAPE, np.float32))
    additive = np.zeros(SHAPE, np.float32)
    detached = detach_classes()
    effects_map = optical_effect_ids()
    bounds = {}

    def keys(layer):
        actor, source, order, animation, blend, _, _, track, _ = layer
        if blend == 1 and source == ZOMBIE and actor in actors and track and track != 'ice_trap_effect':
            yield (actor, 'entity')
            part = semantic_part(track, actors[actor]['appearance'], animation, detached)
            if not actors[actor]['alive']:
                part = 'death_debris'
            if part:
                slot = next((token for token in ('left', 'right', 'inner', 'outer')
                             if token in track.casefold()), '') if part in ('arms', 'legs') else ''
                yield actor, part, slot
        if blend == 1 and source == PARTICLE and animation in detached:
            yield None, detached[animation], order
        effect = ('fog' if source == FOG else 'ice_trap' if track == 'ice_trap_effect' else
                  effects_map.get((source, animation)))
        if effect:
            yield 'effect', effect

    tagged = []
    for layer in layers:
        groups = tuple(keys(layer))
        tagged.append(groups)
        x, y, image = layer[5], layer[6], layer[-1]
        h, w = image.shape
        for key in groups:
            l, t, r, b = bounds.get(key, (x, y, x+w, y+h))
            bounds[key] = min(l, x), min(t, y), max(r, x+w), max(b, y+h)

    def accumulate(key, x, y, alpha, contribution):
        l, t, r, b = bounds[key]
        if key not in full:
            full[key] = np.zeros((b-t, r-l), np.float32)
            modal[key] = np.zeros((b-t, r-l), np.float32)
        h, w = alpha.shape
        roi = np.s_[y-t:y-t+h, x-l:x-l+w]
        target = full[key][roi]
        target += (1-target)*alpha
        modal[key][roi] += contribution

    for layer, groups in zip(reversed(layers), reversed(tagged)):
        actor, source_id, order, anim, blend, x, y, track, image = layer
        h, w = image.shape
        roi = np.s_[y:y+h, x:x+w]
        alpha = image.astype(np.float32)/255
        transmission = coverage[roi]
        if blend == 2:
            effect = additive[roi]
            effect += (1-effect)*(alpha*transmission)
            for key in groups:
                accumulate(key, x, y, alpha, alpha*transmission)
            continue
        contribution = alpha * transmission
        if source_id == SHADOW and actor and np.any(image):
            yy, xx = np.indices(image.shape)
            weight = float(alpha.sum())
            anchors[actor].append((float(x+(xx*alpha).sum()/weight), float(y+(yy*alpha).sum()/weight), weight))
        for key in groups:
            accumulate(key, x, y, alpha, contribution)
            if len(key) == 3:
                tracks[key].add((anim, track))
        if source_id in (PLANT, PARTICLE, ICE, FOG, ZOMBIE):
            source_cover[source_id][roi] += contribution
        transmission *= 1-alpha

    entities, parts = [], []
    for actor, data in actors.items():
        key = (actor, 'entity')
        if key not in full:
            full[key] = modal[key] = np.zeros((1, 1), np.float32)
            bounds[key] = (0, 0, 1, 1)
        x, y, r, b = bounds[key]
        record = dict(**data, **local_geometry(full[key], modal[key], x, y))
        if anchors[actor]:
            arr = np.asarray(anchors[actor])
            record['anchor'] = np.average(arr[:, :2], weights=arr[:, 2], axis=0).tolist()
        else:
            record['anchor'] = None
        visible = modal[key] >= MIN_ALPHA
        # Additive pixels carry no geometric opacity. Record their visual influence separately.
        record['additive_mean'] = float(additive[y:b, x:r][visible].mean()) if np.any(visible) else None
        entities.append(record)
    by_actor = defaultdict(set)
    for key, sprites in tracks.items():
        actor, category, slot = key
        masks = local_geometry(full[key], modal[key], *bounds[key][:2])
        if not masks['full_pixels']:
            continue
        if masks['visible_pixels'] >= 12:
            by_actor[actor].add(category)
        parts.append(dict(parent=actor, part_id=f'{actor}:{category}:{slot}', category=category,
                          tracks=sorted(sprites), **masks))
    for entity in entities:
        kind = entity['appearance']
        parts_seen = by_actor[entity['id']]
        signature = SIGNATURE.get(kind, 'head')
        gear_unidentified = entity['native_appearance'] != kind
        observable = (entity['alive'] and not gear_unidentified and signature in parts_seen
                      and entity['visibility'] is not None and entity['visibility'] >= .25)
        entity['visible_class'] = kind if observable else None
        entity['observability'] = 'candidate' if observable else 'unknown'
    effects = {'additive': encode(additive >= MIN_ALPHA)}
    effects.update({str(source): encode(alpha >= MIN_ALPHA) for source, alpha in source_cover.items()})
    effects.update({key[1]: local_geometry(full[key], modal[key], *bounds[key][:2])['modal']
                    for key in full if key[0] == 'effect'})
    return entities, parts, effects


@lru_cache(maxsize=1)
def optical_effect_ids():
    categories = {'PARTICLE_ICEBALL_TRAIL': 'ice_core', 'PARTICLE_ICEBALL_DEATH': 'ice_core',
                  'PARTICLE_ICE_TRAP': 'ice_trap', 'PARTICLE_ICE_TRAP_RELEASE': 'ice_trap',
                  'PARTICLE_DOOM': 'doom_smoke', 'PARTICLE_POWIE': 'explosion'}
    effects = {(PARTICLE, -2-i): categories[name] for name, i in enum_values('ParticleEffect') if name in categories}
    effects.update({(REANIMATION, i): 'ice_core' for name, i in enum_values('ReanimationType')
                    if name == 'REANIM_BOSS_ICEBALL'})
    return effects


def capture(env, phases, verify=False, *, include_board=False, include_layers=False, compose_zombies=True,
            atlas="rgba", timing=None):
    started = perf_counter()
    if verify:
        plain, state = render(env)
        plain_repeat, _ = render(env)
    command = f'v17_layers {int(verify)}'
    if atlas != "rgba":
        command += f" {atlas}"
    response = env._call(command, timeout=120)
    rendered = perf_counter()
    if not response['window_hidden']:
        raise RuntimeError('Native layer capture must run hidden')
    directory = env.directory/'profile'
    with Image.open(directory/'v9-frame.ppm') as picture:
        rgb = np.asarray(picture if picture.mode == 'RGB' else picture.convert('RGB'))
    if verify and (state['battle_tick'] != response['battle_tick'] or state['board'] != response['board']):
        raise RuntimeError('Native layer collection changed tick or observable board')
    parity = (dict(plain_redraw_pixels=int(np.any(plain != plain_repeat, axis=2).sum()),
                   labeled_redraw_pixels=int(np.any(plain_repeat[..., ::-1] != rgb, axis=2).sum()))
              if verify else None)
    image_read = perf_counter()
    layer_path = directory/'v17.1-layers.bin'
    raw = list(read_layers(layer_path))
    if atlas == "compare" and layer_path.read_bytes() != (directory/'v17.1-reference.bin').read_bytes():
        raise ValueError("Native atlas changed the ordered alpha layer payload")
    copied = perf_counter()
    actors = {}
    for row in response['board']['zombie_details'] if compose_zombies else ():
        kind = visible_class(row)
        if kind is None:
            continue
        entry = CLASSES[kind]
        native = next((value.slug for value in CLASSES if value.kind == row['type']
                       and value.lane == ('water' if row.get('in_pool') else entry.lane)), entry.slug)
        if entry.slug in ('duck_cone', 'duck_bucket'):
            native = entry.slug
        actors[row['id']] = dict(row, appearance=entry.slug, native_appearance=native,
                                alive=bool(row['has_head'] and not row.get('dying')),
                                phase_name=phases[row['phase']] if 0 <= row['phase'] < len(phases) else None)
    labels = dict(tick=response['battle_tick'], stage=response['board']['stage'],
                     draw_commands=len(raw), rgb_state_verified=verify, redraw_comparison=parity)
    if compose_zombies:
        entities, parts, effects = compose(raw, actors)
        labels.update(entities=entities, parts=parts, effects=effects)
    if include_board:
        labels['board'] = response['board']
    if include_layers:
        labels['layers'] = raw
    if timing is not None:
        timing['native_capture_bridge'] += rendered-started
        timing['read_rgb_layers'] += copied-rendered
        timing['read_rgb'] += image_read-rendered
        timing['parse_layers'] += copied-image_read
        timing['layer_payload_bytes'] += layer_path.stat().st_size
        timing['compose_zombie_layers'] += perf_counter()-copied
    return rgb, labels


def run(output, seed, groups, samples, layout, verify_every):
    output.mkdir(parents=True, exist_ok=False)
    images = output/'images'
    images.mkdir()
    rng = random.Random(seed)
    phases = phase_labels()
    started = perf_counter()
    index, counts, rgb_digests = [], Counter(), set()
    exe_hash = digest(ENGINE)
    cache = ROOT/'build/v8-compiled-aee7e39d34392841.zip'
    with PortableEnv(ENGINE, steam_resources(DEFAULT_CONFIG), scenario='pool_endless', render='hidden-draw',
                     preset=True, first_aid=True, diagnostic_events='full', compiled_cache=cache) as env, (
                     output/'labels.jsonl').open('x', encoding='utf8') as labels:
        install_board(env, seed, layout)
        for group in range(groups):
            if group and env.observe()['phase'] != 'battle':
                install_board(env, seed, layout)
            if group % 6 == 0:
                kinds = list(range(len(CLASSES)))
                rng.shuffle(kinds)
            picked = (kinds+kinds)[group%6*5:group%6*5+5]
            spawn(env, picked, rng, group)
            for sample in range(samples):
                env.advance(40 if sample == 0 else rng.choice((15, 25, 40, 65)))
                rgb, annotation = capture(env, phases, verify=(len(index) % verify_every == 0))
                frame_id = len(index)
                filename = f'images/{frame_id:06d}.png'
                path = output/filename
                Image.fromarray(rgb).save(path, compress_level=3)
                sha256 = digest(path)
                record = dict(frame_id=frame_id, scene_id=f'{seed}:{group}', seed=seed, group=group,
                              image=filename, sha256=sha256, tick=annotation['tick'])
                labels.write(json.dumps({**record, **annotation})+'\n')
                labels.flush()
                index.append(record)
                rgb_digests.add(sha256)
                counts['rgb_state_verified'] += annotation['rgb_state_verified']
                counts.update('type:'+row['appearance'] for row in annotation['entities'] if row['visible_pixels'])
                counts.update('part:'+row['category'] for row in annotation['parts'] if row['visible_pixels'])
            print(f'group {group+1}/{groups}: {len(index)} frames', flush=True)
        atomic_json(output/'native-events.json', env.events)
        atomic_json(output/'manifest.json', dict(seed=seed, groups=groups, scenes=groups,
                    setup='scripted_mixed_spawn', layout=layout, frames=len(index), unique_rgb=len(rgb_digests),
                    label_status='pilot_unreviewed', engine_sha256=exe_hash, labels_sha256=digest(output/'labels.jsonl'),
                    session=str(env.directory), seconds=perf_counter()-started, counts=dict(counts)))
    pq.write_table(pa.Table.from_pylist(index), output/'index.parquet', compression='zstd')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=171001)
    parser.add_argument('--groups', type=int, default=12)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--layout', choices=('eight', 'defense', 'empty'), default='defense')
    parser.add_argument('--verify-every', type=int, default=1)
    args = parser.parse_args()
    if min(args.groups, args.samples, args.verify_every) <= 0:
        parser.error('Positive sampling counts are required')
    run(args.output, args.seed, args.groups, args.samples, args.layout, args.verify_every)


if __name__ == '__main__':
    main()
