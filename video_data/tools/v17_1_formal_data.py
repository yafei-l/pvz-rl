"""Capture resumable, isolated detector and continuous-state shards from pinned Portable."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from ..sources import atomic_json, digest, read_json
from ..zombies.registry import CLASSES, CLASS_ID
from .v17_1_capture import ROOT, ENGINE, capture, phase_labels
from .zombie_render import DECK, configured_preset


COMPOSITION = dict(sparse=15, dense=35, rare=20, effects=20, negative=10)
BASE_CLIPS = {'train': 200, 'validation': 40, 'test': 24}
TRANSITION_CLIPS = {'train': 24, 'validation': 8, 'test': 8}
SPLITS = {'train': (12000, 232), 'validation': (2000, 56), 'test': (2000, 40)}
CACHE = ROOT/'build/v8-compiled-aee7e39d34392841.zip'
RARE = tuple(CLASS_ID[x] for x in ('bungee', 'snorkel', 'imp', 'ladder', 'pole', 'digger', 'dolphin',
                                    'jack', 'gargantuar', 'redeye', 'pogo', 'balloon', 'bobsled', 'dancer'))
DEFENSE = [(16, 2, 3, 0), (16, 3, 4, 0), (3, 0, 4, 0), (3, 1, 5, 0), (3, 4, 4, 0),
           (30, 5, 4, 0), (36, 1, 6, 0), (23, 2, 3, 0), (23, 3, 4, 0)]
TRANSITIONS = (
    ('freeze', ('pole', 'snorkel', 'bungee', 'pogo')),
    ('imp_throw', ('gargantuar', 'imp', 'ladder', 'football')),
    ('aquatic_transitions', ('dolphin', 'snorkel', 'ladder', 'screen')),
    ('doom', ('jack', 'digger', 'pole', 'newspaper')),
    ('gear_loss', ('cone', 'bucket', 'newspaper', 'screen')),
    ('ice_core', ('zamboni', 'bobsled', 'digger', 'catapult')),
    ('freeze', ('catapult', 'redeye', 'dancer', 'balloon')),
    ('doom', ('bungee', 'backup', 'ladder', 'dolphin')),
)
LATE_PHASES = (
    ('pool_entry',('snorkel','dolphin','duck','pole'),185),
    ('bungee_steal',('bungee','normal','ladder','cone'),500),
    ('digger_rise',('digger','imp','flag','normal'),65),
    ('balloon_pop',('balloon','pole','cone','pogo'),55),
    ('pool_attack',('snorkel','dolphin','duck_bucket','dancer'),410),
    ('sled_board',('bobsled','zamboni','flag','bucket'),415),
    ('digger_walk',('digger','gargantuar','imp','normal'),310),
    ('bungee_exit',('bungee','jack','ladder','digger'),610),
)
FAST_PHASES = (
    ('jack_open',('jack','normal','pogo'),80),
    ('sled_board',('bobsled','zamboni','flag'),445),
    ('balloon_pop',('balloon','pole','cone'),30),
    ('bungee_steal',('bungee','ladder','cone'),540),
    ('digger_rise',('digger','imp','flag'),105),
    ('pool_attack',('snorkel','dolphin','duck_bucket'),440),
    ('jack_open',('jack','normal','cone'),50),
    ('sled_board',('bobsled','zamboni','bucket'),470),
)


def transition_shard(job):
    split = job['split']
    return job['kind'] == 'sequence' and job['ordinal'] >= SPLITS[split][0]//100+BASE_CLIPS[split]//8


def late_phase_shard(job):
    split = job['split']
    return transition_shard(job) and job['ordinal'] >= SPLITS[split][0]//100+(
        BASE_CLIPS[split]+TRANSITION_CLIPS[split])//8


def planned(smoke=False):
    for split_index, (split, (frames, seqs)) in enumerate(SPLITS.items()):
        ordinal = 0
        for kind, weight in COMPOSITION.items():
            total = 10 if smoke else frames*weight//100
            for offset in range(0, total, 100):
                yield dict(split=split, kind=kind, seed=17_130_100+split_index*100_000+ordinal,
                           frames=min(100, total-offset), clips=0,
                           ordinal=ordinal)
                ordinal += 1
        for offset in range(0, 8 if smoke else seqs, 8):
            yield dict(split=split, kind='sequence', seed=17_130_100+split_index*100_000+ordinal,
                       frames=0, clips=8, ordinal=ordinal)
            ordinal += 1


def board_reset(env, job):
    env.reset(job['seed'])
    env.choose_cards(DECK)
    kind = job['kind']
    if kind == 'sparse':
        return
    if kind == 'dense' and job['ordinal'] % 2 == 0:
        preset = configured_preset('classic-eight')
    else:
        plants = list(DEFENSE)
        if kind == 'effects' or transition_shard(job):
            plants.extend((card, row, col, 0) for card, row, col in (
                (14, 0, 2), (14, 1, 2), (14, 4, 2), (14, 5, 2),
                (2, 0, 7), (2, 1, 7), (2, 4, 6), (2, 5, 7), (15, 4, 7),
                (15, 0, 8), (15, 1, 8), (15, 5, 8)))
        if late_phase_shard(job):
            plants.extend((card,row,col,0) for row in (2,3) for col in (7,8) for card in (16,23))
        if kind == 'negative':
            plants = [(1, row, (row+job['ordinal'])%6+1, 0) for row in (0, 1, 4, 5)]
        preset = (5000, len(plants), 0, *(v for item in plants for v in item), 0)
    env._call('v8_preset '+' '.join(map(str, preset)))


def scene_setup(env, job, rng, scene, events):
    kind = job['kind']

    def command(value):
        response = env._call(value)
        events.append(dict(scene=scene, tick=response['battle_tick'], command=value))
        return response

    command('v17_clear')
    env.advance(1)
    permutation = list(range(len(CLASSES)))
    rng.shuffle(permutation)
    phase_cases = FAST_PHASES if job.get('sample_hz')==20 else LATE_PHASES
    late = phase_cases[(scene+job['ordinal']) % len(phase_cases)] if late_phase_shard(job) else None
    transition = TRANSITIONS[(scene+job['ordinal']) % len(TRANSITIONS)] if transition_shard(job) and not late else None
    if late:
        picks = [CLASS_ID[slug] for slug in late[1]]
        if late[0]=='sled_board':
            command(f"v17_spawn {int(CLASSES[CLASS_ID['zamboni']].kind)} 4 {rng.randrange(395,490)}")
            env.advance(225)
    elif transition:
        picks = list(dict.fromkeys([CLASS_ID[slug] for slug in transition[1]]+permutation[:5]))
    elif kind == 'negative':
        picks = [] if scene%2 else [CLASS_ID['normal'], CLASS_ID['cone']]
    elif kind == 'sparse':
        picks = permutation[:2+scene%3]
    elif kind == 'dense':
        picks = permutation[:10+scene%5]
        if scene%2:
            picks[6:9] = [picks[0], picks[1], picks[1]]
    else:
        main = RARE[(job['ordinal']*3+scene)%len(RARE)]
        picks = list(dict.fromkeys((main, *permutation[:6])))
        if kind == 'effects':
            picks.extend(CLASS_ID[k] for k in ('normal', 'cone', 'bucket', 'ladder', 'snorkel'))
    common = rng.randrange(485, 655)
    lane = rng.choice((0, 1, 4, 5))
    water_lane = rng.choice((2, 3))
    for index, cls in enumerate(picks):
        species = CLASSES[cls]
        water = species.lane == 'water'
        choices = (2, 3) if water else (0, 1, 4, 5)
        crowded = kind == 'dense' or (kind == 'rare' and scene%3 == 1)
        row = ((water_lane if water else lane) if crowded and index%4 else rng.choice(choices))
        x = common+rng.randrange(-65, 70) if crowded else rng.randrange(395, 775)
        if late and species.slug in ('snorkel','dolphin'):
            row, x = (3 if species.slug=='snorkel' else 2), rng.randrange(709,720)
        elif late and species.slug=='digger':
            row, x = (scene%2), rng.randrange(60,78)
        elif late and species.slug in ('bobsled','zamboni'):
            row, x = 4, rng.randrange(737,785)
        elif late and species.slug=='balloon':
            row, x = 5, rng.randrange(545,685)
        elif transition and species.slug in ('snorkel', 'dolphin'):
            row = 3 if species.slug == 'snorkel' else 2
            x = rng.randrange(490, 546)
        elif transition and species.slug in ('ladder','pole','gargantuar','redeye'):
            row, x = 0, rng.randrange(485, 555)
        elif species.slug == 'snorkel':
            x = rng.randrange(560, 705)
        command(f'v17_spawn {int(species.kind)} {row} {x}')
    # Select phases by rolling actual simulation. No phase, equipment or physics fields are forced.
    pre_roll = late[2]+rng.randrange(-12,13) if late else rng.choice((25,60,105,170,245)) if kind!='negative' else 20
    if late and late[0]=='jack_open':
        actors = env.observe()['board']['zombie_details']
        timers = [row['phase_ticks'] for row in actors if row['type']==CLASSES[CLASS_ID['jack']].kind]
        if timers:
            pre_roll = max(1,min(timers)-rng.randrange(25,47))
    env.advance(pre_roll)

    def trigger():
        if late:
            variant = late[0]
            if variant == 'balloon_pop':
                for actor in env.observe()['board']['zombie_details']:
                    if actor['type']==CLASSES[CLASS_ID['balloon']].kind and actor['flying_hp']:
                        command(f'v17_damage {actor["id"]} {actor["flying_hp"]}')
            if variant in ('digger_walk','bungee_exit'):
                for actor in env.observe()['board']['zombie_details']:
                    if actor['type']==CLASSES[CLASS_ID['gargantuar']].kind and not actor.get('dying'):
                        command(f'v17_damage {actor["id"]} 1800')
            return variant
        if transition:
            variant = transition[0]
            state = env.observe()['board']
            if variant in ('freeze','doom'):
                key = 14 if variant == 'freeze' else 15
                plant = next((p for p in state['plant_details'] if p['type'] == key), None)
                if plant:
                    command(f'v17_special {plant["id"]}')
            elif variant == 'ice_core':
                command(f'v17_visual_fixture ice_core {common} {rng.randrange(230, 425)}')
            elif variant in ('gear_loss','imp_throw'):
                damage = {'cone':430,'bucket':1300,'screen':1200,'newspaper':280,'gargantuar':1800}
                amounts = {CLASSES[CLASS_ID[name]].kind: value for name,value in damage.items()}
                for row in state['zombie_details']:
                    amount = amounts.get(row['type'])
                    if amount and not row.get('dying'):
                        command(f'v17_damage {row["id"]} {amount}')
            return variant
        if kind == 'effects':
            choice = ('freeze', 'cherry', 'doom', 'ice_core', 'equipment', 'doom')[(scene+job['ordinal'])%6]
            state = env.observe()['board']
            if choice == 'ice_core':
                command(f'v17_visual_fixture ice_core {common} {rng.randrange(230, 425)}')
            elif choice == 'equipment':
                for row in state['zombie_details']:
                    amount = {0: 230, 2: 430, 4: 1300, 5: 280, 6: 1200, 20: 450}.get(row['type'])
                    if amount and not row.get('dying'):
                        command(f'v17_damage {row["id"]} {amount}')
            else:
                picked = next((p for p in state['plant_details'] if p['type'] == {'freeze':14, 'cherry':2, 'doom':15}[choice]), None)
                if picked:
                    command(f'v17_special {picked["id"]}')
                else:
                    ice = next((p for p in state['plant_details'] if p['type'] == 14),None)
                    choice = 'freeze' if ice else 'ice_core'
                    command(f'v17_special {ice["id"]}' if ice else
                            f'v17_visual_fixture ice_core {common} {rng.randrange(230,425)}')
            return choice
        if kind == 'negative' or (kind == 'sequence' and scene%4 == 2):
            actors = env.observe()['board']['zombie_details']
            for row in actors:
                if row['type'] in (0, 2) and not row.get('dying'):
                    command(f'v17_damage {row["id"]} {430 if row["type"] == 2 else 230}')
            return 'debris' if actors else 'empty'
        return None

    return trigger


def thumbnail(rgb):
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA)


def shard(root, job, engine_hash):
    cv2.setNumThreads(1)
    rng = random.Random(job['seed'])
    directory = root/job['split']/f"{job['ordinal']:03d}-{job['kind']}"
    if (directory/'manifest.json').is_file():
        summary = read_json(directory/'manifest.json')
        if summary['plan'] != job or summary['engine_sha256'] != engine_hash or digest(directory/'labels.jsonl') != summary['labels_sha256']:
            raise ValueError(f'Shard configuration or labels changed: {directory}')
        return summary
    if directory.exists():
        raise ValueError(f'Incomplete shard requires recovery: {directory}')
    temporary = root/'pending'/f"{job['split']}-{job['ordinal']:03d}-{os.getpid()}-{uuid4().hex[:8]}"
    (temporary/'images').mkdir(parents=True, exist_ok=False)
    directory.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    phases, events, rows, local_hashes, shots = phase_labels(), [], [], set(), []
    counts = Counter()
    with (temporary/'labels.jsonl').open('x', encoding='utf8') as labels, PortableEnv(
            ENGINE, steam_resources(DEFAULT_CONFIG), scenario='pool_endless', render='hidden-draw', preset=True,
            first_aid=True, diagnostic_events='summary', compiled_cache=CACHE) as env:
        board_reset(env, job)
        scene_count = job['clips'] or (job['frames']+9)//10
        for scene in range(scene_count):
            trigger = scene_setup(env, job, rng, scene, events)
            past = []
            target = 32 if job['clips'] else min(10, job['frames']-len(rows))
            first = len(rows)
            effect = None
            trials = 0
            while len(rows)-first < target:
                trials += 1
                if trials > target*8:
                    raise RuntimeError(f'Scene could not supply distinct requested frames: {job}, scene {scene}')
                if len(rows)-first == (8 if job['clips'] else 0) and effect is None and trials <= (9 if job['clips'] else 1):
                    effect = trigger()
                env.advance(100//job.get('sample_hz',10) if job['clips'] else rng.randrange(20, 63))
                rgb, annotation = capture(env, phases, verify=len(rows) in (0, 1))
                rgb_sha = hashlib.sha256(rgb).hexdigest()
                if not job['clips']:
                    thumb = thumbnail(rgb)
                    # Adjacent detector examples must change beyond negligible redraw drift.
                    if rgb_sha in local_hashes or any(cv2.absdiff(thumb, ref).mean() < .30 for ref in past):
                        counts['near_duplicate_rejected'] += 1
                        continue
                    past = (past+[thumb])[-3:]
                local_hashes.add(rgb_sha)
                identifier = len(rows)
                image = f'images/{identifier:05d}.png'
                if not cv2.imwrite(str(temporary/image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f'Failed to encode {image}')
                row = dict(frame_id=identifier, scene_id=f'{job["seed"]}:{scene}', group=scene, seed=job['seed'],
                           split=job['split'], kind=job['kind'], effect=effect, image=image,
                           sha256=digest(temporary/image), rgb_sha256=rgb_sha,
                           tick=annotation['tick'], pts_us=annotation['tick']*10_000)
                labels.write(json.dumps({**row, **annotation}, separators=(',', ':'))+'\n')
                rows.append(row)
                for e in annotation['entities']:
                    counts['native_instances'] += 1
                    if e['alive'] and e['visible_pixels']:
                        counts['visible:'+e['appearance']] += 1
                        counts['type:'+str(e['visible_class'])] += 1
                        counts['phase:'+str(e['phase_name'])] += 1
                        counts['frozen'] += e['frozen_ticks'] > 0
                    elif not e['visible_pixels']:
                        counts['hidden'] += 1
                counts.update('part:'+p['category'] for p in annotation['parts'] if p['visible_pixels'])
                for name in ('fog', 'ice_core', 'ice_trap', 'doom_smoke', 'explosion'):
                    counts['effect:'+name] += name in annotation['effects']
            shots.append(dict(scene_id=rows[first]['scene_id'], first=first, frames=len(rows)-first,
                              start_tick=rows[first]['tick'], end_tick=rows[-1]['tick'], effect=effect))
        session = str(env.directory)
    pq.write_table(pa.Table.from_pylist(rows), temporary/'index.parquet', compression='zstd')
    atomic_json(temporary/'events.json', events)
    result = dict(seed=job['seed'], engine_sha256=engine_hash, frames=len(rows), plan=job, session=session,
                  scenes=shots, seconds=perf_counter()-start, counts=dict(counts), unique_rgb=len(local_hashes),
                  labels_sha256=digest(temporary/'labels.jsonl'), label_status='formal_captured',
                  image_index_sha256=digest(temporary/'index.parquet'))
    atomic_json(temporary/'manifest.json', result)
    temporary.replace(directory)
    return result


def run(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free < 25*1024**3 and not args.smoke:
        raise OSError('Formal lossless collection needs at least 25 GiB of free space')
    jobs = list(planned(args.smoke))
    if args.kind:
        jobs = [j for j in jobs if j['kind'] in args.kind]
    if args.select:
        jobs = [j for j in jobs if f'{j["split"]}:{j["ordinal"]}' in args.select]
        if len(jobs)!=len(set(args.select)):
            raise ValueError('Some requested shard IDs do not exist')
    if args.limit:
        jobs = jobs[:args.limit]
    if args.fast_review:
        if not jobs or not all(late_phase_shard(j) for j in jobs):
            raise ValueError('Fast optical review requires explicitly selected late-phase sequence shards')
        jobs = [dict(j,seed=j['seed']+4_000_000,sample_hz=20) for j in jobs]
    if not args.smoke and not args.select and not args.limit:
        jobs.sort(key=lambda j: (0 if j['kind']=='effects' else 1, j['ordinal'],j['split']))
    identity = digest(ENGINE)
    marker = directory/'engine.json'
    if marker.exists() and read_json(marker)['sha256'] != identity:
        raise ValueError('The collection root already pins a different executable')
    if not marker.exists():
        atomic_json(marker, dict(sha256=identity, path=str(ENGINE), smoke=args.smoke))
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(shard, directory, job, identity): job for job in jobs}
        for future in as_completed(pending):
            try:
                result = future.result()
            except Exception as error:
                failures.append(dict(plan=pending[future], error=str(error)))
                print(json.dumps(failures[-1], separators=(',', ':')), flush=True)
                continue
            print(json.dumps({key: result[key] for key in ('plan', 'seconds', 'frames', 'unique_rgb')},
                             separators=(',', ':')), flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} shards failed. Successful shards can be resumed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=5, type=int)
    parser.add_argument('--kind', choices=(*COMPOSITION, 'sequence'), nargs='+')
    parser.add_argument('--select', nargs='+', metavar='SPLIT:ORDINAL')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--fast-review',action='store_true',help='Capture independent 20 Hz audit clips in a separate output')
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Worker and limit counts must be positive')
    run(args)


if __name__ == '__main__':
    main()
