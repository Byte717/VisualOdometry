"""Training frames for the scale-backbone control (Block D). Train-bucket scenes only; every scene used by S6/S7 dev or inner roles is excluded.
usage: python prep_train.py ark|av2 <exclude.json> <out dir> [max scenes]   (resumable; keeps a per-scene .idx)"""
import csv
import hashlib
import io
import json
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import prep_video as pv


def bucket(ds, g):
    return int(hashlib.sha256(f'v6split1:{ds}:{g}'.encode()).hexdigest(), 16) % 100


def job(a):
    kind, g, out = a
    if os.path.exists(f"{out}/{g['scene']}.idx"):
        return 1
    try:
        pv.N = 4 if kind == 'ark' else 6
        r = (pv.ark if kind == 'ark' else pv.av2)(g)
        r = [x for x in r if (x[2] > 0).mean() > (.25 if kind == 'ark' else .002)]
        pv.save(out, g['dataset'], g['scene'], r); return 1
    except Exception as e:
        print('FAILED', g['scene'], repr(e)[:200], flush=True); return 0


def main(argc, *argv):
    kind, ex, out = argv[1:4]; mx = int(argv[4]) if argc > 4 else 10**9; os.makedirs(out, exist_ok=True); ex = set(json.load(open(ex))); gs = []
    if kind == 'ark':
        by = {}
        for r in csv.DictReader(io.StringIO(pv.get(f'{pv.ARK}/upsampling/metadata.csv').decode())):
            by.setdefault(r['visit_id'], []).append(r)
        for v, l in by.items():
            if v not in ex and bucket('arkitscenes', v) < 60:
                r = min(l, key=lambda x: hashlib.sha256(('blockD:'+x['video_id']).encode()).hexdigest()); gs.append(dict(dataset='ARKitScenes', scene=v, info=dict(video=r['video_id'], sky=r['sky_direction'], fold=r['fold'])))
    else:
        t = ET.fromstring(pv.get(f'{pv.S3}?list-type=2&prefix={pv.ROOT}train/&delimiter=/&max-keys=1000')); ns = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
        for c in t.findall('s:CommonPrefixes', ns):
            l = c.find('s:Prefix', ns).text.rstrip('/').split('/')[-1]
            if l not in ex and bucket('av2', l) < 60:
                gs.append(dict(dataset='Argoverse2', scene=l, info=dict(split='train')))
    gs = sorted(gs, key=lambda g: hashlib.sha256(('blockD:'+g['scene']).encode()).hexdigest())[:mx]; print(kind, len(gs), 'scenes', flush=True)
    with ProcessPoolExecutor(8) as e:
        ok = sum(e.map(job, [(kind, g, out) for g in gs]))
    with open(f'{out}/index.jsonl', 'w') as f:
        for p in sorted(x for x in os.listdir(out) if x.endswith('.idx')):
            f.write(open(f'{out}/{p}').read())
    print('DONE', kind, ok, 'of', len(gs), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
