"""Claim 1, dry run only: the ONE Wanderland scene that was opened for a format check (groups/wanderland_seen.txt; never scored).
Its photos were not on the disk. Same functions as the scored scenes: one() of wander_fetch.py, raw_side() of ruler_fetch.py. No photo is displayed, no model is run."""
import csv
import hashlib
import json
import os
import sys


def main(argc: int, *argv: str) -> int:
    base = f'/freespace/local/{os.environ["USER"]}/'; here = base+'datasets/_scripts/'; sys.path.insert(0, here); import ruler_fetch as rf
    O = base+'fresh_test/wanderland/'; name = open(argv[1]).read().split(); assert len(name) == 1; name = name[0]; assert name in open(O+'SEEN_DO_NOT_SCORE.txt').read(), 'not the opened scene'
    assert name not in json.load(open(O+'picked_places.json'))['picked'], 'this scene is on the scored list'
    r = [r for r in csv.DictReader(open(O+'meta/manifest.csv')) if r['scene_id'] == name and r['release_version'] == 'v1']; assert len(r) == 1, len(r); r = r[0]; print({k: r[k] for k in ('scene_id', 'release_version', 'quality_tier')}, flush=True)
    src = open(here+'wander_fetch.py').read(); ns = dict(vars(rf), O=O); exec(src[src.index('def one(r):'):src.index("if __name__ == '__main__'")], ns); d = f'{O}scenes/{name}/'
    a = ns['one'](r); print('one', a, flush=True); assert not str(a).startswith('failed'); b = rf.raw_side(d, r['data_path']); print('raw_side', b, flush=True); assert not str(b).startswith('failed')
    h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]; print('same as the files of the format check:', {n: h(d+n) == h(O+'_one/'+n) for n in ('transforms.json', 'images.bin', 'raw_pcd.ply')}); print(sorted(os.listdir(d))); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
