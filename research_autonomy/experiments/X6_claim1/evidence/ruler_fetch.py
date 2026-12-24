"""Claim 1, FRESH TEST side files. No photo is displayed and no depth model is run.
 trucks  key-frame camera and laser files of the ruler-only scenes (never scored), into fresh_test/ruler_only/truckscenes/raw
 wander  the 40 ruler-only Wanderland scenes, same photo rule as the scored ones, into fresh_test/ruler_only/wanderland/scenes
 extra   12 more ruler-only Wanderland scenes, named by the lead session on 2026-12-23 (ruler12_extra.json), same method and folder
 fish    for the 169 scored scenes: the raw fisheye twins of the three photos already taken, lens values, and the folder layout x6_truth.py reads"""
import os, sys, json, tarfile, zlib; sys.path.insert(0, f'/freespace/local/{os.environ["USER"]}/datasets/_scripts')
from ex_common import *
F = B + 'fresh_test/'; H = 'https://huggingface.co/datasets/ai4ce/wanderland/resolve/2ef8b26ff077af751bb37440b5d8fc6b27f8acbc/'; HERE = B + 'datasets/_scripts/'
def raw_side(d, path):
    """transforms.json, sparse/0 and the raw fisheye files with the same names as the straightened photos in done.json"""
    if os.path.exists(d + 'raw_done.json'): return 'have'
    P = H + path + '/'; os.makedirs(d + 'sparse/0', exist_ok=True); os.makedirs(d + 'fisheye', exist_ok=True)
    for n in ('cameras.bin', 'images.bin'):
        if not os.path.exists(d + 'sparse/0/' + n): os.link(d + n, d + 'sparse/0/' + n)
    b = get(P + 'transforms.json'); json.loads(b); open(d + 'transforms.json', 'wb').write(b); open(d + 'fisheye_mask.tar.gz', 'wb').write(get(P + 'fisheye_mask.tar.gz'))
    want = {os.path.splitext(os.path.basename(n))[0] for n in json.load(open(d + 'done.json'))['frames']}; got = {}; read = 0
    with polite(direct(P + 'fisheye.tar.gz'), 'bytes=0-', timeout=120) as q:
        t = tarfile.open(fileobj=q, mode='r|gz')
        for m in t:
            k = os.path.splitext(os.path.basename(m.name))[0]
            if m.isfile() and k in want and m.size < 5e7:
                b = t.extractfile(m).read(); assert len(b) == m.size and b[:2] == b'\xff\xd8'; open(d + f'fisheye/{k}.jpg', 'wb').write(b); got[k] = m.size
            if len(got) == len(want): break
    if len(got) != len(want): return f'failed: {len(got)} of {len(want)} fisheye photos found'
    json.dump(got, open(d + 'raw_done.json', 'w')); return got
def trucks():
    src = open(HERE + 'truck_fetch.py').read(); ns = {'__name__': 'ruler'}; a = "O = B + 'fresh_test/truckscenes/'"; assert src.count(a) == 1
    os.makedirs(F + 'ruler_only/truckscenes', exist_ok=True); R = json.load(open(HERE + 'ruler_scenes.json')); scored = {r['scene'] for r in json.load(open(F + 'truckscenes/picked_places.json'))}; assert not scored & {r['scene'] for r in R}, 'a ruler scene is a scored one'
    json.dump(R, open(F + 'ruler_only/truckscenes/picked_places.json', 'w'), indent=0); exec(src.replace(a, "O = B + 'fresh_test/ruler_only/truckscenes/'"), ns); ns['fetch'](limit=6e9)
def wander(names='ruler40.json'):
    src = open(HERE + 'wander_fetch.py').read(); O = F + 'ruler_only/wanderland/'; os.makedirs(O + 'scenes', exist_ok=True); ns = dict(globals(), O=O); exec(src[src.index('def one(r):'):src.index("if __name__ == '__main__'")], ns)
    R = json.load(open(HERE + names)); scored = set(json.load(open(F + 'wanderland/picked_places.json'))['picked']); assert not scored & {r['scene_id'] for r in R}, 'a ruler scene is a scored one'
    if not os.path.exists(O + names): json.dump(R, open(O + names, 'w'), indent=0)
    def one(r):
        a = ns['one'](dict(scene_id=r['scene_id'], data_path=r['data_path'], quality_tier=r['tier'])); return a if isinstance(a, str) and a.startswith('failed') else [a, raw_side(f"{O}scenes/{r['scene_id']}/", r['data_path'])]
    if shutil.disk_usage(F).free < 60e9: raise SystemExit('too little space')
    run(R, one, O + 'scenes', 45e9, 3)
def fish():
    import csv
    p = {r['scene_id']: r['data_path'] for r in csv.DictReader(open(F + 'wanderland/meta/manifest.csv'))}; L = json.load(open(F + 'wanderland/picked_places.json'))['picked']; done = [s for s in L if os.path.exists(F + f'wanderland/scenes/{s}/done.json')]
    print(len(L), 'scored scenes,', len(done), 'with files', flush=True); run(done, lambda s: raw_side(F + f'wanderland/scenes/{s}/', p[s]), F + 'wanderland/scenes', 160e9, 3)
if __name__ == '__main__': dict(trucks=trucks, wander=wander, extra=lambda: wander('ruler12_extra.json'), fish=fish)[sys.argv[1]]()
