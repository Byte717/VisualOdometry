"""X28 step 1, part on iLab: the middle truth depth z_med of every whole photo of HAMMER, NYUv2 and iBims-1, read exactly as X22 read the truth.
Rules: experiments/X28_hammer_ruler/RULES.md, section 2.1 and C3(a). CPU, no depth model, no download.
usage: X28_COMMIT=<commit> python step1_zmed.py <vo folder> <list.json> <out.jsonl> [processes=4]
Writes one line per photo: set, id, place, z_med (m), z_med of 1.10 x truth, n_valid, height, width, sha256 of depth.png and image.jpg, near/far/unit of depth.png.
Prints the sha256 of every input and of itself, and the commit it was given (the host has no git checkout)."""
import hashlib
import json
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SETS = ('HAMMER', 'NYUv2', 'iBims-1')
SIZE = {'HAMMER': (1664, 832), 'NYUv2': (640, 480), 'iBims-1': (640, 480)}        # as code/x22/run.py; _load_instance does not use it
LOCKED = ('delivery_area', 'pipes', 'terrace')
G = {}


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def init(vo, lst):
    """Each worker: the pinned MoGe loader as code/ra/prep_mogeeval.py imports it (its threading helper stubbed), one loader per set, the list of X22."""
    sys.path[:0] = [f'{vo}/code/third_party/moge_pinned', f'{vo}/code/third_party/utils3d_moge_pinned', f'{vo}/code/ra']
    p = types.ModuleType('pipeline'); p.Sequential = p.Parallel = lambda *a, **k: None; p.Buffer = lambda *a, **k: None; sys.modules['pipeline'] = p
    from moge.test.dataloader import EvalDataLoaderPipeline
    import depth_guard
    G['guard'] = depth_guard; G['vo'] = vo; G['list'] = lst; G['L'] = {}
    for s in SETS:
        L = EvalDataLoaderPipeline(f'{vo}/data/moge_eval/{s}', *SIZE[s]); L.filenames = [i for i, _ in lst[s]]; G['L'][s] = L      # the loader's own list replaced by X22's, as run.py does


def one(job):
    from PIL import Image
    s, k = job; i, place = G['list'][s][k]; q = G['L'][s]._load_instance(k); assert q['filename'] == i
    rgb = q['image']; h, w = rgb.shape[:2]
    d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float32)             # X22's truth for frame W (run.py, Photos.read)
    d = G['guard'].require_saved(d, (h, w), 'truth', f'{s} {i}')                                         # DEPTH_GUARD: same size as the photo
    v = d[d > 0].astype(np.float64); z = float(np.median(v)); z11 = float(np.median((d.astype(np.float64)*1.10)[d > 0]))
    folder = f'{G["vo"]}/data/moge_eval/{s}/{i}'; info = Image.open(f'{folder}/depth.png').info
    return dict(set=s, id=i, place=place, z_med=z, z_med_x110=z11, n_valid=int(v.size), height=h, width=w, sha_depth=sha(f'{folder}/depth.png'), sha_image=sha(f'{folder}/image.jpg'),
                near=info.get('near'), far=info.get('far'), unit=info.get('unit'))


def main(argc: int, *argv: str) -> int:
    vo, lpath, out = argv[1:4]; n = int(argv[4]) if argc > 4 else 4; lst = json.load(open(lpath))
    assert not any(x in i for x in LOCKED for s in lst for i, _ in lst[s] if s == 'ETH3D')
    me = os.path.abspath(__file__); commit = os.environ.get('X28_COMMIT'); assert commit, 'give X28_COMMIT (the committed rules)'
    print('X28 step1_zmed; commit given:', commit, '; this host has no git checkout', flush=True)
    for p in (me, lpath, f'{vo}/code/ra/depth_guard.py', f'{vo}/code/third_party/moge_pinned/moge/test/dataloader.py', f'{vo}/code/third_party/moge_pinned/moge/utils/io.py'):
        print('sha256', sha(p), p, flush=True)
    jobs = [(s, k) for s in SETS for k in range(len(lst[s]))]; rows = []
    with ProcessPoolExecutor(n, initializer=init, initargs=(vo, lst)) as ex, open(out, 'w') as f:
        for r in ex.map(one, jobs, chunksize=4): rows.append(r); f.write(json.dumps(r)+'\n'); f.flush()
    for s in SETS:
        R = [r for r in rows if r['set'] == s]; dig = hashlib.sha256(''.join(f'{r["id"]} {r["sha_depth"]} {r["sha_image"]}\n' for r in sorted(R, key=lambda r: r['id'])).encode()).hexdigest()
        bad = [r['id'] for r in R if abs(np.log(r['z_med_x110']/r['z_med'])-np.log(1.10)) >= 1e-6]
        print(f'{s}: {len(R)} photos (list {len(lst[s])}); sha256 of the per-photo input hashes {dig}; z_med {min(r["z_med"] for r in R):.3f} to {max(r["z_med"] for r in R):.3f} m; '
              f'C3(a) truth x1.10 moves ln z_med by .0953102 within 1e-6: {len(R)-len(bad)} of {len(R)}' + (f'; FAILS on {bad[:5]}' if bad else ''), flush=True)
    print('sha256 of the output', sha(out), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
