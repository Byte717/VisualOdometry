"""E0: GT-free pairwise alignment fits for every directed pair of every scene, for three depth sources (committee = per-pixel geometric mean of ViT-L and FoundationGeo; ViT-L; FoundationGeo)
and both regimes. Inputs: cached inference maps (fed grid), K, TRUE poses. NO ground-truth depth is loaded. Output: e0/pairs_<dataset>.jsonl (one row per scene x regime x source with all fits).
Usage: e0_pairs.py dataset=arkitscenes|eth3d|av2 [limit=N] [procs=4]"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
from depthModelMax.v6.mv import consensus as CS

SRC = ('committee', 'A.vitl', 'foundationgeo')
STEP = 8


def depth_of(source, vid, regime):
    key, okk = ('dU', 'oU') if regime == 'U' else ('dK', 'oK')
    def one(f):
        z = S.load_pred(f, vid)
        if 'failed' in z:
            return None, None
        return z[key].astype(np.float64), z[okk]
    if source == 'committee':
        a, oa = one('A.vitl'); b, ob = one('foundationgeo')
        if a is None or b is None:
            return None, None
        ok = oa & ob & (a > 0) & (b > 0)
        d = np.where(ok, np.exp(0.5 * (np.log(np.where(ok, a, 1.0)) + np.log(np.where(ok, b, 1.0)))), 0.0)
        z = S.load_pred('A.vitl', vid)
        return d, z
    d, ok = one(source)
    if d is None:
        return None, None
    return np.where(ok & (d > 0), d, 0.0), S.load_pred(source, vid)


def K_fed_of(z):
    return tuple(float(x) for x in z['K_fed'])


def scene_row(args):
    torch.set_num_threads(2)
    dataset, scene, vids, poses = args
    out = []
    for regime in ('U', 'K'):
        for source in SRC:
            views, ids = [], []
            for vid in vids:
                d, z = depth_of(source, vid, regime)
                if d is None:
                    continue
                views.append(CS.View(vid, torch.from_numpy(d), K_fed_of(z), poses[vid]))
                ids.append(vid)
            if len(views) < 2:
                continue
            t0 = time.time()
            fits = CS.pair_graph(views, step=STEP)
            out.append({'dataset': dataset, 'scene': scene, 'regime': regime, 'source': source, 'ids': ids, 'seconds': time.time() - t0,
                        'fits': [{'i': i, 'j': j, **{k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in f.items()}} for (i, j), f in fits.items()]})
    return out


def scenes(dataset):
    if dataset == 'arkitscenes':
        by = {}
        for vid, r in S.ark_records().items():
            by.setdefault(r['visit'], []).append(vid)
        res = []
        for sc, vids in sorted(by.items()):
            vids = sorted(vids, key=lambda v: (not S.ark_records()[v]['cohort'], v))
            res.append((dataset, sc, vids, {v: S.ark_pose(S.ark_records()[v]) for v in vids}))
        return res
    if dataset == 'eth3d':
        by = {}
        for vid, r in S.eth3d_records().items():
            by.setdefault(r['scene'], []).append(vid)
        res = []
        for sc, vids in sorted(by.items()):
            res.append((dataset, sc, sorted(vids), {v: np.array(S.eth3d_records()[v]['T_wc']) for v in vids}))
        return res
    raise ValueError(dataset)


def main(argc, *argv):
    o = dict(a.split('=', 1) for a in argv[1:argc])
    ds = o['dataset']
    sc = scenes(ds)[:int(o.get('limit', 10 ** 9))]
    out = S.S5 / 'e0' / f'pairs_{ds}.jsonl'
    done = set()
    if out.exists():
        done = {(json.loads(l)['scene']) for l in out.read_text().splitlines()}
    sc = [s for s in sc if s[1] not in done]
    t0 = time.time()
    with mp.get_context('fork').Pool(int(o.get('procs', 4))) as pool, open(out, 'a') as fh:
        for k, rows in enumerate(pool.imap_unordered(scene_row, sc)):
            for r in rows:
                fh.write(json.dumps(r) + '\n')
            fh.flush()
            if (k + 1) % 5 == 0:
                print(ds, k + 1, len(sc), f'{time.time() - t0:.0f}s', flush=True)
    print('done', ds, len(sc), f'{time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
