"""Load X22 whole-photo records and published (DIMED) per-photo errors into aligned arrays.

Blind replication, audit A1, group G08b_s8_whole_text__b. Reads only raw per-photo files.
"""
import gzip
import json
import os
import re

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
X22 = os.path.join(ROOT, 'results/x22/records.jsonl.gz')
NPZ = os.path.join(ROOT, 'results/dimed_errors/errors_44runs.npz')
X17 = os.path.join(ROOT, 'results/x17/records.jsonl')

SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SETS6 = [s for s in SETS7 if s != 'DIODE']
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
CAMS = ['U', 'K']


def pub_run(model, cam):
    return model if cam == 'U' else model + '_withK'


def my_place(s, fn):
    """Places from the paper's section 3.1 definition, built from the file name."""
    if s == 'NYUv2':
        return 'b%d' % (int(fn) // 8)          # blocks of 8 photo numbers
    if s == 'DDAD':
        m = re.match(r'val/(\d+)/CAMERA_\d+', fn)
        return 'b%d' % (int(m.group(1)) // 80)  # blocks of 80 frame numbers
    if s == 'KITTI':
        return fn.split('/')[0]                 # drive
    if s == 'ETH3D':
        return fn.split('/')[0]                 # scene
    if s == 'HAMMER':
        return fn.split('_')[0]                 # scene (sceneNN)
    if s == 'iBims-1':
        return fn                               # every photo its own place
    if s == 'DIODE':
        return None                             # taken from the stored place label (scan)
    raise ValueError(s)


def load():
    z = np.load(NPZ, allow_pickle=False)
    E = z['E']
    runs = [str(r) for r in z['runs']]
    ds = z['ds'].astype(str)
    pl = z['pl'].astype(str)
    fn = z['fn'].astype(str)
    recs = [json.loads(l) for l in gzip.open(X22, 'rt')]
    x22 = {}
    for r in recs:
        x22[(r['set'], r['id'], r['model'], r['frame'], r['cam'])] = r
    data = {}
    for s in SETS7:
        m = ds == s
        f = fn[m]
        order = np.argsort(f, kind='stable')
        f = f[order]
        Es = E[m][order]
        pls = pl[m][order]
        if s == 'DIODE':
            place = np.array(pls)
        else:
            place = np.array([my_place(s, x) for x in f])
        d = {'fn': f, 'place': place, 'stored_place': pls, 'pub': {}, 'W': {}, 'L': {}, 'R': {}, 'x22place': None}
        for mo in MODELS:
            for c in CAMS:
                d['pub'][(mo, c)] = Es[:, runs.index(pub_run(mo, c))]
        if s != 'DIODE':
            xp = []
            for mo in MODELS:
                for c in CAMS:
                    vals = np.full(len(f), np.nan)
                    for i, x in enumerate(f):
                        r = x22.get((s, x, mo, 'W', c))
                        if r is not None:
                            vals[i] = r['e']
                    d['W'][(mo, c)] = vals
                    for fr in ('L', 'R'):
                        vals = np.full(len(f), np.nan)
                        any_ = False
                        for i, x in enumerate(f):
                            r = x22.get((s, x, mo, fr, c))
                            if r is not None:
                                vals[i] = r['e']
                                any_ = True
                        if any_:
                            d[fr][(mo, c)] = vals
            d['x22place'] = np.array([x22[(s, x, 'moge2', 'W', 'U')]['place'] if (s, x, 'moge2', 'W', 'U') in x22 else None for x in f], dtype=object)
        else:
            for mo in MODELS:
                for c in CAMS:
                    d['W'][(mo, c)] = d['pub'][(mo, c)].copy()   # DIODE: loader changes nothing; published errors stay
        data[s] = d
    return data, recs, runs, z


if __name__ == '__main__':
    data, recs, runs, z = load()
    for s in SETS7:
        d = data[s]
        nW = {k: int(np.isfinite(v).sum()) for k, v in d['W'].items()}
        print(s, 'photos', len(d['fn']), 'places(mine)', len(set(d['place'])),
              'W finite min/max', min(nW.values()), max(nW.values()))
        if d['x22place'] is not None:
            # compare partition of my places with x22's stored place labels
            pairs = set(zip(d['place'], d['x22place']))
            a = len(set(d['place'])); b = len(set(d['x22place'])); c = len(pairs)
            print('   x22 place labels:', b, 'distinct; joint', c, '-> same partition' if a == b == c else '-> DIFFERENT partition')
            sp = len(set(d['stored_place']))
            print('   npz stored place labels distinct:', sp)
