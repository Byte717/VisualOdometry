"""Part A, whole program: run_a.py PHOTO_ROOT NAMES OUT_FOLDER [--ratio-both]"""
import threads  # noqa
import collections
import json
import multiprocessing as mp
import os
import sys
import time
import numpy as np
import geo
import judge
import matching
import pairs as pm

ROOT = OUT = None
BOTH = False


def f_job(n):
    f = matching.features(os.path.join(ROOT, pm.rel_path(n)))
    if f is not None:
        np.savez(os.path.join(OUT, 'feat', n + '.npz'), xy=f[0], d=f[1])
    return n, None if f is None else len(f[0])


def load(n):
    p = os.path.join(OUT, 'feat', n + '.npz')
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    return z['xy'], z['d']


def p_job(a):
    i, pr = a
    m = matching.match(load(pr['a']), load(pr['b']), BOTH)
    r = dict(pr, i=i, reason=m['reason'], n_match=m['n_match'], n_in=m['n_in'], cells=m['cells'])
    if m['reason']:
        return r, None
    p1, p2 = m['p1'], m['p2']
    r['f'], r['turn'], r['cost'] = geo.free_fit(p1, p2, m['H'])
    q = np.c_[p1, np.ones(len(p1))] @ m['H'].T
    r['h_miss'] = float(np.median(np.hypot(*(q[:, :2] / q[:, 2:] - p2).T)))
    r['shift'] = np.median(p2 - p1, axis=0).tolist()
    np.savez(os.path.join(OUT, 'pts', f'{i}.npz'), p1=p1, p2=p2, H=m['H'])
    t = {}
    if pr['kind'] in ('side', 'tilt'):
        for c in geo.CANDS:
            t[c] = {k: geo.best_s(c, p1, p2, *k) for k in judge.option_keys(c, pr)}
    return r, t


def s_job(a):
    r, signs = a
    z = np.load(os.path.join(OUT, 'pts', f"{r['i']}.npz"))
    for c, ch in signs.items():
        k = judge.key(c, r, ch)
        s, b = geo.best_s(c, z['p1'], z['p2'], *k)
        r[c] = dict(s=s, best=b, stated=float(geo.miss(c, z['p1'], z['p2'], *k, 1.0)[0]))
    return r


def summary(rows):
    o = dict(n=len(rows), f=judge.med([r['f'] for r in rows]), turn=judge.med([r['turn'] for r in rows]))
    for c in geo.CANDS:
        o[c] = [round(judge.med([r[c][a] for r in rows]), 4) for a in ('s', 'best', 'stated')]
    return o


def main(argc, *argv):
    global ROOT, OUT, BOTH
    ROOT, npath, OUT = argv[1:4]
    BOTH = '--ratio-both' in argv
    os.nice(max(0, 19 - os.nice(0)))
    for d in ('feat', 'pts'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
        assert not os.listdir(os.path.join(OUT, d)), 'folder not empty'
    t0 = time.time()
    names = pm.read_names(npath); prs = pm.make_pairs(names)
    cnt = collections.Counter(p['kind'] for p in prs)
    with mp.get_context('fork').Pool(16) as pool:
        nf = dict(pool.imap_unordered(f_job, names, chunksize=4))
        print('photos', len(nf), 'missing', sorted(k for k, v in nf.items() if v is None), 'median points', np.median([v for v in nf.values() if v is not None]), round(time.time() - t0), 's', flush=True)
        res = sorted(pool.imap_unordered(p_job, list(enumerate(prs)), chunksize=4), key=lambda x: x[0]['i'])
        print('pairs done', len(res), round(time.time() - t0), 's', flush=True)
        dec = [(r, t) for r, t in res if t]
        signs, sinfo = {}, {}
        for c in geo.CANDS:
            ch, b, tied, rest = judge.choose_signs(c, [r for r, _ in dec], [t for _, t in dec])
            signs[c] = ch; sinfo[c] = dict(choice=ch, sum=b, n_tied=len(tied), next=rest)
        rows = pool.map(s_job, [(r, signs) for r, _ in res if not r['reason']], chunksize=4)
    drop = {k: dict(collections.Counter(r['reason'] for r, _ in res if r['kind'] == k and r['reason'])) for k in cnt}
    D = [r for r in rows if r['kind'] in ('side', 'tilt')]
    assert len(D) + sum(sum(drop[k].values()) for k in ('side', 'tilt')) == cnt['side'] + cnt['tilt']
    V = judge.verdict(D)
    V.update(pairs=dict(cnt), dropped=drop, signs=sinfo)
    V['usable_by_scene_kind'] = {f'{s}/{k}': [sum(r['scene'] == s and r['kind'] == k for r in D), sum(p['scene'] == s and p['kind'] == k for p in prs)] for s in sorted({p['scene'] for p in prs}) for k in ('side', 'tilt')}
    V['ranges'] = {}
    for k in ('side', 'tilt'):
        q = [r for r in D if r['kind'] == k]
        V['ranges'][k] = dict(f=judge.scene_range(q, lambda r: r['f']), **{c: judge.scene_range(q, lambda r, c=c: r[c]['s']) for c in geo.CANDS})
    V['by_scene'] = {f'{s}/{k}': summary([r for r in D if r['scene'] == s and r['kind'] == k]) for s in sorted({r['scene'] for r in D}) for k in ('side', 'tilt')}
    V['by_scene_all'] = {s: summary([r for r in D if r['scene'] == s]) for s in sorted({r['scene'] for r in D})}
    V['by_code'] = {f'{k}/{c}': summary([r for r in D if r['c1'] == c and r['kind'] == k]) for k in ('side', 'tilt') for c in sorted({r['c1'] for r in D if r['kind'] == k})}
    V['by_kind'] = {k: summary([r for r in rows if r['kind'] == k]) for k in cnt}
    V['h_miss'] = {k: judge.med([r['h_miss'] for r in rows if r['kind'] == k]) for k in cnt}
    json.dump(dict(V=V, rows=rows, dropped=[r for r, _ in res if r['reason']]), open(os.path.join(OUT, 'result.json'), 'w'))
    json.dump(V, open(os.path.join(OUT, 'verdict.json'), 'w'), indent=1)
    for d in ('feat',):
        for f in os.listdir(os.path.join(OUT, d)):
            os.remove(os.path.join(OUT, d, f))
    print('ANSWER', V['answer'], '| seconds', round(time.time() - t0), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
