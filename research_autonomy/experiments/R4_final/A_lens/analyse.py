"""Narrow-lens check, rules in PLAN.md. usage: python analyse.py <dir with <model>.jsonl> <out.json>   |   python analyse.py selftest"""
import collections
import json
import os
import re
import sys
import tempfile

import numpy as np

MOGE, RAY = ['moge2', 'metricanything_pointmap', 'foundationgeo'], ['unidepth_v2', 'unik3d']


def table(path):
    by = collections.defaultdict(dict)
    for r in map(json.loads, open(path)):
        if r['var'] != 'END':
            by[r['set'], r['id']][r['var'], r['reg']] = r
    T, bad = [], 0; lf = lambda a, b: float(np.log(np.tan(np.radians(b)/2)/np.tan(np.radians(a)/2)))
    for (s, i), v in by.items():
        if len(v) < 5 or any(x['e'] is None for x in v.values()):
            bad += 1; continue
        a = v['full', 'K']; T.append((s, re.match(r'scene\d+', a['scene']).group(0) if s == 'HAMMER' else a['scene'], a['e'], v['mask', 'K']['e'], v['crop', 'K']['e'], -np.log2(a['fov_gt']), lf(v['full', 'U']['fov'], a['fov_gt']), lf(v['crop', 'U']['fov'], v['crop', 'K']['fov_gt'])))
    return T, bad


def stats(T, W):
    """W: weight per image (scene bootstrap counts already divided by images per scene and by scenes per set)."""
    x = np.array([t[2:] for t in T]); m = lambda v: float((W*v).sum()/W.sum()); s = np.array([t[0] for t in T]); D = np.array([s == q for q in sorted(set(s))], float).T
    def reg(cols, y, fe):
        A = np.stack(cols, 1); A = np.concatenate([A, D if fe else np.ones((len(y), 1))], 1); w = np.sqrt(W)[:, None]; return np.linalg.lstsq(A*w, y*w[:, 0], rcond=None)[0]
    b, bf = reg([x[:, 3], x[:, 4]], x[:, 0], False), reg([x[:, 3], x[:, 4]], x[:, 0], True)
    return dict(crop_effect=m(x[:, 2]-x[:, 0]), mask_effect=m(x[:, 1]-x[:, 0]), beyond=m(x[:, 2]-x[:, 1]), lens_slope=b[0], own_focal_slope=b[1], lens_slope_within=bf[0], own_focal_slope_within=reg([x[:, 4]], x[:, 0], True)[0], own_focal_err_full=m(x[:, 4]), own_focal_err_crop=m(x[:, 5]))


def boot(T, n=2000):
    idx = collections.defaultdict(lambda: collections.defaultdict(list)); [idx[t[0]][t[1]].append(i) for i, t in enumerate(T)]; g = np.random.default_rng(0)
    def weights(draw):
        W = np.zeros(len(T))
        for S in idx.values():
            L = list(S.values()); c = np.bincount(g.integers(0, len(L), len(L)), minlength=len(L)) if draw else np.ones(len(L))
            for k, v in zip(c, L):
                W[v] += k/len(v)/len(L)
        return W
    p = stats(T, weights(False)); B = [stats(T, weights(True)) for _ in range(n)]; return {k: [float(v), *map(float, np.percentile([b[k] for b in B], [2.5, 97.5]))] for k, v in p.items()}


def run(d, out):
    R, ok = {}, []
    for m in MOGE+RAY:
        T, bad = table(f'{d}/{m}.jsonl'); q = R[m] = dict(images=len(T), unusable=bad, **boot(T)); sets = {}
        for s in sorted({t[0] for t in T}):
            x = np.array([t[2:5] for t in T if t[0] == s]); sets[s] = [len(x), *[round(float(v), 3) for v in (x.mean(0)[0], x.mean(0)[1], x.mean(0)[2])]]
        q['sets_n_full_mask_crop'] = sets; q['passes'] = bool(q['crop_effect'][0] >= .1 and q['crop_effect'][1] > 0 and q['beyond'][1] > 0 and q['lens_slope'][0] >= .1 and q['lens_slope'][1] > 0); ok.append(q['passes'])
        print(f"{m:26s} n {len(T)} (unusable {bad}) "+'  '.join('%s %+.3f [%+.3f, %+.3f]' % (k, *q[k]) for k in ('crop_effect', 'mask_effect', 'beyond', 'lens_slope', 'lens_slope_within', 'own_focal_slope_within')), 'PASS' if q['passes'] else 'fail'); print('   ', sets)
    R['models_passing'] = sum(ok); R['verdict'] = 'lens-specific claim survives' if sum(ok) >= 4 else 'lens-specific claim killed'; print(R['models_passing'], 'of 5 pass:', R['verdict'])
    if out:
        json.dump(R, open(out, 'w'), indent=1)
    return R


def fake(path, lens, amb, seed):
    g = np.random.default_rng(seed)
    with open(path, 'w') as f:
        for i in range(280):
            s, th, foc, u = f'S{i%7}', np.radians(g.uniform(35, 90)), g.normal(-.1, .15), g.normal(0, .1); e = lambda t, fo: float(u+lens*-np.log2(t/np.radians(60))-amb*fo+g.normal(0, .02)); own = lambda t, fo: float(np.degrees(2*np.arctan(np.tan(t/2)/np.exp(fo)))); D = np.degrees
            for var, reg, t, fo, tt in (('full', 'K', th, foc, th), ('full', 'U', th, foc, th), ('mask', 'K', th, foc, th), ('crop', 'K', th/2, foc, th/2), ('crop', 'U', th/2, foc, th/2)):
                f.write(json.dumps(dict(set=s, id=str(i), scene=str(i//14), var=var, reg=reg, e=e(t, fo), fov=own(tt, fo) if reg == 'U' else float(D(tt)), fov_gt=float(D(tt))))+'\n')


def main(argc, *argv):
    if argv[1] != 'selftest':
        run(argv[1], argv[2]); return 0
    for lens, amb, want in ((.2, .5, 5), (0., .5, 0)):
        with tempfile.TemporaryDirectory() as d:
            [fake(f'{d}/{m}.jsonl', lens, amb, k) for k, m in enumerate(MOGE+RAY)]; R = run(d, None); assert R['models_passing'] == want and all(abs(R[m]['lens_slope'][0]-lens) < .05 and abs(R[m]['own_focal_slope'][0]+amb) < .12 for m in MOGE+RAY), (lens, want)
    print('selftest ok'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
