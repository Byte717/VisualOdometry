"""Scratch check (not reviewed, exposed data): size-of-things error ln(Z/f) vs distance error ln Z.
e = e_med = median ln(pred/true); ef = ln(f_pred/f_true) from horizontal fov; Z/f error = e - ef.
Scene-weighted mean |.| per set, then plain mean over sets."""
import json, collections, glob, os, math
import numpy as np
R = '/private/tmp/claude-501/s/926784174036/scratchpad/pack/devpack/records'
def ef(r):
    t = lambda x: math.log(math.tan(math.radians(float(x))/2))
    return t(r['fov_gt']) - t(r['fov'])
def swmean(rows, f):
    by = collections.defaultdict(list)
    for r in rows:
        v = f(r)
        if np.isfinite(v): by[(r['family'], r['scene'])].append(v)
    fam = collections.defaultdict(list)
    for (fa, s), v in by.items(): fam[fa].append(np.mean(v))
    return {fa: float(np.mean(v)) for fa, v in fam.items()}
C = 0.0407
print('== bench, MoGe-2, U only (7 sets)')
tot = collections.defaultdict(list)
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']:
    rows = [json.loads(x) for x in open(f'{R}/bench/{s}/moge2.jsonl')]
    out = {}
    out['Z'] = swmean(rows, lambda r: abs(r['e_med']))[s]
    out['Z+c'] = swmean(rows, lambda r: abs(r['e_med']+C))[s]
    out['Zf'] = swmean(rows, lambda r: abs(r['e_med']-ef(r)))[s]
    out['Zf+c'] = swmean(rows, lambda r: abs(r['e_med']-ef(r)+C))[s]
    out['mean_e'] = swmean(rows, lambda r: r['e_med'])[s]
    out['mean_ef'] = swmean(rows, lambda r: ef(r))[s]
    out['mean_Zf'] = swmean(rows, lambda r: r['e_med']-ef(r))[s]
    for k,v in out.items(): tot[k].append(v)
    print(s, len(rows), ' '.join(f'{k}={v:+.3f}' for k,v in out.items()))
print('MEAN7', ' '.join(f'{k}={np.mean(v):+.4f}' for k,v in tot.items()))
print()
print('== video packs: per model, U-mode |Z|, U-mode |Z/f|, K-mode |Z|, K-mode |Z/f|')
for d in ['arkv','eth3d','av2','tumref_eval']:
    for p in sorted(glob.glob(f'{R}/{d}/*.jsonl')):
        m = os.path.basename(p)[:-6]
        if m in ('labels',): continue
        rows = [json.loads(x) for x in open(p)]
        U = [r for r in rows if r['reg']=='U']; K = [r for r in rows if r['reg']=='K']
        a = swmean(U, lambda r: abs(r['e_med'])); b = swmean(U, lambda r: abs(r['e_med']-ef(r)))
        c = swmean(K, lambda r: abs(r['e_med'])); dd = swmean(K, lambda r: abs(r['e_med']-ef(r)))
        for fa in sorted(a):
            print(f'{d:11s} {fa:16s} {m:24s} U|Z|={a[fa]:.3f} U|Z/f|={b[fa]:.3f} K|Z|={c.get(fa,float("nan")):.3f} K|Z/f|={dd.get(fa,float("nan")):.3f}')
