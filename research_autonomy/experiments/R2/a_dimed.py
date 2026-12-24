"""R2 Block A: frozen ensemble, two-model control, lineage test, models-by-views grid (DIMED public results only).
usage: python a_dimed.py <dimed dir> <out.json>"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'R1'))
import r10_dimed as d  # noqa: E402

FAM = {'moge': ['moge2', 'moge2_vitb', 'moge2_vits', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'metricanything_pointmap'], 'foundationgeo': ['foundationgeo'],
       'unidepth': ['unidepth_v2', 'unidepth_v2_vitb', 'unidepth_v2_vits'], 'unik3d': ['unik3d', 'unik3d_vitb', 'unik3d_vits'],
       'depthpro': ['depth_pro'], 'depthpro2': ['depthpro2', 'depthpro2_b', 'depthpro2_h', 'depthpro2_s']}
CAND = {'moge': ['moge2', 'moge3', 'metricanything_pointmap'], 'foundationgeo': ['foundationgeo'], 'unidepth': FAM['unidepth'], 'unik3d': FAM['unik3d']}


def ols(X, y):
    X = (X-X.mean(0))/np.where(X.std(0) > 0, X.std(0), 1)          # standardised predictors: comparable coefficients
    return np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0][1:]


def main(argc, *argv):
    root = argv[1]; names = [a for v in FAM.values() for a in v]; res = {}
    U = {a: d.load(root, a) for a in names}; K = {a: d.load(root, a+'_withK') for a in names}
    keys = sorted(set.intersection(*[set(U[a]) for a in names])); ds = np.array([k[0] for k in keys]); gr = np.array([f'{k[0]}|{d.group(*k)}' for k in keys])
    E = {a: np.array([U[a][k][0] for k in keys]) for a in names}
    S = {a: np.array([K[a][k][0] if k in K[a] else np.nan for k in keys]) for a in ('moge2', 'metricanything_pointmap', 'unik3d')}
    per = lambda x: {s: float(np.nanmean(np.abs(x[ds == s]))) for s in d.SETS}
    mac = lambda x: float(np.mean(list(per(x).values())))
    # A1
    pick = [min(v, key=lambda a: mac(E[a])) for v in CAND.values()]; ens = np.mean([E[a] for a in pick], 0); E['ensemble'] = ens
    cam = E['unik3d']-S['unik3d']; E['MA size + UniK3D cam'] = S['metricanything_pointmap']+cam; E['MoGe2 size + UniK3D cam'] = S['moge2']+cam
    res['frozen'] = pick; show = pick+['moge2', 'ensemble', 'MA size + UniK3D cam', 'MoGe2 size + UniK3D cam']
    res['table'] = {a: dict(macro=mac(E[a]), **per(E[a])) for a in dict.fromkeys(show)}
    rng = np.random.default_rng(0); ix = collections.defaultdict(list)
    for i, g in enumerate(gr):
        ix[g].append(i)
    by = {s: [np.array(v) for g, v in ix.items() if g.startswith(s+'|')] for s in d.SETS}; b = collections.defaultdict(list)
    for _ in range(1000):
        p = {s: np.concatenate([by[s][j] for j in rng.integers(0, len(by[s]), len(by[s]))]) for s in d.SETS}
        m = {a: np.mean([np.nanmean(np.abs(E[a][p[s]])) for s in d.SETS]) for a in res['table']}
        for a in m:
            b[a].append(100*(1-m[a]/m['metricanything_pointmap']))
        b['control share of ensemble gain'].append((m['metricanything_pointmap']-m['MA size + UniK3D cam'])/(m['metricanything_pointmap']-m['ensemble']))
    res['gain_vs_MA'] = {a: [float(x) for x in np.percentile(v, [50, 2.5, 97.5])] for a, v in b.items()}
    # A3
    mae = {a: np.array([np.abs(E[a][ds == s]).mean() for s in d.SETS]) for a in names}
    cor = {s: np.corrcoef([E[a][ds == s] for a in names]) for s in d.SETS}
    for tag, merge in (('fg_separate', False), ('fg_in_moge', True)):
        fam = {a: ('moge' if merge and f == 'foundationgeo' else f) for f, v in FAM.items() for a in v}
        pairs = list(itertools.combinations(range(len(names)), 2)); gain, X, same, rho = {}, {}, {}, {}
        for i, j in pairs:
            a, c = names[i], names[j]; pm = np.array([np.abs((E[a]+E[c])[ds == s]/2).mean() for s in d.SETS]); lo, hi = np.minimum(mae[a], mae[c]), np.maximum(mae[a], mae[c])
            gain[i, j] = 100*np.mean(1-pm/lo); X[i, j] = [np.mean(hi/lo), mae[a].mean()+mae[c].mean(), abs(mae[a].mean()-mae[c].mean())]
            same[i, j] = float(fam[a] == fam[c]); rho[i, j] = np.mean([cor[s][i, j] for s in d.SETS])
        def coef(ps):
            y = np.array([gain[p] for p in ps]); A = np.array([X[p] for p in ps]); s = np.array([same[p] for p in ps])[:, None]; r = np.array([rho[p] for p in ps])[:, None]
            return np.r_[ols(np.c_[A, s], y)[-1], ols(np.c_[A, s, r], y)[-2:]]
        pt = coef(pairs); bs = []
        for _ in range(2000):
            c = rng.integers(0, len(names), len(names)); ps = [tuple(sorted(p)) for p in itertools.combinations(c, 2) if p[0] != p[1]]
            if len({same[p] for p in ps}) == 2:
                bs.append(coef(ps))
        q = np.percentile(bs, [2.5, 97.5], axis=0)
        res['lineage_'+tag] = dict(pairs=len(pairs), same_pairs=int(sum(same.values())), mean_gain_same=float(np.mean([gain[p] for p in pairs if same[p]])), mean_gain_cross=float(np.mean([gain[p] for p in pairs if not same[p]])),
                                  mean_rho_same=float(np.mean([rho[p] for p in pairs if same[p]])), mean_rho_cross=float(np.mean([rho[p] for p in pairs if not same[p]])),
                                  coef_pct_per_sd={n: [float(pt[k]), float(q[0, k]), float(q[1, k])] for k, n in enumerate(('same lineage, no rho', 'same lineage, with rho', 'rho'))})
    # A4
    res['views'] = {}
    for s in d.GROUPED:
        v = [i for i in by[s] if len(i) >= 8]
        for a in ('moge2', 'metricanything_pointmap', 'ensemble'):
            r = np.random.default_rng(1); sb, sw, _, _ = d.split(E[a][ds == s], gr[ds == s])
            res['views'][f'{s}/{a}'] = dict(scenes=len(v), **{str(n): float(np.mean([np.mean([abs(np.median(E[a][r.choice(x, n, replace=False)])) for _ in range(200)]) for x in v])) for n in (1, 2, 4, 8)}, sd_between=float(np.sqrt(sb)), sd_within=float(np.sqrt(sw)))
    json.dump(res, open(argv[2], 'w'), indent=1)
    print('frozen', pick)
    for a, v in res['table'].items():
        print(f'{a:28s}', {k: round(x, 3) for k, x in v.items()}, 'gain vs MA', [round(x, 1) for x in res['gain_vs_MA'][a]])
    print('control share', res['gain_vs_MA']['control share of ensemble gain'])
    for t in ('fg_separate', 'fg_in_moge'):
        print(t, json.dumps(res['lineage_'+t]))
    for k, v in res['views'].items():
        print(f'{k:36s}', {a: round(x, 3) for a, x in v.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
