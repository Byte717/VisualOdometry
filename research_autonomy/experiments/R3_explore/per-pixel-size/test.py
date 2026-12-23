"""driver-6 (error spread of ln(Z/f) against ln Z) and driver-15 (AbsRel readout shifted by ensemble spread).
usage: python test.py dev | judge"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib  # noqa: E402

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
MODELS = lib.ENS+['moge2']
RNG = lambda: np.random.default_rng(0)


def ef(r):
    """ln(f_pred/f_true) from horizontal fov in degrees."""
    t = lambda x: np.log(np.tan(np.radians(float(x))/2))
    return float(t(r['fov_gt'])-t(r['fov']))


# ---------- driver-6 ----------
def spread(E):
    """E: {(family, scene, image): (e_z, e_f)}. Per family: scene-weighted sd of e_z and of e_z - e_f, with a scene bootstrap of the reduction."""
    out = {}
    for fam in sorted({k[0] for k in E}):
        by = collections.defaultdict(list)
        for k, v in E.items():
            if k[0] == fam and np.isfinite(v).all():
                by[k[1]].append((v[0], v[0]-v[1], v[1]))
        # per-scene moments (equal weight per scene): first and second moments of e_z, e_mpp, e_f, and e_z*e_f
        M = np.array([[a.mean(0).tolist()+(a**2).mean(0).tolist()+[(a[:, 0]*a[:, 2]).mean()] for a in [np.array(v)]][0] for v in by.values()])

        def stats(m):
            sd = np.sqrt(np.maximum(m[..., 3:6]-m[..., 0:3]**2, 0))
            return sd, 100*(1-sd[..., 1]/sd[..., 0])
        sd, red = stats(M.mean(0))
        b = stats(M[RNG().integers(0, len(M), (2000, len(M)))].mean(1))[1]
        m = M.mean(0)
        out[fam] = dict(scenes=len(M), images=sum(map(len, by.values())), sd_lnZ=float(sd[0]), sd_lnZf=float(sd[1]), sd_lnf=float(sd[2]),
                        corr_eZ_ef=float((m[6]-m[0]*m[2])/(sd[0]*sd[2])), reduction_pct=float(red), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])])
    return out


def bench(half):
    P = lib.published('moge2'); out = {}; miss = 0
    for s in SETS:
        R = {k[0]: r for k, r in lib.records('bench/'+s)['moge2'].items() if k[1] == 'U'}
        for k in lib.split({k: v for k, v in P.items() if k[0] == s}, half):
            if k[2] in R:
                out[k] = (float(R[k[2]]['e_med']), ef(R[k[2]]))
            else:
                miss += 1
    return out, miss


def packE(half):
    out = collections.defaultdict(dict)
    for d in lib.VIDEO:
        R = lib.records(d)
        for row in lib.pack(d, half):
            key = (row['family'], row['scene'], row['id']); F = []
            for m in MODELS:
                r = R[m][row['id'], 'U']; f = ef(r); out[m][key] = (float(r['e_med']), f)
                if m in lib.ENS:
                    F.append(f)
            z = row.load()
            out['ensemble'][key] = (lib.err(lib.ensemble(z), z['truth_uvz']), float(np.mean(F)))
    return out


def driver6(half):
    B, miss = bench(half)
    S = spread(B)
    res = dict(bench_moge2=S, bench_missing=miss, sets_reduced_10pct=sum(v['reduction_pct'] >= 10 for v in S.values()))
    res['pack'] = {m: spread(E) for m, E in packE(half).items()}
    base = {k: v[0] for k, v in B.items()}; new = {k: v[0]-v[1] for k, v in B.items()}
    res['abs_e_moge2'] = (lib.judge('driver-6', base, new, 'moge2, |e| of ln(Z/f) times true focal vs raw e, seven benchmarks') if half == 'judge' else lib.compare(base, new))
    return res


# ---------- driver-15 ----------
def load15(half):
    """Per image: ratio ensemble/truth at the truth samples, and s = sd over the four members of their median log offset from the ensemble (whole map)."""
    out = {}; bad = 0
    for d in lib.VIDEO:
        for row in lib.pack(d, half):
            z = row.load(); L = lib.ensemble(z); uvz = z['truth_uvz']
            off = []
            for m in lib.ENS:
                with np.errstate(divide='ignore', invalid='ignore'):
                    diff = np.log(z[f'{m}_U'].astype(np.float32))-L
                off.append(np.median(diff[np.isfinite(diff)]))
            e = lib.sample(L, uvz)-np.log(uvz[:, 2]); ok = np.isfinite(e); bad += int((~ok).sum())
            out[row['family'], row['scene'], row['id']] = (np.exp(e[ok].astype(np.float64)), float(np.std(off)), float(np.median(e[ok])))
    return out, bad


def absrel(D, shift):
    return {k: float(np.mean(np.abs(v[0]*np.exp(-shift(v))-1))) for k, v in D.items()}


def macro(V):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, v in V.items():
        by[k[0]][k[1]].append(v)
    return float(np.mean([np.mean([np.mean(x) for x in S.values()]) for S in by.values()]))


FORMS = dict(spread=(lambda p: lambda v: p*v[1]**2, (-20., 100.)), constant=(lambda p: lambda v: p, (-.5, .5)))


def driver15(half):
    dev, devbad = load15('dev'); test, bad = (dev, devbad) if half == 'dev' else load15('judge')
    fams = sorted({k[0] for k in dev})
    base = absrel(test, lambda v: 0.)
    res = dict(nonfinite_samples=bad, images=len(test), forms={})
    eb = {k: v[2] for k, v in test.items()}
    for name, (form, bounds) in FORMS.items():
        new = {}; en = {}; par = {}
        for held in fams:
            train = {k: v for k, v in dev.items() if k[0] != held}
            p = float(minimize_scalar(lambda p: macro(absrel(train, form(p))), bounds=bounds, method='bounded').x); par[held] = p
            te = {k: v for k, v in test.items() if k[0] == held}
            new.update(absrel(te, form(p))); en.update({k: v[2]-form(p)(v) for k, v in te.items()})
        if half == 'judge':
            note = 'raw AbsRel, shift -k*s^2, leave one family out' if name == 'spread' else 'control: raw AbsRel, constant shift, leave one family out'
            a = lib.judge('driver-15', base, new, note)
        else:
            a = lib.compare(base, new)
        res['forms'][name] = dict(params=par, absrel=a, abs_e=lib.compare(eb, en))
    S = np.array([v[1] for v in test.values()]); E = np.array([abs(v[2]) for v in test.values()])
    res['spread_s'] = dict(median=float(np.median(S)), p90=float(np.percentile(S, 90)), corr_with_abs_e=float(np.corrcoef(S, E)[0, 1]))
    return res


def main(argc: int, *argv: str) -> int:
    half = argv[1]; assert half in ('dev', 'judge')
    res = dict(half=half, driver6=driver6(half), driver15=driver15(half))
    (HERE/f'{half}.json').write_text(json.dumps(res, indent=1))
    d6, d15 = res['driver6'], res['driver15']
    print('D6 moge2 bench: sets with >=10% reduction', d6['sets_reduced_10pct'], 'missing', d6['bench_missing'])
    for f, v in d6['bench_moge2'].items():
        print(f'  {f:8s}', {k: (np.round(x, 3).tolist()) for k, x in v.items()})
    a = d6['abs_e_moge2']; print(' |e|', a['macro'], a['failures'], {f: round(v['gain_pct'], 1) for f, v in a['families'].items()})
    for m, S in d6['pack'].items():
        print(' ', m, {f: (round(v['sd_lnZ'], 3), round(v['sd_lnZf'], 3), round(v['reduction_pct'], 1), [round(x) for x in v['ci']]) for f, v in S.items()})
    print('D15', d15['images'], d15['nonfinite_samples'], d15['spread_s'])
    for n, v in d15['forms'].items():
        for q in ('absrel', 'abs_e'):
            a = v[q]; print(' ', n, q, a['macro'], {f: (round(x['base'], 4), round(x['new'], 4), round(x['gain_pct'], 2)) for f, x in a['families'].items()})
        print('  params', v['params'])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
