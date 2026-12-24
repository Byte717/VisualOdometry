"""distillation-2, offline part: |e| when the focal error is scaled by rho (U->K blend in log depth, linear in ln f).
  python test.py dev     tune/inspect on the dev half
  python test.py judge   frozen scoring (run once, after PLAN.md)
"""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); import lib

FAMS = ['ETH3D-indoor', 'ETH3D-outdoor', 'ARKitScenes-video']
RHOS = [1, .75, .5, .25, 0]


def lnf(fov):  # ln(focal / image width) from horizontal fov in degrees
    return -np.log(2*np.tan(np.radians(fov)/2))


def collect(half):
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for row in lib.pack(d, half):
            z = row.load(); u = lib.ensemble(z, 'U'); k = lib.ensemble(z, 'K'); t = z['truth_uvz']
            with np.errstate(invalid='ignore'):
                e = {r: lib.err(k + r*(u-k), t) for r in RHOS}
            R = [rec[m].get((row['id'], 'U')) for m in lib.ENS]
            have = all(x is not None and x.get('fov') and x.get('fov_gt') for x in R)
            f = np.array([lnf(x['fov']) for x in R]) if have else np.full(4, np.nan)
            gt = lnf(R[0]['fov_gt']) if have else np.nan
            mem = {}
            for m, x in zip(lib.ENS, R):  # diagnostic: does e_U - e_K follow the member's focal error?
                mem[m] = (lib.err(np.log(z[f'{m}_U'].astype(np.float32)), t) - lib.err(np.log(z[f'{m}_K'].astype(np.float32)), t), lnf(x['fov'])-gt if have else np.nan)
            out.append(dict(key=(row['family'], row['scene'], row['id']), e=e, delta=float(f.mean()-gt), sd=float(f.std()), mem=mem))
    return out


def weights(keys):
    """Image weights matching the score: image within scene, scene within family, family."""
    n = collections.Counter(k[:2] for k in keys); s = collections.Counter(f for f, _ in n)
    return np.array([1/(n[k[:2]]*s[k[0]]*len(s)) for k in keys])


def lad(X, y, w):
    n, p = X.shape
    r = linprog(np.r_[np.zeros(p), w, w], A_eq=np.c_[X, np.eye(n), -np.eye(n)], b_eq=y, bounds=[(None, None)]*p+[(0, None)]*2*n, method='highs')
    assert r.status == 0; return r.x[:p]


def focal_recal(fit_rows, score_rows):
    """delta = a + b*sd fitted on two families (dev half), scored on the third."""
    out = {}
    for held in FAMS:
        tr = [r for r in fit_rows if r['key'][0] in FAMS and r['key'][0] != held and np.isfinite(r['delta'])]
        te = [r for r in score_rows if r['key'][0] == held and np.isfinite(r['delta'])]
        c = lad(np.array([[1, r['sd']] for r in tr]), np.array([r['delta'] for r in tr]), weights([r['key'] for r in tr]))
        w = weights([r['key'] for r in te]); d = np.array([r['delta'] for r in te])
        before = float(w@np.abs(d)); after = float(w@np.abs(d - c[0] - c[1]*np.array([r['sd'] for r in te])))
        out[held] = dict(a=float(c[0]), b=float(c[1]), before=before, after=after, cut_pct=100*(1-after/before), signed_mean_delta=float(w@d), images=len(te))
    return out


def concentration(rows):
    """Share of the U->K gain in |e| carried by images with ensemble |ln focal error| > ln 1.1."""
    out = {}
    for f in FAMS + ['three-family']:
        R = [r for r in rows if r['key'][0] in (FAMS if f == 'three-family' else [f])]
        w = weights([r['key'] for r in R]); g = np.array([abs(r['e'][1])-abs(r['e'][0]) for r in R]); big = np.abs([r['delta'] for r in R]) > np.log(1.1)
        out[f] = dict(images=len(R), images_over_10pct=int(big.sum()), weighted_fraction_over_10pct=float(w@big), gain_total=float(w@g), gain_from_over_10pct=float(w@(g*big)), share=float(w@(g*big)/(w@g)) if w@g else None)
    return out


def E(rows, rho, fams):
    return {r['key']: r['e'][rho] for r in rows if r['key'][0] in fams}


def main():
    half = sys.argv[1]; rows = collect(half); res = dict(half=half)
    scenes = collections.defaultdict(set)
    for r in rows:
        scenes[r['key'][0]].add(r['key'][1])
    res['scenes'] = {f: len(s) for f, s in scenes.items()}
    res['missing_focal'] = sum(not np.isfinite(r['delta']) for r in rows)
    res['nonfinite_e'] = sum(not np.isfinite(v) for r in rows for v in r['e'].values())
    if half == 'dev':
        res['curve'] = {str(rho): dict(three=lib.compare(E(rows, 1, FAMS), E(rows, rho, FAMS)), av2=lib.compare(E(rows, 1, ['Argoverse2']), E(rows, rho, ['Argoverse2']))) for rho in RHOS}
        res['recal'] = focal_recal(rows, rows)
        res['diag_member'] = {}
        for m in lib.ENS:
            for f in FAMS + ['Argoverse2']:
                x = np.array([r['mem'][m] for r in rows if r['key'][0] == f]); y, d = x[:, 0], x[:, 1]
                res['diag_member'][f'{m}|{f}'] = dict(corr=float(np.corrcoef(d, y)[0, 1]), slope=float(np.polyfit(d, y, 1)[0]), mean_abs_delta=float(np.abs(d).mean()))
    else:
        assert (HERE/'PLAN.md').exists()
        log = (HERE.parent/'judge_log.jsonl').read_text()
        assert '"distillation-2"' not in log, 'already judged'
        res['rho0.5'] = lib.judge('distillation-2', E(rows, 1, FAMS), E(rows, .5, FAMS), 'rho=.5 vs ensemble U; three kill-rule families')
        res['rho0'] = lib.judge('distillation-2', E(rows, 1, FAMS), E(rows, 0, FAMS), 'control: ceiling rho=0 (true focal)')
        res['av2'] = lib.judge('distillation-2', E(rows, 1, ['Argoverse2']), E(rows, .5, ['Argoverse2']), 'control: Argoverse2 rho=.5, not in kill rule')
        res['recal'] = focal_recal(collect('dev'), rows)
    res['concentration'] = concentration(rows)
    (HERE/f'result_{half}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
