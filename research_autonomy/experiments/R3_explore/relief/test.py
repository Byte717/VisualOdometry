"""architecture-1 (relief gauge), offline part only. Z_new = Z_own * f_new / f_own, so e_new = e_own + ln(f_new/f_own).
Usage: test.py dev | judge"""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

SET = dict(eth3d='ETH3D', arkv='ARKit', av2='Argoverse')
lf = lambda fov: -np.log(np.tan(np.radians(fov)/2))   # ln f in half-widths


def load(half):
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for r in lib.pack(d, half):
            z = r.load(); uvz = z['truth_uvz']; own = rec['moge2'][r['id'], 'U']
            with np.errstate(divide='ignore', invalid='ignore'):
                eU = lib.err(np.log(z['moge2_U'].astype(np.float32)), uvz)
                eK = lib.err(np.log(z['moge2_K'].astype(np.float32)), uvz)
                eens = lib.err(lib.ensemble(z), uvz)
            h, w = z['hw']; f0 = lf(own['fov'])
            out.append(dict(key=(r['family'], r['scene'], r['id']), set=SET[d], eU=eU, eK=eK, ens=eens, f0=f0, asp=float(np.log(w/h)),
                            y=lf(own['fov_gt'])-f0, unik3d=lf(rec['unik3d'][r['id'], 'U']['fov'])-f0, unidepth=lf(rec['unidepth_v2'][r['id'], 'U']['fov'])-f0))
    return out


def fit(train, cols):
    """Least squares for y, every dataset equal, every scene equal within a dataset."""
    n = collections.Counter((r['set'], r['key'][:2]) for r in train); ns = collections.Counter(s for s, _ in n)
    w = np.sqrt([1/(ns[r['set']]*n[r['set'], r['key'][:2]]) for r in train])
    X = np.array([[1]+[r[c] for c in cols] for r in train]); y = np.array([r['y'] for r in train])
    return np.linalg.lstsq(X*w[:, None], y*w, rcond=None)[0]


def mean3(rows, v):
    """image -> scene -> dataset -> three datasets."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, x in zip(rows, v):
        by[r['set']][r['key'][1]].append(x)
    s = {k: float(np.mean([np.mean(a) for a in S.values()])) for k, S in by.items()}
    return float(np.mean(list(s.values()))), s


def main(half):
    dev = load('dev'); rows = dev if half == 'dev' else load(half)
    assert all(np.isfinite([r['eU'], r['eK'], r['ens'], r['y'], r['unik3d'], r['unidepth']]).all() for r in rows)
    # leave-one-dataset-out, fitted on dev scenes of the other two
    models = {s: (fit([r for r in dev if r['set'] != s], []), fit([r for r in dev if r['set'] != s], ['f0', 'asp'])) for s in SET.values()}
    for r in rows:
        c, a = models[r['set']]; r['const'] = float(c[0]); r['fown_aspect'] = float(a @ [1, r['f0'], r['asp']]); r['own'] = 0.0; r['oracle'] = r['y']
    methods = ['own', 'oracle', 'unik3d', 'unidepth', 'const', 'fown_aspect']
    E = {m: {r['key']: r['eU']+r[m] for r in rows} for m in methods}
    E['moge_K'] = {r['key']: r['eK'] for r in rows}; E['ensemble'] = {r['key']: r['ens'] for r in rows}
    out = dict(half=half, images=len(rows), scenes={s: len({r['key'][1] for r in rows if r['set'] == s}) for s in SET.values()},
               loo_models={s: dict(const=c.tolist(), fown_aspect=a.tolist()) for s, (c, a) in models.items()}, scale={}, focal={}, three={})
    for m, e in E.items():
        out['scale'][m] = mean3(rows, [abs(e[r['key']]) for r in rows])
        if m not in ('moge_K', 'ensemble'):
            out['focal'][m] = mean3(rows, [abs(r['y']-r[m]) for r in rows])
    out['mean_y'] = mean3(rows, [r['y'] for r in rows]); out['mean_e_own'] = mean3(rows, [r['eU'] for r in rows])
    # three-dataset version of lib.compare (ETH3D indoor and outdoor merged), against MoGe-2 own focal
    merge = lambda e: {((r['set'],)+r['key'][1:]): e[r['key']] for r in rows}
    for m in E:
        if m != 'own':
            out['three'][m] = lib.compare(merge(E['own']), merge(E[m]))
    out['three_vs_ensemble_oracle'] = lib.compare(merge(E['ensemble']), merge(E['oracle']))
    if half == 'judge':
        out['judge'] = {'oracle': lib.judge('architecture-1', E['own'], E['oracle'], 'CEILING (uses true focal), not a method; base MoGe-2 own focal')}
        for m in ['unik3d', 'unidepth', 'const', 'fown_aspect', 'moge_K']:
            out['judge'][m] = lib.judge('architecture-1', E['own'], E[m], f'control {m}; base MoGe-2 own focal')
        out['judge']['oracle_vs_ensemble'] = lib.judge('architecture-1', E['ensemble'], E['oracle'], 'control: CEILING against the four-model ensemble')
    Path(__file__).with_name(f'{half}.json').write_text(json.dumps(out, indent=1))
    print(half, out['images'], out['scenes'], 'mean y', out['mean_y'], 'mean e own', out['mean_e_own'])
    for m in E:
        print(f'{m:12s} |e| {out["scale"][m][0]:.4f}', {k: round(v, 4) for k, v in out['scale'][m][1].items()},
              '' if m not in out['focal'] else f'focal {out["focal"][m][0]:.4f} '+str({k: round(v, 4) for k, v in out['focal'][m][1].items()}))
    for m, c in list(out['three'].items())+[('oracle_vs_ens', out['three_vs_ensemble_oracle'])]:
        print(m, {k: (round(v['gain_pct'], 1), [round(x, 1) for x in v['ci']]) for k, v in dict(macro=c['macro'], **c['families']).items()})


if __name__ == '__main__':
    main(sys.argv[1])
