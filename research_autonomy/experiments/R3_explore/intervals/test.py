"""error-model-3: hierarchical conformal intervals for metric scale, leave one family out. usage: test.py dev|judge"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

LEVEL = .8


def load(half):
    """rows: fam, scene, img, e (ensemble), vd (var of member e), vf (var of member ln focal; 0 where no FoV is published)."""
    rows, approx = [], []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for r in lib.pack(d, half):
            z = r.load(); e = lib.err(lib.ensemble(z), z['truth_uvz'])
            m = [rec[x][r['id'], 'U'] for x in lib.ENS]
            em = np.array([x['e_med'] for x in m]); lf = -np.log(np.tan(np.radians([x['fov'] for x in m])/2))
            fam = 'ETH3D' if d == 'eth3d' else r['family']
            rows.append((fam, r['scene'], r['id'], e, em.var(), lf.var())); approx.append((e, em.mean()))
    P = [lib.published(x) for x in lib.ENS]; H = lib.half_map()
    keys = sorted(set.intersection(*map(set, P))); union = set().union(*P)
    for k in keys:
        if k[0] != 'ETH3D' and H[k[:2]] == half:
            em = np.array([p[k] for p in P])
            rows.append((k[0], k[1], k[2], em.mean(), em.var(), 0.))
    a = np.array(approx)
    return rows, dict(pack_exact_vs_member_mean_median_abs=float(np.median(np.abs(a[:, 0]-a[:, 1]))), published_images_missing_a_member=len(union)-len(keys))


class Set:
    def __init__(self, rows):
        self.fam = np.array([r[0] for r in rows]); self.scene = np.array([f'{r[0]}|{r[1]}' for r in rows])
        self.e = np.array([r[3] for r in rows]); self.vd = np.array([r[4] for r in rows]); self.vf = np.array([r[5] for r in rows])
        assert np.isfinite(np.c_[self.e, self.vd, self.vf]).all()


def sigma(p, vd, vf):
    return np.sqrt(p[0]**2+p[1]**2*vd+p[2]**2*vf)


def fit(C, m):
    """Gaussian likelihood, families weighted equally; a floor of 1e-4 on a."""
    w = np.zeros(len(C.e))
    for f in set(C.fam[m]):
        i = m & (C.fam == f); w[i] = 1/i.sum()
    w = w[m]/w[m].sum(); e, vd, vf = C.e[m], C.vd[m], C.vf[m]

    def nll(p):
        s = sigma(p, vd, vf); return float(w@(np.log(s)+e**2/(2*s**2)))
    fits = [minimize(nll, x0, method='L-BFGS-B', bounds=[(1e-4, 2), (0, 50), (0, 50)]) for x0 in ([.1, 1, 1], [.1, .1, .1], [.05, 3, .1])]
    return min(fits, key=lambda r: r.fun).x


def quantile(C, m, r, how):
    r = r[m]; fam = C.fam[m]
    if how == 'image':
        k = int(np.ceil((len(r)+1)*LEVEL))
        return float(np.sort(r)[k-1])
    fams = sorted(set(fam)); G = len(fams)
    w = np.zeros(len(r))
    for f in fams:
        w[fam == f] = 1/(G+1)/(fam == f).sum()
    o = np.argsort(r); c = np.cumsum(w[o]); i = np.searchsorted(c, LEVEL-1e-12)
    return float(r[o][i]) if i < len(r) else np.inf


def scene_weights(T):
    """Image weights giving equal weight to each scene within a family."""
    _, inv, n = np.unique(T.scene, return_inverse=True, return_counts=True)
    return 1/n[inv]


def fmean(x, w, idx):
    return float(np.sum(x[idx]*w[idx])/np.sum(w[idx]))


def evaluate(C, T):
    fams = sorted(set(T.fam)); w = scene_weights(T)
    half = {k: np.zeros(len(T.e)) for k in ('sig_h', 'con_h', 'sig_i', 'con_i')}
    S = np.zeros(len(T.e)); params = {}
    for f in fams:
        m = C.fam != f; t = T.fam == f
        p = fit(C, m); s = sigma(p, C.vd, C.vf); S[t] = sigma(p, T.vd[t], T.vf[t])
        q = {}
        for how, h in (('hier', 'h'), ('image', 'i')):
            q['sig_'+h] = quantile(C, m, np.abs(C.e)/s, how); q['con_'+h] = quantile(C, m, np.abs(C.e), how)
            half['sig_'+h][t] = q['sig_'+h]*S[t]; half['con_'+h][t] = q['con_'+h]
        params[f] = dict(a=p[0], b=p[1], c=p[2], **{'q_'+k: v for k, v in q.items()})
    ae = np.abs(T.e); idx = {f: np.where(T.fam == f)[0] for f in fams}
    keep = np.zeros(len(T.e), bool)
    for f, i in idx.items():
        keep[i[np.argsort(S[i], kind='stable')[:int(round(.7*len(i)))]]] = True

    def stats(ix):
        out = {}
        for k, h in half.items():
            cov = np.array([fmean((ae <= h).astype(float), w, ix[f]) for f in fams]); wid = np.array([fmean(2*h, w, ix[f]) for f in fams])
            # matched coverage (diagnostic, uses eval labels): one common multiplier so that mean family coverage is 80%
            r = ae/h; lo, hi = 0., 100.
            for _ in range(40):
                mid = (lo+hi)/2
                if np.mean([fmean((r <= mid).astype(float), w, ix[f]) for f in fams]) >= LEVEL:
                    hi = mid
                else:
                    lo = mid
            out[k] = dict(cov=cov, width=wid, matched_width=hi*wid)
        full = np.array([fmean(ae, w, ix[f]) for f in fams])
        kept = np.array([fmean(ae, w, ix[f][keep[ix[f]]]) for f in fams])
        return out, full, kept

    out, full, kept = stats(idx)
    short = lambda o, x, y: 100*(1-o[x]['matched_width'].mean()/o[y]['matched_width'].mean())
    heads = lambda o, fu, ke: dict(
        cov_hier=100*o['sig_h']['cov'].mean(), cov_hier_const=100*o['con_h']['cov'].mean(), cov_image=100*o['sig_i']['cov'].mean(), cov_image_const=100*o['con_i']['cov'].mean(),
        shorten_matched_pct=short(o, 'sig_h', 'con_h'), shorten_as_calibrated_pct=100*(1-o['sig_h']['width'].mean()/o['con_h']['width'].mean()),
        retain_gain_pct=100*(1-ke.mean()/fu.mean()), retain_gain_mean_of_family_pct=float(np.mean(100*(1-ke/fu))))
    H = heads(out, full, kept)
    rng = np.random.default_rng(0); groups = {f: [idx[f][T.scene[idx[f]] == s] for s in np.unique(T.scene[idx[f]])] for f in fams}
    boot = collections.defaultdict(list)
    for _ in range(1000):
        ix = {f: np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]) for f, g in groups.items()}
        # a resampled scene keeps its per-image weights, so repeats count as repeats
        o, fu, ke = stats({f: (v if keep[v].any() else idx[f]) for f, v in ix.items()})
        for k, v in heads(o, fu, ke).items():
            boot[k].append(v)
    head = {k: dict(value=float(v), ci=[float(x) for x in np.percentile(boot[k], [2.5, 97.5])]) for k, v in H.items()}
    per = {f: dict(images=int(len(idx[f])), scenes=len(groups[f]), abs_e=float(full[i]), abs_e_kept70=float(kept[i]), retain_gain_pct=float(100*(1-kept[i]/full[i])),
                   **{f'{k}_{q}': float(out[k][q][i]*(100 if q == 'cov' else 1)) for k in half for q in ('cov', 'width', 'matched_width')}, **params[f]) for i, f in enumerate(fams)}
    img = {k: 100*float(np.mean([np.mean(ae[idx[f]] <= h[idx[f]]) for f in fams])) for k, h in half.items()}
    return dict(headline=head, families=per, coverage_image_weighted=img)


def main(argc, *argv):
    which = argv[1]
    cal_rows, info = load('dev'); C = Set(cal_rows)
    if which == 'dev':
        T, rows = C, cal_rows
    else:
        rows, info2 = load('judge'); T = Set(rows); info = dict(dev=info, judge=info2)
    res = evaluate(C, T); res['info'] = info; res['n_cal'] = len(C.e); res['n_eval'] = len(T.e)
    if which == 'judge':
        # logged look. The point prediction is unchanged by this idea, so base == new.
        E = {}
        for r in rows:
            E[r[0], r[1], r[2]] = float(r[3])
        H = lib.half_map(); packfam = {(x['scene']): x['family'] for x in lib.pack('eth3d', 'all')}
        E = {((packfam[k[1]] if k[0] == 'ETH3D' else k[0]), k[1], k[2]): v for k, v in E.items()}
        res['point_score'] = lib.judge('error-model-3', E, dict(E), 'interval idea: point prediction unchanged (base == new); coverage, width and risk-coverage computed once on judge half in intervals/test.py')
    json.dump(res, open(HERE/f'{which}.json', 'w'), indent=1)
    print(json.dumps(res['headline'], indent=0)); print(info, res['n_cal'], res['n_eval'], res['coverage_image_weighted'])
    print('%-18s %5s %4s | %6s | cov sigH conH sigI conI | wid sigH conH | matched sigH conH | kept gain | a b c' % ('family', 'img', 'scn', 'abs_e'))
    for f, v in res['families'].items():
        print('%-18s %5d %4d | %.3f | %3.0f %3.0f %3.0f %3.0f | %.3f %.3f | %.3f %.3f | %5.1f | %.3f %.2f %.2f q=%.2f' % (f, v['images'], v['scenes'], v['abs_e'], v['sig_h_cov'], v['con_h_cov'], v['sig_i_cov'], v['con_i_cov'], v['sig_h_width'], v['con_h_width'], v['sig_h_matched_width'], v['con_h_matched_width'], v['retain_gain_pct'], v['a'], v['b'], v['c'], v['q_sig_h']))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
