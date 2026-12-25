"""N6_S9_text blind recomputation library (D11_new audit).

Own code, written from the paper's stated method (draft 11, section 3.1, S5, S9 / Table S8)
and the pre-run rules of X29 (draw scheme, cell list of X29d). Reads only raw per-photo files:
results/dimed_errors/errors_44runs.npz (cut photos, published runs) and
results/x22/records.jsonl.gz (whole photos, frame W, cameras U and K).
"""
import gzip
import json
import math

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
NPZ = ROOT + '/results/dimed_errors/errors_44runs.npz'
X22 = ROOT + '/results/x22/records.jsonl.gz'
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SIX = [s for s in SETS if s != 'DIODE']  # re-run sets on whole photos
C0 = 0.0407
T975_6 = 2.4469118511449692  # t quantile .975, 6 df
T975 = {5: 2.5705818366147395, 6: 2.4469118511449692}
MOGE = 'moge2'
RERUN = ['metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
NAME = {'depthpro2_h': 'Depth Pro 2 (largest)', 'metricanything_pointmap': 'MetricAnything',
        'unik3d': 'UniK3D-L', 'foundationgeo': 'FoundationGeo-1.1', 'depthpro2': 'Depth Pro 2 L',
        'unidepth_v2': 'UniDepthV2-L', 'moge2_vitl_normal': 'MoGe-2 with normals'}


def block(s, f, p):
    if s == 'NYUv2':
        return int(f) // 8
    if s == 'DDAD':
        return int(f.split('/')[1]) // 80
    return str(p)


class Data:
    def __init__(self):
        z = np.load(NPZ, allow_pickle=False)
        ds, pl, fn, E = z['ds'], z['pl'], z['fn'], z['E']
        runs = [str(r) for r in z['runs']]
        idx, setid, gplace, P, poff = [], [], [], [], []
        off = 0
        self.ids = []
        for j, s in enumerate(SETS):
            ii = np.where(ds == s)[0]
            labs = [block(s, fn[i], pl[i]) for i in ii]
            u = sorted(set(labs))  # numeric order for NYUv2/DDAD blocks, string order otherwise (as np.unique)
            m = {lab: k for k, lab in enumerate(u)}
            idx.extend(ii.tolist())
            setid.extend([j] * len(ii))
            gplace.extend([off + m[lab] for lab in labs])
            P.append(len(u))
            poff.append(off)
            off += len(u)
            self.ids.extend([(s, str(fn[i])) for i in ii])
        self.idx = np.array(idx)
        self.setid = np.array(setid)
        self.gplace = np.array(gplace)
        self.P = np.array(P)
        self.poff = np.array(poff)
        self.Ptot = off
        self.np_ = np.bincount(self.gplace, minlength=off).astype(float)
        self.N = len(self.idx)
        self.setof_place = np.repeat(np.arange(len(SETS)), self.P)
        # cut errors
        self.err = {}
        for k, r in enumerate(runs):
            if r.endswith('_withK'):
                self.err[('cut', 'K', r[:-6])] = E[self.idx, k].astype(float)
            else:
                self.err[('cut', 'U', r)] = E[self.idx, k].astype(float)
        self.runs = runs
        # whole errors (x22, frame W); DIODE keeps the published (cut) errors
        pos = {key: i for i, key in enumerate(self.ids)}
        whole = {}
        with gzip.open(X22, 'rt') as fh:
            for line in fh:
                r = json.loads(line)
                if r['frame'] != 'W' or r['cam'] not in ('U', 'K'):
                    continue
                if r['model'] not in [MOGE] + RERUN:
                    continue
                key = (r['model'], r['cam'])
                if key not in whole:
                    whole[key] = np.full(self.N, np.nan)
                e = r['e']
                if e is None or not math.isfinite(e) or r['n'] < 0.99 * r['n_truth']:
                    raise SystemExit('missing whole value %r' % (r['set'], r['id']))
                i = pos[(r['set'], r['id'])]
                if not np.isnan(whole[key][i]):
                    raise SystemExit('duplicate')
                whole[key][i] = e
        jd = SETS.index('DIODE')
        for (m, cam), arr in whole.items():
            d = self.setid == jd
            arr[d] = self.err[('cut', cam, m)][d]
            if np.isnan(arr).any():
                raise SystemExit('whole has missing photos %s %s' % (m, cam))
            self.err[('whole', cam, m)] = arr
        both = sorted(r for r in runs if not r.endswith('_withK') and (r + '_withK') in runs)
        self.runs18 = [r for r in both if r != MOGE]

    # ---------------- draws
    def draws(self, scheme, seed, B):
        """List of count matrices (B x P_j), one per set in SETS order."""
        C = []
        for j, Pj in enumerate(self.P):
            if scheme == 'data':
                C.append(np.ones((1, Pj)))
                continue
            if scheme == 'rules':  # X29 R3/R5: default_rng([seed, j]).multinomial(P_j, 1/P_j, B)
                rng = np.random.default_rng([seed, j])
            else:  # independent seeds of this replicator
                rng = np.random.default_rng([seed, j, 31337])
            C.append(rng.multinomial(Pj, np.full(Pj, 1.0 / Pj), size=B).astype(float))
        return {'C': C, 'B': C[0].shape[0], 'key': (scheme, seed, B)}

    # ---------------- scores
    def place_mean(self, e):
        return np.bincount(self.gplace, weights=e, minlength=self.Ptot) / self.np_

    def scores_fixed(self, e, k, D):
        pm = self.place_mean(np.abs(e + k))
        out = np.empty((D['B'], len(SETS)))
        for j in range(len(SETS)):
            seg = pm[self.poff[j]:self.poff[j] + self.P[j]]
            out[:, j] = D['C'][j] @ seg / self.P[j]
        return out

    def own_k(self, e, D, others):
        """Per draw, the k that minimises the weighted mean |e + k| over the sets `others`
        (photos equal within place, places equal within set, sets equal), draw weights."""
        mask = np.isin(self.setid, others)
        x = -e[mask]
        gp = self.gplace[mask]
        sid = self.setid[mask]
        o = np.argsort(x, kind='stable')
        x, gp, sid = x[o], gp[o], sid[o]
        f = 1.0 / (self.np_[gp] * self.P[sid])
        oplaces = np.concatenate([np.arange(self.poff[j], self.poff[j] + self.P[j]) for j in others])
        loc = np.full(self.Ptot, -1)
        loc[oplaces] = np.arange(len(oplaces))
        lp = loc[gp]
        Nn = len(x)
        M = np.zeros((len(oplaces), Nn))
        M[lp, np.arange(Nn)] = f
        M = np.cumsum(M, axis=1)
        Cm = np.concatenate([D['C'][j] for j in others], axis=1)  # B x Npl
        half = len(others) / 2.0
        B = D['B']
        lo = np.zeros(B, dtype=int)
        hi = np.full(B, Nn - 1)
        while True:
            act = lo < hi
            if not act.any():
                break
            mid = (lo + hi) // 2
            val = np.einsum('bp,pb->b', Cm, M[:, mid])
            cond = val >= half - 1e-9
            hi = np.where(act & cond, mid, hi)
            lo = np.where(act & ~cond, mid + 1, lo)
        return x[lo]

    def scores_own(self, e, D, sets):
        js = [SETS.index(s) for s in sets]
        out = np.full((D['B'], len(SETS)), np.nan)
        for j in js:
            others = [i for i in js if i != j]
            k = self.own_k(e, D, others)
            msk = self.setid == j
            es = e[msk]
            pl = self.gplace[msk] - self.poff[j]
            w = D['C'][j][:, pl] / self.np_[self.gplace[msk]][None, :]
            A = np.abs(es[None, :] + k[:, None])
            out[:, j] = (A * w).sum(1) / self.P[j]
        return out


class Engine:
    """Caches set scores per (column, draws)."""

    def __init__(self, data):
        self.d = data
        self.cache = {}

    def S(self, col, D, sets):
        feed, cam, model, const = col
        if const == 'own':
            key = (col, tuple(sets), D['key'])
        else:
            key = (col, None, D['key'])
        if key not in self.cache:
            e = self.d.err[(feed, cam, model)]
            if const == 'own':
                self.cache[key] = self.d.scores_own(e, D, sets)
            else:
                self.cache[key] = self.d.scores_fixed(e, const, D)
        return self.cache[key]

    def gain(self, A, Bc, D, sets):
        js = [SETS.index(s) for s in sets]
        sa = self.S(A, D, sets)[:, js].mean(1)
        sb = self.S(Bc, D, sets)[:, js].mean(1)
        return 100.0 * (1.0 - sa / sb)

    def comp(self, c, D, sets):
        """c: ('gain', A, B) or ('change', (Aw, Bw), (Ac, Bc))."""
        if c[0] == 'gain':
            return self.gain(c[1], c[2], D, sets)
        return self.gain(c[1][0], c[1][1], D, sets) - self.gain(c[2][0], c[2][1], D, sets)

    def per_set(self, c, D):
        """Per-set gains on the data (own constants fitted on the other six sets)."""
        assert c[0] == 'gain'
        sa = self.S(c[1], D, SETS)[0]
        sb = self.S(c[2], D, SETS)[0]
        return 100.0 * (1.0 - sa / sb)


def klass(lo, hi):
    if lo > 0:
        return 'ahead'
    if hi < 0:
        return 'behind'
    return 'not shown'


def t_interval(g):
    g = np.asarray(g, float)
    n = len(g)
    m = g.mean()
    h = T975[n - 1] * g.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h
