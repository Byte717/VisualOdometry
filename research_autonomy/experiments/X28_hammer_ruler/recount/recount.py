"""Blind recount of X28 step 1 (RULES.md v2, sections 2.1-2.6), written from the rules alone."""
import csv
import gzip
import hashlib
import itertools
import json
import sys
from collections import defaultdict

import numpy as np

REPO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
REC = '/private/tmp/claude-501/s/906172175133/scratchpad/x28/rec/records.jsonl.gz'
ZMED = REPO + '/research_autonomy/experiments/X28_hammer_ruler/step1_zmed.jsonl'
LIST = REPO + '/research_autonomy/code/x22/list.json'
DIMED = REPO + '/research_autonomy/results/dimed_errors/errors_44runs.npz'
H62 = REPO + '/research_pmcn/continuation/runs/H62-ee73379c4a13da7e/per_frame.csv'
H61 = REPO + '/research_pmcn/continuation/runs/H61-02ef0a036cae0029/per_frame.csv'
HASH = {REC: 'ea51f211e1df9ee66736a1b2a53c665c96d680c0e442d9f4a79bbc7cefa2277d'}
HASH_PREFIX = {DIMED: ('3a4c1fb5', 'ce04e'), H62: ('67925d6b', '5773'),
               H61: ('0768420f', 'aebba268d10bd')}
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
SETS = ['HAMMER', 'NYUv2', 'iBims-1']
NB = 10000
OUT = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def f3(v):
    return 'nan' if v is None or not np.isfinite(v) else f'{v:+.3f}'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def counts(idx, k):
    return np.stack([(idx == j).sum(1) for j in range(k)], 1).astype(float)


class Hammer:
    """HAMMER frame-W layout: photo order, scenes, recordings, twins, x."""

    def __init__(self, ids, places, x):
        self.ids, self.x = ids, np.asarray(x, float)
        self.scenes = sorted(set(places), key=lambda s: int(s.replace('scene', '')))
        self.sj = np.array([self.scenes.index(p) for p in places])
        self.rec = [i.split('/')[0] for i in ids]
        self.frame = [int(i.split('/')[1]) for i in ids]
        self.recs = sorted(set(self.rec))
        self.rk = np.array([self.recs.index(r) for r in self.rec])
        self.naked = np.array(['_naked' in r for r in self.rec])
        self.n_j = np.bincount(self.sj, minlength=7).astype(float)
        # shift groups: a recording and its naked twin
        grp = defaultdict(dict)
        for r in self.recs:
            key = r.replace('_naked', '')
            idx = np.array(sorted([i for i in range(len(ids)) if self.rec[i] == r],
                                  key=lambda i: self.frame[i]))
            grp[key]['n' if '_naked' in r else 'w'] = idx
        self.groups = [grp[k] for k in sorted(grp)]
        for g in self.groups:
            if 'n' in g:
                fw = [self.frame[i] for i in g['w']]
                fn = [self.frame[i] for i in g['n']]
                assert fw == fn, 'twin frame lists differ'

    def scene_means(self, E):
        return np.stack([np.bincount(self.sj, weights=E[m], minlength=7) for m in range(E.shape[0])]) / self.n_j

    def stats(self, E):
        em = self.scene_means(E)
        gm = em.mean(1)
        B = ((em - gm[:, None]) ** 2).mean(1)
        res = E - em[:, self.sj]
        W = (np.stack([np.bincount(self.sj, weights=res[m] ** 2, minlength=7) for m in range(E.shape[0])]) / self.n_j).mean(1)
        S_m = B / (B + W)
        xb = np.bincount(self.sj, weights=self.x, minlength=7) / self.n_j
        dx = self.x - xb[self.sj]
        Sxx = np.bincount(self.sj, weights=dx * dx, minlength=7) / self.n_j
        Sxy = np.stack([np.bincount(self.sj, weights=dx * res[m], minlength=7) for m in range(E.shape[0])]) / self.n_j
        b = Sxy.sum(1) / Sxx.sum()
        cc = np.corrcoef(em)
        r = np.median([cc[a, c] for a, c in itertools.combinations(range(E.shape[0]), 2)])
        return dict(em=em, gm=gm, B=B, W=W, S_m=S_m, S=float(np.median(S_m)), Sxx=Sxx, Sxy=Sxy, b=b, r=float(r), xb=xb)

    def decompose(self, E, b):
        """e = ē_j + b_m (x - x̄_j) + D + V + U, per model and scene (RULES 2.4)."""
        M = E.shape[0]
        mean = np.zeros_like(E)
        D = np.zeros_like(E)
        V = np.zeros_like(E)
        U = np.zeros_like(E)
        x = self.x
        for j in range(7):
            P = np.where(self.sj == j)[0]
            xj = x[P].mean()
            rks = sorted(set(self.rk[P]))
            for m in range(M):
                e = E[m, P]
                ej = e.mean()
                xk = np.array([x[P][self.rk[P] == k].mean() for k in rks])
                ek = np.array([e[self.rk[P] == k].mean() for k in rks])
                nk = np.array([(self.rk[P] == k).sum() for k in rks], float)
                SSB = (nk * (xk - xj) ** 2).sum()
                bb = (nk * (xk - xj) * (ek - ej)).sum() / SSB if len(rks) > 1 and SSB > 1e-15 else 0.0
                pos = np.array([rks.index(k) for k in self.rk[P]])
                dxw = x[P] - xk[pos]
                SSW = (dxw ** 2).sum()
                bw = (dxw * (e - ek[pos])).sum() / SSW if SSW > 1e-15 else 0.0
                mean[m, P] = ej
                D[m, P] = bb * (xk[pos] - xj) + bw * dxw - b[m] * (x[P] - xj)
                V[m, P] = (ek[pos] - ej) - bb * (xk[pos] - xj)
                U[m, P] = (e - ek[pos]) - bw * dxw
        common = b[:, None] * (x - (np.bincount(self.sj, weights=x, minlength=7) / self.n_j)[self.sj])
        assert np.abs(mean + common + D + V + U - E).max() < 1e-12
        return mean, D, V, U

    def shift(self, U, rng):
        Us = U.copy()
        for g in self.groups:
            n = len(g['w'])
            s = int(rng.integers(0, n))
            for key in ('w', 'n'):
                if key in g:
                    Us[:, g[key]] = np.roll(U[:, g[key]], s, axis=1)
        return Us


def boot(st, C):
    num = st['Sxy'] @ C.T
    den = st['Sxx'] @ C.T
    return num / den


def interval(bs):
    return np.percentile(bs, [2.5, 97.5], axis=1).T


def side_counts(iv):
    pos = int((iv[:, 0] > 0).sum())
    neg = int((iv[:, 1] < 0).sum())
    return pos, neg


def readings(st, C):
    iv = interval(boot(st, C))
    pos, neg = side_counts(iv)
    slope = max(pos, neg) >= 4
    return dict(iv=iv, pos=pos, neg=neg, SLOPE=slope, DISTANCE=slope and st['S'] <= .4,
                PER_SCENE=st['S'] >= .7 and st['r'] >= .9)


def main(argc: int, *argv: str) -> int:
    out_path = argv[1] if argc > 1 else None
    # ---- 1. hashes
    for p, h in HASH.items():
        assert sha(p) == h, p
    for p, (a, z) in HASH_PREFIX.items():
        h = sha(p)
        assert h.startswith(a) and h.endswith(z), p
    say('hashes OK (records full; DIMED, H62, H61 by stated prefix/suffix)')
    L = json.load(open(LIST))
    place = {(s, i): p for s in SETS for i, p in L[s]}
    Z = {}
    for line in open(ZMED):
        d = json.loads(line)
        k = (d['set'], d['id'])
        assert k not in Z
        Z[k] = d
    assert set(Z) == set(place), 'zmed photos != list.json photos'
    for k, d in Z.items():
        assert d['place'] == place[k], k
    # ---- 2. z_med-only parts: cross-set gate
    say('== 2.6 cross-set gate (z_med in [0.7, 1.2] m)')
    inbin = {k: 0.7 <= Z[k]['z_med'] <= 1.2 for k in Z}
    gate = {}
    for s in SETS:
        ks = [k for k in Z if k[0] == s and inbin[k]]
        gate[s] = (len(ks), len(set(place[k] for k in ks)))
        say(f'  {s}: in-bin photos {gate[s][0]}, places {gate[s][1]}  (all photos {sum(1 for k in Z if k[0]==s)})')
    oth_ph = gate['NYUv2'][0] + gate['iBims-1'][0]
    oth_pl = gate['NYUv2'][1] + gate['iBims-1'][1]
    gate_ok = not (oth_ph < 30 or oth_pl < 8)
    say(f'  NYUv2+iBims-1: photos {oth_ph}, places {oth_pl} -> gate', 'PASSES' if gate_ok else 'cannot be read')
    # D5 pairing check from z_med alone
    # ---- 3. records
    R = {}
    with gzip.open(REC, 'rt') as fh:
        for line in fh:
            d = json.loads(line)
            if d['frame'] != 'W' or d['set'] not in SETS or d['model'] not in MODELS or d['cam'] not in ('K', 'U'):
                continue
            k = (d['set'], d['id'], d['model'], d['cam'])
            assert k not in R, ('duplicate', k)
            R[k] = d
    for cam in 'KU':
        nh = sum(1 for k in R if k[0] == 'HAMMER' and k[3] == cam)
        assert nh == 3875, (cam, nh)
    assert len(R) == 15290, len(R)
    for k, d in R.items():
        assert np.isfinite(d['e']), k
        assert Z[(k[0], k[1])]['n_valid'] == d['n_truth'], k
        assert d['place'] == place[(k[0], k[1])], k
    say('input checks OK: 3875 HAMMER W rows per camera, 15290 rows finite, n_valid == n_truth, places agree')

    hid = [i for i, _ in L['HAMMER']]
    H = Hammer(hid, [p for _, p in L['HAMMER']], [np.log(Z[('HAMMER', i)]['z_med']) for i in hid])
    EK = np.array([[R[('HAMMER', i, m, 'K')]['e'] for i in hid] for m in MODELS])
    EU = np.array([[R[('HAMMER', i, m, 'U')]['e'] for i in hid] for m in MODELS])
    say('scenes', H.scenes, 'n_j', H.n_j.astype(int).tolist(), 'recordings', len(H.recs), 'shift groups', len(H.groups))

    rng = np.random.default_rng(20261225)
    C7 = counts(rng.integers(0, 7, size=(NB, 7)), 7)
    rng6 = np.random.default_rng(20261225)
    C6 = counts(rng6.integers(0, 6, size=(NB, 6)), 6)
    allidx = np.array(list(itertools.product(range(7), repeat=7)), dtype=np.int8)
    CX = counts(allidx, 7)
    del allidx

    # ---- 2.2 quantities, K
    st = H.stats(EK)
    rd = readings(st, C7)
    bx = interval(boot(st, CX))
    say('== 2.2 K, frame W, HAMMER (places = 7 scenes equal), raw')
    for m, name in enumerate(MODELS):
        loso = [(st['Sxy'][m].sum() - st['Sxy'][m, j]) / (st['Sxx'].sum() - st['Sxx'][j]) for j in range(7)]
        say(f'  {name:24s} mean {f3(st["gm"][m])} B {st["B"][m]:.4f} W {st["W"][m]:.4f} S_m {st["S_m"][m]:.3f} '
            f'b {f3(st["b"][m])} MC[{f3(rd["iv"][m,0])},{f3(rd["iv"][m,1])}] exact[{f3(bx[m,0])},{f3(bx[m,1])}] '
            f'LOSO[{f3(min(loso))},{f3(max(loso))}]')
    say(f'  S = {st["S"]:.3f}  r = {st["r"]:.3f}  slope counts: MC excl>0 {rd["pos"]}, excl<0 {rd["neg"]}; '
        f'exact excl>0 {side_counts(bx)[0]}, excl<0 {side_counts(bx)[1]}')
    # fragility via D7 draws (6 scenes)
    frag = []
    for m in range(5):
        side = 1 if rd['iv'][m, 0] > 0 else (-1 if rd['iv'][m, 1] < 0 else 0)
        if side == 0:
            continue
        lost = []
        for j in range(7):
            keep = [k for k in range(7) if k != j]
            bs = (st['Sxy'][m, keep] @ C6.T) / (st['Sxx'][keep] @ C6.T)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            if not ((side > 0 and lo > 0) or (side < 0 and hi < 0)):
                lost.append(H.scenes[j])
        if lost:
            frag.append((MODELS[m], lost))
    say('  fragile slopes (D7 6-scene draws):', frag if frag else 'none')
    say(f'  PER-SCENE criteria (S>=.7 & r>=.9): {rd["PER_SCENE"]}; DISTANCE criteria: {rd["DISTANCE"]}; SLOPE criteria: {rd["SLOPE"]}')
    c = np.median(st['em'], 0)
    order = np.argsort(-c)
    carry = sorted(order[:2].tolist())
    say('  c_j:', ', '.join(f'{H.scenes[j]} {f3(c[j])}' for j in range(7)))
    say(f'  carrying: {[H.scenes[j] for j in carry]}; gap 2nd-3rd = {c[order[1]] - c[order[2]]:.3f}')
    other = [j for j in range(7) if j not in carry]
    for m, name in enumerate(MODELS):
        a, o = st['em'][m, carry].mean(), st['em'][m, other].mean()
        say(f'    {name:24s} set mean {f3(st["gm"][m])} = 2/7*{f3(a)} + 5/7*{f3(o)} -> {f3(2/7*a)} + {f3(5/7*o)}')

    # C3(b) self-check
    H2 = Hammer(hid, [p for _, p in L['HAMMER']], H.x + np.log(1.1))
    st2 = H2.stats(EK - np.log(1.1))
    ok = (np.abs(st2['em'] - st['em'] + np.log(1.1)).max() < 1e-9 and np.abs(st2['S_m'] - st['S_m']).max() < 1e-9
          and np.abs(st2['b'] - st['b']).max() < 1e-9 and abs(st2['r'] - st['r']) < 1e-9)
    say('  C3(b) self-check:', 'pass' if ok else 'FAIL')

    # ---- 2.4 controls
    say('== 2.4 controls (200 plants each)')
    cbar_j = st['em'].mean(0)
    E0 = EK - (cbar_j - cbar_j.mean())[H.sj][None, :]
    st0 = H.stats(E0)
    say(f'  C1 background alone: S {st0["S"]:.3f} r {st0["r"]:.3f} B_m {np.round(st0["B"],4).tolist()} W_m {np.round(st0["W"],4).tolist()}')
    r1 = np.random.default_rng(28001)
    n_c1 = 0
    lit = 0
    for _ in range(200):
        sc = r1.choice(7, size=2, replace=False)
        add = np.isin(H.sj, sc) * .3
        s1 = H.stats(E0 + add[None, :])
        n_c1 += s1['S'] >= .7 and s1['r'] >= .9
        s1b = H.stats(EK + add[None, :])  # literal plant on the real data (description), same draws
        lit += s1b['S'] >= .7 and s1b['r'] >= .9
    c1_pass = n_c1 >= 160
    say(f'  C1: {n_c1}/200 PER-SCENE -> {"pass" if c1_pass else "FAIL"}  (literal plant on real data, same scene draws: {lit}/200)')
    mean, D, V, U = H.decompose(EK, st['b'])
    r2 = np.random.default_rng(28002)
    nd = ns = 0
    bs_rec, S_rec, bg_slope = [], [], []
    plant = .15 * (0.0 - H.x)
    for _ in range(200):
        Us = H.shift(U, r2)
        bg = mean + D + V + Us
        bg_slope.append(H.stats(bg)['b'].mean())
        sp = H.stats(bg + plant[None, :])
        rp = readings(sp, C7)
        nd += rp['DISTANCE']
        ns += rp['SLOPE']
        bs_rec.append(sp['b'])
        S_rec.append(sp['S'])
    c2d, c2s = nd >= 160, ns >= 160
    say(f'  C2-DISTANCE: {nd}/200 -> {"pass" if c2d else "FAIL"}; C2-SLOPE: {ns}/200 -> {"pass" if c2s else "FAIL"}')
    say(f'    median recovered b_m {np.round(np.median(np.array(bs_rec), 0), 3).tolist()}; plants median S {np.median(S_rec):.3f}; '
        f'mean common slope of unplanted background {np.mean(bg_slope):+.4f}')
    r6 = np.random.default_rng(28006)
    n2d = n2s = 0
    n2_slope = []
    for _ in range(200):
        sgn = r6.choice(np.array([-1.0, 1.0]), size=7)
        Us = H.shift(U, r6)
        e = mean + V + sgn[H.sj][None, :] * D + Us
        sp = H.stats(e)
        rp = readings(sp, C7)
        n2d += rp['DISTANCE']
        n2s += rp['SLOPE']
        n2_slope.append(sp['b'].mean())
    say(f'  N2: DISTANCE {n2d}/200 ({"holds" if n2d <= 10 else "VOID"}), SLOPE {n2s}/200 ({"holds" if n2s <= 10 else "VOID"}); '
        f'mean null slope {np.mean(n2_slope):+.4f}')

    # ---- marks
    if rd['PER_SCENE']:
        mark = 'PER-SCENE'
    elif rd['DISTANCE']:
        mark = 'DISTANCE' if n2d <= 10 else 'no mark (DISTANCE criteria met, but its null read DISTANCE too often)'
    else:
        failed = [n for n, ok_ in (('C1', c1_pass), ('C2-DISTANCE', c2d)) if not ok_]
        mark = 'OPEN' if not failed else f'no mark, description only (failed: {", ".join(failed)})'
    failed_lit = [n for n, ok_ in (('C1', c1_pass), ('C2-DISTANCE', c2d)) if not ok_]
    lit_mark = ('no mark (failed positive control: ' + ', '.join(failed_lit) + ')') if failed_lit else \
        ('PER-SCENE' if rd['PER_SCENE'] else 'DISTANCE' if rd['DISTANCE'] else 'OPEN')
    say('== STEP 1 MARK (RULES 2.3 gating, C6):', mark)
    say('== STEP 1 MARK (brief literal rule):', lit_mark)
    if rd['SLOPE']:
        say('  SLOPE:', 'reads' if n2s <= 10 else 'void (N2)', f'(neg {rd["neg"]}, pos {rd["pos"]})')
    else:
        say('  SLOPE: not met;', 'C2-SLOPE passed' if c2s else 'C2-SLOPE failed -> not powered')

    # ---- D5
    say('== D5 with-objects minus naked (pairs: same recording index and frame)')
    idx = {i: n for n, i in enumerate(hid)}
    def partner(i):
        rec, fr = i.split('/')
        a, k = rec.rsplit('_', 1)
        return f'{a}_naked_{k}/{fr}'
    pairs = [(idx[i], idx[partner(i)]) for i in hid if '_naked' not in i and partner(i) in idx]
    pw = np.array([p[0] for p in pairs])
    pn = np.array([p[1] for p in pairs])
    psj = H.sj[pw]
    ps = sorted(set(psj.tolist()))
    say(f'  pairs {len(pairs)} in {len(ps)} scenes {[H.scenes[j] for j in ps]}')
    dz = np.log([Z[('HAMMER', hid[a])]['z_med'] for a in pw]) - np.log([Z[('HAMMER', hid[b])]['z_med'] for b in pn])
    say('  pairing check, ln z_med(with)-ln z_med(naked): per-scene median', ', '.join(f'{H.scenes[j]} {f3(np.median(dz[psj==j]))}' for j in ps),
        f'| all: p5 {f3(np.percentile(dz,5))} median {f3(np.median(dz))} p95 {f3(np.percentile(dz,95))}')
    r4 = np.random.default_rng(28004)
    C5 = counts(r4.integers(0, 6, size=(NB, 6)), 6)
    for cam, E in (('K', EK), ('U', EU)):
        for m, name in enumerate(MODELS):
            d = E[m, pw] - E[m, pn]
            dj = np.array([d[psj == j].mean() for j in ps])
            bsd = (C5 @ dj) / 6
            lo, hi = np.percentile(bsd, [2.5, 97.5])
            say(f'  {cam} {name:24s} d = {f3(dj.mean())} [{f3(lo)},{f3(hi)}]')
    for cam, E in (('K', EK), ('U', EU)):
        nk = np.array([[E[m, (H.sj == j) & H.naked].mean() if ((H.sj == j) & H.naked).any() else np.nan for j in range(7)] for m in range(5)])
        wo = np.array([[E[m, (H.sj == j) & ~H.naked].mean() for j in range(7)] for m in range(5)])
        say(f'  {cam} naked-only scene medians over models:', ', '.join(f'{H.scenes[j]} {f3(np.median(nk[:, j]))}' for j in range(7)))
        say(f'  {cam} with-objects-only scene medians over models:', ', '.join(f'{H.scenes[j]} {f3(np.median(wo[:, j]))}' for j in range(7)))

    # ---- D10
    say('== D10 within-scene slope, one intercept per recording (29), places equal, K')
    xr = np.bincount(H.rk, weights=H.x) / np.bincount(H.rk)
    dxr = H.x - xr[H.rk]
    w = 1.0 / H.n_j[H.sj]
    Sxx10 = np.bincount(H.sj, weights=w * dxr * dxr, minlength=7)
    for m, name in enumerate(MODELS):
        er = np.bincount(H.rk, weights=EK[m]) / np.bincount(H.rk)
        Sxy10 = np.bincount(H.sj, weights=w * dxr * (EK[m] - er[H.rk]), minlength=7)
        b10 = Sxy10.sum() / Sxx10.sum()
        bs = (C7 @ Sxy10) / (C7 @ Sxx10)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        say(f'  {name:24s} b10 {f3(b10)} [{f3(lo)},{f3(hi)}]')

    # ---- D9
    say('== D9 rigid-offset signature (K)')
    bmj = st['Sxy'] / st['Sxx'][None, :]
    nkd = []
    for j in range(7):
        P = (H.sj == j) & H.naked
        if P.sum() < 2:
            nkd.append([np.nan] * 5)
            continue
        dx = H.x[P] - H.x[P].mean()
        nkd.append([(dx * (EK[m, P] - EK[m, P].mean())).sum() / (dx * dx).sum() for m in range(5)])
    nkd = np.array(nkd).T

    def rho(m, j, bj, cj):
        return -(bj - np.median(bmj[m, other])) / (cj - np.median(st['em'][m, other]))
    cnt_rigid = cnt_scale = 0
    for m, name in enumerate(MODELS):
        rr = []
        txt = []
        for j in carry:
            r0 = rho(m, j, bmj[m, j], st['em'][m, j])
            P = np.where(H.sj == j)[0]
            lr = []
            for k in sorted(set(H.rk[P])):
                Q = P[H.rk[P] != k]
                dx = H.x[Q] - H.x[Q].mean()
                bq = (dx * (EK[m, Q] - EK[m, Q].mean())).sum() / (dx * dx).sum()
                lr.append(rho(m, j, bq, EK[m, Q].mean()))
            rr.append(r0)
            txt.append(f'{H.scenes[j]} rho {f3(r0)} LORO[{f3(min(lr))},{f3(max(lr))}]')
        cnt_rigid += all(v >= .5 for v in rr)
        cnt_scale += all(v <= .2 for v in rr)
        say(f'  {name:24s}', '; '.join(txt), '| b_mj all', np.round(bmj[m], 3).tolist(), 'naked', np.round(nkd[m], 3).tolist())
    d9 = 'rigid-offset signature' if cnt_rigid >= 4 else 'scale-like' if cnt_scale >= 4 else 'unclear'
    say(f'  D9 reading: {d9} (rigid count {cnt_rigid}, scale count {cnt_scale})')

    # ---- D8
    say('== D8 DIMED, HAMMER, 25 published true-camera runs (CUT photos)')
    z = np.load(DIMED, allow_pickle=False)
    runs = [str(r) for r in z['runs']]
    sel = [r for r in runs if r.endswith('_withK')] + ['metric3d_v2', 'metricanything_depthmap']
    assert len(sel) == 25
    h = z['ds'] == 'HAMMER'
    Eh = z['E'][h]
    plh = z['pl'][h]
    fnh = z['fn'][h]
    sjd = np.array([H.scenes.index(p) for p in plh])
    rkd = np.array([f.split('/')[0] for f in fnh])
    r5 = np.random.default_rng(28005)
    # recording draws per scene, shared by runs
    recs_j = [sorted(set(rkd[sjd == j])) for j in range(7)]
    draws = [r5.integers(0, len(recs_j[j]), size=(NB, len(recs_j[j]))) for j in range(7)]
    lifts, means, toofar, lift_pos = {}, {}, 0, 0
    for rn in sel:
        e = Eh[:, runs.index(rn)]
        sm = np.array([e[sjd == j].mean() for j in range(7)])
        means[rn] = sm.mean()
        lifts[rn] = sm[carry].mean() - sm[other].mean()
        toofar += means[rn] > 0
        lift_pos += lifts[rn] > 0
        # interval
        bsm = np.zeros((NB, 7))
        for j in range(7):
            sums = np.array([e[(sjd == j) & (rkd == r)].sum() for r in recs_j[j]])
            ns_ = np.array([((sjd == j) & (rkd == r)).sum() for r in recs_j[j]], float)
            cj = counts(draws[j], len(recs_j[j]))
            bsm[:, j] = (cj @ sums) / (cj @ ns_)
        lb = bsm[:, carry].mean(1) - bsm[:, other].mean(1)
        lo, hi = np.percentile(lb, [2.5, 97.5])
        say(f'  {rn:32s} mean {f3(means[rn])} lift {f3(lifts[rn])} [{f3(lo)},{f3(hi)}]')
    mn = min(lifts, key=lifts.get)
    say(f'  too far on average: {toofar}/25; lift > 0: {lift_pos}/25; smallest lift {f3(lifts[mn])} ({mn})')
    for rn in ['metric3d_v2', 'metricanything_depthmap']:
        e = Eh[:, runs.index(rn)]
        sm = np.array([e[sjd == j].mean() for j in range(7)])
        say(f'  corr({rn} scene means, c_j) = {np.corrcoef(sm, c)[0,1]:.3f}')
    for nm in ['moge2_withK']:
        e = Eh[:, runs.index(nm)]
        sm = np.array([e[sjd == j].mean() for j in range(7)])
        say(f'  sign check: DIMED {nm} scene means', np.round(sm, 3).tolist(), 'vs X22 moge2 K', np.round(st['em'][0], 3).tolist())

    # ---- 2.6 cross-set
    if gate_ok:
        say('== 2.6 cross-set Delta_m (K, frame W), interval seed 28003')
        r3 = np.random.default_rng(28003)
        hin = [i for i in range(len(hid)) if inbin[('HAMMER', hid[i])]]
        hsc = sorted(set(H.sj[hin].tolist()))
        oth = [(s, i) for s in ('NYUv2', 'iBims-1') for i, _ in L[s] if inbin[(s, i)]]
        opl = sorted(set((s, place[(s, i)]) for s, i in oth))
        CH = counts(r3.integers(0, len(hsc), size=(NB, len(hsc))), len(hsc))
        CO = counts(r3.integers(0, len(opl), size=(NB, len(opl))), len(opl))
        hsc5 = [j for j in hsc if j not in carry]
        CH5 = counts(r3.integers(0, len(hsc5), size=(NB, len(hsc5))), len(hsc5))
        say(f'  HAMMER in-bin scenes {[H.scenes[j] for j in hsc]}; other places {len(opl)}')
        for cam in 'KU':
            for m, name in enumerate(MODELS):
                eh = np.array([np.mean([R[('HAMMER', hid[i], name, cam)]['e'] for i in hin if H.sj[i] == j]) for j in hsc])
                eo = np.array([np.mean([R[(s, i, name, cam)]['e'] for s, i in oth if (s, place[(s, i)]) == p]) for p in opl])
                dlt = eh.mean() - eo.mean()
                bsd = (CH @ eh) / len(hsc) - (CO @ eo) / len(opl)
                eh5 = np.array([eh[hsc.index(j)] for j in hsc5])
                d5 = eh5.mean() - eo.mean()
                bs5 = (CH5 @ eh5) / len(hsc5) - (CO @ eo) / len(opl)
                say(f'  {cam} {name:24s} Delta7 {f3(dlt)} {np.round(np.percentile(bsd,[2.5,97.5]),3).tolist()}  '
                    f'Delta5 {f3(d5)} {np.round(np.percentile(bs5,[2.5,97.5]),3).tolist()}')

    # ---- PMCN
    say('== PMCN TransCG / T-LESS (MoGe-2 ViT-L), log_bias')
    for path, splits, arm in ((H62, ['TLESS', 'TransCG'], 'known_focal'), (H61, ['TransCG_full_true_label'], 'known_K')):
        rows = list(csv.DictReader(open(path)))
        for sp in splits:
            for a in (arm, 'baseline'):
                rr = [r for r in rows if r['split'] == sp and r['arm'] == a]
                lb = np.array([float(r['log_bias']) for r in rr])
                say(f'  {path.split("/")[-2][:3]} {sp:24s} {a:12s} frames {len(rr)} groups {len(set(r["group"] for r in rr))} '
                    f'mean {f3(lb.mean())} median {f3(np.median(lb))} >0 {(lb>0).sum()}')
    if out_path:
        with open(out_path, 'w') as fh:
            fh.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
