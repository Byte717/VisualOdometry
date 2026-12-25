"""LS2 blind recount, written from ../RULES.md alone (readings in NOTES.md).

Run from anywhere:  ~/.venvs/orin/bin/python -I recount.py [--dry]
"""
import sys
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
LINES = {'a': ('moge2', 'metricanything_pointmap'), 'b': ('unidepth_v2', 'unik3d')}
FOUR = LINES['a'] + LINES['b']
SETS = ('NYUv2', 'DDAD')
FEEDS = ('cut', 'whole')
S_TRUTH = {'NYUv2': .053, 'DDAD': .034}
SEED = 314159
D_MAIN, D_CTRL, PLANTS = 10_000, 2_000, 200


# ---------------------------------------------------------------- data

def load_real():
    sys.path.insert(0, f'{ROOT}/code/x22')
    import judge as J
    P, ds, pl, scene, lost = J.D.read_public()
    fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
    assert lost == 0 and len(fn) == len(ds), 'loader alignment'
    assert all((scene[ds == s] == fn[ds == s]).all() for s in SETS), 'loader alignment: photo ids'   # attempt 1 asserted this over all sets, where other sets' 4th item is not the id; no LS2 value had been computed
    R = J.load(f'{ROOT}/results/x22', ds, fn)
    out, info = {}, {}
    for s in SETS:
        idx = np.where(ds == s)[0]
        ids, place = fn[idx], pl[idx]
        cut = np.column_stack([P[m + J.KEY[c]][idx] for m in FOUR for c in 'UK'])        # columns m0U m0K m1U m1K ...
        whole = np.full_like(cut, np.nan); lowcov = 0; fov = np.full(len(idx), np.nan); fovmis = 0; plmis = 0
        for i, f in enumerate(ids):
            ft = []
            for j, m in enumerate(FOUR):
                for k, c in enumerate('UK'):
                    r = R.get((m, s, f, 'W', c))
                    if r is None: continue
                    if r['place'] != place[i]: plmis += 1
                    if r['e'] is not None and np.isfinite(r['e']): whole[i, 2*j+k] = r['e']
                    if r['e'] is not None and J.value(r) is None: lowcov += 1
                    if c == 'K' and r.get('fov_true') is not None: ft.append(round(float(r['fov_true']), 2))
            if not ft: raise SystemExit(f'STOP: photo {s} {f} has no true field of view')
            if len(set(ft)) > 1: fovmis += 1
            fov[i] = ft[0]
        assert plmis == 0, 'records place != loader place'
        cam = np.array([f.split('/')[-1] for f in ids]) if s == 'DDAD' else np.array(['NYU']*len(ids))
        cal = np.array([f'{c}|{v:.2f}' for c, v in zip(cam, fov)])
        out[s] = dict(place=place, cam=cam, cal=cal, cut=cut, whole=whole)
        info[s] = dict(photos=len(idx), lowcov_values=lowcov, fov_member_mismatch=fovmis)
    return out, info


def load_dry():
    rng = np.random.default_rng(1)
    out, info = {}, {}
    for s, (npl, per, ncam, ngr) in {'NYUv2': (157, 4, 1, 1), 'DDAD': (50, 20, 4, 4)}.items():
        place = np.repeat(np.arange(npl), per).astype(str); n = len(place)
        cam = np.array([f'C{i % ncam}' for i in range(n)])
        blk = np.repeat(np.arange(npl), per) * ngr // npl
        cal = np.array([f'{c}|{b}' for c, b in zip(cam, blk)])
        pt = rng.normal(0, .05, npl)[np.repeat(np.arange(npl), per)]
        cs = rng.normal(0, .03, npl)[np.repeat(np.arange(npl), per)]
        cut = np.column_stack([pt + (cs if 'K' != c else 0) + rng.normal(0, .04, n) + .1 for m in FOUR for c in 'UK'])
        out[s] = dict(place=place, cam=cam, cal=cal, cut=cut, whole=cut + rng.normal(0, .01, cut.shape))
        info[s] = dict(photos=n, lowcov_values=0, fov_member_mismatch=0)
    return out, info


def lines_of(E):
    """photo-level (n,4): Ua, Ka, Ub, Kb from the 8 member columns."""
    col = {(m, c): E[:, 2*j+k] for j, m in enumerate(FOUR) for k, c in enumerate('UK')}
    return np.column_stack([(col[(LINES[l][0], c)] + col[(LINES[l][1], c)])/2 for l in 'ab' for c in 'UK'])


def place_level(X, place, group):
    """photo-level group means removed (if group), place means (photos equal), centred over places (places equal)."""
    X = np.array(X, float, copy=True)
    if group is not None:
        for g in np.unique(group):
            k = group == g; X[k] -= X[k].mean(0)
    _, j = np.unique(place, return_inverse=True)
    S = np.zeros((j.max()+1, X.shape[1])); np.add.at(S, j, X)
    M = S/np.bincount(j)[:, None]
    return M - M.mean(0), j


# ---------------------------------------------------------------- statistics

def stats(ca, Ka, cb, Kb, W):
    """moments over places under redraw counts W (D,n), recentred per redraw."""
    n = ca.size
    mw = lambda f: W@f/n
    cov = lambda f, g: W@(f*g)/n - mw(f)*mw(g)
    Ncc = cov(ca, cb); Nx = cov(ca, Kb) + cov(Ka, cb); Nkk = cov(Ka, Kb); N = Ncc + Nx + Nkk
    Ua, Ub = ca + Ka, cb + Kb
    with np.errstate(divide='ignore', invalid='ignore'):
        Fid = (Ncc + Nx)/N; Fp = Ncc/N; cpc = 2*Ncc/(cov(Ua, Ua) + cov(Ub, Ub))
    clean = lambda v: np.where(np.isfinite(v), v, np.nan)
    return dict(N=N, Ncc=Ncc, Nx=Nx, Nkk=Nkk, F_id=clean(Fid), F_pure=clean(Fp), c_pc=clean(cpc), Ndirect=cov(Ua, Ub))


def redraws(rng, n, D): return rng.multinomial(n, np.full(n, 1/n), size=D).astype(float)


def q(v, p): return float(np.nanpercentile(v, p)) if np.isfinite(v).any() else float('nan')


def cell(M, rng, D=D_MAIN):
    ca, Ka, cb, Kb = M[:, 0]-M[:, 1], M[:, 1], M[:, 2]-M[:, 3], M[:, 3]
    pt = {k: float(v[0]) for k, v in stats(ca, Ka, cb, Kb, np.ones((1, len(ca)))).items()}
    st = stats(ca, Ka, cb, Kb, redraws(rng, len(ca), D))
    ci = {k: (q(st[k], 2.5), q(st[k], 97.5)) for k in ('N', 'Ncc', 'Nx', 'Nkk', 'F_id', 'F_pure', 'c_pc')}
    return pt, ci, (ca, Ka, cb, Kb)


# ---------------------------------------------------------------- controls

def control_negative(parts, rng):
    ca, Ka, cb, Kb = parts; n = len(ca); cover = []
    for _ in range(PLANTS):
        cbp = cb[rng.permutation(n)]
        v = stats(ca, Ka, cbp, Kb, redraws(rng, n, D_CTRL))['Ncc']
        cover.append(q(v, 2.5) <= 0 <= q(v, 97.5))
    share = float(np.mean(cover))
    return dict(cover_share=share, passed=share >= .90)


def control_power(parts, N, rng):
    ca, Ka, cb, Kb = parts; n = len(ca); one = np.ones((1, n)); above, rec = [], []
    for _ in range(PLANTS):
        cbp = cb[rng.permutation(n)]
        d = rng.normal(0, np.sqrt(.25*N), n); d -= d.mean()
        null = stats(ca, Ka, cbp, Kb, one)['Ncc'][0]
        plant = stats(ca + d, Ka, cbp + d, Kb, one)['Ncc'][0]
        v = stats(ca + d, Ka, cbp + d, Kb, redraws(rng, n, D_CTRL))['Ncc']
        above.append(q(v, 2.5) > 0); rec.append((plant - null)/np.mean(d*d))
    a, m = float(np.mean(above)), float(np.median(rec))
    return dict(lower_above0_share=a, median_recovered=m, passed=bool(a >= .80 and .8 <= m <= 1.2))


def control_truth(X, place, group, parts, S, rng):
    ca, Ka, cb, Kb = parts
    _, j = np.unique(place, return_inverse=True); n = j.max()+1; one = np.ones((1, n))
    base_pt = stats(ca, Ka, cb, Kb, one); ratio, pratio, alt = [], [], []
    for _ in range(PLANTS):
        t = rng.normal(0, S, n)
        Mp, _ = place_level(X + t[j][:, None], place, group)                 # into e_U and e_K of all four members, photo level
        pa, pK, pb, pKb = Mp[:, 0]-Mp[:, 1], Mp[:, 1], Mp[:, 2]-Mp[:, 3], Mp[:, 3]
        assert np.allclose(pa, ca, atol=1e-12) and np.allclose(pb, cb, atol=1e-12)
        teff, _ = place_level(t[j][:, None], place, group); teff = teff[:, 0]
        W = redraws(rng, n, D_CTRL)
        pl_ = stats(pa, pK, pb, pKb, W); base = stats(ca, Ka, cb, Kb, W)
        vt = W@(t*t)/n - (W@t/n)**2; vte = W@(teff*teff)/n - (W@teff/n)**2
        with np.errstate(divide='ignore', invalid='ignore'):
            pred = (base['Ncc'] + base['Nx'])/(base['N'] + vt); pred_e = (base['Ncc'] + base['Nx'])/(base['N'] + vte)
        hp = q(pl_['F_id'], 97.5)
        ratio.append(hp/q(np.where(np.isfinite(pred), pred, np.nan), 97.5))
        alt.append(hp/q(np.where(np.isfinite(pred_e), pred_e, np.nan), 97.5))
        ppt = stats(pa, pK, pb, pKb, one)['F_id'][0]
        pratio.append(ppt/((base_pt['Ncc'][0] + base_pt['Nx'][0])/(base_pt['N'][0] + np.var(t))))
    m = float(np.nanmedian(ratio))
    return dict(median_upper_ratio=m, median_point_ratio=float(np.nanmedian(pratio)), info_ratio_teff=float(np.nanmedian(alt)), passed=bool(.8 <= m <= 1.2))


# ---------------------------------------------------------------- rules

def verdict(C):
    """C[(set, feed)] = dict(N, Ncc_lo, Ncc_hi, F_id, F_id_hi, pow, truth, neg)."""
    ok = lambda c: c['N'] > 0 and c['pow'] and c['truth'] and c['neg']
    readable = {s: all(ok(C[(s, f)]) for f in FEEDS) for s in SETS}
    dd = [C[('DDAD', f)] for f in FEEDS]
    exempt = (not readable['DDAD']) and all(c['N'] > 0 and c['truth'] and c['neg'] for c in dd) and any(not c['pow'] for c in dd)
    reasons = []
    if not readable['NYUv2']: return 'NOT SHOWN', ['NYUv2 not readable'], readable, exempt
    if not readable['DDAD'] and not exempt:
        bad = [f"{f}: " + ','.join(k for k, v in (('N<=0', C[('DDAD', f)]['N'] <= 0), ('power', not C[('DDAD', f)]['pow']), ('truth-path', not C[('DDAD', f)]['truth']), ('negative', not C[('DDAD', f)]['neg'])) if v) for f in FEEDS]
        reasons.append('DDAD not readable and not exempt (PASS impossible): ' + '; '.join(bad))
    need = ['NYUv2'] + ([] if exempt else ['DDAD'])
    pcell = {(s, f): C[(s, f)]['Ncc_lo'] > 0 and C[(s, f)]['F_id'] >= .25 for s in need for f in FEEDS}
    is_pass = (readable['DDAD'] or exempt) and all(pcell.values())
    kcell = {(s, f): C[(s, f)]['F_id_hi'] < .10 or C[(s, f)]['Ncc_hi'] < .05*C[(s, f)]['N'] for s in SETS for f in FEEDS}
    is_kill = all(readable.values()) and all(kcell.values())
    if is_pass and is_kill: return 'CONFLICT', ['PASS and KILL both hold'], readable, exempt
    if is_pass: return "PASS at Table 4's places, PU1 units pending", [], readable, exempt
    if is_kill: return 'KILL', [], readable, exempt
    reasons += [f'PASS fails in {k}' for k, v in pcell.items() if not v]
    reasons += [f'KILL fails in {k}' for k, v in kcell.items() if not v] if all(readable.values()) else ['KILL impossible: both sets must be readable']
    return 'NOT SHOWN', reasons, readable, exempt


def test_rules():
    base = dict(N=1., Ncc_lo=.1, Ncc_hi=.5, F_id=.4, F_id_hi=.6, pow=True, truth=True, neg=True)
    mk = lambda kw={}: {(s, f): dict(base, **kw.get((s, f), {})) for s in SETS for f in FEEDS}
    w = lambda C: verdict(C)[0]
    assert w(mk()).startswith('PASS')
    assert w(mk({('DDAD', 'cut'): dict(pow=False, Ncc_lo=-1, F_id=0.)})).startswith('PASS')          # exempt: power alone fails
    assert w(mk({('DDAD', 'cut'): dict(neg=False)})) == 'NOT SHOWN'                                  # other DDAD failure
    assert w(mk({('DDAD', 'whole'): dict(pow=False, truth=False)})) == 'NOT SHOWN'
    assert w(mk({('DDAD', 'cut'): dict(pow=False, N=-1.)})) == 'NOT SHOWN'
    assert verdict(mk({('NYUv2', 'whole'): dict(pow=False)}))[1] == ['NYUv2 not readable']
    assert w(mk({('NYUv2', 'cut'): dict(F_id=.2)})) == 'NOT SHOWN'
    kill = dict(Ncc_lo=-.1, Ncc_hi=.01, F_id=.02, F_id_hi=.3)
    assert w(mk({k: kill for k in [(s, f) for s in SETS for f in FEEDS]})) == 'KILL'
    assert w(mk({k: dict(kill, Ncc_hi=.2, F_id_hi=.05) for k in [(s, f) for s in SETS for f in FEEDS]})) == 'KILL'
    km = {k: kill for k in [(s, f) for s in SETS for f in FEEDS]}; km[('DDAD', 'cut')] = dict(kill, pow=False)
    assert w(mk(km)) == 'NOT SHOWN'                                                                    # exempt DDAD cannot give KILL
    return True


def test_identity():
    rng = np.random.default_rng(7); n = 300; place = np.repeat(np.arange(60), 5).astype(str); grp = np.repeat(np.arange(6), 50).astype(str)
    E = rng.normal(0, .1, (n, 8)); t = rng.normal(0, .05, n)
    M0, _ = place_level(lines_of(E), place, grp); M1, _ = place_level(lines_of(E + t[:, None]), place, grp)
    one = np.ones((1, 60)); s0 = stats(M0[:, 0]-M0[:, 1], M0[:, 1], M0[:, 2]-M0[:, 3], M0[:, 3], one); s1 = stats(M1[:, 0]-M1[:, 1], M1[:, 1], M1[:, 2]-M1[:, 3], M1[:, 3], one)
    a = abs(s0['Ncc'][0] - s1['Ncc'][0]) < 1e-12
    b = abs(s0['N'][0] - np.mean(M0[:, 0]*M0[:, 2])) < 1e-12 and abs(s1['Ndirect'][0] - s1['N'][0]) < 1e-12
    W = redraws(rng, 60, 50); s2 = stats(M0[:, 0]-M0[:, 1], M0[:, 1], M0[:, 2]-M0[:, 3], M0[:, 3], W)
    c = np.allclose(s2['Ndirect'], s2['N'], atol=1e-14)
    return a and b and c


# ---------------------------------------------------------------- main

def f3(x): return f'{x:+.4f}'


def main(argc: int, *argv: str) -> int:
    dry = '--dry' in argv
    print('LS2 blind recount' + (' -- DRY RUN ON MADE-UP ERRORS' if dry else ''), f'seed {SEED}, redraws {D_MAIN} (cells) / {D_CTRL} (controls), plants {PLANTS}')
    print('unit test (Ncc unchanged by a truth error on e_U and e_K alike; N = Ncc+Nx+Nkk):', 'PASS' if test_identity() else 'FAIL')
    print('unit test of the verdict rules:', 'PASS' if test_rules() else 'FAIL')
    data, info = load_dry() if dry else load_real()
    C, prim = {}, {}
    for si, s in enumerate(SETS):
        d = data[s]
        g = np.unique(d['cal'], return_counts=True)
        print(f'\n== {s}: {info[s]}; places {len(np.unique(d["place"]))}; calibration groups {len(g[0])}, photos per group {g[1].min()}..{g[1].max()}; camera ids {len(np.unique(d["cam"]))}')
        if s == 'DDAD':
            for lab, cnt in zip(*g): print(f'   group {lab}: {cnt} photos, {len(np.unique(d["place"][d["cal"] == lab]))} places')
        for fi, f in enumerate(FEEDS):
            E = d[f]; keep = np.isfinite(E).all(1)
            print(f'-- {s} {f}: photos {keep.sum()}, dropped {(~keep).sum()}')
            X = lines_of(E[keep]); place = d['place'][keep]
            cents = [('set', None), ('calibration group [primary]', d['cal'][keep])] + ([('camera id', d['cam'][keep])] if s == 'DDAD' else [])
            for ci, (cn, grp) in enumerate(cents):
                M, _ = place_level(X, place, grp)
                pt, iv, parts = cell(M, np.random.default_rng([SEED, si, fi, ci, 0]))
                print(f'   [{cn}] places {len(M)}  identity |N-direct| = {abs(pt["N"]-pt["Ndirect"]):.1e}')
                for k in ('N', 'Ncc', 'Nx', 'Nkk', 'F_id', 'F_pure', 'c_pc'):
                    print(f'      {k:7s} {f3(pt[k])}  95% [{f3(iv[k][0])}, {f3(iv[k][1])}]')
                if grp is not None and cn.endswith('[primary]'): prim[(s, f)] = (pt, iv, parts, X, place, grp)
    print('\n== controls on the primary cells (calibration-group centring)')
    for si, s in enumerate(SETS):
        for fi, f in enumerate(FEEDS):
            pt, iv, parts, X, place, grp = prim[(s, f)]
            rng = np.random.default_rng([SEED, si, fi, 9])
            if pt['N'] > 0:
                pw = control_power(parts, pt['N'], rng)
            else:
                pw = dict(passed=False, note='N <= 0: no plant size')
            tr = control_truth(X, place, grp, parts, S_TRUTH[s], rng); ng = control_negative(parts, rng)
            print(f'   {s} {f}: power {pw}\n      truth-path {tr}\n      negative {ng}')
            C[(s, f)] = dict(N=pt['N'], Ncc_lo=iv['Ncc'][0], Ncc_hi=iv['Ncc'][1], F_id=pt['F_id'], F_id_hi=iv['F_id'][1], pow=pw['passed'], truth=tr['passed'], neg=ng['passed'])
    print('\n== marks (primary cells)')
    for k, c in C.items():
        print(f'   {k}: N {f3(c["N"])}  Ncc_lo>0 {c["Ncc_lo"] > 0}  F_id>=.25 {c["F_id"] >= .25}  F_id_hi<.10 {c["F_id_hi"] < .10}  Ncc_hi<.05N {c["Ncc_hi"] < .05*c["N"]}  controls pow/truth/neg {c["pow"]}/{c["truth"]}/{c["neg"]}')
    word, why, readable, exempt = verdict(C)
    print(f'   readable {readable}; DDAD exempt {exempt}')
    print(f'\nVERDICT: {word}')
    for r in why: print('   -', r)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
