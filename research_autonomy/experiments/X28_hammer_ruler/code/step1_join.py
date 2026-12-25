"""X28 step 1, part on the Mac: joins z_med (from step1_zmed.py on iLab) to X22's whole-photo errors and reads the marks of RULES.md section 2.
Rules: experiments/X28_hammer_ruler/RULES.md, sections 2.1-2.7. CPU, no depth model, no download. [E] everywhere.
usage: python -I step1_join.py <records.jsonl.gz (copy)> <step1_zmed.jsonl> <repo root> <out.txt>
Order: every input hash is checked first; then the parts that use z_med alone (C3(a), D6, the pairing check, the cross-set gate) are printed; only then are the
records read. Every line is printed and appended to <out.txt> at once (flushed), so a late stop keeps what came before."""
import csv
import gzip
import hashlib
import itertools
import json
import os
import subprocess
import sys

import numpy as np

MODELS = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2')
REC_SHA = 'ea51f211e1df9ee66736a1b2a53c665c96d680c0e442d9f4a79bbc7cefa2277d'
SEED_BOOT, SEED_C1, SEED_C2, SEED_X, SEED_D5, SEED_D8, SEED_N2 = 20261225, 28001, 28002, 28003, 28004, 28005, 28006
NB, NPLANT, LN11 = 10_000, 200, float(np.log(1.1))
BIN = (0.7, 1.2)
DIMED = ('research_autonomy/results/dimed_errors/errors_44runs.npz', '3a4c1fb53e95c1760082815d90206cfbd97475d31f8aa2656ad7504e863ce04e')
HAD_CAMERA = ('metric3d_v2', 'metricanything_depthmap')         # published true-camera runs without the '_withK' suffix (code/x4_constant.py l.20; A2 audit L05)
PMCN = [('research_pmcn/continuation/runs/H62-ee73379c4a13da7e/per_frame.csv', '67925d6b9bd5a3d077772757904e9291c1e36a9ff19e423126d84115d6ce5773', 'TLESS', 'known_focal', 'baseline'),
        ('research_pmcn/continuation/runs/H62-ee73379c4a13da7e/per_frame.csv', '67925d6b9bd5a3d077772757904e9291c1e36a9ff19e423126d84115d6ce5773', 'TransCG', 'known_focal', 'baseline'),
        ('research_pmcn/continuation/runs/H61-02ef0a036cae0029/per_frame.csv', '0768420fc3aeb82de110cf0becaf734ebb4837ebf5cfa29383aaebba268d10bd', 'TransCG_full_true_label', 'known_K', 'baseline')]
OUT = []


def say(line=''):
    print(line, flush=True)
    if OUT:
        with open(OUT[0], 'a') as f: f.write(line+'\n')


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def path_of(root, p): return p if p.startswith('/') else f'{root}/{p}'


def f3(v): return f'{v:+.3f}'


# ---------- the statistics of RULES 2.2 (E: models x photos; g: scene index 0..J-1; x: ln z_med) ----------
def parts(E, x, g, J):
    n = np.bincount(g, minlength=J).astype(float); m = np.stack([np.bincount(g, e, J) for e in E])/n          # scene means, models x J
    xb = np.bincount(g, x, J)/n; dx = x-xb[g]; de = E-m[:, g]
    W = np.stack([np.bincount(g, d*d, J) for d in de])/n                                                     # within variance per scene
    Sxy = np.stack([np.bincount(g, d*dx, J) for d in de])/n; Sxx = np.bincount(g, dx*dx, J)/n
    return dict(n=n, m=m, xb=xb, W=W, Sxy=Sxy, Sxx=Sxx)


def BW(P):
    gm = P['m'].mean(1, keepdims=True); return ((P['m']-gm)**2).mean(1), P['W'].mean(1)


def share(P): B, W = BW(P); return B/(B+W)


def corr_med(m):
    r = [np.corrcoef(m[a], m[b])[0, 1] for a, b in itertools.combinations(range(len(m)), 2)]; return float(np.median(r)), r


def counts(rng, D, J):
    """D bootstrap draws of J scenes with replacement, as multiplicities (D x J)."""
    d = rng.integers(0, J, (D, J)); return np.stack([(d == j).sum(1) for j in range(J)], 1).astype(float)


def exact_counts(J):
    idx = np.array(np.unravel_index(np.arange(J**J), (J,)*J)).T; return np.stack([(idx == j).sum(1) for j in range(J)], 1).astype(float)


def slopes(Sxy, Sxx, C): return (Sxy @ C.T)/(Sxx @ C.T)                                                     # models x draws


def ci(b): return np.percentile(b, [2.5, 97.5], axis=-1)


def read_marks(E, x, g, J, C):
    """S, r, b with its interval from the draws C; PER-SCENE, DISTANCE (RULES 2.3) and the SLOPE description (2.5)."""
    P = parts(E, x, g, J); Sm = share(P); S = float(np.median(Sm)); r, rs = corr_med(P['m']); b = P['Sxy'].sum(1)/P['Sxx'].sum(); lo, hi = ci(slopes(P['Sxy'], P['Sxx'], C))
    pos, neg = int((lo > 0).sum()), int((hi < 0).sum()); slope = max(pos, neg) >= 4
    return dict(P=P, Sm=Sm, S=S, r=r, rs=rs, b=b, lo=lo, hi=hi, pos=pos, neg=neg, slope=slope, per=S >= .7 and r >= .9, dist=slope and S <= .4)


def mark(per, dist, c1, c2d, n2d):
    """RULES 2.3 (lead's OK needed, see section 8): a positive reading stands on its own criteria (DISTANCE also needs its null N2 to hold);
    OPEN, a reading that neither holds, needs both powers (C1 and C2-DISTANCE)."""
    if per: return 'PER-SCENE'
    if dist and n2d: return 'DISTANCE'
    if dist: return 'no mark (DISTANCE criteria met, but its null N2 read DISTANCE too often)'
    if c1 and c2d: return 'OPEN'
    return 'no mark, description only (OPEN needs both powers; failed: ' + ', '.join(c for c, ok in (('C1', c1), ('C2-DISTANCE', c2d)) if not ok) + ')'


def mark_literal(per, dist, c1, c2d):
    """The brief's literal rule, printed beside it: any failed positive control gives no mark."""
    if c1 and c2d: return 'PER-SCENE' if per else 'DISTANCE' if dist else 'OPEN'
    return 'no mark, description only'


def c1_background(E, g, J):
    P = parts(E, np.zeros(E.shape[1]), g, J); cj = P['m'].mean(0); return E-(cj-cj.mean())[g]


def split4(E, x, g, J, rec):
    """Per scene: e = scene mean + b_m (x - mean x_j) + D + V + U (v2 check P2). D = the scene's own structured slope, between recordings (bb_j, on recording means)
    and within recordings (bw_j), minus the common b_m (x - mean x_j); V = recording means net of the between line; U = within-recording residuals net of the within line.
    rec: recording index of every photo. Returns (scene-mean term, D, V, U), each models x photos."""
    P = parts(E, x, g, J); b = P['Sxy'].sum(1)/P['Sxx'].sum(); M0 = P['m'][:, g]; nr = np.bincount(rec).astype(float)
    xr = np.bincount(rec, x)/nr; er = np.stack([np.bincount(rec, e)/nr for e in E]); D = np.zeros_like(E); V = np.zeros_like(E); U = np.zeros_like(E)
    for j in range(J):
        ks = np.unique(rec[g == j]); idx = g == j; dxk = xr[ks]-P['xb'][j]; SB = (nr[ks]*dxk**2).sum(); dxi = x[idx]-xr[rec[idx]]; SW = (dxi**2).sum()
        for m in range(len(E)):
            dek = er[m, ks]-P['m'][m, j]; bb = (nr[ks]*dxk*dek).sum()/SB if SB > 1e-12 else 0.; dei = E[m, idx]-er[m, rec[idx]]; bw = (dxi*dei).sum()/SW if SW > 1e-12 else 0.
            D[m, idx] = bb*(xr[rec[idx]]-P['xb'][j])+bw*dxi-b[m]*(x[idx]-P['xb'][j]); V[m, idx] = (er[m, rec[idx]]-P['m'][m, j])-bb*(xr[rec[idx]]-P['xb'][j]); U[m, idx] = dei-bw*dxi
    return M0, D, V, U


def c2_background(E, x, g, J, rec):
    """C2's background, before the shift of U: real scene means, each scene's own structured slope deviation D, recording offsets V; the common slope removed."""
    M0, D, V, U = split4(E, x, g, J, rec); return M0+D+V, U


def n2_background(E, x, g, J, rec):
    """N2's parts: real scene means and V fixed; D gets a random sign per scene (the same for all models); U is shifted."""
    M0, D, V, U = split4(E, x, g, J, rec); return M0+V, D, U


def shift_within(R, groups, rng):
    """One random circular shift per path (photos in frame order); a with-objects recording and its naked twin share the shift (same frame list); the same for every model."""
    out = R.copy()
    for members in groups:
        k = int(rng.integers(0, len(members[0])))
        for idx in members: out[:, idx] = R[:, np.roll(idx, -k)]
    return out


def controls(E, x, g, J, groups, C, rec):
    rng = np.random.default_rng(SEED_C1); pairs = [rng.choice(J, 2, replace=False) for _ in range(NPLANT)]; bg = c1_background(E, g, J); c1n = c1l = 0
    base = read_marks(bg, x, g, J, C)
    for p in pairs:
        add = np.isin(g, p)*.3; c1n += read_marks(bg+add, x, g, J, C)['per']; c1l += read_marks(E+add, x, g, J, C)['per']
    rng = np.random.default_rng(SEED_C2); fixed, U = c2_background(E, x, g, J, rec); c2d = c2s = 0; bs = []; Ss = []; b0 = []
    for _ in range(NPLANT):
        bgk = fixed+shift_within(U, groups, rng); b0.append(parts(bgk, x, g, J)['Sxy'].sum(1)/parts(bgk, x, g, J)['Sxx'].sum())
        q = read_marks(bgk-.15*x, x, g, J, C); c2d += q['dist']; c2s += q['slope']; bs.append(q['b']); Ss.append(q['S'])
    rng = np.random.default_rng(SEED_N2); fixed2, D, U2 = n2_background(E, x, g, J, rec); n2d = n2s = 0; nb = []
    for _ in range(NPLANT):
        sgn = rng.choice([-1., 1.], J)[g]; q = read_marks(fixed2+sgn*D+shift_within(U2, groups, rng), x, g, J, C); n2d += q['dist']; n2s += q['slope']; nb.append(q['b'])
    return dict(c1=c1n >= .8*NPLANT, c1n=c1n, c1_base=base, c1_literal=c1l, c2d=c2d >= .8*NPLANT, c2dn=c2d, c2s=c2s >= .8*NPLANT, c2sn=c2s,
                c2_b=np.median(bs, 0), c2_S=float(np.median(Ss)), c2_b0=np.mean(b0, 0), n2d=n2d <= 10, n2dn=n2d, n2s=n2s <= 10, n2sn=n2s, n2_b=np.mean(nb, 0))


def c3(E, x, g, J, C):
    a, b = read_marks(E, x, g, J, C), read_marks(E-LN11, x+LN11, g, J, C)
    ok = (np.abs(b['P']['m']-a['P']['m']+LN11).max() < 1e-9 and np.abs(b['Sm']-a['Sm']).max() < 1e-9 and np.abs(b['b']-a['b']).max() < 1e-9 and abs(b['r']-a['r']) < 1e-9
          and (a['per'], a['dist'], a['slope']) == (b['per'], b['dist'], b['slope']))
    return ok, float(np.abs(b['P']['m']-a['P']['m']+LN11).max())


# ---------- inputs ----------
def naked(i):
    """The empty-table photo of the same robot pose: sceneX_trajY_Z/NNNNNN -> sceneX_trajY_naked_Z/NNNNNN."""
    r, f = i.split('/'); a, b = r.rsplit('_', 1); return f'{a}_naked_{b}/{f}'


def structure(Z):
    """HAMMER photos in id order, scene index, ln z_med, recordings (frame order) and paths (a recording with its naked twin)."""
    ids = sorted(i for s, i in Z if s == 'HAMMER'); assert len(ids) == 775
    scenes = sorted({Z['HAMMER', i]['place'] for i in ids}, key=lambda s: int(s[5:])); g = np.array([scenes.index(Z['HAMMER', i]['place']) for i in ids])
    x = np.log([Z['HAMMER', i]['z_med'] for i in ids]); rec = [i.split('/')[0] for i in ids]
    recs = {r: np.array(sorted([k for k in range(len(ids)) if rec[k] == r], key=lambda k: int(ids[k].split('/')[1]))) for r in sorted(set(rec))}
    paths = {}
    for r in sorted(recs): paths.setdefault(r.replace('_naked', ''), []).append(recs[r])
    for v in paths.values(): assert len({len(a) for a in v}) == 1, 'twins of unequal length'
    rn = sorted(recs); rec = np.zeros(len(ids), int)
    for k, r in enumerate(rn): rec[recs[r]] = k
    return ids, scenes, g, x, recs, list(paths.values()), rec


def hammer_e(rows, ids, cam):
    sel = [r for r in rows if r['set'] == 'HAMMER' and r['frame'] == 'W' and r['cam'] == cam and r['model'] in MODELS]
    assert len(sel) == 5*775, (cam, len(sel)); R = {(r['model'], r['id']): r['e'] for r in sel}; assert len(R) == 5*775, 'a duplicate row'
    E = np.array([[R[m, i] for i in ids] for m in MODELS], float); assert np.isfinite(E).all(), 'an error is missing (RULES 2.1: program or input error, recorded)'
    return E


def describe_marks(q, lab, Cx, loso):
    say(f'  S (median of the five between-scene shares) {q["S"]:.3f}; per model ' + ', '.join(f'{m} {s:.3f}' for m, s in zip(MODELS, q['Sm'])))
    B, W = BW(q['P']); say('  per model B_m (between) and W_m (within): ' + ', '.join(f'{m} {b:.4f}/{w:.4f}' for m, b, w in zip(MODELS, B, W)))
    say(f'  r (median pairwise correlation of the 7 scene means) {q["r"]:.3f}; pairs ' + ', '.join(f'{v:.2f}' for v in q['rs']))
    say(f'  within-scene slope b, {lab}: point [10,000-draw interval, the one that counts]; exact 7^7; leave-one-scene-out range')
    bx = ci(slopes(q['P']['Sxy'], q['P']['Sxx'], Cx))
    for k, mdl in enumerate(MODELS):
        lo6, hi6 = min(v[k] for v in loso), max(v[k] for v in loso)
        say(f'    {mdl}: {f3(q["b"][k])} [{f3(q["lo"][k])}, {f3(q["hi"][k])}]; exact [{f3(bx[0][k])}, {f3(bx[1][k])}]; LOSO {f3(lo6)} to {f3(hi6)}')
    say(f'  slope intervals above 0: {q["pos"]}, below 0: {q["neg"]} of 5 (SLOPE reading: {q["slope"]})')


def loso(E, x, g, J):
    C6 = counts(np.random.default_rng(SEED_BOOT), NB, J-1); out = []
    for j in range(J):
        k = g != j; g6 = np.searchsorted(np.delete(np.arange(J), j), g[k]); out.append(read_marks(E[:, k], x[k], g6, J-1, C6))
    return out


def per_scene_slopes(E, x, g, J, mask=None):
    """b_mj: each scene's own least-squares slope of e on ln z_med (optionally on a subset of photos)."""
    k = np.ones(len(x), bool) if mask is None else mask; out = np.full((len(E), J), np.nan)
    for j in range(J):
        s = k & (g == j)
        if s.sum() >= 5 and np.ptp(x[s]) > 0: out[:, j] = [np.polyfit(x[s], e[s], 1)[0] for e in E]
    return out


def main(argc: int, *argv: str) -> int:
    recp, zp, root, outp = argv[1:5]; OUT[:] = [outp]; open(outp, 'w').close()
    head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    say(f'X28 step 1 (RULES.md section 2); git HEAD {head}; [E], frame W (whole photo), raw, places = HAMMER scenes counted equally')
    # --- every input hash first ---
    for f in (os.path.abspath(__file__), recp, zp): say(f'sha256 {sha(f)} {f}')
    assert sha(recp) == REC_SHA, 'records are not the committed X22 file'
    for f, h, *_ in PMCN: assert sha(path_of(root, f)) == h, ('changed file', f)
    if DIMED: assert sha(path_of(root, DIMED[0])) == DIMED[1], 'another DIMED file'
    say('input hashes of the PMCN files and the DIMED file: as fixed in RULES')

    # --- z_med alone: C3(a), D6, pairing check, gate (no record read yet) ---
    Z = {(r['set'], r['id']): r for r in map(json.loads, open(zp))}
    for s, nn in (('HAMMER', 775), ('NYUv2', 654), ('iBims-1', 100)): assert sum(k[0] == s for k in Z) == nn, (s, 'z_med count')
    bad = [k for k, r in Z.items() if abs(np.log(r['z_med_x110']/r['z_med'])-LN11) >= 1e-6]
    say(f'C3(a) truth x1.10 moves ln z_med by .0953 (1e-6): {len(Z)-len(bad)} of {len(Z)} photos' + (' FAILS' if bad else ' holds'))
    ids, scenes, g, x, recs, groups, rec = structure(Z); J = len(scenes); assert J == 7
    say('D6 depth.png metadata of HAMMER, per scene: distinct near and far values (min, median, max); unit values with counts')
    units = {}
    for j, s in enumerate(scenes):
        H = [Z['HAMMER', i] for i, gg in zip(ids, g) if gg == j]; nr = np.array([float(r['near']) for r in H]); fr = np.array([float(r['far']) for r in H])
        u = {}; [u.__setitem__(str(r['unit']), u.get(str(r['unit']), 0)+1) for r in H]; units[s] = set(u)
        say(f'  {s}: near {len(set(nr))} distinct ({nr.min():.4g}, {np.median(nr):.4g}, {nr.max():.4g}); far {len(set(fr))} distinct ({fr.min():.4g}, {np.median(fr):.4g}, {fr.max():.4g}); unit ' + ', '.join(f'{k}: {v}' for k, v in sorted(u.items())))
    odd = [s for s in scenes if units[s] != max(units.values(), key=lambda v: sum(units[t] == v for t in scenes))]
    say('  scenes whose unit values differ from the most common set: ' + (', '.join(odd) if odd else 'none'))
    pos = {i: k for k, i in enumerate(ids)}; pr = [(pos[i], pos[naked(i)]) for i in ids if 'naked' not in i and naked(i) in pos]
    dz = np.array([x[a]-x[b] for a, b in pr])
    say(f'pairing check (with objects vs naked, same name): {len(pr)} pairs; ln z_med(with) - ln z_med(naked): median {np.median(dz):+.4f}, 5th {np.percentile(dz, 5):+.4f}, 95th {np.percentile(dz, 95):+.4f}, largest |.| {np.abs(dz).max():.4f}')
    inbin = {s: [r for k, r in Z.items() if k[0] == s and BIN[0] <= r['z_med'] <= BIN[1]] for s in ('NYUv2', 'iBims-1', 'HAMMER')}
    for s, v in inbin.items(): say(f'gate, z_med in [{BIN[0]}, {BIN[1]}] m: {s} {len(v)} photos from {len({r["place"] for r in v})} places')
    other = inbin['NYUv2']+inbin['iBims-1']; nph, npl = len(other), len({(r['set'], r['place']) for r in other}); gate = nph >= 30 and npl >= 8
    say(f'gate: NYUv2 + iBims-1 {nph} photos from {npl} places: ' + ('open' if gate else 'cannot be read'))

    # --- records: structure checks without e, then HAMMER K ---
    rows = [json.loads(l) for l in gzip.open(recp, 'rt')]
    W3 = [r for r in rows if r['frame'] == 'W' and r['set'] in ('HAMMER', 'NYUv2', 'iBims-1') and r['model'] in MODELS and r['cam'] in 'KU']
    okn = sum(Z[r['set'], r['id']]['n_valid'] == r['n_truth'] and Z[r['set'], r['id']]['place'] == r['place'] for r in W3)
    say(f'z_med on X22\'s truth: n_valid = X22 n_truth and the same place in {okn} of {len(W3)} frame-W rows (3 sets, 5 models, K and U)' + (' holds' if okn == len(W3) else ' FAILS: z_med not on X22\'s truth, stop'))
    assert okn == len(W3) and len(W3) == 2*5*(775+654+100)
    assert all(r['e'] is not None and np.isfinite(r['e']) for r in W3), 'an error is missing (RULES 2.1: program or input error, recorded)'
    say(f'every e of the {len(W3)} rows is finite: holds')
    E = hammer_e(rows, ids, 'K'); Eu = hammer_e(rows, ids, 'U')
    C = counts(np.random.default_rng(SEED_BOOT), NB, J); Cx = exact_counts(J)
    q = read_marks(E, x, g, J, C); P = q['P']; L7 = loso(E, x, g, J)
    say('\nHAMMER, true camera (K), whole photos, 775 photos, 7 scenes [E]')
    describe_marks(q, 'K', Cx, [v['b'] for v in L7])
    cj = np.median(P['m'], 0); order = np.argsort(-cj); carry = [scenes[j] for j in order[:2]]; gap = cj[order[1]]-cj[order[2]]
    say('  c_j (median over models of the scene mean e): ' + ', '.join(f'{scenes[j]} {f3(cj[j])}' for j in order) + f'; gap 2nd-3rd {gap:.3f}')
    say(f'  OFFSET-CARRYING SCENES: {carry[0]} and {carry[1]}; usable for step 2\'s per-scene branch (PER-SCENE criteria met or gap >= .1): {bool(q["per"] or gap >= .1)}')
    cs = [scenes.index(c) for c in carry]
    say('  set mean = 2/7 x carrying + 5/7 x others: ' + ', '.join(f'{m} {f3(P["m"][k].mean())} = {f3(2/7*P["m"][k, cs].mean())} + {f3(5/7*np.delete(P["m"][k], cs).mean())}' for k, m in enumerate(MODELS)))
    K = controls(E, x, g, J, groups, C, rec); ok3b, d3 = c3(E, x, g, J, C); ok3 = ok3b and not bad                # C3(a) or C3(b) failing withholds the mark
    say(f'C1 power for PER-SCENE (+.3 on 2 random scenes, shared offset removed): {K["c1n"]} of {NPLANT} read PER-SCENE: ' + ('passes' if K['c1'] else 'FAILS') + f'; threshold on the data: it reads only if W_m is at most about .43 x (.0184 + background B); background alone S {K["c1_base"]["S"]:.3f}, r {K["c1_base"]["r"]:.3f} (cannot read PER-SCENE in practice)')
    say(f'   brief\'s literal plant on the real data (description): {K["c1_literal"]} of {NPLANT} read PER-SCENE')
    say(f'C2 power (+.15 x (ln 1 m - ln z) on real scene means plus shifted residuals): DISTANCE {K["c2dn"]} of {NPLANT} ' + ('passes' if K['c2d'] else 'FAILS') + f'; SLOPE {K["c2sn"]} of {NPLANT} ' + ('passes' if K['c2s'] else 'FAILS') + '; median recovered b ' + ', '.join(f3(v) for v in K['c2_b']) + f'; median S {K["c2_S"]:.3f}')
    say(f'   C2 background without the plant: mean common slope over the shifts ' + ', '.join(f3(v) for v in K['c2_b0']))
    say(f'N2 null (common slope removed, each scene\'s own structured slope kept with a random sign per scene, recording offsets kept, within-recording residuals shifted): DISTANCE {K["n2dn"]} of {NPLANT}, SLOPE {K["n2sn"]} of {NPLANT} (a reading is void if its null exceeds 10); mean slope of the nulls ' + ', '.join(f3(v) for v in K['n2_b']))
    say(f'C3(b) e - ln 1.1 and x + ln 1.1: scene means move by -.0953 (largest error {d3:.1e}), S, b, r and readings unchanged: ' + ('holds' if ok3b else 'FAILS: program error'))
    side = 1 if q['pos'] >= q['neg'] else -1; cnt = [k for k in range(5) if (q['lo'][k] > 0 if side > 0 else q['hi'][k] < 0)]
    frag = [MODELS[k] for k in cnt if any(not (v['lo'][k] > 0 if side > 0 else v['hi'][k] < 0) for v in L7)]          # a counted slope whose interval loses its side without one scene
    lm = [mark(v['per'], v['dist'], K['c1'], K['c2d'], K['n2d']) for v in L7]; lm = [mark(v['per'], v['dist'], K['c1'], K['c2d'], K['n2d']) for v in L7]
    say(f'  criteria on the data: PER-SCENE {q["per"]} (S >= .7: {q["S"] >= .7}, r >= .9: {q["r"] >= .9}); DISTANCE {q["dist"]} (slopes one side {max(q["pos"], q["neg"])} of 5, S <= .4: {q["S"] <= .4})')
    m1 = mark(q['per'], q['dist'], K['c1'], K['c2d'], K['n2d'])
    say(f'STEP 1 MARK: {m1}' + (f'; fragile (a counted slope interval loses its side without one scene): {", ".join(frag)}' if frag else '') + f'; leave-one-scene-out marks equal to it: {sum(v == m1 for v in lm)} of 7' if ok3 else 'STEP 1 MARK: not given, C3 failed (program error)')
    say(f'  by the brief\'s literal rule (any failed positive control gives no mark): {mark_literal(q["per"], q["dist"], K["c1"], K["c2d"]) if ok3 else "withheld (C3 failed)"}')
    s_ok = q['slope'] and K['n2s']                                                                   # as C6: a positive reading needs its null, not its power
    say(f'SLOPE description (no mark): criteria met {q["slope"]}' + ('' if not q['slope'] or K['n2s'] else '; void: its null N2 read SLOPE more than 10 times') + f'; C2-SLOPE power {"passes" if K["c2s"] else "fails"}' + ('' if q['slope'] or K['c2s'] else ' (so "not met" is not powered)') + f'; SLOPE reads: {s_ok}')

    # --- descriptions ---
    qu = read_marks(Eu, x, g, J, C)
    for cam, Q in (('K', q), ('U', qu)):
        say(f'\nD1 {cam} per scene: photos; z_med median [5th, 95th] m; scene means of the five models (' + ', '.join(MODELS) + '); c_j')
        for j, s in enumerate(scenes):
            z = np.exp(x[g == j]); say(f'  {s}: {int(P["n"][j])}; {np.median(z):.3f} [{np.percentile(z, 5):.3f}, {np.percentile(z, 95):.3f}]; ' + ', '.join(f3(v) for v in Q['P']['m'][:, j]) + f'; {f3(np.median(Q["P"]["m"][:, j]))}')
    say('\nD2 HAMMER, camera unknown (U), whole photos [E], description only')
    describe_marks(qu, 'U', Cx, [v['b'] for v in loso(Eu, x, g, J)])
    a = P['m']-q['b'][:, None]*P['xb'][None]; res = E-P['m'][:, g]-q['b'][:, None]*(x-P['xb'][g])
    Wr = np.stack([np.bincount(g, d*d, J)/P['n'] for d in res]).mean(1); Va = ((a-a.mean(1, keepdims=True))**2).mean(1); sn = Va/(Va+Wr)
    say(f'D3 scene offsets net of distance (a_j = mean e - b x mean ln z): share median {np.median(sn):.3f}; per model ' + ', '.join(f'{v:.3f}' for v in sn))
    bb = [np.polyfit(P['xb'], P['m'][k], 1)[0] for k in range(5)]
    say('D4 between-scene slope of the 7 scene means on the 7 mean ln z, per model: ' + ', '.join(f'{m} {f3(v)}' for m, v in zip(MODELS, bb)) + f'; places-equal sd of mean ln z {P["xb"].std():.3f}')
    nk = np.array(['naked' in i for i in ids])
    for cam, Ec in (('K', E), ('U', Eu)):
        d = np.array([Ec[:, a1]-Ec[:, b1] for a1, b1 in pr]).T; gs = g[[a1 for a1, _ in pr]]; sc = sorted(set(gs)); dm = np.array([[d[k][gs == j].mean() for j in sc] for k in range(5)])
        Cd = counts(np.random.default_rng(SEED_D5), NB, len(sc)); lo, hi = ci((dm @ Cd.T)/len(sc))
        say(f'D5 {cam}: with objects minus naked, same robot pose, {len(pr)} pairs in {len(sc)} scenes, places equal (10,000 draws of the {len(sc)} scenes, seed {SEED_D5}): ' + ', '.join(f'{m} {f3(dm[k].mean())} [{f3(lo[k])}, {f3(hi[k])}]' for k, m in enumerate(MODELS)))
        for lab, msk in (('naked photos only', nk), ('with-objects photos only', ~nk)):
            say(f'   {cam} scene means, {lab}, median over models: ' + ', '.join(f'{scenes[j]} {f3(np.median([Ec[k][msk & (g == j)].mean() for k in range(5)]))}' for j in range(J) if (msk & (g == j)).any()))
    say('   ln z_med(with) - ln z_med(naked) per scene, median: ' + ', '.join(f'{scenes[j]} {np.median(dz[np.array([g[a1] for a1, _ in pr]) == j]):+.3f}' for j in sorted(set(g[[a1 for a1, _ in pr]]))))
    say('D7 leave one scene out (6-scene draws, seed 20261225, shared by the seven cases):')
    for j, s in enumerate(scenes):
        v = L7[j]; say(f'  without {s}: S {v["S"]:.3f}, r {v["r"]:.3f}, b ' + ', '.join(f3(t) for t in v['b']) + f'; slopes one side {max(v["pos"], v["neg"])} of 5; PER-SCENE {v["per"]}, DISTANCE {v["dist"]}; mark {lm[j] if ok3 else "withheld (C3 failed)"}')
    say('D9 each scene\'s own slope b_mj (K; then naked photos only); rigid-offset ratio rho = -(b_mj - median of the other five b) / (c_mj - median of the other five c) in the carrying scenes, with leave-one-recording-out range')
    for lab, msk in (('all photos', None), ('naked only', nk)):
        bj = per_scene_slopes(E, x, g, J, msk); say(f'  {lab}: ' + '; '.join(f'{scenes[j]} ' + ','.join(f3(v) for v in bj[:, j]) for j in range(J)))
    bj = per_scene_slopes(E, x, g, J)
    for c in cs:
        oth = [j for j in range(J) if j not in cs]; rho = -(bj[:, c]-np.median(bj[:, oth], 1))/(P['m'][:, c]-np.median(P['m'][:, oth], 1)); rr = []
        for r_ in [r for r in recs if g[recs[r][0]] == c]:
            keep = np.ones(len(x), bool); keep[recs[r_]] = False; Pq = parts(E[:, keep], x[keep], g[keep], J); bq = per_scene_slopes(E[:, keep], x[keep], g[keep], J)
            rr.append(-(bq[:, c]-np.median(bq[:, oth], 1))/(Pq['m'][:, c]-np.median(Pq['m'][:, oth], 1)))
        say(f'  {scenes[c]}: rho ' + ', '.join(f'{m} {v:+.2f} ({min(t[k] for t in rr):+.2f} to {max(t[k] for t in rr):+.2f})' for k, (m, v) in enumerate(zip(MODELS, rho))) if rr else f'  {scenes[c]}: rho ' + ', '.join(f'{v:+.2f}' for v in rho))
    rhos = []
    for c in cs:
        oth = [j for j in range(J) if j not in cs]; rhos.append(-(bj[:, c]-np.median(bj[:, oth], 1))/(P['m'][:, c]-np.median(P['m'][:, oth], 1)))
    hi_ = int(sum(all(r_[k] >= .5 for r_ in rhos) for k in range(5))); lo_ = int(sum(all(r_[k] <= .2 for r_ in rhos) for k in range(5)))
    say(f'  D9 READING (rho >= .5 in both carrying scenes for at least 4 of 5 models = rigid-offset signature; <= .2 in both = scale-like; else unclear): {hi_} models >= .5, {lo_} models <= .2: ' + ('RIGID-OFFSET SIGNATURE' if hi_ >= 4 else 'SCALE-LIKE' if lo_ >= 4 else 'UNCLEAR'))
    Rm = np.zeros(len(x), int); rn = sorted(recs); [Rm.__setitem__(recs[r], k) for k, r in enumerate(rn)]; nr = np.bincount(Rm).astype(float)
    xr = np.bincount(Rm, x)/nr; dxr = x-xr[Rm]; ws = 1/P['n'][g]
    Sxyr = np.stack([np.bincount(g, ws*dxr*(e-(np.bincount(Rm, e)/nr)[Rm]), J) for e in E]); Sxxr = np.bincount(g, ws*dxr*dxr, J)
    lo, hi = ci(slopes(Sxyr, Sxxr, C)); br = Sxyr.sum(1)/Sxxr.sum()
    say('D10 within-scene slope with one intercept per recording (29), places equal, 10,000 scene draws: ' + ', '.join(f'{m} {f3(v)} [{f3(a_)}, {f3(b_)}]' for m, v, a_, b_ in zip(MODELS, br, lo, hi)))

    # --- cross-set description (gated) ---
    say('\nCross-set description, z_med in [0.7, 1.2] m, whole photos [E]')
    if not gate: say('  cannot be read (gate above); no error of NYUv2 or iBims-1 was used')
    else:
        for cam in ('K', 'U'):
            R = {(r['set'], r['model'], r['id']): r['e'] for r in W3 if r['cam'] == cam}
            for lab, Hs in (('all 7 scenes', inbin['HAMMER']), ('the 5 scenes that do not carry the offset', [r for r in inbin['HAMMER'] if r['place'] not in carry])):
                grp = lambda L: sorted({(r['set'], r['place']) for r in L}); hp, op = grp(Hs), grp(other); rng = np.random.default_rng(SEED_X)
                if not hp: say(f'  {cam}, HAMMER {lab}: no photo in the bin'); continue
                def pm(L, pl, mdl): return np.array([np.mean([R[r['set'], mdl, r['id']] for r in L if (r['set'], r['place']) == k]) for k in pl])
                line = []
                for mdl in MODELS:
                    a1, b1 = pm(Hs, hp, mdl), pm(other, op, mdl); dd = a1.mean()-b1.mean()
                    bs = [a1[rng.integers(0, len(a1), len(a1))].mean()-b1[rng.integers(0, len(b1), len(b1))].mean() for _ in range(NB)]; lo, hi = np.percentile(bs, [2.5, 97.5])
                    line.append(f'{mdl} {f3(dd)} [{f3(lo)}, {f3(hi)}]')
                say(f'  {cam}, HAMMER {lab} ({len(Hs)} photos, {len(hp)} scenes) minus NYUv2 + iBims-1 ({nph} photos, {npl} places): ' + '; '.join(line))

    # --- TransCG and T-LESS, another protocol ---
    say('\nTransCG and T-LESS, stored PMCN per-frame records (MoGe-2 ViT-L, normal head dropped, 1,800 tokens, short side 256 or 384 px; log_bias = median of ln(pred/gt) over up to 24,000 pixels): another protocol and loader, description only')
    for f, h, split, armk, armu in PMCN:
        Rr = [r for r in csv.DictReader(open(path_of(root, f))) if r['split'] == split]
        for arm, lab in ((armk, 'true camera'), (armu, 'no camera')):
            v = np.array([float(r['log_bias']) for r in Rr if r['arm'] == arm]); grp = {r['group'] for r in Rr if r['arm'] == arm}
            say(f'  {f.split("/")[-2]} {split} {arm} ({lab}): {len(v)} frames, {len(grp)} groups; mean {f3(v.mean())}, median {f3(np.median(v))}, above 0: {int((v > 0).sum())} of {len(v)}')

    # --- D8: the 25 published true-camera runs on HAMMER (DIMED per-photo errors, cut photos) ---
    if not DIMED: return 0
    say('\nD8 published true-camera runs on HAMMER (DIMED per-photo errors, the loader\'s cut photos, K) [E]: places-equal mean; lift = mean of the two offset-carrying scenes minus mean of the other five (10,000 draws of recordings within each scene, seed 28005)')
    z = np.load(path_of(root, DIMED[0])); ds, fn = z['ds'].astype(str), z['fn'].astype(str); k = ds == 'HAMMER'; runs = [str(r) for r in z['runs']]; Ek = z['E'][k]; fk = fn[k]
    kr = [r for r in runs if r.endswith('_withK') or r in HAD_CAMERA]; sc8 = np.array([scenes.index(f.split('_')[0]) for f in fk]); rc8 = np.array([f.split('/')[0] for f in fk])
    assert len(fk) == 775 and np.isfinite(Ek).all() and len(kr) == 25
    rng = np.random.default_rng(SEED_D8); recs_j = [sorted(set(rc8[sc8 == j])) for j in range(J)]
    draws = [[rng.choice(len(recs_j[j]), len(recs_j[j])) for j in range(J)] for _ in range(NB)]; lifts = {}
    for r in kr:
        e = Ek[:, runs.index(r)]; sm = np.array([e[sc8 == j].mean() for j in range(J)]); lift = sm[cs].mean()-np.delete(sm, cs).mean()
        Sr = [np.array([e[(sc8 == j) & (rc8 == rr)].sum() for rr in recs_j[j]]) for j in range(J)]; Cr = [np.array([((sc8 == j) & (rc8 == rr)).sum() for rr in recs_j[j]]) for j in range(J)]
        bl = []
        for d in draws:
            smb = np.array([Sr[j][d[j]].sum()/Cr[j][d[j]].sum() for j in range(J)]); bl.append(smb[cs].mean()-np.delete(smb, cs).mean())
        lo, hi = np.percentile(bl, [2.5, 97.5]); lifts[r] = (sm.mean(), lift, lo, hi, sm)
    for r in sorted(kr, key=lambda r: lifts[r][1]):
        m_, l_, lo, hi, sm = lifts[r]; say(f'  {r}: mean {f3(m_)}; lift {f3(l_)} [{f3(lo)}, {f3(hi)}]; scenes ' + ', '.join(f'{s} {f3(v)}' for s, v in zip(scenes, sm)))
    Ls = np.array([lifts[r][1] for r in kr]); M = np.array([lifts[r][0] for r in kr]); five = np.median([lifts[m+'_withK'][4] for m in MODELS], 0)
    say(f'  runs too far on average {int((M > 0).sum())} of 25; lift above 0 in {int((Ls > 0).sum())} of 25; smallest lift {Ls.min():+.3f} ({kr[int(Ls.argmin())]}), middle {np.median(Ls):+.3f}')
    for r in HAD_CAMERA: say(f'  {r}: correlation of its 7 scene means with the median of the five X22 models\' published true-camera scene means {np.corrcoef(lifts[r][4], five)[0, 1]:+.3f}')
    say('  reading (fixed in RULES 2.5 D8): a truth error confined to the two scenes adds the same T to every run\'s lift; if no run\'s own lift is below 0, T is at most the smallest lift')
    return 0


def run(argv):
    try: return main(len(argv), *argv)
    except BaseException:
        import traceback
        say('STOPPED by an error (a program or input error, RULES 2.1):'); [say(l.rstrip()) for l in traceback.format_exc().splitlines()]; raise


if __name__ == '__main__':
    argv = sys.argv
    exit(run(argv))
