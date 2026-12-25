"""X28: made-up data through step1_join.py. No real error and no real depth is read (only photo ids and places of code/x22/list.json, to copy the structure).
Shows that each mark can be read, that C1, C2 and N2 can fail, that the gate can close, and runs the whole program end to end on made-up files (PMCN and DIMED replaced by made-up files).
usage: python -I test_step1.py <repo root> <scratch folder>"""
import gzip
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_join as S  # noqa: E402


def fake(root, rng, kind, wsd=.03):
    L = json.load(open(f'{root}/research_autonomy/code/x22/list.json')); ids = sorted(i for i, _ in L['HAMMER']); place = dict(L['HAMMER']); sc = sorted(set(place.values()), key=lambda s: int(s[5:]))
    j = np.array([sc.index(place[i]) for i in ids]); x = np.log(rng.uniform(.39, .99, len(ids)))
    if kind == 'dist': x = np.log(np.exp(rng.normal(np.log(.65), .25, len(ids))).clip(.3, 1.4))
    E = np.zeros((5, len(ids)))
    for m in range(5):
        if kind == 'per': E[m] = .05+.4*np.isin(j, [3, 6])+rng.normal(0, wsd, len(ids))+rng.normal(0, .01, 7)[j]
        elif kind == 'dist': E[m] = .1-.3*x+rng.normal(0, .04, len(ids))
        else: E[m] = .1+rng.normal(0, .08, len(ids))
    return L, ids, place, x, E


def zrows(L, ids, place, x, rng):
    Z = [dict(set='HAMMER', id=i, place=place[i], z_med=float(np.exp(x[k])), n_valid=1000+k, near='0.1', far='2.0', unit='1.0') for k, i in enumerate(ids)]
    for s in ('NYUv2', 'iBims-1'): Z += [dict(set=s, id=i, place=p, z_med=float(rng.uniform(.6, 3.) if s == 'NYUv2' else rng.uniform(1.3, 3.)), n_valid=7, near='0.1', far='10.0', unit=None) for i, p in L[s]]
    for z in Z: z['z_med_x110'] = z['z_med']*1.1
    return Z


def write(tmp, L, ids, place, x, E, rng, Z):
    nv = {(z['set'], z['id']): z['n_valid'] for z in Z}
    rows = [dict(set='HAMMER', id=i, place=place[i], model=m, frame='W', cam=c, n_truth=nv['HAMMER', i], e=float(E[a, k]+(0 if c == 'K' else -.15))) for a, m in enumerate(S.MODELS) for c in 'KU' for k, i in enumerate(ids)]
    rows += [dict(set=s, id=i, place=p, model=m, frame='W', cam=c, n_truth=7, e=float(rng.normal(0, .1))) for s in ('NYUv2', 'iBims-1') for i, p in L[s] for m in S.MODELS for c in 'KU']
    rows += [dict(set='HAMMER', id=ids[0], place=place[ids[0]], model='moge2', frame='W', cam='X', n_truth=1, e=9.)]          # a cam X row must not count
    zp, rp = f'{tmp}/zmed.jsonl', f'{tmp}/rec.jsonl.gz'
    open(zp, 'w').write(''.join(json.dumps(z)+'\n' for z in Z))
    with gzip.open(rp, 'wt') as f: f.write(''.join(json.dumps(r)+'\n' for r in rows))
    return rp, zp


def groups_of(ids):
    recs = {r: np.array(sorted([k for k in range(len(ids)) if ids[k].split('/')[0] == r], key=lambda k: int(ids[k].split('/')[1]))) for r in sorted({i.split('/')[0] for i in ids})}
    p = {}
    for r in sorted(recs): p.setdefault(r.replace('_naked', ''), []).append(recs[r])
    rec = np.zeros(len(ids), int)
    for k, r in enumerate(sorted(recs)): rec[recs[r]] = k
    return recs, list(p.values()), rec


def main(argc: int, *argv: str) -> int:
    root, tmp = argv[1:3]; os.makedirs(tmp, exist_ok=True); rng = np.random.default_rng(1); S.NPLANT = 60
    C = S.counts(np.random.default_rng(S.SEED_BOOT), 2000, 7)
    X = S.exact_counts(3); assert X.shape == (27, 3) and (X.sum(1) == 3).all() and X[:, 0].mean() == 1
    assert S.naked('scene2_traj1_2/000080') == 'scene2_traj1_naked_2/000080'
    assert S.mark(True, False, False, False, True) == 'PER-SCENE' and S.mark(False, True, False, False, True) == 'DISTANCE' and S.mark(False, False, True, True, True) == 'OPEN'
    assert S.mark(False, True, True, True, False).startswith('no mark (DISTANCE') and S.mark(False, False, False, True, True).startswith('no mark') and S.mark_literal(True, False, False, True).startswith('no mark')
    seen = {}
    for kind in ('per', 'dist', 'null'):
        L, ids, place, x, E = fake(root, rng, kind); sc = sorted(set(place.values()), key=lambda s: int(s[5:])); g = np.array([sc.index(place[i]) for i in ids])
        q = S.read_marks(E, x, g, 7, C); ok, d = S.c3(E, x, g, 7, C); seen[kind] = (q['per'], q['dist'])
        print(f'{kind}: S {q["S"]:.3f} r {q["r"]:.3f} b {np.round(q["b"], 3)} PER-SCENE {q["per"]} DISTANCE {q["dist"]} SLOPE {q["slope"]}; C3 {ok} ({d:.1e})'); assert ok
        recs, groups, rec = groups_of(ids)
        M0, D, V, U = S.split4(E, x, g, 7, rec); P0 = S.parts(E, x, g, 7); bc = P0['Sxy'].sum(1)/P0['Sxx'].sum()
        assert np.allclose(M0+bc[:, None]*(x-P0['xb'][g])+D+V+U, E, atol=1e-12)                                                                # the split adds up
        fixed, Uc = S.c2_background(E, x, g, 7, rec); Rs = S.shift_within(Uc, groups, np.random.default_rng(0))
        for idx in recs.values(): assert np.allclose(Uc[:, idx].mean(1), 0, atol=1e-12) and np.allclose(Rs[:, idx].mean(1), 0, atol=1e-12)
        assert np.allclose(S.parts(fixed+Uc, x, g, 7)['Sxy'].sum(1), 0, atol=1e-12) and np.allclose(S.parts(fixed+Uc, x, g, 7)['m'], P0['m'])      # slope gone, scene means kept
        assert np.allclose(S.parts(S.c1_background(E, g, 7), x, g, 7)['m'].mean(0), P0['m'].mean(0).mean(), atol=1e-12)
        f2, D2, U2 = S.n2_background(E, x, g, 7, rec); assert np.allclose(S.parts(f2+D2+U2, x, g, 7)['Sxy'].sum(1), 0, atol=1e-12)               # N2: no common slope
    assert seen['per'] == (True, False) and seen['dist'] == (False, True) and seen['null'] == (False, False), seen
    # twins share a shift: a recording and its naked twin move by the same k
    Rz = np.arange(775, dtype=float)[None].repeat(5, 0); Rs = S.shift_within(Rz, groups, np.random.default_rng(5)); tw = [v for v in groups if len(v) == 2]
    for a, b in tw: assert int(np.argmax(Rs[0, a] == Rz[0, a][0])) == int(np.argmax(Rs[0, b] == Rz[0, b][0]))
    print(f'{len(tw)} twin pairs share their shift')
    # controls: pass on clean data; C1 fails when the within-scene spread is large; C2-SLOPE fails when x barely moves inside the scenes
    L, ids, place, x, E = fake(root, rng, 'null'); sc = sorted(set(place.values()), key=lambda s: int(s[5:])); g = np.array([sc.index(place[i]) for i in ids]); recs, groups, rec = groups_of(ids)
    K = S.controls(E, x, g, 7, groups, C, rec); print('controls, null data sd .08:', {k: v for k, v in K.items() if k not in ('c1_base', 'c2_b')}); assert K['c1'] and K['c2s'] and K['n2s']
    K2 = S.controls(E*2.2, x, g, 7, groups, C, rec); print('controls, within sd about .18: C1', K2['c1n'], 'of', S.NPLANT); assert not K2['c1']
    xb = S.parts(E, x, g, 7)['xb'][g]; xs = xb+(x-xb)*.05
    K3 = S.controls(E, xs, g, 7, groups, C, rec); print('controls, x nearly constant inside scenes: C2-SLOPE', K3['c2sn'], 'of', S.NPLANT); assert not K3['c2s']
    Ed = E+(np.random.default_rng(9).normal(0, .4, 7)[g]*(x-xb))[None]
    K4 = S.controls(Ed, x, g, 7, groups, C, rec); print('controls, large scene-specific slopes shared by all models: N2 SLOPE', K4['n2sn'], 'of', S.NPLANT, '(void if above 10 of 200)')
    # recording offsets at different mean distances, no dependence of e on x: C2 must still recover -.15 (v2 check P2)
    r9 = np.random.default_rng(11); xo = x+r9.normal(0, .15, rec.max()+1)[rec]; Eo = E+r9.normal(0, .05, rec.max()+1)[rec][None]
    K5 = S.controls(Eo, xo, g, 7, groups, C, rec); print('controls, recording offsets: C2 recovered b', np.round(K5['c2_b'], 3), 'C2 background slope', np.round(K5['c2_b0'], 3), 'N2 SLOPE', K5['n2sn']); assert np.all(np.abs(K5['c2_b']+.15) < .02)
    # end to end, gate open and gate closed
    for closed in (False, True):
        L, ids, place, x, E = fake(root, rng, 'per', wsd=.03); Z = zrows(L, ids, place, x, rng)
        if closed:
            for z in Z:
                if z['set'] != 'HAMMER': z['z_med'] = 2.5; z['z_med_x110'] = 2.75
        rp, zp = write(tmp, L, ids, place, x, E, rng, Z)
        S.REC_SHA = hashlib.sha256(open(rp, 'rb').read()).hexdigest(); S.NB = 300
        csvp = f'{tmp}/pmcn.csv'; open(csvp, 'w').write('split,arm,group,log_bias\n'+''.join(f'TLESS,{a},g{k % 3},{rng.normal(.1, .1):.4f}\n' for k in range(9) for a in ('known_focal', 'baseline')))
        S.PMCN = [(csvp, hashlib.sha256(open(csvp, 'rb').read()).hexdigest(), 'TLESS', 'known_focal', 'baseline')]
        runs = [f'{m}_withK' for m in S.MODELS]+[f'other{k}_withK' for k in range(18)]+list(S.HAD_CAMERA)+[f'u{k}' for k in range(19)]
        Ef = np.array([[rng.normal(.1, .1)+(.3 if place[i] in ('scene5', 'scene10') else 0)+rng.normal(0, .05) for _ in runs] for i in ids]); Ef[:, runs.index('metricanything_depthmap')] -= .5
        np.savez(f'{tmp}/dimed.npz', E=Ef, runs=np.array(runs), ds=np.array(['HAMMER']*len(ids)), pl=np.array([place[i] for i in ids]), fn=np.array(ids))
        S.DIMED = (f'{tmp}/dimed.npz', hashlib.sha256(open(f'{tmp}/dimed.npz', 'rb').read()).hexdigest())
        print(f'--- end to end on made-up files, gate {"closed" if closed else "open"} ---'); S.main(5, 'step1_join.py', rp, zp, root, f'{tmp}/out_{closed}.txt')
        txt = open(f'{tmp}/out_{closed}.txt').read(); assert 'STEP 1 MARK: PER-SCENE' in txt and ('cannot be read' in txt) == closed and 'D8 published' in txt and 'z_med on X22' in txt
    print('ALL TESTS PASS'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
