"""X40: apply the true focal as a pure rescale of the camera-unknown (U) prediction, against the models' own K mode. Rules: RULES.md (written first).
[E] only: exposed benchmark photos; description and rejection, never evidence for a method.
Inputs (stored per-photo records; no model is run, no depth map is opened):
  results/x22/records.jsonl.gz  (moge2, metricanything_pointmap, foundationgeo, unik3d, unidepth_v2; frames W, L; cams U, K, X)
  results/x36/records.jsonl.gz  (depthpro2_h; its K is an exact rescale: real-data control)
rho = ln(f_true/f_U) = ln(tan(fov_U/2)/tan(fov_true/2)); e_resc(a) = e_U + a*rho (exact: the median of ln is shift-equivariant).
Counting as code/x22/judge.py: size error |e|, places equal within a set, six sets equal, 10,000 place redraws (seeds of e28.means).
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I analyze.py > analyze.out.txt"""
import gzip
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D  # noqa: E402

SIX = D.SIX; CONST = .0407; MOGE = ('moge2', 'metricanything_pointmap', 'foundationgeo'); UNI = ('unik3d', 'unidepth_v2'); DP = 'depthpro2_h'; ALL = MOGE+UNI+(DP,)
SHORT = dict(moge2='MoGe-2', metricanything_pointmap='MetricAnything', foundationgeo='FoundationGeo', unik3d='UniK3D', unidepth_v2='UniDepthV2', depthpro2_h='DepthPro2-H')
AS = (.5, .74, .87, 1.); GRID = np.round(np.arange(0, 1.501, .01), 2); X37 = dict(moge2=(.124, .092), metricanything_pointmap=(.105, .106), foundationgeo=(.114, .096), unik3d=(.113, .084), unidepth_v2=(.137, .109), depthpro2_h=(.106, .071))
FILES = [f'{ROOT}/results/x22/records.jsonl.gz', f'{ROOT}/results/x36/records.jsonl.gz']


def value(r): return r['e'] if r and r['e'] is not None and r['fov'] is not None and r['n'] >= .99*r['n_truth'] else None


def rho(fov, true): return np.log(np.tan(np.radians(fov)/2)/np.tan(np.radians(true)/2))


def ci(q, n=1): return D.t(q, n)


def pv(M, sets, col): return float(D.mean(M, sets)[0, col])


def point_means(X, ds, pl, sets):
    """{set: column means}, places equal, no draws."""
    out = {}
    for s in sets:
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); S = np.zeros((j.max()+1, X.shape[1])); np.add.at(S, j, X[k]); out[s] = (S/np.bincount(j)[:, None]).mean(0)
    return out


def load():
    R = {}
    for p in FILES:
        for r in map(json.loads, gzip.open(p, 'rt')):
            k = (r['model'], r['set'], r['id'], r['frame'], r['cam']); assert k not in R, k; R[k] = r
    return R


def table(R, frame, models):
    """Photos valid in U and K for every model in the frame: ds, pl, ids, {model: dict(eU, eK, fovU, fovT, fovK)}."""
    keys = sorted({(k[1], k[2]) for k in R if k[3] == frame and k[4] == 'U' and k[0] in models and k[1] in SIX})
    lost = [k for k in keys if any(value(R.get((m, *k, frame, c))) is None for m in models for c in 'UK')]; keys = [k for k in keys if k not in lost]
    ds = np.array([k[0] for k in keys]); ids = np.array([k[1] for k in keys]); pl = np.array([R[models[0], *k, frame, 'U']['place'] for k in keys])
    assert all(R[m, *k, frame, 'U']['place'] == R[models[0], *k, frame, 'U']['place'] for m in models for k in keys)
    V = {m: dict(eU=np.array([R[m, *k, frame, 'U']['e'] for k in keys]), eK=np.array([R[m, *k, frame, 'K']['e'] for k in keys]), fovU=np.array([R[m, *k, frame, 'U']['fov'] for k in keys]),
                 fovT=np.array([R[m, *k, frame, 'U']['fov_true'] for k in keys]), fovK=np.array([R[m, *k, frame, 'K']['fov'] for k in keys]), fovTK=np.array([R[m, *k, frame, 'K']['fov_true'] for k in keys])) for m in models}
    for m in models: assert np.allclose(V[m]['fovT'], V[m]['fovTK']), m
    return ds, pl, ids, V, lost


def loso_a(eU, r, ds, pl):
    """{held-out set: a chosen on the other five}, and the in-hindsight a over six (description)."""
    P = point_means(np.abs(eU[:, None]+GRID[None]*r[:, None]), ds, pl, SIX); out = {s: float(GRID[np.argmin(np.mean([P[q] for q in SIX if q != s], 0))]) for s in SIX}
    return out, float(GRID[np.argmin(np.mean([P[q] for q in SIX], 0))])


def regress(d, r, ds, pl, sets):
    """Weighted (places equal, sets equal) fit of d on r: per draw slope, intercept, R2, pure-rescale share. Rows: data, then draws."""
    X = np.stack([r, d, r*r, r*d, d*d, (d-r)**2], 1); M = D.means(X, ds, pl, sets=SIX); m = D.mean(M, sets); x, y, xx, xy, yy, res = m.T
    vx, vy, cxy = xx-x*x, yy-y*y, xy-x*y; b = cxy/vx; return b, y-b*x, cxy**2/(vx*vy), 1-res/yy


def q(v): return (v[0], *np.percentile(v[1:], [2.5, 97.5]))


def main(argc: int, *argv: str) -> int:
    for p in FILES+[f'{ROOT}/code/x12/e28_without_diode.py']: print('input', os.path.relpath(p, ROOT), hashlib.sha256(open(p, 'rb').read()).hexdigest())
    print(f'numpy {np.__version__}; draws {D.DRAWS}, seed {D.SEED}; sets {SIX}; constant {CONST}\n')
    R = load(); ds, pl, ids, V, lost = table(R, 'W', ALL); ok = True
    print(f'W frame: {len(ds)} photos valid in U and K for all six models; lost {len(lost)}: {lost[:20]}')
    print('photos | places per set: '+', '.join(f'{s} {np.sum(ds == s)} | {len(set(pl[ds == s]))}' for s in SIX))
    for m in ALL: V[m]['rho'] = rho(V[m]['fovU'], V[m]['fovT'])

    def say(name, good, text): nonlocal ok; ok &= bool(good); print(f'{name}: {text}: {"holds" if good else "FAILS"}')
    print('\nCONTROLS')
    rng = np.random.default_rng(20261228)
    for m in ALL:
        eK, fT = V[m]['eK'], V[m]['fovT']; worst = (0., 0., 1., 0.)
        for name, dl in (('random', rng.normal(0, .10, len(eK))), ('+0.10', np.full(len(eK), .10)), ('-0.10', np.full(len(eK), -.10))):
            fU = fT*np.exp(dl); assert np.all(fU < 179), 'planted angle above 179 degrees'; r = rho(fU, fT)
            for ap in (1., .74):
                eU = eK-ap*r; back = eU+ap*r; b, a0, r2, _ = regress(eK-eU, r, ds, pl, SIX); M = D.means(np.stack([np.abs(back), np.abs(eK)], 1), ds, pl, sets=SIX); g = D.gain(M, 0, 1, SIX)
                worst = (max(worst[0], np.abs(back-eK).max()), max(worst[1], abs(b[0]-ap)), min(worst[2], r2[0]), max(worst[3], max(map(abs, g))))
        say(f'C1 {SHORT[m]}', worst[0] <= 1e-9 and worst[1] <= 1e-6 and worst[2] >= .999999 and worst[3] < 1e-9, f'planted focal errors (random sd .10, +.10, -.10; a_p 1 and .74): max |readout - e_K| {worst[0]:.1e}, max |slope - a_p| {worst[1]:.1e}, min R2 {worst[2]:.7f}, max |gain| {worst[3]:.1e}')
    d = V[DP]['eU']+V[DP]['rho']-V[DP]['eK']; say('C2 DepthPro2-H, U rescaled to the true focal against its stored K', np.median(np.abs(d)) <= .002 and np.mean(np.abs(d) <= .01) >= .99, f'{len(d)} photos, median |diff| {np.median(np.abs(d)):.5f}, share within .01 {np.mean(np.abs(d) <= .01):.4f}, largest {np.abs(d).max():.4f}')
    xk = {m: [(R[m, s, i, 'W', 'X'], R[m, s, i, 'W', 'K']) for s, i in zip(ds, ids) if (m, s, i, 'W', 'X') in R] for m in ALL}
    xk = {m: [(a, b) for a, b in v if value(a) is not None and value(b) is not None] for m, v in xk.items()}
    dx = np.array([a['e']-b['e'] for a, b in xk[DP]]); say('C2 DepthPro2-H, focal x1.10 (X) against K', abs(np.median(dx)-np.log(1.1)) <= .002, f'{len(dx)} photos, median e_X - e_K {np.median(dx):.5f} (ln 1.10 = {np.log(1.1):.5f})')
    M0 = {m: D.means(np.stack([np.abs(V[m]['eU']), np.abs(V[m]['eK'])], 1), ds, pl, sets=SIX) for m in ALL}
    for m in ALL: u, k = pv(M0[m], SIX, 0), pv(M0[m], SIX, 1); say(f'C3 {SHORT[m]}', abs(u-X37[m][0]) <= .001 and abs(k-X37[m][1]) <= .001, f'six-set W size error U {u:.4f} (X37 {X37[m][0]}), K {k:.4f} (X37 {X37[m][1]})')
    for m in MOGE: dd = np.abs(V[m]['fovK']-V[m]['fovT']); print(f'description, {SHORT[m]} K rows: |fov returned - fov_true| median {np.median(dd):.5f} deg, largest {dd.max():.4f}')
    if not ok: print('\nA CONTROL FAILS: no verdict'); return 1
    print('all controls hold')

    print('\nSIX-SET MEAN, W frame, raw, camera unknown (U) vs own true-camera mode (K) vs rescale of U by (f_true/f_U)^a; size error [95% CI]; gains in % with CI')
    res = {}
    for m in ALL:
        v = V[m]; L, hind = loso_a(v['eU'], v['rho'], ds, pl); aL = np.array([L[s] for s in ds]); cols = [np.abs(v['eU']), np.abs(v['eK'])]+[np.abs(v['eU']+a*v['rho']) for a in AS]+[np.abs(v['eU']+aL*v['rho'])]
        names = ['U', 'K']+[f'a={a}' for a in AS]+['LOSO a']; M = D.means(np.stack(cols, 1), ds, pl, sets=SIX); res[m] = (M, names, L, hind)
        print(f'\n{SHORT[m]}: LOSO a per held-out set {L}; in-hindsight a over six sets {hind} (description)')
        for j, n in enumerate(names): print(f'  {n:8s} {D.value(D.mean(M, SIX)[:, j])}'+('' if j < 2 else f' | over own K {ci(D.gain(M, j, 1, SIX))} | over U {ci(D.gain(M, j, 0, SIX))}'))
        print(f'  own K over U {ci(D.gain(M, 1, 0, SIX))}')

    print('\nPER SET, W: size error U | own K | rescale a=1 (lowest marked *); gain of rescale over own K; over U; mean signed e (places equal) U | K | rescale')
    for m in ALL:
        M = res[m][0]; v = V[m]; P = point_means(np.stack([v['eU'], v['eK'], v['eU']+v['rho']], 1), ds, pl, SIX); print(f'{SHORT[m]}')
        for s in SIX:
            e3 = [pv(M, [s], j) for j in (0, 1, 5)]; w = int(np.argmin(e3)); txt = ' | '.join(f'{x:.3f}'+('*' if i == w else '') for i, x in enumerate(e3))
            print(f'  {s:8s} {txt}; resc over K {ci(D.gain(M, 5, 1, [s]))}; resc over U {ci(D.gain(M, 5, 0, [s]))}; signed {P[s][0]:+.3f} | {P[s][1]:+.3f} | {P[s][2]:+.3f}; winner {("U", "K", "rescale")[w]}')

    print('\nU->K CHANGE EXPLAINED BY THE FOCAL RATIO: regress d = e_K - e_U on rho = ln(f_true/f_U), places equal (pooled: sets equal). slope [CI]; intercept [CI]; R2 [CI]; pure-rescale share 1 - sum w(d-rho)^2/sum w d^2 [CI]; mean |rho|')
    for m in ALL:
        v = V[m]; d = v['eK']-v['eU']; print(SHORT[m])
        for name, sets in [('six sets', SIX)]+[(s, [s]) for s in SIX]:
            b, a0, r2, sh = regress(d, v['rho'], ds, pl, sets); mr = np.mean([np.abs(v['rho'][ds == s]).mean() for s in sets])
            print(f'  {name:9s} slope {ci(q(b), 2)}; intercept {ci(q(a0), 3)}; R2 {ci(q(r2), 2)}; pure-rescale share {ci(q(sh), 2)}; mean |rho| {mr:.3f}')

    print('\nX MODE (fed a focal 1.10 times too long, W, 179 photos): median (e_X - e_K)/ln 1.10 [pure rescale = 1]; median e_X - e_K')
    for m in ALL: dx = np.array([a['e']-b['e'] for a, b in xk[m]]); print(f'  {SHORT[m]}: {len(dx)} photos, slope {np.median(dx)/np.log(1.1):.3f}, change {np.median(dx):+.4f}')

    print('\nTHE CONSTANT (+.0407 on MoGe-2): gain of MoGe-2 + constant over MoGe-2, six sets and per set')
    v = V['moge2']; E3 = {'U': v['eU'], 'K': v['eK'], 'rescale': v['eU']+v['rho']}; M = D.means(np.stack([np.abs(x+c) for x in E3.values() for c in (0, CONST)], 1), ds, pl, sets=SIX)
    for j, n in enumerate(E3): print(f'  {n:8s} six sets {ci(D.gain(M, 2*j+1, 2*j, SIX))}; '+'; '.join(f'{s} {ci(D.gain(M, 2*j+1, 2*j, [s]))}' for s in SIX))

    print('\nL FRAME (loader cut, 179 photos, description only): six-set mean size error U | own K | rescale a=1; rescale over own K')
    dL, pL, _, VL, lostL = table(R, 'L', ALL); print(f'  {len(dL)} photos, lost {len(lostL)}; per set '+', '.join(f'{s} {np.sum(dL == s)}' for s in SIX))
    for m in ALL:
        v = VL[m]; r = rho(v['fovU'], v['fovT']); M = D.means(np.stack([np.abs(v['eU']), np.abs(v['eK']), np.abs(v['eU']+r)], 1), dL, pL, sets=SIX)
        print(f'  {SHORT[m]}: '+' | '.join(f'{pv(M, SIX, j):.3f}' for j in range(3))+f'; rescale over K {ci(D.gain(M, 2, 1, SIX))}; over U {ci(D.gain(M, 2, 0, SIX))}; KITTI U|K|resc '+' | '.join(f'{pv(M, ["KITTI"], j):.3f}' for j in range(3)))

    print('\nVERDICT (pre-set marks, W, six-set mean, a = 1, MoGe-type models)')
    win, lose, harm = [], [], {}
    for m in MOGE:
        M = res[m][0]; g = D.gain(M, 5, 1, SIX); hu, hk, hr = (pv(M, ['HAMMER'], j) for j in (0, 1, 5)); harm[m] = hr <= hu
        win += [m] if g[1] > 0 else []; lose += [m] if g[2] < 0 else []
        print(f'  {SHORT[m]}: rescale over own K {ci(g)}; HAMMER U {hu:.3f}, K {hk:.3f}, rescale {hr:.3f} -> K harm {"present" if hk > hu else "absent"}, rescale {"not above U" if harm[m] else "ABOVE U"}')
    verdict = 'PASS' if len(win) >= 2 and all(harm[m] for m in win) else 'KILL' if len(lose) == 3 else 'UNCLEAR'
    print(f'  rescale ahead of own K with CI > 0: {[SHORT[m] for m in win]}; behind with CI < 0: {[SHORT[m] for m in lose]}\n  VERDICT: {verdict}   (RELLIS-3D: not measured, no stored field of view)')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
