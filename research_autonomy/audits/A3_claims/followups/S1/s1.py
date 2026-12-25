"""A3 follow-up S1, by RULES.md in this folder: the place part c_place of the two lines with the seven benchmarks as the units.
One pooled estimate per condition, an exact sign-flip test over the 2^7 sign patterns, leave-one-set-out, a null control and a planted
positive control. Stored errors only; no model is run.
usage: python s1.py run       (the registered run; writes nothing, prints to stdout)
       python s1.py selftest  (made-up numbers only; checks the arithmetic before the run)"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
REPO = os.path.dirname(RA)
SEED, N_NULL, N_PLANT = 20261225, 5000, 2000
BAR, NULL_TOL, FP_MAX, DETECT_MIN = .15, .05, .06, .80     # NULL_TOL: share of null c_place > 0 per set within .50 +- .05
LINES = (('moge2', 'metricanything_pointmap'), ('unidepth_v2', 'unik3d'))
T975 = {4: 2.776445, 5: 2.570582, 6: 2.446912}          # two-sided 95% t quantiles (df: 7 sets minus 1; leave-one-out 6 minus 1)


def c_place(a, b):
    """a, b: per-place errors of the two lines -> the place part (section 3.3: c after each line's set average is taken away)."""
    a, b = a - a.mean(), b - b.mean()
    return 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b))


def signflip_p(x):
    """Exact two-sided sign-flip p: share of the 2^k sign patterns whose |sum| is at least the observed |sum|."""
    x = np.asarray(x, float); S = np.array(list(itertools.product((1., -1.), repeat=len(x))))
    return float(np.mean(np.abs(S @ x) >= abs(x.sum())-1e-12))


def pooled(x):
    """Set-level summary of per-set values x (sets equal)."""
    x = np.asarray(x, float); k = len(x); m, sd = x.mean(), x.std(ddof=1); h = T975[k-1]*sd/np.sqrt(k)
    z = np.arctanh(np.clip(x, -.999, .999)); zh = T975[k-1]*z.std(ddof=1)/np.sqrt(k)
    zp = T975[k-1]*z.std(ddof=1)*np.sqrt(1+1/k)
    return dict(mean=m, lo=m-h, hi=m+h, p=signflip_p(x), sd=sd, pred_lo=np.tanh(z.mean()-zp), pred_hi=np.tanh(z.mean()+zp),
                z_lo=np.tanh(z.mean()-zh), z_hi=np.tanh(z.mean()+zh))


def judge(x):
    """Pass marks P1 to P3 of RULES.md on the per-set values x of one condition."""
    full = pooled(x); loo = [pooled(np.delete(np.asarray(x), j)) for j in range(len(x))]
    p1, p2 = full['p'] <= .05, full['lo'] >= BAR; p3 = all(r['p'] <= .05 and r['lo'] > 0 for r in loo)
    return full, loo, p1, p2, p3


def place_errors(err, ds, units, s):
    """{model: per-photo errors} -> (places, 2) of the two lines' errors at each place of set s (mean over photos, then over members)."""
    k = ds == s; q = np.unique(units[k])
    return np.array([[np.mean([err[m][k & (units == g)].mean() for m in L]) for L in LINES] for g in q])


def null_and_plants(X, rng, n_null, n_plant, level=.40):
    """X: {set: (places, 2)} for one condition. Null: the Uni line's places shuffled within each set. Plants: a shared place component of
    variance level/(2-2*level)*(var a + var b) added to both lines of a null shuffle, which gives c_place = level in expectation."""
    sets = list(X)
    null = np.array([[c_place(X[s][:, 0], rng.permutation(X[s][:, 1])) for s in sets] for _ in range(n_null)])
    fp = float(np.mean([signflip_p(r) <= .05 for r in null])) if len(null) else 0.
    fp_full = float(np.mean([(lambda j: j[2] and j[3] and j[4])(judge(r)) for r in null])) if len(null) else 0.
    det = []
    for _ in range(n_plant):
        v = []
        for s in sets:
            a = X[s][:, 0]-X[s][:, 0].mean(); b = rng.permutation(X[s][:, 1]-X[s][:, 1].mean())
            sh = rng.normal(0, np.sqrt(level/(2-2*level)*(a.var()+b.var())), len(a)); v.append(c_place(a+sh, b+sh))
        f = pooled(v); det.append((f['p'] <= .05 and f['lo'] > 0, f['p'] <= .05 and f['lo'] >= BAR))
    det = np.array(det, float).reshape(-1, 2)
    return (null > 0).mean(0) if len(null) else np.full(len(sets), .5), fp, fp_full, (float(det[:, 0].mean()) if len(det) else 0., float(det[:, 1].mean()) if len(det) else 0.)


def show(name, x, sets):
    full, loo, p1, p2, p3 = judge(x)
    print(f'{name}: per set ' + ', '.join(f'{s} {v:+.3f}' for s, v in zip(sets, x)))
    print(f'  pooled mean {full["mean"]:+.3f}, t({len(x)-1}) [{full["lo"]:+.3f}, {full["hi"]:+.3f}], sign-flip p {full["p"]:.4f}, between-set sd {full["sd"]:.3f}, '
          f'prediction interval for one more set [{full["pred_lo"]:+.3f}, {full["pred_hi"]:+.3f}], Fisher z [{full["z_lo"]:+.3f}, {full["z_hi"]:+.3f}]')
    print('  leave one set out: ' + '; '.join(f'-{s} {r["mean"]:+.3f} [{r["lo"]:+.3f}, {r["hi"]:+.3f}] p {r["p"]:.4f}' for s, r in zip(sets, loo)))
    print(f'  P1 (sign-flip p <= .05) {"met" if p1 else "NOT met"}; P2 (lower end >= {BAR}) {"met" if p2 else "NOT met"}; P3 (every leave-one-out p <= .05 and lower end > 0) {"met" if p3 else "NOT met"}')
    return p1 and p2 and p3


def selftest():
    ok = True
    def check(name, good): nonlocal ok; ok &= bool(good); print(f'{"ok  " if good else "FAIL"} {name}')
    check('sign-flip: seven positive values give p = 2/128', abs(signflip_p([.1, .2, .3, .4, .5, .6, .7])-2/128) < 1e-12)
    check('sign-flip: six positive values give p = 2/64', abs(signflip_p([.1, .2, .3, .4, .5, .6])-2/64) < 1e-12)
    check('sign-flip: one value of the other sign, |sums| counted right', abs(signflip_p([1, 1, 1, 1, 1, 1, -1])-signflip_p([-1, 1, 1, 1, 1, 1, 1])) < 1e-12)
    a = np.array([.10, -.05, .20]); b = np.array([.08, .02, .15])
    check('c equals the worked example of section 3.3 (.90) before centring', abs(2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b))-.90) < .005)
    check('c_place of identical lines is 1', abs(c_place(a, a)-1) < 1e-12)
    m = pooled([.77, .69, .20, .73, .49, .14, .77])
    check(f'desk pooled value of the ideas file (.54 [.29, .79]): {m["mean"]:.3f} [{m["lo"]:.3f}, {m["hi"]:.3f}]', abs(m['mean']-.541) < .001 and abs(m['lo']-.29) < .005 and abs(m['hi']-.79) < .005)
    rng = np.random.default_rng(1); X = {s: rng.normal(0, .1, (n, 2)) for s, n in zip('abcdefg', (157, 28, 10, 100, 50, 20, 7))}
    nm, fp, fpf, (det, _) = null_and_plants(X, rng, 2000, 100)
    check(f'made-up unrelated lines: share of null c_place > 0 within .50 +- .05 ({np.abs(nm-.5).max():.3f}), false positives <= 6% ({fp:.3f})', np.abs(nm-.5).max() <= .05 and fp <= .06)
    check(f'made-up plants at .40 are found ({det:.2f}); this only checks that the plant is built as intended', det > .5)
    print('SELFTEST', 'PASSES' if ok else 'FAILS'); return 0 if ok else 1


def run():
    sys.path.insert(0, f'{RA}/code/x12'); sys.path.insert(0, f'{RA}/code/x22'); sys.path.insert(0, f'{REPO}/reasonedIdeas/other_directions_checks/place_units')
    import e28_without_diode as D
    import judge as J
    import pu_lib as L
    P, ds, blk, pl, lost = D.read_public(); assert lost == 0
    fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
    R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist())); np.seterr(all='ignore')
    models = sum(LINES, ())
    cut = {c: {m: P[m+J.KEY[c]] for m in models} for c in 'UK'}
    whole = {c: {m: np.array([cut[c][m][j] if s == 'DIODE' else (R[m, s, i, 'W', c]['e'] if R[m, s, i, 'W', c]['e'] is not None else np.nan)
                              for j, (s, i) in enumerate(keys)], float) for m in models} for c in 'UK'}
    lost_whole = {c: int(sum(np.isnan(whole[c][m]).sum() for m in models)) for c in 'UK'}
    sets = list(D.SEVEN)
    # real units (description, and kill item K4): DDAD drive groups of X20 and its 50 scenes, DIODE's 6 scenes; NYUv2 rooms come from PU1
    names = fn[ds == 'DDAD']; dsc = L.DdadScenes(names.tolist()); scene_of = {f: dsc.ids[dsc.index(L.ddad_frame(L.DDAD_DUP.get(f, f)))] for f in names}
    sdp = f'{RA}/experiments/X20_ddad_second_truth/scene_drives.json'; assert L.sha256(sdp).startswith('9a452c53'), 'scene_drives.json is not the pinned file'
    grp, info = L.drive_groups(json.load(open(sdp)), dsc.scenes)
    n_dio = len(set(f.split('/')[2] for f in fn[ds == 'DIODE'])); assert len(set(scene_of.values())) == 50 and len(set(grp[v] for v in scene_of.values())) == 23 and n_dio == 6, 'unit counts differ from RULES'
    def real(kind):
        u = blk.astype(object).copy()
        for j, (s, f) in enumerate(zip(ds, fn)):
            if s == 'DDAD': u[j] = (str(grp[scene_of[f]]) if kind == 'drives' else scene_of[f])
            elif s == 'DIODE': u[j] = f.split('/')[2]
        return u
    print(f'S1 run. Photos {len(ds)}; whole-photo errors missing: U {lost_whole["U"]}, K {lost_whole["K"]}. DDAD: {len(set(scene_of.values()))} scenes, '
          f'{len(set(grp.values()))} drive groups; DIODE scenes {len(set(f.split("/")[2] for f in fn[ds == "DIODE"]))}.')
    ok = {}; X = {}
    print('\nREPRODUCTION GATE: per-set c_place on the paper places must equal X22 shared.out.txt to within .0051 (a missing whole-photo error gives NaN and fails it)')
    x22 = {'U': {'cut': [.77, .69, .20, .73, .49, .14, .77], 'whole': [.76, .49, .21, .65, .46, .14, .78]},
           'K': {'cut': [.78, .66, .51, .84, .56, -.52, .81], 'whole': [.79, .64, .50, .78, .58, -.52, .83]}}
    gate = True
    for c in 'UK':
        for feed, err in (('cut', cut[c]), ('whole', whole[c])):
            X[c, feed] = {s: place_errors(err, ds, blk, s) for s in sets}; v = [c_place(*X[c, feed][s].T) for s in sets]
            d = np.max(np.abs(np.array(v)-np.array(x22[c][feed]))); gate &= d <= .0051
            print(f'  {c} {feed}: largest difference {d:.4f}')
    print('REPRODUCTION GATE (tolerance .0051)', 'holds' if gate else 'FAILS')
    if not gate:
        print('VOID: the reproduction gate fails; nothing further is computed or read'); return 1
    print('\nPRIMARY CONDITIONS (camera unknown), paper places')
    for feed in ('cut', 'whole'):
        ok[feed] = show(f'U, {feed}', [c_place(*X['U', feed][s].T) for s in sets], sets)
    print('\nNULL CONTROL AND PLANTS (paper places, seed %d)' % SEED)
    rng = np.random.default_rng(SEED); ctrl = {}
    for feed in ('cut', 'whole'):
        nm, fp, fpf, (det, det_bar) = null_and_plants(X['U', feed], rng, N_NULL, N_PLANT, .40)
        _, _, _, (det25, _) = null_and_plants(X['U', feed], rng, 1, N_PLANT, .25)
        g1, g2, g3 = np.abs(nm-.5).max() <= NULL_TOL, fp <= FP_MAX, det >= DETECT_MIN; ctrl[feed] = g1 and g2 and g3
        print(f'  U {feed}: share of null c_place above 0 per set ' + ', '.join(f'{s} {v:+.3f}' for s, v in zip(sets, nm)) + f' -> N1 {"holds" if g1 else "FAILS"}')
        print(f'  U {feed}: false positives of the sign-flip test {fp:.3f} (P1 to P3 all met: {fpf:.3f}) -> N2 {"holds" if g2 else "FAILS"}')
        print(f'  U {feed}: plants at .40 found (sign-flip p <= .05 and lower end > 0) {det:.3f} -> PC {"holds" if g3 else "FAILS"}; '
              f'description: with the bar of .15 as well {det_bar:.3f}; plants at .25 found {det25:.3f}')
    print('\nREAL UNITS (camera unknown; NYUv2 stays at the paper places until PU1 reports its rooms)')
    k4 = {}
    for feed in ('cut', 'whole'):
        for kind in ('drives', 'scenes'):
            u = real(kind); v = [c_place(*place_errors((cut if feed == 'cut' else whole)['U'], ds, u, s).T) for s in sets]; f = pooled(v)
            print(f'  U {feed}, DDAD {kind}, DIODE scenes: per set ' + ', '.join(f'{s} {x:+.3f}' for s, x in zip(sets, v)) + f'; pooled {f["mean"]:+.3f} [{f["lo"]:+.3f}, {f["hi"]:+.3f}], p {f["p"]:.4f}')
            if kind == 'drives': k4[feed] = f['lo'] > 0
    print('\nTRUE CAMERA (description), paper places')
    for feed in ('cut', 'whole'):
        show(f'K, {feed}', [c_place(*X['K', feed][s].T) for s in sets], sets)
    print('\nTEN SETS (description; ZEDD, RELLIS-3D and FIORD are [P], cut, camera unknown, Table 4 point values N321 to N330)')
    x = np.array([.77, .69, .20, .73, .49, .14, .77, .71, .35, .41]); m, sd = x.mean(), x.std(ddof=1); h = 2.262157*sd/np.sqrt(10)
    print(f'  pooled {m:+.3f}, t(9) [{m-h:+.3f}, {m+h:+.3f}], sign-flip p {signflip_p(x):.4f}')
    print('\nVERDICT')
    for feed in ('cut', 'whole'):
        cls = 'VOID (a control fails)' if not (gate and ctrl[feed]) else 'PASS' if ok[feed] and k4[feed] else 'FAIL'
        print(f'  U {feed}: {cls}  (pass marks {"met" if ok[feed] else "not all met"}; controls {"hold" if gate and ctrl[feed] else "FAIL"}; '
              f'K4, pooled lower end > 0 with DDAD drive groups and DIODE scenes: {"holds" if k4[feed] else "FAILS"})')
    void = not all(ctrl[f] for f in ('cut', 'whole')); both = all(ctrl[f] and ok[f] and k4[f] for f in ('cut', 'whole'))
    print('  S1 as a whole:', 'VOID: a control fails; no reading' if void else 'PASS, provisional until PU1 reports the NYUv2 rooms' if both else 'FAIL: keep the vote count with A3\'s wording')
    return 3 if void else 0


def main(argc: int, *argv: str) -> int:
    if argc != 2 or argv[1] not in ('run', 'selftest'):
        print(__doc__); return 2
    return run() if argv[1] == 'run' else selftest()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
