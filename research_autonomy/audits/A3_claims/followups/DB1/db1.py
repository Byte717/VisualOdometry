"""A3 follow-up DB1, by RULES.md in this folder: how much of MetricAnything's lead over MoGe-2 plus the constant is specific to DDAD,
a set it trained on, beyond what challengers without DDAD in their documented training lists lose when DDAD is left out.
A difference in differences on the log ratio of size errors (scale-free), on stored errors; no model is run.
usage: python db1.py run | selftest"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
REPO = os.path.dirname(RA)
CONST, DESK, WIDTH_MAX = .0407, 4.5, 14.
MA = 'metricanything_pointmap'
CLEAN = ('foundationgeo', 'unidepth_v2', 'unik3d')       # DDAD: test only, test only, not listed (code/train_overlap.md, scoring-set table)
RUNS = (MA,)+CLEAN
MASKS = (('DDAD',), ('KITTI',), ('DDAD', 'KITTI'))       # the first is primary; KITTI masks are description (Virtual KITTI exposure of CLEAN unknown)


def rho(M, sets, j, base):
    """Per draw: mean over sets (sets equal) of run j's mean |e|, over the same for the baseline; M: {set: (draws+1) x columns}."""
    m = np.mean([M[s] for s in sets], 0); return m[:, j]/m[:, base]


def did(M, seven, cols, base, mask, treated, pool):
    """Delta'_r = 100 ln(rho_r(seven) / rho_r(seven minus mask)); D' = Delta'_treated - mean over pool; adjusted lead = 100 (1 - rho_treated(seven) exp(-D'/100))."""
    rest = [s for s in seven if s not in mask]
    d = {r: 100*np.log(rho(M, seven, cols[r], base)/rho(M, rest, cols[r], base)) for r in cols}
    D = d[treated]-np.mean([d[c] for c in pool], 0); adj = 100*(1-rho(M, seven, cols[treated], base)*np.exp(-D/100))
    return D, adj, d


def lead7(M, seven, j, base): return 100*(1-rho(M, seven, j, base))
def q(x): return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))
def fmt(x): a, b, c = q(x); return f'{a:+.1f} [{b:+.1f}, {c:+.1f}]'


def absmat(E):
    return np.stack([np.abs(E[r]) for r in RUNS]+[np.abs(E['base'])], 1)


def plant_factor(X, ds, units, seven, means, j, base, rise):
    """Factor f on run j's |e| on DDAD that raises its seven-set lead (point value) by `rise` points (bisection)."""
    want = lead7(means(X, ds, units), seven, j, base)[0]+rise; lo, hi = 0., 1.
    for _ in range(40):
        f = (lo+hi)/2; Y = X.copy(); Y[ds == 'DDAD', j] *= f; g = lead7(means(Y, ds, units), seven, j, base)[0]
        lo, hi = (f, hi) if g > want else (lo, f)
    return (lo+hi)/2


def analyse(E, ds, units, seven, means, power=True, out=print):
    cols = {r: j for j, r in enumerate(RUNS)}; X = absmat(E); base = len(RUNS); M = means(X, ds, units); res = {}
    for mask in MASKS:
        D, adj, d = did(M, seven, cols, base, mask, MA, CLEAN)
        out(f'  mask {"+".join(mask)}: lead over MoGe-2 plus .0407 on seven sets ' + ', '.join(f'{r} {fmt(lead7(M, seven, cols[r], base))}' for r in RUNS))
        out(f'    Delta\' = 100 ln(rho seven / rho without the mask) ' + ', '.join(f'{r} {fmt(d[r])}' for r in RUNS))
        pl = []
        for c in CLEAN:
            Dc, *_ = did(M, seven, cols, base, mask, c, [x for x in CLEAN if x != c]); pl.append(q(Dc))
        rng_pl = (min(p[0] for p in pl), max(p[0] for p in pl))
        out(f'    D\' = Delta\'_MetricAnything - mean Delta\'_clean {fmt(D)}; width {q(D)[2]-q(D)[1]:.1f}; adjusted lead of MetricAnything {fmt(adj)}')
        out('    placebos (each clean run against the other two): ' + ', '.join(f'{c} {p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}]' for c, p in zip(CLEAN, pl)) +
            f'; range of their point values [{rng_pl[0]:+.1f}, {rng_pl[1]:+.1f}]')
        res[mask] = dict(D=q(D), adj=q(adj), width=q(D)[2]-q(D)[1], placebo=pl, prange=rng_pl)
    if power:
        pw = []
        for c in CLEAN:
            f = plant_factor(X, ds, units, seven, means, cols[c], base, DESK); Y = X.copy(); Y[ds == 'DDAD', cols[c]] *= f
            Dc, *_ = did(means(Y, ds, units), seven, cols, base, ('DDAD',), c, [x for x in CLEAN if x != c]); pw.append(q(Dc))
            out(f'  POWER: {c} given a home gain on DDAD (|e| x {f:.3f}) that raises its seven-set lead by {DESK} points: its D\' {Dc[0]:+.1f} [{q(Dc)[1]:+.1f}, {q(Dc)[2]:+.1f}]')
        res['power'] = pw
    return res


def verdict(res, out=print):
    r = res[('DDAD',)]; k1 = all(lo <= 0 <= hi for _, lo, hi in r['placebo']); k3 = r['width'] <= WIDTH_MAX; k2 = all(hi < 0 for _, _, hi in res['power'])
    out(f'  K1 every placebo interval includes 0: {"holds" if k1 else "FAILS"}; K3 width of D\' interval <= {WIDTH_MAX:.0f}: {"holds" if k3 else "FAILS"}; '
        f'K2 power, every planted clean run shown below 0: {"holds" if k2 else "FAILS (a null reading becomes inconclusive)"}')
    if not (k1 and k3):
        out('  CLASS: KILLED (keep A3\'s disclosure wording only)'); return 'KILLED'
    (D, lo, hi), adj, (a, b) = r['D'], r['adj'], r['prange']
    if hi < 0 and not (a <= D <= b):
        txt = (f'a DDAD-specific part is shown: about {-D:.1f} [{-hi:.1f}, {-lo:.1f}] log-points of MetricAnything\'s lead over MoGe-2 plus the constant; '
               + (f'MetricAnything still leads after it is taken out ({adj[0]:+.1f} [{adj[1]:+.1f}, {adj[2]:+.1f}]), on seven sets with KITTI\'s possible exposure left in'
                  if adj[1] > 0 else f'MetricAnything is not shown ahead after it is taken out ({adj[0]:+.1f} [{adj[1]:+.1f}, {adj[2]:+.1f}])'))
    elif hi < 0:
        txt = f'D\' is below 0 but within the spread of the clean runs\' placebos [{a:+.1f}, {b:+.1f}]: not read as specific to MetricAnything'
    elif lo > 0:
        txt = 'a part of the other sign: no exposure reading'
    elif not k2:
        txt = 'inconclusive: no part shown, and the design could not show a desk-sized part'
    elif lo < -DESK:
        txt = f'neither shown nor ruled out: the interval includes 0 and a desk-sized part ({-DESK} points)'
    else:
        txt = f'no DDAD-specific part is shown, and one of desk size ({DESK} points) is ruled out'
    out(f'  CLASS: READ. {txt}. D\' {D:+.1f} [{lo:+.1f}, {hi:+.1f}]')
    return 'READ'


def selftest():
    sys.path.insert(0, f'{RA}/code/x12'); import e28_without_diode as Dm
    ok = True
    def check(name, good): nonlocal ok; ok &= bool(good); print(f'{"ok  " if good else "FAIL"} {name}')
    rng = np.random.default_rng(5); seven = list(Dm.SEVEN); n = {'NYUv2': 300, 'KITTI': 280, 'ETH3D': 100, 'iBims-1': 100, 'DDAD': 230, 'DIODE': 200, 'HAMMER': 70}
    ds = np.concatenate([[s]*n[s] for s in seven]); units = np.array([f'{s}{i//10}' for s in seven for i in range(n[s])], dtype=object)
    E0 = {'base': rng.normal(-.1, .15, len(ds))}
    for r in RUNS: E0[r] = .85*E0['base'] + rng.normal(0, .05, len(ds))
    E = dict(E0); E[MA] = np.where(ds == 'DDAD', .6*E0[MA], E0[MA])
    res = analyse(E, ds, units, seven, Dm.means, out=lambda *_: None); r = res[('DDAD',)]
    check(f'made-up 40% home gain on DDAD: D\' below 0 ({r["D"][0]:+.2f} [{r["D"][1]:+.2f}, {r["D"][2]:+.2f}])', r['D'][2] < 0)
    check('made-up clean runs share one change: every placebo interval includes 0', all(lo <= 0 <= hi for _, lo, hi in r['placebo']))
    check('power: desk-sized plants on clean runs are shown below 0', all(hi < 0 for _, _, hi in res['power']))
    E2 = dict(E0); E2[MA] = .8*E0['unik3d']; r2 = analyse(E2, ds, units, seven, Dm.means, power=False, out=lambda *_: None)[('DDAD',)]
    check(f'MetricAnything 20% better on every set, no home gain: D\' includes 0 ({r2["D"][0]:+.3f} [{r2["D"][1]:+.3f}, {r2["D"][2]:+.3f}])', r2['D'][1] <= 0 <= r2['D'][2])
    E3 = dict(E0); E3[MA] = E0['unik3d'].copy(); r3 = analyse(E3, ds, units, seven, Dm.means, power=False, out=lambda *_: None)[('DDAD',)]
    check('a treated run identical to a clean one: D\' includes 0', r3['D'][1] <= 0 <= r3['D'][2])
    print('SELFTEST', 'PASSES' if ok else 'FAILS'); return 0 if ok else 1


def run():
    sys.path.insert(0, f'{RA}/code/x12'); sys.path.insert(0, f'{RA}/code/x22'); sys.path.insert(0, f'{REPO}/reasonedIdeas/other_directions_checks/place_units')
    import e28_without_diode as Dm
    import judge as J
    import pu_lib as L
    P, ds, blk, pl, lost = Dm.read_public(); assert lost == 0
    fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); seven = list(Dm.SEVEN)
    sdp = f'{RA}/experiments/X20_ddad_second_truth/scene_drives.json'; assert L.sha256(sdp).startswith('9a452c53'), 'scene_drives.json is not the pinned file'
    names = fn[ds == 'DDAD']; dsc = L.DdadScenes(names.tolist()); grp, _ = L.drive_groups(json.load(open(sdp)), dsc.scenes, rule='file')
    units = blk.astype(object).copy(); units[ds == 'DDAD'] = [f'ddad_group_{grp[dsc.ids[dsc.index(L.ddad_frame(L.DDAD_DUP.get(f, f)))]]}' for f in names]
    assert len(set(units[ds == 'DDAD'])) == 23, 'not 23 DDAD drive groups'
    print(f'DB1 run. Photos {len(ds)}; DDAD units: {len(set(units[ds == "DDAD"]))} drive groups (paper: {len(set(blk[ds == "DDAD"]))} blocks).')
    E = {r: P[r] for r in RUNS}; E['base'] = P['moge2']+CONST
    Mg = Dm.means(np.stack([np.abs(E[MA]), np.abs(E['base'])], 1), ds, blk); g = lead7(Mg, seven, 0, 1); gate = abs(g[0]-13.8) < .05
    print(f'REPRODUCTION GATE: MetricAnything over MoGe-2 plus .0407, cut, camera unknown, paper places: {fmt(g)}; Table 5 13.8 [8.3, 19.2] '
          f'(point within .05: {"holds" if gate else "FAILS"}; the interval is description, Table S7 gives 13.8 [8.4, 19.0] with other draws)')
    if not gate:
        print('VOID: the reproduction gate fails'); return 1
    print('\nPRIMARY: cut photos (published errors), camera unknown, DDAD drive groups')
    res = analyse(E, ds, units, seven, Dm.means); cls = verdict(res)
    print('\nDESCRIPTION: the same with the paper\'s DDAD blocks')
    analyse(E, ds, blk, seven, Dm.means, power=False)
    print('\nDESCRIPTION: whole photos (X22, judge.value coverage rule), camera unknown, DDAD drive groups; DIODE keeps its cut errors')
    R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    W = {m: np.array([P[m][j] if s == 'DIODE' else (lambda v: np.nan if v is None else v)(J.value(R.get((m, s, i, 'W', 'U')))) for j, (s, i) in enumerate(keys)], float)
         for m in ('moge2',)+RUNS}
    keep = np.all([np.isfinite(v) for v in W.values()], 0); print(f'  photos dropped because a whole-photo error is lost for some run: {int((~keep).sum())}')
    Ew = {r: W[r][keep] for r in RUNS}; Ew['base'] = W['moge2'][keep]+CONST
    gw = lead7(Dm.means(np.stack([np.abs(Ew[MA]), np.abs(Ew['base'])], 1), ds[keep], blk[keep]), seven, 0, 1)
    print(f'  description gate: MetricAnything over MoGe-2 plus .0407 on whole photos, paper places {fmt(gw)} (Table S7: 7.7 [2.9, 12.4])')
    analyse(Ew, ds[keep], units[keep], seven, Dm.means, power=False)
    print(f'\nCLASS (primary): {cls}')
    return 0


def main(argc: int, *argv: str) -> int:
    if argc != 2 or argv[1] not in ('run', 'selftest'):
        print(__doc__); return 2
    return run() if argv[1] == 'run' else selftest()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
