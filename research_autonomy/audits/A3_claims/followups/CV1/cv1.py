"""A3 follow-up CV1, by RULES.md in this folder: every model of X15 as the baseline. Of the leads shown over a baseline b (camera
unknown, cut photos, seven sets), how many are absorbed by b plus its own constant (fitted on the other six sets), and how many are left
unresolved? Where does MoGe-2 rank? Stored errors only; no model is run.
usage: python cv1.py run | selftest"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
DRAWS = 10000
BASIS = 'absorbed'          # what a "lost" lead is for the class: 'absorbed' (point value over b plus its constant <= 0) or 'not_shown'
PLANTS, GAP, FALSE_MAX, TRUE_MIN = 200, 13.7, .05, .80   # team lead's two controls of the absorbed rule
ABSORB_T = 6.85             # absorbed: point value of the lead over b plus its constant <= ABSORB_T (0 = the first approved rule; 6.85 = half of X15's 13.7)
BORDER = 1.                 # memberships whose deciding lower end lies within +-1 point of 0 are listed
EIGHT = ('depth_pro', 'depthpro2', 'foundationgeo', 'metricanything_pointmap', 'moge2', 'moge3', 'unidepth_v2', 'unik3d')
LARGEST = ('depth_pro', 'depthpro2_h', 'foundationgeo', 'metricanything_pointmap', 'moge2', 'moge3_vitg', 'unidepth_v2', 'unik3d')
NAMES = {'depth_pro': 'Depth Pro', 'depthpro2': 'Depth Pro 2', 'depthpro2_h': 'Depth Pro 2 H+', 'foundationgeo': 'FoundationGeo',
         'metricanything_pointmap': 'MetricAnything', 'moge2': 'MoGe-2', 'moge3': 'MoGe-3', 'moge3_vitg': 'MoGe-3 g', 'unidepth_v2': 'UniDepthV2', 'unik3d': 'UniK3D'}


def q(x): return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))
def fmt(x): a, b, c = q(x); return f'{a:+.1f} [{b:+.1f}, {c:+.1f}]'
def nm(r): return NAMES.get(r, r)


def table(E, ds, pl, sets, D, own_constant, draws=DRAWS, out=print):
    """E: {run: signed errors}. Per baseline b: shown S_b, lost (not shown over b+c), absorbed (point over b+c <= 0), unresolved (lost, point > 0),
    new (shown over b+c but not over b), border memberships."""
    assert list(sets) == list(D.SEVEN), 'own_constant seeds by the index in SEVEN, means by the index in sets: they must be the same list'
    m = {r: np.mean([D.means(np.abs(E[r])[:, None], ds, pl, sets=sets)[s][:draws+1, 0] for s in sets], 0) for r in E}
    own, const = {}, {}
    for b in E:
        own[b], const[b] = own_constant(E[b], ds, pl, sets, draws)
    res = {}
    for b in E:
        raw = {r: q(100*(1-m[r]/m[b])) for r in E if r != b}; con = {r: q(100*(1-m[r]/own[b])) for r in E if r != b}
        shown = [r for r in raw if raw[r][1] > 0]; lost = [r for r in shown if not con[r][1] > 0]
        absorbed = [r for r in lost if con[r][0] <= ABSORB_T]; unresolved = [r for r in lost if con[r][0] > ABSORB_T]
        absorbed0 = [r for r in lost if con[r][0] <= 0]; firm = [r for r in absorbed if con[r][2] <= ABSORB_T]
        new = [r for r in raw if con[r][1] > 0 and not raw[r][1] > 0]
        border = [f'{nm(r)} raw {raw[r][1]:+.2f}' for r in raw if abs(raw[r][1]) <= BORDER] + [f'{nm(r)} over b+c {con[r][1]:+.2f}' for r in shown if abs(con[r][1]) <= BORDER]
        res[b] = dict(gain=q(100*(1-own[b]/m[b])), shown=shown, lost=lost, absorbed=absorbed, absorbed0=absorbed0, firm=firm, unresolved=unresolved, new=new, border=border, const=const[b], raw=raw, con=con)
        out(f'  {nm(b):15s} own-constant gain {fmt(100*(1-own[b]/m[b]))}; shown over it {len(shown)}; over it plus its constant: absorbed {len(absorbed)}'
            + (f' ({", ".join(nm(r) for r in absorbed)})' if absorbed else '') + f', unresolved {len(unresolved)}' + (f' ({", ".join(nm(r) for r in unresolved)})' if unresolved else '')
            + f' (firm, upper end <= {ABSORB_T}: {len(firm)})' + f', new leads {len(new)}' + (f' ({", ".join(nm(r) for r in new)})' if new else ''))
        for r in shown:
            out(f'      {nm(r):15s} over {nm(b)}: raw {raw[r][0]:+.1f} [{raw[r][1]:+.1f}, {raw[r][2]:+.1f}]; over {nm(b)} plus its constant {con[r][0]:+.1f} [{con[r][1]:+.1f}, {con[r][2]:+.1f}]')
        if border:
            out('      border memberships (lower end within +-1): ' + '; '.join(border))
    return res, m, own


def m_row0(x, ds, pl, sets):
    """Row-0 size error of errors x: mean |x| with places equal within a set and sets equal (as means(), without draws)."""
    out = []
    for s in sets:
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); out.append(np.mean(np.bincount(j, np.abs(x[k]))/np.bincount(j)))
    return float(np.mean(out))


def absorption_plants(E, ds, pl, sets, own, const, n_plants=PLANTS, seed=20261225, gap=GAP, n_cal=20):
    """Team lead's controls of the absorbed rule. For baseline b and a donor model r (cycled), eta = e_r - e_b with its per-set mean removed
    (a real model-to-model scatter), shuffled over the photos of each set. A plant is s*(e_b + k_b + eta_shuffled): s = o0/C gives a challenger of
    equal skill to b plus its constant (true lead 0: its only advantage over b is b's own offset); s = (1 - gap/100)*o0/C gives a real lead of `gap`
    percent over b plus its constant; C = mean size error of e_b + k_b + eta over n_cal calibration shuffles (a separate stream). Absorbed if the
    plant's lead over b plus its constant is <= ABSORB_T (point). Returns per baseline (false-absorption rate, true-absorption rate)."""
    rng, cal_rng = np.random.default_rng(seed), np.random.default_rng(seed+1); out = {}
    def shuf(d, g):
        x = d.copy()
        for s in sets:
            k = np.where(ds == s)[0]; x[k] = d[g.permutation(k)]
        return x
    for b in E:
        base = E[b]+np.array([const[b][s] for s in ds]); o0 = own[b][0]; donors = [r for r in E if r != b]; eta = {}
        for r in donors:
            d = E[r]-E[b]
            for s in sets:
                k = ds == s; d[k] = d[k]-d[k].mean()
            C = np.mean([m_row0(base+shuf(d, cal_rng), ds, pl, sets) for _ in range(n_cal)]); eta[r] = (d, o0/C)
        fa = ta = 0
        for i in range(n_plants):
            d, s0 = eta[donors[i % len(donors)]]; x = base+shuf(d, rng)
            ta += 100*(1-m_row0(s0*x, ds, pl, sets)/o0) <= ABSORB_T
            fa += 100*(1-m_row0((1-gap/100)*s0*x, ds, pl, sets)/o0) <= ABSORB_T
        out[b] = (fa/n_plants, ta/n_plants)
    return out

def share(r, basis=None):
    basis = basis or BASIS; s = r['shown']
    return None if not s else len(r[{'absorbed': 'absorbed', 'absorbed0': 'absorbed0', 'firm': 'firm', 'not_shown': 'lost'}[basis]])/len(s)


def classify(res, label='CLASS', basis=None, out=print):
    sh = {b: share(res[b], basis) for b in res}; elig = [b for b in res if sh[b] is not None]
    half = [b for b in elig if sh[b] >= .5]; anylost = [b for b in elig if sh[b] > 0]; mo = sh.get('moge2')
    rank = None if mo is None else 1+sum(1 for b in elig if sh[b] > mo); largest = mo is not None and all(mo >= sh[b] for b in elig)
    out(f'  {label}, basis "{basis or BASIS}": shares ' + ', '.join(f'{nm(b)} {sh[b]:.2f} of {len(res[b]["shown"])}' for b in elig)
        + f'; no shown lead: {", ".join(nm(b) for b in res if sh[b] is None) or "none"}')
    out(f'    eligible {len(elig)} of {len(res)}; losing half or more {len(half)}; losing any {len(anylost)}; MoGe-2 share {mo if mo is None else round(mo, 2)}, rank {rank}; '
        f'by chance alone MoGe-2 would rank first or second in about {min(1, 2/len(elig)):.0%} of cases' if elig else '    no baseline has a shown lead')
    gen = len(half) >= 5 and not largest
    if len(elig) < len(res)/2:
        cls = 'KILLED (more than half of the baselines have no shown lead over them)'
    elif mo is None:
        cls = 'NOT ANSWERED (no lead is shown over MoGe-2, so it cannot be ranked)'
    elif rank <= 2 or len(anylost) < 3:
        cls = ('NARROW: MoGe-2 is among the two baselines where the constant takes away the largest share of the leads' if rank <= 2 else
               'NARROW: fewer than 3 baselines lose any lead') + (f' (the GENERALIZES condition is also met: {len(half)} baselines lose half or more)' if gen else '')
    elif gen:
        cls = 'GENERALIZES: over at least 5 baselines, half or more of the leads shown over them are no longer shown once the baseline gets its own constant'
    else:
        cls = 'IN BETWEEN'
    out(f'  {label}: {cls}'); return cls


def selftest():
    sys.path.insert(0, f'{RA}/code/x12'); import e28_without_diode as D; import e28_without_diode_2 as D2
    ok = True
    def check(name, good): nonlocal ok; ok &= bool(good); print(f'{"ok  " if good else "FAIL"} {name}')
    rng = np.random.default_rng(9); sets = list(D.SEVEN); n = {'NYUv2': 300, 'KITTI': 280, 'ETH3D': 100, 'iBims-1': 100, 'DDAD': 230, 'DIODE': 200, 'HAMMER': 70}
    ds = np.concatenate([[s]*n[s] for s in sets]); pl = np.array([f'{s}{i//10}' for s in sets for i in range(n[s])])
    base = rng.normal(0, .12, len(ds)); E = {'a': base-.15, 'b': base*.5+rng.normal(0, .03, len(ds)), 'c': base+.01}
    res, m, own = table(E, ds, pl, sets, D, D2.own_constant, draws=2000, out=lambda *_: None)
    check('a pure-offset baseline (a) loses its lead to a model that is only less offset (c): absorbed', 'c' in res['a']['absorbed'])
    check('a real gain in scatter (b over a) survives the constant', 'b' in res['a']['shown'] and 'b' not in res['a']['lost'])
    k = res['a']['const']; Ep = dict(E); Ep['p'] = E['a']+np.array([k[s] for s in ds])
    r2, m2, own2 = table(Ep, ds, pl, sets, D, D2.own_constant, draws=2000, out=lambda *_: None)
    check(f'C1: the baseline plus its own constants has lead 0 over it at row 0 ({100*(1-m2["p"][0]/own2["a"][0]):+.1e})', abs(100*(1-m2['p'][0]/own2['a'][0])) < 1e-9)
    z = np.zeros(len(ds))                                                   # C2: constant 0 in every draw, so own == m in every row (pairing of draws)
    for s in sets:
        for g in np.unique(pl[ds == s]):
            j = np.where((ds == s) & (pl == g))[0]; k2 = len(j)//5; z[j[:k2]], z[j[k2:2*k2]] = -.1, .1
    r3, m3, own3 = table({'z': z, 'a': E['a']}, ds, pl, sets, D, D2.own_constant, draws=2000, out=lambda *_: None)
    check(f'C2: a baseline whose constant is 0 in every draw has own == m in all rows (largest gap {np.abs(own3["z"]-m3["z"]).max():.1e})', np.abs(own3['z']-m3['z']).max() < 1e-12)
    def fake(shares):
        return {b: dict(shown=['x']*n_, absorbed=['x']*a_, lost=['x']*a_) for b, (n_, a_) in shares.items()}
    sil = lambda *_: None
    check('class: 5 baselines without a shown lead -> KILLED', classify(fake({'moge2': (3, 1), 'u': (2, 2), 'v': (2, 1), 'w': (0, 0), 'x1': (0, 0), 'x2': (0, 0), 'x3': (0, 0), 'x4': (0, 0)}), out=sil).startswith('KILLED'))
    check('class: MoGe-2 tied first -> NARROW', classify(fake({'moge2': (2, 2), 'u': (2, 2), 'v': (2, 1), 'w': (2, 1), 'x1': (2, 0), 'x2': (0, 0), 'x3': (0, 0), 'x4': (0, 0)}), out=sil).startswith('NARROW'))
    check('class: MoGe-2 third, 5 lose half or more -> GENERALIZES', classify(fake({'moge2': (4, 2), 'u': (2, 2), 'v': (2, 2), 'w': (3, 2), 'x1': (2, 1), 'x2': (1, 0), 'x3': (0, 0), 'x4': (0, 0)}), out=sil).startswith('GENERALIZES'))
    check('class: no lead over MoGe-2 -> NOT ANSWERED', classify(fake({'moge2': (0, 0), 'u': (2, 2), 'v': (2, 1), 'w': (2, 1), 'x1': (2, 0), 'x2': (1, 0), 'x3': (0, 0), 'x4': (0, 0)}), out=sil).startswith('NOT ANSWERED'))
    resp, mp, ownp = table(E, ds, pl, sets, D, D2.own_constant, draws=200, out=lambda *_: None)
    pc = absorption_plants(E, ds, pl, sets, ownp, {bb: resp[bb]['const'] for bb in E}, n_plants=40)
    check(f'absorption controls on made-up models: false {np.mean([v[0] for v in pc.values()]):.3f} <= .05, true {np.mean([v[1] for v in pc.values()]):.3f} >= .80',
          np.mean([v[0] for v in pc.values()]) <= .05 and np.mean([v[1] for v in pc.values()]) >= .80)
    print('SELFTEST', 'PASSES' if ok else 'FAILS'); return 0 if ok else 1


def run():
    sys.path.insert(0, f'{RA}/code/x12'); import e28_without_diode as D; import e28_without_diode_2 as D2
    P, ds, blk, pl, lost = D.read_public(); assert lost == 0; sets = list(D.SEVEN)
    E = {r: P[r] for r in EIGHT}
    print(f'CV1 run. Photos {len(ds)}; models {len(E)}; draws {DRAWS}; class basis "{BASIS}"; places: the paper\'s (as Table 5).')
    Q = {r: np.mean([np.abs(E[r][ds == s]).mean() for s in sets]) for r in E}; inv = {v: k for k, v in NAMES.items() if k in EIGHT}; worst = 0.
    for row in csv.DictReader(open(f'{RA}/experiments/X15_benchmark_check/pairs.csv')):
        a, b = inv[row['better_on_seven_sets']], inv[row['worse']]; g = 100*abs(Q[a]-Q[b])/max(Q[a], Q[b]); worst = max(worst, abs(g-float(row['gap7_%'])))
    g1 = worst < .051
    m2 = np.mean([D.means(np.abs(E['moge2'])[:, None], ds, blk)[s][:, 0] for s in sets], 0)
    o2, _ = D2.own_constant(E['moge2'], ds, blk, sets, 0); ou, _ = D2.own_constant(E['unik3d'], ds, blk, sets, 0)
    l05, l12 = 100*(1-o2[0]/m2[0]), 100*(1-ou[0]/o2[0]); g2 = abs(l05-4.2) < .051 and abs(l12-10.2) < .051
    print(f'REPRODUCTION GATES: G1 X15 raw gaps, largest difference over 28 pairs {worst:.3f} ({"holds" if g1 else "FAILS"}); '
          f'G2 L05 {l05:+.2f} (4.2), L12 {l12:+.2f} (10.2) ({"holds" if g2 else "FAILS"})')
    if not (g1 and g2):
        print('VOID: a reproduction gate fails'); return 1
    print('\nPRIMARY: cut photos, camera unknown, seven sets, X15\'s eight runs')
    res, m, own = table(E, ds, blk, sets, D, D2.own_constant)
    worst0 = 0.
    for b in E:
        k = res[b]['const']; Ep = {b: E[b], 'p': E[b]+np.array([k[s] for s in ds])}; r2, m2_, own2 = table(Ep, ds, blk, sets, D, D2.own_constant, draws=20, out=lambda *_: None)
        worst0 = max(worst0, abs(100*(1-m2_['p'][0]/own2[b][0])))
    print(f'  C1 (b plus its own constants has lead 0 over b plus its constant, row 0): largest |lead| {worst0:.1e} -> {"holds" if worst0 < 1e-6 else "FAILS"}')
    if worst0 >= 1e-6:
        print('VOID: the code check fails'); return 1
    pl_ = absorption_plants(E, ds, blk, sets, own, {bb: res[bb]['const'] for bb in E})
    fr, tr = np.mean([v[0] for v in pl_.values()]), np.mean([v[1] for v in pl_.values()])
    print('  ABSORPTION CONTROLS (200 plants per baseline): ' + ', '.join(f'{nm(bb)} false {v[0]:.3f} true {v[1]:.3f}' for bb, v in pl_.items()))
    ctl = fr <= FALSE_MAX and tr >= TRUE_MIN
    print(f'  false absorption of a real {GAP}% lead {fr:.3f} (at most {FALSE_MAX}): {"holds" if fr <= FALSE_MAX else "FAILS"}; '
          f'true absorption of an offset-only lead {tr:.3f} (at least {TRUE_MIN}): {"holds" if tr >= TRUE_MIN else "FAILS"}')
    cls = classify(res, label='CLASS' if ctl else 'description only (an absorption control fails)')
    if not ctl:
        cls = 'DESCRIPTION ONLY (an absorption control fails): ' + cls
    classify(res, label='description, basis "<= 0" (the first approved rule)', basis='absorbed0')
    classify(res, label='description, basis firm (upper end of the remaining lead <= 6.85)', basis='firm')
    classify(res, label='description, basis not shown', basis='not_shown')
    print('\nDESCRIPTION: a copy of each baseline that is 20% better on every photo (|e| x .8) against the baseline plus its own constant')
    for bb in E:
        x = 100*(1-.8*m[bb]/own[bb]); print(f'  {nm(bb):15s} {fmt(x)} ({"shown ahead" if q(x)[1] > 0 else "not shown ahead"})')
    print('\nDESCRIPTION: the largest run of each model (Depth Pro 2 H+, MoGe-3 g) in place of X15\'s runs')
    rl, _, _ = table({r: P[r] for r in LARGEST}, ds, blk, sets, D, D2.own_constant, out=lambda *_: None); classify(rl, label='description class, largest runs')
    print('\nDESCRIPTION: true camera (every model and the constant on true-camera errors)')
    rk, _, _ = table({r: P[r+'_withK'] for r in EIGHT}, ds, blk, sets, D, D2.own_constant, out=lambda *_: None); classify(rk, label='description class, true camera')
    print('\nDESCRIPTION: the eight models\' own-constant gains, ordered')
    for b in sorted(E, key=lambda b: -res[b]['gain'][0]):
        print(f'  {nm(b):15s} {res[b]["gain"][0]:+.1f} [{res[b]["gain"][1]:+.1f}, {res[b]["gain"][2]:+.1f}]')
    print(f'\nCLASS (primary): {cls}')
    return 0


def main(argc: int, *argv: str) -> int:
    if argc != 2 or argv[1] not in ('run', 'selftest'):
        print(__doc__); return 2
    return run() if argv[1] == 'run' else selftest()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
