"""TB1 blind recount (A): a bound on the truth error's place-to-place scatter from all stored runs.

Implements reasonedIdeas/other_directions_checks/truth_bound/PREREG.md from scratch.
usage: python -I tb1_recount.py <repo root> [<out folder>]
Reads only stored files; CPU only; writes only into <out folder> (default: this script's folder).
"""
import csv
import gzip
import json
import os

import numpy as np

SEED = 20261224
NBOOT = 20000
NPLANT, NBOOT_PLANT, NEED = 200, 2000, 190
ALPHA = .05
# Table 4 as printed in research_autonomy/code/paper_numbers_3.py: places, c, c_place
TABLE4 = {'iBims-1': (100, .69, .73), 'DDAD': (50, .61, .49), 'HAMMER': (7, .60, .77), 'FIORD': (4, .60, .41), 'ZEDD': (46, .55, .71),
          'NYUv2': (157, .40, .77), 'DIODE': (20, .30, .14), 'ETH3D': (10, .09, .20), 'RELLIS-3D': (20, -.24, .35), 'KITTI': (28, -.32, .69)}
DIMED_SETS = ('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER')
GATE1 = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
HEADLINE = ('DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD')
FIVE = ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo')
COMBOS = {'MoGe line': ('moge2', 'metricanything_pointmap'), 'Uni line': ('unidepth_v2', 'unik3d'),
          'four-model average': ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d')}
TRUE_CAMERA_NO_SUFFIX = ('metric3d_v2', 'metricanything_depthmap')
GROUPS = ('camera unknown', 'true camera', 'verified five, camera unknown')


def fmt(x, n=3):
    s = f'{x:.{n}f}'
    return s.replace('0.', '.', 1) if s.startswith(('0.', '-0.')) else s


def family(run):
    """Model family of a single run (DIMED name or gate1 arm stem)."""
    r = run.split('/')[0].replace('_withK', '')
    for f in ('metricanything', 'metric3d_v2', 'moge2', 'moge3', 'unidepth_v2', 'unik3d', 'foundationgeo', 'depthvlm', 'da3_metric', 'depthpro2', 'depth_pro'):
        if r == f or r.startswith(f + '_') or r == f:
            return f
    raise SystemExit(f'unknown family: {run}')


def camera(run):
    """'unknown' or 'true' for a single run; combinations are camera unknown."""
    if run in COMBOS:
        return 'unknown'
    if '/' in run:
        return {'U': 'unknown', 'K': 'true'}[run.split('/')[1]]
    if run.endswith('_withK') or run in TRUE_CAMERA_NO_SUFFIX:
        return 'true'
    return 'unknown'


def verified_five(run):
    if run in COMBOS:
        return True
    return family(run) in ('moge2', 'metricanything', 'foundationgeo', 'unidepth_v2', 'unik3d')


def eligible(s, run):
    """False if the run may have trained on set s (PREREG table)."""
    fam = None if run in COMBOS else family(run)
    if s == 'DDAD':
        return fam not in ('depthvlm', 'metric3d_v2', 'da3_metric', 'metricanything') and run not in ('MoGe line', 'four-model average')
    if s == 'KITTI':
        return fam != 'metricanything' and run not in ('MoGe line', 'four-model average')
    if s == 'ETH3D':
        return fam != 'unidepth_v2' and run not in ('Uni line', 'four-model average')
    return True


def in_group(g, run):
    if g == 'camera unknown':
        return camera(run) == 'unknown'
    if g == 'true camera':
        return camera(run) == 'true'
    return camera(run) == 'unknown' and verified_five(run)


def place_means(e, p, labels):
    """e: (n_photos,) errors; mean per place, photos equal within a place."""
    return np.array([e[p == j].mean() for j in labels])


def load(root):
    ra = f'{root}/research_autonomy'
    T = json.load(gzip.open(f'{ra}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
    models = list(T['models'])
    if models != list(FIVE):
        print('note: models key order', models)
    Z = np.load(f'{ra}/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E, runs, ds = Z['E'], [str(r) for r in Z['runs']], Z['ds']
    if len(runs) != 44 or np.isnan(E).any():
        raise SystemExit('DIMED file not as expected')
    data = {}
    for s in TABLE4:
        e = np.array(T['sets'][s]['e'], float)
        p = np.array(T['sets'][s]['place'])
        labels = np.unique(p)
        single = {}
        if s in DIMED_SETS:
            m = ds == s
            if m.sum() != e.shape[1]:
                raise SystemExit(f'{s}: row counts differ')
            Es = E[m]
            for i, name in enumerate(models):   # row-order check
                d = np.max(np.abs(Es[:, runs.index(name)] - e[i]))
                if d > 1e-6:
                    raise SystemExit(f'{s}: DIMED rows not in Table 4 order ({name}: {d})')
            for k, r in enumerate(runs):
                single[r] = Es[:, k]
        else:
            D = {}
            for line in gzip.open(f'{ra}/experiments/R2/gate1_records/{GATE1[s]}.jsonl.gz', 'rt'):
                if line.strip():
                    r = json.loads(line)
                    D.setdefault(r['arm'], {})
                    if r['id'] in D[r['arm']]:
                        raise SystemExit(f'{s}: duplicate id {r["id"]} in {r["arm"]}')
                    D[r['arm']][r['id']] = r['e_med']
            ids = list(D['moge2/U'])
            v = np.array([D['moge2/U'][x] for x in ids])
            match = []
            for x in e[models.index('moge2')]:
                hit = np.flatnonzero(np.abs(v - x) <= 1e-6)
                if len(hit) != 1:
                    raise SystemExit(f'{s}: moge2/U match failed ({len(hit)} candidates)')
                match.append(ids[hit[0]])
            if len(set(match)) != len(match) or len(match) != len(ids):
                raise SystemExit(f'{s}: moge2/U match not one-to-one')
            for i, name in enumerate(models):   # the other four /U arms must agree as well
                w = np.array([D[f'{name}/U'][x] for x in match])
                if np.max(np.abs(w - e[i])) > 1e-6:
                    raise SystemExit(f'{s}: {name}/U does not agree with Table 4 rows')
            for name in FIVE:
                for c in ('U', 'K'):
                    single[f'{name}/{c}'] = np.array([D[f'{name}/{c}'][x] for x in match], float)
        combos = {k: np.mean([e[models.index(m)] for m in v], 0) for k, v in COMBOS.items()}
        a = place_means(combos['MoGe line'], p, labels)
        b = place_means(combos['Uni line'], p, labels)
        x, y = a - a.mean(), b - b.mean()
        cov = np.mean(x * y)
        V = (np.mean(x * x) + np.mean(y * y)) / 2
        c = 2 * np.mean(a * b) / (np.mean(a * a) + np.mean(b * b))
        cp = cov / V
        n, c4, cp4 = TABLE4[s]
        if (len(labels), round(c, 2), round(cp, 2)) != (n, c4, cp4):
            raise SystemExit(f'{s}: not the values of Table 4 ({len(labels)}, {c:.4f}, {cp:.4f})')
        # paper's own line place means (mean over both models and photos) must equal ours
        a2 = np.array([e[:2, p == j].mean() for j in labels])
        if np.max(np.abs(a2 - a)) > 1e-12:
            raise SystemExit(f'{s}: line place means differ')
        PM = {r: place_means(v, p, labels) for r, v in {**single, **combos}.items()}
        data[s] = dict(P=len(labels), S=float(np.sqrt(max(cov, 0))), V=float(V), c=float(c), cp=float(cp), PM=PM)
    return data


def upper(PMs, idx, R):
    """Per-run (1 - alpha/R) quantile of the bootstrap SD; idx: (B, P) place redraws."""
    q = 1 - ALPHA / R
    return [float(np.quantile(pm[idx].std(axis=1), q)) for pm in PMs]


def main(argc: int, *argv: str) -> int:
    if argc < 2:
        print(__doc__)
        return 2
    root = argv[1]
    out = argv[2] if argc > 2 else os.path.dirname(os.path.abspath(__file__))
    data = load(root)
    rng = np.random.default_rng(SEED)
    res, rows = {}, []
    for s in TABLE4:   # Table 4 order; one shared redraw matrix per set for all runs and groups
        d = data[s]
        idx = rng.integers(d['P'], size=(NBOOT, d['P']))
        res[s] = {}
        for g in GROUPS:
            R = [r for r in d['PM'] if in_group(g, r) and eligible(s, r)]
            sd = {r: float(d['PM'][r].std()) for r in R}
            U = dict(zip(R, upper([d['PM'][r] for r in R], idx, len(R))))
            o = sorted(R, key=sd.get)
            uo = min(R, key=U.get)
            res[s][g] = dict(R=R, sd=sd, U=U, order=o, Umin=U[uo], Urun=uo)
            rows += [dict(set=s, group=g, run=r, eligible_n=len(R), sd=sd[r], upper_q=U[r], level=1 - ALPHA / len(R)) for r in o]
    with open(f'{out}/per_run.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = []
    pr = lambda *x: L.append(' '.join(map(str, x)))
    pr('TB1 blind recount A. place means: photos equal in a place; SD ddof 0, places equal; S = sqrt(max(cov(a,b),0)), V = (var a + var b)/2 (ddof 0)')
    pr(f'seed {SEED}; {NBOOT} place redraws per set, shared by all runs and groups of the set; quantile 1-.05/R_s (numpy linear)')
    for g in GROUPS:
        pr(f'\n== {g} ==')
        pr('set (places) | S | V | c_place | R_s | B_s (run) | second (run) | U_s (run giving min) | B^2/V | U^2/V | min(U^2/V, c_place) | mark')
        for s in TABLE4:
            d, r = data[s], res[s][g]
            o = r['order']
            B, U = r['sd'][o[0]], r['Umin']
            mark = 'too few places to read' if d['P'] < 10 else ('PASS' if U < d['S'] else 'no pass (U >= S)')
            pr(f"{s} ({d['P']}) | {fmt(d['S'])} | {d['V']:.5f} | {fmt(d['cp'], 2)} | {len(o)} | {fmt(B)} ({o[0]}) | {fmt(r['sd'][o[1]])} ({o[1]}) | "
               f"{fmt(U)} ({r['Urun']}) | {fmt(B * B / d['V'], 2)} | {fmt(U * U / d['V'], 2)} | {fmt(min(U * U / d['V'], d['cp']), 2)} | {mark}")
            if g == 'camera unknown' and U < d['S'] and d['P'] >= 10:
                pr(f"   {s}: a truth error unrelated to the runs can give at most {fmt(U * U / d['V'], 2)} of c_place ({fmt(d['cp'], 2)})")
    hk = {s: res[s]['camera unknown']['Umin'] >= data[s]['S'] for s in ('DDAD', 'NYUv2')}
    kill = all(hk.values())
    pr(f"\nKILL (U_s >= S on both DDAD and NYUv2, camera unknown): {'FIRES' if kill else 'does not fire'}; DDAD U>=S: {hk['DDAD']}, NYUv2 U>=S: {hk['NYUv2']}")

    # aside: verified five with both camera forms pooled (one reading of the PREREG wording)
    pr('\n== aside: verified five, both camera forms pooled ==')
    for s in TABLE4:
        d = data[s]
        R = [r for r in d['PM'] if verified_five(r) and eligible(s, r)]
        idx = np.random.default_rng(SEED).integers(d['P'], size=(NBOOT, d['P']))
        U = dict(zip(R, upper([d['PM'][r] for r in R], idx, len(R))))
        sd = {r: float(d['PM'][r].std()) for r in R}
        o = sorted(R, key=sd.get)
        pr(f"{s} | R={len(R)} | B={fmt(sd[o[0]])} ({o[0]}) | U={fmt(min(U.values()))} ({min(U, key=U.get)}) | S={fmt(d['S'])}")

    # positive control and null control, headline group
    crng = np.random.default_rng(SEED)
    pr('\n== positive control (camera unknown): 200 plants, delta_j ~ N(0, S^2), 2000 redraws each; pass if U >= SD(delta) in >= 190 ==')
    cover = {}
    for s in HEADLINE:
        d, r = data[s], res[s]['camera unknown']
        R = r['R']
        null = min(float((d['PM'][x] - np.zeros(d['P'])).std()) for x in R)
        if null != r['sd'][r['order'][0]]:
            raise SystemExit(f'{s}: null control does not reproduce B_s')
        k, us, sds = 0, [], []
        for _ in range(NPLANT):
            delta = crng.normal(0, d['S'], d['P'])
            idx = crng.integers(d['P'], size=(NBOOT_PLANT, d['P']))
            U = min(upper([d['PM'][x] - delta for x in R], idx, len(R)))
            sdd = float(delta.std())
            k += U >= sdd
            us.append(U)
            sds.append(sdd)
        cover[s] = int(k)
        pr(f"{s}: covered {k}/200 -> {'control passes' if k >= NEED else 'bound not reliable'}; null control reproduces B_s exactly ({fmt(null)}); "
           f"median planted U {fmt(np.median(us))}, median SD(delta) {fmt(np.median(sds))}")
    text = '\n'.join(L)
    print(text)
    with open(f'{out}/out_recount_A.txt', 'w') as f:
        f.write(text + '\n')
    summary = dict(kill=kill, cover=cover, sets={s: {g: dict(R=len(res[s][g]['R']), B=res[s][g]['sd'][res[s][g]['order'][0]], Brun=res[s][g]['order'][0],
                                                              second=res[s][g]['sd'][res[s][g]['order'][1]], second_run=res[s][g]['order'][1],
                                                              U=res[s][g]['Umin'], Urun=res[s][g]['Urun']) for g in GROUPS} | dict(S=data[s]['S'], V=data[s]['V'], cp=data[s]['cp'], P=data[s]['P']) for s in TABLE4})
    with open(f'{out}/summary_recount_A.json', 'w') as f:
        json.dump(summary, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
