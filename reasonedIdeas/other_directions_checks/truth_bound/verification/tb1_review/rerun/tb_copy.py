"""TB1: a bound on truth error from all stored runs (rules: PREREG.md in this folder, frozen 2026-12-24 20:33 EST).

Read-only, CPU, stored files only. Run from the repository root:
    ~/.venvs/orin/bin/python -I reasonedIdeas/other_directions_checks/truth_bound/truth_bound.py > reasonedIdeas/other_directions_checks/truth_bound/out.txt
Writes per_run_sd.csv and controls.csv next to this file.
"""
import csv
import gzip
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA = os.path.join(ROOT, 'research_autonomy')
ODDS = os.path.join(RA, 'experiments/X6_claim1/odds_exposed_errors.json.gz')
NPZ = os.path.join(RA, 'results/dimed_errors/errors_44runs.npz')
G1 = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
FIVE = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo']
# Printed in paper_numbers_3.out.txt, section A: places, S (truth scatter that alone gives c_place), calm (steadier line)
PRINTED = {'iBims-1': (100, .129, .113), 'DDAD': (50, .034, .044), 'HAMMER': (7, .149, .165), 'FIORD': (4, .076, .056),
           'ZEDD': (46, .286, .335), 'NYUv2': (157, .053, .059), 'DIODE': (20, .047, .085), 'ETH3D': (10, .041, .075),
           'RELLIS-3D': (20, .039, .052), 'KITTI': (28, .046, .041)}
HEADLINE = ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD']
TRUE_CAM_NO_SUFFIX = {'metric3d_v2', 'metricanything_depthmap'}
SEED, B_MAIN, B_CTRL, N_PLANT, ALPHA = 20261224, 20000, 2000, 200, .05


def excluded(s: str, name: str) -> bool:
    """Eligibility table of PREREG.md."""
    if s == 'DDAD':
        return (name.startswith(('depthvlm', 'metric3d_v2', 'da3_metric', 'metricanything'))
                or name in ('MoGe line', 'four-model average'))
    if s == 'KITTI':
        return name.startswith('metricanything') or name in ('MoGe line', 'four-model average')
    if s == 'ETH3D':
        return name.startswith('unidepth_v2') or name in ('Uni line', 'four-model average')
    return False


def camera(name: str) -> str:
    if name in ('MoGe line', 'Uni line', 'four-model average'):
        return 'U'
    if name.endswith('/K') or name.endswith('_withK') or name in TRUE_CAM_NO_SUFFIX:
        return 'K'
    return 'U'


def verified_five(name: str) -> bool:
    base = name.split('/')[0]
    return name in ('MoGe line', 'Uni line', 'four-model average') or base.startswith(
        ('moge2', 'metricanything', 'foundationgeo', 'unidepth_v2', 'unik3d'))


def sha(path: str) -> str:
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load():
    """Per set: dict predictor -> per-photo errors (Table 4 row order), place labels."""
    Z = json.load(gzip.open(ODDS, 'rt'))
    assert Z['models'] == FIVE, Z['models']
    z = np.load(NPZ)
    runs = [str(r) for r in z['runs']]
    out = {}
    for s, v in Z['sets'].items():
        e = np.array(v['e'], dtype=float)
        place = np.array(v['place'])
        P = {'MoGe line': e[:2].mean(0), 'Uni line': e[2:4].mean(0), 'four-model average': e[:4].mean(0)}
        if s in G1:
            rec = {}
            for r in map(json.loads, gzip.open(os.path.join(RA, f'experiments/R2/gate1_records/{G1[s]}.jsonl.gz'), 'rt')):
                rec.setdefault(r['id'], {})[r['arm']] = r['e_med']
            ids = list(rec)
            mg = np.array([rec[i]['moge2/U'] for i in ids])
            order = []
            for x in e[0]:
                d = np.abs(mg - x)
                j = int(d.argmin())
                if d[j] > 1e-5 or j in order:
                    raise SystemExit(f'{s}: gate1 rows do not match Table 4 rows')
                order.append(j)
            for k, m in enumerate(FIVE):
                if np.abs(np.array([rec[ids[j]][f'{m}/U'] for j in order]) - e[k]).max() > 1e-5:
                    raise SystemExit(f'{s}: {m}/U does not match Table 4')
            for m in FIVE:
                for cam in ('U', 'K'):
                    P[f'{m}/{cam}'] = np.array([rec[ids[j]][f'{m}/{cam}'] for j in order], dtype=float)
        else:
            mask = z['ds'] == s
            E = z['E'][mask]
            if E.shape[0] != e.shape[1] or np.abs(E[:, [runs.index(m) for m in FIVE]].T - e).max() > 1e-6:
                raise SystemExit(f'{s}: DIMED rows do not match Table 4 rows')
            for i, r in enumerate(runs):
                P[r] = E[:, i].astype(float)
        if any(np.isnan(x).any() for x in P.values()):
            raise SystemExit(f'{s}: missing values')
        out[s] = (P, place)
    return out


def place_means(P, place):
    labels = np.unique(place)
    names = list(P)
    M = np.array([[P[n][place == j].mean() for j in labels] for n in names])
    return names, M


def sd_rows(M):
    return M.std(axis=1)


def boot_upper(M, idx, q):
    """q-quantile over redraws of each row's SD; idx: (B, n) place indices."""
    out = np.empty((M.shape[0], idx.shape[0]))
    for c in range(0, idx.shape[0], 2000):
        X = M[:, idx[c:c + 2000]]          # R x b x n
        out[:, c:c + 2000] = X.std(axis=2)
    return np.quantile(out, q, axis=1)


def main(argc: int, *argv: str) -> int:
    print('TB1, truth-error bound from all stored runs. Rules: PREREG.md (sha256 ' + sha(os.path.join(HERE, 'PREREG.md'))[:16] + ')')
    print('inputs sha256: odds ' + sha(ODDS)[:16] + ', npz ' + sha(NPZ)[:16] + ', this program ' + sha(os.path.abspath(__file__))[:16])
    data = load()
    g = np.random.default_rng(SEED)
    rows, ctrl_rows, summary = [], [], {}
    for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD', 'DIODE', 'ETH3D', 'RELLIS-3D', 'FIORD']:
        P, place = data[s]
        names, M = place_means(P, place)
        n = M.shape[1]
        a, b = M[names.index('MoGe line')], M[names.index('Uni line')]
        cov = np.mean((a - a.mean()) * (b - b.mean()))
        V = (a.var() + b.var()) / 2
        S, calm, c_place = float(np.sqrt(max(cov, 0))), float(min(a.std(), b.std())), cov / V
        pn, pS, pc = PRINTED[s]
        if n != pn or round(S, 3) != pS or round(calm, 3) != pc:
            raise SystemExit(f'{s}: not the values of Table 4 ({n}, {S:.4f}, {calm:.4f})')
        sd = sd_rows(M)
        for nm, v in zip(names, sd):
            rows.append({'set': s, 'predictor': nm, 'camera': camera(nm), 'eligible': not excluded(s, nm),
                         'verified_five': verified_five(nm), 'places': n, 'sd_place': f'{v:.5f}'})
        idx = g.integers(n, size=(B_MAIN, n))
        print(f'\n== {s}: {n} places, {len(place)} photos; c_place {c_place:.2f}, S {S:.3f}, steadier line {calm:.3f}, V {V:.5f}'
              + ('  [fewer than 10 places: too few to read]' if n < 10 else ''))
        res = {}
        for label, keep in (('camera unknown', lambda nm: camera(nm) == 'U'),
                            ('true camera', lambda nm: camera(nm) == 'K'),
                            ('verified five, camera unknown', lambda nm: camera(nm) == 'U' and verified_five(nm))):
            sel = [i for i, nm in enumerate(names) if keep(nm) and not excluded(s, nm)]
            if not sel:
                print(f'  {label}: no eligible predictor')
                continue
            R = len(sel)
            up = boot_upper(M[sel], idx, 1 - ALPHA / R)
            o = np.argsort(sd[sel])
            Bp, U = float(sd[sel][o[0]]), float(up.min())
            second = f'{names[sel[o[1]]]} {sd[sel][o[1]]:.3f}' if R > 1 else 'none'
            verdict = 'PASS' if U < S else 'no pass'
            if n < 10:
                verdict = 'too few places'
            res[label] = (Bp, U, R)
            print(f'  {label}: {R} eligible; smallest SD {Bp:.3f} ({names[sel[o[0]]]}); second {second}; '
                  f'upper 95% end U {U:.3f} (from {names[sel[int(up.argmin())]]}); '
                  f'truth can give at most {min(Bp * Bp / V, c_place):.2f} (point) / {min(U * U / V, c_place):.2f} (upper end) '
                  f'of c_place {c_place:.2f}; U < S? {verdict}')
        summary[s] = (S, c_place, V, res)
        if s in HEADLINE:
            sel = [i for i, nm in enumerate(names) if camera(nm) == 'U' and not excluded(s, nm)]
            R = len(sel)
            Ms = M[sel]
            # null control
            if abs(sd_rows(Ms - 0.0).min() - res['camera unknown'][0]) > 1e-15:
                raise SystemExit(f'{s}: null control failed')
            cover = 0
            for k in range(N_PLANT):
                d = g.normal(0, S, size=n)
                cidx = g.integers(n, size=(B_CTRL, n))
                Uk = float(boot_upper(Ms - d, cidx, 1 - ALPHA / R).min())
                ok = Uk >= d.std()
                cover += ok
                ctrl_rows.append({'set': s, 'plant': k, 'planted_sd': f'{d.std():.5f}', 'U': f'{Uk:.5f}', 'covered': int(ok)})
            summary[s] = summary[s] + (cover,)
            print(f'  positive control (200 plants of a shared truth error with SD S = {S:.3f}): U >= planted SD in {cover} of 200 '
                  f'-> {"control passes" if cover >= 190 else "CONTROL FAILS: bound not reliable"}; null control (no plant) reproduces the point exactly')
    with open(os.path.join(HERE, 'per_run_sd.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, 'controls.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ctrl_rows[0]))
        w.writeheader()
        w.writerows(ctrl_rows)
    print('\n== Marks (headline: camera unknown)')
    for s in HEADLINE:
        S, cp, V, res, cover = summary[s]
        Bp, U, R = res['camera unknown']
        if PRINTED[s][0] < 10:
            mark = 'too few places to read'
        elif cover < 190:
            mark = 'bound not reliable (control failed)'
        else:
            mark = f'PASS: a truth error unrelated to the runs can give at most {U * U / V:.2f} of c_place {cp:.2f}' if U < S else \
                f'no pass: U {U:.3f} >= S {S:.3f}'
        print(f'  {s}: {mark}')
    dd, ny = summary['DDAD'][3]['camera unknown'][1] >= summary['DDAD'][0], summary['NYUv2'][3]['camera unknown'][1] >= summary['NYUv2'][0]
    print(f'KILL (U >= S on both DDAD and NYUv2, camera unknown): {"YES" if dd and ny else "no"}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
