"""X19: blind recount of TB1, the bound on the place-to-place scatter of the measured depth's own error.
Written from reasonedIdeas/other_directions_checks/truth_bound/PREREG.md alone (sha256 985910bb...0472f02); readings fixed in RECOUNT_PLAN.md before the run.
Reads only: results/dimed_errors/errors_44runs.npz, experiments/X6_claim1/odds_exposed_errors.json.gz (the Table 4 file), experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz.
usage (from research_autonomy/): ~/.venvs/orin/bin/python -I experiments/X19_truth_bound_closeout/recount.py | tee experiments/X19_truth_bound_closeout/recount.out.txt
e = ln(predicted / measured depth), median over a photo; place mean = mean over a run's photos in a place; SD_r = population SD (ddof 0) of place means, places equal.
No model is run and no depth map is read (DEPTH_GUARD does not apply)."""
import csv
import gzip
import hashlib
import json
import os
import re
import resource
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.dirname(os.path.dirname(HERE))
NPZ = 'results/dimed_errors/errors_44runs.npz'
T4 = 'experiments/X6_claim1/odds_exposed_errors.json.gz'
G1 = {'ZEDD': 'experiments/R2/gate1_records/zedd.jsonl.gz', 'RELLIS-3D': 'experiments/R2/gate1_records/rellis.jsonl.gz', 'FIORD': 'experiments/R2/gate1_records/fiord.jsonl.gz'}
SEED, NBOOT, NPLANT, NPLANTBOOT = 20261224, 20000, 200, 2000

# Table 4 as printed in code/paper_numbers_3.out.txt, section A: places, c, c_place, truth scatter S, scatter of the calmer (steadier) line
PRINTED = {'iBims-1': (100, '.69', '.73', '.129', '.113'), 'DDAD': (50, '.61', '.49', '.034', '.044'), 'HAMMER': (7, '.60', '.77', '.149', '.165'), 'FIORD': (4, '.60', '.41', '.076', '.056'), 'ZEDD': (46, '.55', '.71', '.286', '.335'),
           'NYUv2': (157, '.40', '.77', '.053', '.059'), 'DIODE': (20, '.30', '.14', '.047', '.085'), 'ETH3D': (10, '.09', '.20', '.041', '.075'), 'RELLIS-3D': (20, '-.24', '.35', '.039', '.052'), 'KITTI': (28, '-.32', '.69', '.046', '.041')}
SETS = ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD', 'DIODE', 'ETH3D', 'RELLIS-3D', 'FIORD']
HEADLINE = ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD']
DIMED, GATE = ('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER'), ('ZEDD', 'RELLIS-3D', 'FIORD')
FIVE = ('MoGe-2', 'MetricAnything', 'FoundationGeo', 'UniDepthV2', 'UniK3D')
EXCLUDED = {'DDAD': {'DepthVLM', 'Metric3D v2', 'DA3-metric', 'MetricAnything'}, 'KITTI': {'MetricAnything'}, 'ETH3D': {'UniDepthV2'}}      # PREREG, "Eligibility"
COMBOS = {'MoGe line': ('moge2', 'metricanything_pointmap'), 'Uni line': ('unidepth_v2', 'unik3d'), 'four-model average': ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d')}
TRUE_CAMERA_WITHOUT_SUFFIX = ('metric3d_v2', 'metricanything_depthmap')       # "Folder trap", LINES_RESULT.md
GROUPS = ('camera unknown', 'true camera', 'verified five, pooled', 'verified five, camera unknown', 'verified five, true camera')

t = lambda x, n=3: re.sub(r'^(-?)0\.', r'\1.', f'{x:.{n}f}')


def family(name):
    for pre, f in (('da3_metric', 'DA3-metric'), ('depthpro2', 'Depth Pro 2'), ('depth_pro', 'Depth Pro'), ('depthvlm', 'DepthVLM'), ('foundationgeo', 'FoundationGeo'), ('metric3d_v2', 'Metric3D v2'),
                   ('metricanything', 'MetricAnything'), ('moge2', 'MoGe-2'), ('moge3', 'MoGe-3'), ('unidepth_v2', 'UniDepthV2'), ('unik3d', 'UniK3D')):
        if name.startswith(pre): return f
    raise SystemExit(f'no family for {name}')


def sha(path):
    return hashlib.sha256(open(f'{RA}/{path}', 'rb').read()).hexdigest()


def place_means(E, inv, cnt):
    """E: predictors x photos; returns predictors x places, photos equal within a place."""
    return np.stack([np.bincount(inv, weights=e) / cnt for e in E])


def sd(M):
    return M.std(axis=-1)          # ddof 0, places equal


def boot_q(M, idx, level):
    """Per predictor: the `level` quantile of SD over redraws of places (idx: redraws x places)."""
    return np.array([np.quantile(sd(m[idx]), level) for m in M])


def load():
    Z = np.load(f'{RA}/{NPZ}', allow_pickle=False); E, runs, ds = Z['E'], [str(r) for r in Z['runs']], Z['ds']
    J = json.load(gzip.open(f'{RA}/{T4}', 'rt')); models, T = J['models'], J['sets']
    if models[:5] != ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo']: raise SystemExit(f'Table 4 file: models {models}')
    data, checks = {}, []
    for s in SETS:
        e4, place = np.array(T[s]['e'], float), np.array(T[s]['place'])
        P = {}          # name -> (errors per photo, camera, families, kind)
        if s in DIMED:
            rows = np.where(ds == s)[0]
            if len(rows) != e4.shape[1]: raise SystemExit(f'{s}: {len(rows)} npz rows against {e4.shape[1]} in the Table 4 file')
            for i, m in enumerate(models[:5]):
                d = float(np.max(np.abs(E[rows, runs.index(m)] - e4[i]))); checks.append((s, m, d))
                if d > 1e-6: raise SystemExit(f'POSITIVE CONTROL FAILED: {s} {m}: npz against Table 4 file differs by {d:.2e}')
            for j, r in enumerate(runs):
                cam = 'K' if (r.endswith('_withK') or r in TRUE_CAMERA_WITHOUT_SUFFIX) else 'U'
                P[r] = (E[rows, j], cam, {family(r)}, 'run')
        else:
            G = {}
            for rec in map(json.loads, gzip.open(f'{RA}/{G1[s]}', 'rt')): G.setdefault(rec['arm'], {})[rec['id']] = rec['e_med']
            ids, vals = np.array(list(G['moge2/U'])), np.array(list(G['moge2/U'].values()))
            order = []
            for x in e4[0]:
                k = np.where(np.abs(vals - x) <= 1e-6)[0]
                if len(k) != 1: raise SystemExit(f'{s}: gate1 match by moge2/U fails ({len(k)} candidates)')
                order.append(ids[k[0]])
            if len(set(order)) != len(order) or len(order) != len(ids): raise SystemExit(f'{s}: gate1 match not one to one')
            for i, m in enumerate(models[:5]):
                d = float(np.max(np.abs(np.array([G[f'{m}/U'][x] for x in order]) - e4[i]))); checks.append((s, m + '/U', d))
                if d > 1e-6: raise SystemExit(f'{s}: gate1 {m}/U against Table 4 file differs by {d:.2e}')
            for m in models[:5]:
                for c in 'UK': P[f'{m}/{c}'] = (np.array([G[f'{m}/{c}'][x] for x in order], float), c, {family(m)}, 'run')
        for name, mem in COMBOS.items():
            P[name] = (e4[[models.index(m) for m in mem]].mean(0), 'U', {family(m) for m in mem}, 'combination')
        data[s] = (e4, place, P)
    return data, checks, runs


def groups_of(name, cam, fams, kind):
    five = fams <= set(FIVE)
    g = ['camera unknown' if cam == 'U' else 'true camera']
    if five: g += ['verified five, pooled', 'verified five, camera unknown' if cam == 'U' else 'verified five, true camera']
    return g


def bound(M, names, n, level_R=None, nboot=NBOOT, seed=SEED):
    """B, its run, second, U, its run, per-run quantiles. Fresh generator per call."""
    R = len(names); g = np.random.default_rng(seed); idx = g.integers(n, size=(nboot, n)); level = 1 - .05 / (level_R or R)
    s, q = sd(M), boot_q(M, idx, level); o = np.argsort(s, kind='stable')
    return dict(R=R, level=level, B=float(s[o[0]]), B_run=names[o[0]], second=float(s[o[1]]) if R > 1 else float('nan'), second_run=names[o[1]] if R > 1 else '',
                U=float(q.min()), U_run=names[int(np.argmin(q))], sd=s, q=q)


def main(argc: int, *argv: str) -> int:
    t0 = time.time()
    print('X19 BLIND RECOUNT OF TB1 (truth bound), from PREREG.md alone. Run', time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    for p in (NPZ, T4, *G1.values()): print(f'input {p} sha256 {sha(p)}')
    data, checks, runs = load()

    print('\nPOSITIVE CONTROL 1: Table 4 (paper_numbers_3.out.txt section A): places, c, c_place, S, steadier line')
    fail = []
    for s in SETS:
        e4, place, P = data[s]; u, inv = np.unique(place, return_inverse=True)
        a, b = np.array([[e4[:2, place == j].mean(), e4[2:4, place == j].mean()] for j in u]).T; x, y = a - a.mean(), b - b.mean()
        c, cp, S, calm = 2 * np.mean(a * b) / (np.mean(a * a) + np.mean(b * b)), 2 * np.mean(x * y) / (np.mean(x * x) + np.mean(y * y)), float(np.sqrt(max(np.mean(x * y), 0))), float(min(a.std(), b.std()))
        got, want = (len(u), t(c, 2), t(cp, 2), t(S), t(calm)), PRINTED[s]
        print(f'{s}: places {got[0]} c {got[1]} c_place {got[2]} S {got[3]} steadier {got[4]} | printed {want} | {"same" if got == want else "DIFFERENT"}'); fail += [s] * (got != want)
    print('npz columns against Table 4 file, DIMED sets, largest |difference|: ' + f'{max(d for s, m, d in checks if s in DIMED):.1e}' + '; gate1 /U arms against Table 4 file after the match: ' + f'{max(d for s, m, d in checks if s in GATE):.1e}')
    if fail: raise SystemExit(f'POSITIVE CONTROL FAILED on {fail}: stop')
    print('POSITIVE CONTROL 1 PASSED: all ten sets as printed; DIMED rows within 1e-6; gate1 match one to one within 1e-6')

    rows, res, PM = [], {}, {}
    for s in SETS:
        e4, place, P = data[s]; u, inv = np.unique(place, return_inverse=True); cnt = np.bincount(inv).astype(float); n = len(u)
        a, b = place_means(np.stack([e4[:2].mean(0), e4[2:4].mean(0)]), inv, cnt); x, y = a - a.mean(), b - b.mean()
        cov, V = float(np.mean(x * y)), float((np.mean(x * x) + np.mean(y * y)) / 2); S = float(np.sqrt(max(cov, 0))); cpl = cov / V
        names = list(P); M = place_means(np.stack([P[k][0] for k in names]), inv, cnt)
        PM[s] = (names, M, inv, cnt, n, S, V, cpl)
        for gname in GROUPS:
            el = [i for i, k in enumerate(names) if gname in groups_of(k, *P[k][1:]) and not (P[k][2] & EXCLUDED.get(s, set()))]
            r = bound(M[el], [names[i] for i in el], n); r.update(S=S, V=V, c_place=cpl, n=n, members=[names[i] for i in el]); res[s, gname] = r
            for i in range(len(names)):
                k = names[i]
                if gname in groups_of(k, *P[k][1:]):
                    ex = P[k][2] & EXCLUDED.get(s, set()); j = el.index(i) if i in el else None
                    rows.append([s, gname, k, '+'.join(sorted(P[k][2])), P[k][1], P[k][3], 'no' if ex else 'yes', '; '.join(sorted(ex)), n, r['R'] if j is not None else '', f'{float(sd(M[i])):.10f}', f'{r["q"][j]:.10f}' if j is not None else ''])

    print('\nBOUND PER SET AND GROUP. B = smallest SD_r over eligible predictors; U = smallest per-run (1 - .05/R) quantile of SD_r over 20,000 redraws of places (seed 20261224)')
    print('set (places) | group | R eligible | B (run) | second (run) | U (run) | S | B^2/V | U^2/V | c_place | mark')
    marks = {}
    for s in SETS:
        for gname in GROUPS:
            r = res[s, gname]; few = r['n'] < 10
            mark = 'too few places to read' if few else ('PASS' if r['U'] < r['S'] else 'no pass')
            if gname == 'camera unknown': marks[s] = mark
            print(f'{s} ({r["n"]}) | {gname} | {r["R"]} | {t(r["B"])} ({r["B_run"]}) | {t(r["second"])} ({r["second_run"]}) | {t(r["U"])} ({r["U_run"]}) | {t(r["S"])} | {t(r["B"]**2 / r["V"], 2)} | {t(r["U"]**2 / r["V"], 2)} | {t(r["c_place"], 2)} | {mark}'
                  + (f': a truth error unrelated to the runs can give at most {t(r["U"]**2 / r["V"], 2)} of c_place {t(r["c_place"], 2)}' if mark == 'PASS' else ''))
    print('\nMARKS, headline = camera unknown:')
    for s in SETS: print(f'  {s}{" (headline set)" if s in HEADLINE else " (not a headline set: place part not above 0)"}: {marks[s]}')
    kill = all(res[s, 'camera unknown']['U'] >= res[s, 'camera unknown']['S'] for s in ('DDAD', 'NYUv2'))
    print(f'KILL (U >= S on both DDAD and NYUv2, camera unknown): {"YES, the KILL holds" if kill else "no"} (DDAD U {t(res["DDAD", "camera unknown"]["U"])} S {t(res["DDAD", "camera unknown"]["S"])}; NYUv2 U {t(res["NYUv2", "camera unknown"]["U"])} S {t(res["NYUv2", "camera unknown"]["S"])})')
    print('eligible members, camera unknown:'); [print(f'  {s}: {", ".join(res[s, "camera unknown"]["members"])}') for s in SETS]

    print(f'\nPOSITIVE CONTROL 2 (PREREG): {NPLANT} plants per headline set, delta_j ~ N(0, S^2) per place subtracted from every photo error of every eligible camera-unknown predictor; U recomputed with {NPLANTBOOT} redraws; pass if U >= SD(delta). Null: delta = 0 reproduces B exactly.')
    crow = []
    for s in HEADLINE:
        names, M0, inv, cnt, n, S, V, cpl = PM[s]; e4, place, P = data[s]; r = res[s, 'camera unknown']; el = [names.index(k) for k in r['members']]
        E = np.stack([P[names[i]][0] for i in el]); g = np.random.default_rng(SEED + 1); level = 1 - .05 / len(el)
        Mn = place_means(E - np.zeros(n)[inv], inv, cnt); Bn = float(sd(Mn).min()); null_ok = Bn == r['B']
        ok = 0
        for k in range(NPLANT):
            d = g.normal(0, S, n); idx = g.integers(n, size=(NPLANTBOOT, n)); Mp = place_means(E - d[inv], inv, cnt)
            U = float(boot_q(Mp, idx, level).min()); sdd = float(d.std()); p = U >= sdd; ok += p
            crow.append([s, k, f'{sdd:.10f}', f'{U:.10f}', f'{float(sd(Mp).min()):.10f}', int(p)])
        print(f'{s}: plants passed {ok} of {NPLANT} ({"control passes" if ok >= 190 else "CONTROL FAILS: bound not reliable"}); null control {"exact" if null_ok else "NOT EXACT"} (B {Bn!r} against {r["B"]!r})')

    print('\nDESCRIBED AFTERWARDS, NOT REGISTERED (asked for in the team lead\'s brief, which was written after TB1 had run)')
    print('1. Least correlation rho between the steadiest run\'s place error g and the truth error t (e = g - t) needed for the truth alone to give all of c_place: rho >= sqrt(1 - U^2/S^2); with B in brackets. "none" where U >= S.')
    for s in SETS:
        txt = []
        for gname in ('camera unknown', 'true camera'):
            r = res[s, gname]; f = lambda v: t(np.sqrt(1 - v * v / r['S'] ** 2), 2) if v < r['S'] else 'none'
            txt.append(f'{gname}: {f(r["U"])} ({f(r["B"])})')
        print(f'  {s} ({res[s, "camera unknown"]["n"]}): ' + '; '.join(txt))
    print('2. Families dropped (all their runs and every combination holding them); R and the Bonferroni level recomputed; fresh generator, seed 20261224')
    for s, gnames, drop in (('DDAD', ('camera unknown', 'true camera'), {'UniDepthV2', 'UniK3D'}), ('KITTI', ('camera unknown', 'true camera'), {'UniDepthV2', 'UniK3D'}), ('NYUv2', ('true camera',), {'DepthVLM'})):
        names, M, inv, cnt, n, S, V, cpl = PM[s]; e4, place, P = data[s]
        for gname in gnames:
            keep = [k for k in res[s, gname]['members'] if not (P[k][2] & drop)]; r = bound(M[[names.index(k) for k in keep]], keep, n)
            print(f'  {s}, {gname}, without {" and ".join(sorted(drop))}: R {r["R"]} (was {res[s, gname]["R"]}); B {t(r["B"])} ({r["B_run"]}); U {t(r["U"])} ({r["U_run"]}); S {t(S)}; U^2/V {t(r["U"]**2 / V, 2)} of c_place {t(cpl, 2)}; {"U < S" if r["U"] < S else "U >= S"}')

    with open(f'{HERE}/recount_per_run_sd.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['set', 'group', 'predictor', 'family', 'camera', 'kind', 'eligible', 'excluded_for', 'places', 'R', 'SD_r', 'upper_quantile']); w.writerows(rows)
    with open(f'{HERE}/recount_controls.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['set', 'plant', 'sd_delta', 'U', 'B', 'pass']); w.writerows(crow)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    print(f'\nwall {time.time() - t0:.1f} s; CPU {ru.ru_utime + ru.ru_stime:.1f} s; peak memory {ru.ru_maxrss / 2**20:.0f} MB; wrote recount_per_run_sd.csv ({len(rows)} rows) and recount_controls.csv ({len(crow)} rows)')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
