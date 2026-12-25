"""Reviewer (E2 round 1) read-only checks of results/e2_feedback.jsonl. Never trains, never reads test anew.

Usage: check_e2.py            independent recomputation of the primary verdicts and protocol checks
       check_e2.py repro      compare results/verify_E2_r1.jsonl with the builder's rows (same seeds)
"""
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'code'))
import common as C  # noqa: E402


def mlp_params(d, widths):
    dims = [d] + list(widths) + [1]
    return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def tci(d):
    from scipy import stats
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(len(d))
    q = stats.t.ppf(0.975, len(d) - 1)
    return m - q * se, m + q * se


def cells():
    rows = C.read_jsonl('e2_feedback')
    out = {}
    for d in [r for r in rows if r.get('phase') == 'done']:
        rr = [r for r in rows if r.get('run_id') == d['run_id']]
        ps = defaultdict(dict)
        for r in rr:
            if r['phase'] == 'final':
                ps[r['arm']][r['seed']] = r
        plan = [r for r in rr if r['phase'] == 'plan'][0]
        out[(d['task'], d['regime'])] = dict(done=d, rows=rr, ps=ps, plan=plan)
    return rows, out


def main(argc: int, *argv: str) -> int:
    if argc > 1 and argv[1] == 'repro':
        return repro()
    rows, cs = cells()
    # 1. test never read in tuning
    bad = [r for r in rows if r.get('phase') in ('tune', 'tune_base', 'select', 'cap') and any('te' in k for k in r if k.startswith('test'))]
    print('tune rows with test fields:', len(bad))
    for key, c in cs.items():
        task, regime = key
        d = 64 if task == 'digits2' else 20
        w = c['done']['width']
        roles = c['plan']['roles']
        ps = c['ps']
        var = c['done']['variant']
        print(f'\n=== {task}/{regime} w={w} roles={roles} variant={var}')
        # 2. params and equal-param rule
        P = {a: list(ps[a].values())[0]['params'] for a in ps}
        for role, v in roles.items():
            pv = P[f'plain@{v}']
            assert pv == mlp_params(d, [v]), (role, v, pv)
        tgt = {'plain_eqA': P['region'], 'plain_eq1': P['stack'], 'plain_eqH': P['hfeat'],
               'plain_pipeA': P[f'plain@{w}'] + 4 * w + P['region'], 'plain_pipeB': P[f'plain@{w}'] + P['stack']}
        for role, t in tgt.items():
            v = roles[role]
            ok = mlp_params(d, [v]) >= t and mlp_params(d, [v - 1]) < t
            print(f'  {role}: target {t} -> plain@{v} ({mlp_params(d, [v])}, +{100 * (mlp_params(d, [v]) / t - 1):.0f}%) smallest>=: {ok}')
        print('  params rec3_avg/rec1/stack:', P['rec3_avg'], P['rec1'], P['stack'], ' mlp3:', P['mlp3'], ' untied3:', P['untied3_last'])
        # 3. LR re-selection from tune rows
        tune = defaultdict(lambda: defaultdict(list))
        for r in c['rows']:
            if r['phase'] == 'tune':
                tune[r['arm']][r['lr']].append((r['val_acc'], r['val_loss']))
        sel = c['done']['sel']
        for arm, g in tune.items():
            cand = [(lr, np.mean([a for a, _ in v]), np.mean([l for _, l in v])) for lr, v in g.items()]
            best = min(cand, key=lambda t: (-t[1], t[2], t[0]))
            if best[0] != sel[arm]:
                print('  LR MISMATCH', arm, best, sel[arm])
            accs = sorted(cand, key=lambda t: -t[1])
            if len(accs) > 1 and abs(accs[0][1] - accs[1][1]) < 1e-9:
                print(f'  LR tie {arm}: {[(t[0], round(100 * t[1], 3), round(t[2], 4)) for t in cand]} -> {sel[arm]}')
            if sel[arm] == min(g) or sel[arm] == max(g):
                pass
        edge = {a: sel[a] for a in sel if sel[a] in (0.01, 0.1)}
        print('  arms at grid edge:', edge)
        # 4. variant selection
        for fam in ('rec3', 'untied3'):
            m = {}
            for v in ('_last', '_avg'):
                lr = sel[fam + v]
                m[fam + v] = (np.mean([a for a, _ in tune[fam + v][lr]]), np.mean([l for _, l in tune[fam + v][lr]]))
            pick = min(m, key=lambda k: (-m[k][0], m[k][1]))
            print(f'  variant {fam}: {dict((k, round(100 * v[0], 3)) for k, v in m.items())} -> {pick} (recorded {var[fam]})')
        # 5. primary comparisons
        A = {k: f'plain@{v}' for k, v in roles.items()}
        comps = [('H2a', 'region', A['plain_eqA']), ('H2a same-width', 'region', A['plain_w']),
                 ('H2a shuf', 'region', 'region_shuf'),
                 ('H2b', 'stack', A['plain_eq1']), ('H2b same-width', 'stack', A['plain_w']),
                 ('H2b pipe', 'stack', A['plain_pipeB']),
                 ('H2c', var['rec3'], A['plain_eq1']), ('H2c last', 'rec3_last', A['plain_eq1']),
                 ('H2c last vs same-width', 'rec3_last', A['plain_w']), ('H2c picked vs same-width', var['rec3'], A['plain_w']),
                 ('H2c vs rec1', var['rec3'], 'rec1'), ('sanity rec1 vs plain_w', 'rec1', A['plain_w'])]
        for name, a, b in comps:
            seeds = sorted(set(ps[a]) & set(ps[b]))
            dd = [100 * (ps[a][s]['test_acc'] - ps[b][s]['test_acc']) for s in seeds]
            dv = [100 * (ps[a][s]['val_acc'] - ps[b][s]['val_acc']) for s in seeds]
            ci, cv = C.paired_ci(dd), C.paired_ci(dv)
            lo, hi = tci(dd)
            print(f'  {name:26s} {a:>10s} - {b:<9s} test {ci["mean"]:+.2f} [{ci["lo"]:+.2f},{ci["hi"]:+.2f}] '
                  f'{ci["wins"]}/{ci["n"]} {verdict(ci):7s} | t-CI [{lo:+.2f},{hi:+.2f}] | val {cv["mean"]:+.2f} [{cv["lo"]:+.2f},{cv["hi"]:+.2f}] '
                  f'| means {100 * np.mean([ps[a][s]["test_acc"] for s in seeds]):.2f} vs {100 * np.mean([ps[b][s]["test_acc"] for s in seeds]):.2f}')
        # 6. pass1 vs pass3 val acc in final runs
        for arm in ('rec3_last', 'rec3_avg'):
            pp = np.array([ps[arm][s]['val_acc_per_pass'] for s in sorted(ps[arm])])
            nf = [s for s in sorted(ps[arm]) if not ps[arm][s]['finite']]
            print(f'  {arm}: per-seed |pass1-pass3| max {np.abs(pp[:, 0] - pp[:, 2]).max():.4f}; non-finite seeds {nf}')
        # 7. dead-net diagnostic: base and region sizes
        fb = [r for r in c['rows'] if r['phase'] == 'final_base']
        print('  base dead units mean', np.mean([r['base_dead_units_tr'] for r in fb]),
              'min region share', round(float(np.min([min(r['region_sizes_tr']) / sum(r['region_sizes_tr']) for r in fb])), 3))
    # 8. diag rows of follow-up 1
    dg = [r for r in C.read_jsonl('e2_followup') if r.get('phase') == 'diag']
    print('\nfollow-up diag rows:', len(dg), 'non-finite:', sum(1 for r in dg if not r['finite']),
          'max sign_change_1to3:', max(r['sign_change_1to3'] for r in dg))
    for r in dg:
        if not r['finite'] or r['sign_change_1to3'] > 0:
            print('  ', r['task'], r['regime'], r['arm'], r['seed'], r['finite'], r['sign_change_1to3'])
    return 0


def repro():
    _, cs = cells()
    v = C.read_jsonl('verify_E2_r1')
    vdone = {(r['task'], r['regime']): r for r in v if r.get('phase') == 'done'}
    n_cmp, n_exact, worst = 0, 0, 0.0
    for key, d in vdone.items():
        b = cs[key]
        print(f'\n=== {key} sel equal: {d["sel"] == b["done"]["sel"]}  variant equal: {d["variant"] == b["done"]["variant"]}')
        if d['sel'] != b['done']['sel']:
            for a in d['sel']:
                if d['sel'][a] != b['done']['sel'].get(a):
                    print('   sel differs', a, d['sel'][a], b['done']['sel'].get(a))
        vr = [r for r in v if r.get('run_id') == d['run_id']]
        # tuning rows
        bt = {(r['arm'], r['lr'], r['seed']): r for r in b['rows'] if r['phase'] == 'tune'}
        for r in vr:
            if r['phase'] == 'tune':
                o = bt[(r['arm'], r['lr'], r['seed'])]
                for k in ('val_acc', 'val_loss'):
                    x, y = r[k], o[k]
                    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
                        continue
                    n_cmp += 1
                    n_exact += int(x == y)
                    worst = max(worst, abs(x - y))
        for r in vr:
            if r['phase'] == 'final':
                o = b['ps'][r['arm']][r['seed']]
                diffs = {}
                for k in ('val_acc', 'test_acc', 'val_loss', 'test_loss', 'params'):
                    x, y = r[k], o[k]
                    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
                        continue
                    n_cmp += 1
                    n_exact += int(x == y)
                    worst = max(worst, abs(x - y))
                    if x != y:
                        diffs[k] = (x, y)
                print(f'  {r["arm"]:13s} seed {r["seed"]} test {100 * r["test_acc"]:.2f} (builder {100 * o["test_acc"]:.2f})'
                      + (f' DIFF {diffs}' if diffs else ' identical'))
        vb = {r['seed']: r for r in vr if r['phase'] == 'final_base'}
        bb = {r['seed']: r for r in b['rows'] if r['phase'] == 'final_base'}
        for s, r in vb.items():
            same = all(r[k] == bb[s][k] for k in r if k not in ('t', 'code', 'run_id'))
            print(f'  final_base seed {s} diagnostics identical: {same}')
    print(f'\ncompared {n_cmp} numbers, exactly equal {n_exact}, worst abs diff {worst:.3g}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
