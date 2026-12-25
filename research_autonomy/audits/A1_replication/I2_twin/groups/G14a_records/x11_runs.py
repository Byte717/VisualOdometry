"""Recount the S5 grouped-training try (X11 stage 2) from per-run rows.

Rows: iLab iLab:vo/results/x11/stage2/{ordinary,target,tune,edges}.1.jsonl,
copied to raw/ (sha256 equal to experiments/X11_multilevel/stage2_results/ROWS.sha256).
Method from experiments/X11_multilevel/SPEC.md section 9 (pre-run), read for the definition of
'within .3 points of ordinary training':
  T_A = mean over seeds 1-4 of the best dev-A accuracy of the OR setting (batch, rate, tau) with
        the highest mean dev-A accuracy, minus 0.3 points.
  A run 'holds' the target if its dev-A accuracy is >= T_A at two scorings in a row
  (SPEC 3: 'work to target = first crossing at two scorings in a row').
devA in each curve point holds three values, one per averaging time tau = 30, 100, 300 u.
Primary: a run counts if it holds T_A with at least one tau (each arm chooses its tau with its
setting). Alternatives: max accuracy >= T_A (no 'two in a row'); tau fixed to each tau.
"""


def main(argc: int, *argv: str) -> int:
    import json
    import os
    import collections
    import numpy as np

    root, bundle, out_dir = argv[1:4]
    here = os.path.join(out_dir, 'work')
    raw = os.path.join(bundle, 'G14a_records', 'raw')
    runs = []
    for p in ['ordinary', 'target', 'tune', 'edges']:
        for l in open(os.path.join(raw, f'x11_{p}.1.jsonl')):
            if l.strip():
                r = json.loads(l)
                r['_part'] = p
                runs.append(r)

    def devA(r, t):
        return [(pt['u'], pt['devA'][t]) for pt in r['curve'] if pt.get('devA') is not None]

    def best(r, t):
        return max(a for u, a in devA(r, t))

    def holds(r, T, t, two=True, budget=None):
        c = devA(r, t)
        if budget is not None:
            c = [(u, a) for u, a in c if u <= budget + 1e-9]
        for k in range(len(c)):
            if c[k][1] >= T and (not two or (k + 1 < len(c) and c[k + 1][1] >= T)):
                return True
        return False

    OR = [r for r in runs if r['arm'] == 'OR']
    sett = collections.defaultdict(dict)
    for r in OR:
        sett[(r['batch'], r['rate'])][r['seed']] = r
    cand = []
    for (b, lr), d in sett.items():
        if all(s in d for s in (1, 2, 3, 4)):
            for t in range(3):
                m = float(np.mean([best(d[s], t) for s in (1, 2, 3, 4)]))
                cand.append((m, b, lr, t))
    cand.sort(reverse=True)
    mbest, b, lr, t = cand[0]
    T_A = mbest - 0.003
    out = {'n_runs_by_arm': dict(collections.Counter(r['arm'] for r in runs)),
           'OR_settings_with_4_seeds': [(c[1], c[2], c[3], round(c[0], 5)) for c in cand[:6]],
           'best_setting': {'batch': b, 'rate': lr, 'tau_index': t, 'mean_best_devA': mbest},
           'T_A': T_A}
    grouped = [r for r in runs if r['arm'] in ('CP', 'R1', 'LY')]
    out['grouped_runs'] = len(grouped)
    out['grouped_by_arm'] = dict(collections.Counter(r['arm'] for r in grouped))

    def count(rs, **kw):
        n_any = sum(any(holds(r, T_A, tt, **kw) for tt in range(3)) for r in rs)
        per_tau = [sum(holds(r, T_A, tt, **kw) for r in rs) for tt in range(3)]
        return n_any, per_tau

    for label, kw in [('two_in_a_row', {}), ('single_crossing', {'two': False})]:
        res = {}
        for arm in ['OR', 'CP', 'R1', 'LY', 'LS']:
            rs = [r for r in runs if r['arm'] == arm]
            res[arm] = {'n': len(rs), 'held_any_tau': count(rs, **kw)[0], 'held_per_tau': count(rs, **kw)[1]}
        res['grouped_total_held_any_tau'] = sum(res[a]['held_any_tau'] for a in ('CP', 'R1', 'LY'))
        out[label] = res
    # best accuracy of grouped runs relative to T_A (diagnostic)
    out['grouped_max_best_devA'] = max(max(best(r, tt) for tt in range(3)) for r in grouped)
    out['OR_budgets'] = sorted({r['budget'] for r in OR})
    out['grouped_budgets'] = sorted({round(r['budget'], 3) for r in grouped})
    with open(os.path.join(here, 'x11_out.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
