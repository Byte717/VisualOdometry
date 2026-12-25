"""E1 analysis: tables, paired CIs and verdicts from results/e1_final.jsonl (+ e1_select, e1_parts).

Prints markdown to stdout; writes results/e1_summary.json and figures/e1_c_vs_merge.png (+ .json data).
Accuracies are fractions in the files; tables show percentage points.
"""
import json
import os

import numpy as np

import common as C
import e1_lib as L

TASKS = ('planted', 'global', 'digits2')
REGIMES = ('under', 'cap')
FINAL_SEEDS = tuple(range(10))


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt_ci(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}]"


def latest(rows, keyf):
    out = {}
    for r in rows:
        out[keyf(r)] = r
    return out


def compact(pre):
    """One matrix per (task, regime): rows = partitions, columns = merge x R; cell = test mean / val mean."""
    fin = latest(C.read_jsonl(f'{pre}_final'), lambda r: (r['task'], r['regime'], r['arm'], r['seed']))
    cols = [(m, R) for m in ('avg', 'sum', 'lam', 'fisher', 'disjoint') for R in (1, 5)] + [('route', 1), ('softmix', 1)]
    for task in TASKS:
        for regime in REGIMES:
            seeds = sorted({k[3] for k in fin if k[:2] == (task, regime)})
            if not seeds:
                continue

            def mean(arm, f):
                v = [fin[(task, regime, arm, s)][f] for s in seeds if (task, regime, arm, s) in fin]
                return 100 * float(np.mean(v)) if len(v) == len(seeds) else None

            base_t = 100 * np.mean([fin[(task, regime, 'dp', s)]['base_test_acc'] for s in seeds])
            print(f'#### {task} / {regime}: final seeds {seeds[0]}-{seeds[-1]}; cell = test mean / val mean / (test - base test), %; NOT for picking')
            print()
            print(f"base {100 * np.mean([fin[(task, regime, 'dp', s)]['base_test_acc'] for s in seeds]):.2f} / "
                  f"{100 * np.mean([fin[(task, regime, 'dp', s)]['base_val_acc'] for s in seeds]):.2f}; "
                  f"dp {mean('dp', 'test_acc'):.2f} / {mean('dp', 'val_acc'):.2f}; "
                  f"serial {mean('serial', 'test_acc'):.2f} / {mean('serial', 'val_acc'):.2f}")
            print()
            print('| partition | ' + ' | '.join(f'{m} R{R}' for m, R in cols) + ' |')
            print('|---|' + '---|' * len(cols))
            for p in L.PARTS + L.EXTRA_PARTS:
                cells = []
                for m, R in cols:
                    a = f'{p}|{m}|R{R}'
                    t, v = mean(a, 'test_acc'), mean(a, 'val_acc')
                    cells.append('-' if t is None else f'{t:.1f} / {v:.1f} / {t - base_t:+.1f}')
                if all(c == '-' for c in cells):
                    continue
                tag = ' (expl.)' if p in L.EXTRA_PARTS else ''
                print(f'| {p}{tag} | ' + ' | '.join(cells) + ' |')
            print()
    return 0


def main(argc: int, *argv: str) -> int:
    pre = argv[1] if argc > 1 else 'e1'  # 'e1' (pre-registered) or 'e1x' (exploratory LR-grid extension)
    if argc > 2 and argv[2] == 'compact':
        return compact(pre)
    fin = latest(C.read_jsonl(f'{pre}_final'), lambda r: (r['task'], r['regime'], r['arm'], r['seed']))
    sel = C.read_jsonl(f'{pre}_select')
    picks = latest([r for r in sel if r['kind'] == 'picks'], lambda r: (r['task'], r['regime']))
    lrsel = latest([r for r in sel if r['kind'] == 'lr'], lambda r: (r['task'], r['regime'], r['arm']))
    parts = latest([r for r in C.read_jsonl(f'{pre}_parts') if r['phase'] == 'final'],
                   lambda r: (r['task'], r['regime'], r['partition'], r['seed']))
    summary = {}
    fig_data = {}
    P = []

    def pr(s=''):
        P.append(s)

    for task in TASKS:
        for regime in REGIMES:
            tr = (task, regime)
            arms = sorted({k[2] for k in fin if k[:2] == tr})
            if not arms:
                continue
            seeds = sorted({k[3] for k in fin if k[:2] == tr})

            def vec(arm, field):
                return np.array([fin[(task, regime, arm, s)][field] for s in seeds], dtype=float)

            r0 = fin[(task, regime, arms[0], seeds[0])]
            base_te = np.array([fin[(task, regime, arms[0], s)]['base_test_acc'] for s in seeds])
            base_va = np.array([fin[(task, regime, arms[0], s)]['base_val_acc'] for s in seeds])
            dp_te = vec('dp', 'test_acc')
            S = {'seeds': seeds, 'widths': r0['widths'], 'base_test': float(base_te.mean()),
                 'base_val': float(base_va.mean()), 'arms': {}}
            pr(f'### {task} / {regime} (widths {r0["widths"]}, final seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})')
            pr()
            pr(f'Base model: val {100 * base_va.mean():.2f}, test {100 * base_te.mean():.2f} (mean over seeds).')
            pr()
            pr('| arm | lr | comm rounds | params x | tune val | final val | final test | test - base | test - dp [95% CI] |')
            pr('|---|---|---|---|---|---|---|---|---|')
            order = ['dp', 'serial'] + [a for a in arms if a not in ('dp', 'serial')]
            for a in order:
                if (task, regime, a, seeds[0]) not in fin:
                    continue
                te, va = vec(a, 'test_acc'), vec(a, 'val_acc')
                rr = fin[(task, regime, a, seeds[0])]
                d = 100 * (te - dp_te)
                ci = C.paired_ci(d)
                imp = 100 * (te - base_te)
                tv = lrsel.get((task, regime, a), {}).get('tune_val_acc', float('nan'))
                S['arms'][a] = {'lr': rr['lr'], 'test': float(te.mean()), 'val': float(va.mean()), 'tune_val': tv,
                                'vs_dp': ci, 'vs_base_mean': float(imp.mean()), 'comm_rounds': rr['comm_rounds'],
                                'param_factor': rr['param_factor']}
                tag = ' (exploratory)' if a.split('|')[0] in L.EXTRA_PARTS else ''
                pr(f"| {a}{tag} | {rr['lr']} | {rr['comm_rounds']} | {rr['param_factor']} | {100 * tv:.2f} | "
                   f"{100 * va.mean():.2f} | {100 * te.mean():.2f} | {imp.mean():+.2f} | "
                   f"{fmt_ci(ci) if a != 'dp' else '-'} |")
            pr()
            # hypotheses
            pk = picks[tr]['picks']
            H = {}
            for h, a, ref in (('H1.1', pk['H1.1'], 'dp'), ('H1.2', pk['H1.2'], pk['H1.2_ref']),
                              ('H1.3 route', pk['H1.3_route'], 'dp'), ('H1.3 softmix', pk['H1.3_softmix'], 'dp')):
                d = 100 * (vec(a, 'test_acc') - vec(ref, 'test_acc'))
                ci = C.paired_ci(d)
                H[h] = {'arm': a, 'ref': ref, 'ci': ci, 'verdict': verdict(ci),
                        'arm_test': float(vec(a, 'test_acc').mean()), 'ref_test': float(vec(ref, 'test_acc').mean())}
            # post-hoc reading of H1.1 restricted to probe partitions (random excluded), picked the same way
            cand = [a for (t_, r_, a), v in lrsel.items() if (t_, r_) == tr and '|' in a
                    and a.split('|')[0] in L.PARTS and a.split('|')[0] != 'random'
                    and a.split('|')[1] in ('avg', 'sum', 'lam', 'fisher', 'disjoint')]
            probe_best = max(cand, key=lambda a: (lrsel[(task, regime, a)]['tune_val_acc'],
                                                  -lrsel[(task, regime, a)]['tune_val_loss']))
            # context comparisons (not hypotheses)
            for h, a, ref in (('H1.1 probe-only (post-hoc)', probe_best, 'dp'),
                              ('serial vs dp', 'serial', 'dp'), ('localsgd vs dp', 'random|avg|R5', 'dp')):
                d = 100 * (vec(a, 'test_acc') - vec(ref, 'test_acc'))
                ci = C.paired_ci(d)
                H[h] = {'arm': a, 'ref': ref, 'ci': ci, 'verdict': '(context)',
                        'arm_test': float(vec(a, 'test_acc').mean()), 'ref_test': float(vec(ref, 'test_acc').mean())}
            S['hyp'] = H
            pr('| test | arm (picked on val, tuning seeds) | reference | arm test | ref test | diff, points [95% CI] | wins/losses | verdict |')
            pr('|---|---|---|---|---|---|---|---|')
            for h, v in H.items():
                pr(f"| {h} | {v['arm']} | {v['ref']} | {100 * v['arm_test']:.2f} | {100 * v['ref_test']:.2f} | "
                   f"{fmt_ci(v['ci'])} | {v['ci']['wins']}/{v['ci']['losses']} | {v['verdict']} |")
            pr()
            # partitions diagnostics + H1.4
            pr('| partition | shard sizes (mean over seeds, sorted) | min shard % | shards < 5% (count) | pos. fraction range | c_norm | NMI with g | router val agree |')
            pr('|---|---|---|---|---|---|---|---|')
            cs, lams, accs_sum, accs_avg, accs_lam = [], [], [], [], []
            fd = []
            for p in L.PARTS + L.EXTRA_PARTS:
                rows = [parts.get((task, regime, p, s)) for s in seeds]
                if any(r is None for r in rows):
                    continue
                sz = np.mean([sorted(r['shard_sizes']) for r in rows], 0)
                ntr = sum(rows[0]['shard_sizes'])
                small = sum(sum(r['small_shards']) for r in rows)
                pf = [x for r in rows for x in r['pos_frac'] if x is not None]
                cn = np.mean([r['c_norm'] for r in rows])
                nm = [r['nmi_with_g'] for r in rows if 'nmi_with_g' in r]
                ag = [r['router_val_agree'] for r in rows if 'router_val_agree' in r]
                pr(f"| {p} | {', '.join(str(int(round(x))) for x in sz)} | {100 * min(min(r['shard_sizes']) for r in rows) / ntr:.1f} | "
                   f"{small} | {min(pf):.2f}-{max(pf):.2f} | {cn:.3f} | {np.mean(nm) if nm else float('nan'):.3f} | "
                   f"{np.mean(ag) if ag else float('nan'):.3f} |")
                arm = f'{p}|lam|R1'
                for s, r in zip(seeds, rows):
                    f = fin.get((task, regime, arm, s))
                    if f is None:
                        continue
                    pt = {'partition': p, 'seed': s, 'c': r['c'], 'c_norm': r['c_norm'], 'lam': f['lam'],
                          'val_avg': f['lam_val_acc']['0.25'], 'val_sum': f['lam_val_acc']['1.0'],
                          'val_lam': f['val_acc']}
                    fd.append(pt)
                    if p in L.PARTS:
                        cs.append(r['c']); lams.append(f['lam'])
                        accs_sum.append(pt['val_sum']); accs_avg.append(pt['val_avg']); accs_lam.append(pt['val_lam'])
            pr()
            cs, lams = np.array(cs), np.array(lams)
            accs_sum, accs_avg = np.array(accs_sum), np.array(accs_avg)
            # bootstrap over seeds (all partitions of a seed kept together) for the Spearman CIs
            pts = [pt for pt in fd if pt['partition'] in L.PARTS]
            sidx = np.array([seeds.index(pt['seed']) for pt in pts])
            rng = np.random.default_rng(0)
            boots = {'lam': [], 'diff': []}
            for _ in range(2000):
                pick = rng.integers(0, len(seeds), len(seeds))
                ii = np.concatenate([np.where(sidx == q)[0] for q in pick])
                if np.std(lams[ii]) > 0:
                    boots['lam'].append(C.spearman(cs[ii], lams[ii]))
                boots['diff'].append(C.spearman(cs[ii], (accs_sum - accs_avg)[ii]))
            lam_vals, lam_counts = np.unique(lams, return_counts=True)
            h14 = {'n': int(len(cs)),
                   'lam_counts': {str(a): int(b) for a, b in zip(lam_vals, lam_counts)},
                   'ci_rho_c_lam': [float(np.quantile(boots['lam'], 0.025)), float(np.quantile(boots['lam'], 0.975))] if boots['lam'] else None,
                   'ci_rho_c_sum_minus_avg': [float(np.quantile(boots['diff'], 0.025)), float(np.quantile(boots['diff'], 0.975))],
                   'rho_c_lam': C.spearman(cs, lams) if np.std(lams) > 0 else float('nan'),
                   'rho_c_valsum': C.spearman(cs, accs_sum),
                   'rho_c_valavg': C.spearman(cs, accs_avg),
                   'rho_c_sum_minus_avg': C.spearman(cs, accs_sum - accs_avg)}
            # c tercile table: val acc of avg vs sum
            q = np.quantile(cs, [1 / 3, 2 / 3])
            bins = np.digitize(cs, q)
            terc = []
            for b in range(3):
                mk = bins == b
                terc.append({'c_range': [float(cs[mk].min()), float(cs[mk].max())], 'n': int(mk.sum()),
                             'val_avg': float(accs_avg[mk].mean()), 'val_sum': float(accs_sum[mk].mean()),
                             'lam_mean': float(lams[mk].mean())})
            h14['terciles'] = terc
            S['H1.4'] = h14
            fig_data[f'{task}/{regime}'] = fd
            npart = len({pt['partition'] for pt in fd if pt['partition'] in L.PARTS})
            pr(f"H1.4 (R = 1, lam arm's specialists at its chosen lr; {h14['n']} points = {npart} partitions x {len(seeds)} seeds; val): "
               f"Spearman(c, picked lambda) = {h14['rho_c_lam']:+.3f}; Spearman(c, val acc sum) = {h14['rho_c_valsum']:+.3f}; "
               f"Spearman(c, val acc avg) = {h14['rho_c_valavg']:+.3f}; Spearman(c, sum - avg) = {h14['rho_c_sum_minus_avg']:+.3f}. "
               f"Seed-bootstrap 95% CI: rho(c, lambda) {h14['ci_rho_c_lam']}, rho(c, sum - avg) {h14['ci_rho_c_sum_minus_avg']}. "
               f"Picked-lambda counts: {h14['lam_counts']}.")
            pr()
            pr('| c tercile (c as written; K-1 = 3 means identical shard gradients) | n | val avg | val sum | mean picked lambda |')
            pr('|---|---|---|---|---|')
            for t in terc:
                pr(f"| {t['c_range'][0]:.2f} to {t['c_range'][1]:.2f} | {t['n']} | {100 * t['val_avg']:.2f} | {100 * t['val_sum']:.2f} | {t['lam_mean']:.2f} |")
            pr()
            summary[f'{task}/{regime}'] = S

    # pooled H1.4
    allp = [pt for v in fig_data.values() for pt in v if pt['partition'] in L.PARTS]
    if allp:
        c = np.array([p['c'] for p in allp])
        pooled = {'n': len(allp), 'rho_c_lam': C.spearman(c, [p['lam'] for p in allp]),
                  'rho_c_sum_minus_avg': C.spearman(c, [p['val_sum'] - p['val_avg'] for p in allp])}
        summary['H1.4_pooled'] = pooled
        pr(f"H1.4 pooled over all task/regime cells ({pooled['n']} points): Spearman(c, picked lambda) = "
           f"{pooled['rho_c_lam']:+.3f}; Spearman(c, val sum - val avg) = {pooled['rho_c_sum_minus_avg']:+.3f}.")
    print('\n'.join(P))
    with open(os.path.join(C.RESULTS, f'{pre}_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    # figure: c_norm vs (val sum - val avg) and picked lambda
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figdir = os.path.join(C.ROOT, 'figures')
        os.makedirs(figdir, exist_ok=True)
        keys = list(fig_data)
        fig, axs = plt.subplots(2, len(keys), figsize=(3.2 * len(keys), 6), squeeze=False)
        for i, kk in enumerate(keys):
            d = fig_data[kk]
            cn = np.array([p['c_norm'] for p in d])
            axs[0, i].scatter(cn, [100 * (p['val_sum'] - p['val_avg']) for p in d], s=8)
            axs[0, i].axhline(0, color='grey', lw=0.5)
            axs[0, i].set_title(kk, fontsize=9)
            axs[1, i].scatter(cn, [p['lam'] for p in d], s=8)
            axs[1, i].set_xlabel('c_norm = c/(K-1)')
        axs[0, 0].set_ylabel('val acc: sum - avg (points)')
        axs[1, 0].set_ylabel('val-picked lambda (R=1)')
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f'{pre}_c_vs_merge.png'), dpi=110)
        with open(os.path.join(figdir, f'{pre}_c_vs_merge.json'), 'w') as f:
            json.dump(fig_data, f)
    except Exception as e:  # figure is optional
        print('figure failed:', e)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
