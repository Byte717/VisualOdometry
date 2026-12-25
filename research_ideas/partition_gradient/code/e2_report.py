"""Tables and verdicts for E2 from results/e2_feedback.jsonl (reads only; never trains).

Uses, per (task, regime), the latest run_id that wrote a 'done' row. Paired differences are over the
final seeds (test accuracy, in accuracy points = 100 x fraction), mean and 95% bootstrap CI from
common.paired_ci. Marks (SPEC section 0): WORKS if mean >= +0.5 and CI lower > 0; FAILS if CI upper < +0.5;
UNCLEAR otherwise.

Usage: e2_report.py            prints markdown and writes results/e2_feedback_tables.md
"""
import os
from collections import defaultdict

import numpy as np

import common as C

NAME = 'e2_feedback'
CELLS = [('planted', 'cap'), ('planted', 'mid'), ('global', 'cap'), ('global', 'mid'),
         ('digits2', 'cap'), ('digits2', 'mid')]


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def load():
    rows = C.read_jsonl(NAME)
    cap = {r['task']: r['cap_width'] for r in rows if r.get('phase') == 'cap_select'}
    done = {}
    for r in rows:
        if r.get('phase') == 'done':
            done[(r['task'], r['regime'])] = r
    cells = {}
    for (task, regime), d in done.items():
        rid = d['run_id']
        rr = [r for r in rows if r.get('run_id') == rid]
        cells[(task, regime)] = dict(done=d, rows=rr, plan=[r for r in rr if r['phase'] == 'plan'][0])
    # alias: a cap cell whose width equals the mid width is the same experiment
    for task in cap:
        if (task, 'cap') not in cells and (task, 'mid') in cells and cells[(task, 'mid')]['done']['width'] == cap[task]:
            cells[(task, 'cap')] = dict(cells[(task, 'mid')], alias_of='mid')
    return rows, cap, cells


def per_seed(cell, phase='final'):
    out = defaultdict(dict)
    for r in cell['rows']:
        if r['phase'] == phase:
            out[r['arm']][r['seed']] = r
    return out


def comparisons(cell):
    roles = cell['plan']['roles']
    var = cell['done']['variant']
    A = {k: f'plain@{v}' for k, v in roles.items()}
    rec3, unt3 = var['rec3'], var['untied3']
    return A, rec3, unt3, [
        ('H2a', 'region', A['plain_eqA'], True),
        ('H2a', 'region', 'region_shuf', False),
        ('H2a', 'region', A['plain_w'], False),
        ('H2a', 'region', A['plain_pipeA'], False),
        ('H2a', 'region_shuf', A['plain_eqA'], False),
        ('extra', 'hfeat', A['plain_eqH'], False),
        ('extra', 'hfeat', A['plain_w'], False),
        ('H2b', 'stack', A['plain_eq1'], True),
        ('H2b', 'stack', A['plain_w'], False),
        ('H2b', 'stack', A['plain_pipeB'], False),
        ('H2b', 'stack', 'ens2', False),
        ('extra', 'ens2', A['plain_pipeB'], False),
        ('H2c', rec3, A['plain_eq1'], True),
        ('H2c', 'rec3_last', A['plain_eq1'], False),
        ('H2c', 'rec3_avg', A['plain_eq1'], False),
        ('H2c', rec3, 'rec1', False),
        ('H2c', rec3, 'mlp3', False),
        ('H2c', rec3, unt3, False),
        ('H2c', unt3, A['plain_eq1'], False),
        ('H2c', 'mlp3', A['plain_eq1'], False),
        ('sanity', 'rec1', A['plain_w'], False),
    ]


def diff(ps, a, b, key):
    seeds = sorted(set(ps[a]) & set(ps[b]))
    d = [100.0 * (ps[a][s][key] - ps[b][s][key]) for s in seeds]
    return C.paired_ci(d), seeds


def fmt_ci(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] ({ci['wins']}/{ci['n']} wins)"


def _final_by(name):
    try:
        rows = C.read_jsonl(name)
    except FileNotFoundError:
        return {}, {}
    done = {(r['task'], r['regime']): r for r in rows if r.get('phase') == 'done'}
    out = {}
    for key, d in done.items():
        ps = defaultdict(dict)
        for r in rows:
            if r.get('run_id') == d['run_id'] and r['phase'] == 'final':
                ps[r['arm']][r['seed']] = r
        out[key] = ps
    return out, done


def followups(cells):
    """EXTRA, post-hoc follow-ups (not pre-registered): tables only, no SPEC verdict words."""
    L = ['\n## Follow-up 1 (EXTRA, post-hoc): is `hfeat` better than ordinary depth?\n',
         'Paired test differences vs the main run (same seeds/data). hfeat pipeline = base + hfeat.\n',
         '| task | regime | w | arm | params | lr | test acc | hfeat - arm [95% CI] |', '|---|---|---|---|---:|---:|---:|---|']
    f1, d1 = _final_by('e2_followup')
    for task, regime in CELLS:
        key = (task, regime)
        if key not in cells or cells[key].get('alias_of'):
            continue
        main = per_seed(cells[key])
        if key not in f1:
            continue
        for arm, ps in sorted(f1[key].items()):
            both = dict(main)
            both[arm] = ps
            ct, _ = diff(both, 'hfeat', arm, 'test_acc')
            rs = list(ps.values())
            L.append(f"| {task} | {regime} | {cells[key]['done']['width']} | {arm} | {rs[0]['params']} | {rs[0]['lr']} | "
                     f"{100 * np.mean([r['test_acc'] for r in rs]):.2f} | {fmt_ci(ct)} |")
        hp = list(main['hfeat'].values())
        w = cells[key]['done']['width']
        base_params = list(main['plain@%d' % w].values())[0]['params']
        L.append(f"| {task} | {regime} | {w} | hfeat (pipeline params {hp[0]['params'] + base_params}) | "
                 f"{hp[0]['params']} | {hp[0]['lr']} | {100 * np.mean([r['test_acc'] for r in hp]):.2f} | |")
    L += ['\n## Follow-up 2 (EXTRA, post-hoc): even passes and hidden-state feedback\n',
          '| task | regime | w | arm | params | lr | val acc | test acc | val acc per pass | sign change pass1->last (val) | '
          'arm - plain_eqV [95% CI] | arm - mlp3V | arm - main plain_eq1 |',
          '|---|---|---|---|---:|---:|---:|---:|---|---:|---|---|---|']
    f2, d2 = _final_by('e2_followup2')
    for task, regime in CELLS:
        key = (task, regime)
        if key not in cells or cells[key].get('alias_of') or key not in f2:
            continue
        main = per_seed(cells[key])
        eq1 = 'plain@%d' % cells[key]['plan']['roles']['plain_eq1']
        both = dict(main)
        both.update(f2[key])
        L.append(f"| {task} | {regime} | | (picked rech3 variant: {d2[key]['variant']['rech3']}) | | | | | | | | | |")
        for arm, ps in f2[key].items():
            rs = list(ps.values())
            pp = rs[0].get('val_acc_per_pass')
            ppm = ', '.join(f'{100 * x:.1f}' for x in np.mean([r['val_acc_per_pass'] for r in rs], 0)) if pp else ''
            sc = f"{100 * np.mean([r['val_sign_change_first_to_last'] for r in rs]):.2f}%" if pp else ''
            c1 = fmt_ci(diff(both, arm, 'plain_eqV', 'test_acc')[0]) if arm != 'plain_eqV' else ''
            c2 = fmt_ci(diff(both, arm, 'mlp3V', 'test_acc')[0]) if arm != 'mlp3V' else ''
            c3 = fmt_ci(diff(both, arm, eq1, 'test_acc')[0])
            nf = sum(1 for r in rs if not r.get('finite', True))
            L.append(f"| {task} | {regime} | {cells[key]['done']['width']} | {arm}{' (non-finite %d)' % nf if nf else ''} | "
                     f"{rs[0]['params']} | {rs[0]['lr']} | {100 * np.mean([r['val_acc'] for r in rs]):.2f} | "
                     f"{100 * np.mean([r['test_acc'] for r in rs]):.2f} | {ppm} | {sc} | {c1} | {c2} | {c3} |")
    try:
        dg = [r for r in C.read_jsonl('e2_followup') if r.get('phase') == 'diag']
    except FileNotFoundError:
        dg = []
    if dg:
        L += ['\n## E2c dynamics diagnostic (tuning seeds 100-102, val only)\n',
              '| task | regime | arm | runs | val acc per pass | share of val decisions changed pass1->pass2 | pass1->pass3 | mean abs s_t |',
              '|---|---|---|---:|---|---:|---:|---|']
        groups = defaultdict(list)
        for r in dg:
            groups[(r['task'], r['regime'], r['arm'])].append(r)
        for (t, rg, a), rs in sorted(groups.items()):
            L.append(f"| {t} | {rg} | {a} | {len(rs)} | "
                     f"{', '.join(f'{100 * x:.1f}' for x in np.mean([r['val_acc_per_pass'] for r in rs], 0))} | "
                     f"{100 * np.mean([r['sign_change_1to2'] for r in rs]):.1f}% | {100 * np.mean([r['sign_change_1to3'] for r in rs]):.2f}% | "
                     f"{', '.join(f'{x:.1f}' for x in np.mean([r['mean_abs_s'] for r in rs], 0))} |")
    return L


def main(argc: int, *argv: str) -> int:
    if argc > 1 and argv[1] == 'compact':
        return compact()
    rows, cap, cells = load()
    L = []
    L.append('# E2 tables (generated by code/e2_report.py)\n')
    L.append('Cap widths (mean val acc of plain [w] on tuning seeds, 4000 steps, lr 0.05): ' +
             ', '.join(f'{t}: w={w}' for t, w in cap.items()) + '\n')
    summary = []
    for task, regime in CELLS:
        if (task, regime) not in cells:
            L.append(f'\n## {task} / {regime}: NOT RUN\n')
            continue
        cell = cells[(task, regime)]
        alias = cell.get('alias_of')
        d = cell['done']
        L.append(f"\n## {task} / {regime} (width w = {d['width']}; run_id {d['run_id']}; code {d['code']}; "
                 f"{d['sec']:.0f} s)" + (f' -- SAME RUN as {task}/{alias} (cap width == mid width)' if alias else '') + '\n')
        ps = per_seed(cell)
        roles = cell['plan']['roles']
        inv = defaultdict(list)
        for k, v in roles.items():
            inv[f'plain@{v}'].append(k)
        A, rec3, unt3, comps = comparisons(cell)
        L.append(f"Val-picked E2c variants: rec3 -> {rec3}, untied3 -> {unt3}.\n")
        own = {'region': A['plain_eqA'], 'region_shuf': A['plain_eqA'], 'hfeat': A['plain_eqH'],
               'stack': A['plain_eq1'], 'rec3_last': A['plain_eq1'], 'rec3_avg': A['plain_eq1'],
               'rec1': A['plain_eq1'], 'mlp3': A['plain_eq1'], 'ens2': A['plain_pipeB']}
        L.append('| arm | role | params | lr | val acc | test acc | n seeds | non-finite | own equal-param plain baseline | '
                 'test diff vs it [95% CI] | marks |')
        L.append('|---|---|---:|---:|---:|---:|---:|---:|---|---|---|')
        for arm in sorted(ps, key=lambda a: (not a.startswith('plain'), a)):
            rs = list(ps[arm].values())
            role = ', '.join(inv.get(arm, [])) or ('E2c picked' if arm in (rec3, unt3) else '')
            nf = sum(1 for r in rs if not r.get('finite', True))
            if arm in own:
                ct, _ = diff(ps, arm, own[arm], 'test_acc')
                b = f"{own[arm]} ({list(ps[own[arm]].values())[0]['params']} params)"
                cmp_txt = f"{b} | {fmt_ci(ct)} | {verdict(ct)}"
            else:
                cmp_txt = 'n/a | | '
            L.append(f"| {arm} | {role} | {rs[0]['params']} | {rs[0]['lr']} | {100 * np.mean([r['val_acc'] for r in rs]):.2f} | "
                     f"{100 * np.mean([r['test_acc'] for r in rs]):.2f} | {len(rs)} | {nf} | {cmp_txt} |")
        L.append('\nPaired differences, accuracy points (a - b), mean [95% CI] over final seeds:\n')
        L.append('| hyp | a | b | primary | test diff | verdict (test) | val diff |')
        L.append('|---|---|---|---|---|---|---|')
        for hyp, a, b, prim in comps:
            if a not in ps or b not in ps:
                continue
            ct, _ = diff(ps, a, b, 'test_acc')
            cv, _ = diff(ps, a, b, 'val_acc')
            v = verdict(ct)
            L.append(f"| {hyp} | {a} | {b} | {'**yes**' if prim else ''} | {fmt_ci(ct)} | {v} | {cv['mean']:+.2f} [{cv['lo']:+.2f}, {cv['hi']:+.2f}] |")
            if prim:
                summary.append((hyp, task, regime, a, b, ct, v, alias))
        # diagnostics
        fb = [r for r in cell['rows'] if r['phase'] == 'final_base']
        if fb:
            L.append('\nDiagnostics (final seeds, mean): ')
            parts = [f"OOF train acc of base {100 * np.mean([r['oof_acc_tr'] for r in fb]):.2f}",
                     f"dead base units {np.mean([r['base_dead_units_tr'] for r in fb]):.2f}",
                     f"smallest region share {np.mean([min(r['region_sizes_tr']) / sum(r['region_sizes_tr']) for r in fb]):.3f}"]
            if 'nmi_region_vs_g_va' in fb[0]:
                parts.append(f"NMI(region, true g) on val {np.mean([r['nmi_region_vs_g_va'] for r in fb]):.3f} (diagnostic only)")
            L.append('; '.join(parts) + '.')
        for arm in ('rec3_last', 'rec3_avg', 'untied3_last', 'untied3_avg'):
            if arm in ps:
                pp = np.mean([r['val_acc_per_pass'] for r in ps[arm].values()], 0) * 100
                un = np.mean([np.mean(r['U_norm']) for r in ps[arm].values()])
                L.append(f"\n{arm}: val acc per pass {', '.join(f'{x:.2f}' for x in pp)}; mean |U| {un:.3f}.")
        sel = [r for r in cell['rows'] if r['phase'] == 'select']
        L.append('\nLR grid (mean val acc on tuning seeds): ' + '; '.join(
            f"{r['arm']}: " + ', '.join(f"{k}->{100 * v:.2f}" for k, v in r['grid'].items()) for r in sel) + '.')
    L.append('\n## Summary of primary comparisons (test, final seeds)\n')
    L.append('| hyp | task | regime | arm | equal-param baseline | diff [95% CI] | verdict | note |')
    L.append('|---|---|---|---|---|---|---|---|')
    for hyp, task, regime, a, b, ct, v, alias in summary:
        L.append(f"| {hyp} | {task} | {regime} | {a} | {b} | {fmt_ci(ct)} | {v} | {'same run as mid' if alias else ''} |")
    L += followups(cells)
    text = '\n'.join(L) + '\n'
    with open(os.path.join(C.RESULTS, 'e2_feedback_tables.md'), 'w') as f:
        f.write(text)
    print(text)
    return 0




def compact():
    """Compact per-hypothesis tables used in RESULT_E2.md (same numbers as the full tables)."""
    rows, cap, cells = load()
    out = []
    spec = [('H2a region-id input', 'region', 'plain_eqA',
             [('same-width plain', 'plain_w'), ('shuffled ids', 'region_shuf'), ('pipeline-equal plain', 'plain_pipeA')]),
            ('H2b stacking (own out-of-fold logit as input)', 'stack', 'plain_eq1',
             [('same-width plain', 'plain_w'), ('pipeline-equal plain', 'plain_pipeB'), ('ensemble of 2', 'ens2')]),
            ('H2c self-feedback (val-picked rec3 variant)', 'REC3', 'plain_eq1',
             [('1 pass (rec1)', 'rec1'), ('3-layer plain (mlp3)', 'mlp3'), ('untied 3-pass', 'UNT3')])]
    for title, arm0, base_role, extras in spec:
        out.append(f'\n### {title}\n')
        hdr = '| task / regime | w | arm (params) | baseline (params) | arm test | baseline test | arm - baseline [95% CI], wins | verdict |'
        hdr += ''.join(f' vs {n} |' for n, _ in extras)
        out.append(hdr)
        out.append('|---' * (8 + len(extras)) + '|')
        for task, regime in CELLS:
            if (task, regime) not in cells:
                continue
            cell = cells[(task, regime)]
            ps = per_seed(cell)
            roles = cell['plan']['roles']
            var = cell['done']['variant']
            name = {'REC3': var['rec3'], 'UNT3': var['untied3']}

            def res(r):
                if r in roles:
                    return f'plain@{roles[r]}'
                return name.get(r, r)
            a, b = res(arm0), res(base_role)
            ct, _ = diff(ps, a, b, 'test_acc')
            ta = 100 * np.mean([r['test_acc'] for r in ps[a].values()])
            tb = 100 * np.mean([r['test_acc'] for r in ps[b].values()])
            pa, pb = list(ps[a].values())[0]['params'], list(ps[b].values())[0]['params']
            nf = sum(1 for r in ps[a].values() if not r.get('finite', True))
            lab = f"{task} / {regime}" + (' (= mid run)' if cell.get('alias_of') else '')
            line = (f"| {lab} | {cell['done']['width']} | {a} ({pa}){' [%d/10 non-finite]' % nf if nf else ''} | {b} ({pb}) | "
                    f"{ta:.2f} | {tb:.2f} | {ct['mean']:+.2f} [{ct['lo']:+.2f}, {ct['hi']:+.2f}], {ct['wins']}/{ct['n']} | "
                    f"**{verdict(ct)}** |")
            for _, r in extras:
                c = res(r)
                ce, _ = diff(ps, a, c, 'test_acc')
                line += f" {ce['mean']:+.2f} [{ce['lo']:+.2f}, {ce['hi']:+.2f}] ({c}) |"
            out.append(line)
    print('\n'.join(out))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
