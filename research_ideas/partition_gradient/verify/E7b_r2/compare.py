"""Review round 2 of E7b: compare my rerun records (rerun_*.jsonl) with the builder's records, field by field.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E7b_r2/compare.py
Output: verify/E7b_r2/compare_out.txt (also printed).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

OUT = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def load(name):
    p = os.path.join(HERE, f'rerun_{name}.jsonl')
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


class Tally:
    def __init__(self):
        self.rows = defaultdict(lambda: [0, 0])  # part -> [rows equal, rows]
        self.fields = defaultdict(lambda: [0, 0])
        self.diffs = []

    def cmp(self, part, key, pairs):
        """pairs: list of (field, mine, theirs)."""
        allok = True
        for f, a, b in pairs:
            ok = a == b
            self.fields[part][0] += ok
            self.fields[part][1] += 1
            if not ok:
                allok = False
                self.diffs.append((part, key, f, a, b))
        self.rows[part][0] += allok
        self.rows[part][1] += 1


def main(argc: int, *argv: str) -> int:
    T = Tally()
    fin = C.read_jsonl('e7b_posthoc_final')
    tun = C.read_jsonl('e7b_posthoc_tune')
    small = C.read_jsonl('e7b_small')
    lora = C.read_jsonl('e7b_lora')
    ck = C.read_jsonl('e7b_r1_checks')
    # ------------------------------------------------------------ final
    F_full = {(r['task'], r['seed']): r for r in fin if r['kind'] == 'full'}
    F_ph = {(r['task'], r['seed'], r['arm'], r['beta']): r for r in fin if r['kind'] == 'posthoc'}
    F_ft = {(r['task'], r['seed'], r['beta'], r['R']): r for r in fin if r['kind'] == 'ft_final'}
    mono = []
    for r in load('final'):
        if r['kind'] == 'full':
            b = F_full[(r['task'], r['seed'])]
            T.cmp('final: base nets (val, test)', (r['task'], r['seed']), [('val', r['val'], b['val']), ('test', r['test'], b['test'])])
        elif r['kind'] == 'posthoc':
            b = F_ph[(r['task'], r['seed'], r['arm'], r['beta'])]
            pr = [('val', r['val'], b['val']), ('test', r['test'], b['test']), ('bytes', r['bytes'], b['bytes']),
                  ('budget', r['budget'], b['budget'])]
            if 'ranks' in r:
                pr.append(('ranks', r['ranks'], b['ranks']))
            if 'ks' in r:
                pr.append(('ks', r['ks'], b['ks']))
                mono.append(r['monotone'])
            prim = r['beta'] == 0.05 and r['arm'] in ('kfac-W', 'seed+act-dW', 'seed+svd-dW', 'seed+kfac-dW',
                                                      'seed+kfac-dW-lg', 'seed+kfac-dW-q8', 'seed+kfac-dW-q4')
            T.cmp('final: post-hoc, primary arms at beta 0.05' if prim else 'final: post-hoc, other (arm, beta)',
                  (r['task'], r['seed'], r['arm'], r['beta']), pr)
        elif r['kind'] == 'ft_final':
            b = F_ft[(r['task'], r['seed'], r['beta'], r['R'])]
            prim = r['beta'] == 0.05 and r['R'] == 1000
            T.cmp('final: +ft HB6 cell (beta 0.05, R 1000)' if prim else 'final: +ft other (beta, R)',
                  (r['task'], r['seed'], r['beta'], r['R']),
                  [('arm', r['arm'], b['arm']), ('lr', r['lr'], b['lr']), ('val0', r['val0'], b['val0']),
                   ('val', r['val'], b['val']), ('test', r['test'], b['test']), ('finite', r['finite'], b['finite'])])
    if mono:
        say(f'- sparse arms: bytes non-decreasing in K in {sum(mono)}/{len(mono)} selections (my full scan; the builder bisects)')
    # ------------------------------------------------------------ tune
    T_ph = {(r['task'], r['seed'], r['arm'], r['beta']): r for r in tun if r['kind'] == 'posthoc'}
    T_ft = {(r['task'], r['seed'], r['beta'], r['arm'], r['lr']): r for r in tun if r['kind'] == 'ft_tune'}
    K_le = {(r['task'], r['seed'], r['arm'], r['lr']): r for r in ck if r['kind'] == 'lr_edge'}
    K_ic = {(r['task'], r['seed']): r for r in ck if r['kind'] == 'int4_codes'}
    K_q = {(r['seed'], r['arm']): r for r in ck if r['kind'] == 'q4ft'}
    S_ts = {(r['task'], r['beta'], r['arm'], r['lr'], r['seed'], r['steps']): r for r in small if r['kind'] == 'tune_seed'}
    sd_rows = []
    qfloat = []
    for r in load('tune'):
        k = r['kind']
        if k == 'posthoc':
            b = T_ph[(r['task'], r['seed'], r['arm'], r['beta'])]
            pr = [('val', r['val'], b['val']), ('bytes', r['bytes'], b['bytes'])]
            if 'ranks' in r:
                pr.append(('ranks', r['ranks'], b['ranks']))
            if 'ks' in r:
                pr.append(('ks', r['ks'], b['ks']))
            T.cmp('tune: post-hoc at beta 0.05 (val)', (r['task'], r['seed'], r['arm']), pr)
        elif k == 'ft_tune':
            key = (r['task'], r['seed'], r['beta'], r['arm'], r['lr'])
            if key in T_ft:
                b = T_ft[key]
                T.cmp('tune: +ft grid rows of the primary picked arm (val0, val R 250 / 1000)', key,
                      [('val0', r['val0'], b['posthoc_val']), ('val250', r['val_by_R']['250'], b['val_by_R']['250']),
                       ('val1000', r['val_by_R']['1000'], b['val_by_R']['1000']), ('finite', r['finite'], b['finite'])])
            kk = (r['task'], r['seed'], r['arm'], r['lr'])
            if kk in K_le:
                b = K_le[kk]
                T.cmp('repair: e7b_r1_checks lr_edge rows (val0, val R 250 / 1000)', kk,
                      [('val0', r['val0'], b['val0']), ('val250', r['val_by_R']['250'], b['val_by_R']['250']),
                       ('val1000', r['val_by_R']['1000'], b['val_by_R']['1000']), ('finite', r['finite'], b['finite'])])
        elif k == 'int4_codes':
            b = K_ic[(r['task'], r['seed'])]
            T.cmp('repair: e7b_r1_checks int4_codes rows', (r['task'], r['seed']),
                  [('ranks', r['ranks'], b['ranks']), ('n_codes', r['n_codes'], b['n_codes']),
                   ('distinct', r['distinct_values'], b['distinct_values'])])
        elif k == 'q4ft':
            b = K_q[(r['seed'], r['arm'])]
            exact = ['val_posthoc', 'val_tuned_requant', 'val_tuned_fp', 'val_posthoc_factors_tuned_bias', 'codes_changed', 'n_codes']
            T.cmp('repair: e7b_r1_checks q4ft rows (vals, code counts exact)', (r['seed'], r['arm']),
                  [(f, r[f], b[f]) for f in exact])
            for f in ('train_loss_before', 'train_loss_after', 'max_rel_change_U', 'max_rel_change_V', 'max_rel_scale_change'):
                qfloat.append((r['arm'], r['seed'], f, r[f], b[f], abs(r[f] - b[f]) / max(abs(b[f]), 1e-300)))
        elif k == 'sd_tune':
            b = S_ts[('digits10', 0.05, 'small-dense', r['lr'], r['seed'], r['steps'])]
            T.cmp('tune: small-dense grid, digits10 beta 0.05 (val)', (r['lr'], r['seed'], r['steps']),
                  [('val', r['val'], b['val']), ('finite', r['finite'], b['finite'])])
            sd_rows.append(r)
    if qfloat:
        say('- q4ft float fields (my value vs recorded; max relative difference): '
            + f"{max(x[5] for x in qfloat):.2e} over {len(qfloat)} values")
    if sd_rows:
        v = defaultdict(list)
        for r in sd_rows:
            v[(r['lr'], r['steps'])].append(r['val'])
        m = {k: np.mean(x) for k, x in v.items()}
        best = max(m, key=lambda k: (m[k], -[0.01, 0.03, 0.1].index(k[0]), -[2000, 4000, 8000].index(k[1])))
        say(f'- small-dense digits10 beta 0.05 pick from my tuning rows: lr {best[0]}, steps {best[1]}, mean val {m[best]:.4f}')
    # ------------------------------------------------------------ small
    S_fin = {(r['task'], r['beta'], r['arm'], r['seed']): r for r in small + lora if r['kind'] == 'final'}
    S_riv = {(r['task'], r['beta'], r['seed'], r['R']): r for r in small if r['kind'] == 'rival'}
    for r in load('small'):
        if r['kind'] == 'final':
            b = S_fin[(r['task'], r['beta'], r['arm'], r['seed'])]
            pr = [('val', r['val'], b['val']), ('test', r['test'], b['test']), ('bytes', r['bytes'], b['bytes']),
                  ('lr', r['lr'], b['lr']), ('steps', r['steps'], b['steps']), ('finite', r['finite'], b['finite'])]
            pr.append(('rank', r['rank'], b['rank']) if r['arm'] == 'lora-scratch' else ('width', r['width'], b['width']))
            T.cmp(f"small: {r['arm']} final" + (' (beta 0.05)' if r['beta'] == 0.05 else ' (other beta)'),
                  (r['task'], r['beta'], r['seed']), pr)
        else:
            b = S_riv[(r['task'], r['beta'], r['seed'], r['R'])]
            T.cmp('small: HB6 rival (beta 0.05, R 1000)' if (r['beta'] == 0.05 and r['R'] == 1000) else 'small: rival other (beta, R)',
                  (r['task'], r['beta'], r['seed'], r['R']),
                  [('val', r['val'], b['val']), ('test', r['test'], b['test']), ('steps', r['steps'], b['steps'])])
    # ------------------------------------------------------------ report
    say('\n| part | rows equal / rows | fields equal / fields |')
    say('|---|---|---|')
    tr = tf = er = ef = 0
    for p in T.rows:
        say(f'| {p} | {T.rows[p][0]} / {T.rows[p][1]} | {T.fields[p][0]} / {T.fields[p][1]} |')
        er += T.rows[p][0]
        tr += T.rows[p][1]
        ef += T.fields[p][0]
        tf += T.fields[p][1]
    say(f'| total | {er} / {tr} | {ef} / {tf} |')
    say(f'\n- differing fields: {len(T.diffs)}')
    for d in T.diffs[:80]:
        say(f'  {d}')
    # ------------------------------------------------------------ extra (exploratory)
    ex = load('extra')
    if ex:
        say('\n## Exploratory: small-dense at beta 0.05 beyond the steps grid (tuning seeds, val only)\n')
        tunev = {(r['task'], r['lr'], r['steps']): r['val'] for r in small if r['kind'] == 'tune' and r['arm'] == 'small-dense'
                 and r['beta'] == 0.05}
        pick = {r['task']: r for r in small if r['kind'] == 'pick' and r['arm'] == 'small-dense' and r['beta'] == 0.05}
        ftpick = {r['task']: r for r in fin if r['kind'] == 'ft_pick' and r['beta'] == 0.05 and r['R'] == 1000}
        say('| task | lr | mean val 8000 (recorded grid) | 16000 | 32000 | 8000 equals recorded tune mean? | non-finite runs |')
        say('|---|---|---|---|---|---|---|')
        for task in ('digits10', 'planted', 'global'):
            for lr in (0.01, 0.03, 0.1):
                rr = [r for r in ex if r['task'] == task and r['lr'] == lr]
                m = {st: np.mean([r['val'] for r in rr if r['steps'] == st]) for st in (8000, 16000, 32000)}
                nf = len({r['seed'] for r in rr if not r['finite']})
                say(f"| {task} | {lr} | {m[8000]:.4f} | {m[16000]:.4f} | {m[32000]:.4f} | "
                    f"{abs(m[8000] - tunev[(task, lr, 8000)]) < 1e-12} | {nf} |")
            say(f"| {task} | recorded small-dense pick | {pick[task]['lr']} / {pick[task]['steps']}: {pick[task]['val']:.4f} | "
                f"+ft pick ({ftpick[task]['arm']}, lr {ftpick[task]['lr']}): {ftpick[task]['val']:.4f} | | | |")
    with open(os.path.join(HERE, 'compare_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
