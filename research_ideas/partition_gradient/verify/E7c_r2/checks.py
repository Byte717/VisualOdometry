"""Review E7c round 2: structural checks over every E7c record (no training).

- budgets: stored values = sum_l r_l (m_l + n_l) (+6 for lora-u-beta) and <= budget = small-dense weight values;
  biases 330 / 321 for every LoRA-type arm
- ranks: lora-galloc = lora-gboth per seed; lora-ginit = lora-u = uniform; fill arms = fill rule; in every row kind
- seeds: tuning rows 100-102, finals 0-9, fresh 10-19; no test field in any tuning row
- recipes: fresh rows use the val picks; extended-grid finals use the extended-grid pick; tune_val matches
Usage (from this folder): checks.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

NAMES = ['e7c_tune_primary_s0', 'e7c_tune_primary_s1', 'e7c_tune_expl_s0', 'e7c_tune_expl_s1', 'e7c_final_primary_s0',
         'e7c_final_primary_s1', 'e7c_final_expl_s0', 'e7c_final_expl_s1', 'e7c_fresh', 'e7c_fill_tune_s0', 'e7c_fill_tune_s1',
         'e7c_fill_final_s0', 'e7c_fill_final_s1', 'e7c_fill_fresh_s0', 'e7c_fill_fresh_s1', 'e7c_fill_ext_s0', 'e7c_fill_ext_s1']
SHAPES = {'digits10': [(64, 64)] * 5 + [(10, 64)], 'planted': [(64, 20)] + [(64, 64)] * 4 + [(1, 64)]}
SHAPES['global'] = SHAPES['planted']
BUDGET = {('digits10', 0.05): 990, ('digits10', 0.1): 2010, ('planted', 0.05): 828, ('planted', 0.1): 1674,
          ('global', 0.05): 828, ('global', 0.1): 1674}
UNI = {('digits10', 0.05): [1] * 6, ('digits10', 0.1): [3, 3, 3, 3, 3, 1], ('planted', 0.05): [1] * 6,
       ('planted', 0.1): [1, 2, 2, 2, 2, 1]}
FILL = {('digits10', 0.05): [2, 2, 1, 1, 1, 1], ('digits10', 0.1): [3, 3, 3, 3, 3, 1], ('planted', 0.05): [2, 1, 1, 1, 1, 1],
        ('planted', 0.1): [2, 3, 3, 3, 2, 1]}


def main(argc: int, *argv: str) -> int:
    bad = []
    n = Counter()
    rows = []
    for nm in NAMES:
        for r in C.read_jsonl(nm):
            r['_f'] = nm
            rows.append(r)
    for r in rows:
        if r.get('kind') == 'pick' or r.get('error'):
            continue
        t, b, a = r['task'], r['beta'], r['arm']
        tk = 'digits10' if t == 'digits10' else 'planted'
        if a.startswith('small-dense'):
            n['small-dense rows'] += 1
            if r['stored'] != BUDGET[(t, b)] or r['budget'] != BUDGET[(t, b)]:
                bad.append(('small-dense budget', r['_f'], t, b, r['stored'], r['budget']))
            continue
        n['lora-type rows'] += 1
        cost = sum(x * (m + k) for x, (m, k) in zip(r['ranks'], SHAPES[t])) + (6 if a == 'lora-u-beta' else 0)
        if r['stored'] != cost or r['stored'] > r['budget'] or r['budget'] != BUDGET[(t, b)]:
            bad.append(('lora budget', r['_f'], t, b, a, r['stored'], cost, r['budget']))
        if r['n_bias'] != sum(m for m, _ in SHAPES[t]):
            bad.append(('bias count', r['_f'], t, b, a, r['n_bias']))
        if a in ('lora-u', 'lora-u-beta', 'lora-ginit') and r['ranks'] != UNI[(tk, b)]:
            bad.append(('uniform ranks', r['_f'], t, b, a, r['ranks']))
        if a in ('lora-ufill', 'lora-ginit-fill') and r['ranks'] != FILL[(tk, b)]:
            bad.append(('fill ranks', r['_f'], t, b, a, r['ranks']))
        if any(x < 1 or x > min(m, k) for x, (m, k) in zip(r['ranks'], SHAPES[t])):
            bad.append(('rank range', r['_f'], t, b, a, r['ranks']))
    # galloc == gboth ranks per (task, beta, seed) in every source
    gr = defaultdict(dict)
    for r in rows:
        if r.get('arm') in ('lora-galloc', 'lora-gboth') and 'ranks' in r and not r.get('error'):
            gr[(r['task'], r['beta'], r['seed'])].setdefault(r['arm'], set()).add(tuple(r['ranks']))
    for k, d in gr.items():
        n['galloc/gboth (task, beta, seed) keys'] += 1
        if len(d.get('lora-galloc', set()) | d.get('lora-gboth', set())) != 1:
            bad.append(('galloc != gboth ranks', k, d))
    # seeds per row kind
    for r in rows:
        k = r.get('kind')
        s = r.get('seed')
        if k == 'tune' and s not in (100, 101, 102):
            bad.append(('tune seed', r['_f'], s))
        if k == 'final' and s not in range(10):
            bad.append(('final seed', r['_f'], s))
        if k == 'fresh' and s not in range(10, 20):
            bad.append(('fresh seed', r['_f'], s))
        if k == 'tune' and ('test' in r or 'test_loss' in r):
            bad.append(('test in tuning row', r['_f']))
    # fresh rows use the val picks
    fin = {}
    for r in rows:
        if r.get('kind') == 'final' and r['_f'].startswith(('e7c_final_primary', 'e7c_fill_final')):
            fin[(r['task'], r['beta'], r['arm'])] = (r['lr'], r['steps'], r['tune_val'])
    for r in rows:
        if r.get('kind') == 'fresh':
            n['fresh rows'] += 1
            if (r['lr'], r['steps'], r['tune_val']) != fin[(r['task'], r['beta'], r['arm'])]:
                bad.append(('fresh recipe', r['_f'], r['task'], r['arm'], r['lr'], r['steps']))
    # extended-grid finals use the extended-grid pick
    picks = {(r['task'], r['arm']): r for r in rows if r.get('kind') == 'pick'}
    for r in rows:
        if r['_f'].startswith('e7c_fill_ext') and r.get('kind') == 'final':
            n['ext finals'] += 1
            p = picks[(r['task'], r['arm'])]
            if [r['lr'], r['steps']] != p['ext'][:2] or not p['ext_finals_run']:
                bad.append(('ext final recipe', r['task'], r['arm']))
    # warm-proj: total steps = dense warm-up + low-rank steps, warm-up = 10%
    for r in rows:
        if r.get('arm', '').startswith('warm-proj') and not r.get('error') and r.get('kind') != 'pick':
            n['warm-proj rows'] += 1
            if r['dense_steps'] + r['lowrank_steps'] != r.get('run_steps', r['steps']) or r['dense_steps'] != round(0.1 * r.get('run_steps', r['steps'])):
                bad.append(('warm-proj steps', r['_f'], r['dense_steps'], r['lowrank_steps'], r['steps']))
    print(dict(n))
    print(f'problems: {len(bad)}')
    for x in bad[:30]:
        print('  ', x)
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
