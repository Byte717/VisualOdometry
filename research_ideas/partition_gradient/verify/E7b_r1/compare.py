"""Reviewer E7b round 1: compare the independent rerun records (verify/E7b_r1/rerun_*.jsonl) with the
builder's records (results/e7b_*.jsonl), row by row.

Run: cd verify/E7b_r1 && ~/.venvs/orin/bin/python compare.py  -> compare_out.txt
"""
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def rd(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argc: int, *argv: str) -> int:
    out = []
    B = {n: rd(os.path.join(ROOT, 'results', n + '.jsonl')) for n in ('e7b_posthoc_final', 'e7b_posthoc_tune', 'e7b_small', 'e7b_lora')}
    bf = {(r['task'], r['seed'], r['beta'], r['arm']): r for r in B['e7b_posthoc_final'] if r.get('kind') == 'posthoc'}
    bt = {(r['task'], r['seed'], r['beta'], r['arm']): r for r in B['e7b_posthoc_tune'] if r.get('kind') == 'posthoc'}
    bft = {(r['task'], r['seed'], r['beta'], r['R']): r for r in B['e7b_posthoc_final'] if r.get('kind') == 'ft_final'}
    bftt = {(r['task'], r['seed'], r['beta'], r['arm'], r['lr']): r for r in B['e7b_posthoc_tune'] if r.get('kind') == 'ft_tune'}
    bfull = {(r['task'], r['seed']): r for r in B['e7b_posthoc_final'] if r.get('kind') == 'full'}
    bsm = defaultdict(dict)
    for r in B['e7b_small']:
        if r.get('kind') == 'final':
            bsm[(r['task'], r['seed'], r['beta'], r['arm'], 0)] = r
        elif r.get('kind') == 'rival':
            bsm[(r['task'], r['seed'], r['beta'], r['arm'], r['R'])] = r
    blo = {(r['task'], r['seed'], r['beta']): r for r in B['e7b_lora'] if r.get('kind') == 'final'}
    bsdt = {(r['task'], r['seed'], r['beta'], r['lr'], r['steps']): r for r in B['e7b_small']
            if r.get('kind') == 'tune_seed' and r['arm'] == 'small-dense'}

    stats = Counter()
    diffs = []

    def chk(cat, key, mine, theirs, fields):
        for f in fields:
            stats[(cat, f, 'n')] += 1
            if mine.get(f) == theirs.get(f):
                stats[(cat, f, 'eq')] += 1
            else:
                diffs.append((cat, key, f, mine.get(f), theirs.get(f)))

    for r in rd(os.path.join(HERE, 'rerun_posthoc.jsonl')):
        k = r['kind']
        if k == 'full':
            chk('full', (r['task'], r['seed']), r, bfull[(r['task'], r['seed'])], ['val', 'test'])
        elif k == 'posthoc':
            key = (r['task'], r['seed'], r['beta'], r['arm'])
            fields = ['val', 'test', 'bytes', 'budget'] + [f for f in ('ranks', 'ks') if f in r]
            chk('posthoc_final:' + r['arm'], key, r, bf[key], fields)
        elif k == 'ft_final':
            key = (r['task'], r['seed'], r['beta'], r['R'])
            chk('ft_final', key, r, bft[key], ['arm', 'lr', 'val0', 'val', 'test', 'finite'])
    for r in rd(os.path.join(HERE, 'rerun_tune.jsonl')):
        k = r['kind']
        if k == 'posthoc':
            key = (r['task'], r['seed'], r['beta'], r['arm'])
            fields = ['val', 'bytes'] + [f for f in ('ranks', 'ks') if f in r]
            chk('posthoc_tune:' + r['arm'], key, r, bt[key], fields)
        elif k == 'ft_tune':
            key = (r['task'], r['seed'], r['beta'], r['arm'], r['lr'])
            chk('ft_tune', key, r, bftt[key], ['val0', 'val_by_R', 'finite'])
        elif k == 'ft_sep250':
            key = (r['task'], r['seed'], r['beta'], r['arm'], r['lr'])
            chk('ft_sep250_vs_nested', key, {'v': r['val']}, {'v': bftt[key]['val_by_R']['250']}, ['v'])
    for r in rd(os.path.join(HERE, 'rerun_small.jsonl')):
        k = r['kind']
        if k == 'small-dense':
            key = (r['task'], r['seed'], r['beta'], 'small-dense', r['R'])
            chk('small-dense+%d' % r['R'], key, r, bsm[key], ['val', 'test', 'steps', 'lr', 'width'])
        elif k == 'small-dense-q8':
            key = (r['task'], r['seed'], r['beta'], 'small-dense-q8', 0)
            chk('small-dense-q8', key, r, bsm[key], ['val', 'test', 'steps', 'lr', 'width'])
        elif k == 'lora-scratch':
            key = (r['task'], r['seed'], r['beta'])
            chk('lora-scratch', key, r, blo[key], ['val', 'test', 'rank', 'lr', 'steps'])
        elif k == 'sd_tune':
            key = (r['task'], r['seed'], r['beta'], r['lr'], r['steps'])
            chk('small-dense tune', key, r, bsdt[key], ['val'])
    cats = sorted({c for c, _, _ in stats})
    out.append('| category | field | equal / compared |')
    out.append('|---|---|---|')
    tot_n = tot_eq = 0
    for c in cats:
        for f in sorted({f for cc, f, _ in stats if cc == c}):
            n, eq = stats[(c, f, 'n')], stats[(c, f, 'eq')]
            tot_n += n
            tot_eq += eq
            out.append(f'| {c} | {f} | {eq} / {n} |')
    out.append(f'\nTOTAL fields equal: {tot_eq} / {tot_n}')
    keys = {(c, k) for c, k, *_ in diffs}
    out.append(f'rows with any difference: {len(keys)}')
    out.append('\nDifferences (category, key, field, mine, builder):')
    for d in diffs:
        out.append(str(d))
    txt = '\n'.join(out)
    with open(os.path.join(HERE, 'compare_out.txt'), 'w') as f:
        f.write(txt + '\n')
    print(txt[:6000])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
