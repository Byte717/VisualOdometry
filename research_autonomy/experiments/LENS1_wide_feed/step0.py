"""LENS-1 step 0 (STEP0.md): e_K on L's window for T, L, P2, RL, RC from X23's records; drive-equal means, drive bootstrap.
usage: python step0.py <X23 records.jsonl>"""
import collections
import json
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    R = [json.loads(l) for l in open(argv[1])]
    R = [r for r in R if r.get('arm') in ('T', 'L', 'P2', 'RL', 'RC') and r.get('kind') != 'x17ref']
    by = collections.defaultdict(dict)
    for r in R:
        by[r['id']][r['arm']] = r
    ids = sorted(i for i in by if all(a in by[i] for a in ('T', 'L', 'P2', 'RL', 'RC')))
    drives = np.array([by[i]['T']['scene'] for i in ids]); D = sorted(set(drives))
    def arr(arm, key):
        return np.array([by[i][arm]["win"]["L"][key] for i in ids])
    def dmean(x, sel=None):
        return float(np.mean([x[drives == d].mean() for d in D]))
    rng = np.random.default_rng(20261225)
    draws = [rng.choice(len(D), len(D), replace=True) for _ in range(10000)]
    def ci(x):
        per = np.array([x[drives == d].mean() for d in D])
        b = np.array([per[k].mean() for k in draws])
        return float(per.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))
    e = {a: arr(a, 'e_K') for a in ('T', 'L', 'P2', 'RL', 'RC')}
    print(f'{len(ids)} photos, {len(D)} drives; e_K on L\'s window (K shift solved on the window), drive-equal means')
    for a in e:
        print(f'   {a:3s} {dmean(e[a]):+.4f}')
    cut, dP2, move = ci(e['L']-e['T']), ci(e['P2']-e['L']), ci(e['P2']-e['T'])
    F = max(abs(dmean(e['RL']-e['L'])), abs(dmean(e['RC']-e['L'])))
    print(f'cut = L - T {cut[0]:+.4f} [{cut[1]:+.4f}, {cut[2]:+.4f}]')
    print(f'delta_P2 = P2 - L {dP2[0]:+.4f} [{dP2[1]:+.4f}, {dP2[2]:+.4f}]')
    print(f'move = P2 - T {move[0]:+.4f} [{move[1]:+.4f}, {move[2]:+.4f}]')
    print(f'floor F = max(|RL - L|, |RC - L|) = {F:.4f}  (RL - L {dmean(e["RL"]-e["L"]):+.4f}, RC - L {dmean(e["RC"]-e["L"]):+.4f})')
    if abs(cut[0]) <= 3*F:
        mark = 'UNREADABLE (|cut| <= 3F)'
    elif abs(dP2[0]) <= .015 and (move[1] > 0 or move[2] < 0) and abs(move[0]) > 3*F:
        mark = 'SHAPE-LIKE: ask the team lead about step 1'
    elif abs(dP2[0]) > .015 and (dP2[1] > .015 or dP2[2] < -.015):
        mark = 'NOT SHAPE-LIKE: step 1 stays held'
    else:
        mark = 'NOT DECIDED'
    print('MARK:', mark)
    fr = {a: np.array([by[i][a]['frame']['e_K'] for i in ids]) for a in ('T', 'L', 'P2')}
    print('description, frame-wide e_K (each arm on its own truth pixels): ' + ', '.join(f'{a} {dmean(fr[a]):+.4f}' for a in fr))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
