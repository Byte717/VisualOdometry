"""verify_E34_r1: compare reproduced E3 score rows (results/verify_E34_r1.jsonl) and nets with the builder's."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'code'))
import common as C  # noqa: E402


def maxdiff(a, b):
    if isinstance(a, dict):
        return max(maxdiff(a[k], b[k]) for k in a)
    if a is None or b is None:
        return 0.0 if a == b else float('inf')
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def main(argc: int, *argv: str) -> int:
    mine = {(r['net'], r['seed']): r for r in C.read_jsonl('verify_E34_r1') if r.get('kind') == 'score'}
    theirs = {(r['net'], r['seed']): r for r in C.read_jsonl('e3_importance') if r.get('kind') == 'score'}
    worst = 0.0
    for k, r in sorted(mine.items()):
        t = theirs[k]
        d = {f: maxdiff(r[f], t[f]) for f in ('val_acc', 'val_loss', 'test_acc', 'scores', 'baselines')}
        d['truth'] = maxdiff({x: r['truth'][x] for x in r['truth'] if x != 'ranks_used'},
                             {x: t['truth'][x] for x in r['truth'] if x != 'ranks_used'})
        sd1 = torch.load(os.path.join(C.ROOT, r['state_dict']), weights_only=True)
        sd2 = torch.load(os.path.join(C.ROOT, t['state_dict']), weights_only=True)
        d['state_dict'] = max(float((sd1[n] - sd2[n]).abs().max()) for n in sd1)
        worst = max(worst, max(d.values()))
        print(k, 'code mine', r['code'], 'theirs', t['code'], {a: f'{b:.2e}' for a, b in d.items()})
    print('worst abs difference over all compared fields:', worst)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
