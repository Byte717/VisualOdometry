"""Descriptive train-log quantities of a heads-objective heal run (design record 4.1 "Descriptive"; read-only):
  mask share  = sum_u w_mask * mask_u / sum_u loss_u   (loss_u = sum_k w_k * term_k,u; the weighted train loss)
  grad ratio  = max_u grad_norm_u / median_u grad_norm_u
  mask term   = the raw mask term at the last logged update / at update 1 (the train-batch analogue of "mask KL at u250
                / u0"; the u0 terms of weights.json are also printed).
usage: python heal_desc.py <heal exp dir> [<heal exp dir> ...]
"""
import csv
import json
import statistics
import sys  # noqa: F401  (main template)
from pathlib import Path


def describe(d: Path) -> dict:
    w = json.loads((d / 'weights.json').read_text())
    wt = w['weights']
    rows = [r for r in csv.DictReader((d / 'train_log.csv').open()) if r.get('update') and r.get('loss')]
    last = {}
    for r in rows:                      # a resumed run may log an update twice: keep the last line of each update
        last[int(r['update'])] = r
    us = sorted(last)
    rec = [last[u] for u in us]
    loss = [float(r['loss']) for r in rec]
    recon = [sum(wt[k] * float(r[k]) for k in ('points', 'mask', 'scale', 'normal')) for r in rec]
    share = {k: sum(wt[k] * float(r[k]) for r in rec) / sum(loss) for k in ('points', 'mask', 'scale', 'normal')}
    g = [float(r['grad_norm']) for r in rec if r.get('grad_norm')]
    return dict(exp=d.name, updates=len(us), first=us[0], last=us[-1], weights=wt,
                max_abs_loss_minus_weighted_terms=max(abs(a - b) for a, b in zip(loss, recon)),
                share_of_weighted_loss=share, grad_max_over_median=max(g) / statistics.median(g),
                mask_term_first=float(rec[0]['mask']), mask_term_last=float(rec[-1]['mask']),
                mask_term_last_over_first=float(rec[-1]['mask']) / float(rec[0]['mask']),
                terms_u0=w.get('terms_u0'), mask_weight_max=w.get('mask_weight_max'))


def main(argc: int, *argv: str) -> int:
    for a in argv[1:]:
        print(json.dumps(describe(Path(a)), indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
