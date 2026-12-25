"""X25, after the judging, description only: the gain of MetricAnything over plain MoGe-2 without the camera on whole photos, at most and at few tokens, with each data set left out in turn (raised by the reviewer of RESULT.md). Places, weights and redraws as in judge.py.
usage: python after_leave_one_out.py"""
import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.dont_write_bytecode = True; sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D


def main(argc: int, *argv: str) -> int:
    P, ds, pl, _, _ = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {t: j for j, t in enumerate(zip(ds.tolist(), fn.tolist()))}; two = ('moge2', 'metricanything_pointmap'); Z = np.full((len(ds), 4), np.nan)
    for c, m in enumerate(two): Z[ds == 'DIODE', c] = np.abs(P[m][ds == 'DIODE'])       # most tokens: X22's records, DIODE the published errors
    for path, col, level in ((f'{ROOT}/results/x22/records.jsonl.gz', 0, 'top'), (f'{ROOT}/results/x25/records.jsonl.gz', 2, 'low')):
        for r in map(json.loads, gzip.open(path, 'rt')):
            if r['model'] in two and r['frame'] == 'W' and r['cam'] == 'U' and r.get('level', 'top') == level and (r['set'], r['id']) in at: Z[at[r['set'], r['id']], col+two.index(r['model'])] = abs(r['e'])
    assert np.isfinite(Z).all(), np.isnan(Z).sum(0); M = D.means(Z, ds, pl)
    print('left out | most tokens | few tokens')
    for o in (None, *D.SEVEN): S = [s for s in D.SEVEN if s != o]; print(f'{o or "none"} | {D.t(D.gain(M, 1, 0, S))} | {D.t(D.gain(M, 3, 2, S))}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
