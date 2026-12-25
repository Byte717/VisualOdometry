"""X24 follow-up scoring by the marks fixed in FOLLOWUP_PP.md (committed before the rerun).
usage (from the X24 folder): python code/pp_score.py > pp_result.out.txt"""
import gzip
import hashlib
import json

import numpy as np


def main(argc: int, *argv: str) -> int:
    print('X24 follow-up, principal point (FOLLOWUP_PP.md, committed 38e96b2 before the run)')
    print('sha256 pp.jsonl', hashlib.sha256(open('records_pp/pp.jsonl', 'rb').read()).hexdigest())
    R = [json.loads(l) for l in open('records_pp/pp.jsonl')]
    for r in R:
        if 'run' in r:
            print(' run', {k: v for k, v in r.items() if k != 'code'})
    A = {r['id']: r for r in R if r.get('arm') == 'A'}; B = {r['id']: r for r in R if r.get('arm') == 'B'}
    mine = {}
    for l in open('records/x24_unik3d.jsonl'):
        r = json.loads(l)
        if r.get('frame') == 'W' and r['set'] == 'KITTI' and r['cam'] == 'K':
            mine[r['id']] = r
    x22 = {}
    with gzip.open('../../results/x22/records.jsonl.gz', 'rt') as f:
        for l in f:
            r = json.loads(l)
            if r['set'] == 'KITTI' and r['frame'] == 'W' and r['model'] == 'unik3d' and r['cam'] == 'K' and r['id'] in mine:
                x22[r['id']] = r
    ids = sorted(mine); print('photos: X24', len(ids), 'A', len(A), 'B', len(B), 'X22', len(x22), 'lost', sum(1 for r in R if r.get('e') is None and 'arm' in r))
    ctrl = np.array([B[i]['e']-mine[i]['e'] for i in ids]); dA = np.array([A[i]['e']-x22[i]['e'] for i in ids]); ab = np.array([A[i]['e']-B[i]['e'] for i in ids])
    nt = all(A[i]['n_truth'] == x22[i]['n_truth'] == B[i]['n_truth'] for i in ids)
    c_ok = np.median(np.abs(ctrl)) <= .0005
    p1 = np.median(np.abs(dA)) <= .002 and np.max(np.abs(dA)) <= .02 and np.sum(np.abs(dA) > .02) < 2 and nt
    p2 = .00098 <= ab.mean() <= .00198
    print(f'control B vs X24: middle |d| {np.median(np.abs(ctrl)):.5f} largest {np.max(np.abs(ctrl)):.5f} -> {"holds" if c_ok else "FAILS"} (limit .0005)')
    print(f'1. A vs X22: middle |d| {np.median(np.abs(dA)):.5f}  mean d {dA.mean():+.5f}  largest {np.max(np.abs(dA)):.5f}  photos >.02 {int(np.sum(np.abs(dA) > .02))}  n_truth equal {nt} -> {"same" if p1 else "not same"}')
    print(f'2. paired mean e_A - e_B {ab.mean():+.5f} (middle {np.median(ab):+.5f}, sd {ab.std(ddof=1):.5f}); window [+.00098, +.00198] -> {"inside" if p2 else "outside"}')
    print('also: B vs X22 (X24 convention on this GPU), middle |d|', f'{np.median(np.abs(np.array([B[i]["e"]-x22[i]["e"] for i in ids]))):.5f}')
    print('MARK:', 'no mark (control failed)' if not c_ok else ('PASS: the principal-point convention explains the KITTI cell' if (p1 and p2) else 'KILL: the convention does not explain the cell'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
