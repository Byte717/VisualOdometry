"""A1b, run on iLab: recompute the per-photo size errors of the 44 public DIMED runs from the downloaded files with the
stored program's definition (code/dimed_store.py and LINES_SPEC.md: e = -ln(metric_scale); the three locked ETH3D scenes
delivery_area, pipes, terrace dropped by name; photos keyed by set and file name) and compare them with
results/dimed_errors/errors_44runs.npz. PASS: every one of the 44 x 4,325 values agrees within 1e-6.
Positive control: a copy of the stored matrix with one run shifted by +2e-6 everywhere and one cell of another run
shifted by +1e-3 must be flagged exactly there, and nowhere else."""
import json
import math
import os
import numpy as np

LOCKED = ('delivery_area', 'pipes', 'terrace')
SETS = ('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER')
TOL = 1e-6


def compare(E_store, E_pub, runs, ds, fn):
    d = np.abs(E_store - E_pub)
    bad = ~(d <= TOL)                       # NaN counts as a mismatch
    cells = [dict(run=runs[j], set=str(ds[i]), file=str(fn[i]), stored=float(E_store[i, j]), public=float(E_pub[i, j]),
                  diff=float(E_store[i, j] - E_pub[i, j])) for i, j in zip(*np.nonzero(bad))]
    per_run = {runs[j]: dict(max_abs_diff=float(np.nanmax(d[:, j])), n_bad=int(bad[:, j].sum())) for j in range(len(runs))}
    return dict(n_values=int(E_store.size), n_bad=int(bad.sum()), max_abs_diff=float(np.nanmax(d)), per_run=per_run,
                mismatches=cells[:2000])


def main(argc: int, *argv: str) -> int:
    root, npz, out = argv[1], argv[2], argv[3]
    z = np.load(npz, allow_pickle=False)
    E, runs, ds, fn = z['E'], [str(r) for r in z['runs']], z['ds'], z['fn']
    pub_runs = sorted(os.listdir(root))
    rep = dict(stored_shape=list(E.shape), stored_nan=int(np.isnan(E).sum()), runs_equal=pub_runs == sorted(runs),
               runs_only_public=sorted(set(pub_runs) - set(runs)), runs_only_stored=sorted(set(runs) - set(pub_runs)))
    pub = {}
    dup = 0
    n_locked = 0
    for r in pub_runs:
        for s in SETS:
            for line in open(os.path.join(root, r, s + '.jsonl')):
                x = json.loads(line)
                f = x['filename']
                if s == 'ETH3D' and f.split('/')[0] in LOCKED:
                    n_locked += 1
                    continue
                k = (r, s, f)
                dup += k in pub
                ms = x['metric_scale']
                pub[k] = -math.log(ms) if (ms is not None and ms > 0) else float('nan')
    keys_pub = {(s, f) for (_, s, f) in pub}
    keys_store = set(zip(map(str, ds), map(str, fn)))
    rep.update(public_records=len(pub), public_duplicates=dup, locked_records_dropped=n_locked,
               photos_public_after_lock=len(keys_pub), photos_stored=len(keys_store),
               photos_only_public=sorted(keys_pub - keys_store)[:50], photos_only_stored=sorted(keys_store - keys_pub)[:50],
               locked_in_store=int(sum(1 for s, f in keys_store if s == 'ETH3D' and f.split('/')[0] in LOCKED)))
    E_pub = np.array([[pub.get((r, str(s), str(f)), float('nan')) for r in runs] for s, f in zip(ds, fn)])
    rep['public_missing_cells'] = int(np.isnan(E_pub).sum())
    res = compare(E, E_pub, runs, ds, fn)
    rep['comparison'] = res
    rep['verdict'] = 'PASS' if (res['n_bad'] == 0 and rep['runs_equal'] and not rep['photos_only_public']
                                and not rep['photos_only_stored']) else 'MISMATCH'
    # positive control
    Ec = E.copy()
    j1, j2 = runs.index('unik3d'), runs.index('moge2_withK')
    i2 = int(np.nonzero(ds == 'HAMMER')[0][17])
    Ec[:, j1] += 2e-6
    Ec[i2, j2] += 1e-3
    pc = compare(Ec, E_pub, runs, ds, fn)
    flagged = {(m['run'], m['file']) for m in pc['mismatches']} if pc['n_bad'] <= 2000 else None
    expected = {('unik3d', str(f)) for f in fn} | {('moge2_withK', str(fn[i2]))}
    rep['positive_control'] = dict(planted='unik3d all photos +2e-6; moge2_withK one HAMMER photo (%s) +1e-3' % fn[i2],
                                   n_flagged=pc['n_bad'], n_expected=len(expected),
                                   flagged_exactly_planted=(pc['n_bad'] == len(expected) and
                                                            (flagged is None or flagged == expected)),
                                   per_run_flagged={k: v['n_bad'] for k, v in pc['per_run'].items() if v['n_bad']})
    rep['positive_control']['passed'] = bool(rep['positive_control']['flagged_exactly_planted'])
    json.dump(rep, open(out, 'w'), indent=1)
    print(json.dumps({k: rep[k] for k in ('verdict', 'stored_shape', 'stored_nan', 'runs_equal', 'public_records',
                                         'public_duplicates', 'locked_records_dropped', 'photos_public_after_lock',
                                         'photos_stored', 'locked_in_store', 'public_missing_cells')}, indent=0))
    print('n_bad', res['n_bad'], 'max_abs_diff', res['max_abs_diff'])
    print('positive control', rep['positive_control'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
