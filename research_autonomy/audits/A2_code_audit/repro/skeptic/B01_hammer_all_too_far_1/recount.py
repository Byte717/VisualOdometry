"""Skeptic recount for B01: HAMMER mean signed error (places equal) of every published run, read straight from the npz,
and also from the unpacked jsonl, independent of e28_without_diode.read_public."""
import glob
import json
import os

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
JS = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
HAD_CAMERA = {'metric3d_v2', 'metricanything_depthmap'}


def main(argc: int, *argv: str) -> int:
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E, runs, ds, pl = z['E'], z['runs'].astype(str), z['ds'].astype(str), z['pl'].astype(str)
    print('E shape', E.shape, 'runs', len(runs), 'sets', sorted(set(ds)))
    h = ds == 'HAMMER'; places = np.unique(pl[h]); print('HAMMER photos', h.sum(), 'places', len(places), list(places))
    res = {}
    for i, r in enumerate(runs):
        v = E[i] if E.shape[0] == len(runs) else E[:, i]
        v = v[h]; res[r] = (np.nanmean([np.nanmean(v[pl[h] == u]) for u in places]), [np.nanmean(v[pl[h] == u]) for u in places], int(np.isnan(v).sum()))
    K = sorted(r for r in runs if r.endswith('_withK') or r in HAD_CAMERA); S = sorted(r for r in runs if r.endswith('_withK'))
    for lab, sel in (('suffix only', S), ('suffix + HAD_CAMERA', K)):
        m = np.array([res[r][0] for r in sel])
        print(f'{lab}: {len(sel)} runs, too far {int((m > 0).sum())}, smallest {m.min():+.3f} ({sel[int(m.argmin())]}), middle {np.median(m):+.3f}')
    for r in sorted(HAD_CAMERA): print(r, f'{res[r][0]:+.3f}', ' '.join(f'{x:+.3f}' for x in res[r][1]), 'nan', res[r][2])
    print('U runs on HAMMER, too far:', sum(res[r][0] > 0 for r in runs if r not in K), 'of', sum(1 for r in runs if r not in K))
    # cross-check from unpacked jsonl
    if os.path.isdir(JS):
        for r in sorted(HAD_CAMERA) + ['moge2_withK']:
            fs = glob.glob(f'{JS}/{r}/*hammer*') + glob.glob(f'{JS}/{r}/*HAMMER*'); print(r, 'jsonl files', [os.path.basename(f) for f in fs])
            if fs:
                rows = [json.loads(l) for l in open(fs[0])]; print('  keys', list(rows[0].keys())[:12], 'n', len(rows))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
