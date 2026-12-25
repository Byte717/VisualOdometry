"""Second-chance A1 replicator: TUM-Ref, average of four vs MetricAnything, uncut and cut photos.
Reads only copies of iLab per-photo run records results/tumref (uncut) and results/tumref_eval (cut).
Primary reading: per photo, avg e = mean of the signed e_med of the four members (MetricAnything,
FoundationGeo-1.1, UniDepthV2-L, UniK3D-L); gain = 100*(1 - mean|e_avg| / mean|e_MA|); one place,
photos equal; unknown camera (reg U).
"""
import os
import json, sys
import numpy as np

ROOT = os.path.join(os.environ['A1_BUNDLE'], 'second_chance', 'tumref_runs')
M4 = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
ALL = M4 + ['moge2', 'moge2_normal']


def load(way, model):
    d = {}
    for l in open(f'{ROOT}/{way}/{model}.jsonl'):
        if l.strip():
            r = json.loads(l)
            d[(r['id'], r['reg'])] = r
    return d


def main(argc, *argv):
    out = {}
    recs = {w: {m: load(w, m) for m in ALL} for w in ('uncut', 'cut')}
    for w in ('uncut', 'cut'):
        for reg in ('U', 'K'):
            ids = sorted({k[0] for k in recs[w]['metricanything_pointmap'] if k[1] == reg})
            E = {m: np.array([recs[w][m][(i, reg)]['e_med'] for i in ids]) for m in ALL}
            ok = {m: int(sum(1 for i in ids if recs[w][m][(i, reg)]['e_med'] is not None)) for m in ALL}
            avg = np.mean([E[m] for m in M4], axis=0)
            ma = np.abs(E['metricanything_pointmap']).mean()
            out[f'{w}/{reg}'] = dict(n_photos=len(ids), n_ok=ok,
                                     mean_abs={m: float(np.abs(E[m]).mean()) for m in ALL},
                                     avg4_mean_abs=float(np.abs(avg).mean()),
                                     gain_avg4_over_MA_pct=float(100 * (1 - np.abs(avg).mean() / ma)),
                                     median_e={m: float(np.median(E[m])) for m in ALL})
    # how much the cut moves each model (median over photos of |e_uncut - e_cut|, and |median diff|)
    mv = {}
    for m in ALL:
        ids = sorted({k[0] for k in recs['cut'][m] if k[1] == 'U'})
        a = np.array([recs['uncut'][m][(i, 'U')]['e_med'] for i in ids])
        b = np.array([recs['cut'][m][(i, 'U')]['e_med'] for i in ids])
        mv[m] = dict(median_abs_diff=float(np.median(np.abs(a - b))), abs_median_diff=float(abs(np.median(a) - np.median(b))))
    out['move_U_uncut_vs_cut'] = mv
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
