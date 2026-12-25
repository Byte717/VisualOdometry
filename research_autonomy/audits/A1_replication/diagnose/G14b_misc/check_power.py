"""Diagnosis A1 G14b_misc, rows L524.5 / L524.6.
Recompute the S5 'measured spread' sample sizes from the stored Table 1 records
(experiments/R2/gate1_records/*.jsonl.gz) with (a) the source's method (experiments/R4_final/power.py)
and (b) the replicator's method, and isolate each difference.
Run: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I check_power.py
"""
import collections
import gzip
import json
import os

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
REC = os.path.join(RA, 'experiments/R2/gate1_records')
K2 = (norm.ppf(.975) + norm.ppf(.80)) ** 2


def load(f):
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    n = 0
    for r in map(json.loads, gzip.open(f'{REC}/{f}.jsonl.gz', 'rt')):
        if r['arm'].endswith('/U'):
            by[r['scene']][r['id']][r['arm'][:-2]] = abs(r['e_med']); n += 1
    a = np.array([np.mean([[v['ensemble'], v['metricanything_pointmap'], v['unik3d']] for v in S.values()], 0)
                  for S in by.values()])
    nphot = sum(len(S) for S in by.values())
    return a, nphot


def main(argc, *argv):
    src = json.load(open(os.path.join(RA, 'experiments/R4_final/power.json')))
    out = {}
    for f in ('zedd', 'rellis', 'rellis_nocomp', 'fiord'):
        a, nphot = load(f)
        m_ens = a[:, 0].mean()
        for j, n in ((1, 'MetricAnything'), (2, 'UniK3D')):
            d = a[:, j] - a[:, 0]
            sd = d.std(ddof=1)
            m_ref = a[:, j].mean()
            row = dict(places=len(a), photos=nphot,
                       cv_src=sd / m_ens, n_src_ceil=int(np.ceil((2.8 * sd / m_ens / .05) ** 2)),
                       n_src_exactz=K2 * (sd / m_ens / .05) ** 2,
                       cv_ref=sd / m_ref, n_ref_exactz=K2 * (sd / m_ref / .05) ** 2,
                       n_ref_ceil28=int(np.ceil((2.8 * sd / m_ref / .05) ** 2)),
                       ratio_ref_over_ens=m_ref / m_ens)
            key = f'{f}: ensemble vs {n}'
            sk = key.replace('rellis_nocomp', 'rellis')
            row['power_json_cv'] = src[sk]['paired_sd_over_mean'] if f != 'rellis_nocomp' else None
            row['power_json_n'] = src[sk]['sites_for_5pct'] if f != 'rellis_nocomp' else None
            out[key] = row
            print(key, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    src_set = [out[k]['n_src_ceil'] for k in out if 'nocomp' not in k]
    ref_set = [out[k]['n_ref_exactz'] for k in out if 'nocomp' not in k]
    out['range_source_method'] = [min(src_set), max(src_set)]
    out['range_replicator_method'] = [min(ref_set), max(ref_set)]
    print('range source method (ensemble mean denominator, 2.8, ceil):', out['range_source_method'])
    print('range replicator method (reference mean denominator, exact z):', out['range_replicator_method'])
    json.dump(out, open(os.path.join(HERE, 'check_power.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
