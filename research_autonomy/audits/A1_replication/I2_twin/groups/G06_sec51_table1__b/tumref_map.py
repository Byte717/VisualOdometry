"""TUM-Ref cut photos: average of four as the averaged map (arm 'ensemble/U' of the dry run of the Gate 1 pipeline,
copied read-only from iLab results/dry/tumref/arms.jsonl), and the mean-of-signed-e reading for comparison."""
import json
import os

import numpy as np

HERE = os.environ['A1_WORK']


def main(argc, *argv):
    A = {}
    for l in open(os.path.join(os.environ['A1_BUNDLE'], 'G06_sec51_table1__b', 'raw_ilab', 'dry_tumref', 'arms.jsonl')):
        r = json.loads(l)
        A.setdefault(r['arm'], {})[r['id']] = r['e_med']
    ids = sorted(set.intersection(*[set(v) for v in A.values()]))
    four = ['metricanything_pointmap/U', 'foundationgeo/U', 'unidepth_v2/U', 'unik3d/U']
    ens = np.array([A['ensemble/U'][i] for i in ids])
    ma = np.array([A['metricanything_pointmap/U'][i] for i in ids])
    mean_e = np.mean([[A[m][i] for i in ids] for m in four], axis=0)
    out = dict(photos=len(ids), arms=sorted(A),
               map_level=dict(M_avg=float(np.abs(ens).mean()), M_MA=float(np.abs(ma).mean()),
                              gain=float(100 * (1 - np.abs(ens).mean() / np.abs(ma).mean()))),
               mean_signed_e_dry=dict(M_avg=float(np.abs(mean_e).mean()),
                                      gain=float(100 * (1 - np.abs(mean_e).mean() / np.abs(ma).mean()))),
               ens_minus_meane_median=float(np.median(ens - mean_e)),
               ens_minus_meane_maxabs=float(np.max(np.abs(ens - mean_e))))
    json.dump(out, open(os.path.join(HERE, 'tumref_map.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
