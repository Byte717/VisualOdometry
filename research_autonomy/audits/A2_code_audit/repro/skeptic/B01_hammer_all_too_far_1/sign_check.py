"""Is the npz column for the two unsuffixed runs built from the jsonl the same way as for moge2_withK? (sign convention)"""
import json

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
JS = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'


def main(argc: int, *argv: str) -> int:
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = z['E'], list(z['runs'].astype(str)), z['ds'].astype(str), z['fn'].astype(str)
    h = np.flatnonzero(ds == 'HAMMER'); at = {fn[i]: i for i in h}
    for r in ('moge2_withK', 'metric3d_v2', 'metricanything_depthmap', 'moge2'):
        rows = [json.loads(l) for l in open(f'{JS}/{r}/HAMMER.jsonl')]
        a = np.array([(E[at[x['filename']], runs.index(r)], x['metric_scale']) for x in rows if x['filename'] in at])
        print(r, len(a), 'corr(E, ln s)', np.corrcoef(a[:, 0], np.log(a[:, 1]))[0, 1].round(4), 'max|E + ln s|', np.abs(a[:, 0]+np.log(a[:, 1])).max().round(6), 'max|E - ln s|', np.abs(a[:, 0]-np.log(a[:, 1])).max().round(6), 'median s', np.median(a[:, 1]).round(4))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
