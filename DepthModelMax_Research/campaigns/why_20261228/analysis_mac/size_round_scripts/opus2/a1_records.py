"""Records only (no model): seconds per step, end-of-training loss slope, and how photo-level shape errors compare
between our runs, the copy and the released models on the same development photos."""
import csv
import json
from pathlib import Path

import numpy as np

R = Path('<home>/VisualOdometry/DepthModelMax_Research/campaigns')
OV = R / 'overnight_20261229/rtx4080/experiments'
OLD = [R / 'why_20261228/rtx4080/experiments', R / 'depthpro75_20261227/rtx4080/experiments', R / 'recurrent_depth_20261228/rtx4080/experiments']
ORIG = R / 'depthpro75_20261227/experiments'


def rows(path):
    with open(path) as f:
        return {r['id']: r for r in csv.DictReader(f)}


def train(run, base=OV):
    return [json.loads(l) for l in (base / run / 'train.jsonl').read_text().splitlines()]


def main(argc, *argv):
    print('seconds per step (steps 1000-7000) and the terms, mean over 1,000-step windows')
    for run in ('detail12_all__long', 'detail12_metric_all__long', 'detail12_moge5_all__long', 'detail12_moge5_blur_all__long',
                'detail12_moge5_blur_all_still__long', 'moge_s_blur_all__long'):
        t = train(run)
        a, b = next(x for x in t if x['step'] >= 1000), next(x for x in t if x['step'] >= 7000)
        rate = (b['seconds'] - a['seconds']) / (b['step'] - a['step'])
        keys = [k for k in t[0] if k in ('metric', 'calibrated', 'm_global', 'm_patch_4', 'm_patch_16', 'm_patch_64', 'm_edge3d', 'edge', 'camera', 'global', 'patch_4', 'metric_scale', 'grad_norm')]
        print(run, '%.3f s/step' % rate)
        for k in keys:
            w = [np.mean([x[k] for x in t if lo <= x['step'] < lo + 1000 and k in x]) for lo in range(0, 8000, 1000)]
            print('   %-12s' % k, ' '.join('%7.4f' % v for v in w))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
