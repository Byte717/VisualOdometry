"""Diagnosis of M685.6 to M685.9 (paper line 685; N954, N994): HAMMER, the two farthest-off scenes, size error e of
'the models' on photos of the empty table ('naked') and with objects, from the same places.
Source: experiments/X28_hammer_ruler/code/step1_join.py line 306, 'scene means, naked photos only, median over models':
per model the mean e over all photos of the scene of that kind, then the median over the five X22 models; frame W
(whole photo), camera K (true) and U. Same input file (results/x22/records.jsonl.gz, sha256 ea51f2..., the copy X28 read).
Prints full precision, the median and the mean over the five models, and the per-model values. Writes nothing but stdout.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B m685_hammer.py"""
import gzip
import json

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']


def main(argc: int, *argv: str) -> int:
    R = {}
    for r in map(json.loads, gzip.open(f'{RA}/results/x22/records.jsonl.gz', 'rt')):
        if r['set'] == 'HAMMER' and r['frame'] == 'W' and r['model'] in MODELS and r['cam'] in 'UK':
            k = (r['model'], r['cam'], r['id']); assert k not in R; R[k] = r['e']
    ids = sorted({k[2] for k in R}); print(f'HAMMER photos {len(ids)}; rows {len(R)} (5 models x 2 cameras x {len(ids)} = {10*len(ids)})')
    naked = lambda i: '_naked_' in i.split('/')[0]
    twin = lambda i: (lambda r, f: (lambda a, b: f'{a}_naked_{b}/{f}')(*r.rsplit('_', 1)))(*i.split('/'))
    idset = set(ids); pairs = [(i, twin(i)) for i in ids if not naked(i) and twin(i) in idset]; print(f'pairs with objects / naked at the same pose: {len(pairs)}')
    for cam in 'KU':
        for s in ('scene5', 'scene10', 'scene3'):
            out = {}
            for lab, sel in (('naked', lambda i: naked(i)), ('with objects', lambda i: not naked(i))):
                ph = [i for i in ids if i.split('_')[0] == s and sel(i)]
                per = np.array([np.mean([R[m, cam, i] for i in ph]) for m in MODELS]); out[lab] = (len(ph), per)
            for lab, (nph, per) in out.items():
                print(f'{cam} {s} {lab:12s}: {nph} photos; median of five {np.median(per):+.6f} (2 dp {np.median(per):+.2f}); mean of five {per.mean():+.6f}; per model ' + ', '.join(f'{m} {v:+.4f}' for m, v in zip(MODELS, per)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
