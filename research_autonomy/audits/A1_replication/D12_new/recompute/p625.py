"""P625.6: median over the 40 KITTI photos of |older own run on the uncut photo (x17 field 'old', setting A0, cam U)
- published cut error|. Primary: published MoGe-2 with normals (the MoGe-2 of the 191-photo comparison, S8); alt: moge2."""
import json
import numpy as np
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    R = [json.loads(l) for l in open(ROOT + '/results/x17/records.jsonl')]
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz')
    ds, fn, runs, E = z['ds'].astype(str), z['fn'].astype(str), [str(r) for r in z['runs']], z['E']
    fmap = {f: j for j, f in enumerate(fn) if ds[j] == 'KITTI'}
    out = {}
    for cam, sfx in (('U', ''), ('K', '_withK')):
        sel = [r for r in R if r['setting'] == 'A0' and r['cam'] == cam]
        for run in ('moge2_vitl_normal', 'moge2'):
            d = np.array([abs(r['old'] - E[fmap[r['id']], runs.index(run + sfx)]) for r in sel])
            dn = np.array([abs(r['new'] - E[fmap[r['id']], runs.index(run + sfx)]) for r in sel])
            out[f'{cam}|{run}'] = {'n': len(d), 'median_old': float(np.median(d)), 'median_new': float(np.median(dn))}
    print(json.dumps(out, indent=1))
    json.dump(out, open('p625_out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
