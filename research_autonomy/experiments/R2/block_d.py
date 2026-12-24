"""Block D table: control scale branch against frozen MoGe-2 on exposed benchmarks. usage: python block_d.py <results/blockD> <out.json>
|e| averaged within scene, then over scenes, then over sets; scene bootstrap over 2,000 draws, seeds averaged per image."""
import collections
import json
import sys

import numpy as np

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def main(argc, *argv):
    root = argv[1]; rng = np.random.default_rng(0); out = {}; P, B = [], []
    for d in SETS:
        s = [{r['id']: r for r in map(json.loads, open(f'{root}/s{k}/{d}.jsonl'))} for k in range(3)]; by = collections.defaultdict(list)
        for i, r in s[0].items():
            by[r['scene']].append([abs(r['e_old']), *(abs(q[i]['e_new']) for q in s), r['e_old'], np.mean([q[i]['e_new'] for q in s])])
        a = np.array([np.mean(v, 0) for v in by.values()]); a = np.column_stack([a[:, 0], a[:, 1:4].mean(1), a[:, 1:]]); b = a[rng.integers(0, len(a), (2000, len(a)))].mean(1); m = a.mean(0); P.append(m); B.append(b)
        out[d] = dict(scenes=len(a), old=m[0], new=m[1], seeds=m[2:5].tolist(), bias_old=m[5], bias_new=m[6], gain=[100*(1-m[1]/m[0]), *(100*np.percentile(1-b[:, 1]/b[:, 0], [2.5, 97.5]))])
    p, b = np.mean(P, 0), np.mean(B, 0); out['macro'] = dict(old=p[0], new=p[1], seeds=p[2:5].tolist(), gain=[100*(1-p[1]/p[0]), *(100*np.percentile(1-b[:, 1]/b[:, 0], [2.5, 97.5]))])
    json.dump(out, open(argv[2], 'w'), indent=1, default=float)
    for d, r in out.items():
        print(f"{d:8s} scenes {r.get('scenes', '-')!s:4s} old {r['old']:.3f} new {r['new']:.3f} seeds {np.round(r['seeds'], 3).tolist()} bias {r.get('bias_old', np.nan):+.3f} -> {r.get('bias_new', np.nan):+.3f} gain %.1f [%.1f, %.1f]" % tuple(r['gain']))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
