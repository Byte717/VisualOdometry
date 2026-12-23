"""K50, second count of the saved predictions with separate code: weighted least squares with one constant per set, own random draws. Reads the same truth as the scored run; no head, mark or choice changes. usage (cluster): python recount.py <K3 work dir> <K50 dir>"""
import collections
import json
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    work, out = argv[1:3]; sys.path.insert(0, '.'); import x1_trunk as x1
    R = x1.truth(work); e = np.array([r['e_ens'] for r in R]); t = np.array([r['lpm']-r['e'] for r in R])
    F = np.array([r['family'] for r in R]); S = np.array([r['family']+'|'+r['scene'] for r in R]); K = json.load(open(f'{out}/k50.json')); g = np.random.default_rng(12345)

    def b_over_a(p, mult, m):
        fam = sorted(set(F[m])); w = np.zeros(len(R))
        for f in fam:
            pl = sorted(set(S[F == f])); tot = sum(mult[s] for s in pl)
            for s in pl:
                i = S == s; w[i] = mult[s]/tot/i.sum()
        X = np.column_stack([t, e]+[(F == f).astype(float) for f in fam])[m]; r = np.sqrt(w[m]); c = np.linalg.lstsq(X*r[:, None], p[m]*r, rcond=None)[0]; return c[1]/c[0], c[0]

    for name, m in (('all_sets', np.ones(len(R), bool)), ('without_HAMMER_and_ZEDD', ~np.isin(F, ['HAMMER', 'ZEDD']))):
        for h in ('dinov2_A', 'dinov2_B', 'siglip2_A', 'siglip2_B'):
            z = np.load(f'{out}/{h}_pred.npz'); at = {str(i): j for j, i in enumerate(z['id'])}; p = z['p'].mean(0)[[at[str(r['id'])] for r in R]]; one = collections.Counter(set(S)); v, slope = b_over_a(p, one, m); B = []
            if h == 'siglip2_B':
                for _ in range(600):
                    q = collections.Counter()
                    for f in sorted(set(F)):
                        pl = sorted(set(S[F == f])); q.update(g.choice(pl, len(pl)).tolist())
                    B.append(b_over_a(p, q, m)[0])
            print(name, h, 'share', round(v, 4), 'scored', K[name]['share'][h][0], 'same' if abs(v-K[name]['share'][h][0]) < 1e-4 else 'DIFFERENT', *(['own interval', np.round(np.percentile(B, [2.5, 97.5]), 3).tolist(), 'scored', K[name]['share'][h][1:]] if B else []))
    print('photos', len(R), 'places', len(set(S))); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
