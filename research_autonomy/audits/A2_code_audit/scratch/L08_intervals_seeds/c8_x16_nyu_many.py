"""L08 check 8: X16 (b) NYUv2, true camera, uncut photos: the constant .0407 over MoGe-2 with normals, with 400,000 draws of the 40 places (same counting as beside_constant.py)."""
import json
import os
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x16')
import same_photos as P


def main(argc: int, *argv: str) -> int:
    os.chdir(P.ROOT); E, ds, pl, own, _ = P.D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; e = np.array([rec['moge2_vitl'][k]['full_K']['log_scale'] for k in keys])
    k = s == 'NYUv2'; u = np.unique(p[k]); A = np.array([[np.abs(e[k & (p == v)]+P.D.CONST).mean(), np.abs(e[k & (p == v)]).mean()] for v in u])
    g = np.random.default_rng(7); n = len(u); M = g.multinomial(n, np.full(n, 1/n), 400000)/n@A; x = 100*(1-M[:, 0]/M[:, 1])
    print(f'{n} places; point {100*(1-A[:, 0].mean()/A[:, 1].mean()):.2f}; 400,000 draws: [{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}]; share of draws >= 0: {100*np.mean(x >= 0):.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
