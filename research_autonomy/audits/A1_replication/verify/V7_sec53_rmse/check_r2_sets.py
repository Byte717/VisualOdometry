"""Per-set RMSE of the three R2 sets straight from gate1_records (e_med, arm <model>/U), places = scene."""
import gzip
import json
from collections import defaultdict

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'


def main(argc: int, *argv: str) -> int:
    for name, fn in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
        rec = defaultdict(dict); scene = {}
        arms = set()
        with gzip.open(ROOT + f'experiments/R2/gate1_records/{fn}.jsonl.gz', 'rt') as h:
            for line in h:
                r = json.loads(line)
                arms.add(r['arm'])
                rec[r['id']][r['arm']] = r['e_med']; scene[r['id']] = r['scene']
        need = None
        cand = sorted(a for a in arms if a.endswith('/U'))
        m = {k: [a for a in cand if a.split('/')[0].startswith(k)] for k in ('moge2', 'metricanything', 'unidepth', 'unik3d')}
        ids = sorted(i for i in rec if all(m[k] and m[k][0] in rec[i] and rec[i][m[k][0]] is not None for k in m))
        pl = defaultdict(list)
        for i in ids:
            pl[scene[i]].append(i)
        a = []; b = []
        for p, L in pl.items():
            g = lambda k: np.mean([rec[i][m[k][0]] for i in L])
            a.append((g('moge2') + g('metricanything')) / 2); b.append((g('unidepth') + g('unik3d')) / 2)
        a = np.array(a); b = np.array(b); v = (a + b) / 2
        r = lambda x: float(np.sqrt(np.mean(x ** 2)))
        print(f'{name:10s} arms {[m[k][0] for k in m]} photos {len(ids)} places {len(pl)}  RMSE a {r(a):.4f} b {r(b):.4f} avg {r(v):.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
