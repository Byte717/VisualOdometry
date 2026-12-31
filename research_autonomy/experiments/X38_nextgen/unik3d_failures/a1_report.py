import collections
import json
import sys

import numpy as np

T = ['moge2', 'foundationgeo', 'metricanything_pointmap', 'unidepth_v2', 'moge2_vitb']


def main(argc: int, *argv: str) -> int:
    rows = [json.loads(l) for l in open(argv[1])]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['cls']].append(r)
    q = lambda a: ' / '.join(f'{x:.3g}' for x in np.quantile(np.array(a, float), [.1, .5, .9])) if len(a) else '-'
    for c, rs in by.items():
        print(f'== {c}: {len(rs)}')
        print('  long side', collections.Counter(max(r['w'], r['h']) for r in rs).most_common(4), 'portrait', np.mean([r['h'] > r['w'] for r in rs]).round(3))
        print('  aspect w/h p10/50/90', q([r['w']/r['h'] for r in rs]))
        print('  mode', collections.Counter(r['mode'] for r in rs).most_common(), 'gray', np.mean([r['gray'] for r in rs]).round(3), 'exif_orient', collections.Counter(r['exif_orient'] for r in rs).most_common(3))
        print('  mean Y', q([r['mean'] for r in rs]), 'std Y', q([r['std'] for r in rs]), 'dark<5', q([r['dark'] for r in rs]), 'sat>250', q([r['sat'] for r in rs]))
        print('  stratum', collections.Counter(r['stratum'] for r in rs).most_common(6), 'fov_rule', collections.Counter(r['fov_rule'] for r in rs).most_common(3))
        print('  shard<60', np.mean([r['shard'] < 60 for r in rs]).round(3))
        for t in T+['unik3d']:
            ok = [r[t] for r in rs if isinstance(r.get(t), dict) and r[t]['med'] is not None]
            if ok:
                print(f'  {t:24s} n={len(ok):4d} median depth m {q([o["med"] for o in ok])}  fov {q([o["fov"] for o in ok])}  med>=300m {np.mean([o["med"] >= 300 for o in ok]):.3f}  med>=1000m {np.mean([o["med"] >= 1000 for o in ok]):.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
