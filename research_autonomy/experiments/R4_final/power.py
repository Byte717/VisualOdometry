"""How many sites does a paired test need to see a given gain over the frozen ensemble? Site-to-site spread is taken from Gate 1 and exposed data.
usage: python power.py <dir with zedd,rellis,fiord/arms.jsonl> <out.json>"""
import collections
import json
import sys

import numpy as np


def main(argc, *argv):
    out = {}
    for f in ('zedd', 'rellis', 'fiord'):
        by = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in map(json.loads, open(f'{argv[1]}/{f}/arms.jsonl')):
            if r['arm'].endswith('/U'):
                by[r['scene']][r['id']][r['arm'][:-2]] = abs(r['e_med'])
        a = np.array([np.mean([[v['ensemble'], v['metricanything_pointmap'], v['unik3d']] for v in S.values()], 0) for S in by.values()]); m = a[:, 0].mean()
        for j, n in ((1, 'MetricAnything'), (2, 'UniK3D')):
            sd = float((a[:, j]-a[:, 0]).std(ddof=1)/m); out[f'{f}: ensemble vs {n}'] = dict(sites=len(a), paired_sd_over_mean=sd, sites_for_5pct=int(np.ceil((2.8*sd/.05)**2)), sites_for_10pct=int(np.ceil((2.8*sd/.10)**2)))
    for sd in (.15, .25, .4):
        out[f'assumed paired sd {sd}'] = dict(sites_for_5pct=int(np.ceil((2.8*sd/.05)**2)), sites_for_10pct=int(np.ceil((2.8*sd/.10)**2)))
    [print(k, v) for k, v in out.items()]; json.dump(out, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
