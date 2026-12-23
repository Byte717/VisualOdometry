"""POST HOC readings of Gate 1 (written after the verdict). usage: python g1_post.py <dir with <family>/arms.jsonl> <out.json>
Ensemble against each single model, against the best single model per family chosen in hindsight, and with/without true focal."""
import json
import sys

import numpy as np

import gates


def main(argc, *argv):
    d, _ = gates.load([f'{argv[1]}/{f}/arms.jsonl' for f in ('zedd', 'rellis', 'fiord')], 'gate1'); out = {}
    for b in ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2'):
        q = gates.table(d, b+'/U')['ensemble/U']; out['ensemble vs '+b] = {k: v['gain'] for k, v in q.items() if k != 'ALL rel'}
    q = gates.table(d, 'ensemble/U'); out['true focal vs none, ensemble'] = {k: v['gain'] for k, v in q['ensemble/K'].items() if k != 'ALL rel'}
    t = {f: {m: q[m+'/U'][f]['abs_e'] for m in ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2')} for f in d}; best = {f: min(v, key=v.get) for f, v in t.items()}
    out['best single per family, hindsight'] = dict(best=best, macro=float(np.mean([t[f][best[f]] for f in t])), ensemble=q['ensemble/U']['ALL abs_e']['value'])
    out['signed error, no focal / true focal'] = {f: {m: [round(q[m+'/'+r][f]['bias'], 3) for r in 'UK'] for m in ('ensemble', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2')} for f in d}
    json.dump(out, open(argv[2], 'w'), indent=1)
    for k, v in out.items():
        print(k, {a: ('%+.1f [%.1f, %.1f]' % tuple(b) if isinstance(b, list) else b) for a, b in v.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
