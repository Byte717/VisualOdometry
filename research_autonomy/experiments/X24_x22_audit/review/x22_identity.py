"""Reviewer: identity fields of X22's records only (the error field 'e' is never printed; only whether it is null).
usage: python x22_identity.py <records.jsonl.gz> <sample.json>"""
import gzip, json, sys
from collections import Counter

ID = ('set', 'id', 'place', 'frame', 'model', 'cam', 'fed', 'tokens', 'n', 'n_truth', 'fov_true')

def main(argc, *argv):
    S = json.load(open(argv[2]))['photos']
    want = {(p['set'], p['id']) for p in S}
    keys_seen, fr, ty, cams, models, sets = Counter(), Counter(), {}, Counter(), Counter(), Counter()
    ex = {}
    W = {}
    dup = 0
    with gzip.open(argv[1], 'rt') as f:
        for line in f:
            r = json.loads(line)
            keys_seen[tuple(sorted(r.keys()))] += 1
            fr[r.get('frame')] += 1; cams[r.get('cam')] += 1; models[r.get('model')] += 1; sets[r.get('set')] += 1
            for k in ID:
                if k in r:
                    ty.setdefault(k, set()).add(type(r[k]).__name__)
            if r.get('frame') == 'W' and (r['set'], r['id']) in want:
                k = (r['set'], r['id'], r['model'], r['cam'])
                if k in W:
                    dup += 1
                W[k] = {kk: r.get(kk) for kk in ID} | {'e_is_null': r.get('e') is None}
                ex.setdefault((r['set'], r['model']), {kk: r.get(kk) for kk in ID})
    print('key sets:'); [print('  ', n, k) for k, n in keys_seen.items()]
    print('frames', dict(fr)); print('cams', dict(cams)); print('models', dict(models)); print('sets', dict(sets))
    print('types', {k: sorted(v) for k, v in ty.items()})
    print('duplicate W keys among sampled:', dup)
    models5 = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2')
    miss = [(p['set'], p['id'], m, c) for p in S for m in models5 for c in ('U', 'K') if (p['set'], p['id'], m, c) not in W]
    print('sampled W records missing:', len(miss), miss[:5])
    print('sampled W records with e null:', sum(v['e_is_null'] for v in W.values()))
    print('examples of identity fields (no e):')
    for (s, m), v in sorted(ex.items()):
        if m in ('moge2', 'unik3d', 'foundationgeo'):
            print('  ', s, m, json.dumps(v))
    # fed and tokens per set/model
    fed = Counter((k[0], k[2], json.dumps(v['fed'])) for k, v in W.items())
    print('fed per set/model (distinct values):')
    by = {}
    for (s, m, f), n in fed.items():
        by.setdefault((s, m), []).append((f, n))
    for k in sorted(by):
        print('  ', k, by[k][:4], '...' if len(by[k]) > 4 else '')
    tok = Counter((k[2], v['tokens']) for k, v in W.items())
    print('tokens per model:', dict(tok))
    # n_truth equal across models and cams per photo?
    nt = {}
    for k, v in W.items():
        nt.setdefault((k[0], k[1]), set()).add(v['n_truth'])
    print('photos whose n_truth differs across model/cam:', sum(len(x) > 1 for x in nt.values()))
    cov = [v['n'] / v['n_truth'] for v in W.values() if v['n'] is not None and v['n_truth']]
    print('cover n/n_truth: min %.5f, share == 1: %.3f' % (min(cov), sum(c == 1 for c in cov) / len(cov)))
    return 0

if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
