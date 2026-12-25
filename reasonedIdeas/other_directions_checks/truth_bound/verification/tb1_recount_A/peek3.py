import gzip, json, numpy as np, sys, collections
R = sys.argv[1]
for f in ['zedd', 'rellis', 'rellis_nocomp', 'fiord']:
    rows = [json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt') if l.strip()]
    print(f, len(rows), 'keys', sorted(rows[0].keys()))
    print('  example', {k: (v if not isinstance(v, (list, dict)) else type(v).__name__) for k, v in rows[0].items()})
    c = collections.Counter(r['arm'] for r in rows); print('  arms', dict(c))
    ids = [r['id'] for r in rows if r['arm'] == 'moge2/U']; print('  n moge2/U', len(ids), 'unique', len(set(ids)), ids[:3])
    nn = sum(1 for r in rows if r.get('e_med') is None or (isinstance(r.get('e_med'), float) and np.isnan(r['e_med']))); print('  null e_med', nn)
