import gzip, json, numpy as np, sys, collections
R = sys.argv[1]
J = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
M = J['models']
for s, fs in (('ZEDD', ['zedd']), ('RELLIS-3D', ['rellis', 'rellis_nocomp']), ('FIORD', ['fiord'])):
    e = np.array(J['sets'][s]['e']); p = np.array(J['sets'][s]['place'])
    for f in fs:
        rows = [json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt') if l.strip()]
        D = {}
        for r in rows: D.setdefault(r['arm'], {})[r['id']] = r['e_med']
        # match by moge2/U values
        mu = D['moge2/U']; ids = list(mu); v = np.array([mu[i] for i in ids])
        order = []
        for x in e[0]:
            d = np.abs(v - x); k = int(np.argmin(d)); order.append((k, d[k], np.sort(d)[1] if len(d) > 1 else np.inf))
        ks = [o[0] for o in order]
        print(s, f, 'max diff', max(o[1] for o in order), 'min 2nd gap', min(o[2] for o in order), 'unique', len(set(ks)) == len(ks), 'identity order', ks == list(range(len(ks))))
        mids = [ids[k] for k in ks]
        for i, m in enumerate(M):
            w = np.array([D[m + '/U'][x] for x in mids]); print('   ', m, '/U maxdiff', np.max(np.abs(w - e[i])))
        # places vs scenes
        sc = {r['id']: r['scene'] for r in rows}
        pairs = collections.Counter((int(pp), sc[x]) for pp, x in zip(p, mids))
        print('   place->scene one-to-one?', len({a for a, b in pairs}) == len(pairs) == len({b for a, b in pairs}), len(pairs))
    if s == 'RELLIS-3D':
        A = {}; 
        for f in fs:
            A[f] = {}
            for r in (json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt') if l.strip()): A[f][(r['id'], r['arm'])] = r['e_med']
        diff = collections.Counter(k[1] for k in A['rellis'] if abs(A['rellis'][k] - A['rellis_nocomp'].get(k, np.nan)) > 1e-12 or k not in A['rellis_nocomp'])
        print('rellis vs nocomp differing arms', dict(diff))
