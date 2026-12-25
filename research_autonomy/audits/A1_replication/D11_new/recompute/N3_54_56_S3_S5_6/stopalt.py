import sys, json, collections
sys.path.insert(0, '.')
from lib import *
base = [json.loads(l) for l in open(ROOT + '/results/r4_C1/runs/b0/gate.jsonl')]
stop = [r for r in base if r['role'] == 'stop']
def famq(rows, f):
    fams = sorted(set(r['family'] for r in rows)); out = []
    for fm in fams:
        acc = collections.defaultdict(list)
        for r in rows:
            if r['family'] == fm: acc[r['scene']].append(r['e_old'])
        out.append(f(acc))
    return fams, out
fams, means = famq(stop, lambda acc: np.mean([np.mean(v) for v in acc.values()]))
print('family-equal mean signed e (sites equal):', -np.mean(means), dict(zip(fams, np.round(means, 4))))
def fitv(rows):
    b = Bench(); sets = sorted(set(r['family'] for r in rows))
    for s in sets:
        rs = [r for r in rows if r['family'] == s]
        b.add_set(s, [str(k) for k in range(len(rs))], [r['scene'] for r in rs]); b.add('m', s, [r['e_old'] for r in rs])
    return float(fit_const(b, 'm', sets, ones(b, sets), sets)[0])
print('v0 only fit:', fitv([r for r in stop if r['v'] == 0]), 'v1 only:', fitv([r for r in stop if r['v'] == 1]))
