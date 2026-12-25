"""Independent recomputation of paper_numbers.py part 1/2/4 point values (audit A2, C01_pn1). Read-only."""
import gzip, json, os, re, itertools, collections
import numpy as np
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LOCK = ('delivery_area', 'pipes', 'terrace')

def load(run):
    out = {}
    for s in SEVEN:
        for l in open(f'{PUB}/{run}/{s}.jsonl'):
            r = json.loads(l); f = r['filename']
            if s == 'ETH3D' and f.split('/')[0] in LOCK: continue
            v = r['metric_scale']
            if v is not None and v > 0: out[s, f] = -np.log(v)
    return out

def site(s, f):
    p = f.split('/')
    if s in ('KITTI', 'ETH3D'): return p[0]
    if s == 'DIODE': return '/'.join(p[1:4])
    if s == 'HAMMER': return re.match(r'scene\d+', p[0]).group(0)
    if s == 'NYUv2': return int(f)//8
    if s == 'DDAD': return int(p[1])//80
    return f

G = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
def gate(arm, models):
    E = {m: {} for m in models}; P = {}
    for s, g in G.items():
        for l in gzip.open(f'{ROOT}/experiments/R2/gate1_records/{g}.jsonl.gz', 'rt'):
            r = json.loads(l); m, a = r['arm'].rsplit('/', 1)
            if a == arm and m in E: E[m][s, r['id']] = r['e_med']; P[s, r['id']] = r['scene']
    return E, P

M4 = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d']
for arm in 'UK':
    E = {m: load(m + ('_withK' if arm == 'K' else '')) for m in M4}
    E3, P3 = gate(arm, M4)
    for m in M4: E[m].update(E3[m])
    keys = set.intersection(*[set(v) for v in E.values()])
    places = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in keys:
        s, f = k; pl = P3[k] if k in P3 else site(s, f)
        places[s][pl].append([E[m][k] for m in M4])
    print('arm', arm, 'photos', len(keys))
    R = []
    for s in SEVEN + list(G):
        X = np.array([[np.mean(np.array(v)[:, :2]), np.mean(np.array(v)[:, 2:])] for v in places[s].values()])
        a, b = X[:, 0], X[:, 1]
        c = 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b)); ac, bc = a-a.mean(), b-b.mean(); cp = 2*np.mean(ac*bc)/(np.mean(ac*ac)+np.mean(bc*bc))
        A, B, V = np.sqrt(np.mean(a*a)), np.sqrt(np.mean(b*b)), np.sqrt(np.mean(((a+b)/2)**2)); R.append((A, B, V))
        print(f'  {s} ({len(X)}) a {a.mean():+.3f} b {b.mean():+.3f} c {c:.2f} c_place {cp:.2f} cut_pooled {100*(1-V/np.sqrt((A*A+B*B)/2)):.1f} better {100*(1-V/min(A,B)):.1f} rmsA {A:.3f} rmsB {B:.3f}')
    R = np.array(R); print('  mean rms', R.mean(0).round(3))

# part 2 point values, three later sets
for arm in 'UK':
    names = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo', 'ensemble']
    E3, P3 = gate(arm, names); keys = set.intersection(*[set(v) for v in E3.values()])
    err = {}
    for m in names:
        per = []
        for s in G:
            d = collections.defaultdict(list)
            for k in keys:
                if k[0] == s: d[P3[k]].append(abs(E3[m][k]))
            per.append(np.mean([np.mean(v) for v in d.values()]))
        err[m] = per
    print('arm', arm, {m: (np.round(v, 3).tolist(), round(np.mean(v), 3)) for m, v in err.items()})
    for m in names[:5]: print('   gain of ensemble over', m, round(100*(1-np.mean(err['ensemble'])/np.mean(err[m])), 1), ' w/o RELLIS', round(100*(1-np.mean([err['ensemble'][0], err['ensemble'][2]])/np.mean([err[m][0], err[m][2]])), 1))
    for m in ('unik3d', 'unidepth_v2'): print('   ', m, 'over moge2', round(100*(1-np.mean(err[m])/np.mean(err['moge2'])), 1), 'w/o RELLIS', round(100*(1-np.mean([err[m][0], err[m][2]])/np.mean([err['moge2'][0], err['moge2'][2]])), 1))
