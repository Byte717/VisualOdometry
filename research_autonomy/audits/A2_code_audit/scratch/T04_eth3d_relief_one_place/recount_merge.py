"""Own recount for X7, written before reading X7_ideas.md or any x7_*.py. One value per place and run; draws of places inside each set."""
import collections, gzip, hashlib, json, re, sys
import numpy as np
ROOT = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
REPO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
G1 = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
BIG = ['depth_pro', 'depthpro2', 'depthpro2_h', 'foundationgeo', 'metricanything_pointmap', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'unidepth_v2', 'unik3d']
SMALL = ['depthpro2_s', 'depthpro2_b', 'moge2_vits', 'moge2_vitb', 'unidepth_v2_vits', 'unidepth_v2_vitb', 'unik3d_vits', 'unik3d_vitb']
CAM = ['metric3d_v2', 'metricanything_depthmap']
C, SEED = .0407, int(sys.argv[1]) if len(sys.argv) > 1 else 0; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; MERGE = int(sys.argv[3]) if len(sys.argv) > 3 else 1; import os

def locked(f): return int(hashlib.sha256(('v6split1:eth3d:'+f.split('/')[0]).encode()).hexdigest(), 16) % 100 >= 80

def place(s, f):
    p = f.split('/')
    if s in ('KITTI', 'ETH3D'): return 'relief' if MERGE and p[0] == 'relief_2' else p[0]
    if s == 'DIODE': return '/'.join(p[1:4])
    if s == 'HAMMER': return re.match(r'scene\d+', p[0])[0]
    if s == 'NYUv2': return int(f)//8
    if s == 'DDAD': return int(p[1])//80
    return f                                                                    # iBims-1: every photo is its own place

def read(run, s):
    o, bad = {}, 0
    for l in open(f'{ROOT}/{run}/{s}.jsonl'):
        r = json.loads(l)
        if s == 'ETH3D' and locked(r['filename']): continue
        v = r['metric_scale']
        if v and np.isfinite(v) and v > 0: o[r['filename']] = -float(np.log(v))
        else: bad += 1
    return o, bad

E, P, miss = {}, {}, []                                                       # E[set][(run, 'U'|'K')] = e per photo, P[set] = place index per photo
for s in SEVEN:
    d = {}
    for m in ['moge2']+BIG+SMALL:
        for q, t in (('U', ''), ('K', '_withK')):
            d[m, q], b = read(m+t, s)
            if b: miss.append((s, m, q, b))
    for m in CAM: d[m, 'K'], _ = read(m, s)
    ids = sorted(set.intersection(*map(set, d.values()))); assert all(len(x) == len(ids) for x in d.values()), (s, len(ids), {k: len(v) for k, v in d.items()})
    E[s] = {k: np.array([v[i] for i in ids]) for k, v in d.items()}; pl = [place(s, i) for i in ids]; u = {x: j for j, x in enumerate(dict.fromkeys(pl))}; P[s] = np.array([u[x] for x in pl])
for s, f in G1.items():
    d, sc = collections.defaultdict(dict), {}
    for r in map(json.loads, gzip.open(f'{REPO}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
        m, q = r['arm'].rsplit('/', 1)
        if m in ['moge2']+BIG: d[m, q][r['id']] = r['e_med']; sc[r['id']] = r['scene']
    ids = sorted(sc); assert all(len(x) == len(ids) for x in d.values())
    E[s] = {k: np.array([v[i] for i in ids]) for k, v in d.items()}; u = {x: j for j, x in enumerate(dict.fromkeys(sc[i] for i in ids))}; P[s] = np.array([u[sc[i]] for i in ids])
TEN = SEVEN+list(G1)
pm = lambda s, x: np.bincount(P[s], x)/np.bincount(P[s])                       # photo -> place mean
g = np.random.default_rng(SEED); W = {}
for s in TEN:
    n = P[s].max()+1; W[s] = np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1/n), N)])/n
A = {s: {k: W[s]@pm(s, abs(e)) for k, e in E[s].items()} for s in TEN}         # mean |e|, row 0 = the data, rows 1.. = draws
for s in TEN:
    for q in 'UK': A[s]['shift', q] = W[s]@pm(s, abs(E[s]['moge2', q]+C))
ci = lambda v: [float(x) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
def gain(S, a, b, both=False):                                                # S list of sets; mean over sets first, then the ratio
    v = 100*(1-sum(A[s][a] for s in S)/sum(A[s][b] for s in S)); return v if both else ci(v)
SIX = [s for s in SEVEN if s != 'KITTI']; COL = {**{s: [s] for s in TEN}, 'mean7': SEVEN, 'no KITTI': SIX, 'mean3': list(G1), 'mean10': TEN}
out = dict(photos={s: len(P[s]) for s in TEN}, places={s: int(P[s].max()+1) for s in TEN}, missing=miss, seed=SEED)
f = lambda v: '%+.1f [%+.1f, %+.1f]' % tuple(v)
print('photos', out['photos'], sum(len(P[s]) for s in SEVEN), '\nplaces', out['places'], 'missing', miss)
print('\n1. shift against MoGe-2'); out['shift'] = {}
for n, S in COL.items():
    o = {q: gain(S, ('shift', q), ('moge2', q)) for q in 'UK'}; o['K-U'] = ci(gain(S, ('shift', 'K'), ('moge2', 'K'), 1)-gain(S, ('shift', 'U'), ('moge2', 'U'), 1))
    o['err'] = {f'{m}/{q}': float(np.mean([A[s][m, q][0] for s in S])) for m in ('moge2', 'shift') for q in 'UK'}; o['bias'] = {q: float(np.mean([(W[s][0]@pm(s, E[s]['moge2', q])) for s in S])) for q in 'UK'}
    o['sites_better'] = {q: float(np.mean([(pm(s, abs(E[s]['moge2', q]+C)) < pm(s, abs(E[s]['moge2', q]))).mean() for s in S])) for q in 'UK'}
    out['shift'][n] = o; print(f'{n:10s}', 'U', f(o['U']), ' K', f(o['K']), ' K-U', f(o['K-U']), {k: round(v, 4) for k, v in o['err'].items()}, 'bias', {k: round(v, 3) for k, v in o['bias'].items()})
print('\n2/3. gains'); out['gain'] = {}
for m in BIG+SMALL+CAM:
    out['gain'][m] = {}
    for n, S in COL.items():
        if not all((m, 'K') in A[s] for s in S): continue
        o = dict(K=gain(S, (m, 'K'), ('moge2', 'K')), Kshift=gain(S, (m, 'K'), ('shift', 'K')), errK=float(np.mean([A[s][m, 'K'][0] for s in S])))
        if (m, 'U') in A[S[0]]:
            o.update(U=gain(S, (m, 'U'), ('moge2', 'U')), Ushift=gain(S, (m, 'U'), ('shift', 'U')), errU=float(np.mean([A[s][m, 'U'][0] for s in S])))
            o['K-U'] = ci(gain(S, (m, 'K'), ('moge2', 'K'), 1)-gain(S, (m, 'U'), ('moge2', 'U'), 1)); o['K-Ushift'] = ci(gain(S, (m, 'K'), ('moge2', 'K'), 1)-gain(S, (m, 'U'), ('shift', 'U'), 1))
        else: o['K_vs_shiftU'] = gain(S, (m, 'K'), ('shift', 'U')); o['K_vs_U'] = gain(S, (m, 'K'), ('moge2', 'U'))
        out['gain'][m][n] = o; print(f'{m:24s} {n:10s}', ' | '.join(f'{k} {f(v)}' for k, v in o.items() if isinstance(v, list)))
    if (m, 'U') in A['KITTI']: out['gain'][m]['mean_of_ratios'] = {q: float(np.mean([gain([s], (m, q), ('moge2', q))[0] for s in SEVEN])) for q in 'UK'}
print('\n4. lines'); out['lines'] = {}; L = {'MoGe': ['moge2', 'metricanything_pointmap'], 'Uni': ['unidepth_v2', 'unik3d']}
def rank(x): return np.unique(x, return_inverse=True)[1]
for s in TEN:
    out['lines'][s] = {}
    for q in 'UK':
        a, b = (pm(s, np.mean([E[s][m, q] for m in L[l]], 0)) for l in L); w = W[s]; ma, mb, aa, bb, ab = (w@x for x in (a, b, a*a, b*b, a*b))
        c = 2*ab/(aa+bb); cp = 2*(ab-ma*mb)/(aa-ma**2+bb-mb**2); o = dict(avg_MoGe=ci(ma), avg_Uni=ci(mb), avg_diff=ci(ma-mb), c=ci(c), c_place=ci(cp), rms=[float(np.sqrt(aa[0])), float(np.sqrt(bb[0]))])
        out['lines'][s][q] = o; print(f'{s:10s} {q}', ' | '.join(k+' '+('[%+.3f, %+.3f, %+.3f]' % tuple(v) if len(v) == 3 else '%.3f %.3f' % tuple(v)) for k, v in o.items()))
json.dump(out, open(f'{os.path.dirname(os.path.abspath(__file__))}/rc_s{SEED}_n{N}_m{MERGE}.json', 'w'), indent=1)
