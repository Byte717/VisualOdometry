"""T00: recount.py (Table 5 cols 1, 2, 4; section 1 per-set constant) re-done with seed 0 (check vs out0) and pooled over many seeds of 2,000 draws.
Data loading copied from preserved/recount_x7/recount_A2_paths.py (same ROOT, same locked filter, same places). Writes nothing."""
import collections, gzip, hashlib, json, re, sys, time
import numpy as np
ROOT = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
REPO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
G1 = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
BIG = ['depth_pro', 'depthpro2', 'depthpro2_h', 'foundationgeo', 'metricanything_pointmap', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'unidepth_v2', 'unik3d']
SMALL = ['depthpro2_s', 'depthpro2_b', 'moge2_vits', 'moge2_vitb', 'unidepth_v2_vits', 'unidepth_v2_vitb', 'unik3d_vits', 'unik3d_vitb']
C, N = .0407, 2000
def locked(f): return int(hashlib.sha256(('v6split1:eth3d:'+f.split('/')[0]).encode()).hexdigest(), 16) % 100 >= 80
def place(s, f):
    p = f.split('/')
    if s in ('KITTI', 'ETH3D'): return p[0]
    if s == 'DIODE': return '/'.join(p[1:4])
    if s == 'HAMMER': return re.match(r'scene\d+', p[0])[0]
    if s == 'NYUv2': return int(f)//8
    if s == 'DDAD': return int(p[1])//80
    return f
def read(run, s):
    o = {}
    for l in open(f'{ROOT}/{run}/{s}.jsonl'):
        r = json.loads(l)
        if s == 'ETH3D' and locked(r['filename']): continue
        v = r['metric_scale']
        if v and np.isfinite(v) and v > 0: o[r['filename']] = -float(np.log(v))
    return o
E, P = {}, {}
for s in SEVEN:
    d = {}
    for m in ['moge2']+BIG+SMALL:
        for q, t in (('U', ''), ('K', '_withK')): d[m, q] = read(m+t, s)
    ids = sorted(set.intersection(*map(set, d.values())))
    E[s] = {k: np.array([v[i] for i in ids]) for k, v in d.items()}; pl = [place(s, i) for i in ids]; u = {x: j for j, x in enumerate(dict.fromkeys(pl))}; P[s] = np.array([u[x] for x in pl])
for s, f in G1.items():
    d, sc = collections.defaultdict(dict), {}
    for r in map(json.loads, gzip.open(f'{REPO}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
        m, q = r['arm'].rsplit('/', 1)
        if m in ['moge2']+BIG: d[m, q][r['id']] = r['e_med']; sc[r['id']] = r['scene']
    ids = sorted(sc); E[s] = {k: np.array([v[i] for i in ids]) for k, v in d.items()}; u = {x: j for j, x in enumerate(dict.fromkeys(sc[i] for i in ids))}; P[s] = np.array([u[sc[i]] for i in ids])
TEN = SEVEN+list(G1)
pm = lambda s, x: np.bincount(P[s], x)/np.bincount(P[s])
PM = {s: {k: pm(s, abs(e)) for k, e in E[s].items()} for s in TEN}
for s in TEN:
    for q in 'UK': PM[s]['shift', q] = pm(s, abs(E[s]['moge2', q]+C))
SIX = [s for s in SEVEN if s != 'KITTI']; NOD = [s for s in SEVEN if s != 'DIODE']
COL = {**{s: [s] for s in TEN}, 'mean7': SEVEN, 'no KITTI': SIX}
def run(seed):
    g = np.random.default_rng(seed); W = {}
    for s in TEN:
        n = P[s].max()+1; W[s] = np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1/n), N)])/n
    A = {s: {k: W[s]@v for k, v in PM[s].items()} for s in TEN}
    gain = lambda S, a, b: 100*(1-sum(A[s][a] for s in S)/sum(A[s][b] for s in S))
    out = {}
    for n, S in COL.items():
        for q in 'UK': out[f'shift {q} {n}'] = gain(S, ('shift', q), ('moge2', q))
    for m in BIG+SMALL:
        for n in ('mean7', 'no KITTI'):
            S = COL[n]; out[f'{m} U {n}'] = gain(S, (m, 'U'), ('moge2', 'U')); out[f'{m} Ushift {n}'] = gain(S, (m, 'U'), ('shift', 'U')); out[f'{m} K {n}'] = gain(S, (m, 'K'), ('moge2', 'K'))
    return out
def main(argc, *argv):
    ns = int(argv[1]); TOL = float(argv[2]); t0 = time.time(); o0 = run(0)
    st = {k: (v[0], *np.percentile(v[1:], [2.5, 97.5])) for k, v in o0.items()}
    near = [k for k, q in st.items() if min(abs(q[1]), abs(q[2])) <= TOL]
    pool = {k: [o0[k][1:]] for k in near}; L = {k: [] for k in near}
    for sd in range(1, ns):
        o = run(sd)
        for k in near: pool[k].append(o[k][1:]); L[k].append(np.percentile(o[k][1:], [2.5, 97.5]))
    print(f'{len(near)} near cells; {ns} seeds x {N} draws; {time.time()-t0:.0f}s')
    for k in near:
        q = st[k]; x = np.concatenate(pool[k]); p = np.percentile(x, [2.5, 97.5]); vv = lambda a, b: 'above' if a > 0 else 'below' if b < 0 else 'holds0'
        sv, pv = vv(q[1], q[2]), vv(*p); same = np.mean([vv(a, b) == sv for a, b in L[k]]) if L[k] else 1
        print(f'{k:36s} seed0 {q[0]:+.1f} [{q[1]:+.2f}, {q[2]:+.2f}] {sv:6s} | pooled [{p[0]:+.2f}, {p[1]:+.2f}] {pv:6s} | share<=0 {np.mean(x<=0)*100:.2f}% | other seeds same {same*100:.0f}%'+('  <== FLIP' if sv != pv else ''))
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
