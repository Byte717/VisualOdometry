# independent recount of the C1 point values from the raw per-photo rows (no c1_score helpers except site())
import json, re, collections, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
R=RA+'/results/r4_C1/runs'
SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; FRESH=['ZEDD','RELLIS-3D','FIORD']
def place(f, r):
    i=r['id']
    if f=='HAMMER': return re.match(r'scene\d+', i).group(0)
    if f=='DIODE': return '/'.join(i.split('/')[1:4])
    if f=='NYUv2': return int(i)//8
    if f=='DDAD': return int(i.split('/')[1])//80
    return r['scene']
def load(paths, keep):
    D=[{(r['family'],r['id']):r for r in map(json.loads, open(p)) if r['v']==0 and keep(r)} for p in paths]
    out=collections.defaultdict(lambda: collections.defaultdict(list))
    for k,r in D[0].items():
        f=k[0]; out[f][place(f,r)].append((r['e_old'], [d[k]['e_new'] for d in D]))
    return out
def err(S, fn):  # S: site -> list of (old, news); mean over sites of mean over photos of fn
    return np.mean([np.mean([fn(o,n) for o,n in v]) for v in S.values()])
old=lambda o,n: abs(o); new=lambda o,n: np.mean([abs(x) for x in n]); plus=lambda k: (lambda o,n: abs(o+k))
B={s: load([f'{R}/b{i}/panel/{s}.jsonl' for i in range(3)], lambda r: True)[s] for s in SETS}
F={s: load([f'{R}/b{i}/panel/{s}.jsonl' for i in range(3)], lambda r: True)[s] for s in FRESH}
G=load([f'{R}/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role']=='gate')
T=load([f'{R}/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role']=='stop')
# constant: weighted median of -old, families equal, sites equal, photos equal
e=[];w=[]
for f,S in T.items():
    for s,v in S.items():
        for o,n in v: e.append(-o); w.append(1/len(T)/len(S)/len(v))
e=np.array(e); w=np.array(w); o=np.argsort(e); c=np.cumsum(w[o]); k=e[o][np.searchsorted(c, .5*c[-1])]
# brute-force check of minimiser
grid=np.linspace(k-.01,k+.01,2001); obj=[(w*np.abs(-e+g)).sum() for g in grid]; print('constant', k, 'grid argmin', grid[int(np.argmin(obj))], 'stop sites', sum(len(S) for S in T.values()))
m=lambda D,fn: np.mean([err(S,fn) for S in D.values()])
g=lambda D,a,b: 100*(1-m(D,b)/m(D,a))
print('macro', m(B,old), m(B,new), 'gain', g(B,old,new))
print('over shift', g(B,plus(k),new), 'shift alone', g(B,old,plus(k)), 'refit', g(B,plus(.0469),new))
print('per set', {s: round(g({s:B[s]},old,new),1) for s in SETS})
print('const per set', {s: round(g({s:B[s]},old,plus(k)),1) for s in SETS})
fam={f: (err(S,old), err(S,new)) for f,S in G.items()}; print('gate', {f:(round(a,3),round(b,3), len(G[f])) for f,(a,b) in fam.items()})
print('families better (no CARLA)', sum(b<a for f,(a,b) in fam.items() if f!='CARLA'), 'of', sum(f!='CARLA' for f in fam))
print('fresh', {s: round(g({s:F[s]},old,new),1) for s in FRESH})
nk={s:B[s] for s in SETS if s!='KITTI'}; print('without KITTI', g(nk,old,new), 'const', g(nk,old,plus(k)), 'over const', g(nk,plus(k),new))
