import json, collections, sys, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import c1_score as c1
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/r4_C1/runs'
S = c1.rows([f'{R}/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role']=='stop')
print('families', {f: (len(v), len({r['site'] for r in v})) for f,v in S.items()})
print('shift', c1.shift(S))
# parts
parts = collections.Counter((r['family'], r['part']) for r in map(json.loads, open(f'{R}/b0/gate.jsonl')) if r['role']=='stop' and r['v']==0)
print(parts)
# alternatives: photos equal (no families), sites equal pooled, without CARLA, upper median
e=[];w=[]
for f,Rr in S.items():
    for r in Rr: e.append(-r['old'])
e=np.array(e); print('plain median all views', np.median(e), 'n', len(e))
def wmed(D, upper=False):
    e,w=[],[]
    for R_ in D.values():
        c=collections.Counter(r['site'] for r in R_)
        for r in R_: e.append(-r['old']); w.append(1/len(D)/len(c)/c[r['site']])
    o=np.argsort(e); cc=np.cumsum(np.array(w)[o]); i=np.searchsorted(cc, cc[-1]/2); return np.array(e)[o][i], np.array(e)[o][min(i+1,len(e)-1)], cc[i]/cc[-1]
print('with CARLA', wmed(S)); print('without CARLA', wmed({f:v for f,v in S.items() if f!='CARLA'}))
# sites pooled across families equal
D={'all':[r for v in S.values() for r in v]}; print('sites equal pooled', wmed({'all':[dict(r, site=(f, r['site'])) for f,v in S.items() for r in v]}))
