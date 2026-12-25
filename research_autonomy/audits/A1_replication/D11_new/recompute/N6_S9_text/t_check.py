import sys, time
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text')
import numpy as np
from s9lib import *
t=time.time(); d=Data(); print('load', round(time.time()-t,1),'s')
print('places', dict(zip(SETS, d.P.tolist())), 'photos', d.N)
print('runs18', d.runs18, len(d.runs18))
print('whole keys', sorted(k for k in d.err if k[0]=='whole'))
en=Engine(d)
D0=d.draws('data',0,1)
# brute-force check of own constant at data for moge2 cut U, held-out set KITTI
e=d.err[('cut','U','moge2')]
others=[j for j in range(7) if j!=1]
k=d.own_k(e,D0,others)[0]
mask=np.isin(d.setid,others)
def obj(kk):
    pm=d.place_mean(np.abs(e+kk)); return sum(pm[d.poff[j]:d.poff[j]+d.P[j]].mean() for j in others)
cands=-e[mask]; vals=np.array([obj(c) for c in cands]); kb=cands[vals.argmin()]
print('own k bisection', k, 'brute', kb, obj(k), vals.min())
# timing own constants at B=10000
D=d.draws('rules',20261223,10000)
t=time.time(); S=d.scores_own(e,D,SETS); print('own 7 sets B=10000', round(time.time()-t,1),'s')
