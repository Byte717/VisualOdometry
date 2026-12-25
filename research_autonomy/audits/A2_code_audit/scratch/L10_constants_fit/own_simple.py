import sys, numpy as np
sys.path.insert(0,'/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public()
def setw(s):
    k=ds==s; u,j,c=np.unique(pl[k],return_inverse=True,return_counts=True); return 1/c[j]/len(c)
def objective(e, sets, kk):
    return sum((setw(s)*np.abs(e[ds==s]+kk)).sum() for s in sets)/len(sets)
def brute_k(e, sets):
    cand=np.unique(-np.concatenate([e[ds==s] for s in sets]))
    # exact minimiser lies at a data point; evaluate objective on all candidates (vectorised per set)
    best=None
    vals=np.zeros(len(cand))
    for s in sets:
        x=e[ds==s]; w=setw(s); o=np.argsort(-x); xs=-x[o]; ws=w[o]; cw=np.cumsum(ws); cwx=np.cumsum(ws*xs)
        # sum w|k - xs| = k*W_le - S_le + (S_tot - S_le) - k*(W_tot - W_le)
        idx=np.searchsorted(xs, cand, side='right'); Wle=np.where(idx>0, cw[idx-1],0); Sle=np.where(idx>0, cwx[idx-1],0)
        vals+= cand*Wle-Sle+(cwx[-1]-Sle)-cand*(cw[-1]-Wle)
    i=np.argmin(vals); return cand[i], vals[i]/len(sets)
for m in ['moge2','unik3d']:
    e=E[m]; tot=0; raw=0; ks={}
    for s in D.SEVEN:
        others=[q for q in D.SEVEN if q!=s]; kk,_=brute_k(e, others); ks[s]=round(kk,4)
        tot+=(setw(s)*np.abs(e[ds==s]+kk)).sum()/7; raw+=(setw(s)*np.abs(e[ds==s])).sum()/7
    print(m, ks, 'own-const err %.4f raw %.4f gain %.2f'%(tot, raw, 100*(1-tot/raw)))
import json
K=json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X4/K42/result.json'))['seven_sets']
for m in ['metricanything_pointmap','moge2']:
    print(m, 'brute hindsight', round(brute_k(E[m], D.SEVEN)[0],4), 'K42', K[m]['constant_hindsight'], 'other six K42', {s: round(v,4) for s,v in K[m]['constant_other_six'].items()})
