"""Brute-force check of own_constant draw rows against e28_without_diode_2.own_constant (first 30 draws)."""
import numpy as np, sys
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{R}/code/x12')
import e28_without_diode as D, e28_without_diode_2 as D2
E, ds, pl, own, _ = D.read_public(); e=E['moge2']; ND=30
for S in (D.SEVEN, D.SIX):
    out,first=D2.own_constant(e, ds, pl, S, ND, chunk=7)
    # brute force with same multinomial draws
    W={}
    for i,s in enumerate(D.SEVEN):
        if s in S:
            k=ds==s; u,j,c=np.unique(pl[k],return_inverse=True,return_counts=True); n=len(c)
            M=np.vstack([np.ones(n), np.random.default_rng([D.SEED,i]).multinomial(n,np.full(n,1/n),D.DRAWS)[:ND]])
            W[s]=(M[:,j]/c[j][None,:])/n   # rows x photos of set
    bf=np.zeros(ND+1)
    for a in range(ND+1):
        tot=0
        for s in S:
            oth=[q for q in S if q!=s]; x=np.concatenate([-e[ds==q] for q in oth]); w=np.concatenate([W[q][a] for q in oth])
            cand=np.unique(x[w>0]); obj=np.array([(w*np.abs(x-k)).sum() for k in cand]); k=cand[np.argmin(obj)]
            tot+=(W[s][a]*np.abs(e[ds==s]+k)).sum()
        bf[a]=tot/len(S)
    print(len(S),'max abs diff', np.max(np.abs(bf-out)), 'row0', out[0], bf[0])
    # also raw via D.means equals 
    raw=D.means(np.stack([np.abs(e)],1), ds, pl); m=D.mean(raw,S)[:ND+1,0]
    rawbf=np.array([np.mean([(W[s][a]*np.abs(e[ds==s])).sum() for s in S]) for a in range(ND+1)])
    print('   raw max diff', np.max(np.abs(m-rawbf)))
