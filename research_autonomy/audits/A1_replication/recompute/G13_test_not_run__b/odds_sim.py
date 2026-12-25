"""Odds of S4 (rows L509.6, .7, .9, .10), recomputed from experiments/X6_claim1/odds_exposed_errors.json.gz.

Readings, fixed before any run of this script (no printed value was used to choose them):

PRIMARY (R1, kind-matched pooled redraw). The old sets stand in for the new ones by how they were filmed:
  on foot (Wanderland, filmed on foot; the paper's comment says "FIORD on foot"):
      NYUv2, ETH3D, iBims-1, DIODE, HAMMER, ZEDD, FIORD
  from vehicles (MAN TruckScenes, roads): KITTI, DDAD, RELLIS-3D
  A mock Wanderland = 104 places drawn with replacement from all on-foot places (places equal);
  a mock TruckScenes = 75 places drawn from all vehicle places ("no place lost": the plan's counts).
  Within each mock set the plan's rule (PROTOCOL sections 6 and 7; paper 4.1) is applied with
  2,000 redraws of its places (trucks: places, the old sets have no map cells), 95% percentile bounds:
    M1  lower bound of (sqrt(c_place) - tau/sigma_p)^2, zero if negative, sigma_p = RMS of centred line errors
    M2  lower bound of the Spearman rank correlation of a and b
    M3  lower bounds of c - tau^2/sigma^2, c(a+tau, b+tau), c(a-tau, b-tau), sigma = pooled error
    PASS: all >= .15.  REFUTED: upper bound of c_place or of c (uncorrected) < .25; refuted beats pass.
  Claim holds on both = PASS in both sets and neither refuted. Refuted on at least one = REFUTED in either.
  tau_total = tau_place = bound (.020, then .025), same mock sets for both bounds.
  Place value: per model, mean of stored per-photo e over the place's photos; a line = mean of its two
  models (MoGe: moge2, metricanything_pointmap; Uni: unidepth_v2, unik3d). Levelling by photo size
  (Wanderland only) has no counterpart in old sets and is not applied.
ALTERNATIVES:
  R2  each old set of the matching kind alone stands in for its new set, 104 / 75 places drawn from it;
      P(both) = P_foot * P_vehicle, kinds averaged over their sets equally; P(refuted >= 1) = 1-(1-R_f)(1-R_v).
  R3  as R2, but each old set keeps its own number of places.
  R4  as R1, but all ten old sets pooled for both mock sets (no kind split).
Simulation: 10 seeds; per seed T_R1 = 300 trials (R1, R4), T_set = 60 trials per old set (R2, R3).
"""
import json, gzip, numpy as np, sys, time
from scipy.stats import rankdata
F='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/odds_exposed_errors.json.gz'
d=json.load(gzip.open(F))
models=d['models']
iM=[models.index('moge2'),models.index('metricanything_pointmap')]
iU=[models.index('unidepth_v2'),models.index('unik3d')]
FOOT=['NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD']
VEH=['KITTI','DDAD','RELLIS-3D']
PL={}
for s,v in d['sets'].items():
    e=np.array(v['e'],float)            # models x photos
    p=np.array(v['place'])
    labs=np.unique(p,return_inverse=True)[1]; P=labs.max()+1
    n=np.bincount(labs,minlength=P)
    pm=np.stack([np.bincount(labs,weights=e[k],minlength=P)/n for k in range(e.shape[0])])  # models x places
    a=pm[iM].mean(0); b=pm[iU].mean(0)
    PL[s]=(a,b)
NB=2000
def cfun(a,b):
    return 2*(a*b).mean(-1)/((a*a).mean(-1)+(b*b).mean(-1))
def judge(a,b,taus,rng):
    """a,b: place values of one mock set. Returns {tau:(pass,refuted)}"""
    n=len(a)
    I=rng.integers(0,n,size=(NB,n))
    A=a[I]; Bv=b[I]
    c=cfun(A,Bv)
    Ac=A-A.mean(1,keepdims=True); Bc=Bv-Bv.mean(1,keepdims=True)
    cp=cfun(Ac,Bc)
    ra=rankdata(A,axis=1); rb=rankdata(Bv,axis=1)
    ra-=ra.mean(1,keepdims=True); rb-=rb.mean(1,keepdims=True)
    den=np.sqrt((ra*ra).sum(1)*(rb*rb).sum(1))
    rk=np.where(den>0,(ra*rb).sum(1)/np.where(den>0,den,1),np.nan)
    sig=np.sqrt(((A*A).mean(1)+(Bv*Bv).mean(1))/2)
    sigp=np.sqrt(((Ac*Ac).mean(1)+(Bc*Bc).mean(1))/2)
    q=lambda x,pc: np.nanpercentile(x,pc)
    refuted = (q(cp,97.5)<.25) or (q(c,97.5)<.25)
    lo_rk=q(rk,2.5)
    out={}
    for t in taus:
        m1=np.maximum(np.sqrt(np.maximum(cp,0))-t/sigp,0)**2
        m3a=c-t*t/(sig*sig)
        m3b=cfun(A+t,Bv+t); m3c=cfun(A-t,Bv-t)
        ok=(q(m1,2.5)>=.15) and (lo_rk>=.15) and (q(m3a,2.5)>=.15) and (q(m3b,2.5)>=.15) and (q(m3c,2.5)>=.15)
        out[t]=(bool(ok and not refuted), bool(refuted))
    return out
def pool(sets):
    a=np.concatenate([PL[s][0] for s in sets]); b=np.concatenate([PL[s][1] for s in sets]); return a,b
TAUS=[.020,.025]
def run_pooled(rng,T,footsets,vehsets):
    fa,fb=pool(footsets); va,vb=pool(vehsets)
    hold={t:0 for t in TAUS}; ref={t:0 for t in TAUS}
    for _ in range(T):
        i=rng.integers(0,len(fa),104); j=rng.integers(0,len(va),75)
        jw=judge(fa[i],fb[i],TAUS,rng); jt=judge(va[j],vb[j],TAUS,rng)
        for t in TAUS:
            hold[t]+= jw[t][0] and jt[t][0]
            ref[t]+= jw[t][1] or jt[t][1]
    return {t:(hold[t]/T,ref[t]/T) for t in TAUS}
def run_perset(rng,T,ownsize):
    per={}
    for s in FOOT+VEH:
        a,b=PL[s]; n=len(a) if ownsize else (104 if s in FOOT else 75)
        ps={t:0 for t in TAUS}; rf={t:0 for t in TAUS}
        for _ in range(T):
            i=rng.integers(0,len(a),n)
            j=judge(a[i],b[i],TAUS,rng)
            for t in TAUS: ps[t]+=j[t][0]; rf[t]+=j[t][1]
        per[s]={t:(ps[t]/T,rf[t]/T) for t in TAUS}
    res={}
    for t in TAUS:
        Pf=np.mean([per[s][t][0] for s in FOOT]); Pv=np.mean([per[s][t][0] for s in VEH])
        Rf=np.mean([per[s][t][1] for s in FOOT]); Rv=np.mean([per[s][t][1] for s in VEH])
        res[t]=(Pf*Pv, 1-(1-Rf)*(1-Rv))
    return res, per
if __name__=='__main__':
    which=sys.argv[1]; seeds=range(int(sys.argv[2]),int(sys.argv[3])); T=int(sys.argv[4])
    allres=[]
    for sd in seeds:
        t0=time.time()
        rng=np.random.default_rng(20261223+977*sd)
        if which=='R1': r=run_pooled(rng,T,FOOT,VEH); extra=None
        elif which=='R4': r=run_pooled(rng,T,FOOT+VEH,FOOT+VEH); extra=None
        elif which=='R2': r,extra=run_perset(rng,T,False)
        elif which=='R3': r,extra=run_perset(rng,T,True)
        rec={'reading':which,'seed':sd,'trials':T,'res':{str(t):v for t,v in r.items()},
             'per_set':({s:{str(t):v for t,v in x.items()} for s,x in extra.items()} if extra else None),
             'secs':time.time()-t0}
        print(json.dumps(rec),flush=True)
        allres.append(rec)
    json.dump(allres,open(f'odds_{which}_{seeds.start}_{seeds.stop}.json','w'),indent=1)
