"""R5 (alternative added AFTER R1-R4 had been computed; completes the 2x2 grid of the pre-set choices
'kind split yes/no' x 'pooled / each set alone'): no kind split, each old set alone stands in for a new set.
For each of the ten old sets: draw 104 places (Wanderland stand-in) and, separately, 75 places (TruckScenes
stand-in) with replacement; apply the same rule (judge() of odds_sim.py). Sets equally likely as stand-ins:
P(both) = mean_s P104(s) * mean_s P75(s); P(refuted >= 1) = 1 - (1 - mean_s R104(s)) (1 - mean_s R75(s))."""
import sys, json, time, numpy as np, importlib.util
sys.argv=[sys.argv[0]]+sys.argv[1:]
spec=importlib.util.spec_from_file_location('o','/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G13_test_not_run__b/odds_sim.py')
o=importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
T=int(sys.argv[1]); recs=[]
for sd in range(10):
    t0=time.time(); rng=np.random.default_rng(777000+sd); per={}
    for s in o.FOOT+o.VEH:
        a,b=o.PL[s]; per[s]={}
        for n in (104,75):
            ps={t:0 for t in o.TAUS}; rf={t:0 for t in o.TAUS}
            for _ in range(T):
                i=rng.integers(0,len(a),n); j=o.judge(a[i],b[i],o.TAUS,rng)
                for t in o.TAUS: ps[t]+=j[t][0]; rf[t]+=j[t][1]
            per[s][n]={str(t):(ps[t]/T,rf[t]/T) for t in o.TAUS}
    res={}
    for t in o.TAUS:
        k=str(t)
        P104=np.mean([per[s][104][k][0] for s in per]); P75=np.mean([per[s][75][k][0] for s in per])
        R104=np.mean([per[s][104][k][1] for s in per]); R75=np.mean([per[s][75][k][1] for s in per])
        res[k]=(P104*P75, 1-(1-R104)*(1-R75))
    rec={'reading':'R5','seed':sd,'trials':T,'res':res,'per_set':{s:{str(n):v for n,v in x.items()} for s,x in per.items()},'secs':time.time()-t0}
    print(json.dumps({'seed':sd,'res':res,'secs':rec['secs']}),flush=True); recs.append(rec)
json.dump(recs,open('odds_R5_0_10.json','w'),indent=1)
