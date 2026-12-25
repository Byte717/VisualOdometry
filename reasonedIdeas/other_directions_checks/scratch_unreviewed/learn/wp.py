import json, sys, collections, numpy as np
R=sys.argv[1]
def load(path):
    return [json.loads(l) for l in open(path)]
def slopes(rows_by_seed, key_fam='family'):
    # average applied correction over seeds per (id,v)
    acc=collections.defaultdict(list); meta={}
    for rows in rows_by_seed:
        for r in rows:
            k=(r['id'],r['v']); acc[k].append(r['e_new']-r['e_old']); meta[k]=r
    out={}
    fams=sorted(set(m[key_fam] for m in meta.values()))
    for f in fams:
        ks=[k for k in acc if meta[k][key_fam]==f]
        need=np.array([-meta[k]['e_old'] for k in ks]); app=np.array([np.mean(acc[k]) for k in ks])
        sc=np.array([meta[k]['scene'] for k in ks])
        # place means
        pm_n={s:need[sc==s].mean() for s in set(sc)}; pm_a={s:app[sc==s].mean() for s in set(sc)}
        wn=need-np.array([pm_n[s] for s in sc]); wa=app-np.array([pm_a[s] for s in sc])
        bn=np.array(list(pm_n.values())); ba=np.array([pm_a[s] for s in pm_n])
        def sl(x,y): 
            return float(np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean())) if np.var(x)>0 else float('nan')
        nplaces=len(pm_n); multi=sum((sc==s).sum()>1 for s in pm_n)
        wshare=float(np.mean(wn**2)/np.var(need)) if np.var(need)>0 else float('nan')
        out[f]=dict(n=len(ks),places=nplaces,multi=multi,within_share_needed=round(wshare,2),slope_between=round(sl(bn,ba),3),slope_within=round(sl(wn,wa),3) if multi>2 else None)
    return out
seeds=['b0','b1','b2']
g=[ [r for r in load(f'{R}/runs/{s}/gate.jsonl')] for s in seeds]
print('GATE (home families, held-out stop/gate sites; role counts', collections.Counter(r['role'] for r in g[0]),')')
for f,v in slopes(g).items(): print(f, v)
print('BENCH/FRESH panels')
import os
for p in sorted(os.listdir(f'{R}/runs/b0/panel')):
    rows=[load(f'{R}/runs/{s}/panel/{p}') for s in seeds]
    for f,v in slopes(rows).items(): print(f, v)
