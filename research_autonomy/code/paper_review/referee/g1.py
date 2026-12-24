# stored per-photo errors of the spent fresh-data test only; no photo, no depth file
import gzip,json,numpy as np
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
T={}
for z in('zedd','rellis','fiord'):
    R={}
    for l in gzip.open(B+z+'.jsonl.gz','rt'):
        r=json.loads(l); R.setdefault(r['id'],{'s':r['scene']})[r['arm']]=r['e_med']
    T[z]=R
print({z:sorted({k for v in R.values() for k in v if k!='s'}) for z,R in T.items()}['zedd'])
def sites(f):
    out=[]
    for z,R in T.items():
        S={}
        for v in R.values(): S.setdefault(v['s'],[]).append(f(v))
        out.append(np.array([np.mean(x,0) for x in S.values()]))
    return out
A='ensemble/U'; M='metricanything_pointmap/U'
rng=np.random.default_rng(0)
def gain(new,ref,n=4000):
    S=sites(lambda v:[new(v),ref(v)]); g=lambda Ms:100*(1-np.mean([m[0] for m in Ms])/np.mean([m[1] for m in Ms]))
    b=[g([s[rng.integers(0,len(s),len(s))].mean(0) for s in S]) for _ in range(n)]
    P=[s.mean(0) for s in S]
    return '%.1f [%.1f, %.1f]'%(g(P),*np.percentile(b,[2.5,97.5])),[round(100*(1-p[0]/p[1]),1) for p in P]
for k in(A,M,'unik3d/U','unidepth_v2/U','foundationgeo/U','moge2/U'):
    S=sites(lambda v:[v[k]]); print(k,'signed mean per set',[round(float(s.mean()),3) for s in S])
print('avg over MA',gain(lambda v:abs(v[A]),lambda v:abs(v[M])))
for d in(.0407,.05,.08,.1,.12):
    print('avg over MA +%.4f'%d,gain(lambda v:abs(v[A]),lambda v:abs(v[M]+d)),' MA+const over MA',gain(lambda v:abs(v[M]+d),lambda v:abs(v[M]),1000))
print('camera K: avg over MA',gain(lambda v:abs(v['ensemble/K']),lambda v:abs(v['metricanything_pointmap/K'])) if any('metricanything_pointmap/K' in v for v in T['zedd'].values()) else 'none')
for k in ('unik3d','unidepth_v2','foundationgeo','moge2'):
    try: print('camera K: avg over',k,gain(lambda v:abs(v['ensemble/K']),lambda v:abs(v[k+'/K'])))
    except KeyError as e: print(k,'missing',e)
