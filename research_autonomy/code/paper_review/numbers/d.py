import gzip,json,numpy as np,collections
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
rng=np.random.default_rng(1)
T={}
for z in('zedd','rellis','fiord'):
    R=collections.defaultdict(dict); sc={}
    for l in gzip.open(B+z+'.jsonl.gz','rt'):
        r=json.loads(l); assert r['arm'] not in R[r['id']]; R[r['id']][r['arm']]=r; sc[r['id']]=r['scene']
    arms=sorted(set.intersection(*[set(v) for v in R.values()])); 
    P=collections.defaultdict(list)
    for i,v in R.items(): P[sc[i]].append([abs(v[a]['e_med']) for a in arms]+[v[a]['al'] for a in arms])
    T[z]=np.array([np.mean(x,0) for x in P.values()]); print(z,len(R),len(P)); 
    if z=='zedd': print(arms, list(r))
    # rebuild ensemble from members
    E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
    print('  rebuild diff',max(abs(np.mean([v[m+'/U']['e_med'] for m in E4])-v['ensemble/U']['e_med']) for v in R.values()))
n=len(arms); ix={a:i for i,a in enumerate(arms)}
def gn(a,b,zs=('zedd','rellis','fiord'),off=0):
    A=[];Bx=[];p=[]
    for z in zs:
        t=T[z]; w=rng.multinomial(len(t),np.ones(len(t))/len(t),size=4000)/len(t); q=w@t[:,[ix[a]+off,ix[b]+off]]; A.append(q); p.append(t[:,[ix[a]+off,ix[b]+off]].mean(0))
    q=np.mean(A,0); p=np.mean(p,0); return '%s vs %s %s: %.3f %.3f gain %.1f [%.1f, %.1f]'%(a,b,zs if len(zs)<3 else 'all',p[0],p[1],100*(1-p[0]/p[1]),*np.percentile(100*(1-q[:,0]/q[:,1]),[2.5,97.5]))
for zs in(('zedd',),('rellis',),('fiord',),('zedd','rellis','fiord')):
    print(gn('ensemble/U','metricanything_pointmap/U',zs)); print('   aligned',gn('ensemble/U','metricanything_pointmap/U',zs,n)); print('  ',gn('ensemble/K','ensemble/U',zs))
    print('   singles',{a:round(float(np.mean([T[z][:,ix[a]].mean() for z in zs])),3) for a in arms if a.endswith('/U')})
print(gn('ensemble/U','unik3d/U'))
for m in('unik3d','unidepth_v2','metricanything_pointmap','foundationgeo'): print(gn(m+'/U','moge2/U')); print('  ',gn(m+'/K','moge2/K'))
print('  no rellis, K',gn('unidepth_v2/K','moge2/K',('zedd','fiord')),gn('unik3d/K','moge2/K',('zedd','fiord')))
for z in T:
    t=T[z]; m=t[:,ix['ensemble/U']].mean()
    for a in('metricanything_pointmap','unik3d','unidepth_v2','foundationgeo','moge2'): sd=(t[:,ix[a+'/U']]-t[:,ix['ensemble/U']]).std(ddof=1)/m; print(z,a,'sd/mean %.3f places %d'%(sd,int(np.ceil((2.8*sd/.05)**2))),end='; ')
    print()
