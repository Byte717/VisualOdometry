import json,numpy as np
from score import *
from statistics import NormalDist
c=[fit(),.0469]
T=table('block',c); p=point(T)
b=boot(T,10000,5)
for j,nm in((0,'moge'),(2,'.0407'),(3,'.0469')):
    q=100*(1-b[:,1]/b[:,j]); est=100*(1-p[1]/p[j]); print(nm,'90%% interval [%.2f,%.2f]'%tuple(np.percentile(q,[5,95])),'share of draws <=0: %.3f'%(q<=0).mean(),'abs diff %.4f [%.4f,%.4f]'%(p[j]-p[1],*np.percentile(b[:,j]-b[:,1],[2.5,97.5])))
    # BCa
    N=NormalDist(); z0=N.inv_cdf((q<est).mean()); jk=[]
    a_num=a_den=0
    for s,(M,w) in T.items():
        k=len(M); tot=p*7-np.average(M,0,w); th=[]
        for i in range(k):
            m=(M.sum(0)-M[i])/(k-1); x=(tot+m)/7; th.append(100*(1-x[1]/x[j]))
        u=(k-1)*(np.mean(th)-np.array(th)); a_num+=(u**3).sum()/k**3; a_den+=(u**2).sum()/k**2
    a=a_num/(6*a_den**1.5); al=[N.cdf(z0+(z0+N.inv_cdf(t))/(1-a*(z0+N.inv_cdf(t)))) for t in(.025,.975)]; print('   BCa [%.2f,%.2f]'%tuple(np.percentile(q,[100*x for x in al])))
# seeds resampled too
rng=np.random.default_rng(3); out=[]
Ms={}
for s in S7:
    rows,eo,en=P['panel'][s]; Ms[s]=agg([s_block(s,r) for r in rows],[np.abs(eo+c[0]),np.abs(eo+c[1]),np.abs(eo),*np.abs(en).T])[0]
for _ in range(10000):
    sd=rng.integers(0,3,3); m=0
    for s in S7: M=Ms[s]; k=len(M); m=m+M[rng.integers(0,k,k)].mean(0)/7
    n=m[3:][sd].mean(); out.append([100*(1-n/m[i]) for i in range(3)])
print('seeds+sites resampled: .0407',np.percentile([o[0] for o in out],[2.5,97.5]).round(2),'.0469',np.percentile([o[1] for o in out],[2.5,97.5]).round(2),'moge',np.percentile([o[2] for o in out],[2.5,97.5]).round(2))
rep(table('block',c,sets=S7+X),'ten sets')
print('--- frames treated as sites in some sets only (site-equal)')
def mix(img):
    T={}
    for s in S7:
        rows,eo,en=P['panel'][s]; T[s]=(agg([(s_img if s in img else s_block)(s,r) for r in rows],[np.abs(eo),np.abs(en).mean(1)]+[np.abs(eo+x) for x in c])[0],None); T[s]=(T[s][0],np.ones(len(T[s][0])))
    return T
for im in (['KITTI'],['ETH3D'],['HAMMER'],['KITTI','ETH3D'],['KITTI','HAMMER'],['ETH3D','HAMMER'],['KITTI','ETH3D','HAMMER'],['KITTI','ETH3D','DIODE'],['KITTI','ETH3D','HAMMER','DIODE']): rep(mix(im),'frames as sites: '+','.join(im))
for m in('absmean','meanpred'):
    for r in ('block','raw','image'): rep(table(r,c,mode=m),f'{m} {r}'); rep(table(r,c,'panel_orig',mode=m),f'{m} {r} orig')
print('--- C1 against best constant on benchmarks'); g=np.arange(-.05,.35,.0025); q=point(table('block',list(g)))[2:]; k=int(q.argmin()); rep(table('block',[float(g[k])]),f'best const {g[k]:.4f}')
q=point(table('image',list(g)))[2:]; k=int(q.argmin()); print('image-level best const',g[k])
print('cond 2 with const only: +.06 ->',100*(1-point(table('block',[.06]))[2]/p[0]))
print('--- gate cleaned'); lk=json.load(open(R+'../leaks.json')); ba=set(lk['ARKitScenes_poster_views']['gate']); bd=set(lk['Argoverse2_within_30m']['gate']); rows,eo,en=G
for f in('ARKitScenes','Argoverse2'):
    ix=[i for i,r in enumerate(rows) if r['family']==f and r['role']=='gate']; ck=[i for i in ix if rows[i]['id'] not in ba and rows[i]['scene'] not in bd]
    for nm,z in(('all',ix),('clean',ck),('leaked only',[i for i in ix if i not in set(ck)])):
        M,n=agg([rows[i]['scene'] for i in z],[np.abs(eo[z]),np.abs(en[z]).mean(1)]); print(f,nm,len(z),'views',len(M),'sites',M.mean(0).round(4),'%.1f%%'%(100*(1-M.mean(0)[1]/M.mean(0)[0])))
ix=[i for i,r in enumerate(rows) if r['family']=='MetricScenes' and r['role']=='gate']; a={rows[i]['scene'] for i in ix if 'photo' in rows[i]['part']}; b_={rows[i]['scene'] for i in ix if 'video' in rows[i]['part']}; print('MS photo sites',len(a),'video',len(b_),'shared',a&b_)
print('gate macro 7: const .0407 vs C1; 6 families')
