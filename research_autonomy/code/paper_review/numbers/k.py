# range of c / c_place on the three later sets, without camera; constant with camera per set
import gzip,json,collections,numpy as np
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
rng=np.random.default_rng(4)
c=lambda x,y:2*(x*y).mean(-1)/((x*x).mean(-1)+(y*y).mean(-1)); cp=lambda x,y:c(x-x.mean(-1,keepdims=True),y-y.mean(-1,keepdims=True))
for z in('zedd','rellis','fiord'):
    R=collections.defaultdict(dict); sc={}
    for l in gzip.open(B+z+'.jsonl.gz','rt'):
        r=json.loads(l); R[r['id']][r['arm']]=r['e_med']; sc[r['id']]=r['scene']
    for k in 'UK':
        G=collections.defaultdict(list)
        for i,v in R.items(): G[sc[i]].append([(v['moge2/'+k]+v['metricanything_pointmap/'+k])/2,(v['unidepth_v2/'+k]+v['unik3d/'+k])/2,abs(v['moge2/'+k]),abs(v['moge2/'+k]+.0407)])
        T=np.array([np.mean(x,0) for x in G.values()]); x,y=T[:,0],T[:,1]; i=rng.integers(0,len(T),(3000,len(T))); t=T.mean(0); q=T[i].mean(1)
        with np.errstate(all='ignore'): print(z,k,len(T),'avg %.3f %.3f c %.2f %s cplace %.2f %s | const gain %.1f %s'%(x.mean(),y.mean(),c(x,y),np.nanpercentile(c(x[i],y[i]),[2.5,97.5]).round(2),cp(x,y),np.nanpercentile(cp(x[i],y[i]),[2.5,97.5]).round(2),100*(1-t[3]/t[2]),np.percentile(100*(1-q[:,3]/q[:,2]),[2.5,97.5]).round(1)))
