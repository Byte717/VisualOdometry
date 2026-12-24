"""Own check of what the ruling lets the paper say: published runs beside MoGe-2 plus .0407, without and with camera; two lines; mean product on NYUv2; aligned error on the three later sets. Places as in c1_score.py."""
import gzip, json, os, numpy as np, x8_recount as Q
D=Q.D; big=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d','depthpro2','depthpro2_h']; runs=sorted(d[:-6] for d in os.listdir(D) if d.endswith('_withK') and os.path.isdir(D+d[:-6]))
U={m:Q.read(m) for m in runs}; K={m:Q.read(m+'_withK') for m in runs}; print(len(runs),runs)
def tab(R,ms):
    k=sorted(set.intersection(*[set(R[m]) for m in ms])); T={}
    for f,i in k: T.setdefault(f,{}).setdefault(Q.blk(f,i,Q.place(f,i)),[]).append([R[m][f,i] for m in ms])
    return {f:[np.array(v) for v in g.values()] for f,g in T.items()}
ot=[m for m in runs if m!='moge2']; ms=['moge2']+ot; res={}
for tag,R in(('no camera',U),('camera',K)):
    T=tab(R,ms); P={f:np.array([np.r_[np.abs(v).mean(0),np.abs(v[:,0]+.0407).mean()] for v in g]) for f,g in T.items()}; rng=np.random.default_rng(3); print(tag,{f:len(p) for f,p in P.items()})
    f=lambda W:np.mean([w.mean(0) for w in W],0); p=f(P.values()); b=np.array([f([v[rng.integers(0,len(v),len(v))] for v in P.values()]) for _ in range(3000)])
    G=lambda x,j:100*(1-x[...,1:]/x[...,[j]]); 
    for j,n in((0,'over MoGe-2'),(len(ms),'over MoGe-2 + constant')):
        g,(l,h)=G(p,j),np.percentile(G(b,j),[2.5,97.5],axis=0); N=ot+['constant']; print(' ',n,'clearly better:',[N[i] for i in range(len(ot)) if l[i]>0],'of',len(ot))
        print('   ',' | '.join('%s %+.1f [%.1f, %.1f]'%(N[i],g[i],l[i],h[i]) for i in range(len(N)) if N[i] in big+['constant']))
    L=tab(R,['moge2','metricanything_pointmap','unidepth_v2','unik3d'])
    for s in('NYUv2','KITTI','iBims-1','DDAD','DIODE'):
        a,b2=np.array([[v[:,:2].mean(),v[:,2:].mean()] for v in L[s]]).T; c=lambda x,y:2*(x*y).mean()/((x*x).mean()+(y*y).mean()); print('   lines',s,'averages %.3f %.3f c %.2f c_place %.2f'%(a.mean(),b2.mean(),c(a,b2),c(a-a.mean(),b2-b2.mean())),'root mean product by place %.3f'%np.sqrt(max((a*b2).mean(),0)),'by photo %.3f'%np.sqrt(max(np.mean([(v[:,:2].mean(1)*v[:,2:].mean(1)).mean() for v in L[s]]),0)))
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
for z in('zedd','rellis','fiord'):
    S={}
    for l in gzip.open(B+z+'.jsonl.gz','rt'):
        r=json.loads(l)
        if r['arm'] in('ensemble/U','metricanything_pointmap/U'): S.setdefault(r['arm'],{}).setdefault(r['scene'],[]).append(r['al'])
    print(z,{a:round(float(np.mean([np.mean(v) for v in s.values()])),3) for a,s in S.items()})
