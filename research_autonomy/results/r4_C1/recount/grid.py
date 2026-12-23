import itertools,re,numpy as np
from score import *
c=[fit(),.0469]
def ham_base(f,r): return re.sub('_naked','',r['scene'])
def ham_traj(f,r): return re.match(r'scene\d+_traj\d+',r['id']).group(0)
def diode_scan(f,r): return s_block(f,r)
O={'NYUv2':dict(b8=s_block,b24=s_coarse,img=s_raw),'KITTI':dict(drive=s_raw,day=s_coarse),'ETH3D':dict(scene=s_raw,relief1=s_coarse),'iBims-1':dict(img=s_raw,room=s_coarse),'DDAD':dict(b80=s_block,b160=s_coarse,frame=s_raw),'DIODE':dict(scan=s_block,scene=s_raw),'HAMMER':dict(scene=s_block,traj=ham_traj,base=ham_base,rec=s_raw)}
S={}
for s in S7:
    for on,fn in O[s].items():
        rows,eo,en=P['panel'][s]
        for mode in('absmean','meanpred'):
            new=np.abs(en).mean(1) if mode=='absmean' else np.abs(en.mean(1))
            for fw in(0,1):
                M,n=agg([fn(s,r) for r in rows],[new,np.abs(eo),*[np.abs(eo+x) for x in c]]); w=n if fw else np.ones(len(n)); w=w/w.sum(); m=w@M; D=M[:,1:]-M[:,:1]; d=m[1:]-m[0]; k=len(w); v=((w[:,None]*(D-d))**2).sum(0)*k/(k-1)   # ratio-type variance with small-sample factor
                S[s,on,mode,fw]=(m,d,v,k)
res=[]
for mode in('absmean','meanpred'):
  for fw in(0,1):
    for combo in itertools.product(*[O[s] for s in S7]):
        q=[S[s,o,mode,fw] for s,o in zip(S7,combo)]; m=np.mean([x[0] for x in q],0); d=np.mean([x[1] for x in q],0); v=np.array([x[2] for x in q])/49; se=np.sqrt(v.sum(0)); df=v.sum(0)**2/sum(v[i]**2/(q[i][3]-1) for i in range(7))
        res.append((mode,fw,combo,100*d/m[1:],d/se,df))
from math import sqrt
try:
    from scipy.stats import t as Tq; crit=lambda df:Tq.ppf(.975,df)
except ImportError: crit=lambda df:1.96+2.4/df
for mode in('absmean','meanpred'):
  for fw in(0,1):
    q=[r for r in res if r[0]==mode and r[1]==fw]
    print(mode,'framewt',fw,'rules tried',len(q),'cond3 both constants z>1.96:',sum(min(r[4][1:])>1.96 for r in q),' t-crit:',sum(all(r[4][j]>crit(r[5][j]) for j in(1,2)) for r in q),' first const only z:',sum(r[4][1]>1.96 for r in q),'cond2 >=8% & z>1.96:',sum(r[3][0]>=8 and r[4][0]>1.96 for r in q),'cond2 min red %.2f'%min(r[3][0] for r in q))
    b=max(q,key=lambda r:min(r[4][1:])); print('   best',b[2],'red',np.round(b[3],2),'z',np.round(b[4],2))
base=[r for r in res if r[0]=='absmean' and r[1]==0 and r[2]==('b8','drive','scene','img','b80','scan','scene')][0]
q=[S[s,o,'absmean',0] for s,o in zip(S7,base[2])]; m=np.mean([x[0] for x in q],0)
for j,nm in enumerate(('moge','.0407','.0469')):
    h=crit(base[5][j])*base[3][j]/base[4][j]; print('closed form MAIN',nm,'%.2f [%.2f,%.2f] df %.1f z %.2f'%(base[3][j],base[3][j]-h,base[3][j]+h,base[5][j],base[4][j]))
print('--- constants scan')
rows,eo,_=G
fam=sorted({r['family'] for r in rows}); sm={}
for f in fam:
    ix=[i for i,r in enumerate(rows) if r['family']==f and r['role']=='stop']; M,n=agg([rows[i]['scene'] for i in ix],[eo[ix]]); w=1/n[np.unique([rows[i]['scene'] for i in ix],return_inverse=True)[1]]; sm[f]=(M.mean(),lad(eo[ix],w)); print(f,'signed mean e_old %.4f  best constant alone %.4f'%(M.mean(),-sm[f][1]))
cs={'L1 7fam':fit(),'L1 no CARLA':fit(carla=False),'L1 both views':fit(both=True),'L1 frame wt':fit(wt='f'),'gate L1':fit('gate'),'L2 mean 7':-np.mean([v[0] for v in sm.values()]),'L2 mean 6':-np.mean([v[0] for k,v in sm.items() if k!='CARLA']),'mean of fam medians':-np.mean([v[1] for v in sm.values()]),'med of fam medians':-np.median([v[1] for v in sm.values()])}
for k,x in cs.items(): rep(table('block',[x]),f'{k} {x:.4f}')
g=np.arange(0,.301,.005); T=table('block',list(g)); p=point(T); b=boot(T); r=100*(1-b[:,[1]]/b[:,2:]); lo=np.percentile(r,2.5,0)
print('const: reduction, lower bound'); print([(round(float(a),3),round(float(100*(1-p[1]/q)),1),round(float(l),2)) for a,q,l in zip(g,p[2:],lo)])
