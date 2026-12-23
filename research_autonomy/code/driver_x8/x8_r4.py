import itertools, numpy as np, x8_recount as Q, x8_recount2 as W
N=['moge2','moge2_vitb','moge2_vits','moge2_vitl_normal','moge3','moge3_vitg','metricanything_pointmap','foundationgeo','unidepth_v2','unidepth_v2_vitb','unidepth_v2_vits','unik3d','unik3d_vitb','unik3d_vits','depth_pro','depthpro2','depthpro2_b','depthpro2_h','depthpro2_s']
E={m:Q.read(m) for m in N}; k=sorted(set.intersection(*[set(e) for e in E.values()])); ds=np.array([x[0] for x in k]); X={m:np.array([E[m][x] for x in k]) for m in N}
per=lambda v:np.array([np.abs(v[ds==f]).mean() for f in Q.SETS]); M={m:per(X[m]) for m in N}; C={f:np.corrcoef([X[m][ds==f] for m in N]) for f in Q.SETS}
for tag in('apart','with MoGe'):
    fam=lambda m:'m' if m[:5]=='moge2' or m[:5]=='moge3' or m[:7]=='metrica' or (tag!='apart' and m=='foundationgeo') else m.split('_v')[0] if m[:3]=='uni' else 'dp2' if m[:9]=='depthpro2' else m
    y=[];Z=[]
    for i,j in itertools.combinations(range(19),2):
        a,b=N[i],N[j]; lo,hi=np.minimum(M[a],M[b]),np.maximum(M[a],M[b]); y.append(100*np.mean(1-per((X[a]+X[b])/2)/lo)); Z.append([np.mean(hi/lo),M[a].mean()+M[b].mean(),abs(M[a].mean()-M[b].mean()),fam(a)==fam(b),np.mean([C[f][i,j] for f in Q.SETS])])
    Z=np.array(Z,float); Z=(Z-Z.mean(0))/Z.std(0); c=np.linalg.lstsq(np.c_[np.ones(len(Z)),Z],np.array(y),rcond=None)[0]; print('FoundationGeo',tag,'same origin %.1f, error correlation %.1f, mean pair gain %.2f'%(c[4],c[5],np.mean(y)))
for d in('eth3d','arkv','av2'):
    P={}
    for r in W.rows(W.R+f'{d}/labels.jsonl',d=='eth3d'): P.setdefault(r['id'],{'f':r['family'],'s':r['scene']})[r['arm']]=r['e_med']
    for a in('L3','L4'): 
        T=W.places(P,a,'L1')
        for f,t in T.items(): W.show(f'{a} against L1 {f}',{f:t},np.random.default_rng(2))
