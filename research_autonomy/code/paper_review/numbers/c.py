from lib import *
import itertools
N=['moge2','moge2_vitb','moge2_vits','moge2_vitl_normal','moge3','moge3_vitg','metricanything_pointmap','foundationgeo','unidepth_v2','unidepth_v2_vitb','unidepth_v2_vits','unik3d','unik3d_vitb','unik3d_vits','depth_pro','depthpro2','depthpro2_b','depthpro2_h','depthpro2_s']
e=[E(m) for m in N]; M=np.array([[np.abs(x[s]).mean() for s in S] for x in e]); C=np.mean([np.corrcoef([x[s] for x in e]) for s in S],0)
pr=list(itertools.combinations(range(19),2))
Y={};Z={}
for i,j in pr:
    pm=np.array([np.abs(e[i][s]+e[j][s]).mean()/2 for s in S]); lo=np.minimum(M[i],M[j]); hi=np.maximum(M[i],M[j])
    Y[i,j]=100*(1-pm/lo).mean(); Z[i,j]=[(hi/lo).mean(),M[i].mean()+M[j].mean(),abs(M[i].mean()-M[j].mean()),C[i,j]]
print('pairs',len(pr),'mean gain %.3f'%np.mean(list(Y.values())))
def fam(scheme):
    def f(m):
        if m[:4]=='moge' or m[:6]=='metric': return 'moge'
        if m=='foundationgeo': return 'moge' if scheme in('r2_in_moge','spec') else 'fg'
        if m[:3]=='uni': return 'uni' if scheme in('spec','paper') else m[:5]
        return 'dp' if scheme in('spec','paper') else ('dp1' if m=='depth_pro' else 'dp2')
    return [f(m) for m in N]
def coef(ps,F,rho=True):
    y=np.array([Y[p] for p in ps]); X=np.array([Z[p][:3]+[float(F[p[0]]==F[p[1]])]+([Z[p][3]] if rho else []) for p in ps])
    sd=X.std(0); X=(X-X.mean(0))/np.where(sd>0,sd,1); b=np.linalg.lstsq(np.c_[np.ones(len(X)),X],y,rcond=None)[0]
    return b[4],(b[5] if rho else np.nan),b[4]/sd[3]
rng=np.random.default_rng(99)
for sc in('r2_sep','r2_in_moge','spec','paper'):
    F=fam(sc); pt=coef(pr,F); pt0=coef(pr,F,False); bs=[];b0=[]
    for _ in range(2000):
        q=rng.integers(0,19,19); ps=[tuple(sorted(p)) for p in itertools.combinations(q,2) if p[0]!=p[1]]
        if len({F[a]==F[b] for a,b in ps})<2: continue
        bs.append(coef(ps,F)); b0.append(coef(ps,F,False))
    L=ci(np.array(bs)); L0=ci(np.array(b0))
    print(sc,'same',sum(F[a]==F[b] for a,b in pr),'with rho per sd %.1f [%.1f, %.1f]; rho %.1f [%.1f, %.1f]; per 0->1 step %.1f [%.1f, %.1f]; without rho %.1f [%.1f, %.1f]'%(pt[0],*L[:,0],pt[1],*L[:,1],pt[2],*L[:,2],pt0[0],*L0[:,0]))
