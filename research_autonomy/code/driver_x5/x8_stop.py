"""How surely does the dev half (about 33 photos from ~20 places per set; HAMMER 4, ETH3D 5 places) show s, r and the fifth-member gain? Real published errors, no camera, seven exposed sets; places drawn at random."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z
P={'HAMMER':4,'ETH3D':5}
def st(e,q,w):
    a,b=(w*e*e).sum(),(w*q*q).sum(); n=.8*e+.2*q
    return np.sqrt(b/a),(w*e*q).sum()/np.sqrt(a*b),(w*abs(e)).sum(),(w*abs(n)).sum()
def one(U,rng=None,ex=0):
    R=[]
    for f,(g,E) in U.items():
        if rng is None: k=np.arange(len(g)); w=Z.wts(g)
        else:
            s=rng.permutation(g.max()+1)[:P.get(f,20)]; k=np.concatenate([rng.permutation(np.flatnonzero(g==i))[:max(1,33//len(s))] for i in s]); w=Z.wts(np.unique(g[k],return_inverse=True)[1])
        R.append(st(E[k,:4].mean(1),E[k,4]*(1+ex),w))
    R=np.array(R).mean(0); return R[0],R[1],100*(1-R[3]/R[2])
def main(argc,*argv):
    E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; rng=np.random.default_rng(0)
    for m in('moge2','moge3','depthpro2','depthpro2_h','depthpro2_s','moge2_vits','metric3d_v2','depth_pro'):
        U={f:v for f,v in Z.load(E4+[m]).items() if f in Z.SETS}; t=one(U); B=np.array([one(U,rng) for _ in range(600)]); h=B.std(0)
        print('%-12s all photos: s %.2f r %.2f gain %+.1f | dev-size draw sd: s %.2f r %.2f gain %.1f | P(gain<2) %.2f P(gain<0) %.2f P(gain>=5) %.2f P(s>1.25) %.2f P(r>.5) %.2f'%(m,*t,*h,(B[:,2]<2).mean(),(B[:,2]<0).mean(),(B[:,2]>=5).mean(),(B[:,0]>1.25).mean(),(B[:,1]>.5).mean()))
    print('needed s for rms gain 0 and 5% at r:',{r:(round(-4*r+np.sqrt(16*r*r+9),2),round(-4*r+np.sqrt(16*r*r+25*.9025-16),2)) for r in(.2,.3,.36,.4,.5,.6,.7)})
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
