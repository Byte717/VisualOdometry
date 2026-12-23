"""Are the published size gains over MoGe-2 lens gains? Per set, places equal: gain of each model over MoGe-2 without and with the true camera (both sides treated alike); MoGe-2's lens part ln(depth without camera / depth with camera), which needs no truth. Then power of N1, N2, N3 and of the lens-gain mark."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y, x7_cam as C
rng=np.random.default_rng(6); k=.0407
def main(argc,*argv):
    D=Y.load(); print('gain over MoGe-2 %, no camera / true camera; lens part per model'); M={}
    for f,(g,U,K) in D.items():
        n=g.max()+1; W=C.bt(n); A=np.stack([C.pl(g,np.abs(U[:,j])) for j in range(5)],1); B=np.stack([C.pl(g,np.abs(K[:,j])) for j in range(5)],1); L=np.stack([C.pl(g,U[:,j]-K[:,j]) for j in range(5)],1); M[f]=(A.mean(0),B.mean(0)); l=W@L[:,0]
        gu,gk=1-(W@A[:,1:].mean(1))/(W@A[:,0]),1-(W@B[:,1:].mean(1))/(W@B[:,0]); d=gu-gk; q=lambda x:tuple(100*np.array([x[0],*np.percentile(x[1:],[2.5,97.5])]))
        print('%-10s'%f,' '.join('%s %+4.0f/%+4.0f'%(s,100*(1-a),100*(1-b)) for s,a,b in zip(Z.SH[1:],A.mean(0)[1:]/A.mean(0)[0],B.mean(0)[1:]/B.mean(0)[0])),'| mean of four: no camera %+.0f [%+.0f,%+.0f], camera %+.0f [%+.0f,%+.0f], difference %+.0f [%+.0f,%+.0f]'%(*q(gu),*q(gk),*q(d)),'| lens part MoGe-2 %+.3f [%+.3f,%+.3f]'%(l[0],*np.percentile(l[1:],[2.5,97.5])),'others',np.round(L.mean(0)[1:],2))
    for s,S in(('seven',Z.SETS),('Gate 1',['ZEDD','RELLIS-3D','FIORD']),('ten',list(D))):
        a=np.mean([M[f][0] for f in S],0); b=np.mean([M[f][1] for f in S],0); print('macro',s,'no camera',np.round(100*(1-a/a[0])[1:],1),'camera',np.round(100*(1-b/b[0])[1:],1),'errors',np.round(a,3),np.round(b,3))
    # seven sets, all published big models with both conditions, interval over places
    ms=['moge2','metricanything_pointmap','foundationgeo','unik3d','unidepth_v2','depthpro2','moge3','depth_pro']; U,K=Z.load(ms),Z.load([m+'_withK' for m in ms]); GU=[];GK=[]
    for f in Z.SETS:
        g,E=U[f]; W=C.bt(g.max()+1); GU.append(W@np.stack([C.pl(g,np.abs(E[:,j])) for j in range(8)],1)); g,E=K[f]; GK.append(W@np.stack([C.pl(g,np.abs(E[:,j])) for j in range(8)],1))
    a,b=np.mean(GU,0),np.mean(GK,0); print('seven sets, gain over MoGe-2 %: no camera | true camera')
    for j in range(1,8):
        x,y=100*(1-a[:,j]/a[:,0]),100*(1-b[:,j]/b[:,0]); print('  %-24s %+5.1f [%+5.1f, %+5.1f] | %+5.1f [%+5.1f, %+5.1f]'%(ms[j],x[0],*np.percentile(x[1:],[2.5,97.5]),y[0],*np.percentile(y[1:],[2.5,97.5])))
    print('power. N1: constant helps without camera (truth nearer by t); N2: lens part of MoGe-2, upper bound <= -.02 (no truth needed); N3: with camera the constant gains < 3% (upper bound; truth farther by t)')
    for lab,n,q in(('78 places, one photo',78,1),('121 places, three photos',121,3),('60 places, three photos',60,3)):
        T=[]
        for f,(g,u0,k0) in D.items():
            ix=[np.flatnonzero(g==j) for j in range(g.max()+1)]; r=[]
            for _ in range(200):
                P=[rng.choice(ix[j],size=min(q,len(ix[j])),replace=False) for j in rng.integers(len(ix),size=n)]; u=np.array([u0[p,0].mean() for p in P]); c=np.array([k0[p,0].mean() for p in P]); W=C.bt(n,300); l=W@(u-c); n2=np.percentile(l[1:],97.5)<=-.02; h=[]
                for t in(.02,.03): x=C.ci(np.abs(u+t+k),np.abs(u+t),W); y=C.ci(np.abs(c-t+k),np.abs(c-t),W); n1=x[0]>=.03 and x[1]>0; n3=y[2]<.03; h+= [n1,n3,n1 and n2 and n3]
                r.append([n2,np.percentile(l[1:],2.5)>-.02]+h)
            T.append(np.mean(r,0))
        T=np.array(T); print(' ',lab,'| N2, N2 refuted, then N1 N3 all at ruler .02, N1 N3 all at .03')
        for f,x in zip(D,T): print('    %-10s'%f,np.round(x,2))
        print('    mean      ',np.round(T.mean(0),2))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
