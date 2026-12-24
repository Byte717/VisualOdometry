"""What must a fifth member be like? (1) formula; (2) every public no-camera model as fifth member of the four, seven exposed sets: spread ratio s, correlation r with the ensemble's error (uncentred), gain in mean |e| raw and with set averages made equal; (3) ensemble with the true camera, per set; (4) C1's set averages against what MoGe-2 and the ensemble need."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y, x7_cam as C, x5_c1 as O
def main(argc,*argv):
    print('1. largest correlation allowed for a 5% lower rms as fifth of five, by spread ratio s:',{s:round((25*.95**2-16-s*s)/(8*s),2) for s in(.8,1,1.25,1.5,2)})
    ms=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d','moge2','moge3','depthpro2','depthpro2_h','depth_pro']; U=Z.load(ms); R={m:[] for m in ms[4:]}
    for f,(g,E) in U.items():
        w=Z.wts(g); e=E[:,:4].mean(1); a=(w*np.abs(e)).sum()
        for j,m in enumerate(ms[4:],4):
            x=E[:,j]; n=.8*e+.2*x; xq=x-(w*x).sum()+(w*e).sum(); R[m].append([a,(w*np.abs(n)).sum(),(w*np.abs(.8*e+.2*xq)).sum(),np.sqrt((w*x*x).sum()/(w*e*e).sum()),(w*x*e).sum()/np.sqrt((w*x*x).sum()*(w*e*e).sum())])
    for m,r in R.items(): r=np.array(r); print('2. add %-12s s %.2f r %.2f gain %+.1f%%, set averages equal %+.1f%%'%(m,r[:,3].mean(),r[:,4].mean(),100*(1-r[:,1].mean()/r[:,0].mean()),100*(1-r[:,2].mean()/r[:,0].mean())))
    D=Y.load(); q=[]
    for f,(g,u,k) in D.items():
        a,b=u[:,1:].mean(1),k[:,1:].mean(1); w=Z.wts(g); q.append([(w*np.abs(x)).sum() for x in(a,b,(a+b)/2,u[:,0],k[:,0])]); print('3. %-10s ensemble no camera %.3f, true camera %.3f (%+.0f%%), half the lens error %+.0f%% | MoGe-2 %.3f, %.3f'%(f,q[-1][0],q[-1][1],100*(1-q[-1][1]/q[-1][0]),100*(1-q[-1][2]/q[-1][0]),*q[-1][3:]))
    q=np.array(q); [print('   macro %s: ensemble true camera %+.1f%%, half %+.1f%%; best of the two per set in hindsight %+.1f%%; MoGe-2 true camera %+.1f%%'%(l,100*(1-q[s,1].mean()/q[s,0].mean()),100*(1-q[s,2].mean()/q[s,0].mean()),100*(1-np.minimum(q[s,0],q[s,1]).mean()/q[s,0].mean()),100*(1-q[s,4].mean()/q[s,3].mean()))) for l,s in(('seven',slice(0,7)),('Gate 1',slice(7,10)),('ten',slice(0,10)))]
    A,N,L,Q=[],[],[],[]
    for f,(g,u,k) in D.items():
        v=O.load(f); w=np.array([d['w'] for d in v]); A.append((w*[d['a'] for d in v]).sum()); W=Z.wts(g); N.append(-(W*u[:,0]).sum()); L.append(-(W*(u-k)[:,0]).sum()); Q.append(-(W*u[:,1:].mean(1)).sum())
    A,N,L,Q=map(np.array,(A,N,L,Q)); print('4. set averages: C1 applied',np.round(A,2),'MoGe-2 needs',np.round(N,2),'its lens error',np.round(L,2),'ensemble needs',np.round(Q,2)); print('   correlation over ten sets: applied with need %.2f, with lens error %.2f, with the ensemble\'s need %.2f; seven sets %.2f %.2f %.2f'%(*(np.corrcoef(A,x)[0,1] for x in(N,L,Q)),*(np.corrcoef(A[:7],x[:7])[0,1] for x in(N,L,Q))))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
