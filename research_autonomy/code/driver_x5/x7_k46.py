"""K46: power on NYUv2. Lines' errors are real (exposed; MoGe-2 + MetricAnything, UniDepthV2 + UniK3D), the reader's error is made up: R x the lines' common part + own noise, half of it tied to the room. R = product (reader x line average) / product (line x line), about the set average. Units: blocks of 8 neighbouring photos."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y
rng=np.random.default_rng(51)
def main(argc,*argv):
    g,U,K=Y.load()['NYUv2']; n=g.max()+1; N=len(g); cnt=np.bincount(g); print('photos',N,'blocks',n); S=lambda x:np.bincount(g,x)
    for lab,E in(('no camera',U),('true camera',K)):
        a=E[:,[0,1]].mean(1); b=E[:,[3,4]].mean(1); a=a-a.mean(); b=b-b.mean(); m=(a+b)/2; P=(a*b).mean(); print(lab,'root of line x line product %.3f, two-line average %.3f, single lines %.3f %.3f'%(np.sqrt(P),m.std(),a.std(),b.std()))
        W=rng.multinomial(n,np.full(n,1/n),400); T=W@cnt; f=lambda x,y:(W@S(x*y))/T-(W@S(x))*(W@S(y))/T**2; den=f(a,b)
        for R in(0,.25,.5,.75,1):
            s='  true R %.2f:'%R
            for sd in(.06,.10,.15):
                o=[]
                for _ in range(200):
                    base=R*P/(m*m).mean()*m; left=np.sqrt(max(sd**2-base.var(),1e-6)); r=base+left*(np.sqrt(.5)*rng.normal(size=n)[g]+np.sqrt(.5)*rng.normal(size=N)); o.append(np.percentile(f(r,m)/den,[2.5,97.5]))
                o=np.array(o); s+=' | reader error %.2f: half-width %.2f, lower >= .5 in %.2f, upper <= .5 in %.2f'%(sd,(o[:,1]-o[:,0]).mean()/2,(o[:,0]>=.5).mean(),(o[:,1]<=.5).mean())
            print(s)
        z=[]
        for _ in range(300): d=.05*rng.normal(size=n)[g]; r=.10*rng.normal(size=N); z.append([np.cov(a-d,b-d)[0,1]-P,np.cov(r-d,m-d)[0,1]])
        print('  planted missing part .05 a room (expected rise .00250): line product +%.5f (sd %.5f), reader product +%.5f (sd %.5f)'%(*(np.array(z).mean(0)[0],np.array(z).std(0)[0]),np.array(z).mean(0)[1],np.array(z).std(0)[1]))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
