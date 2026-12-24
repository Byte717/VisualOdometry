"""Planning only: how wide is the interval of share(L)/share(S)? Only Depth Pro 2, whose shares are already printed in X8 (.88, .79, giant .54).
share = slope of the model's error on the four-model average inside sets, sets equal."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/driver_x8')
import x8_recount as Q
def main(argc,*argv):
    N=['depthpro2_s','depthpro2_b','depthpro2','depthpro2_h']; E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
    R={m:Q.read(m) for m in N+E4}; k=sorted(set.intersection(*[set(r) for r in R.values()])); A=np.array([[R[m][x] for m in N]+[np.mean([R[m][x] for m in E4])] for x in k])
    G={}
    for i,(f,n) in enumerate(k):
        g=int(n)//8 if f=='NYUv2' and n.isdigit() else Q.place(f,n); G.setdefault(f,{}).setdefault(g,[]).append(i)
    # DDAD: published names carry no frame block here, so photos count as places there: interval a little too narrow
    P={f:np.array([[*(A[v].mean(0)),*( (A[v][:,:4]*A[v][:,4:]).mean(0)),(A[v][:,4]**2).mean()] for v in g.values()]) for f,g in G.items()}
    print({f:len(p) for f,p in P.items()})
    def share(d):
        c=[];v=[]
        for p in d.values():
            m=p.mean(0); c.append(m[5:9]-m[:4]*m[4]); v.append(m[9]-m[4]**2)
        return np.mean(c,0)/np.mean(v)
    s=share(P); rng=np.random.default_rng(9)
    B=np.array([share({f:p[rng.integers(0,len(p),len(p))] for f,p in P.items()}) for _ in range(4000)])
    print('share S,B,L,H',np.round(s,3),'lo',np.round(np.percentile(B,2.5,0),2),'hi',np.round(np.percentile(B,97.5,0),2))
    for a,b,t in((0,2,'L/S'),(2,3,'H/L')): r=B[:,b]/B[:,a]; print(t,'%.3f [%.3f, %.3f] sd %.3f'%(s[b]/s[a],*np.percentile(r,[2.5,97.5]),r.std()))
    return 0
if __name__=='__main__':
    argv=sys.argv; exit(main(len(argv),*argv))
