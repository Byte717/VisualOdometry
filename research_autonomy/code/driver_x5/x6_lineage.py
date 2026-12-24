"""Shared share of size errors inside and across model lineages. Exposed records. MoGe line: MetricAnything (fine-tuned from MoGe-2), FoundationGeo, MoGe-2. Uni line: UniDepthV2, UniK3D."""
import itertools, math, random, statistics as st, sys
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_claim as Q
F=st.fmean; G=random.Random(5); LINE=dict(metricanything_pointmap='M',foundationgeo='M',moge2='M',unidepth_v2='U',unik3d='U')
IN=[p for p in itertools.combinations(LINE,2) if LINE[p[0]]==LINE[p[1]]]; X=[p for p in itertools.combinations(LINE,2) if LINE[p[0]]!=LINE[p[1]]]
def cs(V,P,cen=False):
    mu={m:F([v[m] for v in V]) if cen else 0 for m in LINE}; s={m:math.sqrt(F([(v[m]-mu[m])**2 for v in V])) for m in LINE}
    return F([F([(v[a]-mu[a])*(v[b]-mu[b]) for v in V])/(s[a]*s[b]) for a,b in P]) # cosine / correlation
def share(V):
    a=[m for m in LINE if LINE[m]=='M' and m!='moge2']; b=[m for m in LINE if LINE[m]=='U']; A=[F([v[m] for m in a]) for v in V]; B=[F([v[m] for m in b]) for v in V]; o=F([x*x for x in A])/2+F([x*x for x in B])/2
    return F([x*y for x,y in zip(A,B)])/o
def main(argc,*argv):
    T=Q.table(); print('cosine of signed errors: inside a line / across lines | correlation about set means: inside / across | c of the two line averages [95%]')
    R=[]
    for f in T:
        V=list(T[f].values())
        if len(V)<5: continue
        b=sorted(share([V[int(G.random()*len(V))] for _ in V]) for _ in range(300)); R.append([cs(V,IN),cs(V,X),cs(V,IN,1),cs(V,X,1),share(V)])
        print('%-9s places %3d  %.2f / %.2f | %.2f / %.2f | %.2f [%.2f, %.2f]'%(f,len(V),*R[-1],b[7],b[292]))
    print('mean', ' '.join('%.2f'%F(c) for c in zip(*R)))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
