# own recount, second part: noise-aware. delta-method error of ln(mean A / mean B) over places; tau (DerSimonian-Laird); hits where the held-out set itself is decided
import sys,math,itertools,collections,statistics as st,random
sys.argv=['x']; import recount as R
E,(n,m),fo=R.load('E'); runs,_,_=R.load('runs'); ds,_,_=R.load('ds'); pl,_,_=R.load('pl'); J={r:j for j,r in enumerate(runs)}; S=sorted(set(ds))
G={d:collections.defaultdict(list) for d in S}
for i in range(n):
    p=pl[i]
    if ds[i]=='DDAD': p='b%d'%(len(G['DDAD_']) if False else i//20)
    if ds[i]=='NYUv2': p='b%d'%(i//8)
    G[ds[i]][p].append(i)
def pm(r,d):
    j=J[r]; return [st.mean([abs(E[i*m+j]) for i in g if E[i*m+j]==E[i*m+j]] or [float('nan')]) for g in G[d].values()]
C={}
def P(r,d):
    if (r,d) not in C: C[r,d]=pm(r,d)
    return C[r,d]
def lr(a,b,d):
    x=[(p,q) for p,q in zip(P(a,d),P(b,d)) if p==p and q==q]; A=st.mean(p for p,_ in x); B=st.mean(q for _,q in x)
    r=[p/A-q/B for p,q in x]; return math.log(A/B),st.stdev(r)/math.sqrt(len(r)),A,B
def tau(v,s):
    w=[1/x**2 for x in s]; mu=sum(a*b for a,b in zip(w,v))/sum(w); Q=sum(a*(b-mu)**2 for a,b in zip(w,v)); c=sum(w)-sum(a*a for a in w)/sum(w); return math.sqrt(max(0,(Q-len(v)+1)/c))
def block(prs,name):
    cells=[]; taus=[]; dec=0
    for a,b in prs:
        q={d:lr(a,b,d) for d in S}; taus.append(tau([q[d][0] for d in S],[q[d][1] for d in S]))
        mu=st.mean(q[d][0] for d in S); se=math.sqrt(sum(q[d][1]**2 for d in S))/7; dec+=abs(mu)>1.96*se
        for d in S:
            l=math.log(sum(q[e][2] for e in S if e!=d)/sum(q[e][3] for e in S if e!=d)); cells.append((d,abs(l),(l<0)==(q[d][0]<0),abs(q[d][0]/q[d][1])))
    f=lambda c:'%d/%d=%.0f%%'%(sum(x[2] for x in c),len(c),100*sum(x[2] for x in c)/max(1,len(c)))
    big=[x for x in cells if x[1]>=.1]; sure=[x for x in big if x[3]>2]
    def ci(c):
        random.seed(1); o=[]
        for _ in range(2000):
            z=[x for d in random.choices(S,k=7) for x in c if x[0]==d]
            if z:o.append(sum(x[2] for x in z)/len(z))
        o.sort(); return '[%.0f, %.0f]'%(100*o[50],100*o[-51])
    print(name,'pairs',len(prs),'decided on the seven',dec,'median tau %.2f'%st.median(taus),'| all',f(cells),'| lead>=10%',f(big),ci(big),'| and held-out set itself sure',f(sure),ci(sure))
M7=['moge2','moge3','metricanything_pointmap','foundationgeo','unik3d','unidepth_v2','depthpro2']
for suf in ('','_withK'):
    block(list(itertools.combinations([x+suf for x in M7+['depth_pro']],2)),'eight  '+(suf or ' noK '))
    block(list(itertools.combinations([x+suf for x in M7],2)),'seven  '+(suf or ' noK '))
    fam=[('moge2','moge2_vits'),('moge2','moge2_vitb'),('unik3d','unik3d_vits'),('unik3d','unik3d_vitb'),('unidepth_v2','unidepth_v2_vits'),('unidepth_v2','unidepth_v2_vitb'),('depthpro2','depthpro2_s'),('depthpro2','depthpro2_b')]
    block([(a+suf,b+suf) for a,b in fam],'family '+(suf or ' noK '))
