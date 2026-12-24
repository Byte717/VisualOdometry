import math, random, statistics as st, sys
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_where as W, x4_shared as X
F=st.fmean; G=random.Random(5)
def main(argc,*argv):
    D=W.dimed(); E=W.gate()
    print('A. Families with 5 or more photos per site: where the squared error sits (family mean / site / photo within site), and |e| left when each is removed')
    for R in (D,E):
        S,fam=W.weigh(R)
        for f in fam:
            s={k:v for k,v in S.items() if k[0]==f and len(v)>=5}
            if len(s)<3: continue
            m={k:F([r['e'] for r in v]) for k,v in s.items()}; mu=F(m.values()); q=F([F([r['e']**2 for r in v]) for v in s.values()]); w=F([F([(r['e']-m[k])**2*len(v)/(len(v)-1) for r in v]) for k,v in s.items()]); b=max(0,q-w-mu**2)
            a0=F([F([abs(r['e']) for r in v]) for v in s.values()]); a1=F([F([abs(r['e']-m[k]) for r in v]) for k,v in s.items()]); a2=F([abs(x) for x in m.values()])
            # mean of k photos of one site
            k8=F([F([abs(F([G.choice(v)['e'] for _ in range(8)])) for _ in range(200)]) for v in s.values()])
            print('  %-10s %3d sites: family %.2f site %.2f photo %.2f | |e| %.3f, 8 photos of the site averaged %.3f (%.0f%% better)'%(f,len(s),mu**2/q,b/q,w/q,a0,k8,100*(1-k8/a0)))
    print('B. Is the member spread a warning? rank correlation of |ensemble error| with the spread of the four members, and |e| by spread quartile')
    for nm,R in (('dev half',D),('Gate 1',E)):
        S,fam=W.weigh(R); c=[]
        for f in fam:
            q=[r for r in R if r['fam']==f]; rk=lambda v:{i:n for n,i in enumerate(sorted(range(len(v)),key=v.__getitem__))}
            a=rk([abs(r['e']) for r in q]); b=rk([st.pstdev(r['m']) for r in q]); c.append(st.correlation([a[i] for i in range(len(q))],[b[i] for i in range(len(q))]))
        print('  ',nm,dict(zip(fam,['%.2f'%x for x in c])),'mean %.2f'%F(c))
    print('C. How good must an error bar be? members: common part sd .7, own part sd .7, own size varies by photo with ln sd t; the bar knows share k of that variation')
    for t in (.3,.5,.8):
        for k in (.25,.5,1.):
            a=b=0
            for _ in range(40000):
                c=G.gauss(0,.7); z=[(G.gauss(0,t*k**.5),G.gauss(0,t*(1-k)**.5)) for _ in range(4)]; e=[c+G.gauss(0,.7)*math.exp(u+v) for u,v in z]; w=[1/(.49*0+.49*math.exp(2*u)) for u,_ in z]
                a+=abs(F(e)); b+=abs(sum(p*q for p,q in zip(w,e))/sum(w))
            print('   ln sd %.1f known share %.2f gain %.1f%%'%(t,k,100*(1-b/a)))
    print('   heaviness on the dev half: kurtosis of the member-own part'); 
    for nm,R in (('dev half',D),('Gate 1',E)):
        v=[]; 
        for m in range(4):
            for f in {r['fam'] for r in R}:
                q=[r['m'][m]-F([x for j,x in enumerate(r['m']) if j!=m]) for r in R if r['fam']==f]; mu=F(q); s2=st.pvariance(q); v.append(F([(x-mu)**4 for x in q])/s2**2)
        k=st.median(v); print('  ',nm,'median kurtosis %.1f -> ln sd of the size about %.2f'%(k,math.sqrt(max(0,math.log(k/3))/4)))
    print('D. A fifth member at weight 1/5: gain in its part, and share of the error the part must hold for 5%% if it gains 1%% elsewhere')
    for lab,r,p in (('perfect',0,0),('half the ensemble error, own errors',.5,0),('half, corr .5',.5,.5),('three quarters, corr .6',.75,.6),('equal, corr .6',1,.6),('typical member',1.23,.68)):
        for w in (.2,.5):
            g=1-math.sqrt((1-w)**2+w*w*r*r+2*w*(1-w)*r*p); print('   %-38s weight %.1f: gain in its part %5.1f%%, part must hold %s'%(lab,w,100*g,'%.0f%%'%(100*(.05-.01)/(g-.01)) if g>.05 else 'never'))
    print('E. Bootstrap of the shares (sites within family), dev half')
    S,fam=W.weigh(D); keys={f:[k for k in S if k[0]==f] for f in fam}; Bt=[]
    fn={'<1.5 m':lambda r:r['z'] and r['z']<1.5,'<3 m':lambda r:r['z'] and r['z']<3,'room':lambda r:r['kind']=='room','driving':lambda r:r['kind']=='driving','outdoor on foot':lambda r:r['kind']=='outdoor on foot','table top':lambda r:r['kind']=='table top'}
    for _ in range(400):
        T=0; o={k:0 for k in fn}
        for f in fam:
            for k in G.choices(keys[f],k=len(keys[f])):
                for r in S[k]:
                    a=abs(r['e'])*r['w']; T+=a
                    for n,g in fn.items(): o[n]+=a*bool(g(r))
        Bt.append({n:v/T for n,v in o.items()})
    for n in fn: v=sorted(b[n] for b in Bt); print('   %-16s %.2f to %.2f'%(n,v[10],v[389]))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
