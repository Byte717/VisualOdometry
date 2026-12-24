"""Final tables with the plan as of commit 4693c06 (M3 in three versions; no run if the bound of tau_total is above .025) and the bound now in code/x6_truth.py, with each option's own units drawn. L = the larger of that bound and the bell-shaped one (1.30 for 26 places)."""
from marks import *
wd=dict(WORLDS); w=redraw(); N=int(sys.argv[1]); u=np.full(26,1/26); un=lambda n:np.full(n,1/n)
def codeb(Y,M,a,K):
    ne=1/np.sum(a*a); W_=K*a; W_=W_/W_.sum(1,keepdims=True); q=Y@a; m=M@a; qb=Y@W_.T; mb=M@W_.T; r={}
    for p,th,b,df in (('total',q,qb,ne),('place',np.maximum(q-m*m,1e-12),np.maximum(qb-mb**2,1e-12),ne-1)): c=th/np.sqrt(np.quantile(b,.05,axis=1))*np.sqrt(1)*1.; c=np.sqrt(th)*np.sqrt(th)/np.quantile(np.sqrt(b),.05,axis=1)*ne/(ne-1); bell=np.sqrt(th*ne/chi2.ppf(.05,df)); r[p]=dict(value=np.sqrt(th),code=c,bell=bell,L=np.maximum(c,bell))
    return r
def aw_(cl,wt):
    a=np.zeros(na)
    for c,q in enumerate(wt): k=cl==c; pl=ia[k]; cnt=np.bincount(pl,minlength=26); a[k]=q/len(set(pl))/cnt[pl]
    pw=np.bincount(ia,a,26); T=np.zeros((na,26)); T[np.arange(na),ia]=a/pw[ia]; return pw,T
D4=aw_(cls,CW); D2=aw_((area[:na]!='rural').astype(int),(50/78,28/78))
def opts(e):
    x=e[:,:na]; h=e[:,na:na+nh]; Y,M=(x*x)@G26,x@G26; f=x[:,first]; y=np.c_[f,h[:,:34]]; o={}
    o['60 by hash, as separate']=codeb(x[:,j60]**2,x[:,j60],un(60),K60); o['125 as separate scenes']=codeb(x*x,x,un(125),K125)
    o['(a)']=codeb(Y,M,u,K26); o['(b)']=codeb(f*f,f,u,K26); o['(c)']=codeb(y*y,y,un(60),K60); o['(d)']=codeb((x*x)@D4[1],x@D4[1],D4[0],K26); o['(d2)']=codeb((x*x)@D2[1],x@D2[1],D2[0],K26)
    s=np.sqrt(V78/V.mean()); z={}
    for p,df in (('total',nv),('place',nv-1)): z[p]=dict(o['(a)'][p]); z[p]['L']=np.maximum(z[p]['L'],z[p]['value']*s*np.sqrt(nv/chi2.ppf(.05,df)))
    o['(e) speed guard']=z; return o
def M13(a,b,tt,tp):
    """tt, tp: N or N x draws"""
    tt=tt if tt.ndim>1 else tt[:,None]; tp=tp if tp.ndim>1 else tp[:,None]; n=w.sum(1); f=lambda x:x@w.T/n; V_=f((a*a+b*b)/2); C=f(a*b); ma,mb=f(a),f(b); Vz=V_-(ma**2+mb**2)/2; cz=(C-ma*mb)/Vz; lo=lambda x:np.quantile(x,.025,axis=1)
    m1=lo(np.maximum(np.sqrt(np.maximum(cz,0))-tp/np.sqrt(Vz),0)**2)>=.15; s=tt*(ma+mb); m3=np.minimum(lo(C/V_-tt**2/V_),np.minimum(lo((C+s+tt**2)/(V_+s+tt**2)),lo((C-s+tt**2)/(V_-s+tt**2))))>=.15; return m1,m3
if __name__=='__main__':
    print('A. cover and mean size of the bound: total | place, bound of the code with own units, then L')
    for n in wd:
        e=make(N,**wd[n]); t=truth(e); print('--',n)
        for q,b in opts(e).items(): print('   %-24s'%q,' || '.join(' | '.join('%.2f %.2fx'%((b[p][m]>=t[p]).mean(),(b[p][m]/t[p]).mean()) for p in ('total','place')) for m in ('code','L')))
    MW=['every scene on its own','scenes of a place alike (.7)','grows with speed (half), alike .5','grows with speed (all of it)','8% bad places, 4x']; KEY=['(a)','(b)','(c)','(d)','(d2)','(e) speed guard']
    print('B. share of worlds in which the bound L of tau_total is at most .025 (else no run), true ruler error over the 78 = ...; columns:',MW)
    for T in (.01,.015,.0175,.02,.03):
        R_={q:[] for q in KEY}
        for n in MW:
            e=make(N,**wd[n]); k=T/truth(e)['total']; o=opts(e); [R_[q].append(np.mean(o[q]['total']['L']*k<=.025)) for q in KEY]
        for q in KEY: print('   true %.4f %-16s'%(T,q),' '.join('%.2f'%x for x in R_[q]))
    print('C. M1 M3, and both together with the .025 gate; columns:',MW)
    for sd,c in ((.1,.5),(.1,.6),(.15,.5)):
        for T in (.015,.02,.03):
            R_={}
            for n in MW:
                e=make(N,**wd[n]); t=truth(e); k=T/t['total']; o=opts(e); d=e[:,na+nh:]*k[:,None]; s=g.standard_normal((N,78)); a,b=[sd*(np.sqrt(c)*s+np.sqrt(1-c)*g.standard_normal((N,78)))+d for _ in (0,1)]
                L={'ruler known exactly':(np.full(N,T),t['place']*k)}; L.update({q:(o[q]['total']['L']*k,o[q]['place']['L']*k) for q in KEY}); v_=o['(a)']; L['(e7) (a), tau drawn in each redraw']=(v_['total']['value'][:,None]*k[:,None]*np.sqrt(26/g.chisquare(26,(N,BB))),v_['place']['value'][:,None]*k[:,None]*np.sqrt(26/g.chisquare(25,(N,BB))))
                for q,(tt,tp) in L.items(): m1,m3=M13(a,b,tt,tp); gate=(tt<=.025) if tt.ndim==1 else (o['(a)']['total']['L']*k<=.025); R_.setdefault(q,[]).append((m1.mean(),m3.mean(),(m1&m3&gate).mean()))
            print(f'  spread {sd:.2f} sharing {c:.2f} ruler {T:.3f}'); [print('     %-36s'%q,' | '.join('%.2f %.2f %.2f'%x for x in r)) for q,r in R_.items()]
    print('D. false passes at true sharing .15, spread .10: M1, M3, both. Free = ruler error unrelated to the models, tied = fully tied to their shared error')
    for T in (.02,.03):
        for n in (MW[0],MW[2],MW[4]):
            e=make(N,**wd[n]); t=truth(e); k=T/np.sqrt(np.mean(t['total']**2)); o=opts(e)
            for lab in ('free','tied'):
                s=g.standard_normal((N,78)); d=k*e[:,na+nh:] if lab=='free' else T*s; a,b=[.1*(np.sqrt(.15)*s+np.sqrt(.85)*g.standard_normal((N,78)))+d for _ in (0,1)]; v_=o['(a)']; r=[M13(a,b,v_['total']['L']*k,v_['place']['L']*k),M13(a,b,v_['total']['value'][:,None]*k*np.sqrt(26/g.chisquare(26,(N,BB))),v_['place']['value'][:,None]*k*np.sqrt(26/g.chisquare(25,(N,BB)))),M13(a,b,o['(c)']['total']['L']*k,o['(c)']['place']['L']*k)]
                print('   tau %.2f %-34s %s: (a) L %s | e7 %s | (c) %s'%(T,n,lab,*('%.3f %.3f %.3f'%(m1.mean(),m3.mean(),(m1&m3).mean()) for m1,m3 in r)))
