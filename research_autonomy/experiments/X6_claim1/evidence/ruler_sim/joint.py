"""(e7): instead of putting tau's upper bound into M1 and M3, let tau vary in every redraw (its value times sqrt(df / chi-square draw)), so the ruler's uncertainty counts once. Power and false passes against option (a) with the bound."""
from marks import *
wd=dict(WORLDS); u=np.full(26,1/26); w=redraw(); N=1000
def go(a,b,vt,vp,kind):
    n=w.sum(1); f=lambda x:x@w.T/n; V=f((a*a+b*b)/2); C=f(a*b); ma,mb=f(a),f(b); Vz=V-(ma**2+mb**2)/2; cz=(C-ma*mb)/Vz
    if kind=='joint': z=26/g.chisquare(26,(len(a),BB)); z1=26/g.chisquare(25,(len(a),BB)); tt,tp=vt[:,None]**2*z,vp[:,None]*np.sqrt(z1)
    else: tt,tp=vt[:,None]**2*(26/chi2.ppf(.05,26) if kind=='bell' else 1),vp[:,None]*(np.sqrt(26/chi2.ppf(.05,25)) if kind=='bell' else 1)
    m1=np.maximum(np.sqrt(np.maximum(cz,0))-tp/np.sqrt(Vz),0)**2; m3=C/V-tt/V; lo=lambda x:np.quantile(x,.025,axis=1); return np.mean(lo(m1)>=.15),np.mean(lo(m3)>=.15)
print('ruler measured on 125 scenes in 26 places, error of the 78 = exactly tau; M1 M3 for: bell-shaped bound (a) | tau drawn in every redraw (e7) | measured value without any bound')
for sd,c in ((.1,.5),(.1,.6),(.15,.5),(.1,.15)):
    for T in (.02,.03):
        for n in ('every scene on its own','grows with speed (half), alike .5','8% bad places, 4x'):
            e=make(N,**wd[n]); x=e[:,:na]; b=bounds((x*x)@G26,x@G26,u); k=T/truth(e)['total']; d=e[:,na+nh:]*k[:,None]; s=g.standard_normal((N,78)); A_=[sd*(np.sqrt(c)*s+np.sqrt(1-c)*g.standard_normal((N,78)))+d for _ in (0,1)]
            print('  spread %.2f sharing %.2f tau %.2f %-34s'%(sd,c,T,n),' | '.join('%.2f %.2f'%go(*A_,b['total']['value']*k,b['place']['value']*k,q) for q in ('bell','joint','value')))
print('false passes: true sharing .15, scored ruler error fully tied to the shared model error; the 26 ruler places from the same world')
for T in (.02,.03,.04):
    for n in ('every scene on its own','grows with speed (half), alike .5','8% bad places, 4x'):
        e=make(N,**wd[n]); x=e[:,:na]; b=bounds((x*x)@G26,x@G26,u); t=truth(make(4000,**wd[n]))['total']; k=T/np.sqrt(np.mean(t**2)); s=g.standard_normal((N,78)); d=T*s; A_=[.1*(np.sqrt(.15)*s+np.sqrt(.85)*g.standard_normal((N,78)))+d for _ in (0,1)]
        print('  tau %.2f %-34s'%(T,n),' | '.join('%.3f %.3f'%go(*A_,b['total']['value']*k,b['place']['value']*k,q) for q in ('bell','joint','value')))
