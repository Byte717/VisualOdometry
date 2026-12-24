"""Last checks: chi against log-t for (a); three equal parts; false passes when the bound is too small or bad places are missed."""
from marks import *
a_='(a) 125 scenes, 26 places equal'; wd=dict(WORLDS); N=3000; u=np.full(26,1/26)
print('option (a), cover and mean size, total | place: redraw, bell-shaped, log-t, larger of the two; and the same with unlinked places left out')
for n in wd:
    e=make(N,**wd[n]); x=e[:,:na]; b=bounds((x*x)@G26,x@G26,u,K26); t=truth(e); print('  %-36s'%n,' | '.join(' '.join('%s %.2f %.2fx'%(m,(b[p][m]>=t[p]).mean(),(b[p][m]/t[p]).mean()) for m in ('boot','chi','logt','both')) for p in ('total','place')))
print('three equal independent parts instead of one, option (a)')
for n in ('every scene on its own','scenes of a place alike (.7)','grows with speed (all of it)','8% bad places, 4x'):
    E=[make(N,**wd[n]) for _ in range(3)]; Y=sum((e[:,:na]**2)@G26 for e in E); t=np.sqrt(sum((e[:,na+nh:]**2).mean(1) for e in E)); b=bounds(Y,np.zeros_like(Y),u,K26)['total']; print('  %-36s'%n,' '.join('%s %.2f %.2fx'%(m,(b[m]>=t).mean(),(b[m]/t).mean()) for m in ('boot','chi','logt','both')))
w=redraw(); N=1500; print('false passes, true sharing .15, spread .10, ruler error fully tied to the shared model error, and tau understated: M1, M3, both')
for T in (.02,.03,.04):
    for k in (.6,.8,1.):
        s=g.standard_normal((N,78)); a,b=[.1*(np.sqrt(.15)*s+np.sqrt(.85)*g.standard_normal((N,78)))+T*s for _ in (0,1)]; t=np.full(N,T*k); m1,m3=marks(a,b,t,t,w); print('  tau true %.2f used %.3f: %.2f %.2f %.2f'%(T,T*k,m1.mean(),m3.mean(),(m1&m3).mean()))
print('false passes, true sharing .15, ruler error .02 for a normal place, some places far worse, bound from (a), not rescaled: true ruler error (median, 95%), share covered, M1, M3, both')
for nm,k in (('none bad',{}),('8% bad, 4x',dict(bad=.08,by=4)),('4% bad, 5x',dict(bad=.04,by=5)),('4% bad, 10x',dict(bad=.04,by=10))):
    e=.02*make(N,alike=.5,**k); x=e[:,:na]; B=bounds((x*x)@G26,x@G26,u,K26); t=truth(e); s=g.standard_normal((N,78)); d=e[:,na+nh:]; a,b=[.1*(np.sqrt(.15)*s+np.sqrt(.85)*g.standard_normal((N,78)))+d for _ in (0,1)]
    for m in ('boot','both'): m1,m3=marks(a,b,B['total'][m],B['place'][m],w); print('  %-12s %-5s %.3f %.3f covered %.2f | %.3f %.3f %.3f'%(nm,m,np.median(t['total']),np.quantile(t['total'],.95),(B['total'][m]>=t['total']).mean(),m1.mean(),m3.mean(),(m1&m3).mean()))
print('factors: total sqrt(26/chi2.05(26)) %.3f; place on the n-form %.3f, on the n-1 form %.3f; 60: %.3f'%(np.sqrt(26/chi2.ppf(.05,26)),np.sqrt(26/chi2.ppf(.05,25)),np.sqrt(25/chi2.ppf(.05,25)),np.sqrt(60/chi2.ppf(.05,60))))
o=options(make(5)); print('places that count, weights only',{k:round(float(x),1) for k,x in o['_neff'].items()},'one residential place weight in (d)')
r=area[:na]=='residential'; print('residential scenes at',[(P[i],info[A[j]['scene']]['tags']['area']) for j,i in enumerate(ia) if r[j]])
