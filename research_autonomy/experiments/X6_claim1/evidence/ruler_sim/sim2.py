"""Second pass: compact table, plus better bounds for option (a): (e2) the bell-shaped bound that also allows for the 78 being a sample (F), (e3) the larger of (e2-like chi) for the plain places and for 'error grows with speed'."""
import sys, json; from simr import *
from scipy.stats import f as fd
V=(v[:na]**2)@G26; V78=np.mean(v[na+nh:]**2); u=np.full(26,1/26); nv=V.sum()**2/(V**2).sum(); fast=V>12**2
sf=(v[na+nh:]>12).mean(); aw=np.where(fast,sf/fast.sum(),(1-sf)/(~fast).sum())
def extra(e):
    x=e[:,:na]; Y=(x*x)@G26; M=x@G26; q=Y@u; m=M@u; var=np.maximum(q-m*m,1e-12); o={}; c=np.sqrt(26/chi2.ppf(.05,26)); c1=np.sqrt(26/chi2.ppf(.05,25))
    b=bounds(Y,M,u); s=np.sqrt(V78/V.mean()); cv=np.sqrt(nv/chi2.ppf(.05,nv)); cv1=np.sqrt(nv/chi2.ppf(.05,nv-1))
    o['(e2) (a), F factor']=dict(total=dict(both=np.sqrt(q*fd.ppf(.95,78,26))),place=dict(both=np.sqrt(var*26/25*fd.ppf(.95,77,25))))
    o['(e3) (a), chi, places matched on speed']=bounds(Y,M,aw)
    o['(e4) larger of chi, log-t, speed']=dict(total=dict(both=np.maximum(b['total']['both'],np.sqrt(q)*s*cv)),place=dict(both=np.maximum(b['place']['both'],np.sqrt(var)*s*cv1)))
    k=1.4; o['(e5) (a), value times 1.4']=dict(total=dict(both=np.sqrt(q)*k),place=dict(both=np.sqrt(var*26/25)*k)); k=1.5; o['(e6) (a), value times 1.5']=dict(total=dict(both=np.sqrt(q)*k),place=dict(both=np.sqrt(var*26/25)*k))
    return o
if __name__=='__main__':
    print('26 places: rms speed %.2f, units that count if error grows with speed %.1f, speed factor %.3f, factor then %.2f; fast places %d of 26, fast scored %.2f'%(np.sqrt(V.mean()),nv,np.sqrt(V78/V.mean()),np.sqrt(V78/V.mean())*np.sqrt(nv/chi2.ppf(.05,nv)),fast.sum(),sf)); N=int(sys.argv[1]); out={}
    print('shares of worlds where the bound covers, and mean bound / true. T = total, P = place. boot = redraw bound as in x6_truth.py; chi+ = larger of the bell-shaped bound and the log-t bound')
    for lk in (True,False):
        print('\n#### link' if lk else '\n#### no link')
        for name,k in WORLDS:
            e=make(N,linked=lk,**k); t=truth(e); o=options(e); o.pop('_neff'); o.update(extra(e)); print('--',name,'| value alone (a): T %.2f'%np.mean(o['(a) 125 scenes, 26 places equal']['total']['value']/t['total'])); out[f'{name}|{lk}']={}
            for q,b in o.items():
                r={f'{p}.{m}':[float(np.mean(b[p][m]>=t[p])),float(np.mean(b[p][m]/t[p]))] for p in b for m in ('boot','both','logt') if m in b[p] and not (m=='logt' and 'e1' not in q)}; out[f'{name}|{lk}'][q]=r
                if lk or q[:3] in ('(a)','(c)','(d)','(e2','(e4'): print('  %-40s'%q,' '.join('%s %.2f %.2fx'%(a.replace('total','T').replace('place','P').replace('both','chi+'),*z) for a,z in r.items()))
    json.dump(out,open(W+'sim2.json','w'),indent=1)
