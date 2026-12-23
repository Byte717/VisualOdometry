"""What the bound of each option does to M1 and M3 on trucks: two made-up lines at the 78 places (redrawn by their real 57 map cells), plus a ruler error common to both lines whose size over the 78 places is exactly .02 or .03."""
import sys; from sim2 import *
sx=xy(S); cell=np.unique(np.floor(sx/5000).astype(int),axis=0,return_inverse=True)[1].ravel(); nc=cell.max()+1; BB=500
def redraw(cells=True): return g.multinomial(nc,np.full(nc,1/nc),size=BB).astype(float)[:,cell] if cells else g.multinomial(78,np.full(78,1/78),size=BB).astype(float)
def marks(a,b,tt,tp,w):
    n=w.sum(1); f=lambda x:x@w.T/n; V=f((a*a+b*b)/2); C=f(a*b); ma,mb=f(a),f(b); Vz=V-(ma**2+mb**2)/2; cz=(C-ma*mb)/Vz
    m1=np.maximum(np.sqrt(np.maximum(cz,0))-tp[:,None]/np.sqrt(Vz),0)**2; m3=C/V-tt[:,None]**2/V; lo=lambda x:np.quantile(x,.025,axis=1); return lo(m1)>=.15,lo(m3)>=.15
SHOW=['true value known','(a) 125 scenes, 26 places equal|boot','(a) 125 scenes, 26 places equal|both','(b) one scene per place|both','(c) 26 + 34 motorway|both','(d) weighted to the 78 areas|both','(d2) rural 64%, all else 36%|both','(e2) (a), F factor|both','(e4) larger of chi, log-t, speed|both']
MW=['every scene on its own','scenes of a place alike (.7)','grows with speed (all of it)','grows with speed (half), alike .5','8% bad places, 4x','same offset .7 of the spread']
if __name__=='__main__':
    N=int(sys.argv[1]); w=redraw(); w78=redraw(False); wd=dict(WORLDS); print('map cells',nc); out={}
    # check against NOTES_score.md: sharing .5, spread .1, tau .02 known, 78 separate places: M1 .38 to .41
    s=g.standard_normal((2000,78)); L=[.1*(np.sqrt(.5)*s+np.sqrt(.5)*g.standard_normal((2000,78)))for _ in(0,1)]; d=.02*g.standard_normal((2000,78)); t=np.full(2000,.02); print('check, 78 separate places, tau .02 known: M1, M3',*[round(float(x.mean()),2) for x in marks(L[0]+d,L[1]+d,t,t,w78)],'by map cell',*[round(float(x.mean()),2) for x in marks(L[0]+d,L[1]+d,t,t,w)])
    for sd,c in ((.10,.5),(.10,.6),(.15,.5),(.10,.15)):
        for T in (.02,.03):
            print(f'\n== line spread {sd:.2f}, true sharing {c:.2f}, ruler {T:.2f} | columns: '+' ; '.join(MW)+' | each: M1 M3 (mean tau_place used)'); res={k:[] for k in SHOW}
            for name in MW:
                e=make(N,**wd[name]); o=options(e); o.pop('_neff'); o.update(extra(e)); t=truth(e); k=T/t['total']; d=e[:,na+nh:]*k[:,None]; s=g.standard_normal((N,78)); a,b=[sd*(np.sqrt(c)*s+np.sqrt(1-c)*g.standard_normal((N,78)))+d for _ in (0,1)]
                for q in SHOW:
                    if q[0]=='t': tt,tp=np.full(N,T),t['place']*k
                    else: x,m=q.split('|'); tt,tp=o[x]['total'][m]*k,o[x]['place'][m]*k
                    m1,m3=marks(a,b,tt,tp,w); res[q].append((m1.mean(),m3.mean(),tp.mean()))
            for q in SHOW: print('  %-46s'%q,' | '.join('%.2f %.2f (%.3f)'%x for x in res[q])); out[f'{sd}|{c}|{T}|{q}']=[list(map(float,x)) for x in res[q]]
    json.dump(out,open(W+'marks.json','w'),indent=1)
