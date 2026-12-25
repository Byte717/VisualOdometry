import sys,numpy as np
sys.path.insert(0,'code/x36'); import judge as J
P,ds,pl,fn,R=J.read(); J.add(R,'results/x36',ds,fn); E=J.errors(P,ds,fn,R,True); G=J.G
def ps(e): return np.array([np.mean([abs(e[(ds==s)&(pl==p)]).mean() for p in np.unique(pl[ds==s])]) for s in J.SEVEN])
S={k:ps(v) for k,v in E.items()}
print(J.SEVEN)
for w in('cut','whole'):
    for m in('moge2',G): print(w,m,'K',np.round(S[w,m,'K'],3))
    x=np.log(S[w,G,'K']/S[w,'moge2','K']); h=2.4469*x.std(ddof=1)/7**.5; g=lambda t:100*(1-np.exp(t))
    print(w,'sets as sample',[round(float(g(t)),1) for t in(x.mean(),x.mean()+h,x.mean()-h)],'better on',int((x<0).sum()))
T=J.Count(ds,pl)
r=lambda a,b:[round(float(x),1) for x in J.q3(T.gain(a,b))]
print('giant itself whole over cut, K',r(E['whole',G,'K'],E['cut',G,'K']),'; MoGe-2 whole over cut, K',r(E['whole','moge2','K'],E['cut','moge2','K']))
for drop in (['KITTI','HAMMER'],['KITTI','DIODE'],['HAMMER','DIODE']):
    k=~np.isin(ds,drop)
    try:
        keep=[s for s in J.SEVEN if s not in drop]; a,b=[ [S['whole',m,'K'][J.SEVEN.index(s)] for s in keep] for m in(G,'moge2')]; print('without',drop,'point',round(100*(1-np.mean(a)/np.mean(b)),1))
    except Exception as e: print(e)
