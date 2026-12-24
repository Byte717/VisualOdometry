"""Judge's own check: (1) how far does an unseen error of the far cells move a photo's median; (2) Wanderland: 40 scenes in 26 groups, bound with groups equal or scenes equal."""
from own import bnd,g,np
import json, collections as C
print('photo median moved by an error only in the far cells; cell errors spread .15; 600 cells')
for f in (.1,.2,.3,.5):
    r=[]
    for d in (.03,.05,.10):
        x=.15*g.standard_normal((400,600)); y=x.copy(); y[:,:int(600*f)]+=d; r.append('%.3f'%(np.median(y,1)-np.median(x,1)).mean())
    print('  far share %.1f: error .03, .05, .10 ->'%f,r)
h=2.11                                         # camera height above the road, from the public calibration
ang=lambda z: np.degrees(np.arctan(h/z)); print('flat road, level camera: lowest row sees %.1f m; rows (of 36) for 2-40 m %.1f, 40-80 m %.1f'%(h/np.tan(np.radians(25.5)),36*(np.tan(np.radians(25.5))-h/40)/(2*np.tan(np.radians(25.5))),36*(h/40-h/80)/(2*np.tan(np.radians(25.5)))))
print('dark limit 35 m at 10%% reflectivity; range grows with the root of reflectivity: 40 m needs %.0f%%, 80 m %.0f%%'%(10*(40/35)**2,10*(80/35)**2))
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/'
a=[x['group60'] for x in json.load(open(R+'wanderland_ruler40.json'))]; sc=[x['group60'] for x in json.load(open(R+'wanderland_groups60.json'))['scenes'] if x['group60']!='g008']; sc=[int(x[1:]) for x in sc]; al=sorted(set(a)|set(sc)); ia=np.array([al.index(x) for x in a]); ii=np.array([al.index(x) for x in sc]); ua,ga=np.unique(ia,return_inverse=True); us,gs=np.unique(ii,return_inverse=True); print('ruler',len(a),len(ua),'scored',len(sc),len(us))
P=lambda G: (np.eye(G.max()+1)[G]/np.bincount(G))
for al_ in (0,.3,.7,1.):
    N=2000; ge=g.standard_normal((N,len(al))); x=np.sqrt(al_)*ge[:,ia]+np.sqrt(1-al_)*g.standard_normal((N,40)); s=np.sqrt(al_)*ge[:,ii]+np.sqrt(1-al_)*g.standard_normal((N,len(sc)))
    t=np.sqrt(((s@P(gs))**2).mean(1)); f=lambda b:'%.2f %.2fx'%((b>=t).mean(),(b/t).mean()); print('  share alike in a group %.1f: groups equal, squares averaged'%al_,f(bnd((x*x)@P(ga),x@P(ga))['total'][3]),'| scenes separate',f(bnd(x*x,x)['total'][3]))
