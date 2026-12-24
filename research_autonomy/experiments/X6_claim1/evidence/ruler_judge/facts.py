"""Judge's own count of the truck facts, from public tables only."""
import json, collections as C, datetime as D, numpy as np
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/'
M='/Users/akellavarun108/Library/Application Support/Claude/side-session-notes/local_94896277-747d-4bbe-b614-4a9377ad4f58/claim1_files/truck_meta_small/'
J=lambda n: json.load(open(M+n+'.json')); K=json.load(open(R+'truck_ruler_scenes.json')); cand={r['scene']:r for r in K}
sc=J('scene'); sm=J('sample'); ep=J('ego_pose'); print('scenes',len(sc),'samples',len(sm),'poses',len(ep)); print(sc[0]); print(sm[0]); print(ep[0])
T=np.array([p['timestamp'] for p in ep]); X=np.array([p['translation'] for p in ep]); o=np.argsort(T); T,X=T[o],X[o]
def speed(t,h=200000):                       # own way: end points of a window, distance over time
    a=np.searchsorted(T,t-h); b=np.searchsorted(T,t+h)-1
    return (np.linalg.norm(X[b,:2]-X[a,:2])/((T[b]-T[a])/1e6), X[(a+b)//2]) if b>a else (np.nan,None)
name={s['token']:s for s in sc}; O=[]
for s in sm:
    S=name[s['scene_token']]; v,x=speed(s['timestamp']); d=dict(t.split('.',1) for t in S['description'].split(';')) if ';' in S['description'] else {}
    O.append(dict(n=S['name'],t=s['timestamp'],v=v,x=x,area=d.get('area'),cand=S['name'] in cand))
drop={l.split()[0] for l in open(R+'truck_dropped.txt')}
print('samples per scene',C.Counter(C.Counter(r['n'] for r in O).values()),'nan speed',sum(np.isnan(r['v']) for r in O))
A=[r for r in O if r['cand'] and r['area']!='highway']; H=[r for r in O if r['cand'] and r['area']=='highway']; S=[r for r in O if not r['cand'] and r['area']!='highway']; S75=[r for r in S if r['n'] not in drop]; print(len(A),len(H),len(S),len(S75))
def link(P,d=1000):                          # chains of neighbours under d metres
    n=len(P); D_=np.linalg.norm(P[:,None]-P[None],axis=-1); lab=np.arange(n)
    while True:
        new=np.array([lab[D_[i]<d].min() for i in range(n)])
        if (new==lab).all(): return np.unique(lab,return_inverse=True)[1]
        lab=new
xy=lambda Z: np.array([r['x'][:2] for r in Z]); lab=link(xy(A)); pl=np.array([cand[r['n']]['place'] for r in A]); print('own chains under 1 km:',lab.max()+1,'places in file',len(set(pl)),'same split',len(set(zip(lab,pl))))
print('places over 1 km apart? smallest distance between scenes of different places', round(min(np.linalg.norm(xy(A)[i]-xy(A)[j]) for i in range(125) for j in range(i) if pl[i]!=pl[j])))
v=lambda Z: np.array([r['v'] for r in Z]); rms=lambda x: np.sqrt(np.mean(np.square(x))); P=sorted(set(pl)); va=v(A)
print('rms speed: 125 equal %.1f, 26 places equal %.1f, one mean per place median %.1f, motorway %.1f, 78 %.1f, 75 %.1f'%(rms(va),np.sqrt(np.mean([np.mean(va[pl==p]**2) for p in P])),np.median([va[pl==p].mean() for p in P]),rms(v(H)),rms(v(S)),rms(v(S75))))
print('median speeds',[round(float(np.median(v(Z))),1) for Z in (A,H,S,S75)],'above 20:',[int((v(Z)>20).sum()) for Z in (A,H,S,S75)],'standing',int((va<.5).sum()))
mix=lambda c:(50/78*c); print('26+34 motorway rms',np.sqrt((26*np.mean([np.mean(va[pl==p]**2) for p in P])+34*np.mean(v(H)**2))/60))
print('areas 125',C.Counter(r['area'] for r in A),'78',C.Counter(r['area'] for r in S),'75',C.Counter(r['area'] for r in S75)); print('main area per place',C.Counter(C.Counter(np.array([r['area'] for r in A])[pl==p]).most_common(1)[0][0] for p in P)); print('places holding residential',len({p for p,r in zip(pl,A) if r['area']=='residential'}),'city',len({p for p,r in zip(pl,A) if r['area']=='city'}))
cell=lambda Z:len({tuple((r['x'][:2]//5000).astype(int)) for r in Z}); print('5 km cells: ruler 26 places',cell(A),'78',cell(S),'75',cell(S75))
day=lambda r: D.datetime.fromtimestamp(r['t']/1e6,D.timezone.utc).strftime('%Y-%m-%d'); print('days ruler',len({day(r) for r in A}),'days 75',len({day(r) for r in S75}))
print('scenes per place',sorted(C.Counter(pl).values(),reverse=True)); 
# how many separate days if each place takes its days: chains of places joined by a shared day
g={p:{day(r) for r,q in zip(A,pl) if q==p} for p in P}; print('place days',{p:sorted(x[5:] for x in d) for p,d in g.items()})
near=np.linalg.norm(xy(A)[:,None]-xy(S75)[None],axis=-1); print('ruler places within 1 km of one of the 75:',len({p for p,m in zip(pl,near.min(1)) if m<1000}),'; of the 75 farther than 5 km from any ruler scene',int((near.min(0)>5000).sum())); nr=np.linalg.norm(xy(A)[:,None]-xy(S+[r for r in O if not r['cand'] and r['area']=='highway'])[None],axis=-1); print('ruler places within 1 km of any picked scene',len({p for p,m in zip(pl,nr.min(1)) if m<1000}))
G=[]
for r in K:
    f={x['channel']:x['t'] for x in r['files']}; G.append([(f['LIDAR_LEFT']-f['CAMERA_LEFT_FRONT'])/1e3,(f['LIDAR_RIGHT']-f['CAMERA_RIGHT_FRONT'])/1e3])
print('gap ms median, min, max',np.round(np.median(G,0),1),np.round(np.min(G,0),1),np.round(np.max(G,0),1))
cs=J('calibrated_sensor'); se={s['token']:s['channel'] for s in J('sensor')}; c=C.defaultdict(set)
for x in cs: c[se[x['sensor_token']]].add((tuple(x['translation']),tuple(x['rotation']),str(x['camera_intrinsic'])))
print('calibrations per sensor',{k:len(v) for k,v in c.items()},'rows',len(cs)); print({k:[tuple(np.round(t,2)) for t,_,_ in v][:3] for k,v in c.items() if 'FRONT' in k or 'LIDAR' in k})
json.dump([dict(r,x=[float(t) for t in r['x']],place=cand[r['n']]['place'] if r['cand'] else None,day=day(r),drop=r['n'] in drop) for r in O],open('/private/tmp/claude-501/s/926784174036/scratchpad/ruler_judge/rows.json','w'))
