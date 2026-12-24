"""Places, drives and days behind the ruler scenes and the scored places (public tables only)."""
import json, numpy as np, collections as C, datetime as D
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/truck_ruler_scenes.json'
W='/private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/'
rows=json.load(open(W+'speed_all.json')); L={r['scene']:r for r in json.load(open(R))}
M='/Users/akellavarun108/Library/Application Support/Claude/side-session-notes/local_94896277-747d-4bbe-b614-4a9377ad4f58/claim1_files/truck_meta_small/'
J=lambda n: json.load(open(M+n+'.json')); ts={}; sc={s['token']:s['name'] for s in J('scene')}
for s in J('sample'): ts[sc[s['scene_token']]]=s['timestamp']
for r in rows: r['day']=D.datetime.fromtimestamp(ts[r['scene']]/1e6,D.timezone.utc).strftime('%m-%d'); r['drive']=r['scene'].rsplit('-',1)[0]; r['place']=L[r['scene']]['place'] if r['cand'] else None; r['t']=ts[r['scene']]
A=[r for r in rows if r['cand'] and r['area']!='highway']; H=[r for r in rows if r['cand'] and r['area']=='highway']; S=[r for r in rows if not r['cand'] and r['area']!='highway']; SH=[r for r in rows if not r['cand'] and r['area']=='highway']
for n,Z in (('125',A),('40 motorway',H),('78 scored',S)): print(n,'scenes',len(Z),'name stems',len({r['drive'] for r in Z}),'days',len({r['day'] for r in Z}),dict(sorted(C.Counter(r['day'] for r in Z).items())))
xy=lambda Z:np.array([[r['x'],r['y']] for r in Z]); d=lambda P,Q:np.sqrt(((xy(P)[:,None]-xy(Q)[None])**2).sum(-1))
q=lambda x:np.round(np.percentile(x,[0,10,25,50,75,100])/1000,2)
print('nearest scored non-motorway place to each of 125 scenes, km',q(d(A,S).min(1))); print('nearest of all 330 scored to each of 125',q(d(A,S+SH).min(1)))
P=sorted({r['place'] for r in A}); dd=d(A,S).min(1); pl=np.array([r['place'] for r in A]); print('places with a scored non-motorway key frame within 1 km:',sum(dd[pl==p].min()<1000 for p in P),'of',len(P)); print('scored places within 1 km of a ruler scene',int((d(A,S).min(0)<1000).sum()),'within 5 km',int((d(A,S).min(0)<5000).sum()))
print('nearest ruler scene to each of the 78, km',q(d(A,S).min(0)))
c=np.array([xy([r for r in A if r['place']==p]).mean(0) for p in P]); cd=np.sqrt(((c[:,None]-c[None])**2).sum(-1))+np.eye(26)*1e9; print('nearest other ruler place, km',q(cd.min(1))); cells=lambda Z:len({(int(r['x']//5000),int(r['y']//5000)) for r in Z}); print('5 km cells: 125 ->',cells(A),'40 motorway ->',cells(H),'78 ->',cells(S))
u={p:sorted({r['drive'][6:12] for r in A if r['place']==p}) for p in P}; pd={p:sorted({r['day'] for r in A if r['place']==p}) for p in P}
for p in P: print(p,'n',(pl==p).sum(),'stems',len(u[p]),'days',pd[p])
sd={r['drive'] for r in S}; print('stems shared by ruler 125 and scored 78:',len(sd&{r['drive'] for r in A}))
print('max distance inside o000 km',round(d([r for r in A if r['place']=='o000'],[r for r in A if r['place']=='o000']).max()/1000,2))
json.dump(rows,open(W+'rows.json','w'))
# calibration: how many calibration sets?
cal=J('calibrated_sensor'); se={s['token']:s['channel'] for s in J('sensor')}; cc=C.defaultdict(list)
for x in cal: cc[se[x['sensor_token']]].append((tuple(np.round(x['translation'],4)),tuple(np.round(x['rotation'],5))))
print('calibration rows per sensor',{k:(len(v),len(set(v))) for k,v in cc.items()})
