"""Speed at the key frames of the scored places too (pose table only), and checks of the speed estimate."""
import json, numpy as np, collections as C
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/truck_ruler_scenes.json'
M='/Users/akellavarun108/Library/Application Support/Claude/side-session-notes/local_94896277-747d-4bbe-b614-4a9377ad4f58/claim1_files/truck_meta_small/'
W='/private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/'
J=lambda n: json.load(open(M+n+'.json')); L=json.load(open(R)); cand={r['scene'] for r in L}; sc={s['token']:s for s in J('scene')}
P=J('ego_pose'); T=np.array([p['timestamp'] for p in P]); X=np.array([p['translation'] for p in P]); o=np.argsort(T); T,X=T[o],X[o]
def speed(t,w):
    a,b=np.searchsorted(T,(t-w,t+w)); k=np.arange(a,b); tt=(T[k]-t)/1e6; A=np.stack([np.ones(len(k)),tt,tt**2],1); c,*_=np.linalg.lstsq(A,X[k]-X[k].mean(0),rcond=None); return float(np.linalg.norm(c[1][:2])),float(np.linalg.norm(X[k[-1],:2]-X[k[0],:2])/(tt[-1]-tt[0])),float(tt[-1]-tt[0]),float(np.interp(0,tt,X[k,0])),float(np.interp(0,tt,X[k,1]))
rows=[]
for s in J('sample'):
    c=sc[s['scene_token']]; a=dict(x.split('.') for x in c['description'].split(';'))['area']; v,ends,span,x,y=speed(s['timestamp'],250000); rows.append(dict(scene=c['name'],cand=c['name'] in cand,area=a,v=v,ends=ends,span=span,x=x,y=y,near_t=speed(s['timestamp'],100000)[0]))
json.dump(rows,open(W+'speed_all.json','w'))
v=np.array([r['v'] for r in rows]); print('window span s',min(r['span'] for r in rows),'fit against end points, max gap m/s',max(abs(r['v']-r['ends']) for r in rows),'fit .5 s against .2 s, max gap',max(abs(r['v']-r['near_t']) for r in rows),'gaps >1:',[(r['scene'][-6:],r['cand'],r['area'],round(r['v'],1),round(r['near_t'],1),round(r['ends'],1)) for r in rows if abs(r['v']-r['ends'])>1])
S=[r for r in rows if not r['cand'] and r['area']!='highway']; H=[r for r in rows if not r['cand'] and r['area']=='highway']; print('scored not motorway',len(S),C.Counter(r['area'] for r in S),'scored motorway',len(H))
q=lambda x:'n %d min %.1f q25 %.1f median %.1f mean %.1f q75 %.1f max %.1f rms %.2f'%(len(x),*np.percentile(x,[0,25,50]),np.mean(x),*np.percentile(x,[75,100]),np.sqrt(np.mean(np.square(x))))
print('78 scored',q([r['v'] for r in S]),'standing',sum(r['v']<.5 for r in S)); print('scored motorway',q([r['v'] for r in H]))
for a in sorted({r['area'] for r in S}): print('  ',a,q([r['v'] for r in S if r['area']==a]))
b=[0,.5,2,6,12,16,20,30]; print('bins',b); 
for n,Z in (('scored 78',S),('125',[r for r in rows if r['cand'] and r['area']!='highway']),('40 motorway',[r for r in rows if r['cand'] and r['area']=='highway'])): print(n,np.histogram([r['v'] for r in Z],b)[0])
