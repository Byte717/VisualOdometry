"""Speed and time gaps of the truck at the 165 candidate key frames, from public tables only."""
import json, numpy as np, collections as C
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/truck_ruler_scenes.json'
M='/Users/akellavarun108/Library/Application Support/Claude/side-session-notes/local_94896277-747d-4bbe-b614-4a9377ad4f58/claim1_files/truck_meta_small/'
L=json.load(open(R)); P=json.load(open(M+'ego_pose.json')); T=np.array([p['timestamp'] for p in P]); X=np.array([p['translation'] for p in P]); o=np.argsort(T); T,X=T[o],X[o]
print('poses',len(T),'candidates',len(L),'tables: scenes',len(json.load(open(M+'scene.json'))),'samples',len(json.load(open(M+'sample.json'))))
names={s['name'] for s in json.load(open(M+'scene.json'))}; print('scenes of the 165 in the small table',sum(r['scene'] in names for r in L),'other scenes',len(names-{r['scene'] for r in L}))
out=[]
for r in L:
    t=r['t']; f={x['channel']:x['t'] for x in r['files']}; row=dict(scene=r['scene'],place=r['place'],area=r['tags']['area'],j60=r['judge60'],first=r['first_of_place'],xyz=r['xyz'],t=t)
    for w in (100000,250000):
        a,b=np.searchsorted(T,(t-w,t+w)); k=np.arange(a,b); row[f'n{w}']=len(k)
        if len(k)>=3:
            tt=(T[k]-t)/1e6; A=np.stack([np.ones(len(k)),tt],1); c,*_=np.linalg.lstsq(A,X[k]-X[k].mean(0),rcond=None); row[f'v{w}']=float(np.linalg.norm(c[1][:2])); row[f'span{w}']=float(tt[-1]-tt[0])
    for s,(c,l) in dict(L=('CAMERA_LEFT_FRONT','LIDAR_LEFT'),R=('CAMERA_RIGHT_FRONT','LIDAR_RIGHT')).items(): row['gap'+s]=(f[l]-f[c])/1000 if l in f and c in f else None
    row['roof']=[(f[l]-f['CAMERA_LEFT_FRONT'])/1000 for l in ('LIDAR_TOP_FRONT','LIDAR_TOP_LEFT','LIDAR_TOP_RIGHT') if l in f]
    out.append(row)
json.dump(out,open('/private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/speed.json','w'))
print('missing speed',sum('v250000' not in r for r in out),'poses in window',C.Counter(r['n250000'] for r in out).most_common(5),'max diff of the two windows',max(abs(r['v250000']-r.get('v100000',r['v250000'])) for r in out if 'v250000' in r))
q=lambda x:'n %d min %.1f q25 %.1f median %.1f mean %.1f q75 %.1f max %.1f'%(len(x),*np.percentile(x,[0,25,50]),np.mean(x),*np.percentile(x,[75,100]))
v=np.array([r['v250000'] for r in out]); ar=np.array([r['area'] for r in out]); pl=np.array([r['place'] for r in out]); mw=ar=='highway'
print('areas',C.Counter(ar)); 
for a in sorted(set(ar)): print(a,'places',len(set(pl[ar==a])),q(v[ar==a]),'standing (<.5 m/s)',int((v[ar==a]<.5).sum()))
print('not motorway',q(v[~mw]),'standing',int((v[~mw]<.5).sum())); print('motorway',q(v[mw]))
pm=[np.mean(v[(pl==p)&~mw]) for p in sorted(set(pl[~mw]))]; rm=[np.sqrt(np.mean(v[(pl==p)&~mw]**2)) for p in sorted(set(pl[~mw]))]; print('26 places, mean speed inside',q(pm)); print('rms speed: places equal %.2f, scenes equal %.2f, motorway %.2f'%(np.sqrt(np.mean(np.square(rm))),np.sqrt(np.mean(v[~mw]**2)),np.sqrt(np.mean(v[mw]**2))))
print('gaps laser-camera ms: left',q([r['gapL'] for r in out if r['gapL'] is not None]),'right',q([r['gapR'] for r in out if r['gapR'] is not None])); print('roof',q([x for r in out for x in r['roof']]))
for p in sorted(set(pl[~mw])):
    k=(pl==p)&~mw; print(p,k.sum(),dict(C.Counter(ar[k])),'v %.1f..%.1f mean %.1f'%(v[k].min(),v[k].max(),v[k].mean()),'j60',sum(out[i]['j60'] for i in np.flatnonzero(k)))
