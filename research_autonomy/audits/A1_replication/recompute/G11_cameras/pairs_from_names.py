import json, collections
names=[l.strip() for l in open('diode_names.txt') if l.strip()]
recs=[]
for p in names:
    t,sc,sn,nm=p.split('/')
    a=nm.split('_')
    recs.append(dict(path=p, typ=t, scene=a[0], scan=a[1], turn=int(a[3]), tilt=int(a[4]), name=nm))
by=collections.defaultdict(dict)
for r in recs: by[r['scan']][(r['turn'],r['tilt'])]=r
pairs=[]
for scan,d in sorted(by.items()):
    for (t,c),r in sorted(d.items()):
        k2=((t+20)%360,c)
        if k2 in d: pairs.append(dict(kind='side',a=r['path'],b=d[k2]['path'],scan=scan,scene=r['scene'],typ=r['typ'],turn1=t,turn2=(t+20)%360,tilt1=c,tilt2=c))
        k3=(t,c+20)
        if k3 in d: pairs.append(dict(kind='tilt',a=r['path'],b=d[k3]['path'],scan=scan,scene=r['scene'],typ=r['typ'],turn1=t,turn2=t,tilt1=c,tilt2=c+20))
c=collections.Counter(p['kind'] for p in pairs)
print('photos',len(recs),'scans',len(by),'scenes',len(set(r['scene'] for r in recs)))
print('pairs',len(pairs),c)
print('tilt codes',sorted(set(r['tilt'] for r in recs)),'turn codes n',len(set(r['turn'] for r in recs)))
json.dump(pairs,open('diode_pairs.json','w'))
