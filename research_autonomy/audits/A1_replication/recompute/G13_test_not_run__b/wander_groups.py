import json, csv, collections, sys
G='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/'
t=json.load(open(G+'wanderland_times335.json'))['scenes']
# recompute 60-min groups: sort by first photo time; gap > 3600 s after the last photo so far starts a new group
ts=sorted(t,key=lambda s:s['first_photo_unix'])
gid={}; g=-1; last=None
for s in ts:
    if last is None or s['first_photo_unix']-last>3600:
        g+=1
    gid[s['scene_id']]=g
    last=s['last_photo_unix'] if last is None else max(last,s['last_photo_unix'])
print('groups over all 335 scenes (recomputed):', g+1)
# agreement with stored labels
stored={s['scene_id']:s['group60'] for s in t}
pairs=collections.defaultdict(set)
for k in gid: pairs[gid[k]].add(stored[k])
print('recomputed groups mapping to >1 stored label:', sum(len(v)>1 for v in pairs.values()))
s166=json.load(open(G+'wanderland_scored166.json'))
ids=[x['scene_id'] for x in s166]
print('scored scenes:',len(ids),'distinct:',len(set(ids)))
print('groups among scored166 (recomputed):', len(set(gid[i] for i in ids)))
print('groups among scored166 (stored labels):', len(set(x['group60'] for x in s166)))
uses=collections.Counter(s['use'] for s in t); print(uses)
sc_t=[s['scene_id'] for s in t if s['use']=='scored']
extra=set(sc_t)-set(ids); print('use=scored in times335 but not in scored166:', len(extra))
rows=list(csv.DictReader(open(G+'wanderland_sizes335.csv')))
print('notes:', collections.Counter(r['note'] for r in rows))
for r in rows:
    if r['scene_id'] in extra or r['use'].startswith('not scored'):
        print(r['scene_id'], r['group60'], r['use'], r['note'])
for s in t:
    if s['use'].startswith('not scored'): 
        n=sum(1 for x in t if gid[x['scene_id']]==gid[s['scene_id']])
        print('D49 scene', s['scene_id'], 'group', s['group60'], 'scenes in recomputed group', n)
# groups among 169 = 166 + D49 + 2 others
print('groups among scored168 + D49 (recomputed):', len(set(gid[s['scene_id']] for s in t if s['use'] in ('scored','not scored (D49)'))))
