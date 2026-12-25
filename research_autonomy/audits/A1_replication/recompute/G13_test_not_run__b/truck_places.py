import json, collections, math
G='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/'
ts=json.load(open(G+'truck_scored.json'))
print('entries', len(ts), 'keys', ts[0].keys())
print(collections.Counter(x['area'] for x in ts))
nm=[x for x in ts if x['area']!='highway']
print('non-highway entries', len(nm), 'distinct scenes', len(set(x['scene'] for x in nm)))
hw=[x for x in ts if x['area']=='highway']; print('highway', len(hw))
dropped=[l.split()[0] for l in open(G+'truck_dropped.txt') if l.strip()]
print('dropped', len(dropped), 'in scored list:', sum(d in set(x['scene'] for x in ts) for d in dropped))
# min pairwise distance among non-highway places
import itertools
xy=[(x['xyz'][0],x['xyz'][1]) for x in nm]
md=min(math.dist(a,b) for a,b in itertools.combinations(xy,2))
print('min pairwise distance non-highway (m):', round(md,1))
# 5 km cells
cells=set((int(a//5000),int(b//5000)) for a,b in xy)
print('5km cells among non-highway:', len(cells))
