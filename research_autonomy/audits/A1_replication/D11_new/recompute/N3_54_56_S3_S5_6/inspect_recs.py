import gzip, json, sys, collections
p=sys.argv[1]
C=collections.Counter(); keys=collections.Counter(); places=collections.defaultdict(set)
n=0
for line in gzip.open(p,'rt'):
    r=json.loads(line); n+=1
    keys[tuple(sorted(r.keys()))]+=1
    C[(r.get('set'),r.get('model'),r.get('frame'),r.get('cam'),r.get('tokens'))]+=1
    places[r.get('set')].add(r.get('place'))
print(n)
for k,v in keys.items(): print(v,k)
for k,v in sorted(C.items(), key=lambda x: str(x[0])): print(k,v)
for s,v in places.items(): print(s,len(v), sorted(v)[:6])
