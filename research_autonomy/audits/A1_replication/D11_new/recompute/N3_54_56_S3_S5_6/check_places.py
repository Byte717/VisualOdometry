import sys; sys.path.insert(0, '.')
from lib import *
b, z = load_npz()
for s in SEVEN: print(s, b.sets[s].P, len(b.sets[s].ids))
b6, _ = load_npz(diode='scenes'); print('DIODE scenes', b6.sets['DIODE'].P)
# compare with npz labels for non-blocked sets
ds, pl, fn = z['ds'], z['pl'], z['fn']
bad = 0
for s in ['KITTI', 'ETH3D', 'iBims-1', 'DIODE', 'HAMMER']:
    m = ds == s
    for i, p in zip(fn[m], pl[m]):
        if place_of(s, str(i)) != str(p): bad += 1
print('mismatch with npz pl', bad)
X = {}
for r in jload_gz(ROOT + '/results/x22/records.jsonl.gz'):
    X[(r['set'], r['id'])] = r['place']
bad = sum(1 for (s, i), p in X.items() if place_of(s, i) != p)
print('mismatch with x22 place', bad, 'of', len(X))
Y = {}
for r in jload_gz(ROOT + '/results/x25/records.jsonl.gz'):
    Y[(r['set'], r['id'])] = r['place']
bad = [(k, p, place_of(k[0], k[1])) for k, p in Y.items() if place_of(k[0], k[1]) != p]
print('mismatch with x25 place', len(bad), 'of', len(Y), bad[:3])
