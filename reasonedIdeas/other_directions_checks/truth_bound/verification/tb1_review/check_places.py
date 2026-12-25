import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np, collections
from common import *
D, X = data()
for s in ['DDAD','KITTI','NYUv2','iBims-1','ZEDD']:
    P, place = D[s]; fn = X[s]['fn']; pl = X[s]['pl']
    labs = np.unique(place)
    print('==', s, 'places', len(labs), 'photos', len(place))
    if s == 'NYUv2':
        num = np.array([int(f) for f in fn]); blk = num // 8
        # is place a bijection with blk?
        pairs = set(zip(place.tolist(), blk.tolist())); print('  place<->photo//8 pairs', len(pairs), 'unique blk', len(set(blk)))
    if s == 'DDAD':
        num = np.array([int(f.split('/')[1]) for f in fn]); blk = num // 80
        pairs = set(zip(place.tolist(), blk.tolist())); print('  place<->frame//80 pairs', len(pairs), 'unique blk', len(set(blk)))
    if s == 'KITTI':
        pairs = set(zip(place.tolist(), pl.tolist())); print('  place<->drive pairs', len(pairs))
        day = collections.Counter(p[:10] for p in dict.fromkeys(pl)); print('  drives per day', dict(day))
    if s == 'iBims-1':
        typ = collections.Counter(f.rsplit('_',1)[0] for f in fn); print('  room types', dict(typ))
    if s == 'ZEDD':
        print('  ids', list(fn[:10]))
