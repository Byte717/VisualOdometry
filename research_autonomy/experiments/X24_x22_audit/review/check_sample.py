"""Reviewer check of sample.json against RULES and the npz. usage: python check_sample.py <sample.json> <npz>"""
import json, sys
from collections import Counter
import numpy as np

def main(argc, *argv):
    S = json.load(open(argv[1]))['photos']
    z = np.load(argv[2], allow_pickle=True)
    ds, pl, fn = (np.asarray(z[k]).astype(str) for k in ('ds', 'pl', 'fn'))
    runs = [str(x) for x in z['runs']]
    print('runs', len(runs), [r for r in runs if any(m in r for m in ('moge2', 'metricanything', 'foundationgeo', 'unik3d', 'unidepth'))])
    print('sets in npz', dict(Counter(ds.tolist())))
    for s in sorted(set(ds)):
        m = ds == s
        print(f'  {s}: places {len(set(pl[m]))}, photos {m.sum()}, unique fn {len(set(fn[m]))}')
    # duplicate (set, fn)?
    keys = list(zip(ds, fn))
    print('duplicate (set,fn) in npz:', len(keys) - len(set(keys)))
    print('sample per set', dict(Counter(p['set'] for p in S)))
    print('gate per set', dict(Counter(p['set'] for p in S if p['gate'])))
    for s in ('HAMMER', 'KITTI'):
        c = Counter(p['place'] for p in S if p['set'] == s)
        print(f'  {s} per place: n places {len(c)}, counts {sorted(set(c.values()))}')
        g = Counter(p['place'] for p in S if p['set'] == s and p['gate'])
        print(f'  {s} gate per place: n places {len(g)}, counts {sorted(set(g.values()))}')
    for s in ('NYUv2', 'iBims-1', 'DDAD', 'ETH3D'):
        c = Counter(p['place'] for p in S if p['set'] == s)
        print(f'  {s}: places in sample {len(c)} for {sum(c.values())} photos')
    # place in sample equals npz place
    row = {(a, b): i for i, (a, b) in enumerate(keys)}
    bad = [p for p in S if pl[row[(p['set'], p['id'])]] != p['place']]
    print('place mismatches vs npz:', len(bad))
    # published errors of the gate photos: NaN?
    E = z['E']
    cols = [runs.index(m + s) for m in ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2') for s in ('', '_withK')]
    gi = [row[(p['set'], p['id'])] for p in S if p['gate']]
    print('NaN in published errors of gate photos (10 runs):', int(np.isnan(E[np.ix_(gi, cols)]).sum()))
    allrows = [row[(p['set'], p['id'])] for p in S]
    print('NaN in published errors of all sampled photos (10 runs):', int(np.isnan(E[np.ix_(allrows, cols)]).sum()))
    return 0

if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
