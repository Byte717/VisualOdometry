import json, numpy as np
R = [json.loads(l) for l in open('b.jsonl')]; rms = lambda x: np.sqrt(np.nanmean(np.square(x)))
for st, K in (('trucks', ('city', 'rural', 'depot')), ('foot', ('market', 'indoor', 'park', 'square'))):
    X = [q[3] for q in R if q[0] in K]
    for c in X[0]:
        a = np.array([x[c] for x in X], float); r0 = np.array([x['right'] for x in X], float); print(f"{st} {c:11s} photos {len(a)}, scenes {len({(q[0], q[1]) for q in R if q[0] in K})} | truth off by: mean {np.nanmean(a[:, 0]):+.3f}, rms {rms(a[:, 0]):.3f} | (b) says: mean {np.nanmean(a[:, 1]):+.3f}, rms {rms(a[:, 1]):.3f} | extra over the right laser: truth {np.nanmean(a[:, 0]-r0[:, 0]):+.3f}")
