"""Which claim carries to a new set? Pairs called decided on the seven sets, and the four-model average, on ten sets."""
import math, random, json
from collections import defaultdict
src = open('/private/tmp/claude-501/s/926784174036/scratchpad/of_gate.py').read().split("for reg in ('U', 'K')")[0]; exec(src)
src2 = open('/private/tmp/claude-501/s/926784174036/scratchpad/of_meta.py').read().split("for metric in ('size'")[0]; m2 = {}; exec(src2, m2)
import os
for alt in ('doubt_dimed', 'c1final/dimed', 'c1rep/dimed', 'fc2/d'):
    p = f'/private/tmp/claude-501/s/926784174036/scratchpad/{alt}/results/main/'
    if os.path.exists(p+'unik3d/HAMMER.jsonl'): m2['ROOT'] = p; break
four = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
E = {a: m2['load'](a, 'size') for a in four}; random.seed(3)
dec = {('foundationgeo', 'moge2'): True, ('metricanything_pointmap', 'moge2'): True, ('unidepth_v2', 'moge2'): False, ('unik3d', 'moge2'): True}   # from of_meta.txt
for i, a in enumerate(four):
    for b in four[i+1:]:
        z = []
        for _ in range(600):
            t = 0
            for s in S7:
                ks = random.choices(sorted(E[a][s]), k=len(E[a][s])); t += math.log(sum(E[a][s][k] for k in ks)/sum(E[b][s][k] for k in ks))/7
            z.append(t)
        z.sort(); dec[(a, b)] = z[15] > 0 or z[584] < 0
av = {m: sum(old[m][s] for s in S7)/7 for m in M+['ensemble']}
hold = n = 0
for (a, b), d in dec.items():
    if not d: continue
    if av[a] > av[b]: a, b = b, a
    w = [err(s, a+'/U') < err(s, b+'/U') for s in NEW]; hold += sum(w); n += 3
print('decided on the seven sets (places resampled):', sum(dec.values()), 'of 10 pairs; the winner also wins on the later sets in', hold, 'of', n)
A = M+['ensemble']; e = {a: {**{s: old[a][s] for s in S7}, **{s: err(s, a+'/U') for s in NEW}} for a in A}; T = S7+NEW
print('no camera, ten sets: loss against the best single model of each set, %')
for a in sorted(A, key=lambda a: sum(math.log(e[a][s]) for s in T)):
    r = [100*(e[a][s]/min(e[m][s] for m in M)-1) for s in T]
    print(f'{a:26s} mean {sum(r)/10:5.0f}  worst {max(r):5.0f}  best single beaten on {sum(x < 0 for x in r)} of 10 | ', ' '.join(f'{s[:6]} {x:+.0f}' for s, x in zip(T, r)))
print('average of 4 beats the single model, sets won of 10:', {m: sum(e['ensemble'][s] < e[m][s] for s in T) for m in M}, '| later three only:', {m: sum(e['ensemble'][s] < e[m][s] for s in NEW) for m in M})
K = {a: {s: err(s, a+'/K') for s in NEW} for a in A}
print('true camera, later three:', {m: sum(K['ensemble'][s] < K[m][s] for s in NEW) for m in M})
