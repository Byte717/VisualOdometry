"""Do seven-set averages foretell the winner on three later sets? Marks were written in the ideas file first."""
import gzip, json, math, random
from collections import defaultdict
B = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/'
M = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
S7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; NEW = ['zedd', 'rellis', 'fiord']
old = json.load(open(B+'a_dimed.json'))['table']; r1 = json.load(open(B.replace('R2', 'R1')+'r10_dimed.json'))['k_effect']
arms = set(); D = {}
for s in NEW:
    d = defaultdict(lambda: defaultdict(list)); g = {}
    for x in gzip.open(B+f'gate1_records/{s}.jsonl.gz', 'rt'):
        r = json.loads(x); arms.add(r['arm']); d[r['arm']][r['scene']].append(abs(r['e_med']))
    D[s] = {a: {k: sum(v)/len(v) for k, v in z.items()} for a, z in d.items()}
print('arms', sorted(arms))


def err(s, a, ks=None):
    z = D[s][a]; ks = ks or list(z); return sum(z[k] for k in ks)/len(ks)


for reg in ('U', 'K'):
    o = {m: {s: (old[m][s] if reg == 'U' else r1[f'{m}/{s}']['abs_k']) for s in S7} for m in M}
    av = {m: sum(o[m].values())/7 for m in M}
    if not all(f'{m}/{reg}' in D[s] for m in M for s in NEW): print(reg, 'arms missing', [f'{m}/{reg}' for m in M for s in NEW if f'{m}/{reg}' not in D[s]][:5]); continue
    e = {m: {s: err(s, f'{m}/{reg}') for s in NEW} for m in M}
    print('\n==', {'U': 'no camera', 'K': 'true camera'}[reg], 'sites', {s: len(D[s][f'moge2/{reg}']) for s in NEW})
    for m in sorted(M, key=av.get): print(f'{m:26s} seven sets {av[m]:.3f} | ', ' '.join(f'{s} {e[m][s]:.3f}' for s in NEW))
    win = {s: 0 for s in NEW}; res = []; inside = 0
    for i, a in enumerate(M):
        for b in M[i+1:]:
            if av[a] > av[b]: a, b = b, a
            y = [math.log(o[a][s]/o[b][s]) for s in S7]; mu = sum(y)/7; sd = math.sqrt(sum((v-mu)**2 for v in y)/6); h = 2.447*sd*math.sqrt(8/7)
            P = .5*(1+math.erf(-mu/(sd*math.sqrt(8/7))/math.sqrt(2)))
            for s in NEW:
                z = math.log(e[a][s]/e[b][s]); win[s] += z < 0; inside += abs(z-mu) <= h; res.append((P, z < 0))
    print('seven-set winner wins', sum(win.values()), 'of', len(res), win, '| expected from the seven sets %.1f' % sum(p for p, _ in res), '| inside the 95%% prediction interval %d of %d' % (inside, len(res)))
    for s in NEW:
        r = sorted(M, key=lambda m: e[m][s]); print('  ', s, 'best', r[0], '| rank of the seven-set winner', r.index(min(M, key=av.get))+1, 'of 5 | spread best to worst %.0f%%' % (100*(e[r[-1]][s]/e[r[0]][s]-1)))
