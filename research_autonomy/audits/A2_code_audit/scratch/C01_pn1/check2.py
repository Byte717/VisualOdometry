"""Part 3 and part 4 recomputation with alternative countings (audit A2, C01_pn1). Read-only."""
import json, re, itertools, collections
import numpy as np
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LOCK = ('delivery_area', 'pipes', 'terrace')
def load(run):
    out = {}
    for s in SEVEN:
        for l in open(f'{PUB}/{run}/{s}.jsonl'):
            r = json.loads(l); f = r['filename']
            if s == 'ETH3D' and f.split('/')[0] in LOCK: continue
            v = r['metric_scale']
            if v is not None and v > 0: out[s, f] = -np.log(v)
    return out
def site(s, f, perphoto=False):
    p = f.split('/')
    if s in ('KITTI', 'ETH3D'): return p[0]
    if s == 'DIODE': return '/'.join(p[1:4])
    if s == 'HAMMER': return re.match(r'scene\d+', p[0]).group(0)
    if perphoto: return f
    if s == 'NYUv2': return int(f)//8
    if s == 'DDAD': return int(p[1])//80
    return f
# part 4
for m in ('metricanything_pointmap', 'moge2', 'depthpro2_h', 'moge2_withK'):
    E = load(m); r = {}
    for pp in (True, False):
        P = collections.defaultdict(lambda: collections.defaultdict(list))
        for (s, f), e in E.items(): P[s][site(s, f, pp)].append(abs(e))
        r[pp] = np.mean([np.mean([np.mean(v) for v in P[s].values()]) for s in SEVEN])
    print(m, len(E), 'per-photo NYU/DDAD %.4f' % r[True], 'blocks %.4f' % r[False], 'photos-equal-in-set %.4f' % np.mean([np.mean([abs(e) for (s2, f), e in E.items() if s2 == s]) for s in SEVEN]))
# part 3
enc = dict(moge2='v2', moge3='v2', metricanything_pointmap='v2', foundationgeo='v3', unidepth_v2='v2', unik3d='v2', depth_pro='v2', depthpro2='v3', metricanything_depthmap='v3', metric3d_v2='v2', da3_metric='v2', depthvlm='other')
line = dict(moge2='M', moge3='M', metricanything_pointmap='M', foundationgeo='F', unidepth_v2='U', unik3d='U', depth_pro='D', depthpro2='D', metricanything_depthmap='M', metric3d_v2='3', da3_metric='T', depthvlm='V')
for arm, use in (('U', [m for m in enc if m not in ('metricanything_depthmap', 'metric3d_v2', 'da3_metric', 'depthvlm')]), ('K', list(enc))):
    E = {m: load(m + ('_withK' if arm == 'K' and m not in ('metric3d_v2', 'metricanything_depthmap') else '')) for m in use}
    K = sorted(set.intersection(*map(set, E.values())))
    out = {}
    for mode in ('photo', 'place'):
        O = {'same': [], 'different': []}
        for a, b in itertools.combinations(E, 2):
            if line[a] == line[b]: continue
            rs = []
            for s in SEVEN:
                ks = [k for k in K if k[0] == s]
                x = np.array([E[a][k] for k in ks]); y = np.array([E[b][k] for k in ks])
                if mode == 'photo': rs.append(np.corrcoef(x, y)[0, 1])
                else:
                    pl = np.array([str(site(s, k[1])) for k in ks]); u, inv, cnt = np.unique(pl, return_inverse=True, return_counts=True)
                    w = 1/cnt[inv]/len(u); mx, my = w@x, w@y; rs.append((w@((x-mx)*(y-my)))/np.sqrt((w@((x-mx)**2))*(w@((y-my)**2))))
            O['same' if enc[a] == enc[b] else 'different'].append(np.mean(rs))
        out[mode] = (round(np.mean(O["same"]), 5), len(O['same']), round(np.mean(O["different"]), 5), len(O['different']))
    print(arm, len(E), len(K), out)
