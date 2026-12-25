"""Table 5 family (published runs, cut photos, npz). Writes out_t5.json"""
import sys, json
sys.path.insert(0, '.')
from lib import *

C = 0.0407
REF, REFK = 'moge2', 'moge2_withK'
T5 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2']
RUNS18 = T5 + ['moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro',
               'depthpro2_b', 'depthpro2_s', 'moge2_vitb', 'moge2_vits',
               'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']
K = lambda m: m + '_withK'
BIG = 10000
out = {}

b, z = load_npz()
runs = [str(r) for r in z['runs']]
out['n_U_runs_besides_moge2'] = sum(1 for r in runs if not r.endswith('_withK') and r != REF)
out['n_withK_runs'] = sum(1 for r in runs if r.endswith('_withK'))
out['withK_runs'] = [r for r in runs if r.endswith('_withK')]


def fixed_gain(bench, x, cx, ref, cref, sets, W):
    return gain(M_fixed(bench, x, sets, W, cx), M_fixed(bench, ref, sets, W, cref))


def per_set_gains(bench, x, cx, ref, cref, sets):
    O = ones(bench, sets)
    return [float(gain(M_set_fixed(bench, x, s, O, cx), M_set_fixed(bench, ref, s, O, cref))[0]) for s in sets]


# --- M297.4: MoGe-2 mean |e|, photos equal within a set (5.1) and places equal (5.4/5.5)
bp, _ = load_npz(weight='photos')
out['M297.4_photos'] = float(M_fixed(bp, REF, SEVEN, ones(bp, SEVEN))[0])
out['moge2_places'] = float(M_fixed(b, REF, SEVEN, ones(b, SEVEN))[0])

# --- verdict tables for the 18 runs
def verdicts(bench, sets, seed=0, B=BIG, withK=False):
    W = draws(bench, sets, B, seed)
    O = ones(bench, sets)
    res = {}
    for x in RUNS18:
        xx, rr = (K(x), REFK) if withK else (x, REF)
        g = fixed_gain(bench, xx, 0, rr, 0, sets, W)
        res[x] = dict(point=float(fixed_gain(bench, xx, 0, rr, 0, sets, O)[0]), ci=pct(g))
        if not withK:
            g2 = fixed_gain(bench, xx, 0, rr, C, sets, W)
            res[x]['plusc'] = dict(point=float(fixed_gain(bench, xx, 0, rr, C, sets, O)[0]), ci=pct(g2))
    return res


def count(res, key=None, direction='ahead'):
    n = []
    for x, r in res.items():
        rr = r[key] if key else r
        if word(*rr['ci']) == direction:
            n.append(x)
    return n

V7 = verdicts(b, SEVEN)
out['V7'] = V7
out['ahead_U'] = count(V7)
out['ahead_U_plusc'] = count(V7, 'plusc')
out['M305.w1'] = [x for x in out['ahead_U'] if x in out['ahead_U_plusc']]
VK7 = verdicts(b, SEVEN, withK=True)
out['VK7'] = VK7
out['ahead_K'] = count(VK7)

# M306.w1 DIODE scenes as places
b6, _ = load_npz(diode='scenes')
V7s = verdicts(b6, SEVEN)
out['M306.w1_ahead_U_DIODEscenes'] = count(V7s)
# leave-one-out counts
out['loo'] = {}
for s in SEVEN:
    sets = [t for t in SEVEN if t != s]
    V = verdicts(b, sets)
    VK = verdicts(b, sets, withK=True)
    out['loo'][s] = dict(ahead_U=count(V), ahead_U_plusc=count(V, 'plusc'), ahead_K=count(VK))
# seed stability of the main counts
stab = {}
for sd in range(1, 21):
    V = verdicts(b, SEVEN, seed=sd)
    stab[sd] = (len(count(V)), len(count(V, 'plusc')))
out['seed_stab_counts_U_plusc'] = stab

# --- constant with K, per set and pooled
O7 = ones(b, SEVEN)
W = draws(b, SEVEN, BIG, 0)
out['constK'] = dict(point=float(fixed_gain(b, REFK, C, REFK, 0, SEVEN, O7)[0]),
                     ci=pct(fixed_gain(b, REFK, C, REFK, 0, SEVEN, W)))
out['constU'] = dict(point=float(fixed_gain(b, REF, C, REF, 0, SEVEN, O7)[0]),
                     ci=pct(fixed_gain(b, REF, C, REF, 0, SEVEN, W)))
out['constK_per_set'] = dict(zip(SEVEN, per_set_gains(b, REFK, C, REFK, 0, SEVEN)))
out['M309.w2'] = sum(1 for v in out['constK_per_set'].values() if v < 0)

# --- benchmarks as the sample (t intervals over seven per-set gains)
out['t_DP2H_U'] = tint(per_set_gains(b, 'depthpro2_h', 0, REF, 0, SEVEN))
out['t_MA_U'] = tint(per_set_gains(b, 'metricanything_pointmap', 0, REF, 0, SEVEN))
out['t_constU'] = tint(per_set_gains(b, REF, C, REF, 0, SEVEN))
out['t_constK'] = tint(per_set_gains(b, REFK, C, REFK, 0, SEVEN))
t18 = {x: tint(per_set_gains(b, x, 0, REF, 0, SEVEN)) for x in RUNS18}
out['t18_U'] = t18
out['M309.w1'] = sum(1 for v in t18.values() if v[1] > 0)

# size pairs
fam = {'depthpro2': ['depthpro2_s', 'depthpro2_b', 'depthpro2', 'depthpro2_h'],
       'unidepth_v2': ['unidepth_v2_vits', 'unidepth_v2_vitb', 'unidepth_v2'],
       'unik3d': ['unik3d_vits', 'unik3d_vitb', 'unik3d'],
       'moge3': ['moge3', 'moge3_vitg'],
       'moge2': ['moge2_vits', 'moge2_vitb', 'moge2']}
pairs = []
for f, ms in fam.items():
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            small, large = ms[i], ms[j]
            t = tint(per_set_gains(b, large, 0, small, 0, SEVEN))
            pairs.append(dict(fam=f, large=large, small=small, t=t, decided=(t[1] > 0 or t[2] < 0)))
out['size_pairs'] = pairs
out['pairs_all'] = (sum(p['decided'] for p in pairs), len(pairs))
out['pairs_noMoGe2'] = (sum(p['decided'] for p in pairs if p['fam'] != 'moge2'),
                        sum(1 for p in pairs if p['fam'] != 'moge2'))
# with vitl_normal as MoGe-2 L instead of moge2
alt = []
ms = ['moge2_vits', 'moge2_vitb', 'moge2_vitl_normal']
for i in range(3):
    for j in range(i + 1, 3):
        t = tint(per_set_gains(b, ms[j], 0, ms[i], 0, SEVEN))
        alt.append(t[1] > 0 or t[2] < 0)
out['pairs_moge2_with_vitl_normal'] = (sum(alt), 3)

# seven newer large models: pairs
import itertools as it
cands = {'T5six+moge3_vitg': T5 + ['moge3_vitg'], 'T5six+moge3': T5 + ['moge3'],
         'eight_minus_moge2': ['moge3', 'depth_pro', 'foundationgeo', 'metricanything_pointmap', 'unik3d', 'unidepth_v2', 'depthpro2']}
nl = {}
for k, ms in cands.items():
    d = 0
    for x, y in it.combinations(ms, 2):
        t = tint(per_set_gains(b, x, 0, y, 0, SEVEN))
        d += (t[1] > 0 or t[2] < 0)
    nl[k] = (d, len(ms) * (len(ms) - 1) // 2)
out['newer_large_pairs_decided'] = nl

# HAMMER signed error of withK runs, places equal
hs = {}
for r in out['withK_runs']:
    sd = b.sets['HAMMER']
    hs[r] = float(sd.place_mean(b.err[r]['HAMMER']).mean())
out['HAMMER_signed_withK'] = hs
out['M315.4'] = sum(1 for v in hs.values() if v > 0)

# average of five models, known camera, photos equal within a set (S5)
five = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']
for s in SEVEN:
    bp.add('avg5K', s, np.mean([bp.err[K(m)][s] for m in five], axis=0))
    bp.add('avg5U', s, np.mean([bp.err[m][s] for m in five], axis=0))
Op = ones(bp, SEVEN)
out['M535.2'] = float(fixed_gain(bp, 'avg5K', 0, REFK, 0, SEVEN, Op)[0])
out['avg5U_photos'] = float(fixed_gain(bp, 'avg5U', 0, REF, 0, SEVEN, Op)[0])
# place-weighted alternative
for s in SEVEN:
    b.add('avg5K', s, np.mean([b.err[K(m)][s] for m in five], axis=0))
out['M535.2_alt_places'] = float(fixed_gain(b, 'avg5K', 0, REFK, 0, SEVEN, O7)[0])

json.dump(out, open('out_t5.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('V7', 'VK7', 'loo', 'size_pairs', 't18_U', 'HAMMER_signed_withK')}, indent=0)[:6000])
