"""Own constants (fitted on the other benchmarks, refitted in every draw), Table 5 col 3, S9 eight models,
leave-one-set-out, entries holding over sets, and seed-averaged intervals of single rows. Writes out_t5b.json"""
import sys, json, itertools as it
sys.path.insert(0, '.')
from lib import *

C = 0.0407
REF, REFK = 'moge2', 'moge2_withK'
T5 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2']
EIGHT = ['moge2', 'moge3', 'depth_pro', 'foundationgeo', 'metricanything_pointmap', 'unik3d', 'unidepth_v2', 'depthpro2']
BIG = 10000
out = {}
b, z = load_npz()


def own_M(bench, model, sets, W):
    Ms, cs = own_const_M(bench, model, sets, W)
    return np.mean([Ms[s] for s in sets], axis=0), Ms


def own_gain_vs_plain(bench, model, sets, W):
    Mo, _ = own_M(bench, model, sets, W)
    return gain(Mo, M_fixed(bench, model, sets, W, 0.0))


# ---------- Table 5 column 3 (both sides with own constants) and per-set gains for the t interval
O7 = ones(b, SEVEN)
W = draws(b, SEVEN, BIG, 0)
ownW, ownO, ownSetO = {}, {}, {}
for m in T5 + [REF]:
    ownW[m], _ = own_M(b, m, SEVEN, W)
    ownO[m], Ms = own_M(b, m, SEVEN, O7)
    ownSetO[m] = {s: float(Ms[s][0]) for s in SEVEN}
col3 = {}
for m in T5:
    g = gain(ownW[m], ownW[REF])
    col3[m] = dict(point=float(gain(ownO[m], ownO[REF])[0]), ci=pct(g),
                   t=tint([100 * (1 - ownSetO[m][s] / ownSetO[REF][s]) for s in SEVEN]))
out['col3'] = col3


# ---------- the 26 entries of the first four columns: place verdict and t verdict
def psg(x, cx, ref, cref, sets=SEVEN):
    return [float(gain(M_set_fixed(b, x, s, O7, cx), M_set_fixed(b, ref, s, O7, cref))[0]) for s in sets]


def fixed(x, cx, ref, cref, sets, Wd):
    return gain(M_fixed(b, x, sets, Wd, cx), M_fixed(b, ref, sets, Wd, cref))


entries = []
# MoGe-2 plus one constant: col1 and col4
entries.append(('const', 'col1', pct(fixed(REF, C, REF, 0, SEVEN, W)), tint(psg(REF, C, REF, 0))))
entries.append(('const', 'col4', pct(fixed(REFK, C, REFK, 0, SEVEN, W)), tint(psg(REFK, C, REFK, 0))))
for m in T5:
    entries.append((m, 'col1', pct(fixed(m, 0, REF, 0, SEVEN, W)), tint(psg(m, 0, REF, 0))))
    entries.append((m, 'col2', pct(fixed(m, 0, REF, C, SEVEN, W)), tint(psg(m, 0, REF, C))))
    entries.append((m, 'col3', col3[m]['ci'], col3[m]['t']))
    entries.append((m + '_withK', 'col4', pct(fixed(m + '_withK', 0, REFK, 0, SEVEN, W)), tint(psg(m + '_withK', 0, REFK, 0))))
hold = []
for name, col, ci, t in entries:
    wp, wt = word(*ci), word(t[1], t[2])
    if wp != 'not shown' and wp == wt:
        hold.append((name, col))
out['entries'] = entries
out['M297.w1'] = hold

# ---------- M299.w1: cols 1-2 that exclude 0 on seven but include 0 on six (without DIODE)
SIX = [s for s in SEVEN if s != 'DIODE']
W6 = draws(b, SIX, BIG, 0)
chg = []
for name, cx, ref, cref in [('const', C, REF, 0)] + [(m, 0, REF, 0) for m in T5] + [(m + '+c', 0, REF, C) for m in T5]:
    x = REF if name == 'const' else name.replace('+c', '')
    c7 = pct(fixed(x, cx, ref, cref, SEVEN, W))
    c6 = pct(fixed(x, cx, ref, cref, SIX, W6))
    p6 = float(fixed(x, cx, ref, cref, SIX, ones(b, SIX))[0])
    chg.append((name, c7, p6, c6, word(*c7) != 'not shown' and word(*c6) == 'not shown'))
out['M299'] = chg
out['M299.w1'] = sum(1 for r in chg if r[-1])

# ---------- S9 / 5.5: eight models as the older one, each with its own constant
plainW = {m: M_fixed(b, m, SEVEN, W, 0.0) for m in EIGHT}
ownW8 = {m: (ownW[m] if m in ownW else own_M(b, m, SEVEN, W)[0]) for m in EIGHT}
leads = []
for x, y in it.permutations(EIGHT, 2):  # x over y
    ci_plain = pct(gain(plainW[x], plainW[y]))
    ci_own = pct(gain(plainW[x], ownW8[y]))
    leads.append(dict(x=x, older=y, plain=ci_plain, own=ci_own))
L_moge2 = [l for l in leads if l['older'] == 'moge2' and l['plain'][0] > 0]
L_other = [l for l in leads if l['older'] != 'moge2' and l['plain'][0] > 0]
out['eight_leads_over_moge2'] = [(l['x'], l['plain'], l['own']) for l in L_moge2]
out['M312.w2'] = len(L_moge2)
out['M312.w3'] = sum(1 for l in L_moge2 if l['own'][0] <= 0)
out['M312.1'] = len(L_other)
out['M312.w4'] = len(set(l['older'] for l in L_other))
out['M312.w5'] = sum(1 for l in L_other if l['own'][0] <= 0)
out['M312.w5_which'] = [(l['x'], l['older'], l['own']) for l in L_other if l['own'][0] <= 0]
out['eight_own_vs_plain'] = {}
for m in EIGHT + ['moge3_vitg']:
    om = ownW8[m] if m in ownW8 else own_M(b, m, SEVEN, W)[0]
    out['eight_own_vs_plain'][m] = dict(point=float(gain(own_M(b, m, SEVEN, O7)[0], M_fixed(b, m, SEVEN, O7))[0]),
                                       ci=pct(gain(om, plainW.get(m, M_fixed(b, m, SEVEN, W)))))

# ---------- M273.w2: MoGe-2's own constant over plain MoGe-2, one set left out
loo = {}
for s in SEVEN:
    sets = [t for t in SEVEN if t != s]
    Ws = {t: W[t] for t in sets}
    g = own_gain_vs_plain(b, REF, sets, Ws)
    gp = float(own_gain_vs_plain(b, REF, sets, ones(b, sets))[0])
    loo[s] = (gp, pct(g), word(*pct(g)))
out['own_moge2_loo'] = loo
out['M273.w2'] = sum(1 for v in loo.values() if v[2] == 'not shown')
# .0407 without each set
out['const_loo'] = {s: (float(fixed(REF, C, REF, 0, [t for t in SEVEN if t != s], ones(b, [t for t in SEVEN if t != s]))[0]),
                        pct(fixed(REF, C, REF, 0, [t for t in SEVEN if t != s], {t: W[t] for t in SEVEN if t != s})))
                    for s in SEVEN}


# ---------- seed-averaged intervals (10 seeds x 1000) for single rows
def row_fixed(x, cx, ref, cref, sets):
    pt = float(fixed(x, cx, ref, cref, sets, ones(b, sets))[0])
    lo, hi, slo, shi = seeds_interval(lambda sd, B: fixed(x, cx, ref, cref, sets, draws(b, sets, B, sd)))
    return dict(point=pt, lo=lo, hi=hi, lo_sd=slo, hi_sd=shi)


def row_own(m, sets=SEVEN):
    pt = float(own_gain_vs_plain(b, m, sets, ones(b, sets))[0])
    lo, hi, slo, shi = seeds_interval(lambda sd, B: own_gain_vs_plain(b, m, sets, draws(b, sets, B, sd)))
    return dict(point=pt, lo=lo, hi=hi, lo_sd=slo, hi_sd=shi)


noDK = [s for s in SEVEN if s not in ('DDAD', 'KITTI')]
noK = [s for s in SEVEN if s != 'KITTI']
out['rows'] = {
    'M307.1': row_fixed('metricanything_pointmap', 0, REF, C, noDK),
    'M546.3': row_fixed('metricanything_pointmap', 0, REF, C, noK),
    'M546.4': row_fixed('depthpro2_h', 0, REF, C, noK),
    'M312.2': row_own('moge2'),
    'M312.3': row_own('moge3'),
    'M312.3_alt_vitg': row_own('moge3_vitg'),
    'M312.5': row_own('depth_pro'),
}
json.dump(out, open('out_t5b.json', 'w'), indent=1)
for k in ['M297.w1', 'M299.w1', 'M312.w2', 'M312.w3', 'M312.1', 'M312.w4', 'M312.w5', 'M312.w5_which', 'M273.w2', 'own_moge2_loo', 'rows', 'col3', 'eight_own_vs_plain', 'eight_leads_over_moge2']:
    print(k, json.dumps(out[k]))
