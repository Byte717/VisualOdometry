"""Whole photos (results/x22) and fewer image tokens (results/x25); place part on cut and whole photos.
Writes out_wt.json"""
import sys, json, collections
sys.path.insert(0, '.')
from lib import *

C = 0.0407
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
FOUR = MODELS[1:]
SIX = [s for s in SEVEN if s != 'DIODE']
out = {}

z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz')
runs = [str(r) for r in z['runs']]
pub = {}
for j, r in enumerate(runs):
    for i, (s, f) in enumerate(zip(z['ds'], z['fn'])):
        pass
ds, fn, E = z['ds'], z['fn'], z['E']
for m in MODELS:
    for cam, rn in (('U', m), ('K', m + '_withK')):
        j = runs.index(rn)
        for s, f, e in zip(ds, fn, E[:, j]):
            pub[(str(s), str(f), m, cam)] = float(e)

x22 = {}
models22 = set()
for r in jload_gz(ROOT + '/results/x22/records.jsonl.gz'):
    models22.add(r['model'])
    if r['frame'] == 'W' and r['cam'] in ('U', 'K') and r['model'] in MODELS:
        x22[(r['set'], r['id'], r['model'], r['cam'])] = r['e']
x25 = {}
models25 = set()
for r in jload_gz(ROOT + '/results/x25/records.jsonl.gz'):
    models25.add(r['model'])
    few = (r['level'] == 'low')
    assert (not few) or r['tokens'] in (1200, 0)
    if few and r['cam'] in ('U', 'K'):
        x25[(r['set'], r['frame'], r['id'], r['model'], r['cam'])] = r['e']
out['models_x22'] = sorted(models22)
out['models_x25'] = sorted(models25)
out['M534.w2'] = len(set(models22) - {'moge2_normal'})
out['M534.w3'] = len(models25)


def source(frame, level):
    """dict (set,id,model,cam)->e for frame W/L at level most/few"""
    d = {}
    for s in SEVEN:
        pass
    if level == 'most':
        if frame == 'L':
            return {k: v for k, v in pub.items()}
        d = {k: v for k, v in x22.items()}
        d.update({k: v for k, v in pub.items() if k[0] == 'DIODE'})
        return d
    fr = frame
    for (s, f, i, m, cam), e in x25.items():
        if (s == 'DIODE' and f == 'W') or (s != 'DIODE' and f == fr):
            d[(s, i, m, cam)] = e
    return d


def build(frames_levels, diode='scans'):
    """bench with models 'm|cam|frame|level', photos = intersection over all requested sources"""
    srcs = {fl: source(*fl) for fl in frames_levels}
    b = Bench()
    lost = {}
    for s in SEVEN:
        idsets = []
        for fl, d in srcs.items():
            for m in MODELS:
                for cam in ('U', 'K'):
                    idsets.append(set(i for (ss, i, mm, cc) in d if ss == s and mm == m and cc == cam))
        common = sorted(set.intersection(*idsets))
        lost[s] = max(len(x) for x in idsets) - len(common)
        b.add_set(s, common, [place_of(s, i, diode) for i in common])
        for fl, d in srcs.items():
            for m in MODELS:
                for cam in ('U', 'K'):
                    b.add(f'{m}|{cam}|{fl[0]}|{fl[1]}', s, [d[(s, i, m, cam)] for i in common])
    return b, lost


def verdict_list(fr, lv):
    v = [('constK', f'moge2|K|{fr}|{lv}', C, f'moge2|K|{fr}|{lv}', 0.0)]
    for x in FOUR:
        v.append((x + ' U', f'{x}|U|{fr}|{lv}', 0.0, f'moge2|U|{fr}|{lv}', 0.0))
        v.append((x + ' U+', f'{x}|U|{fr}|{lv}', 0.0, f'moge2|U|{fr}|{lv}', C))
        v.append((x + ' K', f'{x}|K|{fr}|{lv}', 0.0, f'moge2|K|{fr}|{lv}', 0.0))
        v.append((x + ' K+', f'{x}|K|{fr}|{lv}', 0.0, f'moge2|K|{fr}|{lv}', C))
    return v


def G(b, x, cx, r, cr, sets, W):
    return gain(M_fixed(b, x, sets, W, cx), M_fixed(b, r, sets, W, cr))


# ---------- tokens: firm changes
res = {}
for fr in ('W', 'L'):
    for diode in ('scans', 'scenes'):
        b, lost = build([(fr, 'most'), (fr, 'few')], diode)
        out[f'lost_{fr}_{diode}'] = lost
        O = ones(b, SEVEN)
        W0 = draws(b, SEVEN, 10000, 0)
        Ws = [draws(b, SEVEN, 10000, 100 + k) for k in range(20)]
        vm, vf = verdict_list(fr, 'most'), verdict_list(fr, 'few')
        for (name, x, cx, r, cr), (_, x2, cx2, r2, cr2) in zip(vm, vf):
            gm, gf = G(b, x, cx, r, cr, SEVEN, W0), G(b, x2, cx2, r2, cr2, SEVEN, W0)
            wm, wf = word(*pct(gm)), word(*pct(gf))
            stm = sum(word(*pct(G(b, x, cx, r, cr, SEVEN, w))) == wm for w in Ws)
            stf = sum(word(*pct(G(b, x2, cx2, r2, cr2, SEVEN, w))) == wf for w in Ws)
            ch = pct(gf - gm)
            res[(fr, diode, name)] = dict(most=(float(G(b, x, cx, r, cr, SEVEN, O)[0]), pct(gm), wm, stm),
                                          few=(float(G(b, x2, cx2, r2, cr2, SEVEN, O)[0]), pct(gf), wf, stf),
                                          change=ch, change_shown=word(*ch) != 'not shown')
firm, changed, turned = [], [], []
for fr in ('W', 'L'):
    for name, *_ in verdict_list(fr, 'most'):
        a, c = res[(fr, 'scans', name)], res[(fr, 'scenes', name)]
        ch_any = a['most'][2] != a['few'][2] or c['most'][2] != c['few'][2]
        if ch_any:
            changed.append((fr, name, a['most'][2], a['few'][2], c['most'][2], c['few'][2]))
        ok = all(q['most'][2] != q['few'][2] and q['change_shown'] and q['most'][3] >= 19 and q['few'][3] >= 19 for q in (a, c))
        ok = ok and a['few'][2] == c['few'][2]
        if ok:
            firm.append((fr, name, a['most'][2], a['few'][2]))
        for q in (a, c):
            if {q['most'][2], q['few'][2]} == {'ahead', 'behind'}:
                turned.append((fr, name))
out['tokens_changed'] = changed
out['tokens_firm'] = firm
out['M301.w1'] = len(firm)
out['M301.w2'] = len(set(turned))
out['tokens_res'] = {'|'.join(k): v for k, v in res.items()}


# ---------- single rows (10 seeds x 1000)
def row(b, x, cx, r, cr, sets):
    pt = float(G(b, x, cx, r, cr, sets, ones(b, sets))[0])
    lo, hi, slo, shi = seeds_interval(lambda sd, B: G(b, x, cx, r, cr, sets, draws(b, sets, B, sd)))
    return dict(point=pt, lo=lo, hi=hi, lo_sd=slo, hi_sd=shi)

R = {}
bL, _ = build([('L', 'few')])
bW, _ = build([('W', 'few')])
bL6, _ = build([('L', 'few')], 'scenes')
R['M301.3'] = row(bL, 'unik3d|U|L|few', 0, 'moge2|U|L|few', 0, SEVEN)
R['M301.4'] = row(bL, 'foundationgeo|K|L|few', 0, 'moge2|K|L|few', 0, SEVEN)
R['M301.5'] = row(bW, 'metricanything_pointmap|U|W|few', 0, 'moge2|U|W|few', C, SEVEN)
R['M301.6'] = row(bL, 'foundationgeo|U|L|few', 0, 'moge2|U|L|few', 0, SEVEN)
R['M301.6_alt_DIODEscenes'] = row(bL6, 'foundationgeo|U|L|few', 0, 'moge2|U|L|few', 0, SEVEN)
R['M301.6_alt_whole'] = row(bW, 'foundationgeo|U|W|few', 0, 'moge2|U|W|few', 0, SEVEN)
bWm, lostWm = build([('W', 'most')])
out['lost_whole_most'] = lostWm
noDK = [s for s in SEVEN if s not in ('DDAD', 'KITTI')]
R['M316.4'] = row(bWm, 'metricanything_pointmap|U|W|most', 0, 'moge2|U|W|most', C, noDK)
R['MA_whole_over_moge2'] = row(bWm, 'metricanything_pointmap|U|W|most', 0, 'moge2|U|W|most', 0, SEVEN)
R['MA_whole_over_moge2c'] = row(bWm, 'metricanything_pointmap|U|W|most', 0, 'moge2|U|W|most', C, SEVEN)
out['rows'] = R
W0 = draws(bWm, SEVEN, 10000, 0)
out['whole_U_plusc'] = {x: pct(G(bWm, f'{x}|U|W|most', 0, 'moge2|U|W|most', C, SEVEN, W0)) for x in FOUR}
out['whole_K'] = {x: pct(G(bWm, f'{x}|K|W|most', 0, 'moge2|K|W|most', 0, SEVEN, W0)) for x in FOUR}
out['M316.w1'] = sum(1 for v in out['whole_U_plusc'].values() if v[0] > 0)
out['M317.w1'] = sum(1 for v in out['whole_K'].values() if v[0] > 0)


# ---------- place part c_place per set, cut and whole, unknown camera
def lines(b, fr, lv, s):
    a = (b.err[f'moge2|U|{fr}|{lv}'][s] + b.err[f'metricanything_pointmap|U|{fr}|{lv}'][s]) / 2
    u = (b.err[f'unidepth_v2|U|{fr}|{lv}'][s] + b.err[f'unik3d|U|{fr}|{lv}'][s]) / 2
    sd = b.sets[s]
    return sd.place_mean(a), sd.place_mean(u)


def cplace_w(A, U, Wt):
    """Wt (B,P) counts; c_place over the drawn places."""
    n = Wt.sum(1, keepdims=True)
    am = (Wt * A).sum(1, keepdims=True) / n
    um = (Wt * U).sum(1, keepdims=True) / n
    a, u = A - am, U - um
    return 2 * (Wt * a * u).sum(1) / ((Wt * a * a).sum(1) + (Wt * u * u).sum(1))


bC, lostC = build([('L', 'most'), ('W', 'most')])
out['lost_place_part'] = lostC
cp = {}
for fr in ('L', 'W'):
    for s in SEVEN:
        A, U = lines(bC, fr, 'most', s)
        P = len(A)
        pt = float(cplace_w(A, U, np.ones((1, P)))[0])
        if P <= 10:
            Cs, cnt = exact_draws(P)
            v = cplace_w(A, U, Cs)
            ok = np.isfinite(v)
            lo = exact_pct(v[ok], cnt[ok], .025)
            hi = exact_pct(v[ok], cnt[ok], .975)
            ci = [lo['linear'], hi['linear']]
            alts = dict(lo=lo, hi=hi)
        else:
            rng = np.random.default_rng(0)
            Wt = rng.multinomial(P, np.full(P, 1 / P), size=10000).astype(float)
            ci = pct(cplace_w(A, U, Wt))
            alts = None
        cp[(fr, s)] = dict(point=pt, ci=ci, alts=alts)
out['cplace'] = {'|'.join(k): v for k, v in cp.items()}
shownL = [s for s in SEVEN if cp[('L', s)]['ci'][0] > 0]
shownW = [s for s in SEVEN if cp[('W', s)]['ci'][0] > 0]
out['cplace_shown_cut'] = shownL
out['cplace_shown_whole'] = shownW
out['M373.w1'] = len([s for s in shownL if s in shownW])
vals = [cp[('L', s)]['point'] for s in SEVEN]
out['cplace_t_cut'] = tint(vals)
out['cplace_t_whole'] = tint([cp[('W', s)]['point'] for s in SEVEN])
json.dump(out, open('out_wt.json', 'w'), indent=1, default=str)
for k in ['models_x22', 'models_x25', 'M534.w2', 'M534.w3', 'tokens_changed', 'tokens_firm', 'M301.w1', 'M301.w2', 'rows',
          'whole_U_plusc', 'whole_K', 'M316.w1', 'M317.w1', 'cplace_shown_cut', 'cplace_shown_whole', 'M373.w1', 'cplace_t_cut', 'cplace_t_whole',
          'lost_whole_most', 'lost_place_part']:
    print(k, json.dumps(out[k], default=str))
