"""Blind recomputation, audit A1, group G06_sec51_table1, part a.

Reads only raw per-photo records:
  experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz   (Table 1 sets, our runs)
  results/dimed_errors/errors_44runs.npz                       (seven benchmarks, published runs of [1])
  ilab_raw/tumref/*.jsonl, ilab_raw/tumref_eval/*.jsonl,
  ilab_raw/dry_tumref/arms.jsonl                               (TUM-Ref, copied read-only from iLab)
Writes raw_results.json next to this file.
"""
import gzip
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))  # research_autonomy
G1 = os.path.join(BASE, 'experiments', 'R2', 'gate1_records')
NPZ = os.path.join(BASE, 'results', 'dimed_errors', 'errors_44runs.npz')

SEEDS = list(range(10))
B = 1000
PCT_METHODS = ['linear', 'lower', 'higher', 'nearest', 'midpoint']

OUT = {}


def put(key, **kw):
    OUT[key] = kw


def draw_weights(rng, n, b):
    """b x n matrix of multiplicities from redrawing n units with replacement."""
    idx = rng.integers(0, n, size=(b, n))
    w = np.zeros((b, n))
    np.add.at(w, (np.arange(b)[:, None], idx), 1.0)
    return w


def all_draws(n):
    """every ordered draw of n units out of n: n**n rows of multiplicities."""
    rows = []
    for seq in itertools.product(range(n), repeat=n):
        w = np.zeros(n)
        for i in seq:
            w[i] += 1
        rows.append(w)
    return np.array(rows)


def pct(v, method='linear'):
    return [float(np.percentile(v, 2.5, method=method)), float(np.percentile(v, 97.5, method=method))]


def seed_summary(ends):
    a = np.array(ends)  # seeds x 2
    return dict(lo=float(a[:, 0].mean()), hi=float(a[:, 1].mean()),
                lo_sd=float(a[:, 0].std(ddof=1)), hi_sd=float(a[:, 1].std(ddof=1)),
                n_seeds=len(a), B=B)


# ----------------------------------------------------------------------------------
# Part 1: Table 1 sets (ZEDD, RELLIS-3D, FIORD), our runs, per-photo e_med
# ----------------------------------------------------------------------------------
SETS = [('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')]
ARMS_NEEDED = ['metricanything_pointmap/U', 'foundationgeo/U', 'unidepth_v2/U', 'unik3d/U', 'moge2/U',
               'ensemble/U', 'metricanything_pointmap/K', 'foundationgeo/K', 'unidepth_v2/K', 'unik3d/K',
               'moge2/K', 'ensemble/K']

T1 = {}
for setname, fname in SETS:
    rows = [json.loads(l) for l in gzip.open(os.path.join(G1, fname + '.jsonl.gz'), 'rt')]
    arms = sorted(set(r['arm'] for r in rows))
    by = {}
    for r in rows:
        by[(r['id'], r['arm'])] = r
    ids = sorted(set(r['id'] for r in rows))
    # keep photos that have every needed arm (all have, checked)
    ids = [i for i in ids if all((i, a) in by for a in ARMS_NEEDED)]
    scene = {i: by[(i, 'ensemble/U')]['scene'] for i in ids}
    places = sorted(set(scene.values()))
    pidx = np.array([places.index(scene[i]) for i in ids])
    e = {a: np.array([by[(i, a)]['e_med'] for i in ids]) for a in arms}
    al = {a: np.array([by[(i, a)]['al'] for i in ids]) for a in arms}
    T1[setname] = dict(ids=ids, places=places, pidx=pidx, e=e, al=al, arms=arms, scene=scene)


def place_means(setname, values):
    """photos equal within a place: per-place mean of values (n_places,)."""
    d = T1[setname]
    n_p = len(d['places'])
    s = np.bincount(d['pidx'], weights=values, minlength=n_p)
    c = np.bincount(d['pidx'], minlength=n_p)
    return s / c


def abs_e(setname, arm, shift=0.0):
    return np.abs(T1[setname]['e'][arm] + shift)


def model_place_vals(model):
    """model: tuple (arm, shift) -> dict set -> per-place mean |e|."""
    arm, shift = model
    return {s: place_means(s, abs_e(s, arm, shift)) for s in T1}


def t1_point(model, sets):
    pv = model_place_vals(model)
    return float(np.mean([pv[s].mean() for s in sets]))


def t1_compare(model, ref, sets, drive_rellis=False, sign='gain'):
    """Gain % of model over ref with sets equal (ratio of set-equal means), and
    10-seed stratified place bootstrap.  sign='worse' returns 100*(M/Mref - 1)."""
    pv_m = model_place_vals(model)
    pv_r = model_place_vals(ref)
    if drive_rellis:
        # collapse RELLIS-3D blocks to drives: drive value = mean of its blocks
        for pv in (pv_m, pv_r):
            pl = T1['RELLIS-3D']['places']
            drives = sorted(set(p.split('_')[0] for p in pl))
            v = pv['RELLIS-3D']
            pv['RELLIS-3D'] = np.array([np.mean([v[k] for k, p in enumerate(pl) if p.split('_')[0] == dname])
                                        for dname in drives])
    Mm = np.mean([pv_m[s].mean() for s in sets])
    Mr = np.mean([pv_r[s].mean() for s in sets])

    def stat(mm, mr):
        return 100 * (1 - mm / mr) if sign == 'gain' else 100 * (mm / mr - 1)

    point = float(stat(Mm, Mr))
    ends = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sm = np.zeros(B)
        sr = np.zeros(B)
        for s in sets:
            n = len(pv_m[s])
            w = draw_weights(rng, n, B)
            sm += w @ pv_m[s] / n
            sr += w @ pv_r[s] / n
        sm /= len(sets)
        sr /= len(sets)
        ends.append(pct(stat(sm, sr)))
    res = dict(point=point, M_model=float(Mm), M_ref=float(Mr), **seed_summary(ends))
    # exact enumeration if a single set with <= 10 units
    if len(sets) == 1 and len(pv_m[sets[0]]) <= 6:
        s = sets[0]
        W = all_draws(len(pv_m[s]))
        n = len(pv_m[s])
        v = stat(W @ pv_m[s] / n, W @ pv_r[s] / n)
        res['exact'] = {m: pct(v, m) for m in PCT_METHODS}
        res['exact_n_draws'] = int(len(W))
    return res


ALL3 = ['ZEDD', 'RELLIS-3D', 'FIORD']
MA_U = ('metricanything_pointmap/U', 0.0)
AVG_U = ('ensemble/U', 0.0)
MA_K = ('metricanything_pointmap/K', 0.0)
AVG_K = ('ensemble/K', 0.0)

# counts
cnt = {}
for s in ALL3:
    cnt[s] = dict(photos=len(T1[s]['ids']), places=len(T1[s]['places']))
cnt['RELLIS-3D']['drives'] = len(set(p.split('_')[0] for p in T1['RELLIS-3D']['places']))
cnt['RELLIS-3D']['drive_names'] = sorted(set(p.split('_')[0] for p in T1['RELLIS-3D']['places']))
cnt['RELLIS-3D']['blocks_per_drive'] = {d: sum(1 for p in T1['RELLIS-3D']['places'] if p.split('_')[0] == d)
                                        for d in cnt['RELLIS-3D']['drive_names']}
cnt['total_photos'] = sum(cnt[s]['photos'] for s in ALL3)
cnt['total_places'] = sum(cnt[s]['places'] for s in ALL3)
put('t1_counts', **cnt)

# per-set size errors and gains (Table 1)
for s in ALL3:
    put('t1_%s_MA' % s, value=t1_point(MA_U, [s]))
    put('t1_%s_AVG' % s, value=t1_point(AVG_U, [s]))
    put('t1_%s_gain' % s, **t1_compare(AVG_U, MA_U, [s]))
put('t1_all_MA', value=t1_point(MA_U, ALL3))
put('t1_all_AVG', value=t1_point(AVG_U, ALL3))
put('t1_all_gain', **t1_compare(AVG_U, MA_U, ALL3))
put('t1_mean_of_set_gains', value=float(np.mean([OUT['t1_%s_gain' % s]['point'] for s in ALL3])))

# side analyses
put('t1_noRELLIS_gain', **t1_compare(AVG_U, MA_U, ['ZEDD', 'FIORD']))
put('t1_noZEDD_gain', **t1_compare(AVG_U, MA_U, ['RELLIS-3D', 'FIORD']))
put('t1_noFIORD_gain', **t1_compare(AVG_U, MA_U, ['ZEDD', 'RELLIS-3D']))

# shape: aligned relative error ('al', scale-invariant), places equal
shape = {}
for s in ALL3:
    a_m = float(place_means(s, T1[s]['al']['ensemble/U']).mean())
    a_r = float(place_means(s, T1[s]['al']['metricanything_pointmap/U']).mean())
    shape[s] = dict(al_avg=a_m, al_MA=a_r, avg_lower=a_m < a_r)
    # photos-equal alternative
    shape[s]['photo_equal'] = dict(al_avg=float(T1[s]['al']['ensemble/U'].mean()),
                                   al_MA=float(T1[s]['al']['metricanything_pointmap/U'].mean()))
shape['count_lower'] = int(sum(shape[s]['avg_lower'] for s in ALL3))
shape['count_lower_photo_equal'] = int(sum(shape[s]['photo_equal']['al_avg'] < shape[s]['photo_equal']['al_MA']
                                           for s in ALL3))
put('t1_shape', **shape)

# controls
put('t1_all_gain_over_MAplus0265', **t1_compare(AVG_U, ('metricanything_pointmap/U', 0.0265), ALL3))
put('t1_all_gain_trueK', **t1_compare(AVG_K, MA_K, ALL3))
# five models we ran: point errors (U) and gain over each
five = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2']
put('t1_five_U_errors', **{m: t1_point((m + '/U', 0.0), ALL3) for m in five})
put('t1_five_K_errors', **{m: t1_point((m + '/K', 0.0), ALL3) for m in five})
put('t1_models_run', models=sorted(set(a.split('/')[0] for a in T1['ZEDD']['arms'])))
best = min(five, key=lambda m: OUT['t1_five_U_errors'][m])
put('t1_best_of_five_U', model=best)
put('t1_all_gain_over_best', **t1_compare(AVG_U, (best + '/U', 0.0), ALL3))
put('t1_all_gain_over_unik3d', **t1_compare(AVG_U, ('unik3d/U', 0.0), ALL3))
# true camera: average vs each member, 'worse' convention
for m in ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']:
    put('t1_K_worse_than_%s' % m, **t1_compare(AVG_K, (m + '/K', 0.0), ALL3, sign='worse'))
    put('t1_K_gain_over_%s' % m, **t1_compare(AVG_K, (m + '/K', 0.0), ALL3, sign='gain'))
# alternative convention for 'worse': gain of the member over the average
put('t1_K_uni_gain_over_avg', **t1_compare((('unidepth_v2/K'), 0.0), AVG_K, ALL3, sign='gain'))

# RELLIS-3D only, unknown camera, vs UniK3D-L and FoundationGeo-1.1 ('more error')
put('rellis_worse_than_unik3d', **t1_compare(AVG_U, ('unik3d/U', 0.0), ['RELLIS-3D'], sign='worse'))
put('rellis_worse_than_fgeo', **t1_compare(AVG_U, ('foundationgeo/U', 0.0), ['RELLIS-3D'], sign='worse'))
put('rellis_worse_than_fgeo_drives', **t1_compare(AVG_U, ('foundationgeo/U', 0.0), ['RELLIS-3D'],
                                                  drive_rellis=True, sign='worse'))
put('rellis_worse_than_unik3d_drives', **t1_compare(AVG_U, ('unik3d/U', 0.0), ['RELLIS-3D'],
                                                    drive_rellis=True, sign='worse'))
# alternative convention: gain of the member over the average
put('rellis_unik3d_gain_over_avg', **t1_compare(('unik3d/U', 0.0), AVG_U, ['RELLIS-3D']))
put('rellis_fgeo_gain_over_avg', **t1_compare(('foundationgeo/U', 0.0), AVG_U, ['RELLIS-3D']))
# Table 1 all-sets gain with RELLIS-3D drives redrawn
put('t1_all_gain_drives', **t1_compare(AVG_U, MA_U, ALL3, drive_rellis=True))

# sensitivity: rellis_nocomp in place of rellis (not primary)
rows = [json.loads(l) for l in gzip.open(os.path.join(G1, 'rellis_nocomp.jsonl.gz'), 'rt')]
bync = {(r['id'], r['arm']): r for r in rows}
d = T1['RELLIS-3D']
nc_ma = place_means('RELLIS-3D', np.abs(np.array([bync[(i, 'metricanything_pointmap/U')]['e_med'] for i in d['ids']])))
nc_av = place_means('RELLIS-3D', np.abs(np.array([bync[(i, 'ensemble/U')]['e_med'] for i in d['ids']])))
put('rellis_nocomp_point', MA=float(nc_ma.mean()), AVG=float(nc_av.mean()),
    gain=float(100 * (1 - nc_av.mean() / nc_ma.mean())))

# alternative for the average: mean of members' e per photo instead of e of the averaged map
mem = ['metricanything_pointmap/U', 'foundationgeo/U', 'unidepth_v2/U', 'unik3d/U']
alt = {}
for s in ALL3:
    em = np.mean([T1[s]['e'][a] for a in mem], axis=0)
    alt[s] = float(place_means(s, np.abs(em)).mean())
alt['all'] = float(np.mean([alt[s] for s in ALL3]))
alt['gain_all'] = float(100 * (1 - alt['all'] / OUT['t1_all_MA']['value']))
put('t1_avg_as_mean_of_member_e', **alt)

# ----------------------------------------------------------------------------------
# Part 2: seven benchmarks, published runs of [1] (5.1 first paragraph)
# ----------------------------------------------------------------------------------
z = np.load(NPZ)
E = z['E']
runs = list(z['runs'])
ds = z['ds']
pl = z['pl']
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
col = {r: i for i, r in enumerate(runs)}

LIST8 = ['moge2', 'moge3', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo', 'depth_pro',
         'depthpro2']
FIVE = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']
e_avg5 = E[:, [col[r] for r in FIVE]].mean(axis=1)

# model columns used: all no-K runs + avg5
MODELS = [r for r in runs if not r.endswith('_withK')] + ['avg5']
EM = np.column_stack([E[:, col[r]] if r != 'avg5' else e_avg5 for r in MODELS])
AE = np.abs(EM)
mi = {m: k for k, m in enumerate(MODELS)}

# places as stored (NYUv2, DDAD and iBims-1 per photo; KITTI drives, ETH3D scenes, DIODE scans, HAMMER scenes)
SB = {}
for s in SEVEN:
    m = ds == s
    places = sorted(set(pl[m]))
    pidx = np.array([places.index(p) for p in pl[m]])
    n_p = len(places)
    S = np.zeros((n_p, len(MODELS)))
    np.add.at(S, pidx, AE[m])
    N = np.bincount(pidx, minlength=n_p).astype(float)
    SB[s] = dict(S=S, N=N, n_photos=int(m.sum()), n_places=n_p)

# check of place counts against Table 4 (blocks of time for NYUv2 and DDAD)
pc = {}
for s in SEVEN:
    m = ds == s
    if s == 'NYUv2':
        pc[s] = len(set(int(x) // 8 for x in pl[m]))
    elif s == 'DDAD':
        pc[s] = len(set(int(x.split('/')[1]) // 80 for x in pl[m]))
    else:
        pc[s] = len(set(pl[m]))
put('seven_place_counts', stored={s: SB[s]['n_places'] for s in SEVEN}, table4_rule=pc,
    photos={s: SB[s]['n_photos'] for s in SEVEN}, total_photos=int(sum(SB[s]['n_photos'] for s in SEVEN)))


def set_vals_point(sets):
    """photos equal within set: (n_sets, n_models)."""
    return np.array([SB[s]['S'].sum(0) / SB[s]['N'].sum() for s in sets])


def loso_choice(V, sets, candidates):
    """V: (n_sets, n_models) set-level errors. For each held-out set choose the candidate with the lowest
    mean error over the other sets. Returns list of model names."""
    ch = []
    cidx = [mi[c] for c in candidates]
    for k in range(len(sets)):
        others = [j for j in range(len(sets)) if j != k]
        mean_o = V[others][:, cidx].mean(0)
        ch.append(candidates[int(np.argmin(mean_o))])
    return ch


def seven_point(sets):
    V = set_vals_point(sets)
    ch = loso_choice(V, sets, LIST8)
    Mch = float(np.mean([V[k, mi[ch[k]]] for k in range(len(sets))]))
    M = {m: float(V[:, mi[m]].mean()) for m in MODELS}
    return V, ch, Mch, M


def seven_boot(sets, refs, repeat_choice=False, fixed_choice=None):
    """Stratified place bootstrap (photos equal within set, sets equal).  Returns for each ref the
    percentile ends over seeds of gain of avg5 over ref.  ref 'chosen' uses LOSO choice."""
    ends = {r: [] for r in refs}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        Vb = np.zeros((B, len(sets), len(MODELS)))
        for k, s in enumerate(sets):
            w = draw_weights(rng, SB[s]['n_places'], B)
            Vb[:, k, :] = (w @ SB[s]['S']) / (w @ SB[s]['N'])[:, None]
        Mavg = Vb[:, :, mi['avg5']].mean(1)
        for r in refs:
            if r == 'chosen':
                if repeat_choice:
                    cidx = np.array([mi[c] for c in LIST8])
                    Mch = np.zeros(B)
                    for k in range(len(sets)):
                        others = [j for j in range(len(sets)) if j != k]
                        mo = Vb[:, others][:, :, cidx].mean(1)  # B x 8
                        pick = cidx[np.argmin(mo, axis=1)]
                        Mch += Vb[np.arange(B), k, pick]
                    Mch /= len(sets)
                else:
                    Mch = np.mean([Vb[:, k, mi[fixed_choice[k]]] for k in range(len(sets))], axis=0)
                Mref = Mch
            else:
                Mref = Vb[:, :, mi[r]].mean(1)
            ends[r].append(pct(100 * (1 - Mavg / Mref)))
    return {r: seed_summary(ends[r]) for r in refs}


V7, ch7, Mch7, M7 = seven_point(SEVEN)
put('seven_point', moge2=M7['moge2'], avg5=M7['avg5'], chosen=Mch7, choice=dict(zip(SEVEN, ch7)),
    n_MA_chosen=int(sum(c == 'metricanything_pointmap' for c in ch7)),
    MA=M7['metricanything_pointmap'], dp2h=M7['depthpro2_h'],
    gain_over_chosen=100 * (1 - M7['avg5'] / Mch7),
    gain_over_MA=100 * (1 - M7['avg5'] / M7['metricanything_pointmap']),
    gain_over_dp2h=100 * (1 - M7['avg5'] / M7['depthpro2_h']),
    gain_over_moge2=100 * (1 - M7['avg5'] / M7['moge2']),
    list8_means={m: M7[m] for m in LIST8},
    per_set={s: {m: float(V7[k, mi[m]]) for m in LIST8 + ['avg5', 'depthpro2_h']} for k, s in enumerate(SEVEN)})
put('seven_boot_fixed', **seven_boot(SEVEN, ['chosen', 'metricanything_pointmap', 'depthpro2_h'],
                                     fixed_choice=ch7))
put('seven_boot_repeat', **seven_boot(SEVEN, ['chosen'], repeat_choice=True))
SIX = [s for s in SEVEN if s != 'DIODE']
V6, ch6, Mch6, M6 = seven_point(SIX)
put('six_point', gain_over_dp2h=100 * (1 - M6['avg5'] / M6['depthpro2_h']), avg5=M6['avg5'],
    dp2h=M6['depthpro2_h'])
put('six_boot', **seven_boot(SIX, ['depthpro2_h']))

# alternative list of eight with MoGe-3 = moge3_vitg and Depth Pro 2 = depthpro2 (L)
LIST8_ALT = ['moge2', 'moge3_vitg', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo',
             'depth_pro', 'depthpro2']
cha = loso_choice(V7, SEVEN, LIST8_ALT)
put('seven_choice_alt_moge3vitg', choice=dict(zip(SEVEN, cha)),
    chosen=float(np.mean([V7[k, mi[cha[k]]] for k in range(7)])))
# alternative: average of five weighting with places equal (stored places) - for info only
# ----------------------------------------------------------------------------------
# Part 3: constant for MetricAnything fitted on seven benchmarks
# ----------------------------------------------------------------------------------
eMA = E[:, col['metricanything_pointmap']]


def weights(rule):
    w = np.zeros(len(eMA))
    for s in SEVEN:
        m = np.where(ds == s)[0]
        if rule == 'photos_in_set':
            w[m] = 1.0 / len(m)
        else:  # places equal (Table 4 places)
            if s == 'NYUv2':
                key = np.array([int(x) // 8 for x in pl[m]])
            elif s == 'DDAD':
                key = np.array([int(x.split('/')[1]) // 80 for x in pl[m]])
            else:
                key = pl[m]
            u, inv, c = np.unique(key, return_inverse=True, return_counts=True)
            w[m] = 1.0 / (len(u) * c[inv])
    return w / 7.0


def wmedian(x, w):
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws) / ws.sum()
    i = int(np.searchsorted(cw, 0.5))
    if abs(cw[i] - 0.5) < 1e-12 and i + 1 < len(xs):
        return float((xs[i] + xs[i + 1]) / 2)
    return float(xs[i])


def argmin_abs(rule):
    w = weights(rule)
    k = wmedian(-eMA, w)
    # verify by grid
    grid = np.linspace(k - 0.01, k + 0.01, 2001)
    obj = np.array([np.sum(w * np.abs(eMA + g)) for g in grid])
    return k, float(grid[np.argmin(obj)]), float(np.sum(w * np.abs(eMA + k)))


const = {}
for rule in ['places', 'photos_in_set']:
    k, kg, obj = argmin_abs(rule)
    w = weights(rule)
    const[rule] = dict(argmin_mean_abs=k, argmin_grid=kg, min_value=obj,
                       minus_weighted_mean=float(-np.sum(w * eMA) / w.sum()),
                       minus_weighted_median=wmedian(-eMA, w))
const['minus_pooled_median'] = float(-np.median(eMA))
const['minus_pooled_mean'] = float(-np.mean(eMA))
put('MA_constant', **const)
kp = const['places']['argmin_mean_abs']
put('t1_all_gain_over_MAplus_kfit', k=kp, **t1_compare(AVG_U, ('metricanything_pointmap/U', kp), ALL3))

# ----------------------------------------------------------------------------------
# Part 4: TUM-Ref (our runs; uncut = ilab results/tumref, cut = results/tumref_eval and dry/tumref/arms)
# ----------------------------------------------------------------------------------
RAW = os.path.join(HERE, 'ilab_raw')
MEM4 = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']


def load_runs(folder):
    out = {}
    for m in MEM4 + ['moge2']:
        rr = [json.loads(l) for l in open(os.path.join(RAW, folder, m + '.jsonl'))]
        out[m] = {r['id']: r for r in rr if r['reg'] == 'U'}
    return out


tum = {}
for tag, folder in [('uncut', 'tumref'), ('cut', 'tumref_eval')]:
    R = load_runs(folder)
    ids = sorted(set.intersection(*[set(R[m]) for m in MEM4]))
    eM = {m: np.array([R[m][i]['e_med'] for i in ids]) for m in MEM4}
    eavg = np.mean([eM[m] for m in MEM4], axis=0)
    tum[tag] = dict(n_photos=len(ids), n_scenes=len(set(R[MEM4[0]][i]['scene'] for i in ids)),
                    MA=float(np.abs(eM['metricanything_pointmap']).mean()),
                    avg_mean_of_e=float(np.abs(eavg).mean()),
                    gain_mean_of_e=float(100 * (1 - np.abs(eavg).mean() / np.abs(eM['metricanything_pointmap']).mean())))
arms = [json.loads(l) for l in open(os.path.join(RAW, 'dry_tumref', 'arms.jsonl'))]
ab = {(r['id'], r['arm']): r for r in arms}
ids = sorted(set(r['id'] for r in arms))
ema = np.array([ab[(i, 'metricanything_pointmap/U')]['e_med'] for i in ids])
eens = np.array([ab[(i, 'ensemble/U')]['e_med'] for i in ids])
tum['cut_arms'] = dict(n_photos=len(ids), MA=float(np.abs(ema).mean()), AVG=float(np.abs(eens).mean()),
                       gain=float(100 * (1 - np.abs(eens).mean() / np.abs(ema).mean())))
# middle-photo shift between uncut and cut per model (description)
Ru, Rc = load_runs('tumref'), load_runs('tumref_eval')
shift = {}
for m in MEM4 + ['moge2']:
    common = sorted(set(Ru[m]) & set(Rc[m]))
    dlt = np.abs(np.array([Ru[m][i]['e_med'] - Rc[m][i]['e_med'] for i in common]))
    shift[m] = float(np.median(dlt))
tum['median_abs_shift_uncut_vs_cut'] = shift
put('tumref', **tum)

with open(os.path.join(HERE, 'raw_results.json'), 'w') as f:
    json.dump(OUT, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('done', len(OUT))
