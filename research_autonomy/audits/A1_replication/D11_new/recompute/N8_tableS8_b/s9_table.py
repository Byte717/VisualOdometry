"""Table S9 rows (lines 743-751): gains, c, c_place, average against the better line, under place units."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import common as C

SEEDS = list(range(101, 111))
B = 1000


def get_set(feed, cam, s, models):
    if feed == 'cut':
        suf = '' if cam == 'U' else '_withK'
        f, e = C.npz_set(s, [m + suf for m in models])
    else:
        f, e = C.whole_set(s, cam, models)
    return f, e


def unit_for(s, unitset):
    # unitset: dict set->unit name; default paper
    return unitset.get(s, 'paper')


def gain_rows(feed, cam, sets, model_a, model_b, add_b=0.0, unitset=None):
    """gain of a over b (+ constant on b): 100(1 - M_a / M_b). Returns point, seeds lo/hi."""
    unitset = unitset or {}
    P = []
    for s in sets:
        f, e = get_set(feed, cam, s, [model_a, model_b])
        absv = np.abs(np.column_stack([e[:, 0], e[:, 1] + add_b]))
        inv, S = C.dense(C.unit_labels(s, f, unit_for(s, unitset)))
        P.append(C.place_means(absv, inv, S))
    pt = np.mean([p.mean(0) for p in P], axis=0)
    point = 100 * (1 - pt[0] / pt[1])
    los, his = [], []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        M = 0
        for p in P:
            W = C.draws(rng, p.shape[0], B)
            M = M + W @ p / p.shape[0]
        g = 100 * (1 - M[:, 0] / M[:, 1])
        lo, hi = C.pct(g)
        los.append(lo); his.append(hi)
    return point, los, his, [p.shape[0] for p in P]


def line_stats(a, b, w):
    """weighted (w sums to 1) c, c_place, avg-vs-better (%). a, b: (S,), w: (B,S)."""
    mab = w @ (a * b); maa = w @ (a * a); mbb = w @ (b * b)
    c = 2 * mab / (maa + mbb)
    ma = w @ a; mb = w @ b
    ca = mab - ma * mb; va = maa - ma ** 2; vb = mbb - mb ** 2
    cp = 2 * ca / (va + vb)
    avg = (a + b) / 2
    ravg = np.sqrt(w @ (avg * avg))
    better = np.minimum(np.sqrt(maa), np.sqrt(mbb))
    g = 100 * (1 - ravg / better)
    return c, cp, g


def line_rows(feed, cam, s, moge_models, uni_models, unit, stat, exact=False):
    models = list(moge_models) + list(uni_models)
    f, e = get_set(feed, cam, s, models)
    la = e[:, :len(moge_models)].mean(1); lb = e[:, len(moge_models):].mean(1)
    inv, S = C.dense(C.unit_labels(s, f, unit))
    pm = C.place_means(np.column_stack([la, lb]), inv, S)
    a, b = pm[:, 0], pm[:, 1]
    k = {'c': 0, 'cp': 1, 'g': 2}[stat]
    point = float(line_stats(a, b, np.full((1, S), 1.0 / S))[k][0])
    los, his = [], []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        W = C.draws(rng, S, B) / S
        v = line_stats(a, b, W)[k]
        lo, hi = C.pct(v)
        los.append(lo); his.append(hi)
    out = dict(point=point, los=los, his=his, S=S)
    if exact:
        Wm, mult = C.exact_multisets(S)
        v = line_stats(a, b, Wm / S)[k]
        out['exact'] = C.exact_pcts(v, mult)
    return out


def gain_single_exact(feed, cam, s, model_a, model_b, add_b, unit):
    f, e = get_set(feed, cam, s, [model_a, model_b])
    absv = np.abs(np.column_stack([e[:, 0], e[:, 1] + add_b]))
    inv, S = C.dense(C.unit_labels(s, f, unit))
    p = C.place_means(absv, inv, S)
    Wm, mult = C.exact_multisets(S)
    M = Wm @ p / S
    g = 100 * (1 - M[:, 0] / M[:, 1])
    return C.exact_pcts(g, mult)


def pack(point, los, his, S=None, scale=1.0, nd=None):
    lo, hi, losd, hisd = C.summarize_seeds(los, his)
    return dict(point=None if point is None else float(point) * scale, lo=lo * scale, hi=hi * scale,
                lo_sd=losd * scale, hi_sd=hisd * scale, n_seeds=len(los), B=B, S=S)


def main(argc, *argv):
    R = {}
    SIX_NO_DIODE = [s for s in C.SEVEN if s != 'DIODE']
    SIX_NO_KITTI = [s for s in C.SEVEN if s != 'KITTI']
    real = {'NYUv2': 'rooms', 'DDAD': 'scenes'}
    drive = {'NYUv2': 'rooms', 'DDAD': 'drives'}
    x4 = {'NYUv2': 'x4', 'DDAD': 'x4'}
    x4lit = {'NYUv2': 'x4', 'DDAD': 'x4lit'}
    # M743: UniK3D-L over MoGe-2, whole, U, seven
    for key, us in [('M743.2', {}), ('M743.3', real), ('M743.3_drives', drive), ('M743.4', x4), ('M743.4_lit', x4lit)]:
        pt, lo, hi, S = gain_rows('whole', 'U', C.SEVEN, 'unik3d', 'moge2', 0.0, us)
        R[key] = pack(pt, lo, hi, S)
    # M744: MetricAnything over MoGe-2 + .0407, whole, U, without KITTI
    for key, us in [('M744.2', {}), ('M744.3', real), ('M744.3_drives', drive)]:
        pt, lo, hi, S = gain_rows('whole', 'U', SIX_NO_KITTI, 'metricanything_pointmap', 'moge2', C.CONST, us)
        R[key] = pack(pt, lo, hi, S)
    # M745.2: Depth Pro 2 L over MoGe-2, cut, U, without DIODE, drives
    for key, us in [('M745.2', drive), ('M745.2_blocksNYU', {'DDAD': 'drives'})]:
        pt, lo, hi, S = gain_rows('cut', 'U', SIX_NO_DIODE, 'depthpro2', 'moge2', 0.0, us)
        R[key] = pack(pt, lo, hi, S)
    for key, us in [('M745.3', x4), ('M745.3_lit', x4lit)]:
        pt, lo, hi, S = gain_rows('cut', 'U', SIX_NO_DIODE, 'unik3d', 'moge2', 0.0, us)
        R[key] = pack(pt, lo, hi, S)
    # M746/M747: constant over MoGe-2 on NYUv2 alone, whole photos, K / U
    for cam, k1, k2 in [('K', 'M746.1', 'M746.2'), ('U', 'M747.1', 'M747.2')]:
        pt, lo, hi, S = gain_rows('whole', cam, ['NYUv2'], 'moge2', 'moge2', 0.0, {})
        # gain of (moge2 + c) over moge2: a = moge2+c, b = moge2
        f, e = get_set('whole', cam, 'NYUv2', ['moge2'])
        for key, unit in [(k1, 'paper'), (k2, 'largest')]:
            inv, S = C.dense(C.unit_labels('NYUv2', f, unit))
            p = C.place_means(np.abs(np.column_stack([e[:, 0] + C.CONST, e[:, 0]])), inv, S)
            point = 100 * (1 - p[:, 0].mean() / p[:, 1].mean())
            los, his = [], []
            for sd in SEEDS:
                rng = np.random.default_rng(sd)
                W = C.draws(rng, S, B)
                M = W @ p / S
                g = 100 * (1 - M[:, 0] / M[:, 1])
                l, h = C.pct(g); los.append(l); his.append(h)
            R[key] = pack(point, los, his, S)
            if unit == 'largest':
                R[key]['exact'] = gain_single_exact('whole', cam, 'NYUv2', 'moge2', 'moge2', 0.0, unit) if False else None
                Wm, mult = C.exact_multisets(S)
                M = Wm @ p / S
                R[key]['exact'] = C.exact_pcts(100 * (1 - M[:, 0] / M[:, 1]), mult)
    MOGE = ['moge2', 'metricanything_pointmap']; UNI = ['unidepth_v2', 'unik3d']
    # M748: c_place DDAD whole U
    for key, unit in [('M748.1', 'paper'), ('M748.2', 'x4'), ('M748.2_lit', 'x4lit')]:
        o = line_rows('whole', 'U', 'DDAD', MOGE, UNI, unit, 'cp')
        R[key] = pack(o['point'], o['los'], o['his'], o['S'])
    # M749: c_place DDAD cut U without UniDepthV2-L
    for key, unit in [('M749.1', 'paper'), ('M749.2', 'x4'), ('M749.2_lit', 'x4lit')]:
        o = line_rows('cut', 'U', 'DDAD', MOGE, ['unik3d'], unit, 'cp')
        R[key] = pack(o['point'], o['los'], o['his'], o['S'])
    # M750: avg vs better line, cut U, NYUv2 / DDAD
    for key, s, unit in [('M750.1', 'NYUv2', 'paper'), ('M750.2', 'DDAD', 'paper'), ('M750.3', 'NYUv2', 'x4'),
                         ('M750.4', 'DDAD', 'x4'), ('M750.4_lit', 'DDAD', 'x4lit')]:
        o = line_rows('cut', 'U', s, MOGE, UNI, unit, 'g')
        R[key] = pack(o['point'], o['los'], o['his'], o['S'])
    # M751: c NYUv2 true camera cut
    for key, unit in [('M751.1', 'paper'), ('M751.3', 'rooms'), ('M751.5', 'largest')]:
        o = line_rows('cut', 'K', 'NYUv2', MOGE, UNI, unit, 'c', exact=(unit == 'largest'))
        R[key] = pack(o['point'], o['los'], o['his'], o['S'])
        if 'exact' in o:
            R[key]['exact'] = o['exact']
    out = __file__.rsplit('/', 1)[0] + '/s9_table_out.json'
    json.dump(R, open(out, 'w'), indent=1)
    for k, v in R.items():
        ex = ''
        if v.get('exact'):
            ex = ' exact linear %.3f %.3f' % v['exact']['linear']
        print(k, 'S', v['S'], 'pt %s' % (None if v['point'] is None else round(v['point'], 3)),
              '[%.3f, %.3f] sd %.3f %.3f' % (v['lo'], v['hi'], v['lo_sd'], v['hi_sd']), ex)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
