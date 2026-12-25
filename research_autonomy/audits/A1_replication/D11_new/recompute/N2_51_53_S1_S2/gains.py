"""Gains in mean |e| (photos equal in place, places in set, sets equal), stratified place bootstrap."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import *
from lib import *
HERE = os.path.dirname(os.path.abspath(__file__))

def set_place_abs(setname, model_errs, units):
    """model_errs: dict name-> per-photo signed e; returns dict name->per-place mean |e|"""
    u, pm = place_means({k: np.abs(v) for k, v in model_errs.items()}, units)
    return pm, len(u)

def multi_set_gain(per_set, num, den, seeds=SEEDS):
    """per_set: list of dicts name->per-place mean|e| arrays. gain = 100(1 - M_num/M_den)."""
    def M(Ws, name):
        return np.mean([W @ ps[name] for W, ps in zip(Ws, per_set)], axis=0)
    Wp = [point_w(len(ps[num])) for ps in per_set]
    g0 = float(100 * (1 - M(Wp, num) / M(Wp, den))[0])
    los, his = [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        Ws = [boot_weights(len(ps[num]), rng) for ps in per_set]
        g = 100 * (1 - M(Ws, num) / M(Ws, den))
        los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
    r = seeds_summary(los, his); r['point'] = g0
    r['M_num'] = float(M(Wp, num)[0]); r['M_den'] = float(M(Wp, den)[0])
    return r

FOUR = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']

def m175(feed):
    per_set = []
    for s in SETS7:
        fn, _, pl = published(s, 'moge2')
        errs = {}
        for m in FOUR:
            if feed == 'cut' or s == 'DIODE':
                f2, e, _ = published(s, m); assert (f2 == fn).all()
            else:
                w = x22_whole(s, m, 'U'); e = np.array([w[f][0] for f in fn])
            errs[m] = e
        avg = np.mean([errs[m] for m in FOUR], axis=0)
        units = [table4_place(s, f, p) for f, p in zip(fn, pl)]
        pm, n = set_place_abs(s, {'avg4': avg, 'MA': errs['metricanything_pointmap']}, units)
        per_set.append(pm)
    return multi_set_gain(per_set, 'avg4', 'MA')

def m175_8():
    d = {}
    for m in FOUR:
        rows = [json.loads(l) for l in open(HERE + '/ilab_raw/tumref_whole/%s.jsonl' % m)]
        d[m] = {r['id']: r['e_med'] for r in rows if r['reg'] == 'U'}
        scenes = sorted(set(r['scene'] for r in rows))
    ids = sorted(d[FOUR[0]])
    assert all(sorted(d[m]) == ids for m in FOUR)
    E = np.array([[d[m][i] for i in ids] for m in FOUR])
    avg = E.mean(0)
    g = 100 * (1 - np.abs(avg).mean() / np.abs(E[0]).mean())
    return {'point': float(g), 'n_photos': len(ids), 'scenes': scenes,
            'M_avg': float(np.abs(avg).mean()), 'M_MA': float(np.abs(E[0]).mean())}

def m179(rellis_file='rellis'):
    ens = gate1_arm('RELLIS-3D', 'ensemble/U', rellis_file)
    uk = gate1_arm('RELLIS-3D', 'unik3d/U', rellis_file)
    fg = gate1_arm('RELLIS-3D', 'foundationgeo/U', rellis_file)
    ids = sorted(ens)
    blocks = [ens[i][1] for i in ids]
    u, pm = place_means({'ens': np.abs([ens[i][0] for i in ids]), 'uk': np.abs([uk[i][0] for i in ids]),
                         'fg': np.abs([fg[i][0] for i in ids])}, blocks)
    drive = np.array([b.split('_')[0] for b in u])
    du = sorted(set(drive))
    # drive-level aggregation: per drive, sum over its blocks and count of blocks
    S = {k: np.array([pm[k][drive == d].sum() for d in du]) for k in pm}
    C = np.array([(drive == d).sum() for d in du], float)
    def excess(Wcnt, k):  # Wcnt: (b, ndrives) multiplicities
        return 100 * ((Wcnt @ S[k]) / (Wcnt @ S['uk' if k == 'ens' else 'uk']) - 1)
    def ex(Wc, num, den):
        return 100 * ((Wc @ S[num]) / (Wc @ S[den]) - 1)
    nd = len(du)
    pt = {'ens_vs_uk': float(ex(np.ones((1, nd)), 'ens', 'uk')[0]), 'ens_vs_fg': float(ex(np.ones((1, nd)), 'ens', 'fg')[0])}
    # block-level bootstrap (20 blocks) for reference
    res = {'n_drives': nd, 'drives': du, 'blocks_per_drive': C.tolist(), 'point': pt}
    for num, den, key in [('ens', 'uk', 'ens_vs_uk'), ('ens', 'fg', 'ens_vs_fg')]:
        los, his = [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Wc = boot_weights(nd, rng) * nd
            g = ex(Wc, num, den)
            los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
        r = seeds_summary(los, his)
        W, cnts = exact_weights(nd)
        lo, hi = exact_interval(ex(W * nd, num, den), cnts)
        r['exact_lo_alts'] = lo; r['exact_hi_alts'] = hi
        # block-level redraw (20 blocks) for reference
        los, his = [], []
        nb = len(u)
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Wb = boot_weights(nb, rng)
            g = 100 * ((Wb @ pm[num]) / (Wb @ pm[den]) - 1)
            los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
        r['blocks_redrawn'] = seeds_summary(los, his)
        res[key] = r
    return res

LINES3 = {'MoGe': ['moge2', 'moge3', 'metricanything_pointmap'], 'Uni': ['unidepth_v2', 'unik3d'],
          'FoundationGeo': ['foundationgeo'], 'DepthPro': ['depth_pro', 'depthpro2']}

def m227(ref='depthpro2_h', equal_models=False):
    per_set = []
    for s in SETS7:
        fn, _, pl = published(s, 'moge2')
        le = []
        allm = []
        for L, mem in LINES3.items():
            es = [published(s, m)[1] for m in mem]
            le.append(np.mean(es, axis=0)); allm += es
        avg = np.mean(allm, axis=0) if equal_models else np.mean(le, axis=0)
        pm, n = set_place_abs(s, {'avg': avg, 'ref': published(s, ref)[1]}, list(pl))  # store labels = Table 3 counting
        per_set.append(pm)
    return multi_set_gain(per_set, 'avg', 'ref')

LIST8 = ['moge2', 'moge3', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo', 'depth_pro', 'depthpro2']

def m158(weighting='photos'):
    mae = {}
    for s in SETS7:
        fn, _, pl = published(s, 'moge2')
        units = [table4_place(s, f, p) for f, p in zip(fn, pl)]
        for m in LIST8:
            e = np.abs(published(s, m)[1])
            if weighting == 'photos':
                mae[(s, m)] = e.mean()
            else:
                u, pm = place_means({'x': e}, units); mae[(s, m)] = pm['x'].mean()
    choice = {}
    for s in SETS7:
        others = [t for t in SETS7 if t != s]
        sc = {m: np.mean([mae[(t, m)] for t in others]) for m in LIST8}
        choice[s] = min(sc, key=sc.get)
    return {'choice': choice, 'n_MetricAnything': sum(v == 'metricanything_pointmap' for v in choice.values())}

def table1_M(arm, setname, rellis_file='rellis'):
    d = gate1_arm(setname, arm, rellis_file)
    ids = sorted(d)
    u, pm = place_means({'x': np.abs([d[i][0] for i in ids])}, [d[i][1] for i in ids])
    return pm['x'].mean(), len(ids), len(u)

def m485w4(rellis_file='rellis'):
    out = {}
    for s in SETS3:
        mu, n, npl = table1_M('ensemble/U', s, rellis_file); mk, _, _ = table1_M('ensemble/K', s, rellis_file)
        out[s] = {'M_U': mu, 'M_K': mk, 'delta': mk - mu, 'photos': n, 'places': npl}
    MU = np.mean([out[s]['M_U'] for s in SETS3]); MK = np.mean([out[s]['M_K'] for s in SETS3])
    tot = sum(out[s]['delta'] for s in SETS3)
    return {'per_set': out, 'worsening_pct': 100 * (MK / MU - 1), 'share_RELLIS': out['RELLIS-3D']['delta'] / tot,
            'share_RELLIS_of_positive': out['RELLIS-3D']['delta'] / sum(max(out[s]['delta'], 0) for s in SETS3)}

def m177():
    arms = sorted(set(r['arm'] for s in SETS3 for r in gate1(s)))
    singles = [a for a in arms if a.endswith('/U') and a.split('/')[0] in ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')]
    Ms = {a: float(np.mean([table1_M(a, s)[0] for s in SETS3])) for a in singles}
    return {'arms_all': arms, 'single_model_arms_U': singles, 'n_single': len(singles), 'M_sets_equal': Ms}

def main(argc, *argv):
    R = {}
    R['M175.5'] = m175('cut'); print('M175.5', R['M175.5'], flush=True)
    R['M175.6'] = m175('whole'); print('M175.6', R['M175.6'], flush=True)
    R['M175.8'] = m175_8(); print('M175.8', R['M175.8'], flush=True)
    R['M179.5'] = m179(); print('M179.5', json.dumps(R['M179.5'])[:900], flush=True)
    R['M179.5_nocomp'] = m179('rellis_nocomp')
    R['M227.3'] = m227(); print('M227.3', R['M227.3'], flush=True)
    R['M227.3_alt_depthpro2L'] = m227('depthpro2')
    R['M227.3_alt_equal_models'] = m227(equal_models=True)
    R['M158.w3'] = m158('photos'); R['M158.w3_alt_places'] = m158('places'); print('M158', R['M158.w3'], R['M158.w3_alt_places'])
    R['M485.w4'] = m485w4(); R['M485.w4_nocomp'] = m485w4('rellis_nocomp'); print('M485.w4', R['M485.w4'])
    R['M177'] = m177(); print('M177', R['M177'])
    json.dump(R, open(HERE + '/gains_out.json', 'w'), indent=1, default=float)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
