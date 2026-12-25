"""Trained size network (results/r4_C1): constant on stop sites, conditions 1-3, readings without one set,
hindsight constant. Writes out_net.json"""
import sys, json, collections
sys.path.insert(0, '.')
from lib import *

R4 = ROOT + '/results/r4_C1/runs/'
SEEDS = ['b0', 'b1', 'b2']
out = {}

# ---------- stop and gate sites
G = {sd: [json.loads(l) for l in open(R4 + sd + '/gate.jsonl')] for sd in SEEDS}
key = lambda r: (r['id'], r['v'])
base = G['b0']
for sd in SEEDS[1:]:
    assert [key(r) for r in G[sd]] == [key(r) for r in base]
    assert all(abs(a['e_old'] - c['e_old']) < 1e-12 for a, c in zip(G[sd], base))
ms_scenes = {p: set(r['scene'] for r in base if r['part'] == p and r['role'] == 'stop') for p in ('MetricScenes-photo', 'MetricScenes-video')}
out['MetricScenes_stop_photo_video_same_scenes'] = ms_scenes['MetricScenes-photo'] == ms_scenes['MetricScenes-video']
out['families_all'] = sorted(set(r['family'] for r in base))
out['n_families'] = len(out['families_all'])
out['stop_places'] = len(set((r['family'], r['scene']) for r in base if r['role'] == 'stop'))
out['stop_places_by_part'] = len(set((r['part'], r['scene']) for r in base if r['role'] == 'stop'))
out['gate_places_by_family'] = {f: len(set(r['scene'] for r in base if r['role'] == 'gate' and r['family'] == f)) for f in out['families_all']}
out['config_dirs'] = json.load(open(R4 + 'b0/config.json'))['dirs'].split(',')


def bench_from(rows, setkey, placekey):
    b = Bench()
    sets = sorted(set(setkey(r) for r in rows))
    for s in sets:
        rs = [i for i, r in enumerate(rows) if setkey(r) == s]
        b.add_set(s, [str(i) for i in rs], [placekey(rows[i]) for i in rs])
        b.add('moge2', s, [rows[i]['e_old'] for i in rs])
        for sd in SEEDS:
            b.add('net_' + sd, s, [G[sd][i]['e_new'] for i in rs])
    return b, sets


stop = [r for r in base if r['role'] == 'stop']
idx_stop = [i for i, r in enumerate(base) if r['role'] == 'stop']


def fit_stop(setkey, placekey, drop=()):
    rows = [base[i] for i in idx_stop]
    keep = [i for i, r in zip(idx_stop, rows) if setkey(r) not in drop]
    rows = [base[i] for i in keep]
    b = Bench()
    sets = sorted(set(setkey(r) for r in rows))
    for s in sets:
        rs = [r for r in rows if setkey(r) == s]
        b.add_set(s, [str(k) for k in range(len(rs))], [placekey(r) for r in rs])
        b.add('moge2', s, [r['e_old'] for r in rs])
    O = ones(b, sets)
    return float(fit_const(b, 'moge2', sets, O, sets)[0])


fam = lambda r: r['family']
part = lambda r: r['part']
scene = lambda r: r['scene']
photo = lambda r: r['scene'] + '|' + r['id'] + '|' + str(r['v'])
out['c_stop_families_equal'] = fit_stop(fam, scene)
out['c_stop_parts_equal'] = fit_stop(part, scene)
out['c_stop_families_noCARLA'] = fit_stop(fam, scene, drop=('CARLA',))
# all stop views pooled equally
b1 = Bench(); b1.add_set('all', [str(k) for k in range(len(stop))], [str(k) for k in range(len(stop))]); b1.add('moge2', 'all', [r['e_old'] for r in stop])
out['c_stop_pooled_views'] = float(fit_const(b1, 'moge2', ['all'], ones(b1, ['all']), ['all'])[0])

# ---------- condition 1: gate sites, six families (CARLA not counted)
gate = [(i, r) for i, r in enumerate(base) if r['role'] == 'gate']
cond1 = {}
for f in out['families_all']:
    rs = [(i, r) for i, r in gate if r['family'] == f]
    places = sorted(set(r['scene'] for _, r in rs))
    pidx = {p: k for k, p in enumerate(places)}
    def site_mean(vals):
        acc = collections.defaultdict(list)
        for (i, r), v in zip(rs, vals):
            acc[r['scene']].append(v)
        return np.mean([np.mean(acc[p]) for p in places])
    m_old = site_mean([abs(r['e_old']) for _, r in rs])
    m_new = np.mean([site_mean([abs(G[sd][i]['e_new']) for i, _ in rs]) for sd in SEEDS])
    v_old = np.mean([abs(r['e_old']) for _, r in rs])
    v_new = np.mean([np.mean([abs(G[sd][i]['e_new']) for i, _ in rs]) for sd in SEEDS])
    cond1[f] = dict(sites_equal=(float(m_old), float(m_new), bool(m_new < m_old)), views_pooled=(float(v_old), float(v_new), bool(v_new < v_old)))
out['cond1'] = cond1
six = [f for f in out['families_all'] if f != 'CARLA']
out['cond1_better_of_6_sites_equal'] = sum(cond1[f]['sites_equal'][2] for f in six)
out['cond1_better_of_6_views_pooled'] = sum(cond1[f]['views_pooled'][2] for f in six)

# ---------- benchmarks (panel = deciding input)
def load_panel(folder='panel', diode='scans'):
    b = Bench()
    for s in SEVEN + ['ZEDD', 'RELLIS-3D', 'FIORD']:
        P = {sd: [json.loads(l) for l in open(R4 + sd + '/' + folder + '/' + s + '.jsonl')] for sd in SEEDS}
        ids = [r['id'] for r in P['b0']]
        for sd in SEEDS[1:]:
            assert [r['id'] for r in P[sd]] == ids
        if s in SEVEN:
            places = [place_of(s, i, diode) for i in ids]
        else:
            places = [r['scene'] for r in P['b0']]
        b.add_set(s, ids, places)
        b.add('moge2', s, [r['e_old'] for r in P['b0']])
        for sd in SEEDS:
            b.add('net_' + sd, s, [r['e_new'] for r in P[sd]])
    return b

bp = load_panel()
out['panel_places'] = {s: bp.sets[s].P for s in bp.sets}
out['RELLIS_drives'] = len(set(l.split('_')[0] for l in bp.sets['RELLIS-3D'].labels))
out['FIORD_places'] = bp.sets['FIORD'].P


def M_net(b, sets, W, c=0.0):
    return np.mean([M_fixed(b, 'net_' + sd, sets, W, c) for sd in SEEDS], axis=0)


def g_net(b, sets, W, c):
    return gain(M_net(b, sets, W), M_fixed(b, 'moge2', sets, W, c))


C1, C2, C3 = 0.04074, 0.0469, 0.0407
out['moge2_own_M_places'] = float(M_fixed(bp, 'moge2', SEVEN, ones(bp, SEVEN))[0])


def row(sets, c, fn=None):
    fn = fn or (lambda Wd: g_net(bp, sets, Wd, c))
    pt = float(fn(ones(bp, sets))[0])
    lo, hi, slo, shi = seeds_interval(lambda sd, B: fn(draws(bp, sets, B, sd)))
    return dict(point=pt, lo=lo, hi=hi, lo_sd=slo, hi_sd=shi)

noH = [s for s in SEVEN if s != 'HAMMER']
noK = [s for s in SEVEN if s != 'KITTI']
R = {}
R['cond2'] = row(SEVEN, 0.0)
R['cond3_c04074'] = row(SEVEN, C1)
R['cond3_c0469'] = row(SEVEN, C2)
R['M277.3_c04074'] = row(noH, C1)
R['M277.3_alt_c0407'] = row(noH, C3)
R['M546.8_c0469'] = row(noH, C2)
R['M546.9_c04074'] = row(noK, C1)
R['M546.9_alt_c0407'] = row(noK, C3)
R['net_noKITTI_over_moge2'] = row(noK, 0.0)
R['const_over_moge2_c0407'] = row(SEVEN, 0.0, fn=lambda Wd: gain(M_fixed(bp, 'moge2', SEVEN, Wd, C3), M_fixed(bp, 'moge2', SEVEN, Wd)))


# hindsight constant: fitted on the seven benchmarks themselves (our MoGe-2), refitted in every draw
def hind_refit(Wd):
    c = fit_const(bp, 'moge2', SEVEN, Wd, SEVEN)
    Mc = np.mean([M_set_varc(bp, 'moge2', s, Wd, c) for s in SEVEN], axis=0)
    return gain(Mc, M_fixed(bp, 'moge2', SEVEN, Wd))

c_h = float(fit_const(bp, 'moge2', SEVEN, ones(bp, SEVEN), SEVEN)[0])
out['c_hindsight'] = c_h
R['M522.2_refit'] = row(SEVEN, 0.0, fn=hind_refit)
R['hindsight_fixed'] = row(SEVEN, 0.0, fn=lambda Wd: gain(M_fixed(bp, 'moge2', SEVEN, Wd, c_h), M_fixed(bp, 'moge2', SEVEN, Wd)))
out['rows'] = R
# condition verdicts with B=10000, seed 0
W = draws(bp, SEVEN, 10000, 0)
out['cond2_10k'] = pct(g_net(bp, SEVEN, W, 0.0))
out['cond3_10k'] = {str(c): pct(g_net(bp, SEVEN, W, c)) for c in (C1, C2, C3)}
c2ok = R['cond2']['point'] >= 8 and out['cond2_10k'][0] > 0
c3ok = all(out['cond3_10k'][str(c)][0] > 0 for c in (C1, C2))
out['conditions_met'] = int(out['cond1_better_of_6_sites_equal'] >= 5) + int(c2ok) + int(c3ok)
json.dump(out, open('out_net.json', 'w'), indent=1)
print(json.dumps(out, indent=0)[:5000])
