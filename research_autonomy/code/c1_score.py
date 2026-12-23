"""Block C1 gate (protocol amendments 1, 2, 4 and 5). usage: python c1_score.py <out json> <run result dir per seed, comma separated> <DIMED dir> <constant refitted at MoGe-2's normal setting>   |   python c1_score.py selftest <empty dir>
A run result dir holds gate.jsonl (roles gate and stop) and panel/<set>.jsonl. |e| is averaged over sites, then sets; |e_new| is averaged over seeds, never the prediction.
PASS needs all of: (1) lower |e| than MoGe-2 on gate sites in at least 5 of the 6 families other than CARLA; (2) macro |e| on the seven benchmark sets at least 8% lower, 95% interval above 0;
(3) lower macro |e| than MoGe-2 plus one constant fitted on the stop sites, interval above 0, for the stored and for the refitted constant. Everything else is reported only."""
import collections
import json
import os
import re
import sys

import numpy as np

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
FRESH = ['ZEDD', 'RELLIS-3D', 'FIORD']
ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
KNOWN = ['ARKitScenes', 'Argoverse2', 'Hypersim', 'TartanAirV2']       # MoGe-2 trained on these (TartanAir: probably)
LEAKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../results/r4_C1/leaks.json')
LOCKED = ('delivery_area', 'pipes', 'terrace')
N = 10000


def site(f, r):
    if f == 'HAMMER':
        return re.match(r'scene\d+', r['id']).group(0)
    if f == 'DIODE':
        return '/'.join(r['id'].split('/')[1:4])
    if f == 'NYUv2':                # neighbouring frames can show one room
        return str(int(r['id'])//8)
    if f == 'DDAD':
        return str(int(r['id'].split('/')[1])//80)
    return r['scene']


def rows(paths, keep):
    """family -> list of dict(id, site, old, new = one value per seed); full views only."""
    n = [{(r['family'], r['id']): r for r in map(json.loads, open(p)) if r['v'] == 0 and keep(r)} for p in paths]; assert all(x.keys() == n[0].keys() for x in n); o = collections.defaultdict(list)
    for (f, i), r in n[0].items():
        assert np.isfinite([r['e_old']]+[x[f, i]['e_new'] for x in n]).all(), (f, i); assert all(abs(x[f, i]['e_old']-r['e_old']) < 1e-9 for x in n); o[f].append(dict(id=i, site=site(f, r), old=r['e_old'], new=np.array([x[f, i]['e_new'] for x in n])))
    return o


def sites(R, fn):
    """|error| per site x seed. fn(row) -> scalar or one value per seed."""
    S = collections.defaultdict(list); [S[r['site']].append(np.atleast_1d(np.abs(fn(r)))) for r in R]; return np.array([np.mean(v, 0) for _, v in sorted(S.items())])


def compare(D, a, b, seeds=False):
    """How much lower b's macro |e| is than a's, in %, with a 95% site interval (and seed resampling if asked)."""
    g = np.random.default_rng(0); A = np.zeros(N); B = np.zeros(N); pa = pb = 0; S = None
    for R in D.values():
        x, y = sites(R, a), sites(R, b); i = g.integers(len(x), size=(N, len(x))); k = y.shape[1]; S = g.integers(k, size=(N, k)) if S is None and seeds else S
        A += x.mean(1)[i].mean(1); B += np.mean([y[i, S[:, j:j+1]].mean(1) for j in range(k)], 0) if seeds else y.mean(1)[i].mean(1); pa += x.mean(); pb += y.mean()
    return dict(old=float(pa/len(D)), new=float(pb/len(D)), gain=[float(100*(1-pb/pa))]+[float(v) for v in np.percentile(100*(1-B/A), [2.5, 97.5])])


def shift(D):
    """The constant k that minimises mean |e_old + k|, families equal, sites equal within a family."""
    e, w = [], []
    for R in D.values():
        c = collections.Counter(r['site'] for r in R); [(e.append(-r['old']), w.append(1/len(D)/len(c)/c[r['site']])) for r in R]
    o = np.argsort(e); c = np.cumsum(np.array(w)[o]); return float(np.array(e)[o][np.searchsorted(c, c[-1]/2)])


def score(runs, dimed, k2=None, panel='panel'):
    G, T = (rows([f'{d}/gate.jsonl' for d in runs], lambda r, q=q: r['role'] == q) for q in ('gate', 'stop')); B = {s: rows([f'{d}/{panel}/{s}.jsonl' for d in runs], lambda r: True)[s] for s in SETS}; F = {s: rows([f'{d}/{panel}/{s}.jsonl' for d in runs], lambda r: True)[s] for s in FRESH}
    k = shift(T); old, new, const = (lambda r: r['old']), (lambda r: r['new']), (lambda r: r['old']+k); o = dict(runs=len(runs), shift=k)
    o['gate'] = {f: dict(sites=len({r['site'] for r in R}), mogetrained=f in KNOWN, **compare({f: R}, old, new)) for f, R in sorted(G.items())}
    if os.path.exists(LEAKS):       # reported only, Amendment 6: gate lines without views that share a poster or a street with training
        L = json.load(open(LEAKS)); bad = {'ARKitScenes': lambda r: r['id'] in L['ARKitScenes_poster_views']['gate'], 'Argoverse2': lambda r: r['site'] in L['Argoverse2_within_30m']['gate']}
        o['gate_clean'] = {f: dict(sites=len({r['site'] for r in R}), **compare({f: R}, old, new)) for f, R in ((f, [r for r in G[f] if not b(r)]) for f, b in bad.items() if f in G) if R}
        o['families_better_clean'] = f"{sum((o['gate_clean'].get(f) or o['gate'][f])['new'] < (o['gate_clean'].get(f) or o['gate'][f])['old']*(1-1e-6) for f in o['gate'] if f != 'CARLA')} of {len(o['gate'])-('CARLA' in o['gate'])}"
    o['gate_split'] = {n: compare({f: R for f, R in G.items() if (f in KNOWN) == t}, old, new) for n, t in (('families MoGe-2 trained on', True), ('other families', False))}
    o['bench'] = {s: dict(sites=len({r['site'] for r in R}), bias_old=float(np.mean([r['old'] for r in R])), bias_new=float(np.mean([r['new'].mean() for r in R])), **compare({s: R}, old, new)) for s, R in B.items()}
    o['macro'] = compare(B, old, new); o['macro_seeds_resampled'] = compare(B, old, new, True); o['macro_per_seed'] = [compare(B, old, lambda r, j=j: r['new'][j])['gain'][0] for j in range(len(runs))]
    o['over_shift'] = compare(B, const, new); o['shift_alone'] = compare(B, old, const); k2 = k if k2 is None else k2; o['shift_refitted'] = k2; o['over_shift_refitted'] = compare(B, lambda r: r['old']+k2, new); o['best_constant'] = q = shift(B); o['best_constant_alone'] = compare(B, old, lambda r: r['old']+q); o['over_best_constant'] = compare(B, lambda r: r['old']+q, new); o['macro_without'] = {s: compare({q: R for q, R in B.items() if q != s}, old, new)['gain'] for s in SETS}
    o['fresh'] = {s: compare({s: R}, old, new) for s, R in F.items()}; o['fresh_macro'] = compare(F, old, new)
    if dimed:
        for s, R in B.items():
            M = [{r['filename']: -np.log(r['metric_scale']) for r in map(json.loads, open(f'{dimed}/results/main/{m}/{s}.jsonl')) if not r['filename'].startswith(LOCKED) and r['metric_scale'] and r['metric_scale'] > 0} for m in ENS]
            for r in R:
                r['ens'] = np.mean([m[r['id']] for m in M])
        e = lambda r: r['ens']; o['practical'] = dict(ensemble=compare(B, old, e), plus_moge2=compare(B, e, lambda r: .8*r['ens']+.2*r['old']), plus_c1=compare(B, e, lambda r: .8*r['ens']+.2*r['new'], True), plus_c1_over_plus_moge2=compare(B, lambda r: .8*r['ens']+.2*r['old'], lambda r: .8*r['ens']+.2*r['new'], True))
    six = [f for f in o['gate'] if f != 'CARLA']; w = sum(o['gate'][f]['new'] < o['gate'][f]['old']*(1-1e-6) for f in six); c = dict(families=bool(w >= len(six)-1), bench=bool(o['macro']['gain'][0] >= 8 and o['macro']['gain'][1] > 0), over_shift=all(o[n]['gain'][0] > 0 and o[n]['gain'][1] > 0 for n in ('over_shift', 'over_shift_refitted')))
    o.update(families_better=f'{w} of {len(six)} (CARLA not counted)', conditions=c, PASS=all(c.values()), label='concentrated' if min(o['macro_without'][s][0] for s in ('KITTI', 'HAMMER')) < 8 else 'broad'); return o


def show(o):
    r = lambda v: {a: (round(b, 3) if isinstance(b, float) else [round(x, 1) for x in b] if isinstance(b, list) else b) for a, b in v.items()}
    for k in ('gate', 'gate_clean', 'gate_split', 'bench', 'fresh', 'practical'):
        [print(k, '|', f, r(v)) for f, v in o.get(k, {}).items()]
    print('reported only, families better without shared posters and streets:', o.get('families_better_clean')); print('shift %.4f' % o['shift'], 'alone', r(o['shift_alone']), '\nmacro', r(o['macro']), 'seeds resampled', r(o['macro_seeds_resampled'])['gain'], 'per seed', np.round(o['macro_per_seed'], 1).tolist(), '\nover shift', r(o['over_shift']), '| refitted %.4f' % o['shift_refitted'], r(o['over_shift_refitted']), '\nreported only: best constant on the benchmarks %.4f' % o['best_constant'], 'alone', r(o['best_constant_alone']), 'C1 over it', r(o['over_best_constant']), '\nwithout one set', r(o['macro_without']), '\nfresh macro', r(o['fresh_macro']), '\nfamilies better', o['families_better'], o['conditions'], 'PASS' if o['PASS'] else 'FAIL', o['label'])


def selftest(root):
    """Made-up runs. true: removes 30% of each error. offset: MoGe-2 plus a constant. none: noise. insample: helps on gate sites only."""
    g = np.random.default_rng(0); fam = KNOWN+['MetricScenes', 'PanoInfinigen', 'CARLA']; ids = {'NYUv2': lambda i: f'{i:05d}', 'DDAD': lambda i: f'val/{i*40:06d}/C', 'DIODE': lambda i: f'val/in/s{i//3}/c{i//3}/{i}', 'HAMMER': lambda i: f'scene{i//4}_t/{i}'}; base = {}
    for f in fam+SETS+FRESH:
        base[f] = [(ids.get(f, lambda i: f'{i//3}/{i}')(i), f'{f}{i//3}', float(e)) for i, e in enumerate(g.normal(-.08, .03, 240//3).repeat(3)+g.normal(0, .12, 240))]
    fn = dict(true=lambda e, q: .7*e+g.normal(0, .02), offset=lambda e, q: e+.08+g.normal(0, .002), none=lambda e, q: e+g.normal(0, .02), insample=lambda e, q: .5*e if q == 'gate' else e+g.normal(0, .02)); want = dict(true=True, offset=False, none=False, insample=False)
    for name, h in fn.items():
        D = [f'{root}/{name}{s}' for s in range(3)]
        for d in D:
            os.makedirs(f'{d}/panel', exist_ok=True); row = lambda f, i, s, e, q: json.dumps(dict(id=i, v=0, family=f, scene=s, e_old=e, e_new=h(e, q), role=q))+'\n'
            open(f'{d}/gate.jsonl', 'w').writelines(row(f, i, s, e, 'gate' if n < 160 else 'stop') for f in fam for n, (i, s, e) in enumerate(base[f])); [open(f'{d}/panel/{f}.jsonl', 'w').writelines(row(f, i, s, e, 'panel') for i, s, e in base[f]) for f in SETS+FRESH]
        o = score(D, None); print(name, 'PASS' if o['PASS'] else 'FAIL', o['conditions'], np.round(o['macro']['gain'], 1).tolist(), 'over shift', np.round(o['over_shift']['gain'], 1).tolist(), 'shift %.3f' % o['shift']); assert o['PASS'] == want[name]
        if name == 'offset':
            assert o['conditions']['bench'] and not o['conditions']['over_shift']
    print('ok')


def main(argc, *argv):
    if argv[1] == 'selftest':
        selftest(argv[2]); return 0
    d = argv[2].split(','); C = [json.load(open(f'{x}/config.json')) for x in d]; assert len({os.path.realpath(x) for x in d}) == 3 and sorted(c.pop('seed') for c in C) == [0, 1, 2], 'three seeds of one configuration'
    assert all(c == C[0] for c in C), 'configurations differ'
    o = score(d, argv[3], float(argv[4])); o['original_photos_reported_only'] = {k: v for k, v in score(d, None, float(argv[4]), 'panel_orig').items() if k in ('bench', 'macro', 'over_shift', 'fresh', 'fresh_macro', 'conditions')}
    json.dump(o, open(argv[1], 'w'), indent=1); show(o); q = o['original_photos_reported_only']; print('reported only, original photos: macro', q['macro'], {s: round(v['gain'][0], 1) for s, v in q['bench'].items()}); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
