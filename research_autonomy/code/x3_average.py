"""K25, averaged weights. Rules: experiments/X3/K25/AMENDMENT_1.md. Open choices, fixed before any real number: NOTES.md there.
A = equal average of the weights of b0, b1 and b2 (best.pt). M = midpoint between A and untouched MoGe-2. New error = stored e_med + new ln S - frozen ln S, both at 1,200 tokens.

usage: python x3_average.py average <runs dir> <work dir>       (CPU) writes <work dir>/A/best.pt and <work dir>/M/best.pt in 32-bit
       python x3_average.py predict <runs dir> <work dir> <blind panel dir> <results dir> <preds.jsonl>     (GPU) ln S of all six models on C1's stop sites (v = 0) and on the dev half; prints no error
       python x3_average.py score <preds.jsonl> <out json> reviewed      (CPU) one look
       python x3_average.py selftest       (CPU) made-up data
<runs dir> holds b0, b1, b2 and C1's frozen_<key>.npy. Gate sites and judge photos are left out by role and by id before any picture is opened."""
import collections
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

from c1_score import compare, shift

RUNS = ('b0', 'b1', 'b2'); NAMES = ('moge2', *RUNS, 'A', 'M'); COUNT = dict(stop=(1129, 7), dev=(330, 10)); SITES = 198
SIDE = dict(moge2=[0], seeds=[1, 2, 3], A=[4], M=[5], outputs=[6])                                        # columns of the error table; outputs = mean of the three runs' ln S
LINES = (('A', 'seeds'), ('M', 'seeds'), ('M', 'moge2'), ('A', 'moge2'), ('outputs', 'seeds'))            # new, old. The first three decide


def jl(p):
    return [json.loads(x) for x in open(p)]


def setup(runs):
    """The one configuration of the three runs; they may differ in the seed only."""
    c = [json.load(open(f'{runs}/{x}/config.json')) for x in RUNS]; assert [x.pop('seed') for x in c] == [0, 1, 2] and c[0] == c[1] == c[2] and (c[0]['lr'], c[0]['new'], c[0]['steps']) == (4.5e-6, 0, 1700); return c[0]


# ---- weights
def mean(W):
    """Equal average of state dicts, key by key, in 32-bit."""
    assert all(w.keys() == W[0].keys() for w in W); return {k: sum(w[k].float() for w in W)/len(W) if v.is_floating_point() else v for k, v in W[0].items()}


def same(a, b):
    return a.keys() == b.keys() and all(bool((a[k] == b[k]).all()) for k in a)


def average(runs, work):
    import torch

    import models
    from train_scale import Branch
    setup(runs); P = [f'{runs}/{x}/best.pt' for x in RUNS]; sha = [hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest() for p in P]; assert len(set(sha)) == 3, 'the same file twice'
    [print(x, 'best.pt sha256', h, 'step', json.load(open(f'{runs}/{x}/best.json'))['step'], flush=True) for x, h in zip(RUNS, sha)]
    W = [torch.load(p, map_location='cpu', weights_only=True) for p in P]; m = Branch(models.load('moge2', 'cpu').m).state_dict(); fixed = [k for k in m if not k.startswith('encoder.backbone.')]
    assert fixed and all(torch.equal(w[k].float(), m[k].half().float()) for w in W for k in fixed), 'a part that C1 did not train differs from MoGe-2'
    assert same(mean([W[0]]*3), W[0]) and same(mean([m, m]), m), 'averaging a file with itself changed it'
    A = mean(W)
    for n, x in (('A', A), ('M', mean([A, m]))):
        os.makedirs(f'{work}/{n}', exist_ok=True); torch.save(x, f'{work}/{n}/best.tmp'); os.replace(f'{work}/{n}/best.tmp', f'{work}/{n}/best.pt')
    print('DONE', len(m), 'tensors,', len(fixed), 'of them not trained by C1', flush=True)


# ---- predictions
def photos(dirs, panel, res):
    """C1's stop sites, full views (k = place in C1's own list), and the dev half of the Block B panel, blind copy, with MoGe-2's stored e_med."""
    from train_c1 import load
    from x1_offset import photos as k5
    return [dict(r, k=k) for k, r in enumerate(load(dirs)) if r['role'] == 'stop' and r['v'] == 0], k5(dirs, panel, res, 0)[1]


def write(out, R, s):
    """R: rows with part, id, family, site, e. s: ln S, photos x models."""
    assert s.shape == (len(R), len(NAMES)) and np.isfinite(s).all(); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); open(out+'.tmp', 'w').writelines(json.dumps(dict(r, s=dict(zip(NAMES, map(float, q)))))+'\n' for r, q in zip(R, s)); os.replace(out+'.tmp', out)


def predict(runs, work, panel, res, out):
    import torch

    import models
    from train_c1 import TOK, infer, put, summary
    from train_scale import Branch
    from x1_offset import picture
    c = setup(runs); S, V = photos(c['dirs'], panel, res); n = len(S); assert (n, len(V)) == (COUNT['stop'][0], COUNT['dev'][0]), (n, len(V))
    X = [torch.from_numpy(np.ascontiguousarray(picture(r))).permute(2, 0, 1)[None] for r in V]; b = Branch(models.load('moge2').m); b.eval(); s = []          # eval first: `infer` puts back the mode it found
    for d in ('none', *[f'{runs}/{x}' for x in RUNS], f'{work}/A', f'{work}/M'):
        put(b, d); a = infer(b, S)
        with torch.inference_mode(), torch.autocast('cuda', torch.float16):                                 # one photo at a time, as in `train_c1.py panel`
            s.append(np.r_[a, [float(b(x.cuda().float()/255, TOK)) for x in X]])
        print(os.path.basename(d), 'done', flush=True)
    s = np.array(s).T; e = np.array([r['e'] for r in S]); q = abs(np.load(f"{runs}/frozen_{c['key']}.npy")[[r['k'] for r in S]]-s[:n, 0]).max(); gap = []
    for j, x in enumerate(RUNS, 1):                                                                         # best.pt must repeat the stop-site errors logged at its step
        t = json.load(open(f'{runs}/{x}/best.json'))['step']; a = next(r['stop'] for r in jl(f'{runs}/{x}/log.jsonl') if r['step'] == t and 'stop' in r); y = summary(S, e+s[:n, j]-s[:n, 0]); gap.append(max(abs(a[f]-y[f]) for f in y))
    print('validity on stop sites: frozen ln S against C1\'s stored values, largest difference %.5f; family errors of b0, b1, b2 against their logs, largest differences' % q, np.round(gap, 5).tolist(), '%.1f GB' % (torch.cuda.max_memory_allocated()/1e9), flush=True); assert q < .02 and max(gap) < .002
    write(out, [dict(part='stop', id=r['id'], family=r['g'], site=r['scene'], e=r['e']) for r in S]+[dict(part='dev', id=r['id'], family=r['f'], site=r['site'], e=r['e']) for r in V], s); print('DONE', n, 'stop views,', len(V), 'dev photos', flush=True)


# ---- score
def table(P, part):
    """family -> photos with their site and x = errors in the order of SIDE."""
    D = collections.defaultdict(list)
    for r in P:
        if r['part'] == part:
            x = [r['e']+r['s'][m]-r['s']['moge2'] for m in NAMES]; D[r['family']].append(dict(site=r['site'], x=np.array(x+[np.mean(x[1:4])])))
    return dict(D)


def constants(stop):
    return np.array([shift({f: [dict(site=r['site'], old=r['x'][j]) for r in R] for f, R in stop.items()}) for j in range(len(NAMES)+1)])


def both(D, k, new, old):
    """Mean errors, and the gain in % with its 95% interval over sites: raw, and after every model's own constant."""
    return {n: compare(D, lambda r: (r['x']+c)[SIDE[old]], lambda r: (r['x']+c)[SIDE[new]]) for n, c in (('raw', 0*k), ('constants', k))}


def verdict(G):
    return 'KILL' if any(g[0] < 1 for g in G) else 'PASS' if all(g[0] >= 3 and g[1] > 0 for g in G) else 'not shown'


def judge(stop, dev):
    k = constants(stop); lines = lambda D: {f'{a} over {b}': both(D, k, a, b) for a, b in LINES}; o = dict(all=lines(dev)); g = lambda *n: [o['all'][x][y]['gain'] for x in n for y in ('raw', 'constants')]
    o.update(A=verdict(g('A over seeds')), M=verdict(g('M over seeds', 'M over moge2')), constants=dict(zip((*NAMES, 'outputs'), k.tolist())), sites={f: len({r['site'] for r in R}) for f, R in dev.items()})
    q = {n: compare(dev, lambda r: (r['x']+c)[[1, 2, 3]], lambda r: (r['x']+c)[[1, 1, 2]]-(r['x']+c)[[2, 3, 3]]) for n, c in (('raw', 0*k), ('constants', k))}; o['seed_disagreement'] = {n: v['new']/v['old'] for n, v in q.items()}
    o['family'] = {f: lines({f: R}) for f, R in dev.items()}; o['without'] = {f: lines({q: R for q, R in dev.items() if q != f}) for f in ('KITTI', 'HAMMER')}; return o


def show(o):
    r = lambda v: '%.4f -> %.4f  %+.1f%% [%.1f, %.1f]' % (v['old'], v['new'], *v['gain'])
    for t, D in (('all ten families', o['all']), *[(f'reported only, without {f}', v) for f, v in o['without'].items()]):
        print(t); [print('  ', n, '| raw', r(v['raw']), '| after constants', r(v['constants'])) for n, v in D.items()]
    print('reported only, by family: raw gain, gain after constants, in the order', list(o['all'])); [print('  ', f, o['sites'][f], 'sites', ['%+.1f %+.1f' % (v['raw']['gain'][0], v['constants']['gain'][0]) for v in D.values()]) for f, D in o['family'].items()]
    print('constants from the stop sites', {n: round(v, 4) for n, v in o['constants'].items()}, '\nreported only, two seeds differ by this share of one seed\'s error', {n: round(v, 3) for n, v in o['seed_disagreement'].items()})
    print('Beside the intervals:', ', '.join(f"{f} has {o['sites'][f]} dev sites" for f in ('FIORD', 'HAMMER')), 'and each is a tenth of the score.\nA', o['A'], '| M', o['M'])


def score(preds, out, word=''):
    assert word == 'reviewed', 'the word `reviewed` is needed'; assert not os.path.exists(out), 'scored already: one look only'; P = jl(preds); D = {p: table(P, p) for p in COUNT}
    assert all((sum(map(len, D[p].values())), len(D[p])) == c for p, c in COUNT.items()) and len({(r['part'], r['family'], r['id']) for r in P}) == len(P) and len({(f, r['site']) for f, R in D['dev'].items() for r in R}) == SITES and all(np.isfinite(r['x']).all() for d in D.values() for R in d.values() for r in R), 'predictions not complete'
    o = judge(D['stop'], D['dev']); json.dump(o, open(out+'.tmp', 'w'), indent=1); os.replace(out+'.tmp', out); return o


# ---- self test on made-up data
def made(g, plan, r, s, n, bias=0., own=0.):
    """plan: (part, family, sites, photos per site). In units of MoGe-2's error e (sd .15): run j = (1-r) e + s z + n w_j + bias, A = the same with the mean w and with `own` as its bias, M = halfway between A and e. Half of every variance belongs to the site."""
    R, S = [], []
    for p, f, ns, k in plan:
        q = (np.repeat(g.normal(size=(ns, 5)), k, 0)+g.normal(size=(ns*k, 5)))/2**.5; e = q[:, 0]; c = (1-r)*e+s*q[:, 1]; A = c+n*q[:, 2:].mean(1)+own; x = .15*np.c_[e, c[:, None]+n*q[:, 2:]+bias, A, (A+e)/2]; R += [dict(part=p, id=f'{f}/{i}', family=f, site=f'{f}/{i//k}', e=float(v)) for i, v in enumerate(x[:, 0])]; S.append(x-x[:, :1]+g.normal(size=(ns*k, 1)))
    return R, np.concatenate(S)


def test_weights():
    import torch
    g = torch.Generator().manual_seed(0); W = [{'encoder.backbone.w': torch.randn(300, 40, generator=g).half(), 'scale_head.b': torch.randn(7, generator=g).half(), 'n': torch.tensor(3)} for _ in range(3)]; m = {k: v.float()*1.1 if v.is_floating_point() else v for k, v in W[0].items()}
    A = mean(W); x = np.mean([w['encoder.backbone.w'].numpy().astype(np.float64) for w in W], 0); assert same(mean([W[0]]*3), W[0]) and same(mean([m, m]), m) and not same(A, W[0]) and A['encoder.backbone.w'].dtype == torch.float32 and abs(A['encoder.backbone.w'].numpy()-x).max() < 1e-6 and int(A['n']) == 3
    M = mean([A, m])['encoder.backbone.w'].numpy(); assert abs(M-(x+m['encoder.backbone.w'].numpy())/2).max() < 1e-6
    try:
        mean([W[0], {'other': W[1]['scale_head.b']}]); raise SystemExit('different keys accepted')
    except AssertionError:
        print('weights: one file three times gives that file, MoGe-2 with itself gives MoGe-2, three files give their mean, other keys refused')


def test_hand():
    x = lambda s, seeds, A: dict(site=s, x=np.array([.2, *seeds, A, .1, np.mean(seeds)])); D = dict(P=[x(1, (.3, -.3, .3), .1), x(1, (.1, -.1, .1), .1), x(2, (.4, .4, -.4), -.2)], Q=[x(1, (.1, .1, .1), .05)])
    v = both(D, np.zeros(7), 'A', 'seeds')['raw']; assert np.allclose([v['old'], v['new'], v['gain'][0]], [.2, .1, 50]); v = both(D, np.array([-.1, 0, 0, 0, 0, 0, 0]), 'M', 'moge2'); assert np.allclose([v[n]['gain'][0] for n in ('raw', 'constants')], [50, 0])
    o = judge(dict(S=[dict(site=i, x=np.full(7, .05)) for i in range(3)]), D); assert np.allclose(list(o['constants'].values()), -.05)          # constants come from the stop sites only
    k = constants(dict(P=[dict(site=s, x=np.full(7, e)-np.arange(7)) for s, e in ((1, -.1), (1, -.1), (2, .4), (3, .6))], Q=[dict(site=1, x=np.full(7, .5)-np.arange(7))])); assert np.allclose(k, np.arange(7)-.5)          # weights 1/12, 1/12, 1/6, 1/6, 1/2
    want = {'PASS': [[3, .1, 9], [5, 1, 9]], 'KILL': [[.99, -1, 2], [9, 8, 10]], 'not shown': [[2.99, 1, 4], [9, 8, 10]]}; assert all(verdict(G) == n for n, G in want.items()) and verdict([[3, 0, 9]]) == verdict([[1, .5, 9]]) == 'not shown'; print('hand-made table, constants and marks ok')


def test_worlds(tmp):
    from b_panel import FAM
    plan = [('stop', f'f{i}', 161+2*(i == 0), 1) for i in range(7)]+[('dev', f, (n+1)//2, k) for f, (_, n, k) in FAM.items()]; big = plan[:7]+[('dev', f, 400, 1) for f in FAM]
    case = dict(seeds_differ=(.5, .5, .6), equal_seeds=(0, .35, .02), two_percent=(.3, 0, .176), constant_only=(0, 0, .02, .8), noise_only=(0, .4, .5)); want = dict(seeds_differ=('PASS', 'PASS'), equal_seeds=('KILL', 'KILL'), two_percent=('not shown', 'KILL'), constant_only=('KILL', 'KILL'), noise_only=('PASS', 'KILL'))
    for name, c in case.items():
        r, s, n = c[:3]; sd = lambda a, b, d: (a*a+b*b+d*d)**.5; q = dict(moge2=1, seeds=sd(1-r, s, n), A=sd(1-r, s, n/3**.5), M=sd(1-r/2, s/2, n/12**.5)); f = f'{tmp}/{name}.jsonl'
        write(f, *made(np.random.default_rng(1), big, *c)); P = jl(f); D, k = table(P, 'dev'), constants(table(P, 'stop')); G = [(both(D, k, a, b), 100*(1-q[a]/q[b])) for a, b in LINES[:3]]; print(name, 'gain after constants, got and by formula', [(round(v['constants']['gain'][0], 1), round(t, 1)) for v, t in G]); assert all(abs(v['constants']['gain'][0]-t) < 2 and (len(c) > 3 or abs(v['raw']['gain'][0]-t) < 2) for v, t in G)
        write(f, *made(np.random.default_rng(5), plan, *c)); o = score(f, f'{tmp}/{name}.json', 'reviewed'); print('   real counts: A', o['A'], '| M', o['M']); assert (o['A'], o['M']) == want[name] and (len(c) < 4 or o['all']['A over seeds']['raw']['gain'][0] > 3); a, b = (o['all'][f'{x} over seeds'] for x in ('A', 'outputs')); assert len(c) > 3 or np.allclose(a['raw']['gain'], b['raw']['gain'])          # here the averaged weights equal the averaged outputs
        t = 2**.5*n/q['seeds']; assert abs(o['seed_disagreement']['constants']-t) < .15*t+.01
    show(o); a = o['all']; assert a['M over seeds']['raw']['gain'][0] > 3 > 0 > a['M over moge2']['raw']['gain'][0]; print('noise only: M beats the seeds, but MoGe-2 as second baseline kills it')
    for bad, args in (('second look', (f, f'{tmp}/{name}.json', 'reviewed')), ('no review', (f, f'{tmp}/x.json')), ('one photo missing', (f'{tmp}/short.jsonl', f'{tmp}/x.json', 'reviewed'))):
        open(f'{tmp}/short.jsonl', 'w').writelines(open(f).readlines()[:-1])
        try:
            score(*args); raise SystemExit(bad+' accepted')
        except AssertionError as x:
            print(bad, 'refused:', x)


def test_photos(tmp):
    """Made-up index files. Judge photos have no picture file and an absurd error; gate sites have an absurd error too."""
    import c1_panel
    import train_c1
    from b_panel import FAM
    from x1_offset import DIRS, picture
    fam = dict(ark='ARKitScenes', av2='Argoverse2', ca='CARLA', hs='Hypersim', ms1='MetricScenes-photo', ms2='MetricScenes-video', pi='PanoInfinigen', ta='TartanAirV2'); L = {d: [dict(id=f'{d}{i}/{j}', v=v, img='none.jpg', hw=[525, 700], family=f, scene=f'{d}{i}', e=.1, al=.1) for i in range(20) for j in range(2) for v in (0, 1)] for d, f in fam.items()}; role = train_c1.roles([r for R in L.values() for r in R])
    for d, R in L.items():
        os.makedirs(f'{tmp}/{d}'); open(f'{tmp}/{d}/index.jsonl', 'w').writelines(json.dumps(dict(r, e=.9 if role[train_c1.fam(r)[0], r['scene']] == 'gate' else .1))+'\n' for r in R)
    os.makedirs(f'{tmp}/blind'); I = [dict(id=f'{f}/{i}', family=f, scene=f's{i}', half=('dev', 'judge')[i % 2], hw=[900, 1200], npz=f'{f}{i}.npz') for f in FAM for i in range(4)]; open(f'{tmp}/blind/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); im = np.random.default_rng(0).integers(256, size=(900, 1200, 3), dtype=np.uint8); np.savez(f"{tmp}/blind/{I[0]['npz']}", rgb=im)
    for f, (p, _, _) in FAM.items():
        os.makedirs(f'{tmp}/res/{p}'); open(f'{tmp}/res/{p}/moge2.jsonl', 'w').writelines(json.dumps(dict(id=str(i), reg=g, e_med=9. if i % 2 or g == 'K' else .1*i))+'\n' for i in range(4) for g in 'UK')
    S, V = photos(','.join(f'{tmp}/{d}' for d in DIRS), f'{tmp}/blind', f'{tmp}/res'); assert len(S) == 16 and all(r['v'] == 0 and r['e'] == .1 and role[r['g'], r['scene']] == 'stop' for r in S) and [(r['id'], r['e']) for r in V] == [(f'{f}/{i}', .1*i) for f in FAM for i in (0, 2)]
    x = picture(V[0]); assert x.shape[:2] == V[0]['s'] and np.array_equal(x, c1_panel.prep(im)) and not np.array_equal(x, train_c1.prep(im)); print('photos: only stop sites with v = 0 and dev rows are kept; a dev picture goes through c1_panel.prep')


def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        test_weights(); test_hand(); test_worlds(tmp); test_photos(tmp)
    print('ok')


def main(argc, *argv):
    dict(average=average, predict=predict, score=lambda *a: show(score(*a)), selftest=selftest)[argv[1]](*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
