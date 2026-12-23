"""K50: how much of the ensemble's error inside a set does a small head repeat that has another trunk AND sources no member lists? Rules: experiments/X8/K50/AMENDMENT_1.md. Open choices: experiments/X8/K50/NOTES.md.
Features, head recipe, weights, place draws and the share are K3's, imported from x1_trunk.py. Only `score` reads the truth of the dev half, once. Nothing is written into K3's folders.

usage: python x8_floor.py selftest                          made-up data only
       python x8_floor.py fit <K3 work> <out dir>             four heads, five seeds each, from K3's cached features. No truth, no score. Finished heads are skipped
       python x8_floor.py score <K3 work> <out dir> reviewed  the one look -> <out dir>/k50.json. The word `reviewed` stands for the code review"""
import hashlib
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

import x1_trunk as x1

PLACES = {'A': {'ARKitScenes': 381, 'Argoverse2': 332, 'Hypersim': 175, 'TartanAirV2': 46}, 'B': {'PanoInfinigen': 692, 'MetricScenes': 566}}          # train places
HEADS = {'dinov2_A': ('dinov2_378', 'A'), 'dinov2_B': ('dinov2_378', 'B'), 'siglip2_A': ('siglip2', 'A'), 'siglip2_B': ('siglip2', 'B')}; HEAD4, SEEDS, BIG = 'siglip2_B', 5, ('HAMMER', 'ZEDD')
SAY = ("Repeats at least half of the average's error inside sets", 'Repeats at most .625 of it')


def sha1():
    d = os.path.dirname(os.path.abspath(__file__)); return {f: hashlib.sha1(open(f'{d}/{f}', 'rb').read()).hexdigest() for f in ('x8_floor.py', 'x1_trunk.py')}


def save(p, o):
    json.dump(o, open(p+'.tmp', 'w'), indent=1); os.replace(p+'.tmp', p)


def locked(r):
    """ETH3D scenes of the locked groups, by name (research_reset's rule): delivery_area, pipes, terrace and any other."""
    return r['family'] == 'ETH3D' and int(hashlib.sha256(f"v6split1:eth3d:{r['scene']}".encode()).hexdigest(), 16) % 100 >= 80


def rows(work):
    R, D = (x1.jl(f'{work}/{f}.jsonl') for f in ('views', 'dev')); assert all(r['role'] in ('train', 'stop') for r in R), 'gate place in the list'; assert D and all(r['half'] == 'dev' for r in D), 'judge half in the list'; assert not any(map(locked, D)), 'locked scene in the list'; return R, D


def sources(R, places):
    """Row numbers of each source set, roles train and stop. B leaves out every MetricScenes place with a MegaDepth frame (amd_), also a frame the C1 filter removed. A place is its scene name, as in K22."""
    mega = {r['scene'] for d in ('ms1', 'ms2') for r in x1.jl(f'{x1.C1}/{d}/index.jsonl') if r['id'].startswith('amd_')}; o = {}
    for s, want in places.items():
        o[s] = [i for i, r in enumerate(R) if r['g'] in want and not (r['g'] == 'MetricScenes' and r['scene'] in mega)]; n = {g: len({R[i]['scene'] for i in o[s] if R[i]['g'] == g and R[i]['role'] == 'train'}) for g in want}; assert n == want, f'train places of {s} differ: {n}, expected {want}'
    return o


def fit(work, out, places=PLACES, **kw):
    assert not os.path.exists(f'{out}/k50.json'), 'the look is taken: no new heads'; os.makedirs(out, exist_ok=True); R, D = rows(work); S = sources(R, places); asp = lambda R: np.array([math.log(r['hw'][1]/r['hw'][0]) for r in R]); t = np.load(f'{work}/moge.npz')['lpm']-np.array([r['e'] for r in R])
    for h, (k, s) in HEADS.items():
        f, i, t0 = f'{out}/{h}', S[s], time.time(); Q = [R[j] for j in i]; n = {q: (sum(r['role'] == q for r in Q), len({(r['g'], r['scene']) for r in Q if r['role'] == q})) for q in ('train', 'stop')}
        if os.path.exists(f'{f}_pred.npz'):
            print(h, 'is there, skipped', flush=True); continue
        P, _, log = x1.heads(np.load(f'{work}/{k}_views.npy', mmap_mode='r')[i], asp(Q), t[i], Q, np.load(f'{work}/{k}_dev.npy'), asp(D), x1.DEV, seeds=SEEDS, **kw)
        save(f'{f}_fit.json', dict(log, sha1=sha1(), views_and_places=n)); np.savez(f'{f}.tmp.npz', id=np.array([r['id'] for r in D]), p=P); os.replace(f'{f}.tmp.npz', f'{f}_pred.npz'); print(h, '(views, places)', n, 'steps kept', [q['step'] for q in log['seeds']], round(time.time()-t0), 's', flush=True)


def numbers(R, e, t, H, n):
    """R: dev rows; e: the average's error; t: true ln depth; H: errors of the four heads. Inside sets, K3's weights, draws and share."""
    W, F = x1.draws(R, n), np.array([r['family'] for r in R]); S = {h: x1.share(W, x, t, e, F) for h, x in H.items()}; Z = {h: x1.spread(W, x, e, F) for h, x in H.items()}
    return dict(photos=len(R), places=len({(r['family'], r['scene']) for r in R}), share={h: x1.ci(v) for h, v in S.items()}, dinov2_A_minus_head_4=x1.ci(S['dinov2_A']-S[HEAD4]), spread={h: x1.ci(v[0]) for h, v in Z.items()}, spread_over_average={h: x1.ci(v[0]/v[1]) for h, v in Z.items()}, average_spread=x1.ci(Z[HEAD4][1]))


def marks(v, u):
    """v: head 4's share (value, lower, upper end); u: its value without HAMMER and ZEDD. -> the sentences allowed."""
    return [s for s, ok in zip(SAY, (v[1] >= .5 and u >= .5, v[2] <= .625 and u <= .625)) if ok]


def k50(R, e, t, H, n=x1.DRAWS):
    k = np.array([r['family'] not in BIG for r in R]); o = numbers(R, e, t, H, n); w = numbers([r for r, q in zip(R, k) if q], e[k], t[k], {h: x[k] for h, x in H.items()}, n); v = o['share'][HEAD4]; s = marks(v, w['share'][HEAD4][0])
    return dict(verdict='NUMBER ONLY' if not s else 'BOTH MARKS' if len(s) == 2 else f'MARK {SAY.index(s[0])+1}', sentences=s, paper=f"Exposed photos, a description: a small head with another trunk (SigLIP 2) and only sources that no member lists repeats {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] of the average's error inside sets.", head_4=HEAD4, all_sets=o, without_HAMMER_and_ZEDD=w)


def score(work, out, word=''):
    """The look counts from the moment before the truth is opened: a crash after that leaves a k50.json without a verdict, and only the lead may remove it."""
    look, f3 = f'{out}/k50.json', f'{x1.VO}/results/x1/K3/full/k3.json'; assert word == 'reviewed', 'on hold until the code is reviewed'; assert not os.path.exists(look), 'one look only: the result exists'; assert os.path.exists(f3), 'K3 is not scored: K50 is not read'
    K, D, P, s, t0 = json.load(open(f3)), rows(work)[1], {}, sha1(), time.strftime('%F %T'); low = K['heads']['moge2']['share'][1]
    for h in HEADS:
        z = np.load(f'{out}/{h}_pred.npz'); P[h] = z['p']; assert list(z['id']) == [r['id'] for r in D] and P[h].shape == (SEEDS, len(D)) and np.isfinite(P[h]).all(), f'{h}: other photos or seeds'; assert json.load(open(f'{out}/{h}_fit.json'))['sha1'] == s, f'{h}: made by other code'
    with open(look, 'x') as f:
        json.dump(dict(started=t0, sha1=s), f)
    if not low > 0:
        o = dict(verdict='NOT READ', why=f"K3's MoGe-2 control: the share's lower end is {low}. The truth was not opened")
    else:
        R = x1.truth(work); k = [r['k'] for r in R]; e, t = np.array([r['e_ens'] for r in R]), np.array([r['lpm']-r['e'] for r in R]); o = k50(R, e, t, {h: p.mean(0)[k]-t for h, p in P.items()}); a = o['all_sets']
        assert (a['photos'], a['places']) == (K['n'], K['sites']) and np.allclose(a['average_spread'], K['ensemble']['sd'], atol=2e-4), "photos or the average's spread differ from K3's file: nothing is read"
    save(look, dict(o, started=t0, finished=time.strftime('%F %T'), sha1=s)); print(json.dumps(o, indent=1), flush=True); return o


# ---- made-up data
DEVSETS = {'DDAD': (25, 50), 'DIODE': (10, 30), 'ETH3D': (5, 20), 'FIORD': (2, 20), 'HAMMER': (4, 24), 'KITTI': (14, 28), 'NYUv2': (55, 55), 'RELLIS-3D': (10, 30), 'ZEDD': (23, 23), 'iBims-1': (50, 50)}          # places, photos of the real dev half


def refuses(word, f, *a, **kw):
    try:
        f(*a, **kw)
    except AssertionError as q:
        assert word in str(q), f'wrong reason: {q}'; return
    raise SystemExit(f'not refused: {word}')


def world(g, share, noise, wide=.29, small=.10, a=.7):
    """A dev half whose head 4 repeats `share` of the average's error (one number, or one for HAMMER and ZEDD and one for the rest) and adds its own error, `noise` times as wide. Half of each variance belongs to the place. The set averages of the heads are far off on purpose, and the heads answer true size with slope a."""
    R = [dict(id=f'{f}/{i}', family=f, scene=f'p{i if i < s else i*i % s}', half='dev', hw=[480, 640]) for f, (s, n) in DEVSETS.items() for i in range(n)]; F = np.array([r['family'] for r in R]); j = np.unique([r['family']+r['scene'] for r in R], return_inverse=True)[1]; big = np.isin(F, BIG); sd = np.where(big, wide, small)
    z = lambda: (g.normal(size=j.max()+1)[j]+g.normal(size=len(R)))/2**.5; off = {f: g.normal(0, 1) for f in DEVSETS}; c = np.array([off[f] for f in F]); b = np.where(big, *(share if isinstance(share, tuple) else (share, share))); t, e = c+.5*z(), sd*z()+.3*c; own = lambda b: a*(t+b*e+noise*sd*z())+2*c-t; return R, e, t, dict(dinov2_A=own(1), dinov2_B=own(.8), siglip2_A=own(.9), siglip2_B=own(b))


def selftest():
    import torch
    torch.set_num_threads(2); g = np.random.default_rng(0); assert [locked(dict(family='ETH3D', scene=s)) for s in ('delivery_area', 'pipes', 'terrace', 'office')] == [True]*3+[False] and (HEAD4, SEEDS, x1.DRAWS) == ('siglip2_B', 5, 2000)
    for v, u, want in (((.6, .5, .7), .5, (0,)), ((.6, .4999, .7), .9, ()), ((.6, .5, .7), .4999, ()), ((.4, .1, .625), .625, (1,)), ((.4, .1, .6251), .1, ()), ((.4, .1, .625), .6251, ()), ((.56, .5, .62), .56, (0, 1)), ((.56, .5, .62), .7, (0,)), ((.56, .5, .62), .3, (1,))):
        assert marks(v, u) == [SAY[i] for i in want], (v, u)
    for name, share, noise, want, need, kw in (('all of it', 1, .66, 'MARK 1', 18, {}), ('nothing', 0, 1.5, 'MARK 2', 16, {}), ('.56, quiet head', .56, .05, 'BOTH MARKS', 20, {}), ('.56, loud head', .56, 1.4, 'NUMBER ONLY', 14, {}), ('only HAMMER and ZEDD', (1, 0), .2, 'NUMBER ONLY', 20, dict(small=.04)), ('all but HAMMER and ZEDD', (0, 1), .2, 'NUMBER ONLY', 20, dict(small=.04))):
        O = [k50(*world(g, share, noise, **kw), 300) for _ in range(20)]; v, u = (np.array([o[k]['share'][HEAD4] for o in O]) for k in ('all_sets', 'without_HAMMER_and_ZEDD')); n = sum(o['verdict'] == want for o in O); print(f'head 4 repeats {name}: {want} in {n} of 20, share', v.mean(0).round(2), 'without HAMMER and ZEDD', round(u[:, 0].mean(), 2)); assert n >= need
        if kw:          # here one half of a mark is met every time, so only the check without the two sets can hold it back
            assert (v[:, 1] >= .5).all() if share[0] else (v[:, 2] <= .625).all(); assert abs(u[:, 0].mean()-share[1]) < .1
        else:
            assert all(abs(q.mean()-share) < 4*q.std()/20**.5 for q in (v[:, 0], u[:, 0]))
    # the plain formula, on one world: regression with one constant per set, places equal in a set, sets equal
    R, e, t, H = world(g, .5, 1); F = np.array([r['family'] for r in R]); q = [(r['family'], r['scene']) for r in R]; w = np.array([1/q.count(k)/DEVSETS[k[0]][0] for k in q])**.5; o = k50(R, e, t, H, 50); assert (o['all_sets']['photos'], o['all_sets']['places'], o['without_HAMMER_and_ZEDD']['photos'], o['without_HAMMER_and_ZEDD']['places']) == (330, 198, 283, 171)
    for m, k in ((np.ones(330, bool), 'all_sets'), (~np.isin(F, BIG), 'without_HAMMER_and_ZEDD')):
        X = np.stack([t, e, *(F == f for f in sorted(set(F[m])))], 1)[m]*w[m, None]; B = {h: np.linalg.lstsq(X, (x+t)[m]*w[m], rcond=None)[0] for h, x in H.items()}; assert all(abs(o[k]['share'][h][0]-b[1]/b[0]) < 1e-4 for h, b in B.items()) and abs(o[k]['dinov2_A_minus_head_4'][0]-B['dinov2_A'][1]/B['dinov2_A'][0]+B[HEAD4][1]/B[HEAD4][0]) < 2e-4
        y = H[HEAD4]-np.array([np.average(H[HEAD4][F == f], weights=w[F == f]**2) for f in F]); assert abs(o[k]['spread'][HEAD4][0]-np.average(y[m]**2, weights=w[m]**2)**.5) < 1e-4
    print('marks and numbers ok', flush=True)
    old = x1.VO, x1.C1
    with tempfile.TemporaryDirectory() as d:
        x1.VO, x1.C1 = d, f'{d}/c1'
        try:
            chain(d, g)
        finally:
            x1.VO, x1.C1 = old
    print('ok')


def chain(d, g):
    """fit and score on made-up files. Cue 1 of a photo shows the true size plus the average's error, cue 2 the true size. The training places teach each head how far to trust cue 1: DINOv2 1 on A and .5 on B, SigLIP 2 .75 on A and 0 on B. Rows that do not belong in a set teach the opposite."""
    work, out, trust = f'{d}/work', f'{d}/out', dict(dinov2_378=dict(A=1, B=.5, no=0), siglip2=dict(A=.75, B=0, no=1)); [os.makedirs(p) for p in (work, *(f'{d}/c1/ms{i}' for i in (1, 2)), f'{d}/data/r4/B/truth', f'{d}/results/x1/K3/full')]; dump = lambda p, L: open(p, 'w').writelines(json.dumps(r)+'\n' for r in L)
    small, R = {'A': dict.fromkeys(PLACES['A'], 24), 'B': dict.fromkeys(PLACES['B'], 40)}, []
    for s, f, part, n, pre in (*(('A', f, f, 24, 'x_') for f in small['A']), ('B', 'PanoInfinigen', 'PanoInfinigen', 40, 'x_'), ('B', 'MetricScenes', 'MetricScenes-photo', 15, 'ms_'), ('B', 'MetricScenes', 'MetricScenes-video', 25, 's4d_'), ('no', 'MetricScenes', 'MetricScenes-photo', 20, 'amd_'), ('no', 'MetricScenes', 'MetricScenes-photo', 20, 'gone_'), ('no', 'CARLA', 'CARLA', 30, 'x_')):
        R += [dict(s=s, id=f'{pre}{f}{q}{i}/{k}', g=f, family=part, scene=f'{pre}{q}{i}', w=2 if part == 'MetricScenes-photo' else 1, role=q, hw=[480, 640], e=float(g.normal(0, .5))) for q, m in (('train', n), ('stop', 5)) for i in range(m) for k in range(4)]
    M = [r for r in R if r['g'] == 'MetricScenes']; dump(f'{d}/c1/ms1/index.jsonl', M); dump(f'{d}/c1/ms2/index.jsonl', [dict(id=f"amd_{r['scene']}/9", scene=r['scene']) for r in M if r['scene'].startswith('gone_')])          # these places had a MegaDepth frame, and the filter removed it
    D, e, t, _ = world(g, 0, 0); r = D[7]['id']; T, S = g.normal(0, .8, len(R)), np.array([r['s'] for r in R]); np.savez(f'{work}/moge.npz', lpm=T+np.array([r['e'] for r in R])); dump(f'{work}/views.jsonl', R); dump(f'{work}/dev.jsonl', D); B = g.normal(size=(2, 8)); t = t-t.mean()
    mk = lambda a, b: ((a[:, None, None]*B[0]+b[:, None, None]*B[1])+g.normal(0, .05, (len(a), x1.G**2+1, 8))).astype(np.float16)
    for k, q in trust.items():
        q = np.array([q[s] for s in S]); np.save(f'{work}/{k}_views.npy', mk(T+.8*(1-q)**.5*g.normal(size=len(T)), T+.8*q**.5*g.normal(size=len(T)))); np.save(f'{work}/{k}_dev.npy', mk(t+e, t))
    short = dict(steps=40, every=40, bs=8); refuses('train places of B differ', fit, work, out, dict(small, B=dict(small['B'], MetricScenes=41)), **short); dump(f'{work}/dev.jsonl', D+[dict(D[0], half='judge')]); refuses('judge half', fit, work, out, small, **short); dump(f'{work}/dev.jsonl', D+[dict(D[0], family='ETH3D', scene='pipes')]); refuses('locked scene', fit, work, out, small, **short); dump(f'{work}/dev.jsonl', D); fit(work, out, small, steps=120, every=40, lr=3e-3, bs=64)
    want = dict(dinov2_A=1, dinov2_B=.5, siglip2_A=.75, siglip2_B=0); assert list(want) == list(HEADS)
    for h in want:
        s = h[-1]; q = json.load(open(f'{out}/{h}_fit.json')); assert set(q['stop_of_mean']) == {*PLACES[s], 'macro'} and q['views_and_places'] == ({'train': [384, 96], 'stop': [80, 20]} if s == 'A' else {'train': [320, 80], 'stop': [60, 15]}), (h, q['views_and_places'])
        assert q['stop_of_mean']['macro'] < .5, (h, 'did not learn', q['stop_of_mean'])          # a share does not move when the target is only noisy, this does
        z = dict(np.load(f'{out}/{h}_pred.npz')); x = 9*g.normal(size=len(D)); z['p'][:2] += [x, -x]; np.savez(f'{out}/{h}_pred.npz', **z)          # single seeds are spoiled, their average is not
    # the reading side. Judge rows and runs with the true camera carry nonsense; one photo has no truth
    f3 = f'{d}/results/x1/K3/full/k3.json'; ok = [i for i, q in enumerate(D) if q['id'] != r]; W = x1.draws([D[i] for i in ok]); K = dict(n=329, sites=len({(D[i]['family'], D[i]['scene']) for i in ok}), ensemble=dict(sd=x1.ci(x1.spread(W, e[ok], e[ok], [D[i]['family'] for i in ok])[1])), heads=dict(moge2=dict(share=[.6, 0., .9]))); refuses('on hold', score, work, out); refuses('K3 is not scored', score, work, out, 'reviewed'); assert not os.path.exists(f'{out}/k50.json')
    save(f3, K); assert score(work, out, 'reviewed')['verdict'] == 'NOT READ' and not os.path.exists(f'{d}/data/r4/B/truth/truth.jsonl'); os.remove(f'{out}/k50.json')
    dump(f'{d}/data/r4/B/truth/truth.jsonl', [dict(id=q['id'], e_ens=None if q['id'] == r else float(v)) for q, v in zip(D, e)]+[dict(id=f'{f}/judge', e_ens=99.) for f in DEVSETS]); m = g.normal(0, .3, len(D))
    for f, p in x1.PANEL.items():
        os.makedirs(f'{d}/results/{p}'); dump(f'{d}/results/{p}/moge2.jsonl', [dict(id=q['id'][len(f)+1:], reg=c, e_med=float(b if c == 'U' else 50), lpm=float(a+b)) for q, a, b in zip(D, t, m) if q['family'] == f for c in 'UK']+[dict(id='judge', reg='U', e_med=99., lpm=99.)])
    K['heads']['moge2']['share'][1] = .4; save(f3, dict(K, ensemble=dict(sd=[v+.01 for v in K['ensemble']['sd']]))); refuses("differ from K3's file", score, work, out, 'reviewed'); assert 'verdict' not in json.load(open(f'{out}/k50.json')); refuses('one look only', score, work, out, 'reviewed'); os.remove(f'{out}/k50.json'); save(f3, K)
    q = json.load(open(f'{out}/dinov2_A_fit.json')); save(f'{out}/dinov2_A_fit.json', dict(q, sha1='other')); refuses('made by other code', score, work, out, 'reviewed'); save(f'{out}/dinov2_A_fit.json', q)
    o = score(work, out, 'reviewed'); v = {h: q[0] for h, q in o['all_sets']['share'].items()}; print('trained heads, share of cue 1:', v); assert o['verdict'] == 'MARK 2' and all(abs(v[h]-q) < .12 for h, q in want.items()), v; assert json.load(open(f'{out}/k50.json'))['verdict'] == 'MARK 2'; refuses('one look only', score, work, out, 'reviewed'); refuses('the look is taken', fit, work, out, small, **short); print('fit and score ok')


def main(argc, *argv):
    c = argv[1] if argc > 1 else ''
    if c == 'selftest':
        selftest()
    elif c == 'fit' and argc == 4:
        fit(*argv[2:4])
    elif c == 'score' and argc in (4, 5):
        score(*argv[2:])
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
