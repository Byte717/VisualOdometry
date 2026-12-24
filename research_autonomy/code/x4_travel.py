"""K1b: does an object in a foreign photo add depth error beyond its own error and the host's own, and does its size error travel with it? Rules: experiments/X4/K1b/AMENDMENT_1.md (fixed). Open choices and commands: NOTES.md there.
Places, objects, pictures and pixel sets come from K41 (x4_supply), the models from x1_swap.Net (no focal given), weights, draws and the cubic fit from x1_swap.

usage: python x4_travel.py hosts <K41 dir> <pilot hosts.jsonl>                    host counts without K1's pilot sites; no model number exists yet
       python x4_travel.py build <K41 dir> <pilot hosts.jsonl> <work> [processes]  (CPU) the same counts, then the pictures of arms 0, 1, 2, 5, 8 with true depth and pixel sets
       python x4_travel.py look <work> [pictures]                                 contact sheet of arms 2, 5 and 8
       python x4_travel.py run <work> <model> [pictures]                           (GPU, resumable) moge2: all arms; unidepth_v2, unik3d: arms 0, 2, 5
       python x4_travel.py check <work> [processes]                                predictions complete and usable, and arm 1 (the code check). No other number
       python x4_travel.py score <work> <result json> reviewed [processes]         THE ONE LOOK: all marks, one file; refuses a second run
       python x4_travel.py selftest <scratch dir> [processes]                      made-up data with known answers
Arms: 0 untouched, 1 object put back in place, 2 second copy in its own photo, 5 object in the foreign host, 8 arm 5's patch at a random place of that host. r = ln(prediction / truth), read at every second pixel."""
import collections
import hashlib
import json
import math
import os
import sys
import time

import cv2
import numpy as np

import x1_size as k2
import x1_swap as x1
import x4_supply as sup

MODELS, OTHERS = ['moge2', 'unidepth_v2', 'unik3d'], (0, 2, 5)
EACH, DRAWS, MUST, REALF = 40, 2000, 'PanoInfinigen', 'ARKitScenes'
SHARE = .058                                             # K41: share of the picture under six objects in the middle host; D5 needs .10 to open without the lead
FEAT = ('step5', 'cover', 'px', 'zt', 'ratio', 'hdepth', 'row', 'relief', 'fratio', 'gap')
rd, wr = x1.rd, x1.wr
host, donor = (lambda r: (r['g'], r['scene'])), (lambda r: (r['dg'], r['dscene']))
name = lambda r: 'u_'+k2.sha(f"{r['family']}|{r['id']}")[:16]
md5 = lambda: {f: hashlib.md5(open(f'{os.path.dirname(os.path.abspath(__file__))}/{f}.py', 'rb').read()).hexdigest() for f in ('x4_travel', 'x4_supply', 'x1_size', 'x1_swap', 'train_c1', 'models')}


# ---------------------------------------------------------------- hosts and pictures

def plan(k41, pilot, tgt=None):
    """Lines of K41 with their pictures. Every place's role is derived again from the C1 lists. pilot = the host stands at a site of K1's pilot; it is built and predicted, but only reported."""
    L, O = rd(f'{k41}/places.jsonl'), {o['key']: o for o in rd(f'{k41}/cuts.jsonl') if not o['why']}; P = rd(pilot); photo, site = ({(r['family'], r[k]) for r in P} for k in ('id', 'scene')); role = {(r['g'], r['scene']): r['role'] for r in x1.c1.load(','.join(tgt or k2.TGT))}; O = {k: O[k] for k in sorted({t['obj'] for t in L})}
    bad = [r['id'] for r in [*L, *O.values()] if r['role'] != 'train' or role.get(host(r)) != 'train']+[t['id'] for t in L if host(t) == donor(t) or donor(t) != host(O[t['obj']])]
    if bad:
        raise SystemExit(f'leaked place, nothing is built: {bad[:3]}')
    assert photo and len({(t['family'], t['id'], t['rank']) for t in L}) == len(L); L = [dict(t, i=i, pilot=(t['family'], t['scene']) in site or (t['family'], t['id']) in photo, host=name(t), donor=name(O[t['obj']])) for i, t in enumerate(L)]; C = collections.Counter; n = lambda q: C(f for f, _ in {(t['family'], t['id']) for t in q}); a, b = n(L), n([t for t in L if not t['pilot']])
    print('HOSTS a family (no model number exists yet) | all | same photo as a pilot host | same site | left | pictures left'); [print(f'  {f:20s}', a[f], n([t for t in L if (f, t['id']) in photo and t['family'] == f])[f], a[f]-b[f], b[f], sum(t['family'] == f and not t['pilot'] for t in L), '' if b[f] >= EACH else f'under {EACH}: does not count') for f in sorted(a)]
    print('  all', sum(a.values()), 'left', sum(b.values()), 'on families that count', sum(v for v in b.values() if v >= EACH), '| pictures left whose DONOR stands at a pilot site (kept):', sum((O[t['obj']]['family'], O[t['obj']]['scene']) in site for t in L if not t['pilot']), 'same photo:', sum((O[t['obj']]['family'], O[t['obj']]['id']) in photo for t in L if not t['pilot']), flush=True); return L, O


def put(work, key, im, z, s=None):
    x1.save(f'{work}/pic/{key}.npz', dict(rgb=im, lt=x1.ln(z[::2, ::2]).astype(np.float32), **{k: v[::2, ::2] for k, v in (s or {}).items()}), True); return dict(key=key, arm=int(key[0]) if key[0] != 'u' else 0, hw=im.shape[:2])


def anywhere(o, q, t, z):
    """Arm 8: the patch of arm 5 (same size, same new depth), moved by whole pixels to a random place; every place that keeps it fully in the picture is equally likely. Redrawn if fewer than 30 samples are left."""
    H, W = z.shape; g = np.random.default_rng(int(k2.sha(f"k1b:{t['id']}|{t['obj']}")[:8], 16))
    for _ in range(100000):
        p = dict(t, at=(t['at'][0]+int(g.integers(-W, W)), t['at'][1]+int(g.integers(-H, H))))
        if p['at'][1] <= H-2 and k2.fits(o, t['s'], p['at'], (H, W)):
            s = sup.sets(z, o, q, p, k2.warp(q, o, t['s'], p['at'], (H, W), ())[1])
            if min(s[k][::2, ::2].sum() for k in ('inn', 'out')) >= sup.SAMPLES:
                return p
    raise SystemExit(f"no room for arm 8: {t['id']}")


def make(a):
    """All pictures that start from one photo: the untouched photo, arms 1 and 2 of its objects, arms 5 and 8 of its places."""
    work, O, T, own = a; r = (own or T)[0]; c = sup.load(r); assert r['role'] == 'train' and all(name(v) == name(r) for v in own+T); R = [put(work, name(r), *c[:2])]; same = lambda x, a: (x == c[0])[~sup.grown(a)].all()
    for o in own:
        q = dict(np.load(o['cut'])); a = k2.warp(q, o, o['own']['s'], o['own']['at'], c[1].shape, ())[1]
        for k, t, skip in ((1, o['own'], None), (2, o['copy'], sup.grown(a))):
            x, z, s = sup.picture(c, o, q, t, skip); assert same(x, k2.warp(q, o, t['s'], t['at'], c[1].shape, ())[1]); R.append(put(work, f"{k}_{o['key']}", x, z, {v: s[v] for v in ('inn', 'band', 'out')}))
    for t in T:
        o = O[t['obj']]; q = dict(np.load(o['cut'])); assert tuple(t['hw']) == c[1].shape and abs(t['f']/c[2]-1) < 1e-6
        for k, p in ((5, t), *([(8, anywhere(o, q, t, c[1]))] if t['rank'] == 1 else [])):
            x, z, s = sup.picture(c, o, q, p); assert same(x, k2.warp(q, o, p['s'], p['at'], c[1].shape, ())[1]); R.append(put(work, f"{k}_{t['i']}", x, z, s if k == 5 else {v: s[v] for v in ('inn', 'out')}))
    return R


def build(k41, pilot, work, n=16, tgt=None):
    if os.path.exists(f'{work}/pred'):
        raise SystemExit('predictions exist: the pictures stay as they are')
    L, O = plan(k41, pilot, tgt); os.makedirs(f'{work}/pic', exist_ok=True); t0 = time.time(); G = collections.defaultdict(lambda: ([], [])); [G[t['host']][0].append(t) for t in L]; [G[name(o)][1].append(o) for o in O.values()]
    with sup.pool(n) as p:
        R = [r for q in p.map(make, [(work, {t['obj']: O[t['obj']] for t in T}, T, o) for T, o in G.values()], 1) for r in q]
    wr(f'{work}/objects.jsonl', O.values()); wr(f'{work}/pairs.jsonl', L); json.dump(dict(code=md5(), pictures=len(R)), open(f'{work}/build.json', 'w')); wr(f'{work}/pics.jsonl', R); print('DONE build', len(R), 'pictures, by arm', dict(sorted(collections.Counter(r['arm'] for r in R).items())), round(time.time()-t0), 's', flush=True)


def look(work, n=16):
    """Pictures of arms 2, 5 and 8 at even steps of the lists, as the models see them: picture | pixel sets (in red, band green, foot blue) | true depth."""
    L, S = rd(f'{work}/pairs.jsonl'), []; K = [f"2_{o['key']}" for o in rd(f'{work}/objects.jsonl')], [f"5_{t['i']}" for t in L], [f"8_{t['i']}" for t in L if t['rank'] == 1]; m = [n-2*(n//3), n//3, n//3]
    for key in [q[i] for q, k in zip(K, m) for i in np.linspace(0, len(q)-1, k).astype(int)]:
        z = np.load(f'{work}/pic/{key}.npz'); im = z['rgb']; H, W = im.shape[:2]; up = lambda a: cv2.resize(a.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0; y = (im//2).astype(np.uint8)
        for k, c in (('band', (0, 90, 0)), ('foot', (0, 0, 120)), ('inn', (120, 0, 0))):
            if k in z.files:
                y[up(z[k])] += np.uint8(c)
        l = z['lt']; v = np.clip((l-np.nanpercentile(l, 2))/max(np.nanpercentile(l, 98)-np.nanpercentile(l, 2), .1), 0, 1); d = cv2.applyColorMap((np.nan_to_num(v)*255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy(); d[~np.isfinite(l)] = 0; v = cv2.resize(np.hstack([im, y, cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)]), (900, round(300*H/W)), interpolation=cv2.INTER_AREA); v = np.pad(v, ((18, max(0, 402-len(v))), (0, 0), (0, 0)))[:420]; cv2.putText(v, 'arm '+key, (4, 13), 0, .42, (255, 255, 0), 1, cv2.LINE_AA); S.append(v)
    S += [S[0]*0]*(-len(S) % 2); cv2.imwrite(f'{work}/look.jpg', np.vstack([np.hstack(S[i:i+2]) for i in range(0, len(S), 2)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85]); print(f'{work}/look.jpg'.replace(k2.U or '?', 'USER'))


# ---------------------------------------------------------------- predictions

wanted = lambda work, model: [r for r in rd(f'{work}/pics.jsonl') if model == 'moge2' or r['arm'] in OTHERS]


def run(work, model, n=10**9, net=None):
    """Depth at every second pixel, no focal given. No truth is opened here."""
    os.makedirs(f'{work}/pred/{model}', exist_ok=True); fn = lambda r: f"{work}/pred/{model}/{r['key']}.npy"; todo = [r for r in wanted(work, model) if not os.path.exists(fn(r))][:n]; G = collections.defaultdict(list); [G[tuple(r['hw'])].append(r) for r in todo]; t1 = time.time(); net = net or x1.Net(model); t0 = time.time(); k = 0; print(model, 'to do', len(todo), 'model loaded in', round(t0-t1), 's', flush=True)
    for q in G.values():
        for i in range(0, len(q), 8):
            for r, d in zip(q[i:i+8], net([np.load(f"{work}/pic/{r['key']}.npz")['rgb'] for r in q[i:i+8]])):
                x1.save(fn(r), d); k += 1
            if k % 200 < 8:
                print(model, k, len(todo), '%.3f s a picture' % ((time.time()-t0)/k), flush=True)
    print('DONE run', model, k, round(time.time()-t0), 's', '%.3f s a picture' % ((time.time()-t0)/max(k, 1)), flush=True)


def complete(work):
    """Stops if one prediction is missing."""
    no = [f"{m}/{r['key']}" for m in MODELS for r in wanted(work, m) if not os.path.exists(f"{work}/pred/{m}/{r['key']}.npy")]
    if no:
        raise SystemExit(f'{len(no)} predictions missing, nothing is read: {no[:3]}')


def res(work, model, key):
    """r = ln(prediction / truth) of one picture, and the picture's file."""
    z, p = np.load(f'{work}/pic/{key}.npz'), np.load(f'{work}/pred/{model}/{key}.npy'); assert p.shape == z['lt'].shape, key; return x1.ln(p)-z['lt'], z


def usable(a):
    """Smallest number of samples left in any set of one picture, share of its known pixels without a prediction, and arm 1's shift of *out*."""
    work, m, r = a; v, z = res(work, m, r['key']); n = min([int((np.isfinite(v) & z[k]).sum()) for k in ('inn', 'band', 'foot', 'out') if k in z.files] or [int(np.isfinite(v).sum())]); return n, float(np.isnan(v[np.isfinite(z['lt'])]).mean()), abs(x1.med(v[z['out']])-x1.med(res(work, m, r['of'])[0][z['out']])) if r['arm'] == 1 else np.nan


def check(work, n=16):
    """Nothing but completeness, sample counts and arm 1 leaves this step."""
    complete(work); own = {f"1_{o['key']}": name(o) for o in rd(f'{work}/objects.jsonl')}
    with sup.pool(n) as p:
        for m in MODELS:
            q = wanted(work, m); V = p.map(usable, [(work, m, dict(r, of=own.get(r['key']))) for r in q], 8); few = [r['key'] for r, (k, *_) in zip(q, V) if k < sup.SAMPLES]; s = np.array([b for *_, b in V if np.isfinite(b)]); print('CHECK', m, len(q), 'pictures, fewest samples in a set', min(k for k, *_ in V), 'pictures with a set under', sup.SAMPLES, few[:3] or 0, 'largest share of known pixels without a prediction', max(b for _, b, _ in V), f'| arm 1, |shift| of out: median {np.median(s):.5f} (limit .003), 90% {np.percentile(s, 90):.5f}, largest {s.max():.5f}, objects {len(s)}' if len(s) else '', flush=True)


# ---------------------------------------------------------------- medians a picture: only `score` comes here

def own_photo(a):
    """The object in its own photo: in and band for the original (arm 0) and for the copy (arm 2), and arm 1's shift."""
    work, o = a; u, k = name(o), o['key']; z1, z2 = (np.load(f'{work}/pic/{j}_{k}.npz') for j in (1, 2)); lt = np.load(f'{work}/pic/{u}.npz')['lt']; med = x1.med; g = dict(stepd=med(lt[z1['inn']])-med(lt[z1['band']]), step2=med(z2['lt'][z2['inn']])-med(z2['lt'][z2['band']]), m={})
    for m in MODELS:
        v, w = res(work, m, u)[0], res(work, m, f'2_{k}')[0]; g['m'][m] = dict(ind=med(v[z1['inn']]), bandd=med(v[z1['band']]), in2=med(w[z2['inn']]), band2=med(w[z2['band']]))
        if m == 'moge2':
            g['m'][m]['shift'] = med(res(work, m, f'1_{k}')[0][z1['out']])-med(v[z1['out']])
    return k, g


def measure(a):
    """One line of K41: truth-only facts, and the medians of r. foot0, band0, out0: the untouched host at the pixels of arm 5."""
    work, t, o, g = a; i, med = t['i'], x1.med; h, z = np.load(f"{work}/pic/{t['host']}.npz"), np.load(f'{work}/pic/5_{i}.npz'); d = np.load(f"{work}/pic/{t['donor']}.npz")['rgb']; lt, l5 = h['lt'], z['lt']; c = lambda im: np.maximum(im.reshape(-1, 3).mean(0), 1e-3); lo, hi = np.nanpercentile(l5[z['inn']], [10, 90])
    r = dict({k: t[k] for k in ('i', 'pilot', 'family', 'g', 'scene', 'id', 'role', 'rank', 'obj', 'word', 'dfam', 'dg', 'dscene', 'zt', 'za', 'cover')}, px=t['s']*o['box'][3], ratio=t['zt']/t['za'], hdepth=float(np.exp(med(lt))), row=t['at'][1]/t['hw'][0], relief=float(hi-lo), fratio=math.log(t['f']/o['f']), gap=float(abs(np.log(c(d)/c(h['rgb']))).mean()), step5=med(l5[z['inn']])-med(l5[z['band']]), step0=med(lt[z['foot']])-med(lt[z['band']]), stepd=g['stepd'], step2=g['step2'], m={})
    for m in MODELS:
        v, w = res(work, m, t['host'])[0], res(work, m, f'5_{i}')[0]; r['m'][m] = dict(g['m'][m], in5=med(w[z['inn']]), band5=med(w[z['band']]), out5=med(w[z['out']]), foot0=med(v[z['foot']]), band0=med(v[z['band']]), out0=med(v[z['out']]))
        if m == 'moge2' and t['rank'] == 1:
            w, y = res(work, m, f'8_{i}'); r['m'][m].update(in8=med(w[y['inn']]), out8=med(v[y['out']]))
    return r


# ---------------------------------------------------------------- marks

def draws(R, n):
    """Weights a picture: row 0 the plain average (within host site, sites equal, families equal), then n draws: times the host site is drawn (within host family) x times the donor place is drawn (within donor family)."""
    D = [dict(family=r['dfam'], scene=r['dscene']) for r in R]; return np.vstack([x1.weights(R), x1.draws(R, n, 0)*x1.draws(D, n, 1)/x1.weights(D)])


ci = lambda s: [float(s[0]), *map(float, np.nanpercentile(s[1:], [2.5, 97.5]))]
above = lambda c, lo: bool(c[0] >= lo and c[1] > 0)


def ranks(x, W):
    """Middle ranks of x under each row of weights (equal values share a rank)."""
    u, k = np.unique(x, return_inverse=True); G = np.zeros((len(u), len(W))); np.add.at(G, k, W.T); return (G.cumsum(0)-G/2)[k].T


def corr(x, y, W):
    w = W/W.sum(1, keepdims=True); x, y = x-(w*x).sum(1, keepdims=True), y-(w*y).sum(1, keepdims=True); return (w*x*y).sum(1)/np.sqrt((w*x*x).sum(1)*(w*y*y).sum(1)+1e-30)


def booster():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=.05, random_state=0)            # K1's trees


def trees(R, w, X, y):
    """Held-out R2. Five folds by donor place; a picture trains only if neither of its two places occurs in the tested fold, as host or as donor."""
    k = np.array([x1.fold(dict(family=r['dg'], scene=r['dscene'])) for r in R]); p, n = np.zeros(len(y)), []
    for f in range(5):
        B = {q(r) for r, a in zip(R, k == f) if a for q in (host, donor)}; t = np.array([host(r) not in B and donor(r) not in B for r in R]); assert not t[k == f].any() and not B & {q(r) for r, a in zip(R, t) if a for q in (host, donor)}; p[k == f] = booster().fit(X[t], y[t], w[t]*len(y)).predict(X[k == f]); n.append(int(t.sum()))
    return float(1-(w*(y-p)**2).sum()/(w*(y-(w*y).sum()/w.sum())**2).sum()), n


def travel(R, W):
    """r in (arm 5) on r in of the object in its untouched photo, r out of the untouched host, ln Z_T, ln Z_A, a constant a host family and a donor family."""
    g = lambda k: np.array([r['m']['moge2'][k] for r in R]); one = lambda k: [np.array([float(r[k] == f) for r in R]) for f in sorted({r[k] for r in R})]; X = np.stack([g('ind'), g('out0'), *(np.log([r[k] for r in R]) for k in ('zt', 'za')), *one('family'), *one('dfam')[1:]], 1); b = np.einsum('ni,n,tn->ti', X, g('in5'), W, optimize=True); s = (np.linalg.pinv(np.einsum('tn,ni,nj->tij', W, X, X, optimize=True), rcond=1e-10, hermitian=True) @ b[..., None])[..., 0]; return ci(s[:, 0]), ci(s[:, 1])


def marks(R, n=DRAWS):
    """All marks of Amendment 1 on the lines given. Families with fewer than 40 host photos are left out."""
    N = collections.Counter(f for f, _ in {(r['family'], r['id']) for r in R}); F = sorted(f for f in N if N[f] >= EACH); R = [r for r in R if r['family'] in F]
    if not R:
        raise SystemExit(f'no family has {EACH} hosts')
    W = draws(R, n); at = np.array([r['family'] for r in R]); g = lambda m, k: np.array([r['m'][m][k] for r in R], float); S = {k: np.array([r['step'+k] for r in R], float) for k in 'd250'}; G, Q = {}, {}; o = dict(hosts=dict(N), families=F, pictures=len(R))
    for m in MODELS:
        G[m] = {'d': g(m, 'ind')-g(m, 'bandd'), '2': g(m, 'in2')-g(m, 'band2'), '5': g(m, 'in5')-g(m, 'band5'), '0': g(m, 'foot0')-g(m, 'band0')}; Q[m] = dict(zip('d25', np.split(x1.unstep(*(np.concatenate([a[k] for k in 'd25']) for a in (G[m], S))), 3)), **{'0': x1.unstep(G[m]['0'], S['0'])})
    assert all(np.isfinite(v).all() for A in (G, Q) for a in A.values() for v in a.values()), 'a median is missing'
    fam = lambda v, k=1.: np.stack([(W*k)[:, at == f] @ v[at == f]/(W*k)[:, at == f].sum(1) for f in F], 1)                  # draws x families
    X = {j: {m: abs(A[m]['5'])-np.maximum(abs(A[m]['2']), abs(A[m]['0'])) for m in MODELS} for j, A in (('X', G), ('X_R', Q))}; size = {j: {m: {k: fam(abs(A[m][k])).mean(1) for k in 'd250'} for m in MODELS} for j, A in (('G', G), ('R', Q))}

    # not read
    sh = {r['obj']: abs(r['m']['moge2']['shift']) for r in R}; c = size['G']['moge2']; o['valid'] = dict(arm1_shift=float(np.median(list(sh.values()))), objects=len(sh), copy_minus_original=ci(c['2']-c['d'])); v = o['valid']; v['fails'] = [t for t, k in (('arm 1 shifts out by more than .003', v['arm1_shift'] <= .003), ('mean|G2| - mean|Gd| is .03 or more', v['copy_minus_original'][0] < .03)) if not k]

    # Q1
    a = {j: fam(X[j]['moge2']) for j in X}; q = o['Q1'] = {j: dict(all=ci(a[j].mean(1)), **{f: ci(a[j][:, i]) for i, f in enumerate(F)}) for j in X}; gap = np.array([r['gap'] for r in R]); near = gap <= np.median(gap); q['X_R_smaller_look_gap'] = float(np.nanmean(fam(X['X_R']['moge2'], near)[0])); c = size['R']['moge2']; q['kill_number'] = ci(c['5']-np.maximum(c['2'], c['0'])); q['families_passing'] = [f for f in F if above(q['X'][f], .03) and above(q['X_R'][f], .03)]
    ok = above(q['X']['all'], .03) and above(q['X_R']['all'], .03) and len(q['families_passing']) >= 3 and MUST in q['families_passing'] and q['X_R_smaller_look_gap'] >= .03; V = dict(Q1='PASS' if ok else 'KILL' if q['kill_number'][2] < .03 else 'not shown'); label = '' if REALF in F and q['X_R'][REALF][0] >= .03 else 'rendered photos only'; o['label'] = label

    # Q2
    P = [(MODELS[i], MODELS[j]) for i, j in ((0, 1), (0, 2), (1, 2))]; T = {(j, k, m, f): ranks(A[m][k][at == f], W[:, at == f]) for j, A in (('G', G), ('R', Q)) for k in '250' for m in MODELS for f in F}; rho = lambda j, k, p: np.mean([corr(T[j, k, p[0], f], T[j, k, p[1], f], W[:, at == f]) for f in F], 0); C = {j+k: np.stack([rho(j, k, p) for p in P]) for j, k in (('G', '5'), ('R', '5'), ('R', '2'), ('R', '0'), ('G', '2'), ('G', '0'))}; M = {k: v.mean(0) for k, v in C.items()}
    q = o['Q2'] = dict({k: ci(v) for k, v in M.items()}, R5_minus_R2=ci(M['R5']-M['R2']), R5_minus_R0=ci(M['R5']-M['R0']), across_lines={k: ci(v[:2].mean(0)) for k, v in C.items()}, inside_Uni_line={k: ci(v[2]) for k, v in C.items()}); V['Q2'] = 'PASS' if above(q['G5'], .30) and above(q['R5'], .15) and above(q['R5_minus_R2'], .10) and above(q['R5_minus_R0'], .10) else 'no PASS'

    # Q3, travel, X1.7
    Y = np.array([[r[k] for k in FEAT] for r in R], float); assert np.isfinite(Y).all(); (b, k), (s, _) = (trees(R, W[0], Y[:, :j], G['moge2']['5']) for j in (len(FEAT), 1)); o['Q3'] = dict(R2_all=b, R2_true_step_alone=s, trained_on=k); V['Q3'] = 'PASS' if b >= .10 and b-s >= .05 else 'no PASS'
    a, b = travel(R, W); o['travel'] = dict(a_A=a, a_B=b); V['Travel'] = 'YES' if above(a, .30) else 'NO' if a[0] <= .10 and a[2] < .30 else 'not shown'
    E = [r for r in R if r['rank'] == 1]; w, e = draws(E, n), np.array([r['family'] for r in E]); g8 = lambda k: np.array([r['m']['moge2'][k] for r in E]); c = np.stack([corr(g8('in8')[e == f], g8('out8')[e == f], w[:, e == f]) for f in F], 1); o['X1.7'] = dict(all=ci(c.mean(1)), pictures=len(E), **{f: ci(c[:, i]) for i, f in enumerate(F)}); V['X1.7'] = 'killed' if o['X1.7']['all'][0] < .30 else 'not killed'

    # what opens
    yes, p1 = V['Travel'] == 'YES', V['Q1'] == 'PASS'; V['D5'] = f'Travel YES, but the lead decides first: six objects cover {SHARE:.1%} of the middle host, under 10%' if yes else 'closed: only Travel YES opens it'; V['dense gap loss'] = 'kept (shape, not size)' if p1 else 'not kept'; V['swapper'] = 'waits for D5' if p1 and V['Q2'] == V['Q3'] == 'PASS' and yes else 'closed: needs Q1, Q2, Q3 and D5'
    V['all swap ideas'] = 'go on only as the lines above say' if yes or p1 else 'STOP, killed' if V['Q1'] == 'KILL' and V['Travel'] == 'NO' else 'STOP, not shown'; V = dict.fromkeys(V, 'not read: nothing opens, no repair') if v['fails'] else V; o['verdict'] = {k: x+(f' [{label}]' if label else '') for k, x in V.items()}
    o['report_only'] = dict(size={j: {m: {'d250'[i]: ci(s) for i, s in enumerate(q.values())} for m, q in A.items()} for j, A in size.items()}, X={j: {m: ci(fam(x).mean(1)) for m, x in A.items()} for j, A in X.items()}, Q2_by_family={f: float(np.mean([corr(T['R', '5', a, f], T['R', '5', b, f], W[:, at == f])[0] for a, b in P])) for f in F}); return o


MEANS = {'PASS': 'a foreign object adds depth-step error beyond the object\'s and the host\'s own. Wrong light may be the cause; never call it a size error.', 'KILL': 'an added spread above about .08 is unlikely; smaller stays possible.', 'YES': 'the size error goes with the object, not that swap training helps.'}


def show(o, b):
    """o = main (without K1's pilot hosts), b = with them, report only."""
    f = lambda c: '%6.3f [%6.3f, %6.3f]' % tuple(c) if isinstance(c, (list, tuple)) else '%6.3f' % c; two = lambda t, *k: print(f'  {t:44s}', *(f(v) if v is not None else '-' for v in [get(x, k) for x in (o, b)]), sep='   '); get = lambda x, k: x if not k else get(x[k[0]], k[1:]) if k[0] in x else None
    print(f"K1b, one look. Hosts {o['hosts']}, families that count {o['families']}, pictures {o['pictures']} | WITH K1's pilot hosts, report only: {b['hosts']}, {b['pictures']}\n  {'':44s}   main                      with pilot hosts (report only)"); print('Validity'); two('arm 1, median |shift| of out (limit .003)', 'valid', 'arm1_shift'); two('mean|G2| - mean|Gd| (limit .03)', 'valid', 'copy_minus_original'); print('Q1, MoGe-2')
    for j in ('X', 'X_R'):
        [two(f'{j} {k} (.03)', 'Q1', j, k) for k in ['all', *sorted({*o['families'], *b['families']})]]
    two('X_R, half with the smaller look gap (.03)', 'Q1', 'X_R_smaller_look_gap'); two('KILL number: upper end below .03', 'Q1', 'kill_number'); print('Q2, rank correlation, three pairs')
    [two(t, 'Q2', k) for t, k in (('G5 (.30)', 'G5'), ('R5 (.15)', 'R5'), ('R2', 'R2'), ('R0', 'R0'), ('R5 - R2 (.10)', 'R5_minus_R2'), ('R5 - R0 (.10)', 'R5_minus_R0'))]; [two(f'{t}, {k}', 'Q2', s, k) for t, s in (('MoGe-2 with a Uni model', 'across_lines'), ('inside the Uni line', 'inside_Uni_line')) for k in ('G5', 'R5')]; print('Q3'); two('R2, all ten (.10)', 'Q3', 'R2_all'); two('R2, true step alone (.05 below)', 'Q3', 'R2_true_step_alone'); print('Travel, MoGe-2'); two('a_A, the object\'s own error', 'travel', 'a_A'); two('a_B, the host\'s error', 'travel', 'a_B'); print('X1.7, arm 8'); two('correlation (.30)', 'X1.7', 'all'); print('Report only: mean size, MoGe-2')
    [two(f'mean |{j}{k}|', 'report_only', 'size', j, 'moge2', k) for j in 'GR' for k in 'd250']; [two(f'X_R {m}', 'report_only', 'X', 'X_R', m) for m in MODELS[1:]]; print('VERDICTS'+(f" (every result: {o['label']})" if o['label'] else ''), '| not read because: '+'; '.join(o['valid']['fails']) if o['valid']['fails'] else ''); [print(f'  {k:16s}', v) for k, v in o['verdict'].items()]; [print('  Meaning:', MEANS[k], ) for k in MEANS for q in ('Q1', 'Travel') if o['verdict'][q].split(' ')[0] == k]; print('  Nothing here covers photos without a visible level floor. Explanation only (D44). No second try.', flush=True)


def score(work, path, word='', n=16):
    """The one look. Nothing is printed before everything is computed and the file is written."""
    if word != 'reviewed':
        raise SystemExit("say 'reviewed' after the independent review")
    if os.path.exists(path) or os.path.exists(f'{work}/SCORED'):
        raise SystemExit('already scored: one look only')
    complete(work); L, O = rd(f'{work}/pairs.jsonl'), {o['key']: o for o in rd(f'{work}/objects.jsonl')}; B, now = json.load(open(f'{work}/build.json')), md5(); assert all(B['code'][k] == now[k] for k in ('x4_supply', 'x1_size')), 'the pictures were built with other code'
    if any(t['role'] != 'train' or host(t) == donor(t) or O[t['obj']]['role'] != 'train' or donor(t) != host(O[t['obj']]) for t in L):
        raise SystemExit('leaked place, nothing is read')
    with sup.pool(n) as p:
        own = dict(p.map(own_photo, [(work, o) for o in O.values()], 4)); R = p.map(measure, [(work, t, O[t['obj']], own[t['obj']]) for t in L], 4)
    bad = [r['i'] for r in R if not all(np.isfinite(v) for q in (r['m'].values()) for v in q.values())]
    if bad:
        raise SystemExit(f'under {sup.SAMPLES} usable samples in lines {bad[:5]}, nothing is read')
    o, b = marks([r for r in R if not r['pilot']]), marks(R); txt = json.dumps(dict(o, with_pilot_hosts_report_only=b, code=now, built_with=B['code'], date=time.strftime('%F %T %Z'), rows=R)); open(path, 'x').write(txt); open(f'{work}/SCORED', 'x').close(); show(o, b); return o


# ---------------------------------------------------------------- self test

def fake(seed=0, add=0., common=0., seen=0., far=0., flat=0., worse=0., keep='', shift=.001, step=.05, alike='', hosts=(70, 113, 11, 113, 72), only=None):
    """Lines of a made-up experiment, same shape as K41's list. Every model, photo and object has its own error; in arm 5 the object's and the host's own errors add up. add = spread of an extra error, private to a model; common = shared by the models;
    seen = extra that follows the look gap; step = spread of the object's and of the host's own step error; far = the host's, if it differs; alike = 'host' or 'object': whose own step error the three models share; flat = steps flattened alike; worse = extra error of the copy; keep = 'object' or 'photo': whose level the pasted object takes; only = families with the extra."""
    g = np.random.default_rng(seed); N = lambda s: float(g.normal(0, s)) if s else 0.; D = [(f, i) for f, k in (('ARKitScenes', 15), ('Hypersim', 90), ('MetricScenes-video', 10), ('PanoInfinigen', 80), ('TartanAirV2', 11)) for i in range(k)]; O, R = [], []
    for j in range(300):
        f, i = D[g.integers(len(D))]; za, z = float(np.exp(g.normal(1, .5))), N(step); s, s2 = (-g.uniform(.15, .6) for _ in '12'); m = {}
        for k in MODELS:
            b, e = N(.10), z if alike == 'object' else N(step); m[k] = dict(ind=b+e-flat*s, bandd=b, in2=b+e-flat*s2+N(.01)+N(worse), band2=b)
        m['moge2']['shift'] = shift*g.uniform(.9, 1.1)*g.choice([-1, 1]); O.append(dict(obj=f'o{j}', dfam=f, dg='MetricScenes' if f[0] == 'M' else f, dscene=f'{f}{i}', za=za, stepd=s, step2=s2, m=m, used=0))
    for f, n in zip(k2.FAM, hosts):
        for i in range(n):
            site = f'{f}{i//2 if f == "TartanAirV2" else i}'; z = N(far or step); H = {k: (N(.10), z if alike == 'host' else N(far or step)) for k in MODELS}; hd = float(g.normal(1, .5)); seen_ = set()
            for rank in range(1, 2+(g.random() < dict(ARKitScenes=.1, TartanAirV2=.55).get(f, .9))):
                o = next(o for o in (O[j] for j in g.permutation(300)) if o['used'] < 3 and o['dscene'] != site and o['dscene'] not in seen_); o['used'] += 1; seen_.add(o['dscene']); s, s0, gap = -g.uniform(.15, .6), -g.uniform(.15, .8), float(g.uniform(0, 1)); x = (N(common)+seen*(1.7*gap-.85))*(only is None or f in only); m = {}
                for k in MODELS:
                    h, e = H[k]; q = o['m'][k]; own = q['ind']-q['bandd']+flat*o['stepd']; a = dict(object=q['ind'], photo=h).get(keep, h+e+own-flat*s+x+N(add)*(only is None or f in only))+N(.02); m[k] = dict(q, in5=a, band5=h+N(.005), out5=h, foot0=h+e-flat*s0, band0=h, out0=h+N(.01))
                    if k == 'moge2' and rank == 1:
                        m[k].update(in8=dict(object=q['ind']).get(keep, h+N(.05)), out8=h+N(.01))
                R.append(dict({k: v for k, v in o.items() if k not in ('m', 'used')}, i=len(R), family=f, g='MetricScenes' if f[0] == 'M' else f, scene=site, id=f'{f}{i}', rank=rank, zt=o['za']*math.exp(g.uniform(-.2, .2)), step5=s, step0=s0, cover=float(g.uniform(.002, .06)), px=float(g.uniform(56, 200)), hdepth=math.exp(hd), row=float(g.uniform(.5, .9)), relief=float(g.uniform(0, .1)), fratio=N(.2), gap=gap, m=m)); R[-1]['ratio'] = R[-1]['zt']/o['za']
    return R


class Quad:
    """Stand-in for the trees in made-up data: a quadratic fit with a little shrinkage."""
    def z(self, X):
        x = (X-self.m)/self.s; return np.hstack([np.ones((len(x), 1)), x, x*x])

    def fit(self, X, y, w):
        self.m, self.s = (X.mean(0), X.std(0)+1e-9) if len(X) else (0, 1); Z = self.z(X); self.b = np.linalg.solve((Z.T*w) @ Z+3*np.eye(Z.shape[1]), (Z.T*w) @ y); return self

    def predict(self, X):
        return self.z(X) @ self.b


def test_marks():
    global booster
    try:
        booster()
    except ImportError:
        print('NO scikit-learn here: Q3 is tested with a quadratic fit in place of the trees'); booster = Quad
    s = lambda o: o['verdict']; v = lambda o, k: s(o)[k].split(' [')[0]; Z = {}
    def go(t, n=600, **k):
        o = Z[t] = marks(fake(**k), n); q = o['Q1']; print(f"  {t:44s} X {q['X']['all'][0]:6.3f} X_R {q['X_R']['all'][0]:6.3f} kill {q['kill_number'][2]:6.3f} | Q2 G5 {o['Q2']['G5'][0]:5.2f} R5 {o['Q2']['R5'][0]:5.2f} | Q3 {o['Q3']['R2_all']:5.2f} {o['Q3']['R2_true_step_alone']:5.2f} | a_A {o['travel']['a_A'][0]:5.2f} | arm 8 {o['X1.7']['all'][0]:5.2f} | "+' / '.join(v(o, k).split(':')[0] for k in ('Q1', 'Q2', 'Q3', 'Travel', 'X1.7')), o['label'], flush=True); return o
    print('made-up experiments'); o = go('added spread .20, private to a model', add=.2); assert v(o, 'Q1') == 'PASS' and v(o, 'Q2') == v(o, 'Q3') == 'no PASS' and not o['label'] and v(o, 'dense gap loss').startswith('kept') and 'MetricScenes-photo' not in o['families'] and len(o['families']) == 4 and o['hosts']['MetricScenes-photo'] == 11
    o = go('nothing added'); assert v(o, 'Q1') == 'KILL' and v(o, 'Q2') == v(o, 'Q3') == 'no PASS' and o['label'] and v(o, 'dense gap loss') == 'not kept'
    o = go('added spread .04: too large for a KILL', add=.04); assert v(o, 'Q1') == 'not shown' and o['Q1']['kill_number'][0] < .03 < o['Q1']['kill_number'][2]
    for i in range(3):
        R = fake(i, far=.15); o = marks(R, 600); [r['m'][m].update(foot0=r['m'][m]['band0']+.02*math.sin(r['i']*7+len(m))) for r in R for m in MODELS]; b = marks(R, 600); assert v(o, 'Q1') != 'PASS' and o['Q1']['X']['all'][0] < .01 and v(b, 'Q1') == 'PASS'; print(f"  far wall off by 15%, seed {i}: X {o['Q1']['X']['all'][0]:.3f} {v(o, 'Q1')}; with the old control (background against background) X {b['Q1']['X']['all'][0]:.3f} {v(b, 'Q1')}: a false pass, so the test can fail")
    o = go('added .20 shared by the models', common=.2); assert v(o, 'Q1') == v(o, 'Q2') == 'PASS' and v(o, 'Q3') == 'no PASS'; o = go('steps flattened by 70% in all models', flat=.7); assert v(o, 'Q2') == 'no PASS' and above(o['Q2']['G5'], .30) and o['Q2']['R5'][0] < .10 and v(o, 'Q1') != 'PASS'
    for a, k in (('host', 'R0'), ('object', 'R2')):
        o = go(f'the {a}\'s own error is shared by the models', alike=a, step=.12, far=.12); q = o['Q2']; assert above(q['G5'], .30) and above(q['R5'], .15) and q[k][0] > q['R5'][0] and v(o, 'Q2') == 'no PASS'
    o = go('added .20 that follows the look gap', seen=.45); assert v(o, 'Q3') == 'PASS'; o = go('error goes with the object', keep='object'); assert v(o, 'Travel') == 'YES' and abs(o['travel']['a_A'][0]-1) < .1 and v(o, 'X1.7') == 'killed' and 'lead decides' in v(o, 'D5'); full = go('error stays with the photo', keep='photo'); assert v(full, 'Travel') == 'NO' and v(full, 'X1.7') == 'not killed' and v(full, 'D5').startswith('closed')
    assert v(Z['nothing added'], 'all swap ideas').startswith('STOP') and v(full, 'all swap ideas') == ('STOP, killed' if v(full, 'Q1') == 'KILL' else 'STOP, not shown')
    for t, k in (('arm 1 shifts by .004', dict(add=.2, shift=.004)), ('the copy is much worse than the original', dict(add=.2, worse=.12))):
        o = go(t, **k); assert len(o['valid']['fails']) == 1 and all(x.startswith('not read') for x in s(o).values())
    o = go('no effect in PanoInfinigen', add=.2, only=('ARKitScenes', 'Hypersim', 'TartanAirV2')); assert len(o['Q1']['families_passing']) == 3 and v(o, 'Q1') == 'not shown' and above(o['Q1']['X']['all'], .03); o = go('no effect in ARKitScenes', add=.2, only=('PanoInfinigen', 'Hypersim', 'TartanAirV2')); assert v(o, 'Q1') == 'PASS' and o['label'] == 'rendered photos only' and all(x.endswith('[rendered photos only]') for x in s(o).values())
    o = go('39 ARKitScenes hosts', add=.2, hosts=(39, 113, 11, 113, 72)); assert o['families'] == ['Hypersim', 'PanoInfinigen', 'TartanAirV2'] and o['label'] and v(o, 'Q1') == 'PASS'; o = go('40 ARKitScenes hosts', add=.2, hosts=(40, 113, 11, 113, 72)); assert len(o['families']) == 4 and not o['label']
    got = set()                                          # so much noise that the point says YES or NO but the interval does not
    for i in range(12):
        R, h = fake(i, keep='photo'), np.random.default_rng(i); [r['m']['moge2'].update(in5=r['m']['moge2']['in5']+h.normal(0, .9)) for r in R]; o = marks(R, 200); a = o['travel']['a_A']; k = 'low' if a[0] <= .10 and a[2] >= .30 else 'high' if a[0] >= .30 and a[1] <= 0 else ''; assert not k or v(o, 'Travel') == 'not shown'; got.add(k)
    assert {'low', 'high'} <= got
    # an effect that sits only in the pictures with the larger look gap must not pass
    R = fake(add=.35); m = np.median([r['gap'] for r in R if r['family'] != 'MetricScenes-photo']); [r['m'][k].update(in5=r['m'][k]['band5']+r['m'][k]['ind']-r['m'][k]['bandd']) for r in R if r['gap'] <= m for k in MODELS]; o = marks(R, 600); assert v(o, 'Q1') == 'not shown' and above(o['Q1']['X']['all'], .03) and o['Q1']['X_R_smaller_look_gap'] < .03
    # plain recomputation without the code above
    from scipy.stats import rankdata
    R = fake(3, add=.1, common=.1); o = marks(R, 100); q = [r for r in R if r['family'] != 'MetricScenes-photo']; G = lambda r: [r['m']['moge2'][a]-r['m']['moge2'][b] for a, b in (('in5', 'band5'), ('in2', 'band2'), ('foot0', 'band0'))]; X = {}; [X.setdefault(r['family'], {}).setdefault(r['scene'], []).append(abs(G(r)[0])-max(abs(G(r)[1]), abs(G(r)[2]))) for r in q]; assert abs(np.mean([np.mean([np.mean(x) for x in f.values()]) for f in X.values()])-o['Q1']['X']['all'][0]) < 1e-12
    w = np.sqrt(x1.weights(q)); m = lambda k: np.array([r['m']['moge2'][k] for r in q]); Z = np.stack([m('ind'), m('out0'), *(np.log([r[k] for r in q]) for k in ('zt', 'za')), *(np.array([float(r[k] == f) for r in q]) for k in ('family', 'dfam') for f in sorted({r[k] for r in q}))], 1); a = np.linalg.lstsq(Z*w[:, None], m('in5')*w, rcond=None)[0]; assert abs(a[0]-o['travel']['a_A'][0]) < 1e-6 and abs(a[1]-o['travel']['a_B'][0]) < 1e-6
    E = [dict(r, a=r['m']['moge2']['in8'], b=r['m']['moge2']['out8']) for r in q if r['rank'] == 1]; assert abs(x1.corr(E, 'a', 'b')[0][0]-o['X1.7']['all'][0]) < 1e-3 and len(E) == o['X1.7']['pictures']
    W = draws(q, 2000)[1:]/x1.weights(q); c = np.corrcoef(W[:, :150].T); a, b = (np.array([[f(r) == f(s) for s in q[:150]] for r in q[:150]]) for f in (host, donor)); assert abs(c[a & ~b].mean()-1/3) < .05 and abs(c[b & ~a].mean()-1/3) < .05 and abs(c[~a & ~b].mean()) < .02          # a picture is drawn (host site drawn) x (donor place drawn) times
    x = np.array([3., 1, 1, 5, 2]); k = [2, 1, 1, 3, 0]; assert np.allclose(ranks(x, np.array([k, [1]*5], float))[1]+.5, rankdata(x)) and np.allclose(np.repeat(ranks(x, np.array([k], float))[0], k)+.5, rankdata(np.repeat(x, k))); w = marks(fake(4, common=.15), 400)['Q1']['X']['all']; b = [marks(fake(100+i, common=.15), 2)['Q1']['X']['all'][0] for i in range(40)]; print(f'  spread of X over 40 made-up experiments {np.std(b):.4f}, half width of the interval / 1.96 = {(w[2]-w[1])/3.92:.4f}'); assert .7 < (w[2]-w[1])/3.92/np.std(b) < 1.6; print('marks ok', flush=True); return o


def test_path(work, n):
    """K41's made-up rooms through every step. Boards are red, so the planted errors can be laid down without the pixel sets: one for floor, one for the far wall, one for boards, a photo and model."""
    global EACH, booster
    import shutil
    sup.test_path(f'{work}/rooms', n); k41, tgt = f'{work}/rooms/k41{n}', [f'{work}/rooms/c1']; L, O = rd(f'{k41}/places.jsonl'), {o['key']: o for o in rd(f'{k41}/cuts.jsonl')}; [t.update(s=t['f']/O[t['obj']]['f']*t['za']/t['zt']) for t in L]; wr(f'{k41}/places.jsonl', L); r = L[0]; wr(f'{work}/pilot.jsonl', [dict(family=r['family'], scene=r['scene'], id='another photo of the site')]); W = f'{work}/k1b'; stop = lambda f: _stop(f); role = {(r['g'], r['scene']): r['role'] for r in x1.c1.load(tgt[0])}
    gate = next(s for (g, s), v in role.items() if v == 'gate' and g == r['g'])
    for bad in (dict(scene=gate), dict(scene=r['dscene'], g=r['dg']), dict(role='gate')):
        shutil.rmtree(f'{work}/leak', ignore_errors=True); shutil.copytree(k41, f'{work}/leak'); wr(f'{work}/leak/places.jsonl', [dict(r, **bad)]+L[1:]); assert 'leaked' in stop(lambda: build(f'{work}/leak', f'{work}/pilot.jsonl', W, n, tgt)) and not os.path.exists(f'{W}/pic')
    build(k41, f'{work}/pilot.jsonl', W, n, tgt); look(W); L = rd(f'{W}/pairs.jsonl'); assert [t['i'] for t in L if t['pilot']] == [t['i'] for t in L if (t['family'], t['scene']) == (r['family'], r['scene'])] != []; P = rd(f'{W}/pics.jsonl'); of = {**{f"{k}_{o['key']}": name(o) for o in O.values() if not o['why'] for k in (1, 2)}, **{f"{k}_{t['i']}": t['host'] for t in L for k in (5, 8)}}; E = {}
    E = {(m, p['key']): x1.rng(m, p['key']).normal(0, .1, 3) for m in MODELS for p in P}; [E.update({(m, k): np.r_[E[m, u][:2]+dict(zip('1258', (.001, .02, .01, .01)))[k[0]], E[m, k][2]]}) for (m, k) in list(E) for u in [of.get(k)] if u]
    for m in MODELS:
        os.makedirs(f'{W}/pred/{m}', exist_ok=True)
        for p in wanted(W, m):
            z = np.load(f"{W}/pic/{p['key']}.npz"); u = np.load(f"{W}/pic/{of.get(p['key'], p['key'])}.npz"); red, old = ((im[..., 0] > 170) & (im[..., 1] < 85) for im in (z['rgb'][::2, ::2].astype(int), u['rgb'][::2, ::2].astype(int))); old &= z['lt'] == u['lt']; a, b, c = E[m, p['key']]; far = z['lt'] > math.log(7.9)
            x1.save(f"{W}/pred/{m}/{p['key']}.npy", np.exp(z['lt']+np.where(old, a+(E[m, of.get(p['key'], p['key'])] @ [-1, 0, 1]), np.where(red, c, np.where(far, b, a)))).astype(np.float32))            # a board that was there before keeps the photo's error; the whole of arm 5 and 8 is off by .01 more, of arm 2 by .02
    assert 'predictions exist' in stop(lambda: build(k41, f'{work}/pilot.jsonl', W, n, tgt)); gone = f"{W}/pred/unik3d/5_{L[1]['i']}.npy"; os.rename(gone, gone+'x'); assert all('missing' in stop(f) for f in (lambda: check(W, n), lambda: score(W, f'{work}/r.json', 'reviewed', n))) and not os.path.exists(f'{work}/r.json'); os.rename(gone+'x', gone); check(W, n)
    keep, EACH, booster = EACH, 1, Quad; assert 'review' in stop(lambda: score(W, f'{work}/r.json', '', n)) and not os.path.exists(f'{work}/r.json')
    with np.errstate(all='ignore'):                      # draws without a photo of a family happen only in this tiny tree
        score(W, f'{work}/r.json', 'reviewed', n)
    assert 'one look' in stop(lambda: score(W, f'{work}/r.json', 'reviewed', n)) and 'one look' in stop(lambda: score(W, f'{work}/other.json', 'reviewed', n)); EACH = keep; J = json.load(open(f'{work}/r.json')); w, wall, own = 0, 0, {name(o) for o in O.values() if not o['why']}; assert J['pictures'] == sum(not t['pilot'] for t in L) and J['with_pilot_hosts_report_only']['pictures'] == len(L) == len(J['rows'])
    for r, t in zip(J['rows'], L):
        for m, q in r['m'].items():
            h, d, o = E[m, t['host']], E[m, t['donor']], t['obj']; b = [h[1] if r['step0'] < math.log(t['zt']/7.9) else None]; w = max(w, abs(q['in5']-E[m, f"5_{t['i']}"][2]), abs(q['ind']-d[2]), abs(q['in2']-E[m, f'2_{o}'][2]), abs(q['foot0']-h[0]), abs(q['band0']+.01-q['band5']), abs(q['out0']+.01-q['out5']), min(abs(q['band2']-d[i]-.02) for i in (0, 1)), min(abs(q['bandd']-d[i]) for i in (0, 1)), min(abs(q['band0']-h[i]) for i in (0, 1, 2)), min(abs(q['out0']-h[i]) for i in (0, 1)), abs(q['band0']-b[0]) if b[0] is not None and t['host'] not in own else 0, abs(q['in8']-E[m, f"8_{t['i']}"][2]) if 'in8' in q else 0, abs(q['shift']-.001) if 'shift' in q else 0); wall += b[0] is not None
        assert abs(r['ratio']-t['zt']/t['za']) < 1e-9 and 0 <= r['gap'] < .5 and abs(r['px']-.9*t['f']/t['zt']) < 3
    print('whole path: lines', len(L), 'errors put in and read back differ by at most %.5f' % w, '| bands on the far wall', wall); assert w < .003 and wall
    # the judge's case in pictures: the host is right on the floor and 15% off on the far wall, the object is right everywhere
    [E.update({(m, k): np.array([0, .15 if k[0] in 'u58' else 0, 0])}) for (m, k) in list(E)]; X = []
    for t in L:
        if t['host'] in own:
            continue
        z, h = np.load(f"{W}/pic/5_{t['i']}.npz"), np.load(f"{W}/pic/{t['host']}.npz"); f = lambda z: np.where(z['lt'] > math.log(7.9), .15, 0.); med = x1.med; G5, G0 = med(f(z)[z['inn']])-med(f(z)[z['band']]), med(f(h)[z['foot']])-med(f(h)[z['band']]); X.append((abs(G5), abs(G0)))
    assert X and max(a for a, _ in X) > .14 and all(a <= b+1e-9 for a, b in X); print(f'far wall off by 15% in pictures: |G5| up to {max(a for a, _ in X):.2f}, never above |G0|, on {len(X)} lines', flush=True)


def _stop(f):
    try:
        f()
    except SystemExit as e:
        return str(e)
    raise AssertionError('should have stopped')


def selftest(work, n=1):
    import shutil
    work = f'{work}/x4_travel_selftest'; shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    if n == 1:
        k2.mp = type('S', (), dict(Pool=staticmethod(lambda n=1: sup.Serial())))
    test_marks(); test_path(work, n); print('SELF TEST OK'); return 0


def main(argc, *argv):
    cv2.setNumThreads(1); c, a = argv[1] if argc > 1 else '', argv[2:]
    if c == 'hosts' and len(a) == 2:
        plan(*a)
    elif c == 'build' and len(a) in (3, 4):
        build(*a[:3], *map(int, a[3:]))
    elif c in ('look', 'check') and len(a) in (1, 2):
        dict(look=look, check=check)[c](a[0], *map(int, a[1:]))
    elif c == 'run' and len(a) in (2, 3) and a[1] in MODELS:
        run(*a[:2], *map(int, a[2:]))
    elif c == 'score' and len(a) in (2, 3, 4):
        score(*a[:3], *map(int, a[3:]))
    elif c == 'selftest' and len(a) in (1, 2):
        return selftest(a[0], *map(int, a[1:]))
    else:
        print(__doc__); return 2
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
