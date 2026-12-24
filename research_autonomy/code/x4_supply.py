"""K41, a count: how many photos can take a cut-out object from another photo without breaking a depth rule? Rules: experiments/X4/K41/AMENDMENT_1.md, open choices and commands: NOTES.md there.
Only photos and measured or rendered depth are read. No depth model is loaded. The C1 filter (train_c1.load) reads MoGe-2's stored error of the training frames to drop bad ones; it is used for nothing else and never printed. Objects: x1_size.test; geometry of the paste: x1_size.

usage: python x4_supply.py search <K2 dir> <work dir>              (GPU, resumable) K2's detector on the training frames of three families that K2 did not search
       python x4_supply.py place <K2 dir> <work dir> [processes]   (CPU, once) second copies, hosts, places -> cuts.jsonl, hosts.jsonl, places.jsonl, cut/*.npz, look.jpg
       python x4_supply.py count <work dir> <result json>          the printed tables and the PASS rule
       python x4_supply.py selftest <scratch dir> [processes]      made-up rooms with known answers; 1 process = the light version
For K1b: `load(line)` opens the photo of any line, `picture` draws an object into it (a line of places.jsonl, or `own` / `copy` of a line of cuts.jsonl) and returns picture, true depth and the pixel sets."""
import collections
import json
import math
import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np

import x1_size as k2

SEARCH, REAL = ('ARKitScenes', 'Hypersim', 'PanoInfinigen'), {'ARKitScenes', 'MetricScenes-photo', 'MetricScenes-video'}
HOSTS, EACH, FAMS, MUST = 240, 40, 3, 'PanoInfinigen'                                                  # the PASS rule
CAP, SITE, USES, SIX, TRY = 120, {'TartanAirV2': 2}, 3, 6, 60                                          # hosts a family, hosts a site (else 1), uses an object, objects in the share count, places tried an object and host
STEP, SAMPLES, GAP, BAND, FOOT = .15, 30, 7, 42, .05                                                   # ln; known samples a pixel set, at every second pixel; px; px; share of Z_T
K2SIZE = 3945, 468                                                                                     # photos searched and objects kept by K2 (its NOTES.md)
WHY = ('no floor point at the right depth, row, slope and size', 'not fully inside', 'too close to another object', 'host depth unknown', 'something nearer', 'depth step too small', 'a pixel set too small', 'hardly visible')
B = {}                                                                                                 # shared with forked workers
rd = lambda p: [json.loads(x) for x in open(p)]
home = lambda r: (r['g'], r['scene'])
grown = lambda a: cv2.dilate((a > 0).astype(np.uint8), np.ones((2*GAP+1,)*2, np.uint8)) > 0          # the object and 7 px around it
quart = lambda x: [round(float(v), 3) for v in np.percentile(x, [25, 50, 75])] if len(x) else None


def wr(p, R):
    open(p+'.tmp', 'w').writelines(json.dumps(r)+'\n' for r in R); os.replace(p+'.tmp', p)


class Serial:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def map(self, f, L, c=1):
        return [f(x) for x in L]
    imap = map


def pool(n):
    return mp.get_context('fork').Pool(n) if n > 1 else Serial()


# ---------------------------------------------------------------- search

def known(old, size=K2SIZE):
    """Photos searched and objects kept by K2. Stops if this is not K2's full work folder."""
    D, O = ([dict(r, dir=old) for r in rd(f'{old}/{k}.jsonl')] for k in ('donors', 'objects')); assert (len(D), len(O)) == size and all(os.path.exists(r['cand']) for r in D), ('not the K2 folder', old, len(D), len(O)); return D, O


def search(old, work, find=None, A=None, size=K2SIZE):
    A = A or k2.frames(old); done = {(r['family'], r['id']) for r in known(old, size)[0]}; D = [dict(r, words='all') for f in SEARCH for r in A.get(f, []) if (f, r['id']) not in done]
    with pool(1 if find else 4) as p:
        k = p.map(k2.big, D, 8)
    n = collections.Counter((r['family'], 'to search' if b else 'too small for the canvas') for r, b in zip(D, k)); print('not searched by K2', {' '.join(a): v for a, v in n.items()}, flush=True); k2.detect(work, find, [r for r, b in zip(D, k) if b])


# ---------------------------------------------------------------- placing

def load(r):
    return k2.canvas(*k2.read(r))


def sets(z, o, q, t, a, skip=None):
    """K1b's pixel sets on a canvas with measured depth z. t: foot point `at`, scale `s`, floor depth `zt`; a: cover of the object; skip: the original object (`grown`), left out of the band."""
    (x, y), h, k = t['at'], t['s']*o['box'][3], z > 0; D = cv2.distanceTransform((a <= 0).astype(np.uint8), cv2.DIST_C, 3); Y, X = np.mgrid[:z.shape[0], :z.shape[1]]+.5
    return dict(inn=k2.warp(dict(m=q['core'], z=q['z']), o, t['s'], t['at'], z.shape, ())[1] > .99, band=k & (D > GAP) & (D <= BAND) & (Y < y-.2*h) & (~skip if skip is not None else True), foot=k & (np.hypot(X-x, Y-y) <= BAND) & (abs(z/t['zt']-1) <= FOOT), out=k & (D > GAP))


def picture(c, o, q, t, skip=None):
    """Picture, true depth (0 = unknown) and pixel sets of object o with arrays q at place t of canvas c. New depth = own depth + Z_T - Z_A."""
    (x,), a, y = k2.warp(q, o, t['s'], t['at'], c[1].shape); return k2.paste(c[0], x, a), np.where(a > .5, np.where(y > 0, y+t['zt']-o['z'], 0), c[1]), sets(c[1], o, q, t, a, skip)


def check(c, o, q, t, need, block=None):
    """All rules at one place, cheap ones first. Returns the finished place, or the index in WHY of the rule that refuses it."""
    im, z = c[:2]
    if not k2.fits(o, t['s'], t['at'], z.shape):
        return 1
    _, a, y = k2.warp(q, o, t['s'], t['at'], z.shape, ())
    if block is not None and (block & (a > 0)).any():
        return 2
    m = (a > .5) & (y > 0); y = y+t['zt']-o['z']; u = m & (z > 0); up = u & (np.arange(len(z))[:, None]+.5 < t['at'][1]-.2*t['s']*o['box'][3])
    if u.sum() < .5*m.sum():
        return 3
    if (z[u] < (1-k2.NEAR)*y[u]).mean() > .01:
        return 4
    step = float(np.median(np.log(z[up]/y[up]))) if up.any() else 0.
    if step < STEP:
        return 5
    s = sets(z, o, q, t, a, block); n = {k: int(s[k][::2, ::2].sum()) for k in need}
    if min(n.values()) < SAMPLES:
        return 6
    e = abs(picture(c, o, q, t)[0].astype(int)-im).mean(-1); e = float(e[e > 0].mean()) if e.any() else 0.
    return 7 if e < k2.SEEN else dict(t, step=step, cover=float(m.mean()), contrast=round(e, 1), n=n)


def spot(c, P, o, q, seed, tries=TRY, block=None, need=('inn', 'band', 'foot', 'out')):
    """First valid place in random order among the level floor points P (x1_size.grid), or the furthest rule that any place reached."""
    f, H = c[2], len(c[1]); s = f/o['f']*o['z']/P[:, 2]; best = 0
    k = (abs(np.degrees(np.arctan((P[:, 1]-H/2)/f))-o['row']) <= k2.ROW) & (abs(np.log(P[:, 2]/o['z'])) <= k2.DZ) & (P[:, 3:]@np.array(o['n']) >= math.cos(math.radians(k2.TILT))) & (s <= 1) & (s*o['box'][3] >= k2.MINHOST*H)
    for i in np.random.default_rng(int(k2.sha('k41:'+seed)[:8], 16)).permutation(np.nonzero(k)[0])[:tries]:
        t = check(c, o, q, dict(at=(float(P[i, 0]), float(P[i, 1])), s=float(s[i]), zt=float(P[i, 2])), need, block)
        if isinstance(t, dict):
            return t
        best = max(best, t)
    return WHY[best]


def cut(o):
    """One object that passed K2's rule. Its depth is read in the shrunken mask only; other mask pixels take the nearest value from there. `own` = its place in its own photo, `copy` = the second copy; `why` = refusal."""
    q = dict(np.load(f"{o['dir']}/obj/{o['key']}.npz")); im, d, cam = k2.read(o); c = k2.canvas(im, d, cam); (x, y), (h, w) = o['off'], q['m'].shape; i = max(3, round(.015*o['box'][3])); core = (cv2.erode(q['m'].astype(np.uint8), np.ones((2*i+1,)*2, np.uint8)) > 0) & (d[y:y+h, x:x+w] > 0)
    if c is None or core.sum() < SAMPLES:
        return dict(o, why='photo too small for the canvas' if c is None else WHY[6])
    lab = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]; v = np.zeros(lab.max()+1, np.float32); v[lab[core]] = q['z'][core]; q = dict(rgb=q['rgb'], m=q['m'], core=core, z=np.where(q['m'], v[lab], 0))
    t = dict(at=((o['x']-c[4][0])*c[3], (o['y']-c[4][1])*c[3]), s=c[3], zt=o['z']); hw = c[1].shape
    if not k2.fits(o, t['s'], t['at'], hw) or t['at'][1] > hw[0]:
        return dict(o, why='cut by the canvas in its own photo')
    a = k2.warp(q, o, t['s'], t['at'], hw, ())[1]; s = sets(c[1], o, q, t, a); need = ('inn', 'band', 'out')
    if min(s[k][::2, ::2].sum() for k in need) < SAMPLES:
        return dict(o, why=WHY[6]+' around the original')
    g = spot(c, k2.grid(c[1], c[2]), o, q, o['key'], None, grown(a), need)
    if isinstance(g, str):
        return dict(o, why='no second copy: '+g)
    p = f"{B['work']}/cut/{o['key']}.npz"; np.savez_compressed(p, **q); return dict(o, why='', own=t, copy=g, cut=p)


def once(O):
    """One object in two frames of a place counts once: K2's test (same word, heights within 5%), over both searches, among the objects that have a second copy."""
    G = collections.defaultdict(list)
    for o in O:
        if not o['why']:
            s = G[o['word'], home(o)]; o['why'] = 'seen in another frame' if any(abs(math.log(o['H']/h)) < .05 and i != o['id'] for i, h in s) else ''; s.append((o['id'], o['H']))
    return O


def host(r):
    """All objects that can stand in this photo: photo, refusal, key -> place, facts of the photo."""
    r, c, P = k2.prep(r)
    if c is None or not len(P):
        return r, 'photo too small for the canvas' if c is None else 'no level floor', {}, {}
    T, far = {}, set()
    for o in B['O']:
        if (o['family'] in REAL) == (r['family'] in REAL) and home(o) != home(r):
            t = spot(c, P, o, B['Q'][o['key']], f"{r['id']}|{o['key']}"); (T.update({o['key']: t}) if isinstance(t, dict) else far.add(t))
    return r, '' if T else 'no object fits: '+max(far, key=WHY.index, default='none of this kind'), T, dict(f=c[2], hw=c[1].shape, fit=len(T), level=len(P), floor=float(np.median(P[:, 2])), row=float(np.median(np.degrees(np.arctan((P[:, 1]-len(c[1])/2)/c[2])))))


def stream(p, R, f, got):
    """Photos of family f in K1's hash order, 32 at a time; full sites are skipped before any work is done."""
    R = sorted(R, key=lambda r: k2.sha('x1:'+r['id']))
    for i in range(0, len(R), 32):
        yield from p.map(host, [r for r in R[i:i+32] if got[f, r['scene']] < SITE.get(f, 1)], 1)


def deal(S, O, got):
    """Families in turn: each takes its next photo in which an object fits. After that every host, in the same order, gets a second object from another place. Choice as in K2: rarest word so far, least used object, hash."""
    used, n, tried, H, live = collections.Counter(), collections.Counter(), [], [], list(S); O = {o['key']: o for o in O}
    def pick(r, T, ban=()):
        k = min((k for k in T if used[k] < USES and home(O[k]) not in ban), key=lambda k: (used['word', O[k]['word']], used[k], k2.sha(f"x1:{r['id']}|{k}")), default=None); used.update([k, ('word', O[k]['word'])] if k else []); return k
    while live:
        for f in list(live):
            for r, why, T, x in S[f]:
                if got[f, r['scene']] >= SITE.get(f, 1):
                    continue
                k = pick(r, T); tried.append(dict(family=f, scene=r['scene'], id=r['id'], why=why or ('' if k else 'every fitting object used up'), **x))
                if k:
                    got[f, r['scene']] += 1; n[f] += 1; H.append((r, T, [k], tried[-1])); break
            else:
                live.remove(f); continue
            if n[f] == CAP:
                live.remove(f)
    for r, T, K, _ in H:
        K += [k for k in [pick(r, T, {home(O[K[0]])})] if k]
    return tried, H


def six(a):
    """Up to six objects in one host, the listed one first, 7 px apart, each from another place, no use limit. Returns their number and their share of the picture."""
    r, T, first = a; _, c, P = k2.prep(r); O = {o['key']: o for o in B['O']}; block, seen, share = np.zeros(c[1].shape, bool), set(), 0.
    for k in [first]+sorted(set(T)-{first}, key=lambda k: k2.sha(f"x1:{r['id']}|{k}")):
        if len(seen) == SIX or home(O[k]) in seen:
            continue
        t = spot(c, P, O[k], B['Q'][k], f"{r['id']}|{k}", TRY, block)
        if isinstance(t, dict):
            block |= grown(k2.warp(B['Q'][k], O[k], t['s'], t['at'], c[1].shape, ())[1]); seen.add(home(O[k])); share += t['cover']
    return len(seen), share


def place(old, work, n=16, A=None, size=K2SIZE):
    if os.path.exists(f'{work}/places.jsonl'):
        raise SystemExit('already placed: once only')
    D, O = known(old, size); assert all(os.path.exists(r['cand']) for r in rd(f'{work}/donors.jsonl')), 'search not finished'; A = A or k2.frames(old); t0 = time.time(); os.makedirs(f'{work}/cut', exist_ok=True); B['work'] = work; k2.objects(work, n); O += [dict(o, dir=work) for o in rd(f'{work}/objects.jsonl')]
    with pool(n) as p:
        O = once(p.map(cut, O, 1))
    wr(f'{work}/cuts.jsonl', O); B['O'] = [o for o in O if not o['why']]; B['Q'] = {o['key']: dict(np.load(o['cut'])) for o in B['O']}; print('objects', len(O), 'usable', len(B['O']), round(time.time()-t0), 's', flush=True); got = collections.Counter()
    with pool(n) as p:
        tried, H = deal({f: stream(p, A.get(f, []), f, got) for f in k2.FAM}, B['O'], got); print('photos tried', len(tried), 'hosts', len(H), round(time.time()-t0), 's', flush=True)
        for (*_, x), v in zip(H, p.map(six, [(r, list(T), K[0]) for r, T, K, _ in H], 1)):
            x['six'] = v
    G = {o['key']: o for o in O}; L = [dict(T[k], rank=j+1, obj=k, word=G[k]['word'], za=G[k]['z'], dfam=G[k]['family'], dg=G[k]['g'], dscene=G[k]['scene'], f=x['f'], hw=x['hw'], **{a: r[a] for a in ('family', 'g', 'scene', 'id', 'role', 'p')}) for r, T, K, x in H for j, k in enumerate(K)]
    wr(f'{work}/hosts.jsonl', tried); wr(f'{work}/places.jsonl', L); look(work, G, L); print('DONE place', len(L), 'pictures', round(time.time()-t0), 's', flush=True)


def look(work, G, L, n=24):
    """Contact sheet for the eye: untouched host, picture, and the picture with the band and foot pixels in green."""
    S = []
    for i in sorted(set(np.linspace(0, len(L)-1, min(n, len(L))).astype(int))):
        t = L[i]; c = load(t); x, _, s = picture(c, G[t['obj']], dict(np.load(G[t['obj']]['cut'])), t); y = np.where((s['band'] | s['foot'])[..., None], x//2+[0, 64, 0], x).astype(np.uint8); v = cv2.resize(np.hstack([c[0], x, y]), (900, round(300*len(x)/x.shape[1])), interpolation=cv2.INTER_AREA); v = np.pad(v, ((18, 440-18-min(len(v), 422)), (0, 0), (0, 0)))[:440]; cv2.putText(v, f"{t['family']} <- {t['dfam']} {t['word']} {t['za']:.2f} to {t['zt']:.2f} m, step {t['step']:.2f} | host | picture | band and foot", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 0), 1, cv2.LINE_AA); S.append(v)
    if S:
        S += [S[0]*0]*(-len(S) % 3); cv2.imwrite(f'{work}/look.jpg', np.vstack([np.hstack(S[i:i+3]) for i in range(0, len(S), 3)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- count

def verdict(n):
    return 'PASS' if sum(n.values()) >= HOSTS and n[MUST] >= EACH and sum(v >= EACH for v in n.values()) >= FAMS else 'STOP: no supply. X4.4 and X1.1 end'


def count(work, path):
    H, O, L = (rd(f'{work}/{k}.jsonl') for k in ('hosts', 'cuts', 'places')); C = collections.Counter; first = [t for t in L if t['rank'] == 1]; n = C(t['family'] for t in first); at = lambda t: (t['family'], t['id']); two = {at(t): t for t in L if t['rank'] == 2}; use = C(t['obj'] for t in L); ok = {o['key']: o for o in O if not o['why']}
    # the list is checked again here, without the code that made it
    assert all(t['role'] == 'train' and home(t) != (t['dg'], t['dscene']) and (t['family'] in REAL) == (t['dfam'] in REAL) and ok[t['obj']]['role'] == 'train' for t in L), 'role, place or kind'
    assert max(use.values(), default=0) <= USES and max(n.values(), default=0) <= CAP and all(v <= SITE.get(f, 1) for (f, _), v in C((t['family'], t['scene']) for t in first).items()), 'uses, cap or site'
    assert all(t['s'] <= 1 and abs(math.log(t['zt']/t['za'])) <= .2 and t['step'] >= .15 and min(t['n'].values()) >= 30 for t in L), 'placing rule'
    assert len({at(t) for t in first}) == len(first) == sum(not h['why'] for h in H) and all((t['dg'], t['dscene']) != (two[at(t)]['dg'], two[at(t)]['dscene']) for t in first if at(t) in two), 'one object, then one from another place'
    R = dict(verdict=verdict(n), hosts=dict(n), total=len(first), with_second=dict(C(t['family'] for t in two.values())), pictures=len(L), objects={}, refusals={}, floor={}, share={}, uses=dict(C(use.values())), unused=len(ok)-len(use), donors={}); print('OBJECTS that passed K2\'s rule, by family of their photo')
    for f in sorted({o['family'] for o in O}):
        q = [o for o in O if o['family'] == f]; R['objects'][f] = dict(passed=len(q), usable=sum(not o['why'] for o in q), words=dict(C(o['word'] for o in q if not o['why'])), refused=dict(C(o['why'] for o in q if o['why']).most_common())); print(f'  {f:20s}', R['objects'][f])
    print('PHOTOS tried as hosts')
    for f in k2.FAM:
        q = [h for h in H if h['family'] == f]; R['refusals'][f] = dict(C(h['why'] for h in q if h['why']).most_common()); print(f"  {f:20s} tried {len(q)} on {len({h['scene'] for h in q})} sites, hosts {n[f]}, with a second object {R['with_second'].get(f, 0)}, refused", R['refusals'][f])
    print('FLOOR of a photo (median over its level floor points), quartiles over photos: depth in m, viewing row in degrees below the optical axis')
    for f in k2.FAM:
        R['floor'][f] = {k: dict(photos=len(q), depth=quart([h['floor'] for h in q]), row=quart([h['row'] for h in q])) for k, q in ((k, [h for h in H if h['family'] == f and 'floor' in h and bool(h['why']) == w]) for k, w in (('with object', False), ('without', True)))}; print(f'  {f:20s}', R['floor'][f])
    print(f'SHARE of the picture under up to {SIX} objects in one host')
    for f in ['all', *k2.FAM]:
        q = [h['six'] for h in H if not h['why'] and f in ('all', h['family'])]; s = [b for _, b in q]; R['share'][f] = dict(hosts=len(q), quartiles=quart(s), at_least_10_percent=round(float(np.mean([b >= .1 for b in s])), 3) if s else None, objects_a_host=dict(sorted(C(a for a, _ in q).items()))); print(f'  {f:20s}', R['share'][f])
    R['donors'] = {f"{a} <- {b}": v for (a, b), v in sorted(C((t['family'], t['dfam']) for t in L).items())}; print('PICTURES', len(L), R['donors'], '| objects by number of uses', R['uses'], 'never used', R['unused'])
    json.dump(R, open(path, 'w'), indent=1); print('VERDICT', R['verdict'], '| hosts', len(first), dict(n), '' if n['ARKitScenes'] >= EACH else f'| under {EACH} ARKitScenes hosts: every K1b result is labelled "rendered photos only"'); return R


# ---------------------------------------------------------------- self test

def room(boards=(), D=8., f=400., hw=(560, 420), seed=0, floor=True):
    """Level camera 1.4 m above a floor, wall at D metres, upright boards (x in px, distance, height, colour). Picture, depth, one mask a board."""
    H, W = hw; Y, X = np.mgrid[:H, :W]+.5; y = (Y-H/2)/f; z = np.where(y > 1e-6, np.minimum(1.4/np.maximum(y, 1e-6), D), D) if floor else np.full(hw, D); im = np.random.default_rng(seed).normal(110, 8, (H, W, 3)); M = []
    for x, L, h, col in boards:
        m = (Y < H/2+1.4*f/L) & (Y > H/2+(1.4-h)*f/L) & (abs(X-x) < .2*h*f/L); z = np.where(m, L*np.where(cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, 1, 1.03), z); im[m] = col; M.append(m)          # the outer 2 px hold a wrong depth
    return np.clip(im, 0, 255).astype(np.uint8), z.astype(np.float32), np.array(M, bool).reshape(-1, H, W)


def test_rules():
    """Every rule just inside and just outside its limit, on a made-up object 100 px tall that stands 3 m away."""
    m = np.zeros((108, 48), bool); m[4:104, 4:44] = True; core = np.zeros_like(m); core[7:101, 7:41] = True; q = dict(rgb=np.full((108, 48, 3), 200, np.uint8), m=m, core=core, z=np.where(m, 3., 0).astype(np.float32)); o = dict(x=24., y=104., off=[0, 0], box=[4, 4, 40, 100], z=3., f=400., row=20., n=[0., -1., 0.], key='k', id='i')
    t = dict(at=(200., 400.), s=.9, zt=3.3); need = ('inn', 'band', 'foot', 'out'); z = np.full((560, 420), 3.3*math.exp(.16), np.float32); z[400:] = 3.3; c = lambda z=z, v=100: (np.full((560, 420, 3), v, np.uint8), z.astype(np.float32), 400.)
    a = k2.warp(q, o, .9, t['at'], z.shape, ())[1]; Y, X = np.mgrid[:560, :420]; g = check(c(), o, q, t, need); assert abs(g['step']-.16) < 1e-4 and abs(g['cover']-36*90/560/420) < 2e-3 and g['contrast'] > 90; out = {}
    def edge(name, i, good, bad):
        r = check(*good) if name != 'floor' else good, check(*bad) if name != 'floor' else bad; assert isinstance(r[0], dict) and r[1] == i, (name, r); out[WHY[i]] = 'ok'
    s = lambda k, v: np.where(k, v, z); obj = a > .5; edge('inside', 1, (c(), o, q, dict(t, at=(20.5, 400.)), need), (c(), o, q, dict(t, at=(19.5, 400.)), need)); far = np.zeros(z.shape, bool); far[:, :174] = True; edge('block', 2, (c(), o, q, t, need, far), (c(), o, q, t, need, np.roll(far, 12, 1)))
    row = lambda p: obj & (Y >= 310) & (Y < 310+90*p); edge('known', 3, (c(s(row(.45), 0)), o, q, t, need), (c(s(row(.55), 0)), o, q, t, need)); few = lambda n: np.isin(np.arange(z.size).reshape(z.shape), np.nonzero(obj.ravel())[0][:n]); N = obj.sum(); edge('nearer', 4, (c(s(few(int(.009*N)), 3.3*.96)), o, q, t, need), (c(s(few(int(.012*N)), 3.3*.96)), o, q, t, need)); assert isinstance(check(c(s(obj & (Y < 340), 3.3*.975)), o, q, t, need), dict)
    edge('step', 5, (c(), o, q, t, need), (c(np.where(Y < 400, 3.3*math.exp(.14), 3.3)), o, q, t, need)); b = sets(z, o, q, t, a)['band']; p = np.argwhere(b[::2, ::2])*2; k = lambda n: np.isin(Y*420+X, p[:n]@[420, 1]); edge('samples', 6, (c(s(b & ~k(30), 0)), o, q, t, need), (c(s(b & ~k(29) & (Y % 2 == 0) & (X % 2 == 0), 0)), o, q, t, need)); assert isinstance(check(c(s((Y >= 350) & (Y < 400), 3.3*math.exp(.1))), o, q, t, need), dict); edge('visible', 7, (c(v=179), o, q, t, need), (c(v=181), o, q, t, need))
    P = lambda zt=3.3, row=20., tilt=0.: np.array([[200, 280+400*math.tan(math.radians(row)), zt, 0, -math.cos(math.radians(tilt)), math.sin(math.radians(tilt))]])      # one floor point; spot must take or refuse it before any other rule
    far = np.full(z.shape, 9., np.float32); near = lambda p, **x: isinstance(spot((c()[0], np.where(abs(Y-p[0, 1]) < 25, np.where(Y >= p[0, 1]-1, p[0, 2], 9), far).astype(np.float32), 400.), p, dict(o, **x), q, 's'), dict)
    for name, good, bad in (('row', (P(row=23.8),), (P(row=24.2),)), ('row', (P(row=16.2),), (P(row=15.8),)), ('depth', (P(3*math.exp(.19)),), (P(3*math.exp(.21)),)), ('tilt', (P(tilt=9.8),), (P(tilt=10.2),)), ('enlarged', (P(3.01),), (P(2.99),))):
        assert near(*good) and not near(*bad), name
    assert near(P(), f=640.) and not near(P(), f=655.); out[WHY[0]] = 'ok'                              # 100 px x 400/f x 3/3.3 against 56 px = a tenth of the picture
    D = lambda r: cv2.dilate((a > 0).astype(np.uint8), np.ones((2*r+1,)*2, np.uint8)) > 0; S = sets(z, o, q, t, a, X < 170); assert (S['out'] == ~D(7)).all() and (S['band'] == (D(42) & ~D(7) & (Y+.5 < 400-18) & (X >= 170))).all() and S['foot'].sum() == sum(math.hypot(x+.5-200, y+.5-400) <= 42 and y >= 400 for y in range(350, 450) for x in range(150, 250)) and not (S['inn'] & ~obj).any() and abs(S['inn'].sum()/(34*94*.81)-1) < .06; print('rules at their limits', out, 'pixel sets as by plain masks', flush=True)


def test_deal():
    """Made-up tables of what fits where."""
    O = [dict(key=k, word=w, g='X', scene=s) for k, w, s in (('a', 'chair', 1), ('b', 'chair', 1), ('c', 'lamp', 2))]; run = lambda S: deal({f: iter([(dict(id=f'{f}{i}', scene=s), '' if T else 'none', dict.fromkeys(T, 1), {}) for i, (s, T) in enumerate(R)]) for f, R in S.items()}, O, collections.Counter()); ids = lambda H: [(r['id'], *K) for r, _, K, _ in H]
    t, H = run(dict(Hypersim=[(1, ''), (1, 'a'), (1, 'a'), (2, 'a')], TartanAirV2=[(1, 'a'), (1, 'a'), (1, 'a')])); assert ids(H) == [('Hypersim1', 'a'), ('TartanAirV20', 'a'), ('Hypersim3', 'a')] and [x['why'] for x in t] == ['none', '', '', '', 'every fitting object used up', 'every fitting object used up'], (H, t)      # in turn; three uses
    t, H = run(dict(TartanAirV2=[(1, 'a'), (1, 'b'), (1, 'c'), (2, 'c')])); assert ids(H) == [('TartanAirV20', 'a', ), ('TartanAirV21', 'b'), ('TartanAirV23', 'c')]        # two a site
    t, H = run(dict(Hypersim=[(1, 'ab'), (2, 'abc'), (3, 'ac')])); K = {r['id']: K for r, _, K, _ in H}; assert len(K['Hypersim0']) == 1 and K['Hypersim1'][0] == 'c' and K['Hypersim1'][1] in 'ab' and len(K['Hypersim2']) == 2 and {*K['Hypersim2']} == {'a', 'c'}       # rarest word first, second object from another place
    P = type('P', (), dict(map=lambda self, f, L, c: L))(); R = [dict(id=str(i), scene=1) for i in range(40)]; go = lambda f, k: list(stream(P, R, f, collections.Counter({(f, 1): k}))); assert [len(go(f, k)) for f, k in (('TartanAirV2', 1), ('TartanAirV2', 2), ('Hypersim', 0), ('Hypersim', 1))] == [40, 0, 40, 0] and go('Hypersim', 0) == sorted(R, key=lambda r: k2.sha('x1:'+r['id']))
    O[:] = [dict(key=f'o{i}', word='chair', g='X', scene=i) for i in range(99)]; t, H = run(dict(Hypersim=[(i, [f'o{i % 99}']) for i in range(200)])); assert len(H) == CAP == len(t)
    n = lambda **k: verdict(collections.Counter(k)) == 'PASS'; assert n(PanoInfinigen=40, Hypersim=120, ARKitScenes=80) and not n(PanoInfinigen=40, Hypersim=119, ARKitScenes=80) and not n(PanoInfinigen=39, Hypersim=120, ARKitScenes=120) and not n(PanoInfinigen=120, Hypersim=120, ARKitScenes=39) and not n(TartanAirV2=80, Hypersim=120, ARKitScenes=80); print('turns, sites, uses, second objects, cap and marks: right', flush=True)


def test_path(work, n):
    """A made-up tree through every step. Rooms: A deep with a board, D deep and empty, N wall just behind the board, F wall only, S small photo. Gate and stop sites are deep rooms with a board: any use of them would show in the counts."""
    import shutil
    import train_c1
    shutil.rmtree(work, ignore_errors=True); foc = dict(ARKitScenes=400, Hypersim=400, PanoInfinigen=420, TartanAirV2=410); foc.update({'MetricScenes-photo': 405, 'MetricScenes-video': 400}); plan = dict(ARKitScenes='AADNFS', Hypersim='AAANFS', PanoInfinigen='AAANDF', TartanAirV2='DDNF'); plan.update({'MetricScenes-photo': 'DD', 'MetricScenes-video': 'A'}); G = {f: train_c1.GROUP.get(f, (f,))[0] for f in plan}; fam = {f: (f'{work}/src/{f}',) for f in plan if f != 'MetricScenes-video'}; I, X, kind, mask = collections.defaultdict(list), [], {}, {}
    ro = train_c1.roles([dict(family=f, scene=f'indoor{f[:12]}{i}') for f in plan for i in range(12)]); word = iter(['chair', 'stool', 'bottle']*9)
    for f, k in plan.items():
        tr = [f'indoor{f[:12]}{i}' for i in range(12)]; no = [s for s in tr if ro[G[f], s] != 'train']; tr = [s for s in tr if s not in no]
        for s, a, v in [(s, a, 0) for s, a in zip(tr, k)]+[(s, 'A', 0) for s in no]+([(tr[0], 'D', 1), (tr[0], 'D', 2)] if f == 'TartanAirV2' else [])+([(tr[0], 'A', 1)] if f == 'Hypersim' else []):
            d = f'{work}/src/'+('MetricScenes-photo' if f == 'MetricScenes-video' else f); os.makedirs(d, exist_ok=True); i = f'{s}/{v}'; w = kind.get((s, 'w')) or ('person' if f == 'MetricScenes-video' else next(word) if a in 'AN' else ''); kind[s, 'w'] = w; hw = (400, 300) if a == 'S' else (560, 420)
            im, z, M = room([(130, 3., .9, (230, 40, 40))] if a in 'AN' else [], 3.25 if a == 'N' else 8., foc[f], hw, len(X), a != 'F'); np.savez(f'{d}/{s}_{v}.npz', rgb=im, depth=z, K=np.float32([[foc[f], 0, hw[1]/2], [0, foc[f], hw[0]/2], [0, 0, 1]])); I[d].append(dict(id=i, family=f, scene=s, npz=f'{s}_{v}.npz')); kind[i] = a; mask[im.tobytes()] = [(w, .9, m) for m in M]; X.append(dict(id=i, v=0, img='x', hw=hw, family=f, scene=s, e=0., al=.05))
    X += [dict(id=f'x{f}{i}', v=0, img='x', hw=(9, 9), family=f, scene=f'indoor{f[:12]}{i}', e=0., al=.05) for f in plan for i in range(12)]; os.makedirs(f'{work}/c1'); wr(f'{work}/c1/index.jsonl', X); [wr(f'{d}/index.jsonl', r) for d, r in I.items()]; A = k2.frames(work, [f'{work}/c1'], fam); find = lambda im, words: mask[im.tobytes()]; old, new = f'{work}/k2', f'{work}/k41'
    k2.detect(old, find, [dict(r, words='all') for f, m in (('Hypersim', 2), ('ARKitScenes', 2), ('MetricScenes-video', 1)) for r in [r for r in A[f] if kind[r['id']] != 'S'][:m]]); k2.objects(old, n); size = tuple(len(rd(f'{old}/{k}.jsonl')) for k in ('donors', 'objects'))
    try:
        known(old, (size[0], size[1]+1)); raise SystemExit('wrong K2 folder accepted')
    except AssertionError:
        pass
    snap = lambda: sorted((f, os.path.getmtime(f'{d}/{f}')) for d, _, F in os.walk(old) for f in F); before = snap(); search(old, new, find, A, size); a, b = ({r['id'] for r in rd(f'{q}/donors.jsonl')} for q in (old, new)); assert not a & b and a | b == {r['id'] for f in SEARCH for r in A[f] if kind[r['id']] != 'S'} | {r['id'] for r in A['MetricScenes-video']}
    for m in {1, n}:
        q = f'{new}{m}'; shutil.copytree(new, q); place(old, q, m, A, size); R = count(q, f'{q}/result.json')
    assert n == 1 or all(open(f'{new}1/{k}.jsonl').read().replace(f'{new}1', 'Q') == open(f'{new}{n}/{k}.jsonl').read().replace(f'{new}{n}', 'Q') for k in ('cuts', 'hosts', 'places')), 'depends on the number of processes'
    assert snap() == before, 'the K2 folder was changed'; O, H, L = (rd(f'{q}/{k}.jsonl') for k in ('cuts', 'hosts', 'places')); G = {o['key']: o for o in O}; why = lambda k: {(h['why'] or 'host') for h in H if kind[h['id']] == k}
    assert R['hosts'] == {'ARKitScenes': 3, 'Hypersim': 3, 'MetricScenes-photo': 2, 'PanoInfinigen': 4, 'TartanAirV2': 3} and R['verdict'].startswith('STOP'), R['hosts']; assert why('A') | why('D') == {'host'} and why('N') == {'no object fits: '+WHY[5]} and why('F') == {'no level floor'} and why('S') == {'photo too small for the canvas'}, [why(k) for k in 'ADNFS']
    assert {kind[o['id']]: o['why'] for o in O if o['why'] != 'seen in another frame'} == dict(A='', N='no second copy: '+WHY[5]) and sum(o['why'] == 'seen in another frame' for o in O) == 1 and sum(not o['why'] for o in O) == 9
    for t in L+[dict(o['copy'], obj=o['key'], own=1, **{k: o[k] for k in ('p', 'id', 'role', 'family')}) for o in O if not o['why']]:                       # against the same board drawn straight into the room
        o = G[t['obj']]; c = load(t); im, z, s = picture(c, o, dict(np.load(o['cut'])), t); f = foc[t['family']]; rows = np.nonzero((im != c[0]).any((1, 2)))[0]; w = np.nonzero((im != c[0]).any((0, 2)))[0]; true = [280+1.4*f/t['zt'], .9*f/t['zt'], .36*f/t['zt']]; got = [t['at'][1], t['at'][1]-rows[0], w[-1]-w[0]+1]
        assert np.abs(np.subtract(true, got)).max() < 3 and rows[-1]+1-t['at'][1] < 1.5 and s['inn'].any() and abs(z[z != c[1]]/t['zt']-1).max() < .01 and (z[s['out']] == c[1][s['out']]).all() and abs(np.median(c[1][s['foot']])/t['zt']-1) < .05 and ('own' not in t or abs(t['at'][0]-o['own']['at'][0]) > .36*f/t['zt']), (true, got)
    x = o['own']; im, z, s = picture(load(o), o, dict(np.load(o['cut'])), x); c = load(o); assert abs(im.astype(int)-c[0])[s['inn']].max() <= 1 and abs(z-c[1])[s['inn']].max() < .02                                  # arm 1 of K1b: put back in place
    for bad in (lambda: place(old, q, 1, A, size), lambda: count(q, f'{q}/r.json')):
        L[0].update(s=1.01); wr(f'{q}/places.jsonl', L)
        try:
            bad(); raise ValueError('a second placing or a broken list was accepted')
        except (SystemExit, AssertionError):
            pass
    print('whole path:', len(A), 'families,', len(X)-72, 'photos, hosts', R['hosts'], 'usable objects 9, size, foot and depth as drawn', flush=True)


def selftest(work, n=1):
    if n == 1:
        k2.mp = type('S', (), dict(Pool=staticmethod(lambda n=1: Serial())))                           # x1_size's own pools become loops
    test_rules(); test_deal(); test_path(f'{work}/x4_supply_selftest', n); print('SELF TEST OK'); return 0


def main(argc, *argv):
    cv2.setNumThreads(1); c = argv[1] if argc > 1 else ''; assert c not in ('search', 'place') or argc < 4 or os.path.realpath(argv[2]) != os.path.realpath(argv[3]), 'the K2 folder must stay as it is'
    if c == 'search' and argc == 4:
        os.environ.setdefault('HF_HUB_OFFLINE', '1'); search(argv[2], argv[3])
    elif c == 'place' and argc in (4, 5):
        place(argv[2], argv[3], *map(int, argv[4:]))
    elif c == 'count' and argc == 4:
        count(argv[2], argv[3])
    elif c == 'selftest' and argc in (3, 4):
        return selftest(argv[2], *map(int, argv[3:]))
    else:
        print(__doc__); return 2
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
