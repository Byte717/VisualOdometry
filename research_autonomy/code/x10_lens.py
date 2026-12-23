"""K53, explanation only: how much of the size error inside a data set is a lens guess that jumps from photo to photo? Rules: experiments/X10/K53/SPEC.md. Open choices: NOTES.md there.
f = focal in image WIDTHS = 1/(2 tan(horizontal field of view/2)), also for portrait photos. e = ln(predicted/true depth), ensemble of four as in b_panel.py.
Arms: U no camera (stored) | own: the photo's own guess given back as known | pool: mean ln f over OTHER places of the same camera, places equal | K true focal. A0: e_U + .65 (pool - own), no model run.
Example: own guess f = 1.00, pool f = 1.10, e_U = -.10 gives A0 = -.10 + .65 x .095 = -.04.

usage: python x10_lens.py cameras              CPU  cameras, spread of the guesses, panel of the dev half, one focal file per member and arm; prints no error
       python x10_lens.py run <member> ...     GPU  predict.py for these members, arms own, pool and K (resumable)
       python x10_lens.py check                CPU  every photo there for every member and arm, with the lens it was given; prints no error
       python x10_lens.py score reviewed       CPU  ONE look, writes result.json
       python x10_lens.py selftest             CPU  made-up data"""
import collections
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

from b_panel import ENS, FAM
from x4_focal import rows

WANT = {'iBims-1': (50, 50), 'ZEDD': (23, 23), 'NYUv2': (55, 55), 'DDAD': (25, 50), 'KITTI': (14, 28), 'DIODE': (10, 30), 'RELLIS-3D': (10, 30), 'ETH3D': (5, 20), 'FIORD': (2, 20), 'HAMMER': (4, 24)}      # places and photos of the dev half: 198 and 330
LOCKED = ('delivery_area', 'pipes', 'terrace'); DRIVE = ('KITTI', 'DDAD')
ARMS = dict(own='S', pool='S', K='K'); E5 = ('U', 'own', 'pool_A0', 'pool', 'K'); PAIRS = (('own', 'U'), ('pool_A0', 'U'), ('pool', 'U'), ('K', 'U'), ('pool', 'own'), ('pool', 'K'))      # new, old
RESPONSE, DRAWS, APART, FEW, SIZE, FOV_TOL = .65, 2000, 1.02, 3, 384, .5; SILENT = 'unidepth_v2'      # SILENT reports its own lens guess even when it is given a camera
HERE = os.path.dirname(os.path.abspath(__file__)); USER = os.environ.get('USER', ''); VO = os.environ.get('VO', f'/common/users/{USER}/vo')
P = SimpleNamespace(b=f'{VO}/data/r4/B', u=f'{VO}/results/r4/B_members', old=f'{VO}/results', out=f'{VO}/results/x10/K53', big=f'/freespace/local/{USER}/x10/K53', want=WANT)


# ---- the dev half, its cameras and lens guesses
def stop(ok, why):
    if not ok:
        raise SystemExit(f'STOP {why}')


def name(i):
    return i.replace('/', '__')


def dev(p):
    """Rows of the dev half in panel order. Of a judge line only the id is cut out, to assert that it is not among ours; it is never parsed."""
    L = list(open(f'{p.b}/full/index.jsonl')); R = [json.loads(l) for l in L if '"half": "dev"' in l]; ids = [r['id'] for r in R]; have = {s: (len({r['scene'] for r in R if r['family'] == s}), sum(r['family'] == s for r in R)) for s in p.want}
    stop(have == p.want and sum(n for _, n in have.values()) == len(R) == len(set(ids)), f'not the expected dev half: {have}'); stop(all(r['half'] == 'dev' for r in R) and not set(ids) & {l.split('"id": "', 1)[1].split('"', 1)[0] for l in L if '"half": "dev"' not in l}, 'a judge photo'); stop(not any(x in r['id'] for r in R for x in LOCKED), 'a locked scene'); return R


def cameras(fam, shape, fov):
    """A camera = one set, one image shape (width/height), true horizontal fields of view at most 2% above the smallest of the group. fov 50.0, 50.9, 51.1 gives 1, 1, 2."""
    C = [None]*len(fam)
    for q in sorted(set(zip(fam, shape))):
        lo = k = 0
        for j in sorted((j for j in range(len(fam)) if (fam[j], shape[j]) == q), key=lambda j: fov[j]):
            if fov[j] > APART*lo:
                lo, k = fov[j], k+1
            C[j] = f'{q[0]} {q[1]:.2f} #{k}'
    return np.array(C)


def pooled(cam, site, x):
    """x: ln f, photos x members. Mean over the OTHER places of the same camera, places equal; which photos are pooled. With fewer than 3 places a camera keeps its own guesses."""
    o, on = x.copy(), np.zeros(len(x), bool)
    for c in set(cam):
        j = np.flatnonzero(cam == c); S, k = np.unique(site[j], return_inverse=True)
        if len(S) >= FEW:
            M = np.stack([x[j[k == s]].mean(0) for s in range(len(S))]); o[j] = ((M.sum(0)-M)/(len(S)-1))[k]; on[j] = True
    return o, on


def angle(px, w):
    """Horizontal field of view in degrees from a focal in pixels."""
    return np.degrees(2*np.arctan(w/2/px))


def lens(p):
    """Everything known before a model runs. Width and height come from the picture that predict.py opens; the stored guess `fov` is horizontal for all members."""
    R = dev(p); ids = [r['id'] for r in R]; U = [rows(f'{p.u}/{m}.jsonl', 'id', set(ids)) for m in ENS]; w, h, fx = np.array([(z['rgb'].shape[1], z['rgb'].shape[0], z['K'][0, 0]) for z in (np.load(f"{p.b}/full/{r['npz']}") for r in R)]).T
    fam, site, gt = np.array([r['family'] for r in R]), np.array([r['scene'] for r in R]), angle(fx, w); fov = np.array([[u[i]['fov'] for u in U] for i in ids])
    stop(all(u[i]['reg'] == 'U' and abs(u[i]['fov_gt']-g) < 1e-4 for u in U for i, g in zip(ids, gt)), 'the stored runs saw another picture'); stop(((fov > 5) & (fov < 175)).all(), 'a lens guess is not usable')
    own = -np.log(2*np.tan(np.radians(fov)/2)); cam = cameras(fam, np.round(w/h, 2), gt); pool, on = pooled(cam, site, own); return SimpleNamespace(R=R, ids=ids, fam=fam, site=site, w=w.astype(int), h=h.astype(int), gt=gt, cam=cam, on=on, own=own, pool=pool)


def focals(L, arm):
    """One {photo id: focal in pixels of the photo's width} per member."""
    return [dict(zip(L.ids, map(float, L.w*np.exp(x)))) for x in getattr(L, arm).T]


def prepare(p):
    L = lens(p); os.makedirs(f'{p.out}/panel', exist_ok=True); os.makedirs(f'{p.out}/focal', exist_ok=True)
    open(f'{p.out}/panel/index.jsonl', 'w').writelines(json.dumps({**r, 'npz': os.path.relpath(f"{p.b}/full/{r['npz']}", f'{p.out}/panel')})+'\n' for r in L.R)
    for arm in ('own', 'pool'):
        for m, F in zip(ENS, focals(L, arm)):
            json.dump(F, open(f'{p.out}/focal/{arm}_{m}.json', 'w'))
    print('spread: sd of ln f inside the camera, members in the order', *ENS); C = []
    for c in sorted(set(L.cam), key=lambda c: (list(p.want).index(L.fam[L.cam == c][0]), c)):
        j = L.cam == c; C.append(dict(camera=str(c), shape=sorted({f'{a}x{b}' for a, b in zip(L.w[j], L.h[j])}), true_fov=[float(L.gt[j].min()), float(L.gt[j].max())], places=len(set(L.site[j])), photos=int(j.sum()), pooled=bool(L.on[j].all()), sd_own=L.own[j].std(0).tolist(), sd_pool=L.pool[j].std(0).tolist()))
        print('%-20s %-10s true fov %5.2f to %5.2f | %2d places %2d photos | %s | own %s | pool %s' % (c, '/'.join(C[-1]['shape']), *C[-1]['true_fov'], C[-1]['places'], C[-1]['photos'], 'pooled  ' if C[-1]['pooled'] else 'KEEP OWN', *(' '.join('%.3f' % v for v in C[-1][k]) for k in ('sd_own', 'sd_pool'))))
    json.dump(C, open(f'{p.out}/cameras.json', 'w'), indent=1); print(len(C), 'cameras,', len(L.R), 'photos,', int((~L.on).sum()), 'keep their own guess; largest |pool - own| in ln f %.3f' % abs(L.pool-L.own).max())


# ---- predictions
def run(p, names, launch=None):
    launch = launch or (lambda a: subprocess.run([sys.executable, *a], cwd=HERE, check=True)); stop(names and set(names) <= set(ENS), f'members are {ENS}')
    for m in names:
        for arm, q in ARMS.items():
            os.makedirs(f'{p.big}/{arm}', exist_ok=True); os.makedirs(f'{p.out}/{arm}', exist_ok=True); os.path.lexists(f'{p.out}/{arm}/maps') or os.symlink(f'{p.big}/{arm}', f'{p.out}/{arm}/maps')
            launch(['predict.py', m, f'{p.out}/panel', f'{p.out}/{arm}', q, '--maps', f'--mapsize={SIZE}']+([f'--focal={p.out}/focal/{arm}_{m}.json'] if q == 'S' else []))


def maps(d, q, i):
    return [np.load(f'{d}/maps/{m}_{q}/{name(i)}.npy').astype(np.float32) for m in ENS]


def common(D, g, h, w):
    """As `pack` in b_panel.py: mean of the members' ln depth at 384 px, the truth at that size, and the pixels where both are known."""
    k = SIZE/max(h, w); s = (round(w*k), round(h*k))
    with np.errstate(divide='ignore', invalid='ignore'):
        lz = np.mean([np.log(cv2.resize(d, s, interpolation=cv2.INTER_NEAREST)) for d in D], 0)
    g = cv2.resize(g, s, interpolation=cv2.INTER_NEAREST) if g.shape != s[::-1] else g; return lz, g, (g > 0) & np.isfinite(g) & np.isfinite(lz)


def check(p, say=print):
    """Stops at any missing, doubled, failed or foreign prediction, at a focal file that is not today's, and at a lens that is not the one given. UniDepth V2 does not report the lens it used; there the reported guess must be the stored one.
    For all members the median ln depth must move with the focal from arm own to arm pool. Repeats of the SAME arm are compared by that median ln depth too, so no error is read."""
    L = lens(p); n = len(L.ids); A = {}; gap = collections.defaultdict(float)
    for arm, q in ARMS.items():
        given = np.tile(L.gt[:, None], len(ENS)) if arm == 'K' else np.stack([angle(np.array(list(F.values())), L.w) for F in focals(L, arm)], 1)
        for k, m in enumerate(ENS):
            f = f'{p.out}/{arm}/{m}.jsonl'; stop(os.path.exists(f), f'{f} is not there'); D = rows(f, 'id', set(L.ids)); stop(sum(1 for _ in open(f)) == n, f'{f}: a photo that is not ours'); stop(all(D[i]['reg'] == q and isinstance(D[i].get('e_med'), float) and np.isfinite(D[i]['e_med']) for i in L.ids), f'{f}: a failed prediction')
            stop(arm == 'K' or json.load(open(f'{p.out}/focal/{arm}_{m}.json')) == focals(L, arm)[k], f'focal file {arm} {m} is old'); d = abs(np.array([D[i]['fov'] for i in L.ids])-(angle(L.w*np.exp(L.own[:, k]), L.w) if m == SILENT else given[:, k])); gap[m] = max(gap[m], d.max()); d = np.median(d) if m == SILENT else d.max(); stop(d < FOV_TOL, f'{arm} {m}: lens used and lens given differ by {d:.2f} degrees'); A[arm, m] = np.array([D[i]['lpm'] for i in L.ids])
    say(f'{len(A)} runs of {n} photos complete; largest difference between lens given and lens used (UniDepth V2: between its guess now and in the stored U run), degrees:', {m: round(float(d), 3) for m, d in gap.items()}); few, b, f, H = 10**9, 0., 0., collections.defaultdict(list)
    for k, m in enumerate(ENS):
        with np.errstate(all='ignore'):
            stop(np.corrcoef((A['pool', m]-A['own', m])[L.on], (L.pool-L.own)[L.on, k])[0, 1] > .5, f'{m}: depth does not move with the focal it is given')
    for c, (i, r, w, h, x) in enumerate(zip(L.ids, L.R, L.w, L.h, L.own)):
        g = np.load(f"{p.b}/full/{r['npz']}")['depth']; z = np.load(f'{p.b}/blind/{name(i)}.npz')
        for arm, d, q in (('U', p.u, 'U'), *((arm, f'{p.out}/{arm}', q) for arm, q in ARMS.items())):
            try:
                D = maps(d, q, i)
            except FileNotFoundError as e:
                raise SystemExit(f'STOP missing map {e.filename}')
            stop(all(a.shape == (h, w) or max(a.shape) == SIZE and abs(a.shape[0]*w/a.shape[1]/h-1) < .01 for a in D), f'{i} {q}: shape of a map'); lz, _, v = common(D, g, h, w); few = min(few, int(v.sum())); [H[arm, m].append(abs(np.nanmedian(np.log(a))-A[arm, m][c])) for m, a in zip(ENS, D) if arm != 'U']
            if q == 'U':
                j = np.isfinite(lz); stop((j == np.isfinite(z['logz'])).all(), f'{i}: stored maps and blind panel do not agree'); b = max(b, float(abs(lz[j]-z['logz'][j]).max())); f = max(f, float(abs(np.log(w*np.exp(x.mean())/z['f']))))
    q = {k: np.percentile(v, 90) for k, v in H.items()}; stop(max(q.values()) < .02, f'maps and rows do not belong together: {max(q, key=q.get)}'); stop(few >= 30, f'a photo has only {few} shared pixels'); stop(b < .01 and f < 1e-5, f'stored U runs and blind panel do not agree: {b} {f}'); say('fewest pixels shared by the ensemble and the truth:', few, '| U again: ln depth against the blind panel, largest difference %.4f; its mean focal %.1e' % (b, f))
    if (~L.on).any():
        say('own against pool on the', int((~L.on).sum()), 'photos that keep their own guess (same input), largest difference in median ln depth:', {m: '%.5f' % abs(A['own', m]-A['pool', m])[~L.on].max() for m in ENS})
    for s in p.want:
        if FAM[s][0].startswith('g1/'):
            j = np.flatnonzero(L.fam == s); I = [L.ids[k].split('/', 1)[1] for k in j]; o = {}
            for k, m in enumerate(ENS):
                T = {i: r for i, r in ((l.split('"id": "', 1)[1].split('"', 1)[0], l) for l in open(f'{p.old}/{FAM[s][0]}/{m}.jsonl') if '"reg": "K"' in l) if i in I}; stop(len(T) == len(I), f'{s} {m}: stored K rows'); o[m] = '%.5f' % max(abs(A['K', m][a]-json.loads(T[i])['lpm']) for a, i in zip(j, I))
            say('K against the stored K run,', s, len(I), 'photos, largest difference in median ln depth:', o)
    return L


# ---- the one look
def errors(p, L):
    """Ensemble error per photo for the five arms."""
    E = {a: np.empty(len(L.ids)) for a in ('U', *ARMS)}
    for k, (i, r) in enumerate(zip(L.ids, L.R)):
        g = np.load(f"{p.b}/full/{r['npz']}")['depth']
        for a in E:
            lz, t, v = common(maps(p.u, 'U', i) if a == 'U' else maps(f'{p.out}/{a}', ARMS[a], i), g, L.h[k], L.w[k]); E[a][k] = np.median(lz[v]-np.log(t[v]))
    T = rows(f'{p.b}/truth/truth.jsonl', 'id', set(L.ids)); d = max(abs(T[i]['e_ens']-e) for i, e in zip(L.ids, E['U'])); stop(d < 1e-6, f'U is not the stored ensemble error: {d}'); E['pool_A0'] = E['U']+RESPONSE*(L.pool-L.own).mean(1); stop(all(np.isfinite(x).all() for x in E.values()), 'an error is missing'); return E


def weights(fam, site, sets):
    """(1 + DRAWS) x photos. Row 0 is the data, every other row draws the places of each set again. A set adds up to 1: places equal, photos equal within a place."""
    g = np.random.default_rng(0); W = np.zeros((DRAWS+1, len(fam)))
    for s in sets:
        j = np.flatnonzero(fam == s); S, k = np.unique(site[j], return_inverse=True); n = len(S); C = np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1/n), DRAWS)]); W[:, j] = (C/n/np.bincount(k))[:, k]
    return W


def table(fam, site, E, sets):
    """Mean |e| and gains in %, sets equal, on all sets, without driving, and on each set alone; `plain` and after each arm has lost its own set average (fitted again in every draw)."""
    W = weights(fam, site, sets); J = [np.flatnonzero(fam == s) for s in sets]; cuts = {'all sets': list(sets), 'without KITTI and DDAD': [s for s in sets if s not in DRIVE], **{s: [s] for s in sets}}; o = {}
    for kind in ('plain', 'own set average removed'):
        M = {a: np.stack([(W[:, j]*abs(x[j]-((W[:, j]@x[j])[:, None] if kind != 'plain' else 0))).sum(1) for j in J], 1) for a, x in E.items()}; o[kind] = {}
        for c, S in cuts.items():
            A = {a: m[:, [list(sets).index(s) for s in S]].mean(1) for a, m in M.items()}; G = {}
            for a, b in PAIRS:
                with np.errstate(all='ignore'):
                    v = 100*(1-A[a]/A[b])
                G[f'{a} over {b}'] = [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]
            o[kind][c] = dict(mean_abs_e={a: float(A[a][0]) for a in E5}, gain=G)
    return o


def told(T, sets):
    """The spec's rule for the wording."""
    d = {c: abs(T['plain'][c]['mean_abs_e']['own']-T['plain'][c]['mean_abs_e']['U']) for c in ('all sets', *sets)}; worst = max(sets, key=d.get); mode = d['all sets'] > .01 or d[worst] > .02; pair = 'pool over own' if mode else 'pool over U'; g = T['plain']['all sets']['gain'][pair]
    why = f'own differs from U by {d["all sets"]:.4f} in mean |e|, at most {d[worst]:.4f} in one set ({worst}): the change of mode '+('matters, so only pool against own is told' if mode else 'does not matter, so pool against U is told')
    return dict(mode_matters=mode, pair=pair, gain=g, why=why, verdict='shown in the direct run, on exposed photos; explanation only' if g[0] >= 5 and g[1] > 0 else 'not shown in the direct run')


def score(p, word, say=print):
    out = f'{p.out}/result.json'; stop(word == 'reviewed', 'the code must be read first: say "reviewed"'); stop(not os.path.exists(out), 'K53 has been scored: one look'); L = check(p, say); T = table(L.fam, L.site, errors(p, L), list(p.want)); w = told(T, list(p.want))
    F = [__file__, *(f'{HERE}/{x}.py' for x in ('predict', 'models', 'b_panel', 'x4_focal')), f'{p.b}/truth/truth.jsonl', *(f'{p.u}/{m}.jsonl' for m in ENS), *(f'{p.out}/{a}/{m}.jsonl' for a in ARMS for m in ENS)]
    with open(out, 'x') as f:
        json.dump(dict(told=w, photos=len(L.ids), places=len(set(zip(L.fam, L.site))), keep_own_guess=int((~L.on).sum()), draws=DRAWS, table=T, sha256={os.path.relpath(x, p.out): hashlib.sha256(open(x, 'rb').read()).hexdigest() for x in F}), f, indent=1)
    for kind, O in T.items():
        say(f'\n{kind}: mean |e| of', *E5, '| gain in % [95%]')
        for c, r in O.items():
            say('%-23s' % c, ' '.join('%.4f' % r['mean_abs_e'][a] for a in E5), '|', ' | '.join('%s %.1f [%.1f, %.1f]' % (k, *v) for k, v in r['gain'].items()))
    say('\n'+w['why']+'.\n%s: %.1f%% [%.1f, %.1f] on all sets: %s.' % (w['pair'], *w['gain'], w['verdict'])); return T, w


# ---- self test, made-up data only
FAKE = {'KITTI': (12, 20), 'NYUv2': (8, 16), 'ETH3D': (3, 7), 'FIORD': (2, 6), 'HAMMER': (4, 12)}


def photos():
    """n: the members' lens error in ln f. b: size error that has nothing to do with the lens. The number of a photo stands in its first pixel."""
    g = np.random.default_rng(5); T = []; add = lambda s, c, n, f=.9, w=64, h=48: T.append(dict(s=s, c=c, w=w, h=h, f=f, n=np.broadcast_to(n, 4).astype(float), b=g.normal(0, .03)))
    for c in range(4):                                                                           # one set, two cameras, and upright photos that only their shape tells apart (same horizontal angle as the first, fewer pixels wide); every guess is right
        [add('KITTI', f'a{c}', 0, .6) for _ in (0, 1)]; [add('KITTI', f'b{c}', 0, 1.1) for _ in (0, 1)]; add('KITTI', f'c{c}', 0, .6, 48, 64)
    for c in range(8):                                                                           # the guess jumps from photo to photo and is right on average in every place
        x = g.normal(0, .3, 4); add('NYUv2', f'p{c}', x); add('NYUv2', f'p{c}', -x)
    [add('ETH3D', c, n) for c, n in (('x', .6), *[('y', .1)]*4, *[('z', -.2)]*2)]                 # by hand: pools -.05, .20, .35
    [add('FIORD', f'q{c}', g.normal(0, .2, 4)) for c in (0, 1) for _ in range(3)]                 # too few places
    [add('HAMMER', f'r{c}', .3) for c in range(4) for _ in range(3)]                              # the same wrong guess everywhere
    return T


class Fake:
    """A model that follows the focal it is given with .65; `mode` is added whenever a camera is given."""
    def __init__(self, T, k, mode):
        self.T, self.k, self.mode = T, k, mode

    def predict(self, rgb, K=None):
        h, w = rgb.shape[:2]; t = self.T[int(rgb[0, 0, 0])]; true = np.log(t['f']); assert (w, h) == (t['w'], t['h']) and (K is None or K[0, 0] == K[1, 1] and tuple(K[:2, 2]) == (w/2, h/2)); f = true+t['n'][self.k] if K is None else np.log(K[0, 0]/w)
        return dict(depth=(depth(t)*np.exp(t['b']+.65*(f-true)+self.mode*(K is not None))).astype(np.float32), fov_x=float(np.degrees(2*np.arctan(.5/np.exp(true+t['n'][self.k] if ENS[self.k] == SILENT else f)))))


def depth(t):
    return 2+np.add.outer(np.arange(t['h'])/20, np.arange(t['w'])/30)


def world(d, T, mode):
    """The folders of the real run, made with the real predict.py and b_panel.py. Judge lines hold text that cannot be parsed."""
    import b_panel
    import models
    import predict
    p = SimpleNamespace(b=f'{d}/B', u=f'{d}/U', old=f'{d}/old', out=f'{d}/out', big=f'{d}/big', want=FAKE); [os.makedirs(x) for x in (f'{p.b}/full', f'{d}/npz', f'{p.old}/g1/fiord')]; models.load = lambda m: Fake(T, ENS.index(m), mode); go = lambda a: predict.main(len(a), *a); R = []
    for i, t in enumerate(T):
        rgb = np.zeros((t['h'], t['w'], 3), np.uint8); rgb[0, 0, 0] = i; g = depth(t).astype(np.float32); g[:3] = 0; f = t['f']*t['w']; np.savez(f'{d}/npz/{i}.npz', rgb=rgb, depth=g, K=np.array([[f, 0, t['w']/2], [0, f, t['h']/2], [0, 0, 1]], np.float32)); R.append(dict(id=f"{t['s']}/{i}", family=t['s'], scene=t['c'], half='dev', npz=f'../../npz/{i}.npz'))
    index = f'{p.b}/full/index.jsonl'; open(index, 'w').writelines(json.dumps(r)+'\n' for r in R); [go(['predict.py', m, f'{p.b}/full', p.u, 'U', '--maps', f'--mapsize={SIZE}']) for m in ENS]; b_panel.main(4, 'b_panel.py', 'pack', p.b, p.u)
    for f in (index, f'{p.b}/truth/truth.jsonl', *(f'{p.u}/{m}.jsonl' for m in ENS)):
        open(f, 'a').write('{"id": "KITTI/judge", "family": "KITTI", "half": "judge", "DO NOT READ\n')
    prepare(p); run(p, ENS, go)
    for m in ENS:
        L = [json.loads(l) for l in open(f'{p.out}/K/{m}.jsonl')]; open(f'{p.old}/g1/fiord/{m}.jsonl', 'w').writelines(json.dumps({**r, 'id': r['id'].split('/')[1]})+'\n' for r in L if r['family'] == 'FIORD')
    return p


def plain(T, x, sets, own=False):
    """Mean |x| with loops: photos, places, sets."""
    o = []
    for s in sets:
        A = [[v for v, t in zip(x, T) if (t['s'], t['c']) == (s, c)] for c in sorted({t['c'] for t in T if t['s'] == s})]; k = np.mean([np.mean(a) for a in A]) if own else 0; o.append(np.mean([np.mean([abs(v-k) for v in a]) for a in A]))
    return np.mean(o)


def selftest():
    import b_score
    T = photos(); s = np.array([t['s'] for t in T]); n, b, lt = np.array([t['n'] for t in T]), np.array([t['b'] for t in T]), np.log([t['f'] for t in T])[:, None]; quiet = lambda *a: None; near = lambda a, c, e=1e-3: bool(np.abs(np.subtract(a, c)).max() < e)
    assert list(cameras(['a']*5+['b'], [1.33, 1.33, 1.33, .75, 1.33, 1.33], [50, 50.9, 51.1, 50, 70, 50])) == ['a 1.33 #1', 'a 1.33 #1', 'a 1.33 #2', 'a 0.75 #1', 'a 1.33 #3', 'b 1.33 #1']; print('cameras: 2% rule, image shape and set, right by hand')
    with tempfile.TemporaryDirectory() as t:
        for mode in (0, .06):
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                p = world(f'{t}/{mode}', T, mode)
            L = lens(p); want = n.copy(); want[s == 'NYUv2'] = 0; want[s == 'ETH3D'] = np.array([-.05]+[.2]*4+[.35]*2)[:, None]; assert near(L.pool-lt, want, 1e-6) and near(L.own-lt, n, 1e-6) and (L.on == (s != 'FIORD')).all() and len(set(L.cam)) == 7
            q = json.load(open(f'{p.out}/focal/pool_unik3d.json')); assert all(abs(q[i]-x['f']*x['w']) < 1e-4 for i, x in zip(L.ids, T) if x['s'] == 'KITTI') and {x['w'] for x in T} == {48, 64}
            print('pool: photo-by-photo jumps gone, common error kept, three hidden cameras apart (one upright), own place left out, places equal, 6 photos keep their own guess') if not mode else None
            with contextlib.redirect_stdout(log):
                try:
                    score(p, 'yes')
                except SystemExit as e:
                    assert 'reviewed' in str(e) and not os.path.exists(f'{p.out}/result.json')
                else:
                    raise AssertionError('scored without the word')
                shutil.copytree(p.out, f'{t}/clean{mode}', symlinks=True); G, w = score(p, 'reviewed')
            E = errors(p, L); true = dict(U=b+.65*n.mean(1), own=b+.65*n.mean(1)+mode, pool=b+.65*want.mean(1)+mode, K=b+mode, pool_A0=b+.65*want.mean(1)); assert all(near(E[a], true[a]) for a in E5), {a: abs(E[a]-true[a]).max() for a in E5}
            for kind, O in G.items():
                for c, S in {'all sets': list(FAKE), 'without KITTI and DDAD': list(FAKE)[1:], **{x: [x] for x in FAKE}}.items():
                    M = {a: plain(T, true[a], S, kind != 'plain') for a in E5}; assert all(near(O[c]['mean_abs_e'][a], M[a]) for a in E5) and all(near(O[c]['gain'][f'{x} over {y}'][0], 100*(1-M[x]/M[y]), 2) for x, y in PAIRS), (kind, c)
            g = {c: r['gain'] for c, r in G['plain'].items()}; assert near([g['HAMMER'][k][0] for k in ('pool_A0 over U', 'pool over own')], 0, .3) and g['NYUv2']['pool over own'][0] > (40 if not mode else 10) and near(g['KITTI']['pool over own'][0], 0, 1) and near(g['FIORD']['pool over own'][0], 0, 1e-9)
            assert (w['mode_matters'], w['pair']) == ((False, 'pool over U') if not mode else (True, 'pool over own')); print(f'mode {mode}: errors and gains as by hand and by loops; told:', w['pair'], '%.1f [%.1f, %.1f],' % tuple(w['gain']), w['verdict'])
            b_score.ALPHA = 5; old = b_score.boot([dict(family=x['s'], scene=x['c']) for x in T], E['U'], E['pool'], 10000); new = g['all sets']['pool over U']; assert near(old, new, 2.5), (old, new); print('   interval by b_score.boot', old, 'by the script', np.round(new, 2).tolist())
            try:
                score(p, 'reviewed', quiet)
            except SystemExit as e:
                assert 'one look' in str(e)
            else:
                raise AssertionError('second look')
        f = lambda a, m=ENS[1]: f'{p.out}/{a}/{m}.jsonl'; first = lambda x, **k: [json.dumps({**json.loads(x[0]), **k})+'\n']+x[1:]                                    # every gap must stop the run
        BAD = dict(row=(f('pool'), lambda x: x[1:]), twice=(f('own'), lambda x: x+x[:1]), foreign=(f('K'), lambda x: x+['{"id": "KITTI/judge", "DO NOT READ\n']), failed=(f('own'), lambda x: first(x, e_med=None, fail=True)), nan=(f('pool'), lambda x: first(x, e_med=float('nan'))), other_lens=(f('pool'), lambda x: first(x, fov=20.)), upright=(f('own'), lambda x: [json.dumps({**r, 'fov': float(np.degrees(2*np.arctan(np.tan(np.radians(r['fov']/2))*4/3)))})+'\n' if r['id'] == 'KITTI/4' else l for l, r in ((l, json.loads(l)) for l in x)]), old_focal=(f'{p.out}/focal/pool_unik3d.json', lambda x: [json.dumps({k: v*1.001 for k, v in json.loads(x[0]).items()})]), file=(f('K'), None), arms_mixed=(f('pool', SILENT), lambda x: open(f('own', SILENT)).readlines()), one_map=(f'{p.big}/pool/unik3d_S/KITTI__3.npy', None), other_maps=(f'{p.out}/pool/maps', f'{p.big}/own'))
        for k, (x, change) in BAD.items():
            shutil.rmtree(p.out); shutil.copytree(f'{t}/clean{mode}', p.out, symlinks=True); keep = b'' if os.path.islink(x) else open(x, 'rb').read(); os.remove(x)
            if type(change) is str:
                os.symlink(change, x)
            elif change:
                Q = change(keep.decode().splitlines(True)); open(x, 'w').writelines(Q)
            try:
                score(p, 'reviewed', quiet)
            except SystemExit as e:
                assert str(e).startswith('STOP') and not os.path.exists(f'{p.out}/result.json'), k; print('  ', k, '->', str(e).replace(t, '')[:110])
            else:
                raise AssertionError(k)
            type(change) is str or open(x, 'wb').write(keep)
    M = lambda u, o, g: told({'plain': {c: dict(mean_abs_e=dict(U=a, own=b), gain={'pool over U': g, 'pool over own': [0, 0, 0]}) for c, a, b in zip(('all sets', 'A', 'B'), u, o)}}, ['A', 'B']); G = [5, .1, 9]
    assert [M(*x)['mode_matters'] for x in (([.1]*3, [.109, .1, .1], G), ([.1]*3, [.111, .1, .1], G), ([.1]*3, [.1, .1, .079], G), ([.1]*3, [.1, .119, .1], G))] == [False, True, True, False] and [M([.1]*3, [.1]*3, x)['verdict'][:3] for x in (G, [4.9, .1, 9], [9, 0, 20], [9, -1, 20])] == ['sho', 'not', 'not', 'not']; print('wording rule: edges right')
    print('SELF TEST PASSED')


def main(argc: int, *argv: str) -> int:
    dict(cameras=lambda: prepare(P), run=lambda: run(P, argv[2:]), check=lambda: check(P), score=lambda: score(P, argv[2] if argc > 2 else ''), selftest=selftest)[argv[1]]()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
