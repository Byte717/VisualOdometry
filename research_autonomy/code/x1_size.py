"""Kill test K2 (context/driver/X1_ideas.md, section 4): how much do models trust the size of an object? Every open choice is written in experiments/X1/K2/NOTES.md; the marks sit in `verdict`.
An object with measured height is cut from one measured photo and pasted at its true size on the measured floor of another; then the same object is pasted k times too large or small, its foot point fixed.
beta = -slope of ln(predicted depth outside the object) on ln k. beta_net = object - phase-scrambled object. beta* = the weight that the object deserves.
Amendment 1 (2026-12-23, before scoring): the object is also enlarged in its OWN photo (`grow`), and beta is read twice, on ln Z and on ln(Z / predicted focal).

usage: python x1_size.py detect <work dir>            (GPU, resumable) Grounding DINO boxes and SAM 2.1 masks on the donor photos
       python x1_size.py objects <work dir>           (CPU) mask tests against measured depth -> objects.jsonl, obj/*.npz
       python x1_size.py pairs <work dir> [main|pilot|own] (CPU) hosts, placing, pictures -> <set>.jsonl, <set>/*.npz; pilot hosts come from sites that `main` never uses; own = the own-photo arm
       python x1_size.py look <work dir> <main|pilot|own>  contact sheets, no model involved
       python x1_size.py check <work dir> <pilot|own> <model>  (GPU) time, focal and re-paste control only; prints no slope and writes no shift of a dose; own = photos that the own-photo arm dropped
       python x1_size.py run <work dir> <out dir> <model>       (GPU, resumable) sets main and own, one line a pair; one model a process, their package names clash
       python x1_size.py score <work dir> <out dir>    the one look; refuses a second one
       python x1_size.py selftest [scratch dir]        made-up rooms, objects and models with known answers"""
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np

U = os.environ.get('USER', ''); T = f'/freespace/local/{U}/train'
TGT = [f'{T}/c1/{k}' for k in ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2')]                                            # roles need the full list
FAM = {'ARKitScenes': ('{W}/ark',), 'Hypersim': (f'{T}/src/hs',), 'MetricScenes-photo': (f'{T}/src/ms1', f'{T}/src/ms2'), 'PanoInfinigen': (f'{T}/src/pi',), 'TartanAirV2': (f'{T}/src/ta',)}
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
WORDS = 'chair stool toilet bin backpack bottle potted_plant lamp monitor suitcase refrigerator washing_machine person bicycle car bench'.replace('_', '~').split(); WORDS = [w.replace('~', ' ') for w in WORDS]
DOSES = (.5, 2**-.5, 1., 2**.5, 2.); FIT = DOSES[1:4]; OWN = (1., 2**.25, 2**.5); ARMS = {'z': ('main', 0), 'z/f': ('main', 1), 'own z': ('own', 0), 'own z/f': ('own', 1)}
NDON, NPEOPLE, NPAIR, NPILOT, REUSE = 600, 1200, 60, 3, 3      # donor frames a family, extra MetricScenes frames for people, pairs a family, pilot sites a family, pairs an object
MINOBJ, MINHOST, LEVEL, TILT, ROW, DZ, NEAR, GROUND, SEEN = 64, .10, 40, 10, 4, .2, .03, .03, 20      # px; share of the picture height; degrees x 3; ln; relative x 2; grey levels


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def spread(R):
    """Frames in hash order, one per site before the second of any site."""
    n = collections.Counter(); o = []
    for r in sorted(R, key=lambda r: sha('x1:'+r['id'])):
        o.append((n[r['scene']], sha('x1:'+r['id']), r)); n[r['scene']] += 1
    return [r for *_, r in sorted(o, key=lambda x: x[:2])]


def frames(work, tgt=None, fam=None):
    """Role 'train', full view, C1 filter passed (train_c1.load drops the rest). PanoInfinigen: indoor scenes only."""
    import train_c1
    A, src = collections.defaultdict(list), {}; fam = fam or FAM; vid = {'MetricScenes-video': fam['MetricScenes-photo']}
    for f, D in (fam | vid).items():
        for d in D:
            d = d.format(W=work); src.update({(f, r['id']): (f"{d}/{r['npz']}", f'{d}/') for r in map(json.loads, open(f'{d}/index.jsonl')) if r['family'] == f})
    for r in train_c1.load(','.join(tgt or TGT)):
        if r['v'] == 0 and r['role'] == 'train' and r['family'] in fam | vid and (r['family'] != 'PanoInfinigen' or r['scene'].startswith('indoor')) and (r['family'], r['id']) in src:
            A[r['family']].append(dict(id=r['id'], family=r['family'], g=r['g'], scene=r['scene'], role=r['role'], p=src[r['family'], r['id']][0], idx=src[r['family'], r['id']][1]))
    return {f: spread(R) for f, R in A.items()}


def read(r):
    assert r['role'] == 'train', ('not a training site', r['id'])
    z = np.load(r['p']); im, d, K = z['rgb'], z['depth'], z['K']; h, w = im.shape[:2]; d = np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)
    return im, d if d.shape == (h, w) else cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST), (float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))


def donors(A, n=16):
    """K1's donors by K1's rule (x1_swap.pick): 600 a family, spread over sites, photo large enough for the canvas, MetricScenes photos from part ms1. For the word person only: more MetricScenes frames, photos and video."""
    D = []; o = lambda q: [dict(r, words=w) for r, w in q]
    with mp.Pool(n) as p:
        for f in FAM:
            q = [r for r in A.get(f, []) if '/ms2/' not in r['idx']]; q = spread([r for r, k in zip(q, p.map(big, q, 8)) if k]); print(f, 'large enough', len(q), 'sites', len({r['scene'] for r in q}), flush=True); D += o((r, 'all') for r in q[:NDON])
    got = {(r['family'], r['id']) for r in D}; return D+o((r, 'person') for r in spread([r for f in ('MetricScenes-photo', 'MetricScenes-video') for r in A.get(f, []) if (f, r['id']) not in got])[:NPEOPLE])


# ---------------------------------------------------------------- objects
class Finder:
    """All 16 words in one prompt. A box takes the word whose tokens score best (mean over the tokens of the word)."""
    def __init__(self):
        import b1_ruler
        self.e = b1_ruler.Eyes(); self.text = ' '.join(w+'.' for w in WORDS); o = self.e.dp.tokenizer(self.text, return_offsets_mapping=True)['offset_mapping']; a = np.cumsum([0]+[len(w)+2 for w in WORDS]); self.ix = [[i for i, (s, t) in enumerate(o) if t > s and s >= a[j] and t <= a[j]+len(w)] for j, w in enumerate(WORDS)]

    def __call__(self, rgb, words, thr=.35):
        e, h, w = self.e, *rgb.shape[:2]
        with e.t.inference_mode():
            q = e.dp(images=rgb, text=self.text, return_tensors='pt').to(e.dev); o = e.d(**q); s = o.logits[0].sigmoid().float().cpu().numpy(); s = np.stack([s[:, i].mean(1) for i in self.ix], 1); b = o.pred_boxes[0].float().cpu().numpy(); b = np.concatenate([b[:, :2]-b[:, 2:]/2, b[:, :2]+b[:, 2:]/2], 1)*[w, h, w, h]
            c = s.argmax(1); s = s.max(1); keep = []
            for i in np.argsort(-s):
                if s[i] < thr or len(keep) == 25:
                    break
                if all(iou(b[i], b[j]) < .7 for j in keep):
                    keep.append(i)
            keep = [i for i in keep if words == 'all' or WORDS[c[i]] == words]
            if not keep:
                return []
            q = e.sp(images=rgb, input_boxes=[b[keep].tolist()], return_tensors='pt').to(e.dev); m = e.s(**q, multimask_output=False); m = e.sp.post_process_masks(m.pred_masks.cpu(), q['original_sizes'].cpu())[0][:, 0].numpy().astype(bool)
        return [(WORDS[c[i]], float(s[i]), x) for i, x in zip(keep, m)]


def iou(a, b):
    x = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1])); return x/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x+1e-9)


def detect(work, find=None, D=None):
    D = D if D is not None else donors(frames(work)); os.makedirs(f'{work}/cand', exist_ok=True); fn = lambda r: f"{work}/cand/{sha(r['family']+r['id'])[:16]}.npz"; todo = [r for r in D if not os.path.exists(fn(r))]; print('donor photos', len(D), dict(collections.Counter((r['family'], r['words']) for r in D)), 'to do', len(todo), flush=True); find = find or Finder(); t0 = time.time(); c = collections.Counter()
    open(f'{work}/donors.jsonl', 'w').writelines(json.dumps(dict(r, cand=fn(r)))+'\n' for r in D)
    for i, r in enumerate(todo):
        im = read(r)[0]; L = find(im, r['words']); c.update(w for w, _, _ in L); np.savez_compressed(fn(r)+'.tmp.npz', word=np.array([w for w, _, _ in L], dtype='U16'), score=np.array([s for _, s, _ in L]), m=np.packbits(np.array([m for *_, m in L], bool).reshape(len(L), *im.shape[:2]), axis=-1), hw=im.shape[:2]); os.replace(fn(r)+'.tmp.npz', fn(r))
        if i % 100 == 99:
            print('detect', i+1, len(todo), round((time.time()-t0)/(i+1), 3), 's/photo', dict(c), flush=True)
    print('DONE detect', len(todo), round(time.time()-t0), 's', dict(c), flush=True)


def floor(z, cam, x, y, R, skip=None):
    """Plane at pixel (x, y), from depth in the window x +- R, y - R/4 to y + R. In a pinhole picture 1/z of a plane is linear in the pixel, so this is a trimmed line fit.
    Returns depth at the pixel, unit normal (camera axes, y down), share of known pixels within 2% of the plane, camera height above it; None if it does not face up."""
    f, cx, cy = cam; h, w = z.shape; Y, X = slice(max(0, int(y-R/4)), min(h, int(y+R)+1)), slice(max(0, int(x-R)), min(w, int(x+R)+1)); d = z[Y, X]; k = d > 0 if skip is None else (d > 0) & ~skip[Y, X]
    if k.sum() < 40 or np.ptp(np.nonzero(k)[0]) < 5:
        return None
    v, u = np.nonzero(k); q = 1/d[k].astype(np.float64); A = np.stack([(u+X.start+.5-x)/f, (v+Y.start+.5-y)/f, np.ones(len(u))], 1); s = np.ones(len(u), bool)        # pixel measured from (x, y): well conditioned
    for t in (.10, .05, .02, .02):
        B = A[s]; p = np.linalg.solve(B.T@B+1e-12*np.eye(3), B.T@q[s]); e = abs(A@p/q-1); s = e < t
        if s.sum() < 30:
            return None
    i = p[2]; p = p-[0, 0, p[0]*(x-cx)/f+p[1]*(y-cy)/f]; n = np.linalg.norm(p)
    return None if i <= 0 or p[1] <= 0 else (1/i, -p/n, float(s.mean()), 1/n)


def level(g):
    return g is not None and g[2] >= .6 and -g[1][1] >= math.cos(math.radians(LEVEL))


def biggest(m):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); i = 1+int(np.argmax(st[1:, 4])) if n > 1 else 0; return (l == i, *map(int, st[i])) if i else (m, 0, 0, 0, 0, 0)


def test(m, d, cam):
    """The mask rules of the specification. Returns the reason for refusal, or the object's numbers, its trimmed mask and its depth.
    SAM masks run a few pixels over the edge, so the object's depth is read in the mask shrunk by i pixels (`core`), and edge pixels 5% or more behind it are cut off."""
    f, cx, cy = cam; h, w = m.shape; m, x0, y0, bw, bh, a = biggest(m)
    if bh < MINOBJ:
        return 'small'
    if x0 < 3 or y0 < 3 or x0+bw > w-3 or y0+bh > h-3:
        return 'edge'
    if (m & (d > 0)).sum() < .7*a:
        return 'depth'
    u, i = m.astype(np.uint8), max(3, round(.015*bh)); K = lambda r: np.ones((2*r+1,)*2, np.uint8); core = (cv2.erode(u, K(i)) > 0) & (d > 0)
    if core.sum() < .2*a:
        return 'thin'
    _, lab = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); near = np.zeros(lab.max()+1, np.float32); near[lab[core]] = d[core]; ref = near[lab]        # depth of the nearest core pixel
    ring = (cv2.dilate(u, K(i+max(4, round(.03*bh)))) > 0) & (cv2.dilate(u, K(i)) == 0) & (d > 0); ring[y0+int(.8*bh):] = False
    if ring.sum() < 50:
        return 'surroundings unknown'
    r = d[ring]/ref[ring]
    if (r <= .95).mean() > .05:
        return 'something in front'
    if np.median(r) < 1.05:
        return 'not in front'
    m, x0, y0, bw, bh, a = biggest(m & (core | ~(d >= 1.05*ref)))
    if bh < MINOBJ:
        return 'small'
    y, x = np.nonzero(m); low = y >= y0+.97*bh; fx, fy = float(x[low].min()+x[low].max()+1)/2, float(y0+bh); g = floor(d, cam, fx, fy, max(12, .25*bh), cv2.dilate(u, K(2)) > 0); k = m & (d > 0)
    if not level(g):
        return 'no level ground'
    b = k.copy(); b[:y0+int(.93*bh)] = False
    if not b.any() or abs(math.log(g[0]/np.median(d[b]))) > GROUND:
        return 'not on the ground'
    return dict(x=fx, y=fy, z=float(g[0]), n=g[1].tolist(), cam=float(g[3]), H=float(bh*np.median(d[k])/f), f=f, row=float(np.degrees(math.atan((fy-cy)/f))), box=[x0, y0, bw, bh], fill=float(a/bw/bh)), m, np.where(k, d, np.where(m, ref, 0))


def scramble(im, m, seed):
    """Phase-scrambled object: random phases (the same for the three channels), then the object's own mean and spread inside the mask."""
    x = im.astype(np.float64).copy(); mu = x[m].mean(0); x[~m] = mu; g = np.random.default_rng(seed); h, w = m.shape; p = np.angle(np.fft.fft2(g.standard_normal((h, w)))); o = np.stack([np.fft.ifft2(np.fft.fft2(x[..., c]-mu[c])*np.exp(1j*p)).real for c in range(3)], -1)
    return np.clip((o-o[m].mean(0))/(o[m].std(0)+1e-9)*x[m].std(0)+mu, 0, 255).round().astype(np.uint8)


def one(a):
    r, work = a; q = np.load(r['cand']); L, why = [], collections.Counter()
    if not len(q['word']):
        return L, why
    im, d, cam = read(r); M = np.unpackbits(q['m'], axis=-1, count=int(q['hw'][1])).astype(bool)
    for j, (w, s) in enumerate(zip(q['word'], q['score'])):
        o = 'statue' if w == 'person' and r['family'] != 'MetricScenes-video' else test(M[j], d, cam); o = 'not a standing person' if w == 'person' and not isinstance(o, str) and o[0]['box'][3] < 2*o[0]['box'][2] else o; why[str(w), o if isinstance(o, str) else 'kept'] += 1
        if isinstance(o, str):
            continue
        o, m, z = o; x0, y0, bw, bh = o['box']; Y, X = slice(max(0, y0-4), y0+bh+4), slice(max(0, x0-4), x0+bw+4); key = f"{os.path.basename(r['cand'])[:-4]}_{j}"; c, k = im[Y, X], m[Y, X]
        np.savez_compressed(f'{work}/obj/{key}.npz', rgb=c, scr=scramble(c, k, int(sha('x1:scr:'+key)[:8], 16)), m=k, z=z[Y, X]); L.append(dict(o, key=key, word=str(w), score=float(s), family=r['family'], g=r['g'], scene=r['scene'], id=r['id'], role=r['role'], p=r['p'], off=[X.start, Y.start]))
    return L, why


def objects(work, n=16):
    os.makedirs(f'{work}/obj', exist_ok=True); R = [json.loads(x) for x in open(f'{work}/donors.jsonl')]; R = [r for r in R if os.path.exists(r['cand'])]; O, why = [], collections.Counter()
    with mp.Pool(n) as p:
        for L, c in p.imap(one, [(r, work) for r in R], 8):
            O += L; why += c
    G = collections.defaultdict(list)
    for o in O:                    # the same thing in two frames of a site counts once: heights within 5%
        s = G[o['word'], o['g'], o['scene']]; o['twin'] = any(abs(math.log(o['H']/h)) < .05 and i != o['id'] for i, h in s); s.append((o['id'], o['H']))
    ok = {}
    for w in WORDS:
        h = np.log([o['H'] for o in O if o['word'] == w and not o['twin']]); ok[w] = len(h) >= 15; a, b = np.percentile(h, [16, 84]) if len(h) else (0, 0)
        print(f'{w:16s} found {sum(v for (x, _), v in why.items() if x == w):5d} kept {why[w, "kept"]:4d} different {len(h):4d} sites {len({(o["g"], o["scene"]) for o in O if o["word"] == w}):4d}  height median {np.exp(np.median(h)) if len(h) else 0:.2f} m, 16-84%: {np.exp(a):.2f} to {np.exp(b):.2f}, sd of ln {h.std(ddof=1) if len(h) > 1 else 0:.3f}, half range {(b-a)/2:.3f}  used {ok[w]}', dict(collections.Counter(o['family'] for o in O if o['word'] == w)))
    open(f'{work}/objects.jsonl', 'w').writelines(json.dumps(dict(o, used=ok[o['word']]))+'\n' for o in O); print('photos', len(R), 'objects', len(O), 'classes', sum(ok.values()), 'refusals', dict(collections.Counter(b for (_, b), v in why.items() for _ in range(v))))


# ---------------------------------------------------------------- pictures
def crop(h, w, cam, free=1.):
    """K1's canvas: the largest crop centred on the principal point with the aspect of the nearest C1 shape. Box, shape, photo pixels a canvas pixel (under 1 = the photo is too small). With `free` above 1 the canvas shrinks in steps of 14 px until that many photo pixels fall on one of its pixels."""
    import train_c1
    _, cx, cy = cam; a, b = min(cx, w-cx), min(cy, h-cy); H, W = train_c1.shape(b, a)
    while True:
        k = min(2*a/W, 2*b/H); cw, ch = int(W*k+1e-6), int(H*k+1e-6); r = min(cw/W, ch/H)
        if free == 1 or r >= free:
            break
        H, W = (int(v*r/free//14*14) for v in (H, W))
    return min(max(round(cx-cw/2), 0), w-cw), min(max(round(cy-ch/2), 0), h-ch), cw, ch, (H, W), r


def canvas(im, d, cam, free=1.):
    """Crop, then one even resize, never an enlargement. Returns picture, depth (nearest), focal, scale, crop corner; None if the photo is too small."""
    x, y, cw, ch, (H, W), k = crop(*d.shape, cam, free)
    return None if k < 1 else (cv2.resize(im[y:y+ch, x:x+cw], (W, H), interpolation=cv2.INTER_AREA), cv2.resize(d[y:y+ch, x:x+cw], (W, H), interpolation=cv2.INTER_NEAREST), cam[0]*H/ch, H/ch, (x, y))


def big(r):
    z = np.load(r['p']); K = z['K']; return crop(*z['rgb'].shape[:2], (float(K[1, 1]), float(K[0, 2]), float(K[1, 2])))[-1] >= 1


def warp(q, o, s, at, hw, what=('rgb',)):
    """Object crop scaled by s about its foot point, which lands on `at`. Colours are averaged over the object's own pixels only, so nothing of the donor's background comes along; the mask's edge pixels are covered in part. Returns pictures, cover, depth."""
    H, W = hw; m = q['m'].astype(np.float32); fx, fy = o['x']-o['off'][0], o['y']-o['off'][1]; M = np.float64([[s, 0, at[0]-.5-s*(fx-.5)], [0, s, at[1]-.5-s*(fy-.5)]]); sg = .5*math.sqrt(max(0, 1/s**2-1)); p = int(3*sg)+2; M[:, 2] -= s*p; pad = lambda x: cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_CONSTANT); g = lambda x: cv2.warpAffine(cv2.GaussianBlur(x, (0, 0), sg) if sg > .05 else x, M, (W, H), flags=cv2.INTER_LINEAR)
    a = g(pad(m)); return [g(pad(q[k].astype(np.float32)*m[..., None]))/np.maximum(a, 1e-3)[..., None] for k in what], np.clip(a, 0, 1), cv2.warpAffine(pad(q['z']), M, (W, H), flags=cv2.INTER_NEAREST)


def paste(im, x, a):
    return np.clip(im*(1-a[..., None])+x*a[..., None], 0, 255).round().astype(np.uint8)


def grid(z, f):
    """Level foot points of the host, every 7 rows and 14 columns: x, y, depth, normal."""
    H, W = z.shape; o = []
    for y in range(H//4, H-6, 7):
        for x in range(14, W-13, 14):
            if z[y, x] > 0:
                g = floor(z, (f, W/2, H/2), x, y, max(12, .05*H))
                if level(g):
                    o.append((x, y, g[0], *g[1]))
    return np.array(o).reshape(-1, 6)


def fits(o, s, at, hw):
    x0, y0, bw, bh = o['box']; return at[0]-s*(o['x']-x0) >= 2 and at[0]+s*(x0+bw-o['x']) <= hw[1]-2 and at[1]-s*(o['y']-y0) >= 2


def place(c, P, O, work, r, used, seed):
    """First object that can stand in this host. Order: class with the fewest pairs so far, then the least used object, then hash. Returns object, foot point, scale at k = 1, target depth, doses."""
    _, z, f, *_ = c; H, W = z.shape; th = np.degrees(np.arctan((P[:, 1]-H/2)/f)); rng = np.random.default_rng(seed); n = 0
    for o in sorted(O, key=lambda o: (used['class', o['word']], used[o['key']], sha(f"x1:{r['id']}|{o['key']}"))):
        if used[o['key']] >= REUSE or (o['g'], o['scene']) == (r['g'], r['scene']):
            continue
        s = f/o['f']*o['z']/P[:, 2]; k = (abs(th-o['row']) <= ROW) & (abs(np.log(P[:, 2]/o['z'])) <= DZ) & (P[:, 3:]@o['n'] >= math.cos(math.radians(TILT))) & (s*FIT[-1] <= 1) & (s*o['box'][3] >= MINHOST*H)
        if not k.any():
            continue
        q = None
        for i in rng.permutation(np.nonzero(k)[0])[:12]:
            at, S = (float(P[i, 0]), float(P[i, 1])), float(s[i]); K = []
            for d in DOSES:
                if d*S > 1 or not fits(o, d*S, at, (H, W)):
                    if d <= FIT[-1]:
                        break
                    continue
                q = q or dict(np.load(f"{work}/obj/{o['key']}.npz")); _, a, y = warp(q, o, d*S, at, (H, W), ()); m = (a > .5) & (y > 0); u = m & (z > 0); y = P[i, 2]+d*(y-o['z'])
                if u.sum() < .5*m.sum() or (z[u] < (1-NEAR)*y[u]).mean() > .01:
                    if d <= FIT[-1]:
                        break
                    continue
                K.append(d)
            n += 1
            if len(K) >= 4:
                return o, q, at, S, float(P[i, 2]), K
        if n > 400:
            break
    return None


def pair(c, z, o, q, at, S, K):
    """All pictures of one pair and the pixels where depth is read: known truth, outside every mask, 7 px away from it."""
    im, d, *_ = c; H, W = d.shape; A, B, un, inn = [], [], np.zeros((H, W), bool), None
    for k in K:
        (x, y), a, _ = warp(q, o, k*S, at, (H, W), ('rgb', 'scr')); A.append(paste(im, x, a)); B.append(paste(im, y, a)); un |= a > 0; inn = a > .99 if inn is None else inn & (a > .99)
    return dict(host=im, obj=np.array(A), scr=np.array(B), z=d, out=(cv2.dilate(un.astype(np.uint8), np.ones((15, 15))) == 0) & (d > 0), inn=inn, doses=np.array(K))


def own(o, q):
    """Control (b): the object cut and re-pasted in its own photo, same place, k = 1, through the same code."""
    im, d, cam = read(o); c = canvas(im, d, cam)
    if c is None:
        return None
    s, (a, b) = c[3], c[4]; at = ((o['x']-a)*s, (o['y']-b)*s); H, W = c[1].shape
    if not fits(o, s, at, (H, W)) or at[1] > H:
        return None
    (x,), a, _ = warp(q, o, s, at, (H, W)); return dict(own0=c[0], own1=paste(c[0], x, a), ownout=(cv2.dilate((a > 0).astype(np.uint8), np.ones((15, 15))) == 0) & (c[1] > 0))


def grow(a):
    """Amendment 1: the object enlarged in its OWN photo by 1.19 and 1.41 about its foot point; the photo is shrunk first, so no object pixel is enlarged. k = 1 is the re-paste through the same code. Untouched photo only, if a rule refuses the arm."""
    o, work = a; q = dict(np.load(f"{work}/obj/{o['key']}.npz")); im, d, cam = read(o); c = canvas(im, d, cam, 1.42); im, d, f, s, (a, b) = c; at = ((o['x']-a)*s, (o['y']-b)*s); H, W = d.shape; A = [warp(q, o, k*s, at, (H, W), ())[1:] for k in OWN]; m = A[0][0] > .5; left = max(float((m & (a <= .5)).sum()/max(m.sum(), 1)) for a, _ in A[1:])
    def near(k, a, y):
        u = (a > .5) & (y > 0) & (d > 0) & ~m; return u.any() and (d[u] < (1-NEAR)*(o['z']+k*(y[u]-o['z']))).mean() > .01
    why = 'not inside' if not fits(o, OWN[-1]*s, at, (H, W)) or at[1] > H else 'under a tenth of the picture' if s*o['box'][3] < MINHOST*H else 'old outline uncovered' if left > .01 else 'something nearer' if any(near(k, *v) for k, v in zip(OWN[1:], A[1:])) else ''
    x = pair(c, 0, o, q, at, s, OWN) if not why else dict(host=im, obj=np.zeros((0, H, W, 3), np.uint8), scr=np.zeros((0, H, W, 3), np.uint8), z=d, out=d > 0, inn=np.zeros((H, W), bool), doses=np.zeros(0)); why = why or ('little truth outside' if x['out'].sum() < 500 else '')
    np.savez_compressed(f"{work}/own/{o['key']}.npz", **x); return dict(key=o['key'], family=o['family'], scene=o['scene'], id=o['id'], role=o['role'], obj=o['key'], word=o['word'], H=o['H'], dfam=o['family'], dscene=o['scene'], at=at, s=s, zt=o['z'], za=o['z'], f=f, hw=(H, W), doses=OWN, top=s*o['box'][3]/H, uncovered=round(left, 4), arm=not why, why=why)


def owns(work, n=16):
    O = [o for o in map(json.loads, open(f'{work}/objects.jsonl')) if o['used'] and not o['twin']]; os.makedirs(f'{work}/own', exist_ok=True)
    with mp.Pool(n) as p:
        L = p.map(grow, [(o, work) for o in O], 4)
    open(f'{work}/own.jsonl', 'w').writelines(json.dumps(x)+'\n' for x in L); G = [x for x in L if x['arm']]; c = lambda k: dict(collections.Counter(x[k] for x in G)); print('own photo: objects', len(L), 'refused', dict(collections.Counter(x['why'] for x in L if x['why'])), 'kept', len(G), 'classes', len(c('word')), c('word'), c('family'), 'sites', len({(x['family'], x['scene']) for x in G}), 'patches a picture, quartiles', np.percentile([x['hw'][0]*x['hw'][1]//196 for x in G], [0, 25, 50, 75, 100]).tolist() if G else '', flush=True)


def prep(r):
    im, d, cam = read(r); c = canvas(im, d, cam); return r, c, None if c is None else grid(c[1], c[2])


def tab(work, which):
    return [dict(json.loads(x), set=which) for x in open(f'{work}/{which}.jsonl')]


def pairs(work, which='main', A=None, npair=None, n=16):
    O = [o for o in map(json.loads, open(f'{work}/objects.jsonl')) if o['used'] and not o['twin']]; A = A or frames(work); out = f'{work}/{which}'; os.makedirs(out, exist_ok=True); used = collections.Counter(); L = []; npair = npair or (NPAIR if which == 'main' else 5); t0 = time.time(); fams = list(FAM)
    with mp.Pool(n) as pool:
        for f in fams:
            R = A.get(f, []); sites = list(dict.fromkeys(r['scene'] for r in R)); pil = set(sites[-NPILOT:]); R = [r for r in R if (r['scene'] in pil) == (which == 'pilot')]; got, why = collections.Counter(), collections.Counter(); cap = 2 if which == 'main' else 99
            for r, c, P in pool.imap(prep, R, 4):
                if sum(got.values()) >= npair:
                    break
                if got[r['scene']] >= cap:
                    continue
                if c is None or not len(P):
                    why['photo too small' if c is None else 'no level floor'] += 1; continue
                p = place(c, P, O, work, r, used, int(sha('x1:place:'+r['id'])[:8], 16))
                if p is None:
                    why['no object fits'] += 1; continue
                o, q, at, S, zt, K = p; x = pair(c, zt, o, q, at, S, K)
                if x['out'].sum() < 500:
                    why['little truth outside'] += 1; continue
                i = K.index(1.); e = abs(x['obj'][i].astype(int)-x['host']).mean(-1); e = float(e[e > 0].mean()) if e.any() else 0.
                if e < SEEN:
                    why['object hardly visible'] += 1; continue
                x.update(own(o, q) or {}); got[r['scene']] += 1; used[o['key']] += 1; used['class', o['word']] += 1; key = sha(f"x1:{f}:{r['id']}")[:16]; np.savez_compressed(f'{out}/{key}.npz', **x); L.append(dict(key=key, family=f, scene=r['scene'], id=r['id'], role=r['role'], obj=o['key'], word=o['word'], H=o['H'], dfam=o['family'], dscene=o['scene'], at=at, s=S, zt=zt, za=o['z'], f=c[2], hw=c[1].shape, doses=K, top=S*o['box'][3]/c[1].shape[0], cover=float((x['obj'][i] != x['host']).any(-1).mean()), contrast=round(e, 1), own='own0' in x))
            print(which, f, 'pairs', sum(got.values()), 'sites', len(got), 'photos tried', sum(got.values())+sum(why.values()), 'refused', dict(why), round(time.time()-t0), 's', flush=True)
    open(f'{work}/{which}.jsonl', 'w').writelines(json.dumps(x)+'\n' for x in L); c = collections.Counter(x['word'] for x in L)
    print(which, 'TOTAL pairs', len(L), 'classes', len(c), dict(c), 'different objects', len({x['obj'] for x in L}), 'donor sites', len({(x['dfam'], x['dscene']) for x in L}), 'with k = 2', sum(2. in x['doses'] for x in L), 'donor from the same family', sum(x['family'] == x['dfam'] for x in L), 'object height / picture height, quartiles', np.round(np.percentile([x['top'] for x in L], [0, 25, 50, 75, 100]), 2) if L else '')


def look(work, which, n=30):
    L = [x for x in tab(work, which) if x.get('arm', True)]; F = OWN if which == 'own' else FIT; os.makedirs(f'{work}/look', exist_ok=True); L = [L[i] for i in sorted(set(np.linspace(0, len(L)-1, min(n, len(L))).round().astype(int)))]
    for j in range(0, len(L), 6):
        S = []
        for x in L[j:j+6]:
            z = np.load(f"{work}/{which}/{x['key']}.npz"); h = 260; g = lambda im: cv2.resize(im, (round(im.shape[1]*h/im.shape[0]), h), interpolation=cv2.INTER_AREA); K = list(z['doses']); t = [z['host'], *(z['obj'][K.index(k)] for k in F), z['scr'][K.index(F[-1] if which == 'own' else 1.)]]+([z['own1']] if 'own1' in z.files else []); im = np.hstack([g(q) for q in t]); im = np.pad(im, ((22, 2), (0, max(0, 2400-im.shape[1])), (0, 0)))[:, :2400]; cv2.putText(im, f"{x['family']} <- {x['dfam']}  {x['word']} {x['H']:.2f} m at {x['zt']:.2f} m (donor {x['za']:.2f})   host | k {' | '.join('%.2f' % k for k in F)} | scrambled | re-paste", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1, cv2.LINE_AA); S.append(im)
        cv2.imwrite(f'{work}/look/{which}_{j//6}.jpg', np.vstack(S)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    if os.path.exists(f'{work}/objects.jsonl'):                       # up to 6 objects of every class, whole mask outlined
        O = [json.loads(x) for x in open(f'{work}/objects.jsonl')]; rows = []
        for w in WORDS:
            v = sorted((o for o in O if o['word'] == w and not o['twin']), key=lambda o: sha(o['key']))[:12]; T = []
            for o in v:
                q = np.load(f"{work}/obj/{o['key']}.npz"); im = np.where(q['m'][..., None], q['rgb'], q['rgb']//3); k = 170/max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); t = np.zeros((190, 180, 3), np.uint8); t[18:18+im.shape[0], :im.shape[1]] = im; cv2.putText(t, f"{w[:9]} {o['H']:.2f}m", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 0), 1, cv2.LINE_AA); T.append(t)
            rows += [np.hstack(T+[np.zeros((190, 180, 3), np.uint8)]*(12-len(T)))] if T else []
        if rows:
            cv2.imwrite(f'{work}/look/objects.jpg', np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- models and score
def predictor(name):
    import models
    m = models.load(name)
    def p(im, x):                  # depth and ln of the predicted focal in pixels of `im`. MoGe-2 as in K1: one token per 14 px patch, no resizing inside
        o = m.predict(im, None, **(dict(num_tokens=im.shape[0]*im.shape[1]//196) if name == 'moge2' else {})); v = o['fov_x']; return o['depth'], math.log(im.shape[1]/2/math.tan(math.radians(v)/2)) if 0 < v < 179 else math.nan
    return p


def lnp(p, im):
    p, f = p
    if p.shape != im.shape[:2]:
        p = cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.isfinite(p) & (p > 0), np.log(p), np.nan), f


def med(x):
    x = x[np.isfinite(x)]; return float(np.median(x)) if len(x) >= 100 else None


def redo(z, pred, x):
    a, b = (lnp(pred(z[k], x), z[k])[0] for k in ('own0', 'own1')); return med((b-a)[z['ownout']])


def run(work, out, names, pred=None):
    assert pred or len(names) == 1, 'one model a process'; L = tab(work, 'main')+tab(work, 'own'); os.makedirs(out, exist_ok=True)
    for name in names:
        path = f'{out}/{name}.jsonl'; done = {json.loads(x)['key'] for x in open(path)} if os.path.exists(path) else set(); p = pred[name] if pred else predictor(name); t0 = time.time(); n = 0
        with open(path, 'a') as F:
            for x in L:
                if x['key'] in done:
                    continue
                assert x['role'] == 'train'; z = np.load(f"{work}/{x['set']}/{x['key']}.npz"); z = {k: z[k] for k in z.files}; o, g = z['out'], z['z']; y0, f0 = lnp(p(z['host'], x), z['host']); num = lambda v: float(v) if math.isfinite(v) else None
                with np.errstate(divide='ignore'):
                    lg = np.where(g > 0, np.log(g), np.nan)
                d = dict(key=x['key'], e=med(y0-lg), ef=num(f0-math.log(x['f'])), lf=dict(obj=[], scr=[]), e_out=med((y0-lg)[o]), shift=dict(obj=[], scr=[]), e_k=dict(obj=[], scr=[]), inside=dict(obj=[], scr=[]), own=redo(z, p, x) if 'own0' in z else None)
                for a in ('obj', 'scr'):
                    for im in z[a]:
                        y, f = lnp(p(im, x), im); d['shift'][a].append(med((y-y0)[o])); d['lf'][a].append(num(f-f0)); d['e_k'][a].append(med((y-lg)[o])); d['inside'][a].append(med(y[z['inn']]))
                F.write(json.dumps(d)+'\n'); F.flush(); n += 1
                if n % 25 == 0:
                    print(name, n, len(L), round((time.time()-t0)/n, 2), 's/pair', flush=True)
        print('DONE', name, n, round(time.time()-t0), 's', flush=True)


def check(work, which, name, pred=None):
    """Pilot: seconds a picture, share of finite depth, predicted against true focal, re-paste control. No slope and no dose is touched. Of the own-photo arm only the photos that a rule dropped are read."""
    assert which != 'main'; L = [x for x in tab(work, which) if not x.get('arm', False)][:25]; p = pred or predictor(name); v, t, fin, fo = [], [], [], []
    for x in L:
        z = np.load(f"{work}/{which}/{x['key']}.npz")
        for _ in range(3):
            t0 = time.time(); y, f = lnp(p(z['host'], x), z['host']); t.append(time.time()-t0)
        fin.append(np.isfinite(y[z['out']]).mean()); fo.append(math.exp(f)/x['f']); v += [redo(z, p, x)] if 'own0' in z.files else []
    v = np.abs([a for a in v if a is not None]); print(f'CHECK {which} {name}: {np.median(t):.3f} s a picture (first {t[0]:.1f}), finite outside {np.min(fin):.3f} at worst, predicted / true focal {np.min(fo):.2f} to {np.max(fo):.2f}, median {np.median(fo):.2f} on {len(fo)}'+(f', re-paste |shift| median {np.median(v):.4f}, 90% {np.percentile(v, 90):.4f}, max {v.max():.4f} on {len(v)}' if len(v) else ''), flush=True)


def weights(R):
    """Pairs averaged within host site, sites equal within family, families equal."""
    n = collections.Counter((r['family'], r['scene']) for r in R); s = collections.Counter(f for f, _ in n); return np.array([1/n[r['family'], r['scene']]/s[r['family']]/len(s) for r in R])


def boot(R, v, draws=2000):
    """95% interval of the weighted mean, host sites redrawn within family."""
    g = np.random.default_rng(0); F = collections.defaultdict(lambda: collections.defaultdict(list)); [F[r['family']][r['scene']].append(x) for r, x in zip(R, v)]; M = [np.array([np.mean(x) for x in s.values()]) for s in F.values()]
    return np.percentile(np.mean([m[g.integers(len(m), size=(draws, len(m)))].mean(1) for m in M], 0), [2.5, 97.5])


def slope(y, K, F=FIT):
    x = np.log(F); y = [y[list(K).index(k)] for k in F]; return None if None in y else -float(np.polyfit(x, y, 1)[0])


def tall(R, x, e, draws=2000):
    """Report only (Amendment 1): slope of the untouched photo's error on x = ln height - class mean, within family; sites equal, families equal; 95% interval over sites."""
    g = np.random.default_rng(0); F = collections.defaultdict(lambda: collections.defaultdict(list)); [F[r['family']][r['scene']].append((a, b, a*a, a*b)) for r, a, b in zip(R, x, e)]; M = [np.array([np.mean(v, 0) for v in s.values()]) for s in F.values()]
    f = lambda Q: sum(q[..., 3]-q[..., 0]*q[..., 1] for q in Q)/sum(q[..., 2]-q[..., 0]**2 for q in Q); return [float(f([m.mean(0) for m in M])), *np.percentile(f([m[g.integers(len(m), size=(draws, len(m)))].mean(1) for m in M]), [2.5, 97.5]).tolist()]


def verdict(n, c, M):
    """The committed marks with Amendment 1. M: model -> arm (ARMS) -> net, lo, hi, star. Order when two could hold at once: not run, not read, kill, pass.
    Not read, kill and 'above 0' are read on ln Z in the cross-photo arm, as first written. A model counts as low only if it is low in all the arms named."""
    if n < 150 or c < 5:
        return 'NOT RUN: fewer than 150 pairs or 5 classes'
    V = [m['z'] for m in M.values()]; zero = sum(v['lo'] <= 0 <= v['hi'] for v in V); up = sum(v['lo'] > 0 for v in V); high = sum(v['net'] >= .8*v['star'] for v in V); low = [sum(all(m[a]['net'] <= .5*m[a]['star'] for a in A) for m in M.values()) for A in (['z'], ['z', 'z/f'], list(ARMS))]
    if zero >= 4:
        return 'NOT READ: interval includes 0 in %d models' % zero
    if high >= 3:
        return 'KILL: already well used in %d models' % high
    if up >= 2 and low[2] >= 3:
        return 'PASS: used too little in %d models on both readouts and in the own photo, above 0 in %d' % (low[2], up)
    if up >= 2 and low[1] >= 3:
        return 'PASTE DISBELIEVED: low in the cross-photo arm in %d models, also in the own photo in %d; no support for X1.4' % tuple(low[1:])
    return 'INCONCLUSIVE: at or under .5 beta* on ln Z in %d models, also on ln(Z/f) in %d, also in the own photo in %d; %d at or over .8, %d above 0' % (*low, high, up)


def score(work, out, names=MODELS):
    if os.path.exists(f'{out}/score.json'):
        raise SystemExit('already scored: one look only')
    L = {x['key']: x for q in ('main', 'own') for x in tab(work, q)}; O = [json.loads(x) for x in open(f'{work}/objects.jsonl')]; D = {m: {r['key']: r for r in map(json.loads, open(f'{out}/{m}.jsonl'))} for m in names}; assert all(set(d) == set(L) for d in D.values()), 'runs not complete'
    sH, half, mu = {}, {}, {}
    for w in {x['word'] for x in L.values()}:
        h = np.log([o['H'] for o in O if o['word'] == w and not o['twin']]); a, b = np.percentile(h, [16, 84]); sH[w], half[w], mu[w] = float(h.std(ddof=1)), float(b-a)/2, float(h.mean())
    def sl(m, k, a, r):            # slope of picture kind a, readout r: 0 = ln Z, 1 = ln(Z / predicted focal)
        d, x = D[m][k], L[k]; return slope([None if None in (u, v) else u-r*v for u, v in zip(d['shift'][a], d['lf'][a])], x['doses'], OWN if x['set'] == 'own' else FIT)
    good = {k for k, x in L.items() if x.get('arm', True) and all(None not in (D[m][k]['e'], D[m][k]['ef'], *(sl(m, k, a, r) for a in ('obj', 'scr') for r in (0, 1))) for m in names)}; M, X = {m: {} for m in names}, {}
    for q in ('own', 'main'):      # main last: its R, w and key serve the report below
        key = [k for k in L if k in good and L[k]['set'] == q]; R = [L[k] for k in key]; w = weights(R); n = collections.Counter(r['word'] for r in R); print(q, 'pairs', sum(x['set'] == q and x.get('arm', True) for x in L.values()), 'read by all models', len(R), 'sites', dict(collections.Counter(f for f, _ in {(r['family'], r['scene']) for r in R})), 'classes', dict(n))
        for m, (t, (_, r)) in ((m, v) for m in names for v in ARMS.items() if v[1][0] == q):
            a, b = np.array([(sl(m, k, 'obj', r), sl(m, k, 'scr', r)) for k in key]).T; v = a-b; e = np.array([D[m][k]['e']-r*D[m][k]['ef'] for k in key]); sm = math.sqrt(w@(e-w@e)**2); st = lambda s, u=sm: float(w@[u**2/(u**2+s[r['word']]**2) for r in R]); lo, hi = boot(R, v); M[m][t] = dict(net=float(w@v), lo=float(lo), hi=float(hi), star=st(sH), obj=float(w@a), obj_ci=boot(R, a).tolist(), scr=float(w@b), scr_ci=boot(R, b).tolist(), sm=sm, star_half_range=st(half))
    print('sd of ln height', {a: (round(sH[a], 3), round(half[a], 3)) for a in sorted(sH)}, '(plain sd, used; half of 16-84% range, only shown)')
    for m in names:
        v = np.array([sl(m, k, 'obj', 0)-sl(m, k, 'scr', 0) for k in key]); o = [abs(D[m][k]['own']) for k in key if D[m][k]['own'] is not None]
        i1 = [L[k]['doses'].index(1.) for k in key]; E = [np.array([abs(D[m][k]['e_out']) for k in key])]+[np.array([abs(D[m][k]['e_k'][q][i]) for k, i in zip(key, i1)]) for q in ('obj', 'scr')]; bad = E[0] >= np.quantile(E[0], 2/3); X[m] = dict(repaste=float(np.median(o)) if o else None)
        for t, s in (('all', bad | True), ('worst third', bad), ('others', ~bad)):
            Q = [r for r, i in zip(R, s) if i]; q = weights(Q); X[m][t] = [float(q@E[0][s]), float(q@(E[1]-E[0])[s]), boot(Q, (E[1]-E[0])[s]).tolist(), float(q@(E[2]-E[0])[s])]
        for t in ('family', 'word'):
            X[m][t] = {f: (round(float(np.mean([x for r, x in zip(R, v) if r[t] == f])), 3), sum(r[t] == f for r in R)) for f in sorted({r[t] for r in R})}
        X[m]['same donor family'], X[m]['other'] = (float(np.mean(v[s])) if s.any() else None for s in (np.array([(r['family'] == r['dfam']) == t for r in R]) for t in (True, False))); X[m]['curve'] = {q: {round(k, 2): round(float(np.mean([D[m][x]['shift'][q][L[x]['doses'].index(k)] for x in key if k in L[x]['doses'] and D[m][x]['shift'][q][L[x]['doses'].index(k)] is not None])), 4) for k in DOSES} for q in ('obj', 'scr')}
        Q = [x for k, x in L.items() if x['set'] == 'own' and None not in (D[m][k]['e'], D[m][k]['ef'])]; X[m]['tall'] = [tall(Q, [math.log(x['H'])-mu[x['word']] for x in Q], [D[m][x['key']]['e']-r*D[m][x['key']]['ef'] for x in Q]) for r in (0, 1)]
        for t, q in M[m].items():
            print(f"{m:24s} {t:8s} beta_net {q['net']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]  beta* {q['star']:.3f}  ratio {q['net']/q['star']:+.2f} | object {q['obj']:+.3f} scrambled {q['scr']:+.3f} | sigma_m {q['sm']:.3f}")
        print('   not marks: re-paste median |shift|', X[m]['repaste'], 'error of the untouched photo on ln height - class mean, ln Z and ln(Z/f):', np.round(X[m]['tall'], 3).tolist(), 'on', len(Q), {t: X[m][t] for t in ('all', 'worst third', 'others')}, X[m]['family'], X[m]['word'], X[m]['curve'], 'same / other donor family', X[m]['same donor family'], X[m]['other'])
    t = verdict(len(R), len({r['word'] for r in R}), M); json.dump(dict(verdict=t, pairs=len(R), models=M, extra=X, sigma_H=sH, half_range_H=half), open(f'{out}/score.json', 'w'), indent=1); print('VERDICT', t); return t, M, X


# ---------------------------------------------------------------- self test
def selftest(work):
    """Rooms with a floor (some cameras tilted) and a back wall; flat objects of 6 classes, each class one colour, true heights spread by .10 in ln. Fake models know the truth, have a scale error of sd .16, and move toward an object's vote with a chosen weight beta.
    They know an object by its fixed block pattern, which scrambling destroys, and they also react a little to any pasted patch, which the scrambled control must remove.
    Amendment 1: they may answer with the focal instead of the depth (phi), may trust the object more in its own photo, and their error on untouched photos falls by .3 of (ln height - class mean)."""
    import shutil
    shutil.rmtree(work, ignore_errors=True); g = np.random.default_rng(1); H0 = dict(zip(WORDS[:6], (.9, .5, .75, .6, .55, 1.1))); C = {w: np.array(c) for w, c in zip(H0, ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)))}; TP = np.random.default_rng(5).permutation(32).reshape(8, 4) < 16; T1 = {}; fam = {}; tg = collections.defaultdict(list)
    for f in [*FAM, 'CARLA', 'Argoverse2']:
        d = f'{work}/src/{f}'; os.makedirs(d); I = []; fam[f] = (d,)
        for s in range(60 if f in FAM else 3):
            for v in range(2):
                name = f"{'indoor' if f == 'PanoInfinigen' else 's'}_{s:03d}"; w, h = 1000, 750; fo = g.uniform(750, 950); pt = g.uniform(0, .25); hc = g.uniform(1.2, 1.6); Y, X = (np.mgrid[:h, :w]+.5); y, x = (Y-h/2)/fo, (X-w/2)/fo; up = np.cos(pt)*y+np.sin(pt); fw = np.cos(pt)-np.sin(pt)*y; D = g.uniform(5, 8); z = np.where(up > 1e-3, np.minimum(hc/np.maximum(up, 1e-3), D/fw), D/fw); im = np.clip(120+20*np.sin(X/9)[..., None]+g.normal(0, 6, (h, w, 3)), 0, 255)
                M = np.zeros((2, h, w), bool); ws = g.choice(list(H0), 2, replace=False)
                for j, c in enumerate(ws):                     # upright board at ground distance L, base on the floor
                    L = g.uniform(2, 4); Hh = H0[c]*np.exp(g.normal(0, .1)); yb = L*np.sin(-pt)+hc*np.cos(pt); zb = L*np.cos(pt)+hc*np.sin(pt); yt = L*np.sin(-pt)+(hc-Hh)*np.cos(pt); zt = L*np.cos(pt)+(hc-Hh)*np.sin(pt); zo = L/fw; v0, v1 = yt/zt*fo+h/2, yb/zb*fo+h/2; u = (.28+.44*j)*w+g.uniform(-40, 40); hw = .3*Hh/L*fo; m = (Y > v0) & (Y < v1) & (abs(X-u) < hw); M[j] = m; z = np.where(m, zo, z); im[m] = np.where(TP[np.clip((8*(Y-v0)/(v1-v0)).astype(int), 0, 7), np.clip((4*(X-u+hw)/2/hw).astype(int), 0, 3)][m][:, None], C[c], C[c]*.15); T1[f, f'{name}/{v}', j] = (Hh, c)
                p = f'{name}__{v}.npz'; np.savez(f'{d}/{p}', rgb=im.astype(np.uint8), depth=z.astype(np.float32), K=np.float32([[fo, 0, w/2], [0, fo, h/2], [0, 0, 1]]), mask=M, word=ws); I.append(dict(id=f'{name}/{v}', family=f, scene=name, npz=p)); tg[f].append(dict(id=f'{name}/{v}', v=0, img='x', hw=[h, w], family=f, scene=name, e=.0 if g.random() > .02 else 1.5, al=.05))
        open(f'{d}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); os.makedirs(f'{work}/c1/{f}'); open(f'{work}/c1/{f}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in tg[f])
    import train_c1
    tgt = [f'{work}/c1/{f}' for f in tg]; A = frames(work, tgt, fam); ro = train_c1.roles([r for r in sum(tg.values(), []) if abs(r['e']) < 1]); n = sum(map(len, A.values())); assert n and all(ro[r['g'], r['scene']] == 'train' for R in A.values() for r in R) and n < sum(ro[train_c1.fam(r)[0], r['scene']] != 'x' for r in sum(tg.values(), []) if r['family'] in FAM and abs(r['e']) < 1)
    try:
        read(dict(A['Hypersim'][0], role='gate')); raise SystemExit('gate site was read')
    except AssertionError:
        pass
    D = donors(A, 4); cur = [0]
    def find(im, words):
        r = D[cur[0]]; cur[0] += 1; z = np.load(r['p']); assert (z['rgb'] == im).all(); return [(str(w), .9, m) for w, m in zip(z['word'], z['mask'])]
    detect(work, find, D); objects(work, 4); O = [json.loads(x) for x in open(f'{work}/objects.jsonl')]; e = np.array([math.log(o['H']/T1[o['family'], o['id'], int(o['key'].split('_')[1])][0]) for o in O]); print('objects', len(O), 'height error: median %+.4f, 95%% within %.4f (a tilted camera shortens or lengthens by pixels x Z / f)' % (np.median(e), np.percentile(abs(e), 95))); assert len(O) > 300 and np.percentile(abs(e), 95) < .09
    pairs(work, 'pilot', A, 2, 4); pairs(work, 'main', A, 34, 4); owns(work, 4); look(work, 'main', 6); look(work, 'own', 6); L = [json.loads(x) for x in open(f'{work}/main.jsonl')]; pil = {(x['family'], x['scene']) for x in map(json.loads, open(f'{work}/pilot.jsonl'))}; assert not pil & {(x['family'], x['scene']) for x in L} and not any(x['scene'] == x['dscene'] and x['family'] == x['dfam'] for x in L)
    er, px = [], []; tr = {o['key']: T1[o['family'], o['id'], int(o['key'].split('_')[1])][0] for o in O}; bh = {o['key']: o['box'][3] for o in O}
    for x in L[::7]:               # geometry of the paste, measured on the picture itself
        z = np.load(f"{work}/main/{x['key']}.npz")
        for k, im in zip(z['doses'], z['obj']):
            m = (im != z['host']).any(-1); y = np.nonzero(m.any(1))[0]; n = y[-1]-y[0]+1; px.append(n-k*x['s']*bh[x['obj']]); er.append(math.log((n-1)*x['zt']/x['f']/(k*tr[x['obj']]))); assert abs(y[-1]+1-x['at'][1]) <= 1.5 and not (m & z['out']).any()
    print('pasted rows minus k x scale x donor rows: %.1f to %.1f px (the soft edge adds up to 1.5 px at each end); pasted height x Z_T / f against k x true height: median %+.4f, 95%% within %.4f' % (min(px), max(px), np.median(er), np.percentile(np.abs(er), 95))); assert min(px) > -1 and max(px) < 3.5 and abs(np.median(er)) < .04
    Q = tab(work, 'own'); G = [x for x in Q if x['arm']]; assert len(G) > 100 and all(x['s']*OWN[-1] <= 1 and x['uncovered'] <= .01 for x in G); rows = []
    for x in G[::7]:               # own photo: foot and centre stay, height grows k times, the old outline is covered, no truth pixel is touched
        z = np.load(f"{work}/own/{x['key']}.npz"); v = x['at'][1]-x['s']*bh[x['key']]
        for k, im in zip(OWN[1:], z['obj'][1:]):
            m = (im != z['host']).any(-1); y = np.nonzero(m.any(1))[0]; rows.append(x['at'][1]-y[0]-k*x['s']*bh[x['key']]); assert y[0] < v-3 and not (m & z['out']).any()
    print('own photo: pasted height above the foot minus k x scale x donor rows: %.1f to %.1f px' % (min(rows), max(rows))); assert min(rows) > -2 and max(rows) < 2
    t = np.random.default_rng(3); y = t.normal(0, .3, 300); q = tall([dict(family='AB'[i % 2], scene=str(i//4)) for i in range(300)], y, -.3*y+np.arange(300) % 2+t.normal(0, .02, 300)); assert abs(q[0]+.3) < .02 and q[1] < -.3 < q[2]; hold = {}
    def fake(beta, seed, phi=0., bown=None, other=.10):
        """beta: weight of the object's vote on ln Z; phi: the part answered with a longer focal; bown: beta in the object's own photo."""
        r = np.random.default_rng(seed)
        def p(im, x):
            if x['key'] not in hold:
                q = np.load(f"{work}/{x['set']}/{x['key']}.npz"); hold.clear(); hold[x['key']] = {k: q[k] for k in ('host', 'z', 'own0', 'own1') if k in q.files}
            q = hold[x['key']]; own = x['set'] == 'own'
            if im.shape != q['z'].shape+(3,) or any(k in q and (im == q[k]).all() for k in ('own0', 'own1')):
                return np.full(im.shape[:2], 2.)*np.exp(r.normal(0, .001)), 6.
            g = np.random.default_rng(int(x['key'][:8], 16)+seed); e, ef = float(g.normal(.03, .16)), float(g.normal(0, .05)); e -= .3*math.log(x['H']/H0[x['word']])*own; d = (im != q['host']).any(-1); v = 0.; s = e
            if d.any():
                y = np.nonzero(d.any(1))[0]; h = x['at'][1]-y[0] if own else y[-1]-y[0]+1; c = np.nonzero(d.any(0))[0]; b = cv2.resize(im[y[0]:max(y[-1]+1, int(x['at'][1])), c[0]:c[-1]+1].max(-1), (4, 8), interpolation=cv2.INTER_AREA).astype(float); seen = np.corrcoef(b.ravel(), TP.ravel())[0, 1] > .75
                v = -math.log(h/x['s']/bh[x['key']]) if own else math.log(x['f']*H0[x['word']]/h)-math.log(x['zt'])-e; v *= seen; s = e-other*math.log(h/100)+(bown if own and bown is not None else beta)*v
            return np.where(q['z'] > 0, q['z'], 5.)*np.exp(s+r.normal(0, .02)), math.log(x['f'])+ef-phi*v
        return p
    bs = .16**2/(.16**2+.10**2); ans = {}; C = (('used too little', .3*bs, 0., None, 'PASS'), ('well used', bs, 0., None, 'KILL'), ('not used', 0., 0., None, 'NOT READ'), ('in between', .65*bs, 0., None, 'INCONCLUSIVE'), ('hidden in the focal', .3*bs, .6*bs, None, 'INCONCLUSIVE'), ('own photo only', .3*bs, 0., .9*bs, 'PASTE DISBELIEVED')); P = []
    for j, (case, b, phi, bo, want) in enumerate(C):
        P.append(mp.get_context('fork').Process(target=run, args=(work, f'{work}/out{j}', MODELS, {m: fake(b, 10*i+7, phi, bo) for i, m in enumerate(MODELS)}))); P[-1].start()
    [q.join() for q in P]; assert not any(q.exitcode for q in P)
    for j, (case, b, phi, bo, want) in enumerate(C):
        o = f'{work}/out{j}'; t, M, X = score(work, o); bo = b if bo is None else bo; T = {'z': b, 'z/f': b+phi, 'own z': bo, 'own z/f': bo+phi}; print(f'== {case}: true beta', {a: round(v, 3) for a, v in T.items()}, f'beta* {bs:.3f} ->', t); ans[case] = t.startswith(want); assert all(abs(m[a]['net']-T[a]) < .04 for m in M.values() for a in T) and all(abs(m[a]['star']-bs) < .12 for m in M.values() for a in T), M; assert sum(q[1] < -.3 < q[2] for x in X.values() for q in x['tall']) >= 7, [x['tall'] for x in X.values()]
    try:
        score(work, o); raise SystemExit('second look allowed')
    except SystemExit as x:
        assert 'already' in str(x)
    assert verdict(149, 9, M).startswith('NOT RUN') and verdict(300, 4, M).startswith('NOT RUN'); print('SELF TEST', ans, 'OK' if all(ans.values()) else 'FAILED'); return 0 if all(ans.values()) else 1


def main(argc, *argv):
    cv2.setNumThreads(1); c = argv[1] if argc > 1 else ''
    if c == 'selftest':
        return selftest(argv[2] if argc > 2 else '/tmp/x1_size')
    if c == 'detect':
        os.environ.setdefault('HF_HUB_OFFLINE', '1'); detect(argv[2])
    elif c == 'objects':
        objects(argv[2])
    elif c == 'pairs':
        owns(argv[2]) if argc > 3 and argv[3] == 'own' else pairs(argv[2], argv[3] if argc > 3 else 'main')
    elif c == 'look':
        look(argv[2], argv[3])
    elif c == 'check':
        check(argv[2], argv[3], argv[4])
    elif c == 'run':
        run(argv[2], argv[3], argv[4:])
    elif c == 'score':
        score(argv[2], argv[3])
    else:
        print(__doc__); return 2
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
