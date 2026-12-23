"""K7 (X1.15): does lens blur give scale if the aperture, the focal length and a sharp F16 frame are known? CPU only. Open choices: experiments/X1/K7/NOTES.md
usage: python x1_blur.py selftest                               made-up scenes: one set must pass, two must be killed
       python x1_blur.py get <work dir> pilot|dev               fetch frames from the public ZEDD archive (range reads); judge-half scenes are refused
       python x1_blur.py member <work dir> <model>              one ensemble member on the four pilot photos (CPU, no intrinsics)
       python x1_blur.py pilot <work dir> <out dir>             the four scenes that are not in any panel; truth may be used there
       python x1_blur.py check <work dir> <out dir>             dev scenes, no truth, no scale, no usable count: files, sharpness order, registration, timing
       python x1_blur.py score <work dir> <out dir>             ONE look at the dev scenes
Thin lens, distances from the entrance pupil: blur diameter in px = A f |1/Z - 1/Z0|, A = f_mm/N. With Z = S Z_rel the slope against 1/Z_rel is A f / S. The focus distance is fitted, never read."""
import glob
import json
import os
import re
import shutil
import sys
import time

import cv2
import numpy as np

VO = os.environ.get('VO', f"/common/users/{os.environ.get('USER')}/vo")
PILOT = ['val_0004', 'val_0015', 'val_0028', 'val_0042']       # viewed in Gate 1's data checks, then dropped from every panel
URL = 'https://huggingface.co/datasets/venkatsubra/ZEDD/resolve/main/ZEDD.zip'
F_MM, N, NREF, RUN = 50., 2.8, 16., 5                           # Sony FE 50 mm F1.4 GM (ZEDD paper); focus run 5 = the run the panel's F16 photo comes from
WIN, CELL, EDGE, JUMP = 41, 24, .03, .15                       # window px, one edge per cell, relative gradient per px, largest ln-depth range around an edge
GRID = np.r_[0, .75*1.12**np.arange(40)]                       # candidate diameters, 0 to 62 px at 1824 px width
SHAPE_SD = .06                                                  # assumed ln-depth shape error of the ensemble (aligned AbsRel about .05 indoors): only for sd_shape, which decides nothing
SD_MAX, MIN_EDGES, MIN_BLOCKS, MIN_BLUR = .20, 40, 4, 2.       # usable: own error estimate below the kill mark, enough edges, and blur that changes by 2 px or more (10th to 90th percentile)


def disc(I, c):
    """Mean over a disc of diameter c px (area-sampled)."""
    if c < .3:
        return I
    n = int(np.ceil(c/2+.5)); s = 8; g = (np.arange((2*n+1)*s)+.5)/s-n-.5; k = (g[:, None]**2+g[None]**2 <= c*c/4).astype(np.float32).reshape(2*n+1, s, 2*n+1, s).mean((1, 3))
    return cv2.filter2D(I, cv2.CV_32F, k/k.sum(), borderType=cv2.BORDER_REFLECT)


def green(bgr, wh):
    g = bgr[..., 1].astype(np.float32)/255; g = np.where(g <= .04045, g/12.92, ((g+.055)/1.055)**2.4).astype(np.float32); sat = (bgr.max(2) >= 250).astype(np.float32)
    return (cv2.resize(g, wh, interpolation=cv2.INTER_AREA), cv2.resize(sat, wh, interpolation=cv2.INTER_AREA)) if g.shape[::-1] != wh else (g, sat)


box = lambda x, w=WIN: cv2.boxFilter(np.asarray(x, np.float64), -1, (w, w), borderType=cv2.BORDER_REFLECT)


def edges(I, sat, lz):
    """Strongest F16 edge in each cell, away from depth jumps, clipped pixels and the frame."""
    G = cv2.GaussianBlur(I, (0, 0), 1); g = np.hypot(cv2.Sobel(G, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(G, cv2.CV_32F, 0, 1, scale=.125))/np.maximum(box(I), 1e-3); h, w = I.shape
    q = np.where(np.isfinite(lz), lz, 1e3).astype(np.float32); K = np.ones((2*WIN-1, 2*WIN-1), np.uint8); ok = (cv2.dilate(q, K)-cv2.erode(q, K) < JUMP) & (box(sat) < .02) & (box(I) > .004); m = WIN; ok[:m] = ok[-m:] = False; ok[:, :m] = ok[:, -m:] = False
    g = np.where(ok, g, 0)[:h//CELL*CELL, :w//CELL*CELL]; t = g.reshape(h//CELL, CELL, w//CELL, CELL).transpose(0, 2, 1, 3).reshape(-1, CELL*CELL); i = t.argmax(1); a = np.arange(len(t)); v = t[a, i] > EDGE
    return (a//(w//CELL)*CELL+i//CELL)[v], (a % (w//CELL)*CELL+i % CELL)[v]


def match(I16, I28, y, x, r=N/NREF):
    """Blur diameter c at each edge: F16 blurred by c must equal F2.8 blurred by r c (both are then the sharp scene blurred by c and r c). Only a local gain is free."""
    J = np.empty((len(GRID), len(y)))
    for k, c in enumerate(GRID):
        a, b = disc(I16, c).astype(np.float64), disc(I28, r*c).astype(np.float64); ma, mb = box(a)[y, x], box(b)[y, x]; g = mb/ma; J[k] = (box(b*b)[y, x]-2*g*box(a*b)[y, x]+g*g*box(a*a)[y, x])/mb**2
    J = np.maximum(J, 1e-9); i = np.clip(J.argmin(0), 1, len(GRID)-2); a = np.arange(len(y)); u, v, w = J[i-1, a], J[i, a], J[i+1, a]; p0, p1, p2 = GRID[i-1], GRID[i], GRID[i+1]
    d1, d2 = (v-u)/(p1-p0), (w-v)/(p2-p1); s = (d2-d1)/(p2-p0); c = np.where(s > 0, (p0+p1)/2-d1/np.where(s > 0, 2*s, 1), p1); c = np.clip(c, p0, p2); c = np.where(J.argmin(0) == 0, np.minimum(c, p1), c)
    at = lambda q: np.array([np.interp(t, GRID, J[:, n]) for n, t in enumerate(q)]); m = J.min(0); lo, hi = np.minimum(c/1.25, c-.75), np.maximum(c*1.25, c+.75)
    return c, (at(hi) > 2*m) & ((lo <= 0) | (at(np.maximum(lo, 0)) > 2*m)) & (hi < GRID[-1])


def wmed(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, c[-1]/2)]


def vee(x, c, n=120):
    """min over slope a and corner x0 of sum |a |x - x0| - c|: grid over x0, weighted median for a. The corner may lie in front of everything (x0 far above all x), not behind infinity."""
    b = (np.inf, 0, 0); t = 1.3*np.percentile(x, 99)
    for x0 in np.r_[np.linspace(0, t, n), t*np.geomspace(1.02, 15, n//2)]:
        d = np.maximum(abs(x-x0), 1e-6); a = wmed(c/d, d); L = np.abs(a*d-c).sum()
        if L < b[0]:
            b = (L, a, x0)
    return b[1:]


def fit(c, lz, y, x, hw, k):
    """ln S from edges; k = A f in px. sd = 200 redraws of the 6 x 4 image blocks (decides usable); sd_shape = the same with a new smooth shape error in each draw (reported only)."""
    q = np.exp(-lz); s = np.exp(np.median(lz)) if len(lz) else 1.; q = q*s; B = x*6//hw[1]+6*(y*4//hw[0]); U = np.unique(B); o = dict(edges=len(c), blocks=len(U), ln_s=None, sd=None, usable=False)
    if len(c) < MIN_EDGES or len(U) < MIN_BLOCKS:
        return o
    a, x0 = vee(q, c); I = [np.where(B == u)[0] for u in U]

    def spread(m):
        g = np.random.default_rng(0); D = []
        for _ in range(200):
            e = cv2.resize(g.normal(size=(4, 5)), (hw[1]//8, hw[0]//8), interpolation=cv2.INTER_CUBIC); e = m*(e-np.median(e))/e.std(); j = np.concatenate([I[t] for t in g.integers(len(I), size=len(I))]); D.append(vee((q*np.exp(-e[y//8, x//8]))[j], c[j], 60)[0])
        return float(np.log(np.maximum(D, 1e-9)).std())
    o.update(ln_s=float(np.log(k/s/max(a, 1e-9))), sd=spread(0), sd_shape=spread(SHAPE_SD), z0_rel=float(s/max(x0, 1e-9)), slope=float(a*s)); o['usable'] = bool(o['sd'] <= SD_MAX and np.ptp(np.percentile(c, [10, 90])) >= MIN_BLUR); return o


def measure(b16, b28, lz, k):
    h, w = lz.shape; (A, sa), (B, sb) = green(b16, (w, h)), green(b28, (w, h)); y, x = edges(A, np.maximum(sa, sb), lz); c, ok = match(A, B, y, x); o = fit(c[ok], lz[y, x][ok], y[ok], x[ok], (h, w), k); o['candidates'] = len(y)
    return o, dict(y=y, x=x, c=c, ok=ok, lz=lz[y, x])


def verdict(R):
    """R: dicts with usable and err = ln(S from blur / S true)."""
    e = np.array([r['err'] for r in R if r['usable']]); n = len(R); sd = float(e.std(ddof=1)) if len(e) > 2 else None; share = len(e)/n; ok = share >= .5 and sd is not None and sd <= .20
    o = dict(scenes=n, usable=len(e), share=round(share, 3), sd=sd, mean=float(e.mean()) if len(e) else None, robust_sd=float(1.4826*np.median(abs(e-np.median(e)))) if len(e) else None, verdict='PASS' if ok else 'KILL')
    if sd is not None:
        g = np.random.default_rng(0); o['sd_ci'] = [float(v) for v in np.percentile([e[g.integers(len(e), size=len(e))].std(ddof=1) for _ in range(2000)], [2.5, 97.5])]
    return o


# ---- ZEDD
def halves():
    return {r['scene']: r['half'] for r in map(json.loads, open(f'{VO}/data/r4/B/blind/index.jsonl')) if r['family'] == 'ZEDD'}


def scenes(which):
    H = halves(); assert not set(PILOT) & set(H); return PILOT if which == 'pilot' else sorted(s for s in H if H[s] == 'dev')


def frame(work, q, f, run=RUN):
    p = glob.glob(f'{work}/val/{q}/focus_stack/img_run_{run}_*_F{f}.jpg'); assert len(p) == 1, (q, f, run, p); return cv2.imread(p[0])


def turn(K, w, h):
    """The rotation used by recenter.py: centre ray of the photo -> optical axis."""
    a = np.linalg.inv(K) @ [w/2, h/2, 1]; a /= np.linalg.norm(a); v = np.cross(a, [0, 0, 1]); X = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+X+X @ X/(1+a[2])


def back(M, hw, Kt, K, W, H, log=False):
    """A map of the recentred photo (Kt at size hw) seen from the original one; with log, ln depth along the original axis."""
    R = turn(K, W, H); y, x = np.mgrid[:H, :W]; q = (Kt @ R @ np.linalg.inv(K) @ np.stack([x.ravel()+.5, y.ravel()+.5, np.ones(x.size)])); z = q[2].reshape(H, W); u, v = (q[0].reshape(H, W)/z).astype(np.float32), (q[1].reshape(H, W)/z).astype(np.float32); sx, sy = M.shape[1]/hw[1], M.shape[0]/hw[0]
    o = cv2.remap(M.astype(np.float32), u*sx-.5, v*sy-.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); o[(u < 0) | (v < 0) | (u >= hw[1]) | (v >= hw[0])] = np.nan; return o-np.log(z) if log else o      # Kt has a last row of 0 0 1, so q[2] is the turned ray's z


def given(q, shape_dir, panel):
    """K at depth-map size, the ensemble's ln depth on that grid, and the recentred F16 photo for the registration check. No truth."""
    K = np.loadtxt(f'{VO}/data/zedd/raw/val/{q}/gt/K.txt').reshape(3, 3); W, H = 1824, 1216; b = np.load(f'{shape_dir}/ZEDD__{q}.npz'); p = np.load(f'{panel}/{q}.npz'); rgb = p['rgb']; hw = rgb.shape[:2]; return K, back(b['logz'], hw, p['K'].astype(float), K, W, H, True), back(rgb[..., 1], hw, p['K'].astype(float), K, W, H)


def truth(q, lz):
    d = np.load(f'{VO}/data/zedd/raw/val/{q}/gt/depth.npy').astype(np.float32).squeeze(); assert d.shape == lz.shape; v = np.isfinite(d) & (d > 0) & np.isfinite(lz); return float(np.median(np.log(d[v])-lz[v])), d


def corr(a, b):
    v = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[v], b[v])[0, 1])


def shift(a, b):
    (dx, dy), r = cv2.phaseCorrelate(np.float64(a), np.float64(b), cv2.createHanningWindow(a.shape[::-1], cv2.CV_64F)); return round(float(np.hypot(dx, dy)), 2)


def picture(path, b16, E, o, lz, note):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, a = plt.subplots(1, 3, figsize=(19, 4.6)); h, w = lz.shape; k = E['ok']; im = cv2.resize(b16, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]; a[0].imshow(im); s = a[0].scatter(E['x'][k], E['y'][k], c=E['c'][k], s=6, cmap='turbo', vmin=0, vmax=max(np.percentile(E['c'][k], 98), 1) if k.any() else 1); plt.colorbar(s, ax=a[0]); a[0].set_title('extra blur, px'); a[1].imshow(lz); a[1].set_title('ln depth used for the shape')
    q = np.exp(-E['lz'][k]); a[2].plot(q, E['c'][k], '.', ms=3); a[2].set(xlabel='1 / relative depth', ylabel='blur diameter, px', title=note)
    if o['ln_s'] is not None:
        t = np.linspace(0, q.max(), 200); a[2].plot(t, o['slope']*abs(t-1/o['z0_rel']), 'r')
    [b.axis('off') for b in a[:2]]; plt.tight_layout(); plt.savefig(path, dpi=70); plt.close()


def scene(work, q, run, shape_dir, panel, pic):
    """Blur scale of one scene, then its error against the laser. *_true_shape: the same edges with the laser's shape, reported only."""
    a, b = frame(work, q, '16.0', run), frame(work, q, '2.8', run); K, lz, _ = given(q, shape_dir, panel); k = F_MM/N/1000*K[0, 0]; s = time.time(); o, E = measure(a, b, lz, k); s = time.time()-s; t, d = truth(q, lz); d = np.where((d > 0) & np.isfinite(d), np.log(np.maximum(d, 1e-3)), np.nan)[E['y'], E['x']]; v = E['ok'] & np.isfinite(d)
    u = fit(E['c'][v], d[v], E['y'][v], E['x'][v], lz.shape, k); err = None if o['ln_s'] is None else o['ln_s']-t; o.update(id=q, run=run, e_ens=-t, err=err, err_true_shape=u['ln_s'], sd_true_shape=u['sd'], z0_true_shape=u.get('z0_rel'), seconds=round(s, 1)); picture(pic, a, E, o, lz, f'{q} run {run}'+('' if err is None else f": err {err:.3f}, sd {o['sd']:.3f}")); return o


def report(R, path):
    v = verdict(R); u = [r for r in R if r['usable']]; w = [r for r in u if r['sd_shape'] <= SD_MAX]; sd = lambda k, L: float(np.std([r[k] for r in L if r[k] is not None], ddof=1)) if len(L) > 2 else None; ma = lambda k: float(np.mean([abs(r[k]) for r in u])) if u else None
    v['report only'] = dict(strict_gate_scenes=len(w), strict_gate_sd=sd('err', w), sd_laser_shape=sd('err_true_shape', u), sd_ensemble=sd('e_ens', u), mean_abs_ensemble=ma('e_ens'), mean_abs_blur=ma('err'))
    json.dump(dict(verdict=v, scenes=R), open(path, 'w'), indent=1); print(json.dumps(v, indent=1))


# ---- made-up scenes
def fake(g, h=1216, w=1824, aperture=F_MM/N, noise=.004, warp=.05):
    """Tilted planes and boxes with random texture, blurred by depth, sRGB, noise, JPEG. Returns both frames, a distorted shape without scale, k and ln S true."""
    f = 1.45*w; y, x = np.mgrid[:h, :w].astype(np.float32); Z = 1/np.maximum(1/g.uniform(4, 8), (y/h-g.uniform(.3, .6))/g.uniform(.5, 1.5)); L = np.zeros((h, w), np.float32)
    for s in (1, 2, 4, 8, 16, 32):
        L += np.sqrt(s)*cv2.resize(g.normal(size=(h//s+2, w//s+2)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST if s > 2 else cv2.INTER_LINEAR)
    for _ in range(9):
        a, b = int(g.uniform(0, .8)*w), int(g.uniform(0, .8)*h); c, d = a+int(g.uniform(.1, .3)*w), b+int(g.uniform(.15, .4)*h); z = g.uniform(.9, 5); m = np.zeros((h, w), bool); m[b:d, a:c] = True; m &= z < Z; Z[m] = z; L[m] += g.normal(0, 6)
    I = np.exp(np.clip(.09*L-1.6, -4, -.1)).astype(np.float32); z0 = 3.08

    def shot(A, gain):
        c = A/1000*f*abs(1/Z-1/z0); v = np.unique(np.round(np.log2(np.maximum(c, .25))*6)); o = np.zeros_like(I); s = np.zeros_like(I)
        for q in v:                # each blur level is spread from its own pixels, then normalized
            m = (np.round(np.log2(np.maximum(c, .25))*6) == q).astype(np.float32); d = 2**(q/6); o += disc(I*m, d); s += disc(m, d)
        o = np.clip(gain*o/s, 0, 1); o = np.where(o <= .0031308, 12.92*o, 1.055*o**(1/2.4)-.055)+g.normal(0, noise, (h, w)); return cv2.imdecode(cv2.imencode('.jpg', np.repeat((np.clip(o, 0, 1)*255).round().astype(np.uint8)[..., None], 3, 2), [1, 95])[1], 1)
    e = cv2.resize(g.normal(0, warp, (4, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); s = g.normal(0, .3); lz = (np.log(Z)+e-s).astype(np.float32); return shot(aperture*N/NREF, 1.), shot(aperture, .93), lz, F_MM/N/1000*f, float(np.median(np.log(Z)-lz))


def selftest(n=8):
    g = np.random.default_rng(0); V = {}
    for name, ap in (('true aperture', lambda: F_MM/N), ('aperture off by a random factor, sd .5', lambda: F_MM/N*np.exp(g.normal(0, .5))), ('no blur (phone-like lens)', lambda: .2)):
        R = []
        for _ in range(n):
            t = time.time(); a, b, lz, k, s = fake(g, aperture=ap()); o, E = measure(a, b, lz, k); o['err'] = None if o['ln_s'] is None else o['ln_s']-s; R.append(o); print(name, {q: (round(v, 3) if isinstance(v, float) else v) for q, v in o.items()}, round(time.time()-t, 1), 's', flush=True)
        V[name] = v = verdict(R); print(name, v, flush=True)
    v = list(V.values()); assert v[0]['verdict'] == 'PASS' and v[0]['sd'] < .1 and abs(v[0]['mean']) < .08, v[0]; assert v[1]['verdict'] == 'KILL' and v[1]['sd'] > .2 and v[1]['share'] >= .5; assert v[2]['verdict'] == 'KILL' and v[2]['share'] < .5; print('SELFTEST OK')


def main(argc, *argv):
    if argv[1] == 'selftest':
        selftest(); return 0
    work = argv[2]
    if argv[1] == 'get':
        from remotezip import RemoteZip
        S = scenes(argv[3]); runs = range(1, 10) if argv[3] == 'pilot' else [RUN]; H = halves(); assert all(H.get(s, 'dev') == 'dev' for s in S); n = b = 0
        with RemoteZip(URL) as z:
            for i in z.infolist():
                m = re.search(r'release_upload/(val/(val_\d+)/focus_stack/img_run_(\d)_motor_\w+_aperture_F(2\.8|16\.0)\.jpg)$', i.filename)
                if not m or '.cache' in i.filename or m[2] not in S or int(m[3]) not in runs or os.path.exists(f'{work}/{m[1]}'):
                    continue
                p, old = f'{work}/{m[1]}', f'{VO}/data/zedd/raw/{m[1]}'; os.makedirs(os.path.dirname(p), exist_ok=True)
                if os.path.exists(old):
                    shutil.copy(old, p)
                else:
                    d = z.read(i); open(p, 'wb').write(d); n += 1; b += len(d)
        print('downloaded', n, 'files', round(b/1e6, 1), 'MB for', len(S), 'scenes'); return 0
    if argv[1] == 'member':         # photos: recenter.py <data/zedd/panel> <work>/pilot_panel <the other 46 ids>
        import models
        m = models.load(argv[3], 'cpu'); os.makedirs(f'{work}/pilot_members', exist_ok=True)
        for q in PILOT:
            t = time.time(); x = np.load(f'{work}/pilot_panel/{q}.npz')['rgb']; h, w = x.shape[:2]; k = 384/max(h, w); np.save(f'{work}/pilot_members/{q}__{argv[3]}.npy', cv2.resize(m.predict(x, None)['depth'].astype(np.float32), (round(w*k), round(h*k)), interpolation=cv2.INTER_NEAREST)); print(argv[3], q, round(time.time()-t), 's', flush=True)
        return 0
    out = argv[3]; os.makedirs(out, exist_ok=True)
    if argv[1] == 'pilot':
        ENS = ['metricanything_pointmap', 'unidepth_v2', 'unik3d']      # foundationgeo builds itself on a GPU only, so the pilot's shape has three of the four members
        sd, pn, R = f'{work}/pilot_shape', f'{work}/pilot_panel', []; os.makedirs(sd, exist_ok=True)
        for q in PILOT:
            np.savez(f'{sd}/ZEDD__{q}.npz', logz=np.mean([np.log(np.load(f'{work}/pilot_members/{q}__{m}.npy')) for m in ENS], 0))
            for run in range(1, 10):
                R.append(scene(work, q, run, sd, pn, f'{out}/{q}_run{run}.png')); print({u: (round(v, 3) if isinstance(v, float) else v) for u, v in R[-1].items()}, flush=True)
        json.dump(R, open(f'{out}/pilot.json', 'w'), indent=1); report([r for r in R if r['run'] == RUN], f'{out}/pilot_run5.json'); return 0      # four scenes: a test of the code, not a result
    S = scenes('dev'); assert len(S) == 23, len(S); sh, pn = f'{VO}/data/r4/B/blind', f'{VO}/data/g1/zedd'
    if argv[1] == 'check':          # nothing here says how good or how often usable the scale is
        for q in S:
            a, b = frame(work, q, '16.0'), frame(work, q, '2.8'); K, lz, g5 = given(q, sh, pn); A, B = (green(v, (1824, 1216))[0] for v in (a, b)); G = cv2.resize(a, (1824, 1216), interpolation=cv2.INTER_AREA)[..., 1].astype(np.float32); L = lambda v: float(np.abs(cv2.Laplacian(v, cv2.CV_32F)).mean()/v.mean())
            print(q, a.shape, b.shape, 'gain F2.8/F16 %.2f' % (B.mean()/A.mean()), 'sharpness F2.8/F16 %.2f' % (L(B)/L(A)), 'registration r %.4f (moved 8 px: %.4f)' % (corr(G, g5), corr(np.roll(G, 8, 1), g5)), 'shift F2.8 to F16', shift(A, B), 'px, map covers %.2f' % np.isfinite(lz).mean(), 'f %.0f' % K[0, 0], flush=True)
        return 0
    assert argv[1] == 'score' and not os.path.exists(f'{out}/score.json'), 'scored already: one look only'; R = []
    for q in S:
        R.append(scene(work, q, RUN, sh, pn, f'{out}/{q}.png'))
    report(R, f'{out}/score.json')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
