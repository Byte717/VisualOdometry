"""Block C2: virtual pinhole cameras cut from the C1 training frames (rotation only, centred principal point, square pixels), with frozen MoGe-2's error on each view.

usage: python c2_views.py make <family source dir> <native target dir> <out dir> [i/n] [limit=N] [views=N]   GPU, .11 s a view (without one: CPU, for pilots). Shard i of n (from 0); index.jsonl appears when all n shards are done. limit = only N usable frames, by hash; views = only the first N of 8
       python c2_views.py census <family source dir> <native target dir> <out json>                 CPU, all frames, no pictures: which frames can have views, and the cameras 'make' will use
       python c2_views.py report <out dir,out dir,...>                                              shares dropped by the error filter, time and disk
       python c2_views.py sheet <family source dir> <out dir> <out jpg> [frames] [skip]             source frame with outlines beside three of its views, pictures above depth
       python c2_views.py detail <family source dir> <native target dir> [frames]                   CPU, fine detail of the views against the unturned photo, now and with the first version's sampling
       python c2_views.py selftest <train dir holding src/ and c1/>                                 CPU, tests a to g; also applies c2_train.patch to a temporary copy of train_c1.py
Frames: those whose native full view (v0) passes the training filter (al < .25, |e| < 1).
Shape: uniform over the 12 input shapes within reach. In reach = a centred, unrotated camera of that shape with the photo's own focal length at network input size fits inside the photo with at least REACH linear room.
View angle: horizontal, proposed log-uniformly between that narrowest camera and the widest centred one of that shape inside the photo ('native' for the shape).
Aim: yaw, pitch and roll proposed uniformly, redrawn up to TRIES times until the whole view is inside the photo and no pixel is enlarged; then shape and angle are redrawn, up to PAIRS times.
So neither the angles nor the aims kept are uniform: turned views near the widest end stick out of the photo, those near the narrowest would enlarge a pixel, and both ends are thinned (10th and 90th percentile of the log range: .09 to .19 and .74 to .87).
No enlargement: at network input size, one photo pixel never covers more than one input pixel in any direction (largest singular value of the local map, at the centre and all four corners). At the centre this is: focal <= photo focal.
Pictures: rendered at the photo's focal (what MoGe-2 sees, as in train_c1.py targets), sampled once with Lanczos. Only where the view has FINE or more photo pixels per pixel somewhere: cubic on a grid that much finer, then area averaging. Saved at up to CAP px (the longest network input), never under the network input. (Native views: up to 700 px.)
Row = native row + v = 2..9, virtual, yaw (+ right), pitch (+ up), roll (+ clockwise) in degrees, mag = largest enlargement found, net = network input, known = share of the view with known depth, code = version of this file (the trainer's cache of frozen values depends on it)."""
import collections
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

import train_c1 as c1

N, REACH, PITCH, ROLL, TRIES, PAIRS, FINE, CAP = 8, 1.10, math.radians(15), math.radians(10), 200, 50, 1.2, max(map(max, c1.SH))
CODE = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:12]


def rot(y, p, r):
    """Virtual to photo camera: yaw after pitch after roll. x right, y down, z forward."""
    y, p, r = map(np.asarray, (y, p, r)); c, s, o, i = np.cos, np.sin, 0.*y, 0.*y+1; M = lambda *a: np.stack(a, -1).reshape(y.shape+(3, 3))
    return M(c(y), o, s(y), o, i, o, -s(y), o, c(y)) @ M(i, o, o, o, c(p), -s(p), o, s(p), c(p)) @ M(c(r), -s(r), o, s(r), c(r), o, o, o, i)


def hom(K, Q, f, hw):
    """Homography from a virtual pixel to a photo pixel (pixel i covers [i, i+1]). Its third output is q_z: a point at photo depth z has virtual depth z/q_z."""
    return K @ Q @ np.linalg.inv(np.array([[f, 0, hw[1]/2], [0, f, hw[0]/2], [0, 0, 1]]))


def project(A, u):
    """Photo pixels, q_z and the 2x2 Jacobians for virtual pixels u (m, 2); A may be a stack."""
    s = np.einsum('...ij,mj->...mi', A, np.c_[u, np.ones(len(u))]); p = s[..., :2]/s[..., 2:]; return p, s[..., 2], (A[..., None, :2, :2]-p[..., None]*A[..., None, 2:, :2])/s[..., 2, None, None]


def spots(h, w):
    return np.array([[0, 0], [w, 0], [w, h], [0, h], [w/2, h/2], [.5, .5], [w-.5, .5], [w-.5, h-.5], [.5, h-.5]])


def reach(K, h, w, least=REACH):
    """(H, W, room) for each input shape in reach; room = tangent of the widest view over that of the narrowest."""
    f = min(K[0, 0], K[1, 1]); x, y = min(K[0, 2], w-K[0, 2])/K[0, 0], min(K[1, 2], h-K[1, 2])/K[1, 1]; q = [(H, W, min(x/(W/2/f), y/(H/2/f))) for H, W in c1.SH]; return [a for a in q if a[2] >= least]


def draw(g, K, h, w, S):
    f = float(min(K[0, 0], K[1, 1])); deg = lambda a: round(float(np.degrees(a)), 3)
    for _ in range(PAIRS):
        H, W, room = S[g.integers(len(S))]; a, b = math.atan(W/2/f), math.atan(W/2/f*room); k = math.tan(math.exp(g.uniform(math.log(a), math.log(b))))/(W/2/f); hr, wr = round(H*k), round(W*k)
        ly = math.atan(max(K[0, 2], w-K[0, 2])/K[0, 0])-math.atan(wr/2/f)+.035; lp = min(PITCH, math.atan(max(K[1, 2], h-K[1, 2])/K[1, 1])-math.atan(hr/2/f)+.035)        # nothing beyond these can fit
        y, p, r = g.uniform(-ly, ly, TRIES), g.uniform(-lp, lp, TRIES), g.uniform(-ROLL, ROLL, TRIES); Q = rot(y, p, r); x, z, J = project(hom(K, Q, f, (hr, wr)), spots(hr, wr)); lo = np.r_[np.zeros(5), np.full(4, .5)][:, None]
        sv = np.linalg.svd(J[:, :5]*np.array([wr/W, hr/H]), compute_uv=False); mag = 1/sv[..., 1].min(1); ok = (z > 0).all(1) & (x >= lo).all((1, 2)) & (x <= np.array([w, h])-lo).all((1, 2)) & (mag <= 1+1e-9)
        if ok.any():
            j = int(ok.argmax()); return dict(Q=Q[j], f=f, hw=(hr, wr), net=(H, W), yaw=deg(y[j]), pitch=deg(p[j]), roll=deg(r[j]), fov=deg(2*math.atan(wr/2/f)), mag=round(float(mag[j]), 4))


def cams(i, K, h, w):
    """The frame's virtual cameras; they depend on its id and size only."""
    K = K.astype(np.float64); S = reach(K, h, w); g = np.random.default_rng(int(hashlib.sha256(('c2:'+i).encode()).hexdigest()[:8], 16)); return [c for c in (draw(g, K, h, w, S) for _ in range(N if S else 0)) if c]


def shrink(A, hw):
    """Photo pixels per view pixel where that is largest (centre and corners)."""
    return float(np.linalg.svd(project(A, spots(*hw)[:5])[2], compute_uv=False).max())


def size(hw, net):
    """Size of the saved picture."""
    s = min(1, CAP/max(hw)); return tuple(max(round(a*s), b) for a, b in zip(hw, net))


def warp(rgb, d, K, Q, f, hw, fine=FINE, how=cv2.INTER_LANCZOS4):
    """Picture and depth in the virtual camera. Unknown depth stays 0; outside the photo depth is 0 too."""
    (h, w), (hr, wr), A = rgb.shape[:2], hw, hom(K.astype(np.float64), Q, f, hw); L = lambda a, b, x, y: np.array([[a, 0, x], [0, b, y], [0, 0, 1.]]); c = max(1, shrink(A, hw)); c, how = (c, cv2.INTER_CUBIC) if c >= fine else (1, how); ho, wo = math.ceil(hr*c-1e-6), math.ceil(wr*c-1e-6)
    im = cv2.warpPerspective(rgb, L(1, 1, -.5, -.5) @ A @ L(wr/wo, hr/ho, .5*wr/wo, .5*hr/ho), (wo, ho), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101); im = im if (ho, wo) == (hr, wr) else cv2.resize(im, (wr, hr), interpolation=cv2.INTER_AREA)
    z = cv2.warpPerspective(d, L(d.shape[1]/w, d.shape[0]/h, -.5, -.5) @ A @ L(1, 1, .5, .5), (wr, hr), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return im, (z/(A[2, 0]*(np.arange(wr)+.5)+A[2, 1]*(np.arange(hr)[:, None]+.5)+A[2, 2])).astype(np.float32)


def usable(src, nat):
    ok = {r['id'] for r in map(json.loads, open(f'{nat}/index.jsonl')) if r['v'] == 0 and r['al'] < .25 and abs(r['e']) < 1}; R = [json.loads(x) for x in open(f'{src}/index.jsonl')]; return [r for r in R if r['id'] in ok], len(R)


class Frames(torch.utils.data.Dataset):
    def __init__(self, src, rows, views):
        self.s, self.r, self.v = src, rows, views

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        cv2.setNumThreads(1); r = self.r[i]; z = np.load(f"{self.s}/{r['npz']}"); rgb, d, K = z['rgb'], z['depth'], z['K']; t = time.time(); o = [(c, *warp(rgb, d, K, c['Q'], c['f'], c['hw'])) for c in cams(r['id'], K, *rgb.shape[:2])[:self.v]]; return r, o, time.time()-t


def make(src, nat, out, shard='0/1', limit=0, views=N):
    import models
    from predict import score
    i, n = map(int, shard.split('/')); R, _ = usable(src, nat); R = sorted(R, key=lambda r: hashlib.sha256(('c2p:'+r['id']).encode()).hexdigest())[:limit] if limit else R; R = R[i::n]; os.makedirs(out, exist_ok=True); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; m = models.load('moge2', dev); k = bad = 0; tw = tg = 0.; t0 = time.time(); P = lambda s, kind='index': f'{out}/{kind}.{s}of{n}.jsonl'
    keep = ('yaw', 'pitch', 'roll', 'fov', 'mag', 'net'); assert not os.path.exists(f'{out}/index.jsonl'), 'this folder is finished; use a new one'
    with open(P(i)+'.tmp', 'w') as f, open(P(i, 'unusable'), 'w') as fb:
        for r, V, t in torch.utils.data.DataLoader(Frames(src, R, views), batch_size=None, collate_fn=None, **(dict(num_workers=3, prefetch_factor=4) if dev == 'cuda' else {})):
            tw += float(t)
            for v, (c, im, dd) in enumerate(V, 2):
                im, dd = im.numpy(), dd.numpy(); q = None; meta = dict(family=r['family'], scene=r['scene'], virtual=True, code=CODE, **{a: c[a] for a in keep}); t = time.time()
                if min(im.shape[:2]) >= 120 and (dd > 0).sum() >= 100:
                    with torch.inference_mode():
                        q = score(m.m.infer(torch.from_numpy(im.copy()).to(dev).permute(2, 0, 1).float()/255, num_tokens=2400, apply_mask=False, use_fp16=dev == 'cuda')['depth'].float().cpu().numpy(), dd)
                tg += time.time()-t
                if q is None:
                    bad += 1; fb.write(json.dumps(dict(id=r['id'], v=v, **meta))+'\n'); continue
                s = size(c['hw'], c['net']); known = float((dd > 0).mean()); im = im if s == im.shape[:2] else cv2.resize(im, s[::-1], interpolation=cv2.INTER_AREA); p = f"{r['npz'][:-4].replace('/', '__')}_v{v}.jpg"; cv2.imwrite(f'{out}/{p}', im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                f.write(json.dumps(dict(id=r['id'], v=v, img=p, hw=im.shape[:2], e=q['e_med'], al=q['al'], n=q['n'], known=round(known, 4), **meta))+'\n'); k += 1
                if k % 100 == 0:
                    f.flush(); print(k, 'views', round((time.time()-t0)/k, 3), 's/view', flush=True)
    os.replace(P(i)+'.tmp', P(i)); parts = [P(s) for s in range(n)]; json.dump(dict(frames=len(R), views=k, unusable=bad, wall=time.time()-t0, render_cpu=tw, moge=tg), open(f'{out}/time.{i}of{n}.json', 'w'))
    if all(map(os.path.exists, parts)):
        L = [x for p in parts for x in open(p)]; assert {json.loads(x)['code'] for x in L} <= {CODE}, 'shards of another version in this folder'; open(f'{out}/index.{os.getpid()}.tmp', 'w').writelines(L); os.replace(f'{out}/index.{os.getpid()}.tmp', f'{out}/index.jsonl')
    print('DONE', len(R), 'frames', k, 'views,', bad, 'unusable, %.0f s' % (time.time()-t0), flush=True)


def look(a):
    src, r = a; z = np.load(f"{src}/{r['npz']}"); K, (h, w) = z['K'].astype(np.float64), z['rgb'].shape[:2]; V = cams(r['id'], K, h, w); own = K[0, 0]*c1.shape(h, w)[1]/w
    return dict(id=r['id'], family=r['family'], scene=r['scene'], hw=(h, w), hfov=float(np.degrees(2*np.arctan(w/2/K[0, 0]))), shapes=len(reach(K, h, w)), room=max([s[2] for s in reach(K, h, w, 0)]), V=[dict({k: c[k] for k in ('yaw', 'pitch', 'roll', 'fov', 'mag', 'net')}, zoom=float(c['f']*c['net'][1]/c['hw'][1]/own), fine=shrink(hom(K, c['Q'], c['f'], c['hw']), c['hw']), ok=c['mag'] <= 1 and c1.shape(*size(c['hw'], c['net'])) == c['net'] and min(a-b for a, b in zip(size(c['hw'], c['net']), c['net'])) >= 0) for c in V])      # zoom: focal length at network input over that of the full photo


def census(src, nat, out):
    R, n = usable(src, nat)
    with mp.Pool(8) as p:
        L = p.map(look, [(src, r) for r in R], 16)
    json.dump(dict(frames=n, usable=L), open(out, 'w')); pc = lambda x: np.percentile(x, [0, 10, 50, 90, 100]).round(1).tolist() if len(x) else []; V = [v for r in L for v in r['V']]; W = [r for r in L if r['V']]
    for f in sorted({r['family'] for r in L}):
        q = [r for r in L if r['family'] == f]; g = [r for r in q if r['V']]; print(f, 'usable frames', len(q), 'with views', len(g), '(any room at all: %d)' % sum(r['room'] > 1.001 for r in q), 'sites', len({r['scene'] for r in q}), 'with views', len({r['scene'] for r in g}), 'views', sum(len(r['V']) for r in g))
    print('  percentiles 0 10 50 90 100: source angle', pc([r['hfov'] for r in W]), 'view angle', pc([v['fov'] for v in V]), 'pitch', pc([v['pitch'] for v in V]), 'roll', pc([v['roll'] for v in V]), 'yaw', pc([v['yaw'] for v in V]), 'shapes in reach', dict(collections.Counter(r['shapes'] for r in L)), 'views short of 8 per frame', sum(N-len(r['V']) for r in W))
    z = [v['zoom'] for v in V] or [1]; print('  zoom, focal at network input over that of the full photo, percentiles 0 10 50 90 100:', np.percentile(z, [0, 10, 50, 90, 100]).round(2).tolist(), 'views with zoom over 1.1: %.0f%%, over 1.25: %.0f%%' % (100*np.mean(np.array(z) > 1.1), 100*np.mean(np.array(z) > 1.25)), '| views on a finer grid', sum(v['fine'] >= FINE for v in V), '| views enlarged anywhere from photo to network input:', sum(not v['ok'] for v in V), flush=True)


def report(dirs):
    B = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 180]; A = []
    for d in dirs.split(','):
        R = [json.loads(x) for x in open(f'{d}/index.jsonl')]; U = [json.loads(x) for p in glob.glob(f'{d}/unusable.*') for x in open(p)]; T = [json.load(open(p)) for p in glob.glob(f'{d}/time.*')]; s = {k: sum(t[k] for t in T) for k in T[0]}; A += [(r['family'], r['fov'], not (r['al'] < .25 and abs(r['e']) < 1), r['al'] >= .25, r['id']) for r in R]+[(r['family'], r['fov'], True, False, r['id']) for r in U]
        print(d.rstrip('/').split('/')[-1], s, '\n  per view: wall %.3f s, render %.3f s of one CPU, MoGe-2 and score %.3f s, %.0f kB' % (*(s[k]/max(1, len(R)+len(U)) for k in ('wall', 'render_cpu', 'moge')), np.mean([os.path.getsize(f"{d}/{r['img']}") for r in R])/1e3 if R else 0), 'depth known, share of the view, percentiles 0 10 50 90 100:', np.percentile([r['known'] for r in R] or [0], [0, 10, 50, 90, 100]).round(4).tolist(), 'saved under the network input or enlarged:', sum(r['mag'] > 1 or r['hw'][0] < r['net'][0] or r['hw'][1] < r['net'][1] for r in R))
    for f in ['all']+sorted({a[0] for a in A}):
        q = [a for a in A if f in ('all', a[0])]; print(f, 'views', len(q), 'dropped %.1f%% (%d by geometry, %d by scale or no depth)' % (100*np.mean([a[2] for a in q]), sum(a[3] for a in q), sum(a[2] and not a[3] for a in q)))
        for a, b in zip(B, B[1:]):
            y = [t for t in q if a <= t[1] < b]; x = [t[2] for t in y]
            if x:
                print('   %3d-%3d deg: %5d views of %4d frames, dropped %4d of %3d frames, %5.1f%%%s' % (a, b, len(x), len({t[4] for t in y}), sum(x), len({t[4] for t in y if t[2]}), 100*np.mean(x), '   OVER 20%' if np.mean(x) > .2 else ''))


def sheet(src, out, jpg, n=4, skip=0):
    S = {r['id']: r for r in map(json.loads, open(f'{src}/index.jsonl'))}; D = collections.defaultdict(dict); [D[r['id']].update({r['v']: r}) for r in map(json.loads, open(f'{out}/index.jsonl'))]; rows = []; T = 330
    fit = lambda x: cv2.copyMakeBorder(y := cv2.resize(x, None, fx=(s := min(T/x.shape[0], 440/x.shape[1])), fy=s, interpolation=cv2.INTER_AREA), 0, T-y.shape[0], 0, 440-y.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
    fat = lambda x: cv2.dilate(x, np.ones((9, 9))) if (x > 0).mean() < .05 else x        # lidar points, made visible
    for i in list(D)[skip:skip+n]:
        z = np.load(f"{src}/{S[i]['npz']}"); rgb, d, K = z['rgb'], z['depth'], z['K']; h, w = rgb.shape[:2]; V = cams(i, K, h, w); a = rgb.copy(); lo, hi = np.log(np.percentile(d[d > 0], [2, 98])); hue = lambda x: np.where((x > 0)[..., None], cv2.applyColorMap((255*np.clip((np.log(np.maximum(x, 1e-6))-lo)/(hi-lo+1e-6), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1], 0).astype(np.uint8); top, low = [], [fit(hue(fat(d)))]
        for (v, r), col in zip(sorted(D[i].items(), key=lambda q: q[1]['fov'])[::max(1, len(D[i])//3)][:3], ((255, 60, 60), (60, 255, 60), (80, 140, 255))):
            c = V[v-2]; p = project(hom(K.astype(float), c['Q'], c['f'], c['hw']), spots(*c['hw'])[:4])[0]; cv2.polylines(a, [p.round().astype(np.int32)], True, col, 4); cv2.circle(a, tuple(int(t) for t in p[0].round()), 11, col, -1)
            q = cv2.imread(f"{out}/{r['img']}")[..., ::-1].copy(); q[:8] = col; q = fit(q); cv2.putText(q, 'v%d %.0fdeg y%.0f p%.0f r%.0f e%+.2f al%.2f' % (v, r['fov'], r['yaw'], r['pitch'], r['roll'], r['e'], r['al']), (4, T-6), 0, .5, (255, 255, 0), 1); top.append(q); low.append(fit(hue(fat(warp(rgb, d, K, c['Q'], c['f'], c['hw'])[1]))))
        rows += [np.hstack([fit(a)]+top+[np.zeros_like(top[0])]*(3-len(top))), np.hstack(low+[np.zeros_like(low[0])]*(4-len(low)))]
    cv2.imwrite(jpg, np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def detail(src, nat, n=12):
    """Fine detail (what a blur of 1 px takes away, rms) over that of the photo left unturned: as rendered, against the same photo area; at network input, against a plain crop of the same size and centre. 'old' = finer grid for every view, saved at up to 700 px."""
    R = usable(src, nat)[0]; hp = lambda x: ((y := cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32))-cv2.GaussianBlur(y, (0, 0), 1))**2; D = collections.defaultdict(list); T = lambda x: np.array([[1, 0, x], [0, 1, x], [0, 0, 1.]]); k = 0
    save = lambda x, s: c1.prep(cv2.imdecode(cv2.imencode('.jpg', cv2.resize(x, s[::-1], interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1))
    for i in np.random.default_rng(1).permutation(len(R)):
        z = np.load(f"{src}/{R[i]['npz']}"); rgb, d, K = z['rgb'], z['depth'], z['K'].astype(float); h, w = rgb.shape[:2]; V = cams(R[i]['id'], K, h, w); k += bool(V); H0 = hp(rgb)
        for c in V:
            hw = hr, wr = c['hw']; A = hom(K, c['Q'], c['f'], hw); a = (rgb, d, K, c['Q'], c['f'], hw); new, cub, old = warp(*a)[0], warp(*a, how=cv2.INTER_CUBIC)[0], warp(*a, fine=0)[0]; ref = cv2.warpPerspective(H0, T(-.5) @ A @ T(.5), (wr, hr), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).mean()+1e-6
            x, y = project(A, spots(hr, wr)[4:5])[0][0]; x, y = (int(np.clip(round(p-q/2), 0, max(0, m-q))) for p, q, m in ((x, wr, w), (y, hr, h))); s = size(hw, c['net']); t = min(1, 700/max(hw)); base = hp(save(rgb[y:y+hr, x:x+wr], s)).mean()+1e-6; b = 'net, long side over 700' if max(c['net']) > 700 else 'net, long side under 700'
            [D[n_].append((q/ref)**.5) for n_, q in (('rendered new', hp(new).mean()), ('rendered cubic', hp(cub).mean()), ('rendered old', hp(old).mean()))]; D[b+' new'].append((hp(save(new, s)).mean()/base)**.5); D[b+' old'].append((hp(save(old, (round(hr*t), round(wr*t)))).mean()/base)**.5)
        if k == n:
            break
    o = {a: round(float(np.median(v)), 3) for a, v in sorted(D.items())}; print('detail kept, median over views', src.rstrip('/').split('/')[-1], o, {a: len(v) for a, v in D.items() if a.endswith('new')}, flush=True); return o


def calm(d, k=5, t=.02):
    """Pixels whose k x k surroundings are known and vary by less than t."""
    a, b = cv2.erode(d, np.ones((k, k))), cv2.dilate(d, np.ones((k, k))); return (a > 0) & (b < a*(1+t))


def selftest(root):
    g = np.random.default_rng(0); pc = lambda x: 'median %.2e, 99th %.2e, max %.2e' % (*np.percentile(x, [50, 99]), np.max(x)); res = {}; fams = [k for k in ('hs', 'ca', 'pi', 'ms1', 'ark', 'av2') if os.path.exists(f'{root}/src/{k}/index.jsonl')]
    rays = lambda f, h, w: np.stack(np.broadcast_arrays((np.arange(w)+.5-w/2)/f, (np.arange(h)[:, None]+.5-h/2)/f, 1.), -1)
    # a: tilted plane n.X = 1; photo camera with an off-centre principal point and unequal focals
    K, h, w = np.array([[890., 0, 530], [0, 880, 371], [0, 0, 1]]), 768, 1024; X = np.stack(np.broadcast_arrays((np.arange(w)+.5-K[0, 2])/K[0, 0], (np.arange(h)[:, None]+.5-K[1, 2])/K[1, 1], 1.), -1); E, Es, tilt = [], [], []
    for t in range(80):
        a = math.radians(30 if t < 40 else 50)*g.uniform(.3, 1); b = g.uniform(0, 2*math.pi); q = np.array([math.sin(a)*math.cos(b), math.sin(a)*math.sin(b), math.cos(a)])/3; D = 1/(X @ q); D[100:160, 200:300] = 0; d = D.astype(np.float32); assert D.min() >= 0      # 3 m away, tilted up to 30 degrees, then up to 50
        c = cams(f'plane{t}', K, h, w)[t % N]; z = warp(np.zeros((h, w, 3), np.uint8), d, K, c['Q'], c['f'], c['hw'])[1]; true = 1/(rays(c['f'], *c['hw']) @ (c['Q'].T @ q)); m = z > 0; E.append(abs(z/true-1)[m]); tilt.append(np.full(m.sum(), t < 40))
        u = np.c_[g.integers(c['hw'][1], size=500), g.integers(c['hw'][0], size=500)]; p = project(hom(K, c['Q'], c['f'], c['hw']), u+.5)[0]; ix = np.floor(p).astype(int); zs = D[ix[:, 1], ix[:, 0]]; hole = (ix[:, 0] > 200) & (ix[:, 0] < 299) & (ix[:, 1] > 100) & (ix[:, 1] < 159); assert (z[u[:, 1], u[:, 0]][hole] == 0).all()
        P = (X[ix[:, 1], ix[:, 0]]*zs[:, None]) @ c['Q']; k = zs > 0; Es.append(abs(P @ (c['Q'].T @ q)-1)[k])     # sampled points, turned into the new camera, still satisfy the turned plane
    E, tilt, Es = map(np.concatenate, (E, tilt, Es)); res['a'] = E[tilt].max() < 1e-3 and Es.max() < 1e-9; print('a plane, new depth against the equation, tilt up to 30 degrees:', pc(E[tilt]), '| tilt up to 50, half a pixel matters more:', pc(E[~tilt]), 'share under .1%%: %.4f' % (E[~tilt] < 1e-3).mean(), '| sampled points on the turned plane:', pc(Es))
    # b: there and back, a smooth made-up picture and real frames
    yy, xx = np.mgrid[:h, :w].astype(np.float32); f = 887.; K0 = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]]); syn = np.stack([127+90*np.sin(xx/s+yy/(1.7*s)+i) for i, s in enumerate((23, 31, 41))], -1).round().astype(np.uint8); J = [('made-up', syn, (3+np.sin(xx/170)*.4+yy/900).astype(np.float32), K0)]
    for k in fams[:3]:
        R = [json.loads(x) for x in open(f'{root}/src/{k}/index.jsonl')]; z = np.load(f"{root}/src/{k}/{R[len(R)//3]['npz']}"); J.append((k, z['rgb'], cv2.resize(z['depth'], z['rgb'].shape[1::-1], interpolation=cv2.INTER_NEAREST), z['K'].astype(float)))
    ok = []
    for k, rgb, d, K1 in J:
        Q = rot(*np.radians([7., -5., 6.])); hw = rgb.shape[:2]; f = float(K1[0, 0]); a, da = warp(rgb, d, K1, Q, f, hw); Kv = np.array([[f, 0, hw[1]/2], [0, f, hw[0]/2], [0, 0, 1]]); b, db = warp(a, da, Kv, Q.T, f, hw)
        G = np.stack(np.meshgrid(np.arange(hw[1])+.5, np.arange(hw[0])+.5), -1).reshape(-1, 2); p = project(hom(Kv, Q.T, f, hw), G)[0].reshape(*hw, 2); m = ((p > 4) & (p < np.array(hw[::-1])-4)).all(-1); m[:4] = m[-4:] = m[:, :4] = m[:, -4:] = False; x = abs(b.astype(float)-rgb)[m].mean(-1); mz = m & calm(d) & (db > 0); y = abs(db/np.maximum(d, 1e-9)-1)[mz]; lost = ((db == 0) & calm(d) & m).mean()
        flat = calm(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)+1, 5, .15)[m]; ok.append(np.median(y) < 2e-3 and np.median(x) < 3 and x[flat].mean() < 2); print('b there and back', k, 'shared area %.2f' % m.mean(), '| picture, grey levels:', pc(x), ', mean in smooth parts %.2f' % x[flat].mean(), '| depth, relative:', pc(y), '| calm depth lost %.4f' % lost)
    res['b'] = all(ok)
    # c, d, e on real frames
    bad = tot = small = 0; mx, fmax, worst = 0., 0., 9.; C = collections.defaultdict(list)
    for k in fams:
        R = [r for r in usable(f'{root}/src/{k}', f'{root}/c1/{k}')[0]]; R = [R[i] for i in g.permutation(len(R))[:60]]
        for j, r in enumerate(R):
            z = np.load(f"{root}/src/{k}/{r['npz']}"); rgb, d, K = z['rgb'], z['depth'], z['K'].astype(float); h, w = rgb.shape[:2]
            for c in cams(r['id'], K, h, w):
                (hr, wr), (H, W) = c['hw'], c['net']; tot += 1; s = size((hr, wr), (H, W)); small += s[0] < H or s[1] < W or c1.shape(*s) != (H, W); R_ = c['Q']; B = np.stack(np.meshgrid(np.r_[0:wr:9j, .5, wr-.5], np.r_[0:hr:9j, .5, hr-.5]), -1).reshape(-1, 2); v = np.c_[(B-[wr/2, hr/2])/c['f'], np.ones(len(B))] @ R_.T; px = np.c_[K[0, 0]*v[:, 0]/v[:, 2]+K[0, 2], K[1, 1]*v[:, 1]/v[:, 2]+K[1, 2]]     # written out again, not through hom()
                bad += not ((v[:, 2] > 0).all() and (px >= -1e-6).all() and (px <= np.array([w, h])+1e-6).all()); worst = min(worst, px.min(), (np.array([w, h])-px).min())
                def at(n):
                    q = np.c_[(n[:, 0]-W/2)*wr/W/c['f'], (n[:, 1]-H/2)*hr/H/c['f'], np.ones(len(n))] @ R_.T; return np.c_[K[0, 0]*q[:, 0]/q[:, 2], K[1, 1]*q[:, 1]/q[:, 2]]
                n = np.stack(np.meshgrid(np.linspace(0, W, 21), np.linspace(0, H, 21)), -1).reshape(-1, 2); t = .01; J = np.stack([(at(n+[t, 0])-at(n-[t, 0]))/2/t, (at(n+[0, t])-at(n-[0, t]))/2/t], -1); mx = max(mx, 1/np.linalg.svd(J, compute_uv=False)[:, 1].min()); fmax = max(fmax, c['f']*max(W/wr, H/hr)/min(K[0, 0], K[1, 1]))
                if j < 12:
                    im, dv = warp(rgb, d, K, R_, c['f'], c['hw']); s = np.c_[g.integers(wr, size=4000), g.integers(hr, size=4000)]; zz = dv[s[:, 1], s[:, 0]]; s, zz = s[zz > 0], zz[zz > 0]; P = (np.c_[(s+.5-[wr/2, hr/2])/c['f'], np.ones(len(s))]*zz[:, None]) @ R_.T; e = d.shape[1]/w, d.shape[0]/h; q = np.c_[(K[0, 0]*P[:, 0]/P[:, 2]+K[0, 2])*e[0], (K[1, 1]*P[:, 1]/P[:, 2]+K[1, 2])*e[1]].astype(np.float32)-.5; inv = cv2.remap(np.where(d > 0, 1/np.maximum(d, 1e-9), 0).astype(np.float32), q[:, None, 0], q[:, None, 1], cv2.INTER_LINEAR)[:, 0]; cm = cv2.remap(calm(d).astype(np.uint8), q[:, None, 0], q[:, None, 1], cv2.INTER_NEAREST)[:, 0] > 0; y, kept = abs(P[:, 2]*inv-1)[cm], 1.
                    if not cm.any():         # lidar: every return, turned into the view, must be found there within one pixel
                        b, a = np.nonzero(d); X = np.c_[((a+.5)/e[0]-K[0, 2])/K[0, 0], ((b+.5)/e[1]-K[1, 2])/K[1, 1], np.ones(len(a))]*d[b, a][:, None] @ R_; a = np.floor(c['f']*X[:, :2]/X[:, 2:]+[wr/2, hr/2]).astype(int); m = ((a > 0) & (a < [wr-1, hr-1])).all(1); a, X = a[m], X[m]
                        y = np.min([abs(np.where((t := dv[a[:, 1]+i, a[:, 0]+j]) > 0, t, np.inf)/X[:, 2]-1) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0) if len(a) else np.zeros(0); kept = np.isfinite(y).mean() if len(y) else 1.; y = y[np.isfinite(y)]
                    col = cv2.remap(cv2.GaussianBlur(rgb, (0, 0), 2), (q[:, None, 0]+.5)/e[0]-.5, (q[:, None, 1]+.5)/e[1]-.5, cv2.INTER_LINEAR)[:, 0].astype(float); C[k].append((y, abs(cv2.GaussianBlur(im, (0, 0), 2)[s[:, 1], s[:, 0]]-col).mean(-1), kept))
    for k, v in C.items():
        y = np.concatenate([a[0] for a in v]); print('c points back on the photo surface', k, len(v), 'views, points', len(y), 'relative depth difference', pc(y), '| blurred colour difference, grey levels, median %.2f | lidar returns found again %.4f' % (np.median(np.concatenate([a[1] for a in v])), np.mean([a[2] for a in v]))); res['c '+k] = np.median(y) < 1e-3 and np.percentile(y, 99) < 1e-2
    res['d'] = bad == 0; res['e'] = mx <= 1+1e-4 and fmax <= 1+1e-9 and small == 0; print('d', tot, 'views, with any part outside the photo:', bad, '; smallest distance to the border %.3f px' % worst); print('e largest enlargement on a 21 x 21 grid of each view: %.5f; largest centre focal over photo focal: %.5f; saved pictures below the network input or read at another shape: %d' % (mx, fmax, small))
    # g: sharpness
    for k in fams:
        q = detail(f'{root}/src/{k}', f'{root}/c1/{k}'); res['g '+k] = q.get('rendered new', 1) >= .95
    # f: sampler of the patched trainer against today's
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(['patch', '-s', '-o', f'{t}/train_c1_c2.py', f'{here}/train_c1.py', f'{here}/c2_train.patch'], check=True); sys.path.insert(0, t); import train_c1_c2 as c2
    R = c1.load(','.join(f'{root}/c1/{k}' for k in ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2'))); tr = [r for r in R if r['role'] == 'train']; seen = {}; V = []
    for r in tr:
        if r['v'] == 0 and r['family'] in ('ARKitScenes', 'Argoverse2', 'Hypersim', 'PanoInfinigen', 'CARLA') and (r['family'] != 'PanoInfinigen' or g.random() < .7):
            V += [dict(r, v=v, virtual=True, code='x', s=c1.SH[int(g.integers(12))]) for v in range(2, 10)]
    with tempfile.TemporaryDirectory() as t:         # which virtual rows the trainer accepts: frames of all roles, one row in three made bad
        A = [dict(id=r['id'], v=v, img='x.jpg', hw=[420, 560], family=r['family'], scene=r['scene'], e=(0, 1.2, 0)[v % 3], al=(0, 0, .3)[v % 3], virtual=True, code='x') for r in R if r['v'] == 0 for v in (3, 4, 5, 6)]+[dict(id='not there', v=3, img='x.jpg', hw=[420, 560], family='Hypersim', scene='ai_001_001', e=0, al=0, virtual=True, code='x')]; open(f'{t}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in A); W = c2.virtual(t, R); full = {(r['family'], r['id']) for r in tr if r['v'] == 0}
        res['f roles'] = {(r['family'], r['id'], r['v']) for r in W} == {(*k, v) for k in {(r['family'], r['id']) for r in tr} & {(r['family'], r['id']) for r in A} for v in (3, 6)} and all((r['g'], r['scene']) in {(q['g'], q['scene']) for q in tr} for r in W); print('f virtual rows offered', len(A), 'taken', len(W), 'training frames with a full view', len(full), 'other roles taken', len({(r['family'], r['id']) for r in W}-full))
        def stops(*kv):
            try:
                c2.fit(f'{root}/c1/ark', f'{t}/run', kv)
            except AssertionError as e:
                return str(e)
        q = [stops('virt=.5'), stops(f'vdirs={t}')]; open(f'{t}/index.jsonl', 'w'); q += [stops('virt=.5', f'vdirs={t}')]; res['f guards'] = all(q); key = lambda A: hashlib.sha256(json.dumps([[r['id'], r['v'], r['p']] for r in A]).encode()).hexdigest()[:12]; res['f cache'] = c2.digest(R) == key(R) and len({c2.digest(W), c2.digest([dict(r, code='y') for r in W]), key(W)}) == 3; print('f refused:', q, '| cache name of the native views unchanged, of the virtual views changes with their version:', res['f cache'], c2.digest(R))
    res['f same'] = all(list(c1.micro(tr, 8, n, s, new)) == list(c2.micro(q, 8, n, s, new, *a)) for n, s in ((400, 0), (400, 1), (20400, 2)) for new in (0., .5) for q, a in ((tr, ()), (tr, (0.,)), (tr+V, (0.,)))); T = tr+V; F = lambda i: (T[i]['family'], T[i]['id']); has = {(r['family'], r['id']) for r in V}
    for virt in (0., .5):
        S = [i for s in range(5) for b in c2.micro(T, 8, 3000, s, 0., virt) for i, _ in b]; seen[virt] = collections.Counter(T[i]['g'] for i in S); q = [bool(T[i].get('virtual')) for i in S if F(i) in has]; print('f virt', virt, 'samples', len(S), 'virtual share where the frame has views %.4f' % np.mean(q), 'overall %.4f' % np.mean([bool(T[i].get('virtual')) for i in S]), 'crops v1 %.4f' % np.mean([T[i]['v'] == 1 for i in S]), 'families', {f: round(n/len(S), 3) for f, n in sorted(seen[virt].items())})
        res[f'f share {virt}'] = abs(np.mean(q)-virt) < .006      # five seeds, about 80,000 samples: 3.4 standard errors
    a, b = ([F(i) for x in m.micro(tr if m is c1 else T, 1, 5000, 0, 0., *z) for i, _ in x] for m, z in ((c1, ()), (c2, (.5,)))); res['f same frames'] = a == b; print('f the 5000 frames drawn are the same, in the same order, with and without virtual views:', a == b, '; virtual views on frames without any:', sum(bool(T[i].get('virtual')) and F(i) not in has for i in range(len(T))))
    res = {k: bool(v) for k, v in res.items()}; print(res, '\nALL PASS' if all(res.values()) else '\nFAILED'); return 0 if all(res.values()) else 1


def main(argc, *argv):
    a = argv[2:]
    if argv[1] == 'make':
        kv = dict(x.split('=') for x in a[3:] if '=' in x); make(*a[:3], *[x for x in a[3:] if '=' not in x], **{k: int(v) for k, v in kv.items()}); return 0
    if argv[1] == 'sheet':
        sheet(*a[:3], *map(int, a[3:])); return 0
    if argv[1] == 'detail':
        detail(*a[:2], *map(int, a[2:])); return 0
    return dict(census=census, report=report, selftest=selftest)[argv[1]](*a) or 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
