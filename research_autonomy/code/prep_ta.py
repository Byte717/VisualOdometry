"""Training family TartanAirV2 for Block C1. Single frames are read out of the public zips by range request; nothing else is downloaded.
usage: python prep_ta.py fetch <raw dir> [envs|all] [per trajectory] [cap per env]   |   test <raw dir>   |   look <raw dir> <pictures dir> [envs|all] [frames]   |   pack <raw dir> <out dir> [total, spread evenly over environments]   |   over <out dir> <pictures dir> [frames]
fetch keeps the original PNGs and one <Env>.idx per environment (resumable per frame). Per trajectory: equal time segments, in each the first frame in hash order with |roll| <= 10 and |pitch| <= 40 degrees whose crop is neither dark, flat, blocked nor empty; rejects are counted.
test asks which depth convention makes flat patches flat, and whether focal 320 puts floors level under the given poses. look draws 1.8 m bars at the depth of many points, to judge the unit by eye. pack cuts the crop, masks sky (depth beyond 200 m, and six sky domes small enough to come nearer than that) and writes the panel.
Source: huggingface.co/datasets/theairlabcmu/tartanair2 (BSD-3-Clause on the card, CC BY 4.0 on tartanair.org). 640x640, focal 320, float32 z-depth stored as the 4 bytes of a PNG pixel."""
import collections
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import requests
from remotezip import RemoteZip

HF = 'https://huggingface.co'; REPO = 'theairlabcmu/tartanair2'; FAR, NEAR, F, S = 200., .05, 320., 640
SITE = [(r'^OldTown', 'OldTown'), (r'^SeasonalForest', 'SeasonalForest'), (r'^OldBrickHouse', 'OldBrickHouse'), (r'^WaterMill', 'WaterMill'), (r'^ArchVizTinyHouse', 'ArchVizTinyHouse')]
DROP = {'JapaneseAlley': 'about 2.3x too large: bicycles 4.1-4.3 m, their wheels 1.6 m, a stool 1.35 m, a shop door 4.4 m', 'OldBrickHouseDay': 'about 1.3x too large and uneven: coat stand 2.15 m, armchair 1.1 m wide, doors 2.3-2.5 m', 'OldBrickHouseNight': 'same house: piano 1.9 m high, console table 1.3 m, stair step .48 m along the slope, but toilet seat .44 m',
        'ForestEnv': 'plants only, and about 1.5-2x larger than usual: trunks .5-1.1 m thick, fern leaves 1.1-1.4 m, a leafy herb .85 m',
        **dict.fromkeys(['BrushifyMoon', 'TerrainBlending', 'ShoreCaves', 'Ocean'], 'cannot be checked: no object of known size (Ocean: only fish, which measure about .5 m)')}   # environment: why its physical scale is not trusted (sizes measured in 3D between hand-picked pixels)
DOME = {'OldTownNight': (-24.96, 60.01, 7.21, 164.95), 'OldBrickHouseDay': (1.98, -.99, 1.82, 79.48), 'Prison': (-2.41, 3.40, 1.92, 139.28), 'RetroOffice': (-2.67, 3.05, 6.54, 204.65), 'ShoreCaves': (72.15, 5.52, 41.35, 408.91), 'AmusementPark': (3.80, -11.22, 2.49, 408.95)}   # sky spheres in world coordinates (centre, radius), fitted to the depth itself: every sky pixel lies within 1% of them
cv2.setNumThreads(1); NET = collections.Counter(); H = requests.Session(); H.headers['User-Agent'] = 'python-requests'
H.hooks['response'].append(lambda r, *a, **k: NET.update(bytes=int(r.headers.get('content-length') or 0), requests=1))


def site(e):
    return next((s for p, s in SITE if re.match(p, e)), e)


def hf(u, **k):
    for i in range(12):
        r = H.get(HF+u, timeout=90, **k)
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status(); return r
        t = re.search(r't=(\d+)', r.headers.get('ratelimit', '')); t = min(300, int(t.group(1))+5 if t else 30); print('HTTP', r.status_code, 'wait', t, flush=True); time.sleep(t)
    raise IOError(u)


class Zip:
    """One remote zip; a dropped connection or an expired link is reopened."""
    def __init__(self, p):
        self.p, self.z = p, None; self.names = set(self.do(lambda z: z.namelist()))

    def do(self, f):
        for i in range(6):
            try:
                if self.z is None:
                    self.z = RemoteZip(hf(f'/datasets/{REPO}/resolve/main/{self.p}', allow_redirects=False).headers['location'], session=H)
                return f(self.z)
            except Exception as e:
                self.z = None; err = e; print('RETRY', self.p, repr(e)[:120], flush=True); time.sleep(5*(i+1))
        raise err

    def read(self, n):
        return self.do(lambda z: z.read(n))


def hx(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)


def crop(i):
    """Centred crop for one frame id: horizontal angle uniform in 40..90 degrees, aspect log-uniform between 3:4 and 16:9 as far as 640 rows allow."""
    r = np.random.default_rng(hx('ta1:'+i)); w = min(S, 2*round(F*np.tan(np.radians(r.uniform(40, 90))/2))); a = np.exp(r.uniform(np.log(max(.75, w/S)), np.log(16/9))); return w, min(S, 2*round(w/a/2))


def cut(a, i):
    w, h = crop(i); return a[(S-h)//2:(S+h)//2, (S-w)//2:(S+w)//2]


def rgbd(raw, r):
    a, d = [cv2.imread(f"{raw}/png/{r['file']}_{k}.png", -1) for k in 'id']
    if a is None or d is None or a.shape[:2] != (S, S) or d.shape != (S, S, 4) or d.dtype != np.uint8:
        raise ValueError(f"bad picture {r['file']}")
    return np.ascontiguousarray(a[..., 2::-1]), np.ascontiguousarray(d).view('<f4')[..., 0].copy()


def rot(q):
    x, y, z, w = q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def clean(d, r):
    """Metric z-depth with sky and nonsense set to 0."""
    d = np.where(np.isfinite(d) & (d > NEAR) & (d < FAR), d, 0).astype(np.float32)
    if r['env'] in DOME:
        *c, R = DOME[r['env']]; u = (np.arange(S)-S/2+.5)/F; X, Y = np.meshgrid(u, u); p = (np.stack([np.ones_like(X), X, Y], -1)@rot(np.array(r['pose'][3:])).T)*d[..., None]+np.array(r['pose'][:3]); q = np.linalg.norm(p-np.array(c), axis=-1)/R; d[(q > .985) & (q < 1.015)] = 0
    return d


def judge(a, d, i):
    c, z = cut(a, i), cut(d, i); v = np.isfinite(z) & (z > NEAR) & (z < FAR); g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY); s = dict(valid=float(v.mean()), far=float((z >= FAR).mean()), bad=float((~np.isfinite(z) | (z <= NEAR)).mean()), med=float(np.median(z[v])) if v.any() else 0, lum=float(g.mean()), sd=float(g.std()))
    return s, 'dark' if s['lum'] < 12 else 'flat' if s['sd'] < 8 else 'empty' if s['valid'] < .2 else 'blocked' if s['med'] < .4 else ''


def env(a):
    raw, e, per, cap = a; p = f'{raw}/{e}.idx'; no = collections.Counter(); R = []; t0 = time.time(); NET.clear(); H.mount('https://', requests.adapters.HTTPAdapter())     # a forked worker must not share the parent's connection
    if os.path.exists(p):
        return e, 'cached', 0, 0
    try:
        T = []
        for lv in ('easy', 'hard'):
            try:
                zi, zd = Zip(f'{e}/Data_{lv}/image_lcam_front.zip'), Zip(f'{e}/Data_{lv}/depth_lcam_front.zip')
            except requests.HTTPError as x:
                print('NO ZIP', e, lv, x.response.status_code, flush=True); no['no zip'] += 1; continue
            by = collections.defaultdict(list)
            for n in sorted(zi.names):
                m = re.match(r'(.*/(P\d+))/image_lcam_front/(\d+)_lcam_front\.png$', n)
                if m:
                    q = f'{m[1]}/depth_lcam_front/{m[3]}_lcam_front_depth.png'; by[m[1], m[2]].append((m[3], n, q)) if q in zd.names else no.update(['no depth file'])
            T += [(lv, P, b, v, zi, zd) for (b, P), v in by.items() if f'{b}/pose_lcam_front.txt' in zi.names or no.update(['no pose file'])]
        T.sort(key=lambda t: hx(f'traj:{e}:{t[0]}:{t[1]}')); n = min(per*len(T), cap)
        for k, (lv, P, b, v, zi, zd) in enumerate(T):
            pose = np.array([[float(x) for x in l.split()] for l in zi.read(f'{b}/pose_lcam_front.txt').decode().splitlines() if l.strip()]); q = n//len(T)+(k < n % len(T))
            for s in range(q):
                c = sorted(v[s*len(v)//q:(s+1)*len(v)//q], key=lambda x: hx(f'frame:{e}:{lv}:{P}:{x[0]}')); tried = 0; got = False
                for fr, ni, nd in c:
                    if int(fr) >= len(pose):
                        no['no pose line'] += 1; continue
                    M = rot(pose[int(fr), 3:]); roll, pitch = np.degrees([np.arctan2(M[2, 1], M[2, 2]), -np.arcsin(np.clip(M[2, 0], -1, 1))])
                    if abs(roll) > 10 or abs(pitch) > 40:
                        no['tilted'] += 1; continue
                    i = f'{e}/{lv}/{P}/{fr}'; f = i.replace('/', '__'); r = dict(id=i, env=e, scene=site(e), file=f, pose=pose[int(fr)].tolist(), roll=float(roll), pitch=float(pitch))
                    for z, nm, kk in ((zi, ni, 'i'), (zd, nd, 'd')):
                        if not os.path.exists(f'{raw}/png/{f}_{kk}.png'):
                            open(f'{raw}/png/{f}_{kk}.tmp', 'wb').write(z.read(nm)); os.replace(f'{raw}/png/{f}_{kk}.tmp', f'{raw}/png/{f}_{kk}.png')
                    st, why = judge(*rgbd(raw, r), i); tried += 1
                    if not why:
                        R.append(dict(r, **st)); got = True; break
                    no[why] += 1; [os.remove(f'{raw}/png/{f}_{kk}.png') for kk in 'id']
                    if tried == 5:
                        break
                no['segment without a frame'] += not got
        open(p+'.tmp', 'w').writelines(json.dumps(r)+'\n' for r in R); os.replace(p+'.tmp', p)
        print(e, 'trajectories', len(T), 'frames', len(R), 'rejects', dict(no), 'valid %.2f' % np.mean([r['valid'] for r in R]) if R else '', 'median depth %.1f' % np.median([r['med'] for r in R]) if R else '', 'MB %.0f' % (NET['bytes']/1e6), 'requests', NET['requests'], round(time.time()-t0), 's', flush=True)
        return e, 'ok' if R else 'no frames', NET['bytes'], len(R)
    except Exception as x:
        print('FAILED', e, repr(x)[:300], flush=True); return e, 'failed', NET['bytes'], 0


def rows(raw):
    return [json.loads(l) for p in sorted(os.listdir(raw)) if p.endswith('.idx') for l in open(f'{raw}/{p}')]


def tiles(d, z):
    """Least-squares plane 1/z = A u + B v + C on every 64 px tile where the stored depth d is fully valid. Returns tile radius from the axis, relative residual, coefficients."""
    p = np.arange(S)-S/2+.5; o = []
    for y in range(0, S, 64):
        for x in range(0, S, 64):
            q = d[y:y+64, x:x+64]
            if q.min() > NEAR and q.max() < FAR and q.max() < 3*q.min():
                X, Y = np.meshgrid(p[x:x+64:4], p[y:y+64:4]); A = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1); b = 1/z[y:y+64:4, x:x+64:4].ravel().astype(np.float64); c = np.linalg.lstsq(A, b, rcond=None)[0]; o.append((np.hypot(x+32-S/2, y+32-S/2), np.sqrt(np.mean((A@c-b)**2))/b.mean(), c))
    return o


def test(raw):
    R = rows(raw); u = (np.arange(S)-S/2+.5)/F; X, Y = np.meshgrid(u, u); n = np.sqrt(1+X*X+Y*Y).astype(np.float32); V = collections.defaultdict(list); L = collections.defaultdict(list); bad = 0
    for r in R:
        try:
            d = rgbd(raw, r)[1]
        except ValueError as e:
            print('FAILED', e); bad += 1; continue
        M = rot(np.array(r['pose'][3:]))
        for (rad, ez, c), (_, er, _) in zip(tiles(d, d), tiles(d, d/n)):
            if rad > 200 and min(ez, er) < 1e-3:
                V[r['env']].append(np.log(er/max(ez, 1e-9)))
            if ez < 1e-3:
                for f in (240, 280, 300, 320, 340, 360, 420):
                    m = M@np.array([c[2], c[0]*f, c[1]*f]); L[f].append(abs(m[2])/np.linalg.norm(m))
    a = np.concatenate(list(V.values())); print('frames', len(R), 'unreadable', bad, '| off-axis flat tiles', len(a), 'better as z %.4f' % (a > 0).mean(), 'median residual ratio ray/z %.1f' % np.exp(np.median(a)))
    print('environments where fewer than 90%% of tiles prefer z: %s' % {e: (len(v), round(float(np.mean(np.array(v) > 0)), 2)) for e, v in V.items() if np.mean(np.array(v) > 0) < .9})
    for f, v in L.items():
        g = np.degrees(np.arccos(np.clip(v, 0, 1))); print('focal', f, 'flat tiles', len(g), 'within 0.5 deg of level %.3f' % (g < .5).mean(), 'within 2 deg %.3f' % (g < 2).mean())


def bars(a, d, i, m=1.8):
    a = a.copy(); w, h = crop(i); cv2.rectangle(a, ((S-w)//2, (S-h)//2), ((S+w)//2-1, (S+h)//2-1), (255, 255, 0), 1)
    for y in range(70, S, 95):
        for x in range(40, S, 80):
            z = d[y, x]; l = m*F/z if NEAR < z < FAR else 0
            if 8 < l < 450:
                c = tuple(int(v) for v in cv2.applyColorMap(np.uint8([[(x*7+y*3) % 256]]), cv2.COLORMAP_HSV)[0, 0]); cv2.line(a, (x, y), (x, int(y-l)), c, 2); cv2.line(a, (x-4, y), (x+4, y), c, 2); cv2.line(a, (x-4, int(y-l)), (x+4, int(y-l)), c, 2); cv2.putText(a, '%.1f' % z, (x+4, y-2), 0, .38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(a, i, (6, 16), 0, .5, (255, 60, 60), 1, cv2.LINE_AA); return a


def paint(d):
    v = (d > NEAR) & (d < FAR); q = np.log(np.where(v, d, 1)); lo, hi = np.percentile(q[v], [1, 99]) if v.any() else (0, 1); c = cv2.applyColorMap(np.uint8(np.clip((hi-q)/max(hi-lo, 1e-3), 0, 1)*255), cv2.COLORMAP_TURBO)[..., ::-1].copy(); c[~v] = 0; return c


def sheet(p, im, n):
    im = im+[np.zeros_like(im[0])]*(-len(im) % n); cv2.imwrite(p, np.vstack([np.hstack(im[k:k+n]) for k in range(0, len(im), n)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argc, *argv):
    step, raw = argv[1:3]
    if step == 'fetch':
        os.makedirs(f'{raw}/png', exist_ok=True); w = argv[3] if argc > 3 else 'all'; per = int(argv[4]) if argc > 4 else 5; cap = int(argv[5]) if argc > 5 else 40; d = hf(f'/api/datasets/{REPO}').json(); E = sorted({x['rfilename'].split('/')[0] for x in d['siblings'] if '/Data_' in x['rfilename']}); E = E if w == 'all' else [e for e in E if e in w.split(',')]; print('revision', d['sha'], 'licence', d['cardData'], 'gated', d['gated'], len(E), 'environments', flush=True)
        with ProcessPoolExecutor(4) as x:
            o = list(x.map(env, [(raw, e, per, cap) for e in E]))
        print('DONE', collections.Counter(r[1] for r in o), 'not ok', [r[:2] for r in o if r[1] not in ('ok', 'cached')], 'frames in index', len(rows(raw)), 'GB downloaded in this run %.2f' % (sum(r[2] for r in o)/1e9)); return int(any(r[1] == 'failed' for r in o))
    if step == 'test':
        test(raw); return 0
    out = argv[3]; os.makedirs(out, exist_ok=True)
    if step == 'look':
        by = collections.defaultdict(list); [by[r['env']].append(r) for r in rows(raw)]; n = int(argv[5]) if argc > 5 else 6
        for e in sorted(by) if argc < 5 or argv[4] == 'all' else argv[4].split(','):
            q = [by[e][i] for i in np.unique(np.linspace(0, len(by[e])-1, n).round().astype(int))]; sheet(f'{out}/{e}.jpg', [bars(*rgbd(raw, r), r['id']) for r in q], 3)
        return 0
    if step == 'over':
        R = [json.loads(l) for l in open(f'{raw}/index.jsonl')]; im = []
        for r in sorted(R, key=lambda r: hx('over:'+r['id']))[:int(argv[4]) if argc > 4 else 12]:
            z = np.load(f"{raw}/{r['npz']}"); a, d = z['rgb'], z['depth']; k = 400/max(a.shape[:2]); g = cv2.addWeighted(a, .45, paint(d), .55, 0); im.append(np.zeros((400, 804, 3), np.uint8)); a, g = [cv2.resize(q, None, fx=k, fy=k) for q in (a, g)]; im[-1][:a.shape[0], :a.shape[1]] = a; im[-1][:a.shape[0], 402:402+a.shape[1]] = g[:, :402]; cv2.putText(im[-1], r['id'], (4, 394), 0, .45, (255, 255, 0), 1)
        sheet(f'{out}/over.jpg', im, 2); return 0
    R = rows(raw); no = collections.Counter(); A = []; n = int(argv[4]) if argc > 4 else 0; by = collections.defaultdict(list)
    for r in sorted(R, key=lambda r: hx('pack:'+r['id'])):
        by[r['env']].append(r)
    if n:                      # a small check panel: the same number from every environment
        k = n//sum(e not in DROP for e in by); R = [r for v in by.values() for r in v[:k]]
    for r in sorted(R, key=lambda r: r['id']):
        if r['env'] in DROP:
            no['scale not trusted'] += 1; continue
        try:
            a, d = rgbd(raw, r); a, d = cut(a, r['id']), cut(clean(d, r), r['id'])
        except ValueError as e:
            print('FAILED', e); no['unreadable'] += 1; continue
        why = 'empty after sky mask' if (d > 0).mean() < .2 else 'mostly black' if (cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) < 8).mean() > .6 else ''
        if why:
            no[why] += 1; continue
        h, w = d.shape; K = np.array([[F, 0, w/2], [0, F, h/2], [0, 0, 1]], np.float32); p = f"{out}/{r['file']}.npz"
        np.savez(p[:-4]+'.tmp.npz', rgb=np.ascontiguousarray(a), depth=np.ascontiguousarray(d), K=K); os.replace(p[:-4]+'.tmp.npz', p)
        A.append(dict(id=r['id'], family='TartanAirV2', scene=site(r['env']), npz=r['file']+'.npz', env=r['env'], hfov=round(2*np.degrees(np.arctan(w/2/F)), 2), hw=[h, w], valid=round(float((d > 0).mean()), 4)))
    open(f'{out}/index.jsonl.tmp', 'w').writelines(json.dumps(r)+'\n' for r in A); os.replace(f'{out}/index.jsonl.tmp', f'{out}/index.jsonl'); v = np.array([r['valid'] for r in A]); print('frames', len(A), 'sites', len({r['scene'] for r in A}), 'environments', len({r['env'] for r in A}), 'left out', dict(no), '| distinct view angles', len({r['hfov'] for r in A}), 'range', min(r['hfov'] for r in A), max(r['hfov'] for r in A), '| valid fraction: mean %.3f' % v.mean(), 'percentiles 5/50/95', np.percentile(v, [5, 50, 95]).round(3).tolist())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
