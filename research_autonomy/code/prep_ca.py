"""Training family CARLA with varying cameras (Koledic, zenodo.org/records/7899804, CC BY 4.0). Reads the zip's index by byte range, takes n frames by hash, equal per town and per view-angle bin, and fetches only those, 20 frames per multi-range request, one request at a time. scene = town: file names hold town, size, hFoV, camera height and pitch, no location, so a finer site would split places.
usage: python prep_ca.py get <out dir> [frames=2000] [stop after k]   |   python prep_ca.py test <out dir>   |   python prep_ca.py look <out dir> <jpg dir> [k=12] [ids]
       python prep_ca.py sub <out dir> <panel dir> [n=300]   (index only, for predict.py)   |   python prep_ca.py rep <predict.py output.jsonl>
get: resumable (existing npz are skipped), CRC checked, failures go to <out>/failed.jsonl. Depth is metres as stored, 0 beyond 200 m (CARLA writes sky as its 1000 m far plane). The raw array is written unconverted because `test` shows it is z.
test: road pixels under the known camera height and pitch. z of flat ground = h/(y cos p - sin p); compared with depth read as z and as ray distance. K is tested by the slope of 1/z over image rows, which gives the focal length from the camera height alone. Frames with an odd median depth are listed."""
import collections
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib

import cv2
import numpy as np

URL = 'https://zenodo.org/api/records/7899804/files/CARLA_dataset.zip/content'; SIZE = 43947192506
NAME = re.compile(r'(images|depths)/((Town\w+?)_(\d+)_(\d+)_([\d.]+)_([\d.]+)_(-?[\d.]+))\.(png|npy)$'); BINS, FAR, PER = 25, 200., 20; GOT = [0]


def http(rng):
    """Bytes of the given inclusive ranges, {start: bytes}; waits on 429 and on server errors."""
    for k in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': 'bytes='+','.join(f'{a}-{b}' for a, b in rng)}), timeout=120) as q:
                cr = q.headers.get('content-range'); left = int(q.headers.get('x-ratelimit-remaining', 99)); b = q.read(); st = q.status
            GOT[0] += len(b)
            if left < 5:
                time.sleep(30)
            if st != 206:
                raise IOError(f'status {st}')
            if cr:                 # one range; several come as a multipart body that this server labels octet-stream
                assert len(rng) == 1 and len(b) == rng[0][1]-rng[0][0]+1; return {rng[0][0]: b}
            o, p = {}, 0
            while True:            # step by the stated lengths, so data that looks like a boundary does no harm; lines end in LF here, CRLF elsewhere
                m = re.compile(rb'content-range: bytes (\d+)-(\d+)/\d+\r?\n\r?\n', re.I).search(b, p, p+600)
                if not m:
                    break
                x, z = int(m[1]), int(m[2]); o[x] = b[m.end():m.end()+z-x+1]; p = m.end()+z-x+1
            if set(o) != {a for a, _ in rng}:
                raise IOError(f'{len(o)} of {len(rng)} ranges returned')
            return o
        except (urllib.error.URLError, IOError, TimeoutError) as x:
            w = 60 if getattr(x, 'code', 0) == 429 else 5*2**min(k, 4); print('retry', k, repr(x)[:120], 'wait', w, flush=True); time.sleep(w)
    raise IOError('gave up')


class Tail(io.RawIOBase):
    """Just enough of a file for zipfile to read the index at the end of the archive."""
    def __init__(self): self.p, self.o = 0, SIZE-11_000_000; self.b = http([(self.o, SIZE-1)])[self.o]
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = (0, self.p, SIZE)[w]+o; return self.p
    def read(self, k=-1): a = self.p-self.o; assert a >= 0; r = self.b[a:] if k < 0 else self.b[a:a+k]; self.p += len(r); return r


def index(path):
    """{stem: {images|depths: [first byte, last byte, crc]}}"""
    if not os.path.exists(path):
        I = sorted(zipfile.ZipFile(Tail()).infolist(), key=lambda i: i.header_offset); d = collections.defaultdict(dict)
        for i, nx in zip(I, [i.header_offset for i in I[1:]]+[I[-1].header_offset+30+len(I[-1].filename)+200+I[-1].compress_size]):
            m = NAME.match(i.filename)
            if m:
                d[m[2]][m[1]] = [i.header_offset, nx-1, i.CRC]
        json.dump(d, open(path+'.tmp', 'w')); os.replace(path+'.tmp', path)
    return {s: v for s, v in json.load(open(path)).items() if len(v) == 2}


def pick(D, n):
    """n/towns frames per town, spread over 25 view-angle bins, hash order inside a bin; a short bin is topped up from the others."""
    T = collections.defaultdict(lambda: collections.defaultdict(list)); h = lambda s: hashlib.sha256(('r4ca:'+s).encode()).hexdigest()
    for s in D:
        m = NAME.match(f'images/{s}.png'); T[m[3]][min(BINS-1, int((float(m[6])-40)/60*BINS))].append(s)
    out = []
    for t in sorted(T):
        q = [(k, b, s) for b in T[t] for k, s in enumerate(sorted(T[t][b], key=h))]; out += [s for _, _, s in sorted(q)[:n//len(T)]]
    return sorted(out, key=h)


def member(b, crc):
    n, e = int.from_bytes(b[26:28], 'little'), int.from_bytes(b[28:30], 'little'); assert b[:4] == b'PK\x03\x04'
    r = zlib.decompressobj(-15).decompress(b[30+n+e:]) if b[8] == 8 else b[30+n+e:]
    if zlib.crc32(r) != crc:
        raise IOError('CRC mismatch')
    return r


def frame(stem, png, npy):
    rgb = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]; d = np.load(io.BytesIO(npy), allow_pickle=False).astype(np.float32).squeeze(); h, w = rgb.shape[:2]; m = NAME.match(f'images/{stem}.png')
    if d.shape != (h, w) or (w, h) != (int(m[4]), int(m[5])):
        raise ValueError(f'shape {d.shape} {rgb.shape}')
    f = w/2/math.tan(math.radians(float(m[6]))/2); d = np.where(np.isfinite(d) & (d > 0) & (d <= FAR), d, 0).astype(np.float32)
    if (d > 0).mean() < .05:
        raise ValueError('under 5% valid depth')
    return dict(rgb=rgb, depth=d, K=np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]], np.float32))


def get(out, n, stop):
    os.makedirs(out, exist_ok=True); D = index(f'{out}/zip_index.json'); P = pick(D, n); todo = [s for s in P if not os.path.exists(f'{out}/{s}.npz')][:stop]; print('paired frames', len(D), 'picked', len(P), 'to fetch', len(todo), flush=True); bad = 0; t0 = time.time()
    for i in range(0, len(todo), PER):
        S = todo[i:i+PER]
        try:
            B = http(sorted((D[s][k][0], D[s][k][1]) for s in S for k in ('images', 'depths')))
        except IOError as e:
            B = {}; print('FAILED batch', i, repr(e)[:200], flush=True)
        for s in S:
            try:
                z = frame(s, *(member(B[D[s][k][0]], D[s][k][2]) for k in ('images', 'depths'))); np.savez_compressed(f'{out}/.{s}.tmp.npz', **z); os.replace(f'{out}/.{s}.tmp.npz', f'{out}/{s}.npz')
            except Exception as e:
                bad += 1; print('FAILED', s, repr(e)[:200], flush=True); open(f'{out}/failed.jsonl', 'a').write(json.dumps(dict(id=s, error=repr(e)[:200]))+'\n')
        print(min(i+PER, len(todo)), 'of', len(todo), 'failed', bad, 'MB', GOT[0]//10**6, round(time.time()-t0), 's', flush=True)
    ok = [s for s in sorted(P) if os.path.exists(f'{out}/{s}.npz')]
    with open(f'{out}/index.jsonl.tmp', 'w') as f:
        f.writelines(json.dumps(dict(id=s, family='CARLA', scene=s.split('_')[0], npz=s+'.npz'))+'\n' for s in ok)
    os.replace(f'{out}/index.jsonl.tmp', f'{out}/index.jsonl'); print('DONE', len(ok), 'of', len(P), 'failed this run', bad, 'bytes fetched this run', GOT[0], flush=True)


def test(out):
    R = [json.loads(x) for x in open(f'{out}/index.jsonl')]; rows, V, Q, F = [], [], [], []
    for r in R:
        z = np.load(f"{out}/{r['npz']}"); d, f = z['depth'].astype(np.float64), float(z['K'][0, 0]); h, w = d.shape; m = NAME.match(f"images/{r['id']}.png"); H, p = float(m[7]), math.radians(float(m[8])); y, x = np.mgrid[:h, :w]; y, x = (y+.5-h/2)/f, (x+.5-w/2)/f; s = np.sqrt(1+x*x+y*y)
        V.append((d > 0).mean()); Q.append(np.percentile(d[d > 0], [1, 50, 99])); F.append(float(m[6]))
        with np.errstate(divide='ignore', invalid='ignore'):
            g = H/(y*math.cos(p)-math.sin(p)); a, b = np.log(d/g), np.log(d/(g*s))
        k = (g > 0) & (g < 15) & (d > 0)
        if k.sum() < 2000:
            continue
        e = k & (s > np.quantile(s[k], .8)); c = k & (abs(x) < .1); ok = (abs(a[k]) < .05).mean(), (abs(b[k]) < .05).mean()
        q = k & (abs(a) < .2) & (abs(x) < .3); fy = math.cos(p)/(H*np.polyfit(y[q]*f, 1/d[q], 1)[0])/f if q.sum() > 2000 else np.nan
        rows.append((float(m[6]), np.median(a[c]) if c.sum() > 50 else np.nan, np.median(a[e]), np.median(b[e]), np.median(np.log(s[e])), *ok, fy))
    A = np.array(rows); V, Q, F = np.array(V), np.array(Q), np.array(F); print('frames', len(R), 'valid fraction: median %.3f min %.3f p5 %.3f max %.3f' % (np.median(V), V.min(), np.percentile(V, 5), V.max()), 'depth m, median over frames of p1 %.2f p50 %.2f p99 %.1f' % tuple(np.median(Q, 0)), 'range of frame medians %.2f to %.1f' % (Q[:, 1].min(), Q[:, 1].max()))
    print('towns', dict(collections.Counter(r['scene'] for r in R)), 'distinct hFoV', len(set(F)), 'range', min(F), max(F)); print('ground test on', len(A), 'frames: near-centre ln(d/ground z) median %.4f' % np.nanmedian(A[:, 1]))
    for lo, hi in ((40, 60), (60, 80), (80, 101), (40, 101)):
        q = A[(A[:, 0] >= lo) & (A[:, 0] < hi)]; print(f'hFoV {lo}-{hi}: n {len(q)}; outer pixels, median ln error if z %.4f, if ray %.4f (expected gap %.4f); share of ground pixels within 5%%: if z %.3f, if ray %.3f' % tuple(np.median(q[:, 2:7], 0)), 'focal from ground / focal from hFoV: median %.4f, p10 %.3f, p90 %.3f, n %d' % (*np.nanpercentile(q[:, 7], [50, 10, 90]), np.isfinite(q[:, 7]).sum()))
    print('median depth under 2.5 m:', [(R[i]['id'], round(Q[i, 1], 2)) for i in np.flatnonzero(Q[:, 1] < 2.5)][:20], 'over 80 m:', [(R[i]['id'], round(Q[i, 1], 1)) for i in np.flatnonzero(Q[:, 1] > 80)][:20], 'counts', int((Q[:, 1] < 2.5).sum()), int((Q[:, 1] > 80).sum()))


def look(out, dst, n, ids=()):
    os.makedirs(dst, exist_ok=True); R = sorted((json.loads(x) for x in open(f'{out}/index.jsonl')), key=lambda r: hashlib.sha256(('look:'+r['id']).encode()).hexdigest()); by = collections.defaultdict(list); [by[r['scene']].append(r) for r in R]; L = [r for k in range(n) for t in sorted(by) for r in by[t][k:k+1]][:n]; L = [r for r in R if r['id'] in ids] or L; T = []
    for r in L:
        z = np.load(f"{out}/{r['npz']}"); a, d = z['rgb'][..., ::-1], z['depth']; c = cv2.applyColorMap((255*(1-np.clip(np.log(np.maximum(d, 1e-3)/1.5)/np.log(200/1.5), 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO); c[d == 0] = 0; q = np.vstack([a, cv2.addWeighted(a, .45, c, .55, 0)]).copy(); cv2.putText(q, r['id'], (8, 24), 0, .7, (0, 0, 255), 2); T.append(q)
    for i in range(0, len(T), 6):
        t = T[i:i+6]; t += [t[0]*0]*(len(t) % 2); cv2.imwrite(f'{dst}/look_{i//6}.jpg', cv2.resize(np.vstack([np.hstack(t[j:j+2]) for j in range(0, len(t), 2)]), None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('looked at', [r['id'] for r in L])


def sub(out, dst, n):
    os.makedirs(dst, exist_ok=True); R = [json.loads(x) for x in open(f'{out}/index.jsonl')]; by = collections.defaultdict(list); [by[r['scene']].append(r) for r in sorted(R, key=lambda r: hashlib.sha256(('sub:'+r['id']).encode()).hexdigest())]; L = [r for k in range(n) for t in sorted(by) for r in by[t][k:k+1]][:n]
    open(f'{dst}/index.jsonl', 'w').writelines(json.dumps(dict(r, npz=os.path.relpath(f"{out}/{r['npz']}", dst)))+'\n' for r in L); print('panel', len(L), dict(collections.Counter(r['scene'] for r in L)))


def rep(path):
    A = [json.loads(x) for x in open(path)]; print(path, 'rows', len(A), 'failed', sum('fail' in r for r in A)); A = [r for r in A if 'fail' not in r]
    def line(t, q):
        e, al = np.array([r['e_med'] for r in q]), np.array([r['al'] for r in q]); print(f'{t:<22} n {len(q):4d}  e_med median {np.median(e):+.3f} sd {e.std():.3f} iqr {np.percentile(e, 75)-np.percentile(e, 25):.3f}  al median {np.median(al):.3f} p90 {np.percentile(al, 90):.3f}  rel median {np.median([r["rel"] for r in q]):.3f}  d1 mean {np.mean([r["d1"] for r in q]):.3f}  fov error median {np.median([r["fov"]-r["fov_gt"] for r in q]):+.1f} deg')
    for g in sorted({r['reg'] for r in A}):
        B = [r for r in A if r['reg'] == g]; line(g+' all', B); [line(f'{g} {t}', [r for r in B if r['scene'] == t]) for t in sorted({r['scene'] for r in B})]; [line(f'{g} hFoV {a}-{a+20}', [r for r in B if a <= r['fov_gt'] < a+20]) for a in (40, 60, 80)]


def main(argc, *argv):
    if argv[1] == 'get':
        get(argv[2], int(argv[3]) if argc > 3 else 2000, int(argv[4]) if argc > 4 else 10**9)
    elif argv[1] == 'test':
        test(argv[2])
    elif argv[1] == 'sub':
        sub(argv[2], argv[3], int(argv[4]) if argc > 4 else 300)
    elif argv[1] == 'rep':
        rep(argv[2])
    else:
        look(argv[2], argv[3], int(argv[4]) if argc > 4 else 12, argv[5:])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
