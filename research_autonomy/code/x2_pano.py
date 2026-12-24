"""K11 (X2.2): do public 360 degree walks with GPS give usable metric labels? CPU except the four ensemble members. Rules: experiments/X2/K11/AMENDMENT_1.md; open choices: NOTES.md there.
usage: python x2_pano.py dump <work>                     needed columns of the weekly Panoramax dump by range reads, one connection (hard stop at 5.0 GB in all, kept in <work>/bytes.json)
       python x2_pano.py list <work> <out>               qualifying tracks, the two ranked lists, the dry-run tracks, counts; no photo is fetched
       python x2_pano.py selftest [chain work dir]       scale, map projection, marks (one set must pass, two must not); with a dir also the whole chain on a rendered street
       python x2_pano.py dry <work> <out> <px> <win> [n] tracks outside both lists: share of photos placed and run time, nothing else
       python x2_pano.py freeze <work> <out>             fixes this file, its settings and the lists by checksum; needs the dry run at the chosen settings
       python x2_pano.py look <work> <out>               after the freeze: valid views and a picture sheet of the dry tracks, no scale
       python x2_pano.py run <work> <out> foot|bike [track,..]   fetch, reconstruct, scale, two views, delete photos; one track at a time, resumable; prints no scale. An outage or a crash stops it without a row; named tracks = COLMAP itself crashed on them twice
       python x2_pano.py pack <work> <out> foot|bike     views as a panel for predict.py (regime U, --maps --mapsize=880)
       python x2_pano.py score <work> <out> foot|bike <member results dir>       ONE look; bike only after foot's result is on file
Photos: IGN / Panoramax, Licence Ouverte 2.0. Contributors are kept as hashes only.
Frames: camera x right, y down, z forward (COLMAP). Panorama of W x H px: u = (atan2(x, z)/2pi + .5) W, v = (asin(y/|r|)/pi + .5) H."""
import collections
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import cv2
import numpy as np

DUMP, IGN, UA = 'https://api.panoramax.xyz/data/geoparquet/panoramax.parquet', 'https://panoramax.ign.fr', {'User-Agent': 'research-client'}
CAP, GB, MINW = 5e9, 25e9, 5300                                 # bytes read from the dump since the start (ruling 2); photo bytes per group; panorama width
GROUPS = dict(foot=(0, 2.2, 3), bike=(2.2, 7., 5))              # median speed in m/s from, to; camera models needed
NLIST, NMIN, NCON, PER, LMIN, LMAX, RMS = 60, 40, 25, 2, 60, 120, 50.
MINUTES, PLACED, DMAX = 60, .8, .25
VW, VH, FOV, TRIES, NPT, SEEN, ANG, NEAR, FAR, CELLS = 880, 660, (60, 75), 8, 100, 3, 3., 1., 50., 4
PX, WIN = 2880, 8                                               # set by the dry run, then frozen: panorama width for matching, photos matched before and after
LOOP_M, LOOP_N, MASK, THREADS = 15., 4, 40., 16                 # extra pairs: up to 4 photos within 15 m by GPS; rows more than 40 degrees below the horizon are masked
ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']

sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
hint = lambda s: int(sha(s), 16)
cam = lambda s: re.sub(r'\.photo.*| fs\d.*|["\']|\b(arashi vision|insta360|gopro|none)\b', '', str(s).lower()).strip()      # one name per camera, whatever the file writer put around it
rd = lambda p: [json.loads(x) for x in open(p)] if os.path.exists(p) else []


# ---------- geometry ----------
def enu(lat, lon):
    """Degrees to local east-north metres on the WGS84 ellipsoid, about the mean position."""
    a, e2 = 6378137., .00669437999014; p0, l0 = np.mean(lat), np.mean(lon); s = np.sin(np.radians(p0)); w = 1-e2*s*s
    return np.c_[np.radians(lon-l0)*a/np.sqrt(w)*np.cos(np.radians(p0)), np.radians(lat-p0)*a*(1-e2)/w**1.5]


def scale(x, g):
    """Metres per reconstruction unit: least-squares similarity g = S R x + t, GPS (east, north, 0) as the noisy side."""
    X = x-x.mean(0); G = np.c_[g-g.mean(0), np.zeros(len(g))]; return float(np.linalg.svd(G.T@X, compute_uv=False)[:2].sum()/(X*X).sum())


def halves(x, g, i, n):
    """ln S(first half) - ln S(second half) and ln S(even) - ln S(odd); i = place in the section of each reconstructed photo, n = section length."""
    a, b = i < n/2, i % 2 == 0; f = lambda m: np.log(scale(x[m], g[m])); return float(f(a)-f(~a)), float(f(b)-f(~b))


def ray(uv, w, h):
    a, b = (uv[..., 0]/w-.5)*2*np.pi, (uv[..., 1]/h-.5)*np.pi; return np.stack([np.cos(b)*np.sin(a), np.sin(b), np.cos(b)*np.cos(a)], -1)


def pano_px(r, w, h):
    return np.stack([(np.arctan2(r[..., 0], r[..., 2])/2/np.pi+.5)*w, (np.arcsin(np.clip(r[..., 1]/np.linalg.norm(r, axis=-1), -1, 1))/np.pi+.5)*h], -1)


def view_axes(up, yaw):
    """View from world: level (y = down) and turned by yaw about the vertical."""
    y = -up/np.linalg.norm(up); a = np.eye(3)[np.abs(y).argmin()]; e = np.cross(y, a); e /= np.linalg.norm(e); n = np.cross(e, y); z = np.cos(yaw)*n+np.sin(yaw)*e; return np.stack([np.cross(y, z), y, z])


def cut(pano, V, f):
    """Pinhole view from a panorama; V = view from camera. Drawn at twice the size, then averaged down."""
    h, w = pano.shape[:2]; k = 2; X, Y = np.meshgrid((np.arange(VW*k)+.5)/k-VW/2, (np.arange(VH*k)+.5)/k-VH/2); q = pano_px(np.stack([X/f, Y/f, np.ones_like(X)], -1)@V, w, h).astype(np.float32)-.5
    P = np.concatenate([pano[:, -2:], pano, pano[:, :2]], 1); return cv2.resize(cv2.remap(P, q[..., 0]+2, q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (VW, VH), interpolation=cv2.INTER_AREA)


def section(p, track):
    """Start and length: the start by hash among all that have a qualifying section, then the shortest length."""
    n = len(p)
    if n < LMIN:
        return None
    q = p-p.mean(0); c, d = np.r_[np.zeros((1, 2)), np.cumsum(q, 0)], np.r_[0, np.cumsum((q*q).sum(1))]; L = np.zeros(n-LMIN+1, int)
    for k in range(LMIN, min(LMAX, n)+1):
        a = np.arange(n-k+1); v = (d[a+k]-d[a])/k-(((c[a+k]-c[a])/k)**2).sum(1); L[a] = np.where((L[a] == 0) & (v >= RMS**2), k, L[a])
    s = np.where(L)[0]; return None if not len(s) else (int(s[hint(f'x2:k11:start:{track}') % len(s)]), int(L[s[hint(f'x2:k11:start:{track}') % len(s)]]))


# ---------- dump and lists ----------
class Web(io.RawIOBase):
    """Read-only file over HTTP ranges, one connection. A request is booked before it is sent and corrected to the bytes that came, so a crash hides nothing. Any refusal ends the run."""
    def __init__(s, n, book):
        import requests
        s.s = requests.Session(); s.s.headers.update({**UA, 'Accept-Encoding': 'identity'}); s.n, s.p, s.book, s.file = n, 0, book, open(DUMP, 'rb') if os.path.exists(DUMP) else None      # a local file is the self test's made-up dump

    def seekable(s): return True

    def readable(s): return True

    def seek(s, o, w=0): s.p = o if w == 0 else s.p+o if w == 1 else s.n+o; return s.p

    def tell(s): return s.p

    def read(s, n=-1):
        import requests
        n = s.n-s.p if n < 0 else min(n, s.n-s.p)
        if n <= 0:
            return b''
        if s.file:
            s.book(n); s.file.seek(s.p); s.p += n; return s.file.read(n)
        for k in range(3):
            s.book(n); c, b = 0, []
            try:
                with s.s.get(DUMP, headers={'Range': f'bytes={s.p}-{s.p+n-1}'}, timeout=60, stream=True) as r:
                    if r.status_code != 206:
                        raise SystemExit(f'the dump server answers {r.status_code}: stop')      # before any of the body is read
                    for x in r.iter_content(1 << 16):
                        c += len(x); b.append(x)
            except requests.RequestException as e:
                print('retry', type(e).__name__, flush=True)
            finally:
                s.book(c-n)
            if c == n:
                s.p += n; return b''.join(b)
            time.sleep(10*(k+1))
        raise SystemExit('three broken reads in a row: stop')


def dump(work):
    import pandas as pd
    import pyarrow.parquet as pq
    import requests
    led = f'{work}/bytes.json'; B = json.load(open(led)) if os.path.exists(led) else dict(total=0, steps=[]); h = {'Content-Length': os.path.getsize(DUMP), 'ETag': 'local', 'Last-Modified': ''} if os.path.exists(DUMP) else requests.head(DUMP, headers=UA, timeout=60).headers; n = int(h['Content-Length'])
    assert B.setdefault('etag', h['ETag']) == h['ETag'], 'the dump changed'; B['modified'] = h['Last-Modified']

    def book(k):
        if B['total']+k > CAP:
            raise SystemExit(f"byte limit: {B['total']}+{k}")
        B['total'] += k; json.dump(B, open(led+'.part', 'w')); os.replace(led+'.part', led)
    pf = pq.ParquetFile(Web(n, book)); m = pf.metadata; ix = {m.row_group(0).column(j).path_in_schema: j for j in range(m.num_columns)}; size = lambda G, C: sum(m.row_group(g).column(ix[c]).total_compressed_size for g in G for c in C); print('bytes so far', B['total'], flush=True)

    def read(name, G, C, fn, raw=True):
        """One block at a time: read, save, read back and compare, only then the next. raw: the block as it came is saved and fn works on the saved copy, so an error in fn costs no traffic."""
        q = f"{work}/{name.replace(' ', '')}"; os.makedirs(q, exist_ok=True); todo = [g for g in G if not os.path.exists(f'{q}/{g}.pkl')]; need = size(todo, C); start = B['total']; t0 = time.time(); slow = 0; print(name, 'needs', need, 'bytes in', len(todo), 'blocks', flush=True)
        if B['total']+need > CAP:
            raise SystemExit(f"{name} does not fit: {B['total']}+{need}")
        for k, g in enumerate(todo):
            t1 = time.time(); t = pf.read_row_group(g, columns=C, use_threads=False); slow = slow+1 if time.time()-t1 > 60 else 0; x = t if raw else fn(g, t); pd.to_pickle(x, f'{q}/{g}.part'); y = pd.read_pickle(f'{q}/{g}.part')
            if not (y.equals(x) if raw else y[0].equals(x[0]) and y[1] == x[1]):
                raise SystemExit(f'block {g} was not saved correctly')
            os.replace(f'{q}/{g}.part', f'{q}/{g}.pkl')
            if slow >= 3:
                raise SystemExit('three blocks over a minute each: the server slows us down, stop')
            if k % 100 == 0:
                print(name, k, len(todo), round((B['total']-start)/1e6), 'MB', round(time.time()-t0), 's', flush=True)
        B['steps'].append([name, len(todo), B['total']-start]); book(0); print(name, 'read', B['steps'][-1], 'total', B['total'], flush=True); return [fn(g, pd.read_pickle(f'{q}/{g}.pkl')) if raw else pd.read_pickle(f'{q}/{g}.pkl') for g in G]
    I = 'pers:interior_orientation.'; st = lambda g, c: m.row_group(g).column(ix[c]).statistics
    if not os.path.exists(f'{work}/pass1.parquet'):
        G = [g for g in range(m.num_row_groups) if st(g, 'instance.name').min <= 'ign' <= st(g, 'instance.name').max and st(g, I+'field_of_view').max >= 360 and st(g, I+'sensor_array_dimensions.list.element').max >= MINW]; T = collections.Counter(); hid = lambda x: sha('x2:k11:contributor:'+x)[:16]

        def p1(g, t):
            d = pd.DataFrame({'track': t['collection'].to_pandas(), 'licence': t['license'].to_pandas(), 'acc': t['quality:horizontal_accuracy'].to_pandas(), 'server': [x['name'] if x else None for x in t['instance'].to_pylist()]}); o = t['pers:interior_orientation'].to_pylist(); d['fov'] = [x['field_of_view'] if x else 0 for x in o]
            d['w'], d['h'] = zip(*[(x['sensor_array_dimensions'][0], x['sensor_array_dimensions'][-1]) if x and x['sensor_array_dimensions'] else (0, 0) for x in o]); d['camera'] = [f"{x['camera_manufacturer']} {x['camera_model']}" if x else '' for x in o]; d['contrib'] = [x[0]['id'] if x else '' for x in t['providers'].to_pylist()]; d['rg'] = g; d['row'] = np.arange(len(d)); d = d[d.server == 'ign']
            c = d.track.value_counts().to_dict(); d = d[(d.fov == 360) & (d.w >= MINW) & (d.licence == 'etalab-2.0')].drop(columns=['server', 'fov', 'licence']); d['contrib'] = d.contrib.map({x: hid(x) for x in d.contrib.unique()}); return d, c
        R = read('pass 1', G, ['collection', 'license', 'quality:horizontal_accuracy', I+'camera_manufacturer', I+'camera_model', I+'field_of_view', I+'sensor_array_dimensions.list.element', 'providers.list.element.id', 'instance.name'], p1, False); [T.update(c) for _, c in R]
        D = pd.concat([d for d, _ in R], ignore_index=True); D['total'] = D.track.map(T); D.to_parquet(f'{work}/pass1.parquet.part'); os.replace(f'{work}/pass1.parquet.part', f'{work}/pass1.parquet'); json.dump(dict(ign_photos=sum(T.values()), ign_tracks=len(T)), open(f'{work}/pass1.json', 'w'))
    if not os.path.exists(f'{work}/photos.parquet'):
        D = pd.read_parquet(f'{work}/pass1.parquet'); c = D.groupby('track').row.size(); D = D[D.track.isin(c[c >= LMIN].index)]; W = {g: d.row.values for g, d in D.groupby('rg')}

        def p2(g, t):
            b = t['geometry'].combine_chunks(); o = np.frombuffer(b.buffers()[1], np.int32)[b.offset:b.offset+len(b)+1]; assert b.null_count == 0 and (np.diff(o) == 21).all(); q = np.frombuffer(b.buffers()[2], np.uint8)[o[0]:o[-1]].reshape(-1, 21)[W[g]]; assert (q[:, :5] == [1, 1, 0, 0, 0]).all(); q = q[:, 5:].copy().view('<f8')
            return pd.DataFrame(dict(rg=g, row=W[g], lon=q[:, 0], lat=q[:, 1], t=pd.to_datetime(t['datetime'].to_pandas()).values[W[g]].astype('datetime64[us]').astype(np.int64)/1e6))
        P = pd.concat(read('pass 2', sorted(W), ['geometry', 'datetime'], p2)); D = D.merge(P, on=['rg', 'row'], validate='1:1'); assert len(D) == len(P); D.to_parquet(f'{work}/photos.parquet.part'); os.replace(f'{work}/photos.parquet.part', f'{work}/photos.parquet')
    if os.path.exists(f'{work}/need.json') and not os.path.exists(f'{work}/sizes.json'):
        W = collections.defaultdict(list); [W[g].append(r) for g, r in json.load(open(f'{work}/need.json'))]
        R = read('pass 3', sorted(W), ['original_file:size'], lambda g, t: {f'{g}:{r}': b for r, b in zip(W[g], t['original_file:size'].take(W[g]).to_pylist())}); json.dump({k: v for q in R for k, v in q.items()}, open(f'{work}/sizes.json', 'w'))


def lists(work, out):
    """First call writes the ranked tracks and which dump rows are needed; `dump` then reads their file sizes; the second call applies the 25 GB rule and writes the lists."""
    import pandas as pd
    D = pd.read_parquet(f'{work}/photos.parquet').sort_values(['track', 't', 'rg', 'row'], kind='stable'); J = json.load(open(f'{work}/pass1.json')); Q = []; C = collections.Counter(tracks_60_photos=int(D.track.nunique())); Z = collections.defaultdict(lambda: np.zeros(2, int))
    for k, d in D.groupby('track', sort=False):
        if d.total.iloc[0] != len(d) or d.contrib.nunique() != 1:
            C['mixed_tracks_left_out'] += 1; continue
        if (abs(d.w-2*d.h) > .01*d.w).any():
            C['not_a_full_sphere_2_to_1'] += 1; continue
        p = enu(d.lat.values, d.lon.values); dt = np.diff(d.t.values); m = dt > 0; f = np.r_[True, m]
        if not np.isfinite(p).all() or not m.any():
            C['no_position_or_time'] += 1; continue
        v = float(np.median(np.linalg.norm(np.diff(p[f], axis=0), axis=1)/dt[m])); kind = lambda v: next((n for n, (a, b, _) in GROUPS.items() if a <= v < b), 'faster'); g = kind(v); s = section(p, k); C[f'{g}_60_photos'] += 1; Z[g] += [len(dt), int((~m).sum())]      # photos with one time stamp count as the first of them
        g0 = kind(float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)[m]/dt[m]))); C['group_differs_if_ties_are_only_dropped'] += g0 != g
        if s:
            e = d.iloc[s[0]:s[0]+s[1]]; Q.append(dict(track=k, contrib=d.contrib.iloc[0], camera=cam(d.camera.mode().iloc[0]), w=int(e.w.min()), speed=v, group=g, photos=len(d), start=s[0], n=s[1], no_gap=float(1-m.mean()), acc=float(e.acc.median()), rows=[[int(a), int(b)] for a, b in zip(e.rg, e.row)], t=e.t.tolist(), lat=e.lat.tolist(), lon=e.lon.tolist()))
    Q.sort(key=lambda r: sha(f"x2:k11:{r['track']}")); L = {}; J.update(C); J['share_of_pairs_without_time_gap'] = {g: round(float(z[1]/z[0]), 4) for g, z in Z.items()}; named = lambda q: len({r['camera'] for r in q}-{''})
    for g in [*GROUPS, 'faster']:
        q = [r for r in Q if r['group'] == g]; J[g] = dict(qualify=len(q), contributors=len({r['contrib'] for r in q}), cameras=named(q))
    for g in GROUPS:
        n = collections.Counter(); L[g] = []
        for r in Q:
            if r['group'] == g and n[r['contrib']] < PER and len(L[g]) < NLIST:
                n[r['contrib']] += 1; L[g].append(r)
    used = {r['contrib'] for g in GROUPS for r in L[g]}; seen = set(); dry = {g: [] for g in GROUPS}; O = collections.Counter()
    for r in Q:
        if r['group'] in GROUPS and r['contrib'] not in used:
            O[r['group']] += 1
            if r['contrib'] not in seen:
                seen.add(r['contrib']); dry[r['group']].append(r)
    L['dry'] = (dry['foot'][:3]+dry['bike'])[:5]; L['dry'] += dry['foot'][3:3+5-len(L['dry'])]; J['outside_both_lists'] = dict(tracks=dict(O), contributors=len(seen))
    if not os.path.exists(f'{work}/sizes.json'):
        json.dump(sorted({tuple(x) for q in L.values() for r in q for x in r['rows']}), open(f'{work}/need.json', 'w')); print(json.dumps(J, indent=1), {k: len(v) for k, v in L.items()}, 'now run dump again for the sizes'); return
    S = json.load(open(f'{work}/sizes.json')); os.makedirs(out, exist_ok=True)
    for q in L.values():
        usual = np.median([S[f'{a}:{b}'] for r in q for a, b in r['rows'] if S[f'{a}:{b}']] or [0])
        for r in q:
            z = [S[f'{a}:{b}'] for a, b in r.pop('rows')]; r['bytes'] = int(sum(b or usual for b in z)); r['no_size'] = sum(not b for b in z)      # a missing size counts as the list's median
    for g, (_, _, nc) in GROUPS.items():
        q = L[g]; full = len(q); need = sum(r['bytes'] for r in q)
        while len(q) > NMIN and sum(r['bytes'] for r in q) > GB:
            q.pop()
        c, k = len({r['contrib'] for r in q}), named(q); b = sum(r['bytes'] for r in q)
        J[g].update(list_before_size_rule=full, gb_before=round(need/1e9, 1), list=len(q), list_contributors=c, list_cameras=k, gb=round(b/1e9, 1), photos=sum(r['n'] for r in q), run=bool(len(q) >= NMIN and c >= NCON and k >= nc and b <= GB), cameras_on_list=dict(collections.Counter(r['camera'] for r in q).most_common()))
    for k, q in L.items():
        open(f'{out}/list_{k}.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in q)
    json.dump(J, open(f'{out}/counts.json', 'w'), indent=1); print(json.dumps(J, indent=1), 'dry', [(r['group'], r['camera'], r['n'], round(r['bytes']/1e6)) for r in L['dry']])


# ---------- one track ----------
def get(s, url):
    """The answer, or None for something that is really gone. Anything else (outage, refusal) ends the run, so that no track is marked down for it."""
    import requests
    for k in range(4):
        try:
            a = s.get(url, timeout=120)
            if a.status_code in (401, 429) or a.status_code == 403 and url.startswith(IGN):
                raise SystemExit(f'server refuses: {a.status_code}')
            if a.status_code in (200, 403, 404, 410):               # the picture storage answers 403, not 404, for a file that is gone
                return a if a.status_code == 200 else None
            print('retry', a.status_code, flush=True)
        except requests.RequestException as e:
            print('retry', type(e).__name__, flush=True)
        time.sleep(5*(k+1))
    raise SystemExit('no answer after 4 tries: stop, start again later')


def fetch(r, d):
    """Photos of one section, one request at a time: the chosen track's own photo list from IGN, matched to the dump by place and time, then the full pictures from IGN's storage."""
    import requests
    from datetime import datetime
    s = requests.Session(); s.headers.update(UA); url = f"{IGN}/api/collections/{r['track']}/items?limit=500"; I = []; N = dict(bytes=0, gone=0, unmatched=0)
    while url:
        a = get(s, url)
        if a is None:
            return dict(N, gone=r['n'], note='track gone')
        j = a.json(); I += [(*f['geometry']['coordinates'][:2], datetime.fromisoformat(f['properties']['datetime']).timestamp(), f['assets']['hd']['href']) for f in j['features']]; url = next((l['href'] for l in j.get('links', []) if l['rel'] == 'next'), None) if j['features'] else None
    if not I:
        return dict(N, gone=r['n'], note='empty track')
    X = np.array([i[:3] for i in I], float); M = []
    for q in np.c_[r['lon'], r['lat'], r['t']]:
        e = abs(X-q); k = int((e[:, 0]*1e5+e[:, 1]*1e5+e[:, 2]).argmin()); M.append(k if e[k, :2].max() < 2e-6 and e[k, 2] < 1 else None)
    N['unmatched'] = M.count(None)
    if N['unmatched'] == len(M):
        raise SystemExit(f"{r['track']}: IGN lists {len(I)} photos and none agrees with the dump")
    for i, k in enumerate(M):
        if k is not None:
            a = get(s, I[k][3])
            if a and a.content[:2] == b'\xff\xd8':
                open(f'{d}/{i:03d}.jpg', 'wb').write(a.content); N['bytes'] += len(a.content)
            else:
                N['gone'] += 1
            if N['gone'] > 10 and N['bytes'] == 0:
                raise SystemExit('the picture storage refuses')
    return N


def pairs(p, win):
    n = len(p); d = np.linalg.norm(p[:, None]-p[None], axis=-1); i, j = np.indices((n, n)); s = {(a, b) for a in range(n) for b in range(a+1, min(n, a+win+1))}; d = np.where((abs(i-j) > win) & (d < LOOP_M), d, np.inf)
    for a in range(n):
        s |= {(min(a, int(b)), max(a, int(b))) for b in np.argsort(d[a])[:LOOP_N] if np.isfinite(d[a, b])}
    return sorted(s)


def reconstruct(d, p, px, win, threads=THREADS):
    """COLMAP on full spheres. GPS only chooses pairs. Returns the largest model and its run time without the download."""
    import pycolmap
    pycolmap.logging.minloglevel = 2; t0 = time.time(); w = f'{d}/sfm'; shutil.rmtree(w, ignore_errors=True); os.makedirs(w+'/im'); N = sorted(x for x in os.listdir(d) if x.endswith('.jpg')); T = {}

    def small(x):
        im = cv2.imread(f'{d}/{x}')
        if im is None:                                              # a broken file is one missing photo
            os.remove(f'{d}/{x}'); return
        cv2.imwrite(f'{w}/im/{x[:-4]}.png', cv2.resize(im, (px, px//2), interpolation=cv2.INTER_AREA))
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(small, N))
    N = [x for x in N if os.path.exists(f'{d}/{x}')]
    M = np.full((px//2, px), 255, np.uint8); M[int((.5+MASK/180)*px/2):] = 0; cv2.imwrite(f'{w}/mask.png', M); db = f'{w}/db.db'; T['read'] = time.time()-t0
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = 'EQUIRECTANGULAR'; ro.camera_mask_path = f'{w}/mask.png'; eo = pycolmap.FeatureExtractionOptions(); eo.num_threads = threads; eo.max_image_size = px; mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = threads
    pycolmap.set_random_seed(0); pycolmap.extract_features(db, f'{w}/im', camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, extraction_options=eo, device=pycolmap.Device.cpu); T['features'] = time.time()-t0
    have = [int(x[:3]) for x in N]; open(f'{w}/pairs.txt', 'w').writelines(f'{a:03d}.png {b:03d}.png\n' for a, b in ((have[a], have[b]) for a, b in pairs(p[have], win))); po = pycolmap.ImportedPairingOptions(); po.match_list_path = f'{w}/pairs.txt'
    pycolmap.match_image_pairs(db, matching_options=mo, pairing_options=po, device=pycolmap.Device.cpu); T['match'] = time.time()-t0
    o = pycolmap.IncrementalPipelineOptions(); o.num_threads = threads; o.ba_refine_focal_length = o.ba_refine_principal_point = o.ba_refine_extra_params = False; o.mapper.abs_pose_refine_focal_length = o.mapper.abs_pose_refine_extra_params = False; o.use_prior_position = False; o.random_seed = 0
    o.max_runtime_seconds = max(30, int(MINUTES*60-T['match'])); rec = pycolmap.incremental_mapping(db, f'{w}/im', f'{w}/sp', options=o); m = max(rec.values(), key=lambda x: x.num_reg_images()) if rec else None
    return m, dict(seconds=round(time.time()-t0, 1), models=len(rec), registered=m.num_reg_images() if m else 0, parts={k: round(v, 1) for k, v in T.items()}, points=len(m.points3D) if m else 0, reproj=float(m.compute_mean_reprojection_error()) if m else None)


def poses(m):
    P = {}
    for i in m.images.values():
        if i.has_pose:
            T = i.cam_from_world() if callable(i.cam_from_world) else i.cam_from_world; R = T.rotation.matrix(); P[int(i.name[:3])] = (i.image_id, R, -R.T@T.translation)
    return P


def views(m, P, r, S, d, out):
    """Two photos of the middle third by hash, up to 8 level views each. A view is kept with its points: pixel and reconstructed depth."""
    n = r['n']; up = np.mean([-R[1] for _, R, _ in P.values()], 0); C = {i: c for i, _, c in P.values()}; V = []
    for i in sorted((i for i in P if n/3 <= i < 2*n/3), key=lambda i: sha(f"x2:k11:photo:{r['track']}:{i}"))[:2]:
        k, R, c = P[i]; X, A = [], []
        for q in m.images[k].points2D:
            if q.has_point3D():
                t = m.points3D[q.point3D_id]; o = sorted({e.image_id for e in t.track.elements})
                if len(o) >= SEEN:
                    b = np.array([C[j] for j in o])-t.xyz; b /= np.linalg.norm(b, axis=1, keepdims=True); X.append(t.xyz); A.append(np.degrees(np.arccos(np.clip((b@b.T).min(), -1, 1))))
        X, A = np.array(X).reshape(-1, 3), np.array(A); pano = None
        for j in range(TRIES):
            h = sha(f"x2:k11:view:{r['track']}:{i}:{j}"); fov = FOV[0]+(FOV[1]-FOV[0])*int(h[:12], 16)/16**12; yaw = 2*np.pi*int(h[12:24], 16)/16**12; f = VW/2/np.tan(np.radians(fov)/2); Q = view_axes(up, yaw); Y = (X-c)@Q.T; z = Y[:, 2]
            u = Y[:, :2]/np.where(z > 0, z, np.nan)[:, None]*f+[VW/2, VH/2]; ok = (A >= ANG) & (z*S >= NEAR) & (z*S <= FAR) & (u[:, 0] >= 0) & (u[:, 0] < VW) & (u[:, 1] >= 0) & (u[:, 1] < VH); cells = len(set(zip((u[ok, 0]//(VW/3)).astype(int), (u[ok, 1]//(VH/3)).astype(int))))
            if ok.sum() >= NPT and cells >= CELLS:
                pano = cv2.imread(f'{d}/{i:03d}.jpg'); im = cut(pano, Q@R.T, f); name = f"{r['track']}_{i:03d}"; np.savez_compressed(f'{out}/{name}.npz', rgb=im[..., ::-1], uv=u[ok].astype(np.float32), z=z[ok], f=f, V=Q@R.T, tilt=float(np.degrees(np.arccos(np.clip(-R[1]@up/np.linalg.norm(up), -1, 1))))); V.append(dict(name=name, photo=i, tries=j+1, fov=fov, points=int(ok.sum()), cells=cells)); break
    return V


def track(a):
    """Own process per track, so a crash or an overlong run costs one track. The label row holds S and D; nothing of them is printed."""
    r = json.load(open(a[0])); d, out, px, win, dry = a[1], a[2], int(a[3]), int(a[4]), a[5] == 'dry'; p = enu(np.array(r['lat']), np.array(r['lon'])); m, o = reconstruct(d, p, px, win); n = r['n']; o = dict(track=r['track'], contrib=r['contrib'], camera=r['camera'], group=r['group'], n=n, fetched=len([x for x in os.listdir(d) if x.endswith('.jpg')]), **o); o['share'] = o['registered']/n; o['placed'] = bool(o['share'] >= PLACED and o['seconds'] <= MINUTES*60)
    if o['placed']:
        P = poses(m); i = np.array(sorted(P)); x = np.array([P[k][2] for k in i]); S = scale(x, p[i]); V = views(m, P, r, S, d, out); o['views'] = V
        if not dry:
            o['S'] = S; o['D'], o['odd_even'] = halves(x, p[i], i, n); o['gps_rms'] = float(np.sqrt(max(0, ((p[i]-p[i].mean(0))**2).sum(1).mean()-S*S*((x-x.mean(0))**2).sum(1).mean())))
    json.dump(o, open(a[0]+'.done', 'w'))


def one(r, work, out, px, win, mode, crashed=()):
    d = f"{work}/photos/{r['track']}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); q = f"{work}/{r['track']}.json"; [os.remove(x) for x in (q, q+'.done') if os.path.exists(x)]; json.dump(r, open(q, 'w')); t0 = time.time(); f = fetch(r, d); t1 = time.time(); have = len(os.listdir(d)); c = None
    if have < PLACED*r['n']:
        c = 'too few photos left to place 80%'
    elif r['track'] in crashed:
        c = 'COLMAP crashed twice'
    for _ in range(0 if c else 2):
        try:
            c = subprocess.run([sys.executable, os.path.abspath(__file__), 'track', q, d, out, str(px), str(win), mode], timeout=MINUTES*60+900, stdout=subprocess.DEVNULL, stderr=open(f'{work}/track.err', 'a')).returncode
        except subprocess.TimeoutExpired:
            c = 'timeout'
        if c in (0, 'timeout'):
            break
        print(r['track'], 'track process ended with', c, flush=True)
    if isinstance(c, int) and c:
        raise SystemExit(f"{r['track']}: exit {c} twice, no row written; see track.err")
    o = json.load(open(q+'.done')) if c == 0 else dict(track=r['track'], contrib=r['contrib'], camera=r['camera'], group=r['group'], n=r['n'], fetched=have, placed=False, share=0, seconds=round(time.time()-t1), error=c)
    o.update(fetch_seconds=round(t1-t0), fetch_bytes=f['bytes'], gone=f['gone'], unmatched=f['unmatched'], note=f.get('note', '')); shutil.rmtree(d); [os.remove(x) for x in (q, q+'.done') if os.path.exists(x)]; return o


# ---------- marks ----------
def judge(T):
    """T: one dict per listed track: placed, D (None if not placed), e = errors of its valid views. Marks of the amendment; no other statistic decides."""
    U = [t for t in T if t['placed'] and t['D'] is not None and abs(t['D']) <= DMAX and len(t['e']) == 2]; D = np.array([t['D'] for t in T if t['placed'] and t['D'] is not None]); u = np.array([t['D'] for t in U]); e = np.array([t['e'] for t in U]).reshape(-1, 2)
    p1 = len(U)/len(T); sd = float(u.std(ddof=1)/2) if len(U) > 1 else np.nan; mad = float(1.48*np.median(abs(D-np.median(D)))/2) if len(D) else np.nan; ae = float(abs(e).mean()) if len(U) else np.nan; se = float(e.std(ddof=1)) if len(U) > 1 else np.nan; net = float(np.sqrt(max(0, se*se-sd*sd))) if len(U) > 1 else np.nan
    P = dict(P1=p1 >= .5, P2=sd <= .04, P3=ae >= .10 and net >= .08); K = dict(P1=p1 < .3, P2=mad > .08, P3=ae < .06); P, K = [{k: bool(v) for k, v in x.items()} for x in (P, K)]
    return dict(verdict='KILLED' if any(K.values()) else 'PASS' if all(P.values()) else 'not resolved', tracks=len(T), placed=len([t for t in T if t['placed']]), usable=len(U), P1=p1, P2_sd=sd, P2_mad=mad, P3_mean_abs=ae, P3_sd=se, P3_net=net, passed=P, killed=K, mean_e=float(e.mean()) if len(U) else None)


def verr(y, S, files):
    """Error of one view: median over its points of ln(mean log depth of the members / label depth)."""
    u = y['uv']; l = np.mean([np.log(cv2.resize(np.load(f).astype(np.float32), (VW, VH), interpolation=cv2.INTER_NEAREST))[u[:, 1].astype(int), u[:, 0].astype(int)] for f in files], 0); k = np.isfinite(l)
    if k.mean() < .5:
        raise SystemExit(f'ensemble depth missing at most points: {files[0]}')
    return float(np.median(l[k]-np.log(S*y['z'][k])))


def spread(T, n=2000):
    """95% intervals by redrawing contributors."""
    g = np.random.default_rng(0); W = collections.defaultdict(list); [W[t['contrib']].append(t) for t in T]; W = list(W.values()); R = [judge([t for i in g.integers(0, len(W), len(W)) for t in W[i]]) for _ in range(n)]
    return {k: [round(float(x), 4) for x in np.nanpercentile([r[k] for r in R], [2.5, 97.5])] for k in ('P1', 'P2_sd', 'P2_mad', 'P3_mean_abs', 'P3_net')}, dict(collections.Counter(r['verdict'] for r in R))


def frozen(out, g):
    z = json.load(open(f'{out}/frozen.json')); h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest(); assert z['script'] == h(os.path.abspath(__file__)) and z[f'list_{g}'] == h(f'{out}/list_{g}.jsonl'), 'not the frozen files'


def score(work, out, g, res):
    frozen(out, g); L = rd(f'{out}/list_{g}.jsonl'); R = {r['track']: r for r in rd(f'{work}/labels_{g}.jsonl')}; path = f'{out}/result_{g}.json'; assert not os.path.exists(path), 'one look only'; assert g == 'foot' or os.path.exists(f'{out}/result_foot.json') or not json.load(open(f'{out}/counts.json'))['foot']['run'], 'foot first'; assert len(R) == len(L), 'tracks missing'; T = []
    for q in L:
        r = R[q['track']]; e = [verr(np.load(f"{work}/views_{g}/{v['name']}.npz"), r['S'], [f"{res}/maps/{m}_U/{v['name']}.npy" for m in ENS]) for v in r.get('views', [])]
        T.append(dict(track=r['track'], contrib=r['contrib'], placed=r['placed'], D=r.get('D'), odd_even=r.get('odd_even'), e=e, gps_rms=r.get('gps_rms'), camera=r['camera'], share=r['share'], seconds=r['seconds'], error=r.get('error')))
    o = judge(T); o['ci95'], o['redrawn_verdicts'] = spread(T); w = [t['odd_even'] for t in T if t['odd_even'] is not None]; o['reported only'] = dict(odd_even_sd=float(np.std(w)) if w else None, two_views_gap_sd=float(np.std([t['e'][0]-t['e'][1] for t in T if len(t['e']) == 2])/np.sqrt(2)), photos_gone=sum(R[t['track']]['gone'] for t in T), photos_unmatched=sum(R[t['track']]['unmatched'] for t in T), two_valid_views=sum(len(t['e']) == 2 for t in T), D_over_limit=sum(t['D'] is not None and abs(t['D']) > DMAX for t in T)); o['tracks_detail'] = T
    json.dump(o, open(path, 'w'), indent=1); print(json.dumps({k: v for k, v in o.items() if k != 'tracks_detail'}, indent=1))


# ---------- self test ----------
def walk(g, n, step, street):
    """True east-north positions: straight, or blocks of 40 to 120 m with turns at the corners."""
    a = g.uniform(0, 2*np.pi); P = [np.zeros(2)]; left = g.uniform(40, 120)
    for _ in range(n-1):
        if street and left <= 0:
            a += g.choice([-1, 0, 1])*np.pi/2+g.normal(0, .1); left = g.uniform(40, 120)
        P.append(P[-1]+step*np.array([np.cos(a), np.sin(a)])); left -= step
    return np.array(P)


def fading(g, t, sd, tau):
    """Gauss-Markov noise, sd per axis."""
    k = np.exp(-np.diff(t)/tau); x = [g.normal(0, sd, 2)]
    for a in k:
        x.append(a*x[-1]+np.sqrt(1-a*a)*g.normal(0, sd, 2))
    return np.array(x)


def geodetic(p, lat0, lon0):
    """Local east-north metres to degrees through earth-centred coordinates (checks enu by another road)."""
    a, e2 = 6378137., .00669437999014; f, l = np.radians(lat0), np.radians(lon0); N = a/np.sqrt(1-e2*np.sin(f)**2); o = np.array([N*np.cos(f)*np.cos(l), N*np.cos(f)*np.sin(l), N*(1-e2)*np.sin(f)])
    E, Q = np.array([-np.sin(l), np.cos(l), 0]), np.array([-np.sin(f)*np.cos(l), -np.sin(f)*np.sin(l), np.cos(f)]); X = o+p[:, :1]*E+p[:, 1:]*Q; r = np.hypot(X[:, 0], X[:, 1]); q = np.arctan2(X[:, 2], r*(1-e2))
    for _ in range(6):
        M = a/np.sqrt(1-e2*np.sin(q)**2); q = np.arctan2(X[:, 2]+e2*M*np.sin(q), r)
    return np.degrees(q), np.degrees(np.arctan2(X[:, 1], X[:, 0]))


def rot(g):
    q, r = np.linalg.qr(g.normal(size=(3, 3))); q = q*np.sign(np.diag(r)); return q*np.sign(np.linalg.det(q))


def made(g, street, noise, n=90, step=3., v=1.3, tau=100., wobble=.02, drift=0.):
    """One made-up track: reconstruction x of unknown scale s, GPS as latitude and longitude. Returns x, latlon, true ln metres per unit."""
    P = walk(g, n, step, street); t = np.arange(n)*step/v; s = np.exp(g.uniform(-2, 2)); lat, lon = geodetic(P+fading(g, t, noise, tau), 47., 2.+g.uniform(0, 3)); k = np.exp(drift*g.normal()*(np.arange(n)/n-.5)); Q = np.r_[P[:1], P[:1]+np.cumsum(np.diff(P, axis=0)*k[1:, None], 0)]
    x = (np.c_[Q, .02*Q[:, 0]]+g.normal(0, wobble, (n, 3)))@rot(g).T/s+g.normal(size=3); return x, lat, lon, float(np.log(s))


def trial(g, noise, sd, n=60, placed=.7, broken=.05, bias=0.):
    """One made-up group for the marks: e = ensemble error + label error."""
    T = []
    for _ in range(n):
        if g.random() > placed:
            T.append(dict(placed=False, D=None, e=[])); continue
        x, lat, lon, s = made(g, g.random() < .7, noise); p = enu(lat, lon); i = np.arange(len(x)); err = np.log(scale(x, p))-s; D = halves(x, p, i, len(x))[0]
        if g.random() < broken:
            b = g.normal(0, .6); D += b; err += b/2
        c = g.normal(bias, sd); T.append(dict(placed=True, D=D, e=[c+g.normal(0, .02)-err, c+g.normal(0, .02)-err]))
    return judge(T)


def selftest(d=None):
    g = np.random.default_rng(0); ok = True
    P = walk(g, 90, 3., True); lat, lon = geodetic(P, 47., 2.); q = enu(lat, lon); print('metres from degrees: ln length ratio', np.log(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()/267), '| Web Mercator', np.log(1/np.cos(np.radians(47)))); assert abs(np.log(scale(np.c_[P, P[:, 0]*0], q))) < 1e-4
    for street in (True, False):
        E = []
        for _ in range(200):
            x, lat, lon, s = made(g, street, 3.); p = enu(lat, lon); X = np.linalg.norm(np.diff(x, axis=0), axis=1).sum(); h = halves(x, p, np.arange(90), 90); E.append([np.log(scale(x, p))-s, np.log(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()/X)-s, h[0]/2, h[1]/2])
        E = np.array(E); m = E.mean(0); a = abs(m[0]) <= .01; ok &= a; print('street  ' if street else 'straight', 'label error mean %.4f sd %.4f %s | path length instead: mean %.4f | halves gap/2 sd %.4f | odd-even/2 sd %.4f' % (m[0], E[:, 0].std(), 'ok' if a else 'FAIL', m[1], E[:, 2].std(), E[:, 3].std()))
    f = walk(g, 90, 3., False); b = np.r_[f[:14], f[:14][::-1]]; b = np.tile(b, (4, 1))[:90]; s = section(f, 'a'); assert section(b, 'a') is None and s and np.sqrt(((f[s[0]:s[0]+s[1]]-f[s[0]:s[0]+s[1]].mean(0))**2).sum(1).mean()) >= 50; print('section rule: straight walk', s, 'back and forth over 40 m: none')
    for name, k, want in (('good labels, 3 m GPS noise, ensemble spread .15', dict(noise=3., sd=.15), 'PASS'), ('nothing to learn (spread .04)', dict(noise=3., sd=.04), 'KILLED'), ('labels spoiled by 10 m noise', dict(noise=10., sd=.15), 'not PASS'), ('one constant error .15 in all', dict(noise=3., sd=.03, bias=.15), 'not PASS'), ('3 m noise, 20% placed', dict(noise=3., sd=.15, placed=.2), 'KILLED')):
        c = collections.Counter(trial(g, **k)['verdict'] for _ in range(100)); a = c[want] >= 90 if want != 'not PASS' else c['PASS'] <= 5; ok &= a; print(f'{name}: {dict(c)} want {want}', 'ok' if a else 'FAIL', flush=True)
    ok &= servers()
    if d:
        ok &= made_dump(d+'_dump'); ok &= chain(d)
    print('SELFTEST', 'ok' if ok else 'FAILED'); return 0 if ok else 1


def servers():
    """Servers that fail in made-up ways: an outage, a refusal or a wrong clock must stop the run; only photos that are gone may cost a track something; every byte is booked."""
    import tempfile
    import requests

    class A:
        def __init__(s, c, body=b'', cut=None, **j): s.status_code, s.content, s.j, s.cut = c, body, j, cut
        def json(s): return s.j
        def __enter__(s): return s
        def __exit__(s, *a): return False

        def iter_content(s, k):
            yield s.content[:s.cut]
            if s.cut:
                raise requests.ConnectionError('cut')
    r = dict(track='t', n=60, lon=[2.]*60, lat=[47.]*60, t=[1.7e9+2*i for i in range(60)]); stamp = lambda s: time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime(s)); feat = lambda off: dict(features=[dict(geometry=dict(coordinates=[2., 47.]), properties=dict(datetime=stamp(t+off)), assets=dict(hd=dict(href=f'pic/{i}'))) for i, t in enumerate(r['t'])]); jpg = A(200, b'\xff\xd8abc')

    def run(f, reply):
        with mock.patch('time.sleep'), mock.patch('requests.Session.get', side_effect=reply), tempfile.TemporaryDirectory() as q:
            try:
                return f(q)
            except SystemExit as e:
                return f'stop: {e}'
    ph = lambda pics, off=0: lambda url, **k: A(200, **feat(off)) if url.startswith(IGN) else pics(int(url.split('/')[1])); go = lambda reply: run(lambda q: fetch(r, q), reply)
    a = [go(lambda url, **k: A(503)), go(ph(lambda i: jpg, 18000)), go(ph(lambda i: A(500) if i == 30 else jpg)), go(ph(lambda i: A(403))), go(lambda url, **k: A(403)), go(lambda url, **k: A(404)), go(ph(lambda i: A(403) if i < 3 else jpg))]; ok = all(str(x).startswith('stop') for x in a[:5]) and a[5]['gone'] == 60 and (a[6]['gone'], a[6]['bytes'], a[6]['unmatched']) == (3, 57*5, 0)
    B = []; w = lambda: Web(10**6, B.append); rep = iter([A(206, b'x'*1000, 400), A(206, b'x'*1000)]); c = run(lambda q: w().read(1000), lambda url, **k: next(rep)); ok &= c == b'x'*1000 and sum(B) == 1400; B.clear(); c = [run(lambda q: w().read(1000), lambda url, **k: A(x, b'y'*1000)) for x in (200, 403, 429)]; ok &= all(str(x).startswith('stop') for x in c) and sum(B) == 0; print('servers', a, c, 'ok' if ok else 'FAIL'); return bool(ok)


def made_dump(d):
    """dump and list on a made-up dump with known counts: 210 foot tracks of 70 contributors, 90 bike tracks of 30, a car with two photos a second and whole-second time stamps, and five kinds that must be left out."""
    global DUMP
    import pyarrow as pa
    import pyarrow.parquet as pq
    g = np.random.default_rng(5); R = []; keep = DUMP; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); I = 0
    for kind, nc, nt, v, step, mb in (('foot', 70, 3, 1.3, 3., 5), ('bike', 30, 3, 5., 5., 9), ('car', 10, 2, 12., 6., 5), ('stamps', 5, 1, 8.3, 4.15, 5), ('back_and_forth', 5, 1, 1.3, 3., 5), ('server', 5, 1, 1.3, 3., 5), ('narrow', 5, 1, 1.3, 3., 5), ('mixed', 5, 1, 1.3, 3., 5), ('short', 5, 1, 1.3, 3., 5)):
        for c in range(nc):
            for k in range(nt):
                n = 40 if kind == 'short' else 100; p = walk(g, n, step, False); p = np.tile(np.r_[p[:10], p[:10][::-1]], (5, 1)) if kind == 'back_and_forth' else p; lat, lon = geodetic(p, 47., 2.+g.uniform(0, 3)); t = 1.7e9+g.uniform(0, 1e6)+np.arange(n)*step/v; t = np.floor(t) if kind == 'stamps' else t; I += 1
                R += [(b'\x01\x01\x00\x00\x00'+np.array([lon[i], lat[i]], '<f8').tobytes(), f'track-{kind}-{c}-{k}', int(t[i]*1e6), 'etalab-2.0', mb*10**6, 4., dict(camera_manufacturer='M', camera_model=f'cam{c % 6}', field_of_view=180 if kind == 'mixed' and i % 4 == 0 else 360, sensor_array_dimensions=[4096, 2048] if kind == 'narrow' else [5760, 2880]), [dict(id=f'{kind}-{c}', name='x')], dict(name='osm-fr' if kind == 'server' else 'ign')) for i in range(n)]
    T = {}; w = np.array([T.setdefault(r[1], len(T)) for r in R]); o = np.empty(len(R), int); o[np.argsort(w[g.permutation(len(R))], kind='stable')] = np.arange(len(R)); R = [R[i] for i in o]; N = ['geometry', 'collection', 'datetime', 'license', 'original_file:size', 'quality:horizontal_accuracy', 'pers:interior_orientation', 'providers', 'instance']; ty = [pa.binary(), pa.string(), pa.timestamp('us'), pa.string(), pa.int32(), pa.float32(), pa.struct([('camera_manufacturer', pa.string()), ('camera_model', pa.string()), ('field_of_view', pa.int16()), ('sensor_array_dimensions', pa.list_(pa.int32()))]), pa.list_(pa.struct([('id', pa.string()), ('name', pa.string())])), pa.struct([('name', pa.string())])]
    pq.write_table(pa.table([pa.array(c, t) for c, t in zip(zip(*R), ty)], names=N), f'{d}/dump.parquet', row_group_size=7000)
    try:
        DUMP = f'{d}/dump.parquet'; [f() for f in (lambda: dump(d), lambda: lists(d, d+'/out'), lambda: dump(d), lambda: lists(d, d+'/out'))]
    finally:
        DUMP = keep
    J = json.load(open(f'{d}/out/counts.json')); L = {k: rd(f'{d}/out/list_{k}.jsonl') for k in ('foot', 'bike', 'dry')}; own = lambda k: collections.Counter(r['contrib'] for r in L[k]); order = [sha(f"x2:k11:{r['track']}") for r in L['foot']]
    a = [J['foot']['qualify'] == 210, J['foot']['contributors'] == 70, J['bike']['qualify'] == 90, J['faster']['qualify'] == 25, J['group_differs_if_ties_are_only_dropped'] == 5, .1 < J['share_of_pairs_without_time_gap']['faster'] < .12, json.load(open(f'{d}/bytes.json'))['total'] < 1.3*os.path.getsize(f'{d}/dump.parquet'), len(L['foot']) == 60, len(L['bike']) == int(25e9//(9e6*L['bike'][0]['n'])), max(own('foot').values()) <= 2, max(own('bike').values()) <= 2, order == sorted(order), not set(own('dry')) & (set(own('foot')) | set(own('bike'))), len(L['dry']) == 5, all('-foot-' in r['track'] for r in L['foot']), J['mixed_tracks_left_out'] == 5, all(abs(r['speed']-1.3) < .02 for r in L['foot'])]; ok = all(a); print('made-up dump', a, 'ok' if ok else 'FAIL'); return ok


def trace(o, r, B):
    """Distance along unit rays r from o to the street: ground z = 0 and boxes B (x0, y0, x1, y1, height), and a painted grey level."""
    t = np.where(r[:, 2] < -1e-6, -o[2]/np.minimum(r[:, 2], -1e-6), np.inf); face = np.zeros(len(r), int); inv = 1/np.where(abs(r) < 1e-9, 1e-9, r)
    for k, (x0, y0, x1, y1, h) in enumerate(B):
        lo, hi = (np.array([x0, y0, 0])-o)*inv, (np.array([x1, y1, h])-o)*inv; a, b = np.minimum(lo, hi), np.maximum(lo, hi); n, x = a.max(1), b.min(1); m = (n < x) & (n > 0) & (n < t); t = np.where(m, n, t); face = np.where(m, 1+k*3+a.argmax(1), face)
    q = o+r*np.where(np.isfinite(t), t, 0)[:, None]; ax = np.where(face > 0, (face-1) % 3, 2); uv = np.stack([np.where(ax == 0, q[:, 1], q[:, 0]), np.where(ax == 2, q[:, 1], q[:, 2])], 1); c = np.zeros(len(r))
    for s, w in ((.12, .3), (.35, .3), (1.1, .4)):
        i = np.floor(uv/s+1000).astype(np.int64); c += w*(((i[:, 0]*73856093) ^ (i[:, 1]*19349663) ^ (face*83492791+int(s*100)*2654435761)) % 1009/1009)
    return t, np.where(np.isfinite(t), 30+200*c, 235).astype(np.uint8)


def render(a):
    path, o, R, B, w = a; v, u = np.mgrid[:w//2, :w]; r = ray(np.stack([u+.5, v+.5], -1).reshape(-1, 2), w, w//2); im = trace(o, r@R, B)[1].reshape(w//2, w)
    c = r.reshape(w//2, w, 3)[..., 1]; cv2.circle(im, (w//2, int(.93*w//2)), w//14, 90, -1); im[c > np.sin(np.radians(75))] = 60; cv2.imwrite(path, cv2.GaussianBlur(im, (0, 0), .6), [cv2.IMWRITE_JPEG_QUALITY, 95])      # the carrier: fixed in the picture, below 40 degrees


def chain(d, n=60, w=2880):
    """Whole chain on a rendered street with known metres: the fetch is replaced by rendering. S x depth is compared with the ray-traced distance, and the cut view with one traced directly."""
    from concurrent.futures import ProcessPoolExecutor
    g = np.random.default_rng(3); B = [(x, y, x+g.uniform(22, 30), y+g.uniform(24, 34), g.uniform(5, 16)) for x in np.arange(-160, 120, 40.) for y in np.arange(-120, 60, 46.)]; P = np.array([[-5-3.*(36-i), -80.] for i in range(37)]+[[-5., -80+3.*(i+1)] for i in range(n-37)]); A = []
    for i in range(n):
        h = P[min(i+1, n-1)]-P[max(i-1, 0)]; a = np.arctan2(h[1], h[0])+g.normal(0, .05); A.append(cv2.Rodrigues(g.normal(0, np.radians(3), 3))[0]@view_axes(np.array([0, 0, 1.]), a))
    O = np.c_[P, 2.2+g.normal(0, .05, n)]; r = dict(track='made-up-street', contrib='-', camera='-', group='foot', n=n); r['lat'], r['lon'] = [q.tolist() for q in geodetic(P, 47., 2.)]; q = f'{d}/ph'; shutil.rmtree(d, ignore_errors=True); os.makedirs(q); os.makedirs(f'{d}/v'); json.dump(r, open(f'{d}/r.json', 'w'))
    with ProcessPoolExecutor(12) as ex:
        list(ex.map(render, [(f'{q}/{i:03d}.jpg', O[i], A[i], B, w) for i in range(n)]))
    track([f'{d}/r.json', q, f'{d}/v', str(PX), str(WIN), 'full']); o = json.load(open(f'{d}/r.json.done')); print('chain', {k: o.get(k) for k in ('share', 'seconds', 'parts', 'points', 'reproj', 'D')}, [(v['photo'], v['tries'], v['points'], v['cells']) for v in o.get('views', [])]); E = []
    for v in o.get('views', []):
        y = np.load(f"{d}/v/{v['name']}.npz"); i = v['photo']; f = float(y['f']); Q = y['V']@A[i]; X, Y = np.meshgrid(np.arange(VW)+.5-VW/2, np.arange(VH)+.5-VH/2); k = np.stack([X/f, Y/f, np.ones_like(X)], -1).reshape(-1, 3); kl = np.linalg.norm(k, axis=1); T0, T = [q.reshape(VH, VW) for q in trace(O[i], k/kl[:, None]@Q, B)]; b = lambda x: cv2.GaussianBlur(x, (0, 0), 3).ravel(); c = np.corrcoef(b(y['rgb'][..., 1]), b(T))[0, 1]
        u = np.c_[(y['uv']-[VW/2, VH/2])/f, np.ones(len(y['uv']))]; l = np.linalg.norm(u, axis=1); e = np.log(o['S']*y['z']/(1e-9+trace(O[i], u/l[:, None]@Q, B)[0]/l)); tilt = float(np.degrees(np.arccos(np.clip(-Q[1, 2], -1, 1)))); F = []
        for m, z in zip(ENS, (.05, .15, .1, .1)):                       # four made-up members whose mean is off by .1, one of them at half the size
            os.makedirs(f'{d}/maps/{m}_U', exist_ok=True); F.append(f"{d}/maps/{m}_U/{v['name']}.npy"); D = (T0/kl.reshape(VH, VW)*np.exp(z)).astype(np.float32); np.save(F[-1], (D[::2, ::2] if z == .15 else D).astype(np.float16))
        ev = verr(y, o['S'], F); E.append((abs(np.median(e)) < .01 and c > .9 and tilt < 2 and abs(ev-.1) < .01)); cv2.imwrite(f"{d}/{v['name']}.jpg", np.c_[y['rgb'][..., 1], T])
        print('view of photo %d: against a directly traced picture r = %.3f | ln(S x depth / true depth) median %.4f, middle 80%% %.3f to %.3f | view off level %.2f deg, photo tilted %.1f deg | made-up members .1 too deep: e = %.4f' % (i, c, np.median(e), *np.percentile(e, [10, 90]), tilt, y['tilt'], ev))
    ok = o['placed'] and len(E) == 2 and all(E) and abs(o['D']) < .01; print('chain', 'ok' if ok else 'FAIL'); return bool(ok)


def main(argc, *argv):
    c, a = argv[1], argv[2:]
    if c == 'selftest':
        return selftest(*a[:1])
    if c == 'track':
        track(a); return 0
    if c == 'dump':
        dump(a[0])
    if c == 'list':
        lists(*a[:2])
    if c == 'dry':
        L = rd(f'{a[1]}/list_dry.jsonl')[:int(a[4]) if len(a) > 4 else 5]; v = f'{a[0]}/views_dry_{a[2]}_{a[3]}'; os.makedirs(v, exist_ok=True)
        for r in L:
            o = one(r, a[0], v, int(a[2]), int(a[3]), 'dry'); open(f'{v}/rows.jsonl', 'a').write(json.dumps(o)+'\n'); print(json.dumps({k: o.get(k) for k in ('group', 'camera', 'n', 'fetched', 'registered', 'share', 'models', 'placed', 'seconds', 'parts', 'fetch_seconds', 'fetch_bytes', 'gone', 'unmatched', 'note', 'error')}), flush=True)
    if c == 'look':
        v, S = f'{a[0]}/views_dry_{PX}_{WIN}', []; assert os.path.exists(f'{a[1]}/frozen.json'), 'only after the freeze'
        for r in rd(f'{v}/rows.jsonl'):
            print(r['group'], r['camera'], r['n'], 'placed', r['placed'], 'views', [(x['photo'], x['tries'], round(x['fov']), x['points'], x['cells']) for x in r.get('views', [])])
            for x in r.get('views', []):
                y = np.load(f"{v}/{x['name']}.npz"); im = y['rgb'][..., ::-1].copy(); [cv2.circle(im, (int(q[0]), int(q[1])), 3, (0, 0, 255), 1) for q in y['uv']]; S.append(cv2.resize(im, (440, 330), interpolation=cv2.INTER_AREA))
        S += [np.zeros((330, 440, 3), np.uint8)]*(-len(S) % 4); cv2.imwrite(f'{a[1]}/dry_views.jpg', np.concatenate([np.concatenate(S[i:i+4], 1) for i in range(0, len(S), 4)]))
    if c == 'freeze':
        w, o = a[:2]; have = {r['track'] for r in rd(f'{w}/views_dry_{PX}_{WIN}/rows.jsonl')}; want = {r['track'] for r in rd(f'{o}/list_dry.jsonl')}; assert want and want <= have, 'no complete dry run at these settings'
        z = {k: hashlib.sha256(open(p, 'rb').read()).hexdigest() for k, p in dict(script=os.path.abspath(__file__), **{f'list_{g}': f'{o}/list_{g}.jsonl' for g in GROUPS}).items()}; z.update(PX=PX, WIN=WIN, when=time.strftime('%Y-%m-%dT%H:%M:%S%z')); assert not os.path.exists(f'{o}/frozen.json'); json.dump(z, open(f'{o}/frozen.json', 'w'), indent=1); print(z)
    if c == 'run':
        work, out, g = a[:3]; frozen(out, g); crashed = a[3].split(',') if len(a) > 3 else []; J = json.load(open(f'{out}/counts.json'))
        assert J[g]['run'], 'list too short: this group is not run'; assert g == 'foot' or os.path.exists(f'{out}/result_foot.json') or not J['foot']['run'], 'foot first, and its result on file'; path = f'{work}/labels_{g}.jsonl'; done = {r['track'] for r in rd(path)}; total = sum(r['fetch_bytes'] for r in rd(path)); os.makedirs(f'{work}/views_{g}', exist_ok=True)
        for r in rd(f'{out}/list_{g}.jsonl'):
            if r['track'] not in done:
                if total > GB:
                    raise SystemExit(f'{total} photo bytes: over the limit of the group')
                o = one(r, work, f'{work}/views_{g}', PX, WIN, 'full', crashed); total += o['fetch_bytes']; open(path, 'a').write(json.dumps(o)+'\n'); print(len(done), o['fetched'], o['n'], o['placed'], o['seconds'], o['gone'], o['unmatched'], o['note'], o.get('error', ''), flush=True); done.add(r['track'])
    if c == 'pack':
        work, out, g = a[:3]; p = f'{out}/panel_{g}'; os.makedirs(p, exist_ok=True); I = []
        for r in rd(f'{work}/labels_{g}.jsonl'):
            for v in r.get('views', []):
                y = np.load(f"{work}/views_{g}/{v['name']}.npz"); f = float(y['f']); np.savez_compressed(f"{p}/{v['name']}.npz", rgb=y['rgb'], depth=np.zeros((VH, VW), np.float32), K=np.array([[f, 0, VW/2], [0, f, VH/2], [0, 0, 1]], np.float32)); I.append(dict(id=v['name'], family=f'Panoramax_{g}', scene=r['track'], npz=v['name']+'.npz'))
        open(f'{p}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); print(len(I), 'views')
    if c == 'score':
        score(*a[:4])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
