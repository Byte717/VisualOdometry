"""K13 (X2.4): do things with a legal size give true scale? Rules: experiments/X2/K13/AMENDMENT_1.md, then AMENDMENT_2.md (aim, shape check, part B without part A); open choices: NOTES.md there. All logs natural.
usage: python x2_sign.py selftest [part]                     made-up data with known answers, parts A, B, odds
Part A, supply on Wikimedia Commons (one request at a time, 5 s apart; titles, users and plate text are never stored)
       python x2_sign.py pilotA <work> <out>                 file pages of a category that is NOT scored
       python x2_sign.py list <work> <word>                  the ten lists and their samples. <word> must be the lead's decision on the robots file, see API_WORD
       python x2_sign.py meta <work> <word>                  metadata of the 3,000 files, blind
       python x2_sign.py look <work> <word>                  the photos to look at, as sheets, and an empty look.csv
       python x2_sign.py scoreA <work> <out>                 ONE look
Part B, stop signs in Argoverse 2, training-role drives only
       python x2_sign.py drives <out>                        roles from train_c1.load, on the node that holds the target dirs
       python x2_sign.py signs <work> <out>                  candidates from position, facing and point count. The columns with the box size are never decoded
       python x2_sign.py fronts <work> <out>                 fronts the 5 m rule removed, seen from another drive than the kept sign: picture check only
       python x2_sign.py fetch|masks <work> <out> spare|fronts [n]   pilot: photos and sweeps; SAM and octagon. No size is kept or printed
       python x2_sign.py maps <work> <out> spare [n]         pilot: timing of MoGe-2 only. No value is kept or printed
       python x2_sign.py fetch|masks|count|maps|scoreB <work> <out> main partA-not-run-D60   the scored signs, in this order; count comes before any depth map; scoreB is the ONE look"""
import collections
import csv
import functools
import glob
import hashlib
import html
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

cv2.setNumThreads(1)
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
rd = lambda p: [json.loads(x) for x in open(p)]


def wr(p, R):
    with open(p+'.part', 'w') as f:
        f.writelines(json.dumps(r)+'\n' for r in R)
    os.replace(p+'.part', p)


# ================ part A
CATS = ['Stop signs in the United States', 'License plates of the United States', 'Computer keyboards', 'Basketballs', 'Association football balls', 'Tennis balls', 'Baseballs', 'Volleyballs', 'Shipping containers', 'Table tennis tables']
PILOT = ['Golf balls', 'Fire hydrants in the United States']                                       # not scored
SITE, AGENT, GAP, NLIST, NSAMPLE, NLOOK = 'https://commons.wikimedia.org', 'metadata-survey/1.0 (low-rate research script)', 5., 10000, 300, 15
API_WORD = 'lead-approves-api'                                                                      # the robots file disallows /w/, where the API lives; the site's robot policy gives rules for its use
TABLE, TABLE_SHA = 'https://raw.githubusercontent.com/openMVG/openMVG/develop/src/openMVG/exif/sensor_width_database/sensor_width_camera_database.txt', '716218d3ee6e59bc6b0211e3e527b0199a31c8a28820ec6b9fd58a03114e16dc'
NOT_A_MODEL = {'', 'unknown', 'none', 'na', 'null', 'default', 'camera', 'digitalcamera', 'digitalstillcamera'}
last = [0.]


@functools.lru_cache
def robots(host):
    r = urllib.robotparser.RobotFileParser(); r.parse(urllib.request.urlopen(urllib.request.Request(host+'/robots.txt', headers={'User-Agent': AGENT}), timeout=40).read().decode('utf-8-sig').splitlines()); return r


def get(u, word=None):
    """One polite request. Stops at a refusal; a path the robots file disallows needs the lead's word."""
    if not robots('https://'+u.split('/')[2]).can_fetch(AGENT, u) and word != API_WORD:
        raise SystemExit(f'robots file disallows {u.split("?")[0]}: not requested. The lead must decide (NOTES.md)')
    for k in range(4):
        time.sleep(max(0, last[0]+GAP-time.time()))
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': AGENT, 'Accept-Encoding': 'gzip'}), timeout=90); d = r.read(); last[0] = time.time(); size[0] += len(d); return __import__('gzip').decompress(d) if r.headers.get('Content-Encoding') == 'gzip' else d
        except urllib.error.HTTPError as e:
            last[0] = time.time()
            if e.code in (401, 403) or k == 3:
                raise SystemExit(f'the site refuses ({e.code}): stopped')
            w = e.headers.get('Retry-After') or ''; time.sleep(max(60, float(w)) if w.isdigit() else 60)


size = [0]


def api(p, word):
    d = json.loads(get(SITE+'/w/api.php?'+urllib.parse.urlencode(dict(p, format='json', formatversion=2, maxlag=5)), word)); assert 'error' not in d, d['error']; return d


def listing(cat, ask):
    """First NLIST files of the deep category, oldest page first. Keeps page number and hash, never the title."""
    o = []
    while len(o) < NLIST:
        d = ask(dict(action='query', list='search', srsearch=f'deepcat:"{cat}" filetype:bitmap', srnamespace=6, srsort='create_timestamp_asc', srlimit=500, sroffset=len(o), srinfo='', srprop='')); w = json.dumps(d.get('warnings', ''))
        assert 'deep' not in w.lower() and 'category' not in w.lower(), w; q = d['query']['search']; o += [dict(cat=cat, page=r['pageid'], sha=sha('x2:'+r['title'])) for r in q]
        if 'continue' not in d or not q:
            break
    return o[:NLIST]


def num(v):
    m = re.match(r'\s*([\d.,]+)\s*(?:/\s*([\d.]+))?', str(v or '')); a, b = (float(m[1].replace(',', '') or 0), float(m[2] or 1)) if m and re.search(r'\d', m[1]) else (0, 1); return a/b if b else 0.


norm = lambda s: re.sub('[^a-z0-9]', '', s.lower())


def camera(make, model):
    """Make word and model without the make: 'NIKON CORPORATION', 'NIKON D90' -> nikon, d90."""
    m = str(model or '').strip(); k = norm((str(make or '').split() or m.split() or [''])[0]); k = {'eastman': 'kodak', 'konica': 'konicaminolta', 'hewlettpackard': 'hp'}.get(k, k); n = norm(m); return k, n[len(k):] if k and n.startswith(k) and len(n) > len(k) else n


def table(path):
    s = open(path, 'rb').read(); assert hashlib.sha256(s).hexdigest() == TABLE_SHA; o = collections.defaultdict(dict)
    for x in s.decode('utf8', 'replace').splitlines():
        m, _, w = x.rpartition(';')
        if m and num(w) > 0:
            o[camera(m.split()[0], m)[0]][camera(m.split()[0], m)[1]] = num(w)
    return o


def sensor(tab, k, n):
    """Width in mm: same name, else entries of that make that end with it ('cybershotdscw55' for 'dscw55'), if they agree within 2%."""
    t = tab.get(k, {}); w = [t[n]] if n in t else [v for q, v in t.items() if len(n) > 2 and q.endswith(n)]; return w[0] if w and max(w) <= 1.02*min(w) else None


def check(r, tab):
    """Metadata check (a), (b), (c) of one file. Returns the reason it fails, or None, and its focal in px."""
    k, n = camera(r['make'], r['model']); W, H = max(r['w'], r['h']), min(r['w'], r['h']); s = sensor(tab, k, n)
    a, b = r['f35']*np.hypot(W, H)/43.267 if r['f35'] > 0 else 0, r['fmm']/s*W if r['fmm'] > 0 and s else 0; f = a or b; r['two_focals'] = float(np.log(a/b)) if a and b else None        # 35 mm equivalents are defined on the diagonal
    return 'no camera model' if n in NOT_A_MODEL else 'no focal in px' if not .2 < f/W < 60 else 'shape' if min(abs(W/H/a-1) for a in (4/3, 3/2, 16/9)) > .01 else None, f


def passing(R, tab):
    """Marks every file. Of one uploader's files from one day only the first in hash order (then category order) passes, over all categories; files without a date share one day."""
    seen = set()
    for r in sorted(R, key=lambda r: (r['sha'], CATS.index(r['cat']) if r['cat'] in CATS else 0)):
        r['why'], r['f'] = check(r, tab)
        if r['why'] is None:
            k = (r['user'], r['day']); r['why'] = 'same uploader and day' if k in seen else None; seen.add(k)
    return R


def fields(meta, w, h, user, page, s, cat):
    g = lambda k: meta.get(k); d = re.match(r'(\d{4})\D(\d\d)\D(\d\d)', str(g('DateTimeOriginal') or g('DateTimeDigitized') or '')); return dict(cat=cat, page=page, sha=s, w=w, h=h, user=sha('x2:user:'+str(user)), day='-'.join(d.groups()) if d else '', make=str(g('Make') or '')[:60], model=str(g('Model') or '')[:60], fmm=num(g('FocalLength')), f35=num(g('FocalLengthIn35mmFilm')), stored_w=num(g('PixelXDimension')), stored_h=num(g('PixelYDimension')))


def metadata(S, ask):
    o = []
    for i in range(0, len(S), 50):
        by = {r['page']: r for r in S[i:i+50]}; got = {}; more = {}
        while more is not None:
            d = ask(dict(dict(action='query', prop='imageinfo', pageids='|'.join(map(str, by)), iiprop='user|size|metadata', iilimit=1), **more)); more = d.get('continue')
            for p in d.get('query', {}).get('pages', []):
                if p.get('imageinfo'):
                    got[p['pageid']] = p['imageinfo'][0]
        for k, r in by.items():
            x = got.get(k, {}); o.append(fields({m['name']: m['value'] for m in x.get('metadata') or [] if isinstance(m.get('value'), (str, int, float))}, x.get('width') or 1, x.get('height') or 1, x.get('user', k), k, r['sha'], r['cat']))
    return o


def verdictA(n, R, look):
    """n: files in each list. R: checked files. look: (category, page) -> usable. The share needs 15% of the full 3,000, also if a list is shorter than 300."""
    P = [r for r in R if r['why'] is None]; T = {}; models = {camera(r['make'], r['model']) for r in P}
    for c in n:
        s = [r for r in R if r['cat'] == c]; p = sorted((r for r in s if r['why'] is None), key=lambda r: r['sha']); q = [look[c, r['page']] for r in p[:NLOOK]]; a, b = len(p)/max(len(s), 1), sum(q)/max(len(q), 1); T[c] = dict(files=n[c], sampled=len(s), passing=len(p), looked=len(q), usable=sum(q), projected=round(n[c]*a*b, 1))
    two = [r['two_focals'] for r in P if r['two_focals'] is not None]; old = [abs(np.log(max(r['w'], r['h'])/min(r['w'], r['h'])*min(r['stored_w'], r['stored_h'])/max(r['stored_w'], r['stored_h']))) > .01 for r in P if min(r['stored_w'], r['stored_h']) > 0]        # hints at digital zoom and at unseen crops
    share, proj = len(P)/(NSAMPLE*len(n)), sum(t['projected'] for t in T.values()); m = dict(share=share >= .15, models=len(models) >= 60, projected=proj >= 400)
    return dict(verdict='PASS' if all(m.values()) else 'FAIL', marks=m, share=round(share, 4), share_of_sampled=round(len(P)/max(len(R), 1), 4), models=len(models), projected=round(proj, 1), categories=T, report_only=dict(files_with_two_focals=len(two), they_differ_by_5pct=sum(abs(v) > .05 for v in two), stored_size_known=len(old), stored_shape_differs=sum(old)), reasons=dict(collections.Counter(r['why'] or 'passes' for r in R)))


def sheets(L, out, name):
    """Two photos a sheet, 640 px wide each, so that nothing is shrunk when it is looked at; the bar is 25 px, i.e. 40 px on a picture 1,024 px wide."""
    os.makedirs(out, exist_ok=True)
    for i in range(0, len(L), 2):
        T = []
        for ref, im in L[i:i+2]:
            im = np.zeros((480, 640, 3), np.uint8) if im is None else im
            im = cv2.resize(im, (640, round(im.shape[0]*640/im.shape[1])), interpolation=cv2.INTER_AREA)[:1140]; p = np.full((34, 640, 3), 255, np.uint8); cv2.putText(p, ref[:52], (6, 24), 0, .65, (0, 0, 0), 2); cv2.rectangle(p, (600, 12), (624, 22), (0, 0, 255), -1); T.append(np.concatenate([p, im]))
        H = max(t.shape[0] for t in T); cv2.imwrite(f'{out}/{name}_{i//2+1:02d}.jpg', np.concatenate([cv2.copyMakeBorder(t, 0, H-len(t), 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in T], 1), [1, 85])


def pilotA(work, out):
    """The same check on file pages, which the robots file allows, for two categories outside the ten."""
    tab = table(f'{work}/tab/openmvg.txt'); R, L, B = [], [], 0; t0 = time.time()
    for c in PILOT:
        p = get(f'{SITE}/wiki/Category:{c.replace(" ", "_")}').decode(); n = sorted({html.unescape(x) for x in re.findall(r'<a href="(?:https://commons.wikimedia.org)?/wiki/(File:[^"?#]+)"', p)}, key=lambda x: sha('x2:'+urllib.parse.unquote(x).replace('_', ' ')))
        for x in n[:25]:
            q = get(f'{SITE}/wiki/{x}').decode(); g = lambda k: next((html.unescape(re.sub('<[^>]+>', '', v)).strip() for v in re.findall(rf'<tr class="exif-{k}(?: [^"]*)?"[^>]*>\s*<th[^>]*>.*?</th>\s*<td[^>]*>(.*?)</td>', q, re.S)), None); s = re.search(r'fileInfo">\(?([\d,. \s]+)×([\d,. \s]+)pixels', q.replace('&#160;', ' ').replace('\xa0', ' ')); u = re.search(r'mw-userlink[^>]*>(?:<bdi>)?([^<]+)', q); w, h = [int(re.sub(r'\D', '', v)) for v in s.groups()] if s else (1, 1); d = g('datetimeoriginal'); m = re.match(r'(\d\d):?(\d\d), (\d+) (\w+) (\d{4})', d or ''); mo = 'January February March April May June July August September October November December'.split()
            r = fields(dict(Make=g('make'), Model=g('model'), FocalLength=g('focallength'), FocalLengthIn35mmFilm=g('focallengthin35mmfilm'), DateTimeOriginal=f'{m[5]}:{mo.index(m[4])+1:02d}:{int(m[3]):02d}' if m and m[4] in mo else d, PixelXDimension=None), w, h, u[1] if u else x, len(R), sha('x2:'+urllib.parse.unquote(x)), c); r['exif'] = 'class="exif-' in q; r['thumb'] = next((v for v in re.findall(r'(https://(?:upload|thumb)\.wikimedia\.org/wikipedia/commons/thumb/[^"\s]+/960px-[^"\s?]+)', q)), None); R.append(r)
    passing(R, tab); t1 = time.time()
    for r in [r for r in R if r['why'] is None and r['thumb']][:8]:
        d = get(html.unescape(r['thumb'])); B += len(d); L.append((f"{r['cat']} {r['page']}", cv2.imdecode(np.frombuffer(d, np.uint8), 1)))
    sheets(L, f'{work}/pilotA', 'pilot'); [r.pop('thumb') for r in R]; o = dict(files=len(R), dims_read=sum(r['w'] > 1 for r in R), have_exif=sum(r['exif'] for r in R), have_model=sum(bool(r['model']) for r in R), have_f35=sum(r['f35'] > 0 for r in R), have_fmm=sum(r['fmm'] > 0 for r in R), table_hits=sum(sensor(tab, *camera(r['make'], r['model'])) is not None for r in R if r['model']), reasons=dict(collections.Counter(r['why'] or 'passes' for r in R)), seconds_per_page=round((t1-t0)/max(len(R), 1), 1), photos=len(L), photo_kB=round(B/1e3/max(len(L), 1)), MB=round(size[0]/1e6, 2))
    o['two_focals'] = [(r['model'], round(r['two_focals'], 3)) for r in R if r['two_focals'] is not None]; o['rows'] = [{k: r[k] for k in ('make', 'model', 'fmm', 'f35', 'w', 'h', 'why')} for r in R]
    json.dump(o, open(f'{out}/pilotA.json', 'w'), indent=1); print(json.dumps({k: v for k, v in o.items() if k != 'rows'}, indent=1))


# ================ part B
STD, STD36, NEAR, FAR, TURN, NPTS, LAG, CAP = .762, .914, 8., 30., 40., 8, 40_000_000, 500e6
CAMS = ['ring_'+c for c in ('front_center', 'front_left', 'front_right', 'side_left', 'side_right', 'rear_left', 'rear_right')]
POSE = ['qw', 'qx', 'qy', 'qz', 'tx_m', 'ty_m', 'tz_m']
UP, SHAPE, MERGED = 1., -.10, 'shape check (merged plaque)'          # Amendment 2
WORD_B, NOTE_B = 'partA-not-run-D60', 'part A not run, D60'
NATIVE = ('ark', 'av2', 'ca', 'hs', 'ms1', 'ms2', 'pi', 'ta')


class Web(io.RawIOBase):
    """A file on the public bucket, read by byte ranges and counted."""
    def __init__(s, u):
        s.u, s.p = u, 0; s.tail, s.n = s.part('bytes=-16384')

    def part(s, r):
        for k in range(4):
            try:
                x = urllib.request.urlopen(urllib.request.Request(s.u, headers={'Range': r}), timeout=90); d = x.read(); size[0] += len(d); return d, int(x.headers['Content-Range'].split('/')[1])
            except Exception:
                if k == 3:
                    raise
                time.sleep(2*k+1)

    readable = seekable = lambda s: True
    tell = lambda s: s.p

    def seek(s, o, w=0):
        s.p = [0, s.p, s.n][w]+o; return s.p

    def read(s, k=-1):
        k = s.n-s.p if k is None or k < 0 else min(k, s.n-s.p); a = s.n-len(s.tail)
        if k <= 0:
            return b''
        d = s.tail[s.p-a:s.p-a+k] if s.p >= a else s.part(f'bytes={s.p}-{s.p+k-1}')[0]; s.p += k; return d


def cols(u, names):
    """Only the named columns are fetched and decoded."""
    import pyarrow as pa
    assert not {'length_m', 'width_m', 'height_m'} & set(names), 'the box size is never read'
    w = Web(u); s = pa.ipc.open_file(pa.PythonFile(w, 'r')).schema; w.seek(0); return pa.ipc.open_file(pa.PythonFile(w, 'r'), options=pa.ipc.IpcReadOptions(included_fields=[s.get_field_index(c) for c in names])).read_all().select(names).to_pandas()


def allowed(out):
    d = json.load(open(f'{out}/drives.json')); t = set(d['train']); assert len(t) == 332 and not t & (set(d['gate']) | set(d['stop'])), 'gate or stop site'; return t


class Drive:
    """Calibration and poses of one training-role drive."""
    def __init__(s, name, train):
        import prep_video as pv
        assert name in train, 'only training-role drives'; s.pv, s.name, s.b = pv, name, f'{pv.S3}{pv.ROOT}train/{name}/'; I = cols(s.b+'calibration/intrinsics.feather', ['sensor_name', 'fx_px', 'fy_px', 'cx_px', 'cy_px', 'width_px', 'height_px']).set_index('sensor_name'); X = cols(s.b+'calibration/egovehicle_SE3_sensor.feather', ['sensor_name']+POSE).set_index('sensor_name'); s.I = {c: I.loc[c].values.astype(float) for c in CAMS}; s.X = {c: pv.T(X.loc[c].values.astype(float)) for c in CAMS}
        P = cols(s.b+'city_SE3_egovehicle.feather', ['timestamp_ns']+POSE).sort_values('timestamp_ns'); s.pt, s.pv7 = P.timestamp_ns.values, P[POSE].values

    def pose(s, t):
        i = np.abs(s.pt-t).argmin(); assert abs(s.pt[i]-t) < 5_000_000; return s.pv.T(s.pv7[i])

    def frames(s, c, a, b):
        """Times of the photos of camera c between a and b."""
        q = f'{s.pv.ROOT}train/{s.name}/sensors/cameras/{c}/'; o, k = [], f'{q}{a-LAG-10_000_000}'
        while True:
            d = urllib.request.urlopen(f'{s.pv.S3}?list-type=2&prefix={q}&start-after={k}&max-keys={int(min(1000, (b-a)/5e7+8))}', timeout=90).read(); size[0] += len(d); n = [x.text for x in ET.fromstring(d).iter('{http://s3.amazonaws.com/doc/2006-03-01/}Key')]; o += [int(re.search(r'(\d+)\.jpg$', x)[1]) for x in n]
            if not n or o[-1] > b+LAG:
                return np.array(o, np.int64)
            k = n[-1]


def see(E, I):
    """Box pose in the camera -> depth of the centre, side shown, angle between plate normal and line of sight (level part), projected margin to the picture edge in metres."""
    fx, fy, cx, cy, w, h = I; p = E[:3, 3]; n, d = E[[0, 2], 0], -p[[0, 2]]; c = n @ d/np.linalg.norm(n)/max(np.linalg.norm(d), 1e-9)
    if p[2] < 1:
        return None
    u, v = fx*p[0]/p[2]+cx, fy*p[1]/p[2]+cy; return dict(z=float(p[2]), side='front' if c > 0 else 'back', turn=float(np.degrees(np.arccos(min(1, abs(c))))), edge=float(min(u, w-u, v, h-v)*p[2]/fx), u=float(u), v=float(v))


good = lambda q, m=0.: q is not None and NEAR-m <= q['z'] <= FAR+m and q['turn'] <= TURN+4*m and q['edge'] >= 1-m


def drive(a):
    """All admissible views of the stop signs of one drive; for each sign the nearest front view and the nearest back view."""
    name, train = a; size[0] = 0; o = []
    import prep_video as pv
    b = f'{pv.S3}{pv.ROOT}train/{name}/'; assert name in train
    if (cols(b+'annotations.feather', ['category']).category == 'STOP_SIGN').any():
        D = Drive(name, train); A = cols(b+'annotations.feather', ['timestamp_ns', 'track_uuid', 'category']+POSE+['num_interior_pts']); A = A[A.category == 'STOP_SIGN']; J = []
        for r in A.itertuples():
            if r.num_interior_pts >= NPTS:
                W = D.pose(r.timestamp_ns) @ pv.T(np.array([getattr(r, k) for k in POSE], float)); J += [(r.track_uuid, r.timestamp_ns, c, W, int(r.num_interior_pts)) for c in CAMS if good(see(np.linalg.inv(D.pose(r.timestamp_ns) @ D.X[c]) @ W, D.I[c]), 2.)]
        F = {c: D.frames(c, min(j[1] for j in J if j[2] == c), max(j[1] for j in J if j[2] == c)) for c in {j[2] for j in J}}; V = collections.defaultdict(list)
        for k, l, c, W, n in J:
            t = int(F[c][np.abs(F[c]-l).argmin()]) if len(F[c]) else 0
            if abs(t-l) <= LAG:
                E = np.linalg.inv(D.pose(t) @ D.X[c]) @ W; q = see(E, D.I[c])
                if good(q):
                    V[k].append(dict(q, drive=name, track=k, l=int(l), t=t, cam=c, pts=n, city=W[:3, 3].tolist(), c=E[:3, 3].tolist(), y=E[:3, 1].tolist(), I=D.I[c].tolist()))
        for k, v in V.items():
            B = {s: min((q for q in v if q['side'] == s), key=lambda q: q['z']) for s in {q['side'] for q in v}}; o.append(dict(track=k, sha=sha('x2:'+k), views={s: sum(q['side'] == s for q in v) for s in B}, best=B, drive=name, city=np.median([q['city'] for q in v], 0).tolist()))
        n = A.track_uuid.nunique()
    else:
        n = 0
    return name, n, o, size[0]


def towns(names):
    """City of each drive, from the name of its map file: city coordinates of different cities must not be compared."""
    import prep_video as pv
    with ThreadPoolExecutor(8) as ex:
        return dict(zip(names, ex.map(lambda n: re.search(r'____([A-Z]+)_city_', ' '.join(pv.ls(f'{pv.ROOT}train/{n}/map/')))[1], names)))


def choose(S, town):
    """Signs within 5 m in the same city are one; the first in hash order stays. Then all signs with a front view, and 120 with only a back view; the other backs are spare and serve the pilot."""
    keep = []
    for s in sorted(S, key=lambda s: s['sha']):
        if all(town[s['drive']] != town[k['drive']] or np.linalg.norm(np.subtract(s['city'], k['city'])) >= 5 for k in keep):
            keep.append(s)
    F, B = [s for s in keep if 'front' in s['best']], [s for s in keep if 'front' not in s['best']]; row = lambda s, k: dict(s['best'][k], kind=k, sha=s['sha']); return [row(s, 'front') for s in F]+[row(s, 'back') for s in B[:120]], [row(s, 'back') for s in B[120:]], keep


def spend(work, b, what):
    open(f'{work}/bytes.jsonl', 'a').write(json.dumps(dict(what=what, bytes=int(b)))+'\n'); t = sum(r['bytes'] for r in rd(f'{work}/bytes.jsonl')); print('fetched so far %.1f MB' % (t/1e6), flush=True); assert t < CAP, 'over the 500 MB stop'; return t


def fetch(a):
    """The original photo and the sweep, its points moved to the photo's time by the car's poses (as prep_video.av2)."""
    s, train, d = a; p = f"{d}/{s['track']}.npz"; size[0] = 0
    if not os.path.exists(p):
        D = Drive(s['drive'], train); w = Web(f"{D.b}sensors/cameras/{s['cam']}/{s['t']}.jpg"); j = w.read(); q = cols(f"{D.b}sensors/lidar/{s['l']}.feather", ['x', 'y', 'z']).values.astype(float); M = np.linalg.inv(D.pose(s['t']) @ D.X[s['cam']]) @ D.pose(s['l']); q = q @ M[:3, :3].T+M[:3, 3]; np.savez(p, jpg=np.frombuffer(j, np.uint8), pts=q[q[:, 2] > 1].astype(np.float32))
    return size[0]


# ---- the plate
def inside(x, y, p, k=1.):
    """Signed distance in px to an octagon with a flat top: p = centre x, y, height, tilt in degrees, width / height; k scales it."""
    cx, cy, H, t, a = p; H = H*k; c, s = np.cos(np.radians(t)), np.sin(np.radians(t)); u, v = abs(c*(x-cx)+s*(y-cy)), abs(c*(y-cy)-s*(x-cx)); return np.maximum(np.maximum(u-a*H/2, v-H/2), (u/a+v-H/2**.5)/np.sqrt(1/a**2+1))


def octagon(m):
    """Best octagon for a mask (free centre, height, tilt up to 10 degrees, width / height .70 to 1.05) and its overlap. Big masks are thinned first, whatever they show."""
    from scipy.optimize import minimize
    y, x = np.nonzero(m)
    if len(y) < 30:
        return None, 0.
    x0, x1, y0, y1 = x.min(), x.max()+1, y.min(), y.max()+1; k = max(1, int(np.ceil(max(x1-x0, y1-y0)/300))); g = max(4, (y1-y0)//6); a, b = max(0, x0-g), max(0, y0-g); q = m[b:y1+g, a:x1+g][::k, ::k].astype(np.float32); Y, X = np.mgrid[:q.shape[0], :q.shape[1]].astype(np.float32); X, Y = X*k+a+.5, Y*k+b+.5; n = q.sum()

    def loss(p):
        c = np.clip(.5-inside(X, Y, (p[0], p[1], p[2], p[3]*10, p[4]))/k, 0, 1); i = (c*q).sum(); return 1-i/(c.sum()+n-i)
    r = float(np.clip((x1-x0)/(y1-y0), .7, 1.05)); mx, my = X[q > 0].mean(), Y[q > 0].mean(); best = None
    for p in ([(x0+x1)/2, (y0+y1)/2, y1-y0, 0, r], [mx, my, np.sqrt(n*k*k/.8284/.9), .3, .9], [mx, my, np.sqrt(n*k*k/.8284/.8), -.3, .8]):
        h = p[2]; s = np.array([p]+[[v+(d if i == j else 0) for j, v in enumerate(p)] for i, d in enumerate((.05*h, .05*h, .06*h, .4, -.06 if p[4] > .9 else .06))]); o = minimize(loss, p, method='Nelder-Mead', bounds=[(x0-h, x1+h), (y0-h, y1+h), (3, 4*h), (-1, 1), (.7, 1.05)], options=dict(initial_simplex=s, xatol=.01, fatol=1e-5, maxiter=600)); best = o if best is None or o.fun < best.fun else best
    p = best.x; return [float(p[0]), float(p[1]), float(p[2]), float(p[3]*10), float(p[4])], float(1-best.fun)


def plate(M):
    """The largest mask with overlap of at least .90 that stays 3 px off the picture edge, and all overlaps."""
    o = []
    for m in M:
        y, x = np.nonzero(m); h, w = m.shape; off = len(y) > 0 and min(x.min(), y.min(), w-1-x.max(), h-1-y.max()) >= 3; p, i = octagon(m) if off else (None, 0.); o.append((int(m.sum()), p, i))
    g = [q for q in o if q[1] and q[2] >= .90]; return (max(g, key=lambda q: q[0])[1:] if g else None), [round(q[2], 3) for q in o]


def distance(pts, I, p):
    """Nearest .5 m window of depth with at least 8 laser points in the inner 80% of the octagon; its median."""
    fx, fy, cx, cy = I[:4]; z = pts[:, 2]; z = np.sort(z[inside(fx*pts[:, 0]/z+cx, fy*pts[:, 1]/z+cy, p, .8) <= 0]).astype(float)
    for i in range(len(z)-NPTS+1):
        if z[i+NPTS-1]-z[i] <= .5:
            q = z[(z >= z[i]) & (z <= z[i]+.5)]; return float(np.median(q)), len(q)
    return None, len(z)


def facing(turn, c):
    """ln of the width / height a flat regular octagon shows: plate turned `turn` degrees from the line of sight, box centre c in the camera."""
    return float(np.log(np.cos(np.radians(turn))/np.cos(np.arctan2(c[0], c[2]))))


def measure(M, pts, I, want):
    """want = facing(...). A mask much taller than its facing allows has a plaque merged into it; the sign goes, its size is not consulted."""
    g, ious = plate(M)
    if g is None:
        return dict(why='no mask that fits an octagon', ious=ious)
    p, i = g; z, n = distance(pts, I, p); k = float(np.log(p[4]))-want; return dict(why='fewer than 8 laser points' if not z else MERGED if k < SHAPE else None, ious=ious, p=p, iou=i, shape=k, laser_z=z, n=n, ln_size=float(np.log(p[2]*z/I[1])) if z else None)


def shrunk(rgb, I):
    import prep_video as pv
    im, K, hw = pv.shrink(rgb, np.array([[I[0], 0, I[2]], [0, I[1], I[3]], [0, 0, 1.]])); return np.ascontiguousarray(im), K, hw


def laser(pts, K, hw):
    """Laser depth on the picture grid, returns seen through nearer surfaces dropped, as prep_video.av2."""
    h, w = hw; q = pts; u, v = np.floor(K[0, 0]*q[:, 0]/q[:, 2]+K[0, 2]).astype(int), np.floor(K[1, 1]*q[:, 1]/q[:, 2]+K[1, 2]).astype(int); m = (u >= 0) & (u < w) & (v >= 0) & (v < h); d = np.full((h, w), np.inf); np.minimum.at(d, (v[m], u[m]), q[m, 2]); d[~np.isfinite(d) | (d > 150)] = 0; near = cv2.erode(np.where(d > 0, d, 1e9).astype(np.float32), np.ones((15, 7), np.uint8)); d[d > near*1.1] = 0; return d


def readout(D, pts, I, K, p):
    """Depth map D (size of the 1,024 px picture) -> median map depth in the inner 80% of the octagon, laser S without the octagon enlarged 1.2 times, and r."""
    h, w = D.shape; k = w/I[4]; y, x = np.mgrid[:h, :w]+.5; q = [p[0]*k, p[1]*k, p[2]*k, p[3], p[4]]; zm = float(np.nanmedian(D[inside(x, y, q, .8) <= 0])); L = laser(pts, K, (h, w)); v = (L > 0) & np.isfinite(D) & (inside(x, y, q, 1.2) > 0); S = float(np.median(np.log(L[v]/D[v]))); return dict(map_z=zm, ln_S_laser=S, n_laser=int(v.sum()), ln_S_sign=float(np.log(STD*I[1]/(p[2]*zm))), r=float(np.log(STD*I[1]/(p[2]*zm))-S))


def usable(R):
    return [r for r in R if not r['why']]


def unchecked(R):
    """The same signs without the shape check, report only."""
    return [dict(r, why=None if r['why'] == MERGED else r['why']) for r in R]


def enough(R):
    u = usable(R); return dict(signs=len(R), usable=len(u), fronts=sum(r['kind'] == 'front' for r in u), removed=dict(collections.Counter(r['why'] for r in R if r['why'])), read=len(u) >= 60 and sum(r['kind'] == 'front' for r in u) >= 20)


def verdictB(R, boot=2000):
    """Marks of Amendment 1 on usable signs with ln_size (laser), r and kind."""
    c = enough(R)
    if not c['read']:
        return dict(verdict='NOT READ', **c)
    U = usable(R); s, r = np.array([q['ln_size'] for q in U]), np.array([q['r'] for q in U]); f = np.array([q['kind'] == 'front' for q in U]); L = np.log([STD, STD36]); d = s[:, None]-L; i = abs(d).argmin(1); e = d[np.arange(len(s)), i]; sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else None
    share = float((abs(e) <= .06).mean()); piles = {n: dict(n=int(k.sum()), sd=sd(e[k]), median=float(np.median(e[k])) if k.any() else None) for j, n in enumerate(('30 in', '36 in')) for k in [(i == j) & (abs(e) <= .091)]}; size_ok = share >= .80 and all(p['sd'] <= .04 and abs(p['median']) <= .03 for p in piles.values() if p['n'] >= 5)
    S = lambda x: dict(sd=sd(x), sd_fronts=sd(x[f]), median=float(np.median(x)), ok=bool(sd(x) <= .08 and sd(x[f]) <= .10 and abs(np.median(x)) <= .05)); a, b = S(r), S(r+L[i]-L[0])
    v = 'PASS' if size_ok and a['ok'] else 'SIZE CLASS NEEDED' if size_ok and b['ok'] else 'KILL' if a['sd'] > .12 else 'INCONCLUSIVE'; g = np.random.default_rng(0); q = [np.std(r[g.integers(len(r), size=len(r))], ddof=1) for _ in range(boot)]
    o = dict(verdict=v, **c, size_mark=dict(ok=bool(size_ok), share_near_a_standard=share, piles=piles), S_mark=a, report_only=dict(class_from_laser=b, sd_backs=sd(r[~f]), median_fronts=float(np.median(r[f])), median_backs=float(np.median(r[~f])), sd_interval=[float(x) for x in np.percentile(q, [2.5, 97.5])], robust_sd=float(1.4826*np.median(abs(r-np.median(r))))))
    if all('ln_S_laser' in q for q in U):
        z = np.array([q['ln_S_laser'] for q in U]); o['report_only'].update(moge_scale_error=dict(sd=sd(z), median=float(np.median(z))), S_at_the_sign_sd=sd(np.array([q['ln_size'] for q in U])))
    return o


def finite(o):
    """A missing map value must not slip into the marks."""
    if not all(np.isfinite(o[k]) for k in ('map_z', 'ln_S_laser', 'ln_S_sign', 'r')) or o['n_laser'] < 1:
        raise SystemExit(f"no finite map value at sign {o['track']}: stopped before any score, the lead decides")
    return o


def final(R):
    v = verdictB(R); w = verdictB(unchecked(R)); return dict(part_A=NOTE_B, opens='no prototype; X2.4 stays parked', **v, without_shape_check=dict(note='report only', **{k: w.get(k) for k in ('verdict', 'usable', 'fronts', 'size_mark', 'S_mark')}))


class Sam:
    """Two positive points -> three masks. The whole original photo goes in."""
    def __init__(s):
        import models
        import torch
        from transformers import Sam2Model, Sam2Processor
        p = os.path.dirname(models.snap('facebook/sam2.1-hiera-large', 'config.json')); s.t = torch; s.d = 'cuda' if torch.cuda.is_available() else 'cpu'; s.p, s.m = Sam2Processor.from_pretrained(p), Sam2Model.from_pretrained(p).to(s.d).eval()

    def __call__(s, rgb, P):
        from PIL import Image
        with s.t.inference_mode():
            x = s.p(images=Image.fromarray(rgb), input_points=[[[[float(u), float(v)] for u, v in P]]], input_labels=[[[1, 1]]], return_tensors='pt').to(s.d); o = s.m(**x, multimask_output=True); return s.p.post_process_masks(o.pred_masks.cpu(), x['original_sizes'].cpu())[0][0].numpy().astype(bool)


def two_points(s, up=UP):
    """.15 m left and right of the point 1 m above the box centre: the box holds plate and post, so its centre lies on the post. Up = at right angles to the plate's level axis, as near to the picture's vertical as that allows."""
    c, y = np.array(s['c']), np.array(s['y']); y = y/np.linalg.norm(y); u = np.array([0, -1., 0]); u = u-(u @ y)*y; c = c+up*u/np.linalg.norm(u); fx, fy, cx, cy = s['I'][:4]; return [[fx*q[0]/q[2]+cx, fy*q[1]/q[2]+cy] for q in (c+.15*y, c-.15*y)]


def crop(rgb, s, o, note, W=300):
    """The plate at its own pixels, enlarged; octagon in green, the two points in red."""
    P = two_points(s); c = np.mean(P, 0); n = int(max(40, 1.3*s['I'][0]*.762/s['z'])); a, b = int(c[0]-n), int(c[1]-n); q = cv2.copyMakeBorder(rgb[..., ::-1], n, n, n, n, cv2.BORDER_CONSTANT)[b+n:b+3*n, a+n:a+3*n]; k = W/(2*n); q = cv2.resize(q, (W, W), interpolation=cv2.INTER_CUBIC); [cv2.circle(q, (int((u-a)*k), int((v-b)*k)), 3, (0, 0, 255), -1) for u, v in P]
    if o.get('p'):
        Y, X = np.mgrid[:W, :W]/k; q[abs(inside(X+a, Y+b, o['p'])*k) < 1] = (0, 255, 0)
    p = np.full((38, W, 3), 255, np.uint8); [cv2.putText(p, t, (4, 15+18*i), 0, .42, (0, 0, 0), 1, cv2.LINE_AA) for i, t in enumerate(note)]; return np.concatenate([p, q])


def tile(T, path, n=5):
    T = T+[np.full_like(T[0], 255)]*(-len(T) % n); cv2.imwrite(path, np.concatenate([np.concatenate(T[i:i+n], 1) for i in range(0, len(T), n)]), [1, 88])


# ================ made-up data
def fakeA(n, p_model, usable_share, crop_share=.1, seed=0):
    """A made-up Commons with n files per category, behind the same questions the real site gets."""
    g = np.random.default_rng(seed); F = {}; pid = 0; cams = [('Canon', f'Canon EOS {k}D', 0) for k in range(5, 60)]+[('Apple', f'iPhone {k}', 26) for k in range(4, 18)]+[('NIKON CORPORATION', 'NIKON D90', 0), ('SONY', 'DSC-W55', 0)]; truth = {}
    for c in CATS:
        F[c] = []
        for _ in range(n):
            pid += 1; mk, md, f35 = cams[g.integers(len(cams))]; have = g.random() < p_model; w, h = [(4000, 3000), (3000, 4000), (4272, 2848), (1920, 1080)][g.integers(4)]; w = int(w*.8) if g.random() < crop_share else w; e = [dict(name='Make', value=mk), dict(name='Model', value=md), dict(name='FocalLength', value='180/10' if not f35 else '43/10'), dict(name='DateTimeOriginal', value=f'2015:{g.integers(1, 13):02d}:{g.integers(1, 29):02d} 10:00:00')]+([dict(name='FocalLengthIn35mmFilm', value=f35)] if f35 else []) if have else [dict(name='_MW_JPEG_COMMENT', value='x')]
            F[c].append(dict(pageid=pid, title=f'File:{c} {pid}.jpg', imageinfo=[dict(user=f'u{g.integers(400)}', width=w, height=h, metadata=e)])); truth[c, pid] = bool(g.random() < usable_share)
    by = {r['pageid']: r for v in F.values() for r in v}; asked = []

    def ask(p):
        asked.append(p)
        if p.get('list') == 'search':
            c = re.search('deepcat:"(.+?)"', p['srsearch'])[1]; a = p['sroffset']; assert a+p['srlimit'] <= NLIST; q = F[c][a:a+p['srlimit']]; return dict(query=dict(search=[dict(pageid=r['pageid'], title=r['title']) for r in q]), **({'continue': dict(sroffset=a+500)} if a+500 < len(F[c]) else {}))
        L = [by[int(x)] for x in p['pageids'].split('|')]; assert len(L) <= 50; return dict(query=dict(pages=L)) if p.get('iicontinue') or len(L) < 2 else {'query': dict(pages=L[:len(L)//2]), 'continue': dict(iicontinue='x')} if 'iicontinue' not in p else None
    return ask, truth, asked


def sample(L):
    return sorted({r['sha']: r for r in L}.values(), key=lambda r: r['sha'])[:NSAMPLE]


def testA():
    tab = collections.defaultdict(dict, canon={f'eos{k}d': 22.3 for k in range(5, 60) if k % 9}, nikon=dict(d90=23.6), sony=dict(cybershotdscw55=5.76)); V = {}
    assert camera('NIKON CORPORATION', 'NIKON D90') == ('nikon', 'd90') and sensor(tab, *camera('SONY', 'DSC-W55')) == 5.76 and sensor(tab, 'canon', 'eos9d') is None and num('180/10') == 18 and num('4.3 mm') == 4.3 and num('0/0') == 0 and num(None) == 0
    base = dict(make='Canon', model='Canon EOS 5D', fmm=18., f35=0, w=3000, h=4000); assert check(base, tab)[0] is None and abs(check(base, tab)[1]-18/22.3*4000) < 1; assert check(dict(base, w=3100), tab)[0] == 'shape' and check(dict(base, model=''), tab)[0] == 'no camera model' and check(dict(base, fmm=0), tab)[0] == check(dict(base, model='Canon EOS 9D'), tab)[0] == 'no focal in px'
    for name, a in dict(rich=(1200, .45, .5), poor=(1200, .12, .5), empty=(1200, .45, .02)).items():
        ask, truth, asked = fakeA(*a); n, S = {}, []
        for c in CATS:
            L = listing(c, ask); n[c] = len(L); S += sample(L)
        R = passing(metadata(S, ask), tab); assert len(R) == 3000 and n == dict.fromkeys(CATS, 1200); V[name] = v = verdictA(n, R, truth); print('A', name, {k: v[k] for k in ('verdict', 'marks', 'share', 'models', 'projected', 'reasons')}, flush=True)
        k = [(r['user'], r['day']) for r in R if r['why'] is None]; assert len(k) == len(set(k)) and not any('title' in r or r['user'].startswith('u') for r in R)
    assert V['rich']['verdict'] == 'PASS' and V['poor']['verdict'] == V['empty']['verdict'] == 'FAIL' and not V['poor']['marks']['share'] and V['empty']['marks']['share'] and not V['empty']['marks']['projected']
    try:
        listing(CATS[0], lambda p: dict(warnings=dict(search=dict(warnings='Deep category query returned too many categories')), query=dict(search=[]))); raise SystemExit('a failed deep category was read as an empty one')
    except AssertionError:
        print('A failed deep category: stops, as it must')


def fakeB(a):
    """One made-up sign: plate in space, three masks as SAM gives them (face without border, plate, plate with its post), laser points, and a map with its own scale and an error at the sign. With a wrong focal the plate stands in the middle, or its laser points would miss it."""
    seed, H, err, focal, kind, plaque = a; g = np.random.default_rng(seed); w, h = 2048, 1550; f = 1690.; I = [f, f, 1020., 770., w, h]; z = g.uniform(8, 28); X = np.array([g.uniform(-.5, .5)*z*(focal == 1), -1.4, z]); t = np.radians(g.uniform(-38, 38))-np.arctan2(X[0], z); e = np.array([np.cos(t), 0, np.sin(t)]); A = np.radians(np.arange(8)*45+22.5); roll = np.radians(g.uniform(-3, 3))

    def poly(k):
        s = k*H/2/np.cos(np.pi/8); P = [X+e*s*np.cos(q+roll)+np.array([0, s*np.sin(q+roll), 0]) for q in A]; return np.array([[f*p[0]/p[2]+I[2], f*p[1]/p[2]+I[3]] for p in P])
    Y, X2 = np.mgrid[:h, :w]+.5; M = np.zeros((3, h, w), np.uint8)
    for m, k in zip(M, (.94, 1, 1)):              # a pixel belongs to the plate if its centre does; cv2.fillPoly would add half a pixel all round
        P = poly(k); m[:] = np.all([(b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X2-a[0]) >= 0 for a, b in zip(P, np.roll(P, -1, 0))], 0)
    if plaque:              # ALL WAY plaque, 18 x 6 in, 3 cm under the edge of the plate: SAM takes both as one
        P = np.array([[f*p[0]/p[2]+I[2], f*p[1]/p[2]+I[3]] for p in (X+e*a+np.array([0, H/2+b, 0]) for a, b in ((-.229, -.03), (.229, -.03), (.229, .122), (-.229, .122)))]); q = np.all([(b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X2-a[0]) >= 0 for a, b in zip(P, np.roll(P, -1, 0))], 0); M[1:, q] = 1; M[0] = 0
    c = poly(1).mean(0); k = f/z; cv2.rectangle(M[2], (int(c[0]-.04*k), int(c[1])), (int(c[0]+.04*k), int(c[1]+2*k)), 1, -1)
    o, q = [], np.stack([g.uniform(-.5, .5, 60)*H, g.uniform(-.5, .5, 60)*H], 1); o.append(X+q[:, :1]*e+q[:, 1:]*[0, 1, 0]+g.normal(0, .012, (60, 1))*[0, 0, 1]); u, v = g.uniform(0, w, 9000), g.uniform(0, h, 9000); b = np.minimum(40+g.normal(0, 1, 9000), np.where(v > I[3]+30, 1.6*f/np.maximum(v-I[3], 1), 40)); o.append(np.stack([(u-I[2])/f*b, (v-I[3])/f*b, b], 1)); pts = np.concatenate(o).astype(np.float32)
    I2 = [f*focal, f*focal]+I[2:]; r = dict(measure(M.astype(bool), pts, I2, facing(np.degrees(t+np.arctan2(X[0], z)), X)), kind=kind, track=f'made-up {seed}', plaque=plaque)
    if r['why'] not in (None, MERGED):
        return r
    _, K, hw = shrunk(np.zeros((h, w, 3), np.uint8), I2); y, x = np.mgrid[:hw[0], :hw[1]]*2.+1; D = np.minimum(40, np.where(y > I[3]+30, 1.6*f/np.maximum(y-I[3], 1), 40)); m = cv2.resize(M[1], hw[::-1], interpolation=cv2.INTER_AREA) > 0; D[m] = z; S = np.exp(g.normal(0, .15)); D = D/S*np.exp(g.normal(0, .03, D.shape)); D[m] *= np.exp(g.normal(0, err)); r.update(finite(dict(r, **readout(D, pts, I2, K, r['p']))), true=float(np.log(H)), true_S=float(np.log(S))); return r


CASES = {'30 in, map error .03 at the sign': (lambda g: STD, .03, 1., 70, 'PASS'), '30 in, map error .17': (lambda g: STD, .17, 1., 70, 'KILL'), 'a third 36 in': (lambda g: STD36 if g.random() < .35 else STD, .03, 1., 70, 'SIZE CLASS NEEDED'), 'one blob around .83 m': (lambda g: .83*np.exp(g.normal(0, .06)), .03, 1., 70, 'INCONCLUSIVE'), 'focal 15% off': (lambda g: STD, .03, 1.15, 70, 'INCONCLUSIVE'), '50 signs': (lambda g: STD, .03, 1., 50, 'NOT READ'), '30 in, 30% with a merged plaque': (lambda g: STD, .03, 1., 100, 'PASS')}


def testB(ex):
    m = np.zeros((400, 400)); Y, X = np.mgrid[:400, :400]+.5
    for p in ([200.3, 190.7, 60., 4., .8], [201, 200, 150., -7., .95]):
        q, i = octagon(inside(X, Y, p) < 0); print('B octagon', np.round(q, 2), round(i, 3)); assert i > .97 and abs(np.log(q[2]/p[2])) < .01 and abs(q[3]-p[3]) < 1.5 and abs(q[4]-p[4]) < .02, (p, q)
    assert octagon(((abs(X-200) < 40) & (abs(Y-200) < 20)))[1] < .85; z = np.r_[np.full(5, 9.), np.linspace(12, 12.3, 9), np.full(30, 20.)]; assert distance(np.stack([z*0, z*0, z], 1), [1000, 1000, 200, 200], [200, 200, 50, 0, 1])[0] == 12.15
    n = 0
    for name, (H, err, focal, k, want) in CASES.items():
        g = np.random.default_rng(1); R = list(ex.map(fakeB, [(1000*n+i, float(H(g)), err, focal, 'front' if i < int(.36*k) else 'back', 'plaque' in name and i % 10 < 3) for i in range(k)])); n += 1; v = verdictB(R); u = [r for r in usable(R) if focal == 1]; print('B', name, '->', v['verdict'], json.dumps({k: v.get(k) for k in ('usable', 'removed', 'size_mark', 'S_mark')}, default=str)[:700], flush=True); assert v['verdict'] == want, (name, v)
        if 'plaque' in name:
            q = verdictB(unchecked(R)); c = [r for r in R if not r['plaque']]; print('   merged and removed by the shape check:', sum(r['why'] == MERGED for r in R if r['plaque']), 'of', sum(r['plaque'] for r in R), '; clean and removed:', sum(r['why'] == MERGED for r in c), 'of', len(c), '; without the check: %s, sd of r %.3f instead of %.3f, %d signs read as 36 in' % (q['verdict'], q['S_mark']['sd'], v['S_mark']['sd'], q['size_mark']['piles']['36 in']['n'])); assert q['S_mark']['sd'] > 2*v['S_mark']['sd'] and q['size_mark']['piles']['36 in']['n'] > 20 and not any(r['why'] == MERGED for r in c) and all(r['why'] for r in R if r['plaque'])
        if u:
            e = np.array([r['ln_size']-r['true'] for r in u]); s = np.array([r['ln_S_laser']-r['true_S'] for r in u]); print('   size read minus true: mean %.4f sd %.4f; laser S minus true: mean %.4f sd %.4f' % (e.mean(), e.std(), s.mean(), s.std())); assert abs(e.mean()) < .015 and e.std() < .02 and abs(s.mean()) < .01


def testAim(n=200):
    """The steps before the mask, which finished made-up masks never test: view, choice of signs, points, a stand-in for SAM that returns what lies under the points, the word that replaces part A, a missing map value, the one look."""
    import tempfile
    g = np.random.default_rng(5); I = [1690., 1690., 1020., 770., 2048., 1550.]; hit = collections.Counter(); off = []
    for _ in range(n):
        z = g.uniform(8, 28); b = g.uniform(-.5, .5); turn = np.radians(g.uniform(-39, 39)); back = g.random() < .5; a = b+turn+np.pi*(not back); x = np.array([np.sin(a), 0, np.cos(a)]); v = np.array([0, -1., 0]); E = np.eye(4); E[:3, :3] = np.stack([x, np.cross(v, x), v], 1); E[:3, 3] = [np.tan(b)*z, .4, z]
        q = see(E, I); assert q['side'] == ('back' if back else 'front') and abs(q['turn']-np.degrees(abs(turn))) < .01 and abs(q['z']-z) < 1e-9, (q, turn, back)
        s = dict(c=E[:3, 3].tolist(), y=E[:3, 1].tolist(), I=I); P = E[:3, 3]+v*(1+g.uniform(-.2, .2)); r = STD/2/np.cos(np.pi/8); O = np.array([P+E[:3, 1]*r*np.cos(t)+v*r*np.sin(t) for t in np.radians(np.arange(8)*45+22.5)]); O = np.stack([I[0]*O[:, 0]/O[:, 2]+I[2], I[1]*O[:, 1]/O[:, 2]+I[3]], 1)
        assert np.allclose(two_points(s, 0), [[I[0]*q[0]/q[2]+I[2], I[1]*q[1]/q[2]+I[3]] for q in (E[:3, 3]+.15*E[:3, 1], E[:3, 3]-.15*E[:3, 1])]); w = np.ptp(O[:, 0])/np.ptp(O[:, 1]); off.append(np.log(w)-facing(q['turn'], s['c'])); assert abs(off[-1]) < .05, (w, q)          # perspective: the nearer half of a turned plate is taller
        for up in (0., UP):
            hit[up] += all(cv2.pointPolygonTest(O.astype(np.float32), (float(u), float(t)), False) > 0 for u, t in two_points(s, up))
    print('width / height of a true plate against its facing, ln: %.3f to %.3f (limit of the check %.2f)' % (min(off), max(off), SHAPE)); print('aim: both points on the plate, plate .8 to 1.2 m above the box centre:', {f'{k:.0f} m up': f'{v} of {n}' for k, v in sorted({0.: hit[0.], UP: hit[UP]}.items())}); assert hit[UP] == n and hit[0.] == 0
    S = [dict(track=str(i), sha=f'{i:03d}', drive='a' if i < 4 else 'b', city=[c, 0, 0], best={k: dict(track=str(i)) for k in ks}) for i, (c, ks) in enumerate([(0, ['back']), (4.9, ['front']), (5.1, ['front', 'back']), (100, ['back']), (0, ['back'])])]; m, sp, keep = choose(S, dict(a='X', b='Y')); assert [k['track'] for k in keep] == ['0', '2', '3', '4'] and [(r['track'], r['kind']) for r in m] == [('2', 'front'), ('0', 'back'), ('3', 'back'), ('4', 'back')] and not sp

    def stops(f, *a):
        try:
            f(*a)
        except (AssertionError, SystemExit) as e:
            return str(e)
        raise SystemExit('did not stop')
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/main'); wr(f'{d}/main.jsonl', []); R = [dict(track=str(i), kind='front' if i < 30 else 'back', why=MERGED if i % 10 == 9 else None, ln_size=float(np.log(STD)+g.normal(0, .02)), ln_S_laser=0., r=float(g.normal(0, .04))) for i in range(100)]; wr(f'{d}/main/maps.jsonl', R); a = ('x', 'scoreB', d, d, 'main'); print('no word:', stops(main, 5, *a)); assert not os.path.exists(f'{d}/B.json')
        with __import__('contextlib').redirect_stdout(io.StringIO()):
            main(6, *a, WORD_B)
        v = json.load(open(f'{d}/B.json')); assert v['part_A'] == NOTE_B and v['verdict'] == 'PASS' and v['usable'] == 90 and v['removed'] == {MERGED: 10} and v['without_shape_check']['usable'] == 100; print('result file:', v['part_A'], '|', v['opens'], '| second look:', stops(main, 6, *a, WORD_B))
    ok = dict(track='t', map_z=1., ln_S_laser=0., ln_S_sign=0., r=0., n_laser=5); assert finite(ok) is ok; print('missing map value:', stops(finite, dict(ok, r=float('nan'))))


def odds(n=4000):
    """The marks alone on drawn numbers, 60 signs, 25 of them fronts: does the code give the shares written in the amendment? Measuring error of a size .02, of the map at the sign .045 (both assumed)."""
    g = np.random.default_rng(0); o = {}
    for name, p36, blob, m in (('all 30 in', 0, 0, .045), ('10% 36 in', .1, 0, .045), ('20% 36 in', .2, 0, .045), ('35% 36 in', .35, 0, .045), ('one blob .83 m', 0, 1, .045), ('map error .10', 0, 0, .10), ('map error .15', 0, 0, .15)):
        c = collections.Counter()
        for _ in range(n):
            t = np.log(.83)+g.normal(0, .06, 60) if blob else np.where(g.random(60) < p36, np.log(STD36), np.log(STD)); a = g.normal(0, .02, 60); L = [dict(why=None, kind='front' if i < 25 else 'back', ln_size=float(t[i]+a[i]), r=float(np.log(STD)-t[i]-a[i]+q)) for i, q in enumerate(g.normal(0, m, 60))]; c[verdictB(L, 2)['verdict']] += 1
        o[name] = {k: round(v/n, 3) for k, v in c.most_common()}; print('odds', name, o[name], flush=True)
    assert o['all 30 in']['PASS'] > .98 and .5 < o['10% 36 in']['PASS'] < .85 and o['20% 36 in'].get('PASS', 0) < .25 and o['one blob .83 m'].get('PASS', 0) == 0 and o['map error .10'].get('PASS', 0) < .05 and o['map error .15'].get('KILL', 0) > .9


# ================ stages
def main(argc, *argv):
    c = argv[1]; t0 = time.time()
    if c == 'selftest':
        w = argv[2] if argc > 2 else 'A,aim,B,odds'
        with ProcessPoolExecutor(12) as ex:
            'A' in w and testA(); 'aim' in w and testAim(); 'B' in w and testB(ex); 'odds' in w and odds()
        print('SELFTEST OK', w, round(time.time()-t0), 's'); return 0
    if c == 'drives':
        import train_c1
        d = f"/freespace/local/{os.environ['USER']}/train/c1"; o = collections.defaultdict(set); [o[r['role']].add(r['scene']) for r in train_c1.load(','.join(f'{d}/{k}' for k in NATIVE)) if r['g'] == 'Argoverse2']; json.dump({k: sorted(v) for k, v in o.items()}, open(f'{argv[2]}/drives.json', 'w'), indent=0); print({k: len(v) for k, v in o.items()}, len(allowed(argv[2]))); return 0
    work, x = argv[2], argv[3]; os.makedirs(work, exist_ok=True)
    if c == 'pilotA':
        pilotA(work, x)
    elif c == 'list':
        for k in CATS:
            p = f'{work}/A/{CATS.index(k)}.jsonl'; os.makedirs(f'{work}/A', exist_ok=True)
            if not os.path.exists(p):
                wr(p, listing(k, lambda q: api(q, x))); print(k, 'listed', round(size[0]/1e6, 1), 'MB', flush=True)
    elif c == 'meta':
        table(f'{work}/tab/openmvg.txt')            # checks the sha256 before any metadata is read
        for i, k in enumerate(CATS):
            p = f'{work}/A/meta{i}.jsonl'
            if not os.path.exists(p):
                wr(p, metadata(sample(rd(f'{work}/A/{i}.jsonl')), lambda q: api(q, x))); print(k, 'metadata', round(size[0]/1e6, 1), 'MB', flush=True)
    elif c == 'look':
        assert not os.path.exists(f'{work}/A/look.csv'), 'look.csv exists: the answers would be lost'; R = passing(sum((rd(f'{work}/A/meta{i}.jsonl') for i in range(10)), []), table(f'{work}/tab/openmvg.txt'))
        with open(f'{work}/A/look.part', 'w') as f:
            print('category,ref,page,usable,why_not,size_doubtful', file=f)
            for i, k in enumerate(CATS):
                P = sorted((r for r in R if r['cat'] == k and r['why'] is None), key=lambda r: r['sha'])[:NLOOK]; u = {}; L = []
                for p in api(dict(action='query', prop='imageinfo', pageids='|'.join(str(r['page']) for r in P), iiprop='url|size', iiurlwidth=960), x)['query']['pages'] if P else []:
                    j = p['imageinfo'][0]; u[p['pageid']] = j['thumburl'] if j['width'] > 960 else j['url']
                for n, r in enumerate(P):
                    im = cv2.imdecode(np.frombuffer(get(u[r['page']]), np.uint8), 1); L.append((f'{k} #{n+1}', im)); print(f'{i},{n+1},{r["page"]},,,', file=f, flush=True)
                sheets(L, f'{work}/A/sheets', f'{i}'); print(k, len(L), 'photos', round(size[0]/1e6, 1), 'MB', flush=True)
        os.replace(f'{work}/A/look.part', f'{work}/A/look.csv')
    elif c == 'scoreA':
        assert not os.path.exists(f'{x}/A.json'), 'scored already: one look only'; L = {(CATS[int(r['category'])], int(r['page'])): int(r['usable']) for r in csv.DictReader(open(f'{work}/A/look.csv'))}; v = verdictA({k: len(rd(f'{work}/A/{i}.jsonl')) for i, k in enumerate(CATS)}, passing(sum((rd(f'{work}/A/meta{i}.jsonl') for i in range(10)), []), table(f'{work}/tab/openmvg.txt')), L); json.dump(v, open(f'{x}/A.json', 'w'), indent=1); print(json.dumps(v, indent=1))
    elif c == 'signs':
        tr = allowed(x)
        with ProcessPoolExecutor(16) as ex:
            Q = list(ex.map(drive, [(n, tr) for n in sorted(tr)]))
        spend(work, sum(q[3] for q in Q), 'boxes, poses, lists of photos'); S = [s for q in Q for s in q[2]]; town = towns(sorted({s['drive'] for s in S})); m, sp, keep = choose(S, town); wr(f'{work}/main.jsonl', m); wr(f'{work}/spare.jsonl', sp); wr(f'{work}/all.jsonl', S)
        k = lambda L: dict(signs=len(L), with_front=sum('front' in s['best'] for s in L), with_back=sum('back' in s['best'] for s in L), drives=len({s['drive'] for s in L})); o = dict(drives=len(tr), drives_with_signs=sum(q[1] > 0 for q in Q), tracks=sum(q[1] for q in Q), admissible=k(S), after_5m=k(keep), main=dict(collections.Counter(s['kind'] for s in m)), spare=len(sp), cities=dict(collections.Counter(town.values())), cams=dict(collections.Counter(s['cam'] for s in m)), z=[round(float(v), 1) for v in np.percentile([s['z'] for s in m], [0, 10, 50, 90, 100])], seconds=round(time.time()-t0)); json.dump(o, open(f'{x}/signs.json', 'w'), indent=1); print(json.dumps(o, indent=1))
    elif c == 'fronts':
        A, K = {r['track']: r for r in rd(f'{work}/all.jsonl')}, [r['track'] for f in ('main', 'spare') for r in rd(f'{work}/{f}.jsonl')]; o = []
        for r in A.values():
            if r['track'] not in K and 'front' in r['best']:
                near = min(K, key=lambda k: np.linalg.norm(np.subtract(A[k]['city'], r['city'])))
                if A[near]['drive'] != r['drive']:
                    o.append(dict(r['best']['front'], kind='front', sha=r['sha']))
        wr(f'{work}/fronts.jsonl', o); print(len(o), 'fronts for the picture check')
    elif c in ('fetch', 'masks', 'count', 'maps', 'scoreB'):
        which = argv[4] if argc > 4 else 'main'; assert which in ('main', 'spare', 'fronts'); pilot = which != 'main'; lim = int(argv[5]) if argc > 5 and pilot else None; d = f'{work}/{which}'; os.makedirs(d, exist_ok=True); S = rd(f'{d}.jsonl')[:lim]
        if not pilot:
            assert argc > 5 and argv[5] == WORD_B, f'part A was not run: the scored signs need the word {WORD_B} (AMENDMENT_2.md)'; assert not os.path.exists(f'{x}/B.json'), 'scored already: one look only'
        if c == 'fetch':
            tr = allowed(x); new = [s for s in S if not os.path.exists(f"{d}/{s['track']}.npz")]
            assert spend(work, 0, 'check')+1.4e6*len(new) < CAP, 'would pass the 500 MB stop'
            with ProcessPoolExecutor(8) as ex:
                spend(work, sum(ex.map(fetch, [(s, tr, d) for s in new])), f'{which}: photos and sweeps')
        elif c == 'masks':
            sam = Sam(); T, R = [], []; tm = 0
            for s in S:
                q = np.load(f"{d}/{s['track']}.npz"); rgb = cv2.imdecode(q['jpg'], 1)[..., ::-1]; t = time.time(); M = sam(rgb, two_points(s)); tm += time.time()-t; o = measure(M, q['pts'], s['I'], facing(s['turn'], s['c']))
                if pilot:                    # no size of a pilot sign is kept
                    [o.pop(k, None) for k in ('ln_size', 'laser_z')]
                R.append(dict(o, track=s['track'], kind=s['kind'], z=s['z'], cam=s['cam'], turn=s['turn'])); T.append(crop(rgb, s, o, (f"{s['kind']} {s['z']:.1f} m turn {s['turn']:.0f} {s['cam'][5:]}", f"{o['why'] or 'ok'} {o['ious']}")))
            wr(f'{d}/masks.jsonl', R); [tile(T[i:i+20], f'{d}/masks_{i//20+1:02d}.jpg') for i in range(0, len(T), 20)]; print(which, json.dumps(enough(R)), 'without the shape check', len(usable(unchecked(R))), 'SAM %.1f s a photo on %s, all %.0f s' % (tm/len(S), sam.d, time.time()-t0))
        elif c == 'count':
            o = enough(rd(f'{d}/masks.jsonl')); print(json.dumps(o))
            if not pilot and not o['read']:
                json.dump(dict(part_A=NOTE_B, verdict='NOT READ', **o), open(f'{x}/B.json', 'w'), indent=1)
        elif c == 'maps':
            import models
            import torch
            O = {r['track']: r for r in rd(f'{d}/masks.jsonl')}; assert pilot or enough(O.values())['read'], 'too few signs: no depth map is made'; m = models.load('moge2', 'cuda' if torch.cuda.is_available() else 'cpu'); R = []; n = 0
            for s in S:
                o = O[s['track']]
                if o['why'] in (None, MERGED):
                    q = np.load(f"{d}/{s['track']}.npz"); rgb, K, _ = shrunk(cv2.imdecode(q['jpg'], 1)[..., ::-1], s['I']); D = m.predict(rgb, K)['depth']; o = finite(dict(o, **readout(D, q['pts'], s['I'], K, o['p']))); n += 1
                R.append(o)
            pilot or wr(f'{d}/maps.jsonl', R); print(which, 'maps done', n, 'of', len(R), 'signs, all finite, %.0f s' % (time.time()-t0))
        else:
            assert not pilot; R = rd(f'{d}/maps.jsonl'); v = final(R); json.dump(v, open(f'{x}/B.json', 'w'), indent=1); wr(f'{x}/B_signs.jsonl', R); print(json.dumps(v, indent=1))
    else:
        print(__doc__); return 1
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
