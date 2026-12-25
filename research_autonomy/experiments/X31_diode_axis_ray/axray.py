"""X31: does DIODE's scored truth hold depth along the camera axis (gamma 0), range along the ray (gamma 1), or axis depth wrongly converted (gamma -1)?
Model: stored = z_axis * (1 + rho^2)^(gamma/2). Under a pure turn the range is unchanged, so ln(stored_B / stored_A) = (1 - gamma) * ln(cos phi_B / cos phi_A).
Rules: RULES.md in this folder (binding). CPU only, no depth model, no download. Every number is [E] (exposed benchmarks).
usage:
  python axray.py selftest                                           unit tests on made-up numbers, no files
  python axray.py made   OUT NAMES.txt [workers] [ppd]                made-up DIODE-like scans: OUT/k0 (gamma 0, 1, -1), OUT/k1p and OUT/k1m (gamma 0, k1 +-.05)
  python axray.py turn   ROOT NAMES.txt CFG OUT.json [workers] [depth files, comma-separated] [min pairs] [min scenes]
  python axray.py planes VO X22LIST.json NAMES.txt CFG OUT.json [workers] [REAL.json]   plane rows (secondary), validated against the turn result
  python axray.py gate K0.json K1P.json K1M.json OUT.json             exit 0 only if every made-up case is right
  python axray.py verdict REAL.json GATE.json OUT.json
CFG = FoundationGeo/configs/eval/all_benchmarks.json (its DIODE entry sets the loader's size and options), or 'none' for 1024 x 768 and the defaults.
Environment: VO (default /common/users/$USER/vo) holds code/third_party/{moge_pinned,utils3d_moge_pinned}; MOGE_THIRD_PARTY overrides that folder."""
import collections
import hashlib
import inspect
import json
import os
import resource
import sys
import time
import types
import zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X15_DIR = os.path.join(HERE, '..', 'X15_benchmark_check')
LENS_SHA = '9a42834ffda5843d7e8f4bb383205655abcff70b3cf94871de6c9d8eb63746ce'           # X15 FROZEN.txt
sys.path.insert(0, X15_DIR)

FX, FY, CX, CY = 1336.0, 1321.0, 511.5, 383.5          # lens measured from the photos (X15, D139); axis at the centre of 1024 x 768, pixel-centre coordinates
META = (1.2904127836227417 * 1024, 1.7210112810134888 * 768)     # lens stored in MoGe's copy (1321.38, 1321.74): sensitivity only
MAKERS = (886.81, 927.06)                                        # makers' file: sensitivity only
CAP, MIN_N, MIN_SPREAD, MAX_RES, WIN_TOL = 1500, 30, .02, .005, .02
SEED = 20261224
MADE_SCANS = ('00186', '00188', '00200')                         # one scan from each of three scenes (20 indoors, 21 indoors, 23 outdoor)
MADE_CASES = {'k0': (0., ('depth.png', 0.), ('depth_g1.png', 1.), ('depth_gm1.png', -1.), ('depth_mk.png', 'makers')), 'k1p': (.05, ('depth.png', 0.)), 'k1m': (-.05, ('depth.png', 0.))}
STORED_META = [[1.2904127836227417, 0.0, 0.5], [0.0, 1.7210112810134888, 0.5], [0.0, 0.0, 1.0]]
DEPTH_KEYS = ('depth_unit', 'drop_max_depth', 'has_sharp_boundary')
OFF = np.array([(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)])
G = {}


# ---------------------------------------------------------------- small pieces
def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def cpu():
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def lncos(p, fx=FX, fy=FY, cx=CX, cy=CY):
    """ln cos phi of the ray through pixel p (n x 2, x = column, y = row, pixel-centre coordinates) for a pinhole lens"""
    return -.5 * np.log1p(((p[:, 0] - cx) / fx) ** 2 + ((p[:, 1] - cy) / fy) ** 2)


def ray_factor(h, w, fx=FX, fy=FY, cx=CX, cy=CY):
    """sqrt(1 + rho^2) at every pixel centre: range / axis depth"""
    u, v = np.meshgrid(np.arange(w, dtype='f8'), np.arange(h, dtype='f8'))
    return np.sqrt(1 + ((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2)


def sample(D, valid, p):
    """truth at each match: the 3 x 3 pixels around the nearest pixel, all valid and (max - min) / median <= .02; value = median of the nine"""
    H, W = D.shape; j = np.rint(p[:, 0]).astype(int); i = np.rint(p[:, 1]).astype(int)
    inside = (i >= 1) & (i <= H - 2) & (j >= 1) & (j <= W - 2)
    ii = np.clip(i, 1, H - 2)[:, None] + OFF[:, 0]; jj = np.clip(j, 1, W - 2)[:, None] + OFF[:, 1]
    ok = inside & valid[ii, jj].all(1); v = np.where(valid[ii, jj], D[ii, jj], 1.)
    with np.errstate(all='ignore'):
        med = np.median(v, 1); ok &= (v.max(1) - v.min(1)) <= WIN_TOL * med
    return np.where(ok, med, np.nan), ok


def theil_sen(x, y):
    i, j = np.triu_indices(len(x), 1); dx = x[j] - x[i]; m = np.abs(dx) > 1e-9
    return float(np.median((y[j] - y[i])[m] / dx[m]))


def fit(x, vA, okA, vB, okB):
    """per pair: Theil-Sen slope b of ln(B/A) on x, gamma = 1 - b; reasons to drop in a fixed order"""
    k = okA & okB; n = int(k.sum()); r = dict(n=n)
    if n < MIN_N: return dict(r, why='under 30 matches with truth')
    xs = x[k]; ys = np.log(vB[k]) - np.log(vA[k]); b = theil_sen(xs, ys); a = float(np.median(ys - b * xs))
    r.update(spread=float(np.percentile(xs, 95) - np.percentile(xs, 5)), b=b, a=a, res=float(np.median(np.abs(ys - a - b * xs))), gamma=1 - b)
    if r['spread'] < MIN_SPREAD: r['why'] = 'x spread under .02'
    elif r['res'] > MAX_RES: r['why'] = 'median residual over .005 (parallax)'
    return r


def mark(med, lo, hi, n, nsc, min_n, min_sc):
    if n < min_n or nsc < min_sc or not np.isfinite(med): return 'UNCLEAR (too few pairs or scenes)'
    if -.1 <= med <= .1 and -.2 <= lo and hi <= .2: return 'AXIS'
    if .9 <= med <= 1.1 and .8 <= lo and hi <= 1.2: return 'RAY'
    if -1.1 <= med <= -.9: return 'MISCODED'
    return 'UNCLEAR'


def boot_scene_medians(v, sc, n=10000):
    """printed beside the headline: the median of the scene medians, whole scenes redrawn (same seed)"""
    v, sc = np.asarray(v, float), np.asarray(sc); S = sorted(set(sc))
    if not S: return [float('nan')] * 3
    m = np.array([np.median(v[sc == s]) for s in S]); g = np.random.default_rng(SEED); d = [np.median(m[g.integers(len(S), size=len(S))]) for _ in range(n)]
    return [float(np.median(m)), *map(float, np.percentile(d, [2.5, 97.5]))]


def signature(q):
    """side minus tilt median: about -.21 if range was turned into axis depth with the makers' lens (side -1.09, tilt -.88), about 0 for every exact gamma"""
    k = q.get('by_kind', {}); return float(k['side']['median'] - k['tilt']['median']) if 'side' in k and 'tilt' in k else None


def boot(v, sc):
    """median of all values and a 95% range with whole scenes redrawn 10,000 times: X15's rng95 (seed 20261224)"""
    import lens
    return lens.rng95(v, sc) if len(v) else [float('nan')] * 3


# ---------------------------------------------------------------- MoGe's pinned loader
def moge_paths():
    tp = os.environ.get('MOGE_THIRD_PARTY') or f"{os.environ.get('VO', '/common/users/' + os.environ.get('USER', ''))}/code/third_party"
    return f'{tp}/moge_pinned', f'{tp}/utils3d_moge_pinned'


def moge():
    if 'moge' not in G:
        sys.path[:0] = list(moge_paths())
        p = types.ModuleType('pipeline'); p.Sequential = p.Parallel = lambda *a, **k: None; p.Buffer = lambda *a, **k: None; sys.modules['pipeline'] = p
        from moge.test.dataloader import EvalDataLoaderPipeline
        from moge.utils.io import read_depth, write_depth
        try: import utils3d_moge as u3
        except ImportError: import utils3d as u3
        G['moge'] = dict(L=EvalDataLoaderPipeline, read=read_depth, write=write_depth, u3=u3)
    return G['moge']


def loader_settings(cfg, name='DIODE'):
    """width, height and the loader options of the set's entry in MoGe's benchmark file; 1024 x 768 and defaults without it"""
    W, H, opts, raw = (1024, 768, {}, None)
    if cfg != 'none':
        c = json.load(open(cfg)); e = c.get(name) or next((v for k, v in c.items() if isinstance(v, dict) and k.lower() == name.lower()), None); raw = e
        if e is not None:
            W, H = int(e['width']), int(e['height']); opts = {k: v for k, v in e.items() if k in DEPTH_KEYS}      # options that only read extra files (segmentation, normal, split ...) are not passed
    return W, H, opts, raw


def own_decode(path):
    """the PNG decoded without MoGe's code: 1..65534 log-spaced between near and far, 0 unknown, 65535 infinite, legacy 'unit' multiplied"""
    from PIL import Image
    im = Image.open(path); a = np.array(im).astype(np.float64); near, far = float(im.info['near']), float(im.info['far'])
    t = (a - 1) / 65533; d = near ** (1 - t) * far ** t
    if 'unit' in im.info: d = d * float(im.info['unit'])
    d[a == 0] = np.nan; d[a == 65535] = np.inf
    return d


def guard(d, hw, where):
    """DEPTH_GUARD (research_autonomy/code/DEPTH_GUARD.md): a truth map must have exactly its photo's size and one usable value; a bad map stops the run"""
    if 'depth_guard' not in sys.modules:
        for p in (os.path.join(HERE, '..', '..', 'code'), f"{os.environ.get('VO', '/common/users/' + os.environ.get('USER', ''))}/code/ra"):
            if os.path.exists(f'{p}/depth_guard.py'): sys.path.append(p); break
    import depth_guard
    return depth_guard.require(d, hw, 'truth', where)


def mapping(Kn, W0, H0, Ktn, Wt, Ht):
    """raw pixel (pixel-centre coordinates) -> the loader's target pixel: the loader's own rotation R (axis to the middle) and target lens"""
    u3 = moge()['u3']; d = u3.np.unproject_cv(np.array([[.5, .5]], 'f4'), np.array([1.], 'f4'), intrinsics=np.asarray(Kn, 'f4'))[0]
    R = u3.np.rotation_matrix_from_vectors(d, np.array([0, 0, 1], 'f4')).astype('f8'); Ki = np.linalg.inv(np.asarray(Kn, 'f8')); Kt = np.asarray(Ktn, 'f8')

    def f(p):
        uv = (p + .5) / [W0, H0]; ray = np.c_[uv, np.ones(len(p))] @ Ki.T @ R.T; q = ray @ Kt.T
        return q[:, :2] / q[:, 2:] * [Wt, Ht] - .5
    return f


def loader_read(L, idx, factor=None):
    """the pinned loader's output for one photo; factor multiplies the decoded map first (the copies of the controls)"""
    inst = L._load_instance(idx); inst = dict(inst)
    if factor is not None: inst['depth'] = (inst['depth'].astype(np.float64) * factor).astype(np.float32)
    q = L._process_instance(inst)
    if q.get('label_type') == 'invalid': return None
    d = q['depth'].numpy().astype(np.float64); m = q['depth_mask'].numpy() & np.isfinite(d) & (d > 0); img = (q['image'].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
    return dict(d=guard(np.where(m, d, 0.), img.shape[:2], f'loader {q["filename"]}').astype(np.float32), m=m, K=q['intrinsics'].numpy().astype(np.float64), img=img)


# ---------------------------------------------------------------- turn pairs (the decision)
def index_of(root):
    rel = [l.strip() for l in open(f'{root}/.index.txt') if l.strip()]
    return {os.path.basename(r): r for r in rel}


def turn_init(root, rel, depths, cfg):
    import cv2
    cv2.setNumThreads(1); m = moge(); W, H, opts, _ = loader_settings(cfg)
    names = sorted(rel); G.update(root=root, rel=rel, depths=depths, idx={n: i for i, n in enumerate(names)}, L={})
    for dep in depths:
        L = m['L'](root, W, H, **dict(opts, depth=dep)); L.filenames = [rel[n] for n in names]; G['L'][dep] = L


def turn_scan(job):
    """one scan: its photos' points, truth read raw and through the loader, then every decisive pair of the scan"""
    import cv2
    import lens
    names, prs = job; root, rel = G['root'], G['rel']; t0 = time.time(); cv2.setNumThreads(1)
    F = {n: lens.feats(f'{root}/{rel[n]}/image.jpg') for n in names}
    meta = {n: json.load(open(f'{root}/{rel[n]}/meta.json'))['intrinsics'] for n in names}
    fac = ray_factor(768, 1024)
    raw, ldr, dec = {}, {}, []
    for n in names:
        img = cv2.imread(f'{root}/{rel[n]}/image.jpg', cv2.IMREAD_GRAYSCALE)
        for dep in G['depths']:
            p = f'{root}/{rel[n]}/{dep}'; d = guard(own_decode(p), img.shape[:2], p); mo = moge()['read'](p).astype(np.float64)
            v = np.isfinite(d) & (d > 0); dec.append(bool(np.array_equal(v, np.isfinite(mo) & (mo > 0)) and np.allclose(d[v], mo[v], rtol=1e-5, atol=0)))
            raw[n, dep] = (d.astype(np.float32), v)
            L = G['L'][dep]; k = G['idx'][n]; assert L.filenames[k] == rel[n]
            copies = ('orig', 'plus', 'minus') if dep == G['depths'][0] else ('orig',)
            for c in copies:
                q = loader_read(L, k, {'orig': None, 'plus': fac, 'minus': 1 / fac}[c])
                if q is not None and not (c == 'orig' and dep == G['depths'][0]): q.pop('img')
                ldr[n, dep, c] = q
        ldr[n, 'img'] = img
    rows, pts = [], {}
    for p in prs:
        kind, a, b = p[:3]; r = dict(kind=kind, a=a, b=b, scene=a.split('_')[0], io=a.split('_')[2]); m, why = lens.match(F[a], F[b])
        if m: r.update(n_inl=int(m[3]), matches=int(m[4]), cells=int(m[5]))
        if why: rows.append(dict(r, why=why)); continue
        xa, xb = m[0], m[1]
        if len(xa) > CAP:
            keep = np.sort(np.random.default_rng(zlib.crc32(f'{a}|{b}'.encode())).permutation(len(xa))[:CAP]); xa, xb = xa[keep], xb[keep]
        pts[f'{a}|{b}|A'], pts[f'{a}|{b}|B'] = xa.astype('f4'), xb.astype('f4')
        x = lncos(xb) - lncos(xa); fits = {}
        for dep in G['depths']:
            (DA, vA), (DB, vB) = raw[a, dep], raw[b, dep]; FA = {'orig': 1., 'plus': fac, 'minus': 1 / fac, 's09': .9}
            for c in (('orig', 'plus', 'minus', 's09') if dep == G['depths'][0] else ('orig',)):
                sa, oa = sample(DA * FA[c], vA, xa); sb, ob = sample(DB * FA[c], vB, xb); fits[f'{dep}|raw|{c}'] = fit(x, sa, oa, sb, ob)
                if c == 'orig' and dep == G['depths'][0]:
                    for nm, lensv in (('L1321', META), ('L887', MAKERS)):
                        fits[f'{dep}|raw|{nm}'] = fit(lncos(xb, *lensv) - lncos(xa, *lensv), sa, oa, sb, ob)
            for c in (('orig', 'plus', 'minus') if dep == G['depths'][0] else ('orig',)):
                qa, qb = ldr[a, dep, c], ldr[b, dep, c]
                if qa is None or qb is None: fits[f'{dep}|ldr|{c}'] = dict(n=0, why='loader marked the photo invalid'); continue
                ha, wa = qa['d'].shape; ta = mapping(meta[a], 1024, 768, qa['K'], wa, ha)(xa); tb = mapping(meta[b], 1024, 768, qb['K'], wa, ha)(xb)
                sa, oa = sample(qa['d'], qa['m'], ta); sb, ob = sample(qb['d'], qb['m'], tb); fits[f'{dep}|ldr|{c}'] = fit(x, sa, oa, sb, ob)
                if c == 'orig' and dep == G['depths'][0]:
                    gi = cv2.cvtColor(qa['img'], cv2.COLOR_RGB2GRAY).astype('f8'); j = np.clip(np.rint(ta).astype(int), 0, [wa - 1, ha - 1]); g0 = ldr[a, 'img'].astype('f8')[np.rint(xa[:, 1]).astype(int).clip(0, 767), np.rint(xa[:, 0]).astype(int).clip(0, 1023)]
                    r['mapdiff'] = float(np.median(np.abs(gi[j[:, 1], j[:, 0]] - g0)))
        rows.append(dict(r, fits=fits))
    return rows, pts, dict(scan=names[0].split('_')[1], photos=len(names), pairs=len(prs), decode_agrees=int(sum(dec)), decode_checks=len(dec), seconds=time.time() - t0)


def judge_turn(rows, dep, planted, min_n, min_sc):
    out = {}; use = [r for r in rows if 'why' not in r]
    out['x15'] = dict(pairs=len(rows), usable=len(use), dropped=dict(collections.Counter(r['kind'] + ': ' + r['why'] for r in rows if 'why' in r)), kinds=dict(collections.Counter(r['kind'] for r in use)))
    for path in ('raw', 'ldr'):
        f = lambda r, c: r['fits'].get(f'{dep}|{path}|{c}')
        ok = [r for r in use if f(r, 'orig') and 'why' not in f(r, 'orig')]; g = np.array([f(r, 'orig')['gamma'] for r in ok]); sc = np.array([r['scene'] for r in ok])
        med, lo, hi = boot(g, sc); q = dict(n=len(ok), scenes=len(set(sc)), median=med, ci=[lo, hi], mark=mark(med, lo, hi, len(ok), len(set(sc)), min_n, min_sc))
        q['dropped'] = dict(collections.Counter(f(r, 'orig')['why'] for r in use if f(r, 'orig') and 'why' in f(r, 'orig')))
        q['by_scene'] = {s: dict(n=int((sc == s).sum()), median=float(np.median(g[sc == s]))) for s in sorted(set(sc))}
        for key, fn in (('by_kind', lambda r: r['kind']), ('by_io', lambda r: r['io'])):
            q[key] = {k: dict(n=len(v), median=float(np.median(v)), ci=boot(v, [r['scene'] for r in ok if fn(r) == k])[1:]) for k in sorted({fn(r) for r in ok}) for v in [[f(r, 'orig')['gamma'] for r in ok if fn(r) == k]]}
        q['median_of_scene_medians'] = boot_scene_medians(g, sc); q['side_minus_tilt'] = signature(q)
        q['intercept_by_kind'] = {k: float(np.median([f(r, 'orig')['a'] for r in ok if r['kind'] == k])) for k in sorted({r['kind'] for r in ok})}
        q['median_residual'] = float(np.median([f(r, 'orig')['res'] for r in ok])) if ok else None
        q['matches_with_truth'] = float(np.median([f(r, 'orig')['n'] for r in ok])) if ok else None
        if planted is not None: q['planted'] = planted; q['share_within_.1'] = float(np.mean(np.abs(g - planted) <= .1)) if len(g) else 0.
        if ok and f(ok[0], 'plus'):
            for c, tgt in (('plus', 1.), ('minus', -1.)):
                both = [r for r in ok if f(r, c) and 'why' not in f(r, c)]; sh = np.array([f(r, c)['gamma'] - f(r, 'orig')['gamma'] for r in both])
                q['copy_' + c] = dict(n=len(both), lost=len(ok) - len(both), median_shift=float(np.median(sh)) if len(sh) else None, share_right=float(np.mean(np.abs(sh - tgt) <= .1)) if len(sh) else 0.)
        if path == 'raw' and ok and f(ok[0], 's09'):
            both = [r for r in ok if 'why' not in f(r, 's09')]; sh = np.array([f(r, 's09')['gamma'] - f(r, 'orig')['gamma'] for r in both])
            q['blind_x0.9'] = dict(n=len(both), lost=len(ok) - len(both), share_unchanged=float(np.mean(np.abs(sh) <= .001)), max_abs_shift=float(np.abs(sh).max()) if len(sh) else None)
            for nm in ('L1321', 'L887'):
                v = [f(r, nm) for r in ok]; v = [(s['gamma'], r['scene']) for s, r in zip(v, ok) if s and 'gamma' in s]
                q['lens_' + nm] = boot([a for a, _ in v], [b for _, b in v]) if v else None
        out[path] = q
    a = {(r['a'], r['b']): r['fits'][f'{dep}|raw|orig']['gamma'] for r in use if 'why' not in r['fits'].get(f'{dep}|raw|orig', {'why': 1})}
    b = {(r['a'], r['b']): r['fits'][f'{dep}|ldr|orig']['gamma'] for r in use if 'why' not in r['fits'].get(f'{dep}|ldr|orig', {'why': 1})}
    d = np.array([b[k] - a[k] for k in a if k in b])
    out['raw_vs_loader'] = dict(n=len(d), median_diff=float(np.median(d)) if len(d) else None, median_abs_diff=float(np.median(np.abs(d))) if len(d) else None, share_within_02=float(np.mean(np.abs(d) <= .02)) if len(d) else None)
    md = [r['mapdiff'] for r in use if 'mapdiff' in r]; out['loader_mapping_grey_diff_median'] = float(np.median(md)) if md else None
    return out


def turn(root, names_p, cfg, outp, workers=4, depths=('depth.png',), min_n=100, min_sc=4):
    import lens
    t0, c0 = time.time(), cpu(); assert sha(os.path.join(X15_DIR, 'lens.py')) == LENS_SHA, 'X15 lens.py differs from its frozen copy'
    names = [l.strip() for l in open(names_p) if l.strip()]; rel = index_of(root); lost = [n for n in names if n not in rel]
    assert not lost, f'{len(lost)} names not in {root}/.index.txt'
    rel = {n: rel[n] for n in names}; W, H, opts, raw_cfg = loader_settings(cfg)
    print('X31 turn;', root, '; names', len(names), '; loader size', W, H, 'options', opts, '; config entry', raw_cfg, flush=True)
    for p in (__file__, os.path.join(X15_DIR, 'lens.py'), names_p, *(f'{a}/moge/test/dataloader.py' for a in moge_paths()[:1]), f'{moge_paths()[0]}/moge/utils/io.py') + ((cfg,) if cfg != 'none' else ()):
        print('sha256', sha(p), p, flush=True)
    P = [p for p in lens.pairs(names) if p[0] in ('side', 'tilt')]; print('decisive pairs', len(P), flush=True)
    by = collections.defaultdict(list)
    for n in names: by[n.split('_')[1]].append(n)
    jobs = [(sorted(by[s]), [p for p in P if p[1].split('_')[1] == s]) for s in sorted(by, key=lambda s: -len(by[s]))]
    rows, pts, info = [], {}, []
    with Pool(workers, initializer=turn_init, initargs=(root, rel, list(depths), cfg)) as po, open(outp.replace('.json', '_partial.jsonl'), 'w') as part:
        for rr, pp, ii in po.imap_unordered(turn_scan, jobs):
            rows += rr; pts.update(pp); info.append(ii); print('scan', ii, flush=True); part.write(''.join(json.dumps(r) + '\n' for r in rr)); part.flush()
    rows.sort(key=lambda r: (r['a'], r['b']))
    J = {dep: judge_turn(rows, dep, planted, min_n, min_sc) for dep, planted in zip(depths, [None] * len(depths))}
    res = dict(root=root, names=len(names), pairs=len(P), loader=dict(width=W, height=H, options=opts, entry=raw_cfg), depths=list(depths), judge=J, scans=info,
               decode_agrees=sum(i['decode_agrees'] for i in info), decode_checks=sum(i['decode_checks'] for i in info), cpu_seconds=cpu() - c0, wall_seconds=time.time() - t0, rows=rows)
    json.dump(res, open(outp, 'w')); np.savez_compressed(outp.replace('.json', '_points.npz'), **pts)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float), flush=True); print('sha256 of the output', sha(outp), flush=True)
    return res


def verdict(res, made):
    """the mark of the loader reader (the scored truth), if the gate and every control pass; the raw reader is printed beside it (RULES section 3)"""
    J = res['judge']['depth.png']; c = J['ldr']; r = J['raw']; rl = J['raw_vs_loader']
    checks = dict(made_up=made, copies=all(J[p].get('copy_' + s, {}).get('share_right', 0) >= .95 for p in ('raw', 'ldr') for s in ('plus', 'minus')),
                  blind=J['raw'].get('blind_x0.9', {}).get('share_unchanged', 0) >= .95)
    v = c['mark'] if all(checks.values()) else 'UNCLEAR (a control failed: ' + ', '.join(k for k, x in checks.items() if not x) + ')'
    sig = c.get('side_minus_tilt'); k = c.get('by_kind', {})
    if sig is not None and sig <= -.15: mech = "by-kind signature of range turned into axis depth with the makers' lens (side - tilt <= -.15)"
    elif v == 'MISCODED' and sig is not None and abs(sig) <= .1 and all(-1.1 <= k[x]['median'] <= -.9 for x in ('side', 'tilt')): mech = 'wrong-way conversion (both kinds in [-1.1, -.9], side - tilt within .1)'
    elif v == 'MISCODED': mech = 'MISCODED, mechanism not identified by the by-kind rule'
    else: mech = None
    bad = rl['n'] == 0 or rl['median_abs_diff'] > .05 or rl['share_within_02'] < .9
    fault = ('the loader changes gamma (per pair: median |diff| > .05 or under 90% within .02)' if bad else
             ('marks differ at a boundary; per pair the readers agree' if r['mark'] != c['mark'] else 'none: raw and loader agree'))
    return dict(verdict=v, loader_mark=c['mark'], raw_mark=r['mark'], checks=checks, mechanism=mech, side_minus_tilt=sig, fault_located=fault)


# ---------------------------------------------------------------- made-up scans (gate before the real truth is opened)
def made_scan(a):
    import cv2
    import lens
    out, scan, names, ppd = a; cv2.setNumThreads(1); m = moge(); P = lens.pano(int(scan), ppd); g = np.random.default_rng(int(scan) + 31)
    lo = -np.array([g.uniform(2, 5), g.uniform(1, 2), g.uniform(2, 5)]); hi = np.array([g.uniform(2, 5), g.uniform(1.2, 1.8), g.uniform(2, 5)])     # a box room around the scanner, y down
    u, v = np.meshgrid(np.arange(1024, dtype='f8'), np.arange(768, dtype='f8')); xd, yd = (u - CX) / FX, (v - CY) / FY
    for case, (k1, *deps) in MADE_CASES.items():
        s = 1 + k1 * (xd ** 2 + yd ** 2); xu, yu = xd * s, yd * s; q2 = 1 + xu ** 2 + yu ** 2; gn = np.random.default_rng(int(scan) + 7)
        for n in names:
            _, _, y, t = lens.parse(n); dw = np.stack([xu, yu, np.ones_like(xu)], -1) @ lens.turn(-y, t - 20).T
            az, up = np.degrees(np.arctan2(dw[..., 0], dw[..., 2])), np.degrees(np.arctan2(-dw[..., 1], np.hypot(dw[..., 0], dw[..., 2])))
            pp = P.shape[1] / 360; im = cv2.remap(P, ((az % 360) * pp).astype('f4'), ((90 - up) * pp).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            im = np.clip(im.astype('f4') * gn.uniform(.85, 1.15) + gn.normal(0, 4, (768, 1024, 1)), 0, 255).astype('u1')
            nrm = np.sqrt(q2); dh = dw / nrm[..., None]
            with np.errstate(divide='ignore', invalid='ignore'):
                tt = np.min([np.where(dh[..., i] > 1e-12, hi[i] / dh[..., i], np.where(dh[..., i] < -1e-12, lo[i] / dh[..., i], np.inf)) for i in range(3)], 0)
            z = tt / nrm; noise = np.exp(gn.normal(0, .001, z.shape))                                  # axis depth along the (distorted) ray
            d = f'{out}/{case}/{rel_of(n)}'; os.makedirs(d, exist_ok=True); cv2.imwrite(f'{d}/image.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            json.dump(dict(intrinsics=STORED_META), open(f'{d}/meta.json', 'w'))
            for dep, gam in deps:
                f = np.sqrt(q2 / (1 + ((u - CX) / MAKERS[0]) ** 2 + ((v - CY) / MAKERS[1]) ** 2)) if gam == 'makers' else q2 ** (gam / 2)    # 'makers': range turned into axis depth with the makers' lens
                m['write'](f'{d}/{dep}', (z * f * noise).astype(np.float32))
    return scan


def rel_of(n):
    sc, sn, io, _, _ = n.split('_'); return f'val/{io}/scene_{sc}/scan_{sn}/{n}'


def made(out, names_p, workers=3, ppd=26):
    names = [l.strip() for l in open(names_p) if l.strip()]; by = collections.defaultdict(list)
    for n in names: by[n.split('_')[1]].append(n)
    with Pool(workers) as po: done = po.map(made_scan, [(out, s, by[s], ppd) for s in MADE_SCANS if by[s]])
    keep = sorted(n for s in MADE_SCANS for n in by[s])
    for case in MADE_CASES: open(f'{out}/{case}/.index.txt', 'w').write('\n'.join(rel_of(n) for n in keep))
    open(f'{out}/names.txt', 'w').write('\n'.join(keep) + '\n'); print('made-up scans', done, len(keep), 'photos per case', flush=True); print('cpu seconds', cpu(), flush=True)
    return 0


def made_check(res_k0, res_k1p, res_k1m):
    """the gate (RULES section 5): every made-up case must come out right on both readers"""
    ok = {}
    for res, dep, gam, want in ((res_k0, 'depth.png', 0., 'AXIS'), (res_k0, 'depth_g1.png', 1., 'RAY'), (res_k0, 'depth_gm1.png', -1., 'MISCODED'), (res_k1p, 'depth.png', 0., 'AXIS'), (res_k1m, 'depth.png', 0., 'AXIS')):
        for path in ('raw', 'ldr'):
            q = res['judge'][dep][path]; g = np.array([r['fits'][f'{dep}|{path}|orig']['gamma'] for r in res['rows'] if 'why' not in r and 'why' not in r['fits'][f'{dep}|{path}|orig']])
            share = float(np.mean(np.abs(g - gam) <= .1)) if len(g) else 0.; sig = q.get('side_minus_tilt')
            ok[f'{os.path.basename(res["root"].rstrip("/"))} {dep} {path}'] = dict(mark=q['mark'], want=want, n=q['n'], share_within_01=share, side_minus_tilt=sig,
                                                                                passed=bool(q['mark'] == want and share >= .95 and q['n'] >= 50 and sig is not None and abs(sig) <= .1))
    for path in ('raw', 'ldr'):                                             # the makers'-lens plant must show its by-kind signature
        q = res_k0['judge']['depth_mk.png'][path]; sig = q.get('side_minus_tilt')
        ok[f'k0 depth_mk.png {path}'] = dict(mark=q['mark'], median=q['median'], n=q['n'], side_minus_tilt=sig, passed=bool(q['n'] >= 50 and sig is not None and sig <= -.15))
    J = res_k0['judge']['depth.png']
    for path in ('raw', 'ldr'):
        for c in ('plus', 'minus'):
            s_ = J[path].get('copy_' + c, {}).get('share_right', 0); ok[f'k0 copy {c} {path}'] = dict(share_right=s_, passed=bool(s_ >= .95))
    return ok, all(v['passed'] for v in ok.values())


# ---------------------------------------------------------------- plane rows (secondary; no vote on DIODE)
PG = np.round(np.arange(-2, 2.0001, .1), 4); PK1 = (-.1, -.05, 0., .05, .1); PER_SET = 30; PSIZE = {'HAMMER': (1664, 832), 'ETH3D': (2048, 1365), 'iBims-1': (640, 480)}
LOCKED = ('delivery_area', 'pipes', 'terrace')


def plane_gamma(D, valid, fx, fy, cx, cy):
    """gamma of one photo from its flat patches: windows of a fifth of the short side, half overlapping; a window counts if, at gamma -1, 0 or 1,
    a plane explains it (trimmed relative rms <= .004) on >= 95% valid pixels. 1/z of a plane is affine in the undistorted image coordinates;
    the summed squared relative miss over the counted windows is profiled over k1 in {-.1, -.05, 0, .05, .1}; gamma = its minimum on a .1 grid from -2 to 2, refined by a parabola."""
    H, W = D.shape; side = max(24, int(round(min(H, W) / 5))); step = side // 2; st = max(1, int(np.ceil(side / 20))); off = np.arange(st // 2, side, st)
    X, Y, S, wid = [], [], [], []
    for t in range(0, H - side + 1, step):
        for l in range(0, W - side + 1, step):
            ii, jj = np.meshgrid(t + off, l + off, indexing='ij'); v = valid[ii, jj]
            if v.mean() < .95: continue
            s = D[ii, jj][v]; x = (jj[v] - cx) / fx; y = (ii[v] - cy) / fy; best = None
            for gam in (-1., 0., 1.):
                z = s * (1 + x * x + y * y) ** (-gam / 2); A = z[:, None] * np.c_[x, y, np.ones_like(x)]; th = np.linalg.lstsq(A, np.ones_like(z), rcond=None)[0]; r = A @ th - 1
                a = np.abs(r); rms = float(np.sqrt(np.mean(a[a <= np.percentile(a, 90)] ** 2)))
                if best is None or rms < best[0]: best = (rms, a)
            if best[0] > .004: continue
            a = best[1]; inl = a <= max(3 * 1.4826 * np.median(a), .002)
            if inl.sum() < 20: continue
            X.append(x[inl]); Y.append(y[inl]); S.append(s[inl]); wid.append(len(X) - 1)
    if len(X) < 3: return dict(windows=len(X), why='under 3 flat windows')
    starts = np.r_[0, np.cumsum([len(x) for x in X])[:-1]]; x, y, s = np.concatenate(X), np.concatenate(Y), np.concatenate(S); cnt = np.array([len(v) for v in X], 'f8'); prof = []
    for k1 in PK1:
        f = 1 + k1 * (x * x + y * y); xu, yu = x * f, y * f; Z = s[:, None] * np.exp(-.5 * np.log1p(xu * xu + yu * yu)[:, None] * PG[None, :])
        Z2 = Z * Z; A = np.stack([np.add.reduceat(Z2 * c[:, None], starts, 0) for c in (xu * xu, xu * yu, xu, yu * yu, yu, np.ones_like(xu))], -1)
        b = np.stack([np.add.reduceat(Z * c[:, None], starts, 0) for c in (xu, yu, np.ones_like(xu))], -1)
        M = np.stack([A[..., 0], A[..., 1], A[..., 2], A[..., 1], A[..., 3], A[..., 4], A[..., 2], A[..., 4], A[..., 5]], -1).reshape(*A.shape[:2], 3, 3)
        sse = cnt[:, None] - np.einsum('wgi,wgi->wg', b, np.linalg.solve(M, b[..., None])[..., 0]); prof.append(sse.sum(0))
    prof = np.array(prof); P = prof.min(0); i = int(P.argmin()); k1 = PK1[int(prof[:, i].argmin())]
    if i in (0, len(PG) - 1): return dict(windows=len(X), why='minimum at the grid end', k1=k1)
    den = P[i - 1] - 2 * P[i] + P[i + 1]; g = float(PG[i] + (.1 * (P[i - 1] - P[i + 1]) / (2 * den) if den > 0 else 0.))
    return dict(windows=len(X), gamma=g, k1=k1)


def box_photo(h, w, fx, fy, cx, cy, gam, k1, rng):
    """a made-up photo for the plane check: axis depth of a box room seen by a turned camera, stored with gamma, 0.2% noise"""
    lo = -rng.uniform(1.5, 5, 3); hi = rng.uniform(1.5, 5, 3)
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_euler('yxz', [rng.uniform(0, 360), rng.uniform(-25, 25), rng.uniform(-5, 5)], degrees=True).as_matrix()
    u, v = np.meshgrid(np.arange(w, dtype='f8'), np.arange(h, dtype='f8')); xd, yd = (u - cx) / fx, (v - cy) / fy; f = 1 + k1 * (xd ** 2 + yd ** 2); xu, yu = xd * f, yd * f
    d = np.stack([xu, yu, np.ones_like(xu)], -1) @ R.T; n = np.linalg.norm(d, axis=-1); dh = d / n[..., None]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.min([np.where(dh[..., i] > 1e-12, hi[i] / dh[..., i], np.where(dh[..., i] < -1e-12, lo[i] / dh[..., i], np.inf)) for i in range(3)], 0)
    z = t / n; return z * (1 + xu ** 2 + yu ** 2) ** (gam / 2) * np.exp(rng.normal(0, .002, z.shape))


def planes_init(vo, cfg):
    """one pinned loader per set, at the set's size and options in MoGe's benchmark file (X22's sizes if the file lacks the set)"""
    m = moge(); G['vo'] = vo; G['PL'] = {}
    for s in ('HAMMER', 'ETH3D', 'iBims-1', 'DIODE'):
        W, H, opts, raw = loader_settings(cfg, s)
        if raw is None and s in PSIZE: W, H = PSIZE[s]
        G['PL'][s] = m['L'](f'{vo}/data/moge_eval/{s}', W, H, **opts)


def planes_one(job):
    s, i, place, k = job; L = G['PL'][s]; L.filenames = [i]; inst = L._load_instance(0); folder = f'{G["vo"]}/data/moge_eval/{s}/{i}'
    d = own_decode(f'{folder}/depth.png'); h, w = inst['image'].shape[:2]; d = guard(d, (h, w), folder); v = np.isfinite(d) & (d > 0); Kn = np.array(inst['intrinsics'], 'f8')
    K = (FX, FY, CX, CY) if s == 'DIODE' else (Kn[0, 0] * w, Kn[1, 1] * h, Kn[0, 2] * w - .5, Kn[1, 2] * h - .5)
    r = dict(set=s, id=i, place=place, h=h, w=w, raw=plane_gamma(np.where(v, d, 1.), v, *K)); fac = ray_factor(h, w, *K)
    for c, f in (('raw_plus', fac), ('raw_minus', 1 / fac)): r[c] = plane_gamma(np.where(v, d * f, 1.), v, *K)
    q = loader_read(L, 0)
    if q is None: r['ldr'] = dict(why='loader marked the photo invalid')
    else:
        ht, wt = q['d'].shape; Kt = q['K']; r['ldr'] = plane_gamma(np.where(q['m'], q['d'], 1.), q['m'], Kt[0, 0] * wt, Kt[1, 1] * ht, Kt[0, 2] * wt - .5, Kt[1, 2] * ht - .5)
    return r


def planes_made(job):
    s, h, w, K, gam, k1, seed = job; rng = np.random.default_rng(seed); d = box_photo(h, w, *K, gam, k1, rng)
    return dict(set=s, gamma=gam, k1=k1, fit=plane_gamma(d, np.ones_like(d, bool), *K))


def planes(vo, x22, names_p, cfg, outp, workers=4, real=None):
    t0, c0 = time.time(), cpu(); lst = json.load(open(x22)); names = [l.strip() for l in open(names_p) if l.strip()]
    for p in (__file__, x22, names_p): print('sha256', sha(p), p, flush=True)
    rel = index_of(f'{vo}/data/moge_eval/DIODE'); lst['DIODE'] = [[rel[n], n.split('_')[0]] for n in names]
    jobs, shapes = [], {}
    for s in ('HAMMER', 'ETH3D', 'iBims-1', 'DIODE'):
        print(s, 'loader', loader_settings(cfg, s), flush=True); v = lst[s]; assert not (s == 'ETH3D' and any(x in i for i, _ in v for x in LOCKED)), 'a closed ETH3D scene is in the list'
        pick = sorted(set(np.round(np.linspace(0, len(v) - 1, PER_SET)).astype(int).tolist())); jobs += [(s, v[k][0], v[k][1], k) for k in pick]
    with Pool(workers, initializer=planes_init, initargs=(vo, cfg)) as po: rows = po.map(planes_one, jobs, chunksize=2)
    made_jobs = []
    for s in ('HAMMER', 'ETH3D', 'iBims-1', 'DIODE'):
        r0 = next(r for r in rows if r['set'] == s); h, w = r0['h'], r0['w']
        Kn = np.array(json.load(open(f'{vo}/data/moge_eval/{s}/{r0["id"]}/meta.json'))['intrinsics'], 'f8')
        K = (FX, FY, CX, CY) if s == 'DIODE' else (Kn[0, 0] * w, Kn[1, 1] * h, Kn[0, 2] * w - .5, Kn[1, 2] * h - .5)
        made_jobs += [(s, h, w, K, gam, k1, 1000 * j + n) for j, (gam, k1) in enumerate(((-1., 0.), (0., 0.), (1., 0.), (0., .05))) for n in range(8)]
    with Pool(workers) as po: mrows = po.map(planes_made, made_jobs)
    J = {}
    for s in ('HAMMER', 'ETH3D', 'iBims-1', 'DIODE'):
        q = {}; M = [r for r in mrows if r['set'] == s]; mk = {}
        for gam, k1 in ((-1., 0.), (0., 0.), (1., 0.), (0., .05)):
            v = [r['fit'] for r in M if r['gamma'] == gam and r['k1'] == k1]; g = np.array([f['gamma'] for f in v if 'gamma' in f])
            mk[f'gamma {gam:+.0f} k1 {k1}'] = dict(usable=len(g), share_within_01=float(np.mean(np.abs(g - gam) <= .1)) if len(g) else 0., passed=bool(len(g) >= 6 and np.mean(np.abs(g - gam) <= .1) >= .9))
        q['made_up'] = mk; q['made_up_passed'] = all(v['passed'] for v in mk.values()); R = [r for r in rows if r['set'] == s]
        for path in ('raw', 'ldr'):
            ok = [r for r in R if 'gamma' in r[path]]; g = np.array([r[path]['gamma'] for r in ok]); pl = [r['place'] for r in ok]; med, lo, hi = boot(g, pl)
            q[path] = dict(photos=len(R), usable=len(ok), places=len(set(pl)), median=med, ci=[lo, hi], mark=mark(med, lo, hi, len(ok), len(set(pl)), 10, 3) if q['made_up_passed'] else 'NOT READ (made-up check failed)',
                           dropped=dict(collections.Counter(r[path].get('why', '') for r in R if 'gamma' not in r[path])), k1=dict(collections.Counter(r[path]['k1'] for r in ok)), windows=float(np.median([r[path]['windows'] for r in ok])) if ok else None)
        for c, tgt in (('raw_plus', 1.), ('raw_minus', -1.)):
            both = [r for r in R if 'gamma' in r['raw'] and 'gamma' in r[c]]; sh = np.array([r[c]['gamma'] - r['raw']['gamma'] for r in both])
            q['copy_' + c] = dict(n=len(both), share_right=float(np.mean(np.abs(sh - tgt) <= .1)) if len(sh) else 0.)
        q['row_mark'] = q['raw']['mark']                                     # the stored file's convention; the loader row is approximate for gamma != 0 when the axis is off-centre
        J[s] = q
    if real and os.path.exists(real):                                       # RULES 6: the DIODE plane row must agree with the DIODE turn result, or no plane row is used
        t = json.load(open(real))['judge']['depth.png']['ldr']; d = J['DIODE']['raw']
        agree = bool(np.isfinite(d['median']) and abs(d['median'] - t['median']) <= .2 and d['mark'] == t['mark'])
        J['validation'] = dict(turn_median=t['median'], turn_mark=t['mark'], plane_median=d['median'], plane_mark=d['mark'], agree=agree)
    else: J['validation'] = dict(agree=False, note='no turn result given')
    if not J['validation']['agree']:
        for x in ('HAMMER', 'ETH3D', 'iBims-1'): J[x]['row_mark'] = 'NOT VALIDATED (' + J[x]['row_mark'] + ')'
    res = dict(judge=J, rows=rows, made_rows=mrows, cpu_seconds=cpu() - c0, wall_seconds=time.time() - t0); json.dump(res, open(outp, 'w'), default=float)
    print(json.dumps(J, indent=1, default=float), flush=True); print('cpu seconds', res['cpu_seconds'], '; sha256 of the output', sha(outp), flush=True)
    return 0


# ---------------------------------------------------------------- unit tests (no files)
def selftest():
    rng = np.random.default_rng(1); n = 600; pa = np.c_[rng.uniform(5, 1018, n), rng.uniform(5, 762, n)]; pb = np.c_[rng.uniform(5, 1018, n), rng.uniform(5, 762, n)]
    r = rng.uniform(1, 9, n)
    for gam in (-1., 0., 1., .37):
        sa = r * np.exp(-(1 - gam) * -lncos(pa)); sb = r * np.exp(-(1 - gam) * -lncos(pb)) * np.exp(rng.normal(0, .002, n))
        f = fit(lncos(pb) - lncos(pa), sa, np.ones(n, bool), sb, np.ones(n, bool)); assert abs(f['gamma'] - gam) < .02 and 'why' not in f, (gam, f)
    y = 2 * np.arange(10.) + 1; y[3] = 100; assert abs(theil_sen(np.arange(10.), y) - 2) < 1e-12                        # robust to one outlier
    D = np.full((20, 30), 5.); D[10, 10] = 5.2; v = np.ones_like(D, bool); v[2, 2] = False
    s, ok = sample(D, v, np.array([[5., 5.], [10.2, 9.8], [2.4, 2.6], [0., 5.], [28.6, 18.4]]))
    assert ok.tolist() == [True, False, False, False, False] and s[0] == 5., (s, ok)                                    # 4% jump, invalid pixel, border
    assert mark(0, -.15, .15, 200, 6, 100, 4) == 'AXIS' and mark(0, -.25, .15, 200, 6, 100, 4) == 'UNCLEAR' and mark(1.05, .85, 1.15, 200, 6, 100, 4) == 'RAY'
    assert mark(-1., -1.5, -.5, 200, 6, 100, 4) == 'MISCODED' and mark(.5, .4, .6, 200, 6, 100, 4) == 'UNCLEAR' and mark(0, -.1, .1, 99, 6, 100, 4).startswith('UNCLEAR')
    f = ray_factor(768, 1024); assert abs(np.log(f).mean() - .0366) < .0005 and abs(np.log(f).max() - .1039) < .0005
    for gam, k1 in ((0., 0.), (1., 0.), (-1., 0.), (0., .05)):                                                         # plane estimator on made-up rooms, iBims-like lens
        g = [plane_gamma(d, np.ones_like(d, bool), 559.6, 558.1, 319.5, 239.5).get('gamma', 9) for d in (box_photo(480, 640, 559.6, 558.1, 319.5, 239.5, gam, k1, np.random.default_rng(j)) for j in range(4))]
        assert np.mean(np.abs(np.array(g) - gam) <= .1) >= .75, (gam, k1, g)
    print('selftest passed', flush=True); return 0


def main(argc: int, *argv: str) -> int:
    cmd = argv[1]
    if cmd == 'selftest': return selftest()
    if cmd == 'made': return made(argv[2], argv[3], int(argv[4]) if argc > 4 else 3, int(argv[5]) if argc > 5 else 26)
    if cmd == 'turn':
        deps = tuple(argv[7].split(',')) if argc > 7 else ('depth.png',)
        turn(argv[2], argv[3], argv[4], argv[5], int(argv[6]) if argc > 6 else 4, deps, int(argv[8]) if argc > 8 else 100, int(argv[9]) if argc > 9 else 4); return 0
    if cmd == 'planes': return planes(argv[2], argv[3], argv[4], argv[5], argv[6], int(argv[7]) if argc > 7 else 4, argv[8] if argc > 8 else None)
    if cmd == 'gate':                                                       # gate K0.json K1P.json K1M.json OUT.json: exit 0 only if every made-up case is right
        ok, passed = made_check(*(json.load(open(p)) for p in argv[2:5])); json.dump(dict(cases=ok, passed=passed), open(argv[5], 'w'), indent=1)
        print(json.dumps(ok, indent=1), '\nmade-up gate', 'PASSED' if passed else 'FAILED', flush=True); return 0 if passed else 8
    if cmd == 'verdict':                                                    # verdict REAL.json GATE.json OUT.json
        res, gate = json.load(open(argv[2])), json.load(open(argv[3])); v = verdict(res, bool(gate['passed'])); json.dump(v, open(argv[4], 'w'), indent=1)
        print(json.dumps(v, indent=1), flush=True); return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
