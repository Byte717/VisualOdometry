"""X31b: X31's frozen turn-pair method on the makers' own DIODE val files (<name>.png photo, <name>_depth.npy, <name>_depth_mask.npy).
Amendment: AMENDMENT_X31b.md (binding). axray.py is imported unchanged. CPU only, no download, no model. Every number is [E].
usage:
  python x31b.py made   OUT NAMES.txt                            axray.py's made-up k0 scans only (gamma 0, 1, -1 and the makers'-lens plant)
  python x31b.py npyfy MADE_ROOT OUT_ROOT                       made-up k0 scans of axray.py rewritten in the makers' layout (gate for the npy reader)
  python x31b.py turn ROOT NAMES.txt OUT.json [workers] [variants] [min pairs] [min scenes] [MOGE_DIODE_ROOT|none]
       ROOT holds the makers' photos and npy files (any folder depth); variants: comma-separated suffixes of _depth<v>.npy, '' first
  python x31b.py gate MADE.json OUT.json                         exit 0 only if every made-up truth file comes out right
  python x31b.py verdict REAL.json GATE.json OUT.json"""
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import axray as X  # noqa: E402  (frozen; it also puts X15's lens.py on the path and checks its hash in turn())

G = {}
MEASURED = (X.FX, X.FY)


def where(root, names):
    """name -> folder holding <name>.png and <name>_depth.npy"""
    want, out = set(names), {}
    for r, _, fs in os.walk(root):
        for f in fs:
            if f.endswith('_depth.npy') and f[:-10] in want: out[f[:-10]] = r
    return out


def read_npy(d, n, v=''):
    """the makers' depth as stored: (768, 1024, 1) float32 squeezed; valid = mask > 0, finite, > 0; DEPTH_GUARD on the photo's size"""
    a = np.load(f'{d}/{n}_depth{v}.npy').astype(np.float64); a = a[..., 0] if a.ndim == 3 else a
    m = np.load(f'{d}/{n}_depth_mask.npy') > 0; ok = m & np.isfinite(a) & (a > 0)
    X.guard(np.where(ok, a, 0.), (768, 1024), f'{d}/{n}_depth{v}.npy')
    return a, ok


# ---------------------------------------------------------------- phase 1: points, matches, the photos' own lens
def match_scan(job):
    import cv2
    import lens
    names, prs = job; cv2.setNumThreads(1); t0 = time.time(); F = {n: lens.feats(f'{G["dir"][n]}/{n}.png') for n in names}; rows, pts = [], {}
    for p in prs:
        kind, a, b = p[:3]; r = dict(kind=kind, a=a, b=b, scene=a.split('_')[0], io=a.split('_')[2]); m, why = lens.match(F[a], F[b])
        if m: r.update(n_inl=int(m[3]), matches=int(m[4]), cells=int(m[5]))
        if why: rows.append(dict(r, why=why)); continue
        r['free'] = lens.free(m[0], m[1], m[2])                              # X15's free fit: one f and the turn, no names used
        xa, xb = m[0], m[1]
        if len(xa) > X.CAP:
            keep = np.sort(np.random.default_rng(X.zlib.crc32(f'{a}|{b}'.encode())).permutation(len(xa))[:X.CAP]); xa, xb = xa[keep], xb[keep]
        pts[f'{a}|{b}|A'], pts[f'{a}|{b}|B'] = xa.astype('f4'), xb.astype('f4'); rows.append(r)
    return rows, pts, dict(scan=names[0].split('_')[1], photos=len(names), pairs=len(prs), seconds=time.time() - t0)


# ---------------------------------------------------------------- phase 2: truth at the matches, fits; photo identity and direct ratio against MoGe's copy
def fit_scan(job):
    import cv2
    names, rows, lensv = job; pts = G['pts']; V = G['variants']; fac = X.ray_factor(768, 1024, *lensv); D = {(n, v): read_npy(G['dir'][n], n, v) for n in names for v in V}
    photo = {}
    if G['moge']:
        for n in names:
          try:
            q = f'{G["moge"]}/{G["mrel"][n]}'; g1 = cv2.imread(f'{G["dir"][n]}/{n}.png', cv2.IMREAD_GRAYSCALE).astype('f8'); g2 = cv2.imread(f'{q}/image.jpg', cv2.IMREAD_GRAYSCALE).astype('f8')
            a, oka = D[n, V[0]]; b = X.own_decode(f'{q}/depth.png'); okb = np.isfinite(b) & (b > 0); k = oka & okb
            L = np.log(fac)[k]; r = np.log(a[k] / b[k]); e = np.quantile(L, np.linspace(0, 1, 21)); c, mr = [], []
            for lo, hi in zip(e[:-1], e[1:]):
                s = (L >= lo) & (L <= hi)
                if s.sum() >= 50: c.append(np.median(L[s])); mr.append(np.median(r[s]))
            sl = float(np.polyfit(c, mr, 1)[0]) if len(c) >= 5 else None
            photo[n] = dict(grey_diff=float(np.median(np.abs(g1 - g2))), common=int(k.sum()), only_npy=int((oka & ~okb).sum()), only_png=int((okb & ~oka).sum()),
                            ln_ratio_median=float(np.median(r)), ln_ratio_mad=float(np.median(np.abs(r - np.median(r)))), slope=sl)
          except Exception as ex:                                           # the comparison has no vote: an error is recorded, never fatal
            photo[n] = dict(error=repr(ex)[:200])
    out = []
    for r in rows:
        if 'why' in r: out.append(r); continue
        a, b = r['a'], r['b']; xa, xb = pts[f'{a}|{b}|A'].astype('f8'), pts[f'{a}|{b}|B'].astype('f8'); x = X.lncos(xb, *lensv) - X.lncos(xa, *lensv); fits = {}
        for v in V:
            (DA, vA), (DB, vB) = D[a, v], D[b, v]; FA = {'orig': 1., 'plus': fac, 'minus': 1 / fac, 's09': .9}
            for c in (('orig', 'plus', 'minus', 's09') if v == V[0] else ('orig',)):
                sa, oa = X.sample(DA * FA[c], vA, xa); sb, ob = X.sample(DB * FA[c], vB, xb); fits[f'npy{v}|raw|{c}'] = X.fit(x, sa, oa, sb, ob)
                if c == 'orig' and v == V[0]:
                    for nm, lv in (('measured', MEASURED), ('L1321', X.META), ('L887', X.MAKERS)):
                        fits[f'npy{v}|raw|{nm}'] = X.fit(X.lncos(xb, *lv) - X.lncos(xa, *lv), sa, oa, sb, ob)
        out.append(dict(r, fits=fits))
    return out, photo


def init(d, pts, variants, moge, mrel):
    G.update(dir=d, pts=pts, variants=variants, moge=moge, mrel=mrel)


def turn(root, names_p, outp, workers=4, variants=('',), min_n=100, min_sc=3, moge='none'):
    import lens
    t0, c0 = time.time(), X.cpu(); assert X.sha(os.path.join(X.X15_DIR, 'lens.py')) == X.LENS_SHA
    names = [l.strip() for l in open(names_p) if l.strip()]; d = where(root, names); lost = [n for n in names if n not in d]; assert not lost, f'{len(lost)} names missing under {root}'
    for p in (__file__, X.__file__, os.path.join(X.X15_DIR, 'lens.py'), names_p): print('sha256', X.sha(p), p, flush=True)
    dig = X.hashlib.sha256(''.join(f'{n} {X.sha(f"{d[n]}/{n}_depth{v}.npy")} {X.sha(f"{d[n]}/{n}_depth_mask.npy")} {X.sha(f"{d[n]}/{n}.png")}\n' for n in sorted(names) for v in variants).encode()).hexdigest()
    print('X31b turn;', root, '; names', len(names), '; variants', variants, '; sha256 of the per-file input hashes', dig, flush=True)
    mrel = X.index_of(moge) if moge != 'none' else {}
    P = [p for p in lens.pairs(names) if p[0] in ('side', 'tilt')]; print('decisive pairs', len(P), flush=True)
    by = collections.defaultdict(list)
    for n in names: by[n.split('_')[1]].append(n)
    jobs = [(sorted(by[s]), [p for p in P if p[1].split('_')[1] == s]) for s in sorted(by, key=lambda s: -len(by[s]))]
    rows, pts, info = [], {}, []
    with Pool(workers, initializer=init, initargs=(d, {}, list(variants), None, {})) as po:
        for rr, pp, ii in po.imap_unordered(match_scan, jobs): rows += rr; pts.update(pp); info.append(ii); print('matched', ii, flush=True)
    # the photos' own lens (AMENDMENT 3): measured lens unless the free fit differs by more than 2%
    fs = {k: [r['free'][0] for r in rows if 'free' in r and r['kind'] == k] for k in ('side', 'tilt')}; med = {k: float(np.median(v)) if v else None for k, v in fs.items()}
    use_measured = med['side'] is not None and med['tilt'] is not None and abs(med['side'] / X.FX - 1) <= .02 and abs(med['tilt'] / X.FY - 1) <= .02
    lensv = MEASURED if use_measured else (med['side'], med['tilt']); print('free-fit lens', med, '; lens used', lensv, flush=True)
    by_scan = collections.defaultdict(list)
    for r in rows: by_scan[r['a'].split('_')[1]].append(r)
    jobs2 = [(sorted(by[s]), by_scan[s], lensv) for s in sorted(by, key=lambda s: -len(by[s]))]; rows2, photo = [], {}
    with Pool(workers, initializer=init, initargs=(d, pts, list(variants), None if moge == 'none' else moge, mrel)) as po:
        for rr, ph in po.imap_unordered(fit_scan, jobs2): rows2 += rr; photo.update(ph)
    rows2.sort(key=lambda r: (r['a'], r['b']))
    J = {}
    for v in variants:
        j = X.judge_turn(rows2, f'npy{v}', None, min_n, min_sc); J[v or 'depth'] = dict(x15=j['x15'], raw=j['raw'])
    J['lens'] = dict(free_side=med['side'], free_tilt=med['tilt'], free_turn=float(np.median([r['free'][1] for r in rows if 'free' in r])) if fs['side'] else None, used=list(lensv), measured_used=bool(use_measured))
    q = J[variants[0] or 'depth']['raw']; ok = [r for r in rows2 if 'fits' in r and 'why' not in r['fits'][f'npy{variants[0]}|raw|orig']]
    for nm in ('measured', 'L1321', 'L887'):
        v = [(r['fits'][f'npy{variants[0]}|raw|{nm}']['gamma'], r['scene']) for r in ok if 'gamma' in r['fits'][f'npy{variants[0]}|raw|{nm}']]
        med_, lo, hi = X.boot([a for a, _ in v], [b for _, b in v]); q['lens_' + nm] = dict(median=med_, ci=[lo, hi], mark=X.mark(med_, lo, hi, len(v), len({b for _, b in v}), min_n, min_sc))
    errs = sum('error' in p for p in photo.values()); photo_ok = {n: p for n, p in photo.items() if 'error' not in p}
    if photo_ok:
        photo_all, photo = photo, photo_ok
        s = [p['slope'] for p in photo.values() if p['slope'] is not None]
        J['against_moge_png'] = dict(photos=len(photo), grey_diff_median=float(np.median([p['grey_diff'] for p in photo.values()])), grey_diff_max=float(max(p['grey_diff'] for p in photo.values())),
                                     ln_ratio_median=float(np.median([p['ln_ratio_median'] for p in photo.values()])), ln_ratio_mad_median=float(np.median([p['ln_ratio_mad'] for p in photo.values()])),
                                     slope_median=float(np.median(s)) if s else None, slope_share_within_05=float(np.mean(np.abs(np.array(s)) <= .05)) if s else None,
                                     slope_by_scene={sc: float(np.median([p['slope'] for n, p in photo.items() if n.startswith(sc) and p['slope'] is not None])) for sc in sorted({n[:5] for n in photo})},
                                     only_npy_median=float(np.median([p['only_npy'] for p in photo.values()])), only_png_median=float(np.median([p['only_png'] for p in photo.values()])), errors=errs)
        photo = photo_all
    elif errs: J['against_moge_png'] = dict(photos=len(photo), errors=errs)
    res = dict(root=root, names=len(names), pairs=len(P), variants=list(variants), input_digest=dig, judge=J, scans=info, photos=photo, cpu_seconds=X.cpu() - c0, wall_seconds=time.time() - t0, rows=rows2)
    json.dump(res, open(outp, 'w'), default=float); np.savez_compressed(outp.replace('.json', '_points.npz'), **pts)
    print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'photos')}, indent=1, default=float), flush=True); print('sha256 of the output', X.sha(outp), flush=True)
    return res


# ---------------------------------------------------------------- made-up gate in the makers' layout
def npyfy(made, out):
    """axray.py's made-up k0 scans (gamma 0, 1, -1, makers'-lens plant) rewritten as <name>.png + <name>_depth{,_g1,_gm1,_mk}.npy + mask"""
    import cv2
    rel = X.index_of(f'{made}/k0'); n = 0
    for name, r in rel.items():
        src = f'{made}/k0/{r}'; dst = f'{out}/{os.path.dirname(r)}'; os.makedirs(dst, exist_ok=True)
        cv2.imwrite(f'{dst}/{name}.png', cv2.imread(f'{src}/image.jpg')); mask = None
        for f, v in (('depth.png', ''), ('depth_g1.png', '_g1'), ('depth_gm1.png', '_gm1'), ('depth_mk.png', '_mk')):
            d = X.own_decode(f'{src}/{f}'); ok = np.isfinite(d) & (d > 0); mask = ok if mask is None else mask & ok
            np.save(f'{dst}/{name}_depth{v}.npy', np.where(ok, d, 0).astype(np.float32)[..., None])
        np.save(f'{dst}/{name}_depth_mask.npy', mask.astype(np.float32)); n += 1
    print('made-up photos in the makers\' layout', n, flush=True); return 0


def gate(res):
    ok = {}
    for v, gam, want in (('', 0., 'AXIS'), ('_g1', 1., 'RAY'), ('_gm1', -1., 'MISCODED')):
        q = res['judge'][v or 'depth']['raw']; g = np.array([r['fits'][f'npy{v}|raw|orig']['gamma'] for r in res['rows'] if 'fits' in r and 'why' not in r['fits'][f'npy{v}|raw|orig']])
        share = float(np.mean(np.abs(g - gam) <= .1)) if len(g) else 0.; sig = q.get('side_minus_tilt')
        ok[f'npy{v}'] = dict(mark=q['mark'], want=want, n=q['n'], share_within_01=share, side_minus_tilt=sig, passed=bool(q['mark'] == want and share >= .95 and q['n'] >= 50 and sig is not None and abs(sig) <= .1))
    q = res['judge']['_mk']['raw']; sig = q.get('side_minus_tilt'); ok['npy_mk'] = dict(mark=q['mark'], median=q['median'], n=q['n'], side_minus_tilt=sig, passed=bool(q['n'] >= 50 and sig is not None and sig <= -.15))
    q = res['judge']['depth']['raw']
    for c in ('plus', 'minus'): s = q.get('copy_' + c, {}).get('share_right', 0); ok[f'copy {c}'] = dict(share_right=s, passed=bool(s >= .95))
    ok['lens'] = dict(**res['judge']['lens'], passed=bool(res['judge']['lens']['measured_used']))
    return ok, all(v['passed'] for v in ok.values())


def verdict(res, made):
    q = res['judge']['depth']['raw']; checks = dict(made_up=made, copies=all(q.get('copy_' + s, {}).get('share_right', 0) >= .95 for s in ('plus', 'minus')), blind=q.get('blind_x0.9', {}).get('share_unchanged', 0) >= .95)
    v = q['mark'] if all(checks.values()) else 'UNCLEAR (a control failed: ' + ', '.join(k for k, x in checks.items() if not x) + ')'
    sig = q.get('side_minus_tilt'); k = q.get('by_kind', {})
    if sig is not None and sig <= -.15: mech = "by-kind signature of range turned into axis depth with the makers' lens (side - tilt <= -.15)"
    elif v == 'MISCODED' and sig is not None and abs(sig) <= .1 and all(-1.1 <= k[x]['median'] <= -.9 for x in ('side', 'tilt')): mech = 'wrong-way conversion'
    elif v == 'MISCODED': mech = 'MISCODED, mechanism not identified by the by-kind rule'
    else: mech = None
    a = res['judge'].get('against_moge_png', {}); cons = None
    if a.get('slope_median') is not None and np.isfinite(q['median']):
        cons = dict(expected_npy_gamma=.0008 + a['slope_median'], measured=q['median'], agree=bool(abs(q['median'] - (.0008 + a['slope_median'])) <= .1))
    return dict(verdict=v, mark=q['mark'], median=q['median'], ci=q['ci'], checks=checks, mechanism=mech, side_minus_tilt=sig, lens=res['judge']['lens'], against_moge_png=a, consistency=cons)


def main(argc: int, *argv: str) -> int:
    cmd = argv[1]
    if cmd == 'made':                                                       # made OUT NAMES.txt: axray.py's made-up scans, k0 only (gamma 0, 1, -1, makers'-lens plant)
        X.MADE_CASES = {'k0': X.MADE_CASES['k0']}; return X.made(argv[2], argv[3], 3, 26)
    if cmd == 'npyfy': return npyfy(argv[2], argv[3])
    if cmd == 'turn':
        turn(argv[2], argv[3], argv[4], int(argv[5]) if argc > 5 else 4, tuple(argv[6].split(',')) if argc > 6 else ('',), int(argv[7]) if argc > 7 else 100,
             int(argv[8]) if argc > 8 else 3, argv[9] if argc > 9 else 'none'); return 0
    if cmd == 'gate':
        ok, passed = gate(json.load(open(argv[2]))); json.dump(dict(cases=ok, passed=passed), open(argv[3], 'w'), indent=1, default=float)
        print(json.dumps(ok, indent=1, default=float), '\nmade-up gate (npy reader)', 'PASSED' if passed else 'FAILED', flush=True); return 0 if passed else 8
    if cmd == 'verdict':
        v = verdict(json.load(open(argv[2])), bool(json.load(open(argv[3]))['passed'])); json.dump(v, open(argv[4], 'w'), indent=1, default=float); print(json.dumps(v, indent=1, default=float), flush=True); return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
