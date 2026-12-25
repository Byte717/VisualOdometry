"""X23 step 0 (RULES.md section 1), CPU, no model run. Runs on the cluster, where X17's points are kept.
(a) Identity check on X17's stored points: per photo and setting (W36, L36; C36 and Lp described), the U-mode metric points are rebuilt at
    the stored truth pixels from the U depth and the U focal (rays through the image centre, as MoGe's solve assumes) and the K shift is
    solved on them with the true focal by MoGe's own solve_optimal_shift (x23_solve.identity_predict): D_pred. D_obs = d_K - d_U (median
    over the stored pixels; constant per photo, X17). The model's own mask at the stored pixels is used, as MoGe's solve uses it.
    R = drive-equal mean D_obs / drive-equal mean D_pred, 95% drive-bootstrap interval (10,000, seed 20261225), for W36 and L36, and the
    reading of the [.8, 1.2] rule on it. DESCRIPTION ONLY since review round 1 (R2): X17's stored points are the LiDAR truth pixels, which
    miss the top rows, while MoGe's K solve uses a 64 x 64 grid over the whole masked map; on synthetic maps where the identity holds exactly
    they gave R = 1.02 to 1.32 (review_r1/r1_tests.log; x23_selftest.py). The mark is applied in step 1 on the exact full-map repeat
    (x23_analyze.identity, records 'ident' of T and L). Also printed on 2011_09_26 alone and with each recording day left out.
(b) R4.A, description only: MoGe-2's own-focal error (ln f_pred / f_true, camera unknown) on full and half-angle (crop) photos, and the
    window error with the true camera on full, painted-border ('mask') and crop photos, per set (R4.A ran 'moge2' = moge-2-vitl, the
    model without normals; its painted-border arm was run with the true camera only).
usage: python x23_step0.py <X17 records.jsonl> <X17 points dir> <R4.A lens dir or moge2.jsonl> [--out step0.jsonl]
       on the cluster: $VO/results/x17/records.jsonl $VO/results/x17/points $VO/results/r4/lens"""
import collections
import glob
import json
import math
import os
import sys

import x23_paths

x23_paths.setup()
import numpy as np  # noqa: E402

import x23_analyze as XA  # noqa: E402
import x23_solve as XS  # noqa: E402

SETTINGS = ('W36', 'L36', 'C36', 'Lp'); MARKED = ('W36', 'L36')


def photo_rows(z, rec):
    """z: one X17 points file (dict-like); rec: {(setting, cam): record} of that photo. Returns one row per setting."""
    out = []
    for s in SETTINGS:
        f = s[0]; H, W = (int(v) for v in z[f'shape_{f}']); at = np.asarray(z[f'at_{f}']).astype(np.int64); x, y = at % W, at//W
        dU, dK = np.asarray(z[f'{s}_U'], np.float64), np.asarray(z[f'{s}_K'], np.float64); mU = np.asarray(z[f'{s}_U_mask'], bool)
        ok = np.isfinite(dU) & np.isfinite(dK) & (dU > 0) & (dK > 0); diff = dK[ok]-dU[ok]
        fu, ft = rec[s, 'U']['fov'], rec[s, 'K']['fov_true']; fU, fT = W/2/math.tan(math.radians(fu)/2), W/2/math.tan(math.radians(ft)/2)
        dp, n = XS.identity_predict(dU, x, y, (H, W), fU, fT, mask=mU & ok)
        out.append(dict(id=str(z['id']), scene=rec[s, 'U']['scene'], setting=s, D_obs=float(np.median(diff)), D_obs_spread=float(np.ptp(diff)), D_pred=dp, n=n,
                        fov_U=fu, fov_true=ft, f_ratio=fT/fU, D_eff=dp/(fT/fU-1) if abs(fT/fU-1) > 1e-9 else float('nan')))
    return out


def mark(R):
    """R: (estimate, lo, hi) of the ratio (the same rule as the mark in x23_analyze.identity_mark)."""
    return XA.identity_mark(R)


def verdict(Rs):
    """The [.8, 1.2] rule read on the stored points (description only, see the docstring)."""
    return XA.identity_verdict([mark(Rs[s]) for s in MARKED])


def identity(rows, say=print, title='all photos'):
    """rows: photo_rows of all photos. Returns (verdict, {setting: R})."""
    by = collections.defaultdict(dict)
    for r in rows:
        by[r['setting']][r['id']] = r
    ids = sorted(by['W36']); drives = [by['W36'][i]['scene'] for i in ids]; B = XA.Boot(drives); Rs = {}
    say(f'\n[{title}: {len(ids)} photos, {len(B.u)} drives]')
    for s in SETTINGS:
        D = np.array([by[s][i]['D_obs'] for i in ids]); P = np.array([by[s][i]['D_pred'] for i in ids]); Rs[s] = B.ratio(D, P)
        e = np.array([by[s][i]['D_eff'] for i in ids]); fr = np.array([by[s][i]['f_ratio'] for i in ids])
        say(f'  {s}{"" if s in MARKED else " (described)"}: D_obs {XA.fmt(B.ci(D))} m, D_pred {XA.fmt(B.ci(P))} m, R {XA.fmt(Rs[s], 3)}'
            + (f' -> {mark(Rs[s])} [.8, 1.2]' if s in MARKED else '') + f'; f_true/f_U {B.ci(fr)[0]:.3f}, D_eff (solve-weighted depth) {B.ci(e)[0]:.2f} m; points per photo, fewest {min(by[s][i]["n"] for i in ids)}')
    v = verdict(Rs); say(f'  reading of the [.8, 1.2] rule on the stored points (description only): {v}'); return v, Rs


def step0(rows, say=print):
    v, _ = identity(rows, say); days = {r['id']: r['scene'][:10] for r in rows}; out = dict(verdict=v, lodo={})
    if any(d == XA.DAY0 for d in days.values()):
        identity([r for r in rows if days[r['id']] == XA.DAY0], say, f'{XA.DAY0} alone (description)')
    for d in sorted(set(days.values())):
        sub = [r for r in rows if days[r['id']] != d]
        if len({r['scene'] for r in sub}) >= 2:
            out['lodo'][d] = identity(sub, say, f'recording day {d} left out')[0]
    out['changes_by_day'] = any(x != v for x in out['lodo'].values())
    say(f'\nSTEP 0 (a), description only: on the stored points the [.8, 1.2] rule reads "{v}"' + ('; with a day left out: ' + '; '.join(f'{d}: {x}' for d, x in out['lodo'].items()) if out['changes_by_day'] else ''))
    say('  (the stored points are the LiDAR truth pixels, which miss the top rows; this reading is biased upward and is not the mark. The mark'
        ' is applied in step 1 on the full map: x23_analyze.identity, records ident of T and L.)')
    return out


def r4a(path, say=print):
    """(b) R4.A description, per set."""
    p = path if path.endswith('.jsonl') else os.path.join(path, 'moge2.jsonl'); by = collections.defaultdict(dict)
    for r in map(json.loads, open(p)):
        if r['var'] != 'END':
            by[r['set'], r['id']][r['var'], r['reg']] = r
    lf = lambda a, b: math.log(math.tan(math.radians(b)/2)/math.tan(math.radians(a)/2))
    S = collections.defaultdict(list)
    for (s, i), v in by.items():
        if len(v) < 5 or any(x['e'] is None for x in v.values()):
            continue
        S[s].append((lf(v['full', 'U']['fov'], v['full', 'U']['fov_gt']), lf(v['crop', 'U']['fov'], v['crop', 'U']['fov_gt']), v['full', 'K']['e'], v['mask', 'K']['e'], v['crop', 'K']['e'], v['full', 'U']['e'], v['crop', 'U']['e']))
    say(f'\nSTEP 0 (b), R4.A ({os.path.basename(p)}: moge-2-vitl, no normals), description only. Means over the images of each set.')
    say('  set: images | own-focal error ln(f_pred/f_true), U: full, half-angle crop | window error e, K: full, painted border, crop | e, U: full, crop')
    M = {}
    for s in sorted(S):
        a = np.array(S[s]); M[s] = a.mean(0); say(f'  {s}: {len(a)} | {M[s][0]:+.3f}, {M[s][1]:+.3f} | {M[s][2]:+.3f}, {M[s][3]:+.3f}, {M[s][4]:+.3f} | {M[s][5]:+.3f}, {M[s][6]:+.3f}')
    if M:
        a = np.mean(list(M.values()), 0); say(f'  sets equal: {a[0]:+.3f}, {a[1]:+.3f} | {a[2]:+.3f}, {a[3]:+.3f}, {a[4]:+.3f} | {a[5]:+.3f}, {a[6]:+.3f}')
    say('  What step 1 adds: R4.A cut every photo to half its view angle in both directions and painted a border with the photo\'s mean colour;'
        ' it never kept the cut\'s frame with other side content, never cut one direction only, and its painted arm has no camera-free run.')
    return M


def main(argc: int, *argv: str) -> int:
    a = list(argv[1:]); out = None
    if '--out' in a:
        j = a.index('--out'); out = a[j+1]; del a[j:j+2]
    R = [json.loads(x) for x in open(a[0])]; rec = collections.defaultdict(dict)
    for r in R:
        rec[r['id']][r['setting'], r['cam']] = r
    files = sorted(glob.glob(f'{a[1]}/*.npz')); print(f'X23 step 0: {len(files)} X17 points files, {len(R)} X17 records'); assert len(files) == 40
    rows = []
    for f in files:
        z = np.load(f); rows += photo_rows(z, rec[str(z['id'])])
    if out:
        open(out, 'w').writelines(json.dumps(r)+'\n' for r in rows)
    step0(rows)
    if len(a) > 2:
        r4a(a[2])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
