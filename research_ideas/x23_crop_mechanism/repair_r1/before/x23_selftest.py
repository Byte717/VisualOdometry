"""X23 self-test, Mac CPU, synthetic data only, no weights, no cluster, nothing downloaded. Writes only selftest_out/ in this folder
(the dry runs' records and maps are deleted after they are checked; their printed output is kept in selftest_out/dry_<mode>.log). Exit code 0 only if every check passes.
  1 frames      x23_frames on a synthetic 375 x 1242 photo: shapes, pixel maps (against the loader's own warp), windows, ID = T bit for
                bit, HC area = L area (nearest row), tokens per pixel equal to T's, fills, padding, re-crop, a donor of another size
  2 solve       window solve on maps made from a known focal and shift (whole frame, windows, an off-centre axis); the whole-frame window
                against MoGe's own recover_focal_shift within G4's tolerances, U and K
  3 identity    step 0's predictor on a synthetic scene whose map is not exactly a pinhole view; the step 0 program on made-up X17 files
                (identity holds; a planted 1.5x mismatch: does not hold)
  4 analysis    marks and verdicts on planted shares: shape, content camera level, content scene level, not decided, no cut, rho
                shape-like / content-like / not decided, disagreement, day-dependent, failed gate; mark boundaries
  5 dry run     x23_run.py --dry-run with the fake model planted as shape, camera-level content and scene-level content: all gates hold
                and each planted answer comes out; the hard stop; the stored maps read back with require_saved; x23_analyze.py's CLI
usage: python x23_selftest.py [frames|solve|identity|analysis|dryrun ...]"""
import glob
import io
import json
import math
import os
import shutil
import sys
import time
import contextlib

import x23_paths

P = x23_paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import x23_analyze as XA  # noqa: E402
import x23_frames as XF  # noqa: E402
import x23_solve as XS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{HERE}/selftest_out'; RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok))); print(f'{"ok " if ok else "BAD"} {name}' + (f': {detail}' if detail else ''), flush=True)


def bilinear(img, x, y):
    """img sampled at continuous corner-convention coordinates (x, y) (pixel centre at +.5)."""
    a = img.astype(np.float64); H, W = a.shape[:2]; x, y = x-.5, y-.5; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x-x0, y-y0
    x0, y0 = np.clip(x0, 0, W-2), np.clip(y0, 0, H-2); w = lambda u: u[..., None]
    return a[y0, x0]*w((1-fx)*(1-fy))+a[y0, x0+1]*w(fx*(1-fy))+a[y0+1, x0]*w((1-fx)*fy)+a[y0+1, x0+1]*w(fx*fy)


def test_frames():
    L = XF.synthetic_loader(); q = XF.synthetic_instance(1); H, W = q['image'].shape[:2]
    dq = XF.synthetic_instance(2); dT = XF.x17.frames(dq, L)['T'][0]
    F = XF.build(q, L, dict(T=dT, id='synthetic/2', flag='same_day')); T, KT = F['T']['rgb'], F['T']['K']; x0, y0, ww, hh = F['_photo']['window']
    check('frames: every arm built', all(a in F for a in XF.ARMS), str([a for a in XF.ARMS if a not in F]))
    shp = {a: F[a]['rgb'].shape for a in XF.ARMS}; Lw = F['L']['rgb'].shape
    want = dict(T=(H, W, 3), L=(375, 750, 3), SW=(H, W, 3), MI=(H, W, 3), GR=(H, W, 3), ID=(H, W, 3), RC=(hh, ww, 3))
    check('frames: shapes', all(shp[a] == s for a, s in want.items()) and shp['HC'][1] == W and shp['P2'][1] == W and shp['P43'][1] == W, str(shp))
    check('frames: truth and pixel maps have each frame\'s size', all(F[a]['truth'].shape == shp[a][:2] and F[a]['pix2orig'].shape == shp[a][:2]+(2,) and F[a]['content'].shape == shp[a][:2] for a in XF.ARMS))
    # pixel map of T against the loader's own warp: T equals the photo sampled where its map points (smooth photo; Lanczos + bilinear)
    p = F['T']['pix2orig']; inside = (p[..., 0] > 3) & (p[..., 0] < W-3) & (p[..., 1] > 3) & (p[..., 1] < H-3); d = np.abs(bilinear(q['image'], p[..., 0], p[..., 1])-T.astype(np.float64))[inside]
    check('frames: T is the photo sampled at T\'s pixel map', np.median(d) < 2 and np.percentile(d, 99) < 8, f'median {np.median(d):.2f}, 99th percentile {np.percentile(d, 99):.2f} grey levels')
    pl = F['L']['pix2orig']; d = np.abs(bilinear(q['image'], pl[..., 0], pl[..., 1])-F['L']['rgb'].astype(np.float64))
    check('frames: L is the photo sampled at L\'s pixel map', np.median(d) < 2 and np.percentile(d, 99) < 8, f'median {np.median(d):.2f}, 99th percentile {np.percentile(d, 99):.2f}')
    mid = lambda n: [n//2] if n % 2 else [n//2-1, n//2]; c = p[np.ix_(mid(H), mid(W))].reshape(-1, 2).mean(0)
    check('frames: T\'s optical centre is the ray through the photo centre (the loader\'s turn)', np.allclose(c, [W/2, H/2], atol=.05), f'centre of T maps to {c.round(3)}, photo centre {(W/2, H/2)}')
    # L's window in T: L's rays equal T's rays at the matching T coordinates; the window is the rounded, centred span
    KL = F['L']['K']; s = KT[0, 0]/KL[0, 0]; yy, xx = np.mgrid[:375, :750]; tx = W/2+(xx+.5-375)*s; ty = H/2+(yy+.5-187.5)*KT[1, 1]/KL[1, 1]
    pT = np.stack([bilinear(p[..., :1], tx, ty)[..., 0], bilinear(p[..., 1:], tx, ty)[..., 0]], -1); dd = np.abs(pT-pl)[5:-5, 5:-5].max()
    check('frames: L\'s rays coincide with T\'s rays inside the window', dd < .02, f'largest difference {dd:.4f} photo pixels')
    span = 750*s; check('frames: window = L\'s view in T, centred, whole pixels', ww == W-2*round((W-span)/2) and x0 == (W-ww)//2 and abs(ww-span) <= 1 and hh == H, f'window {F["_photo"]["window"]}, L spans {span:.2f} T pixels')
    # fills
    side = XF.sides_mask((H, W), (x0, y0, ww, hh)); win = ~side
    check('frames: ID equals T bit for bit (same dtype)', F['ID']['rgb'].dtype == T.dtype and np.array_equal(F['ID']['rgb'], T))
    check('frames: SW = T in the window, the donor\'s T outside', np.array_equal(F['SW']['rgb'][win], T[win]) and np.array_equal(F['SW']['rgb'][side], dT[side]) and not np.array_equal(F['SW']['rgb'], T))
    mi = F['MI']['rgb']; check('frames: MI = T in the window, the window mirrored at its edges outside', np.array_equal(mi[win], T[win]) and np.array_equal(mi[:, x0-1], T[:, x0]) and np.array_equal(mi[:, x0-7], T[:, x0+6]) and np.array_equal(mi[:, x0+ww], T[:, x0+ww-1]) and np.array_equal(mi[:, W-1], T[:, 2*(x0+ww)-W]))
    gr = F['GR']['rgb']; nrm = (gr[side].reshape(-1, 3)/255-np.array([.485, .456, .406]))/np.array([.229, .224, .225])
    check('frames: GR = T in the window, the input mean outside (zero after normalisation)', gr.dtype == np.float32 and np.array_equal(gr[win], T[win].astype(np.float32)) and np.abs(nrm).max() < 1e-6, f'largest normalised side value {np.abs(nrm).max():.1e}')
    check('frames: content codes', [int((F[a]['content'] == k).sum()) for a, k in (('SW', XF.DONOR), ('MI', XF.MIRROR), ('GR', XF.CONST))] == [int(side.sum())]*3 and not F['T']['content'].any() and not F['ID']['content'].any())
    # HC, P2, P43, RC
    y0h, nh = F['HC']['rows']; aL = 375*750
    check('frames: HC = T\'s middle rows, full width, area nearest to L\'s', np.array_equal(F['HC']['rgb'], T[y0h:y0h+nh]) and abs(nh*W-aL) <= W/2 and abs(y0h-(H-nh-y0h)) <= 1, f'{nh} rows from row {y0h}: area {nh*W} against L {aL} (shape {W/nh:.2f}:1)')
    lnL, lnH = math.log(750/375)-math.log(W/H), math.log(W/nh)-math.log(W/H); check('frames: the two cuts move ln(shape) by about the same amount in opposite directions', abs(lnL+lnH) < .02, f'{lnL:+.3f} and {lnH:+.3f}')
    for a, asp in (('P2', 2.), ('P43', 4/3)):
        f = F[a]; t, b = f['pad']; Hp = f['rgb'].shape[0]
        check(f'frames: {a} = T padded by mirroring at top and bottom to width/height {asp:.3f}', np.array_equal(f['rgb'][t:t+H], T) and np.array_equal(f['rgb'][t-1], T[0]) and np.array_equal(f['rgb'][t+H], T[H-1]) and abs(Hp-W/asp) <= .5 and abs(t-b) <= 1 and f['K'][1, 2] == KT[1, 2]+t
              and np.allclose(f['pix2orig'][t:t+H], p, atol=1e-3), f'{Hp} rows, +{t} / +{b}, shape {W/Hp:.4f}')
    check('frames: RC = T cut to exactly L\'s window', np.array_equal(F['RC']['rgb'], T[y0:y0+hh, x0:x0+ww]) and np.allclose(F['RC']['pix2orig'], p[y0:y0+hh, x0:x0+ww]))
    tpp = {a: F[a]['tokens']/(shp[a][0]*shp[a][1]) for a in ('T', 'L', 'HC', 'RC')}; tT = 3600/(H*W)
    check('frames: same tokens per pixel as T for L, HC, RC (rounding of one token)', all(abs(tpp[a]-tT)*shp[a][0]*shp[a][1] <= .5 for a in tpp) and F['L']['tokens'] == round(3600*375*750/(H*W)), str({a: F[a]['tokens'] for a in ('T', 'L', 'HC', 'RC', 'P2', 'P43', 'SW')}))
    check('frames: the window of every frame holds the same T pixels', all(np.array_equal(F[a]['rgb'][F[a]['windows']['L'][1]:F[a]['windows']['L'][1]+hh, F[a]['windows']['L'][0]:F[a]['windows']['L'][0]+ww].astype(np.float32), T[y0:y0+hh, x0:x0+ww].astype(np.float32)) for a in ('SW', 'MI', 'GR', 'ID', 'P2', 'P43', 'RC')))
    # a donor of another camera (other day): resized to T's size, flagged
    oq = XF.synthetic_instance(3, (370, 1226), (707.0911865234375, 707.0911865234375, 601.8873291015625, 183.1104125976562)); oT = XF.x17.frames(oq, L)['T'][0]
    G = XF.build(q, L, dict(T=oT, id='synthetic/3', flag='other_day'))
    check('frames: a donor of another size is resampled to T\'s size and flagged', G['SW']['rgb'].shape == T.shape and G['SW']['donor_resized'] and G['SW']['donor_flag'] == 'other_day')
    E = [dict(scene='2011_09_26_drive_0001'), dict(scene='2011_09_29_drive_0071'), dict(scene='2011_09_26_drive_0001'), dict(scene='2011_09_26_drive_0002'), dict(scene='2011_09_29_drive_0071')]
    check('frames: SW donor rule (next in cohort order, same day, other drive; else another day, flagged)', [XF.donor_index(E, i) for i in range(5)] == [(3, 'same_day'), (2, 'other_day'), (3, 'same_day'), (0, 'same_day'), (0, 'other_day')])


def test_solve():
    hw = (375, 1242); K = np.array([[736., 0, 621], [0, 736., 187.5], [0, 0, 1]])
    for f, s, m in ((650., .3, 10.), (736., -.2, 4.), (820., .12, 25.)):       # z_net = depth / m - shift stays above 0, as in MoGe-2's maps
        Pm, M, d = XS.made_up_map(hw, f, s, m, mask_rows=20); mo = XS.moge_solve(Pm, M)
        for name, r in (('whole frame', (0, 0, 1242, 375)), ('L window', (244, 0, 754, 375)), ('HC rows', (0, 74, 1242, 226)), ('left part', (0, 40, 500, 300))):
            o = XS.window_solve(Pm, M, r, K, 721.54); k = XS.window_solve(Pm, M, r, K, 721.54, f)
            check(f'solve: focal {f:.0f} px, shift {s:+.1f}, {name}: focal and shift recovered', abs(o['f_px']/f-1) < 1e-4 and abs(o['shift']-s)*m < 2e-3 and abs(k['shift']-s)*m < 2e-3 and abs(o['v']-math.log(f/736)) < 1e-4,
                  f'f {o["f_px"]:.3f}, shift {o["shift"]:+.5f} (K {k["shift"]:+.5f}), v {o["v"]:+.5f}')
        full = XS.window_solve(Pm, M, (0, 0, 1242, 375), K, 721.54); fK = XS.moge_solve(Pm, M, XF.math.degrees(2*math.atan(621/f))); kf = XS.window_solve(Pm, M, (0, 0, 1242, 375), K, 721.54, f)
        a = abs(XS.fov_over(full['f_px'], 621)-mo['fov']); b = abs(full['shift']-mo['shift'])*m; c = abs(kf['shift']-fK['shift'])*m
        check(f'solve: whole-frame window = MoGe\'s recover_focal_shift (G4), focal {f:.0f}', a < .1 and b < .01 and c < .01, f'{a:.2e} degrees, U shift {b:.2e} m, K shift {c:.2e} m')
    # a noisy, not quite pinhole map: G4 tolerance still met, and MoGe's own infer path equals moge_solve
    rng = np.random.default_rng(5); Pm, M, d = XS.made_up_map(hw, 700., .5, 12.); Pm = Pm*(1+rng.normal(0, .02, Pm.shape)).astype(np.float32); mo = XS.moge_solve(Pm, M); full = XS.window_solve(Pm, M, (0, 0, 1242, 375), K, 721.54)
    check('solve: noisy map, whole-frame window = MoGe\'s own (G4)', abs(XS.fov_over(full['f_px'], 621)-mo['fov']) < .1 and abs(full['shift']-mo['shift'])*12 < .01, f'{abs(XS.fov_over(full["f_px"], 621)-mo["fov"]):.2e} degrees, shift {abs(full["shift"]-mo["shift"])*12:.2e} m')
    # off-centre optical axis (HC-like half-pixel and a large offset): rays from the true centre recover the focal
    for cy in (113.5, 150.):
        Kc = np.array([[736., 0, 621], [0, 736., cy], [0, 0, 1]]); Pm, M, d = XS.made_up_map((226, 1242), 690., .4, 9., centre=(621, cy)); o = XS.window_solve(Pm, M, (0, 0, 1242, 226), Kc, 721.54)
        check(f'solve: optical centre at row {cy} of 226 (not the frame centre): focal recovered', abs(o['f_px']/690-1) < 1e-4, f'{o["f_px"]:.3f}')
    e, n = XS.window_error(np.full(hw, 2.), np.where(np.arange(375)[:, None] % 3 == 0, 2*np.exp(-.1), 0)*np.ones(hw), (244, 0, 754, 375))
    check('solve: window error = median ln(pred/truth) on the window\'s truth pixels', abs(e-.1) < 1e-12 and n == 125*754, f'{e:.6f}, {n} pixels')


def test_identity():
    hw = (375, 1242); rng = np.random.default_rng(3); bad = []
    for f_U, f_true, s0, m in ((600., 721.5, .3, 9.), (650., 721.5, .1, 11.), (760., 721.5, .5, 7.)):
        Pm, M, d = XS.made_up_map(hw, f_U, s0, m, seed=int(f_U)); Pm[..., :2] *= (1+rng.normal(0, .03, Pm.shape[:2]+(1,))).astype(np.float32)
        u = XS.moge_solve(Pm, M); fov_t = math.degrees(2*math.atan(621/f_true)); k = XS.moge_solve(Pm, M, fov_t); D_obs = (k['shift']-u['shift'])*m
        dU = XS.depth_from(Pm, u['shift'], m); full = XS.identity_full(Pm, M, u['shift'], u['focal_n'], m, fov_t)
        pick = rng.random(hw) < .15; pick[:120] = False; y, x = np.nonzero(pick); sp, n = XS.identity_predict(dU[y, x], x, y, hw, u['f_px'], f_true)
        check(f'identity: U focal {u["f_px"]:.0f} px, true {f_true}: predicted metres added by K', abs(full/D_obs-1) < .1 and abs(sp/D_obs-1) < .25 and np.sign(D_obs) == np.sign(f_true/u['f_px']-1),
              f'D_obs {D_obs:+.3f} m, full map {full:+.3f} m (R {D_obs/full:.3f}), sparse stored-like pixels {sp:+.3f} m (R {D_obs/sp:.3f}), (f_true/f_U - 1) {f_true/u["f_px"]-1:+.3f}')
    # the step 0 program on made-up X17 files: one photo per drive of the real cohort list
    import x23_step0 as S0
    ent = json.load(open(f'{P["x17"]}/kitti40.json'))['domains']['kitti']['entries']
    for factor, want, top in ((1., 'identity holds', 0), (1.5, 'identity does not hold', 0), (1., None, 3)):
        rows = []
        for j, e in enumerate(ent):
            z, rec, gs = {'id': e['source']}, {}, {}
            for s, shp in (('W36', (375, 1242)), ('L36', (375, 750)), ('C36', (375, 750)), ('Lp', (375, 750))):
                f_true = 721.5 if s[0] != 'L' else 732.; f_U = f_true*math.exp(-.05-.25*(s[0] != 'W')+rng.normal(0, .03)); m = 8+rng.random()*4
                Pm, M, d = XS.made_up_map(shp, f_U, .2, m, seed=j); u = XS.moge_solve(Pm, M); fov_t = math.degrees(2*math.atan(shp[1]/2/f_true)); k = XS.moge_solve(Pm, M, fov_t)
                dU = XS.depth_from(Pm, u['shift'], m); dK = dU+(k['shift']-u['shift'])*m*factor
                if s[0] not in gs:                     # one set of truth pixels per frame (L36 and Lp share frame L, as in X17's files)
                    gs[s[0]] = np.zeros(shp, bool); r0 = shp[0]//top if top else 0; gs[s[0]][r0:] = rng.random((shp[0]-r0, shp[1])) < .15
                g = gs[s[0]]
                z |= {f'at_{s[0]}': np.flatnonzero(g), f'shape_{s[0]}': np.array(shp), f'{s}_U': dU[g].astype(np.float32), f'{s}_K': dK[g].astype(np.float32), f'{s}_U_mask': M[g]}
                rec[s, 'U'] = dict(fov=u['fov'], scene=e['scene']); rec[s, 'K'] = dict(fov_true=fov_t)
            rows += S0.photo_rows(z, rec)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            o = S0.step0(rows)
        line = [l.strip() for l in buf.getvalue().splitlines() if l.strip().startswith('L36')][0]
        if want is None:                               # description: truth pixels only below the top third (LiDAR-like) bias D_pred low
            print(f'    description: stored pixels only below the top third, identity exact on the full map: {line}; step 0 verdict "{o["verdict"]}"'); continue
        check(f'identity: step 0 program, planted D_obs = {factor} x the solve\'s shift, stored pixels over the whole frame: "{want}"', o['verdict'] == want, line)
    check('identity: step 0 marks', S0.verdict({'W36': (1, .85, 1.15), 'L36': (1, .81, 1.19)}) == 'identity holds' and S0.verdict({'W36': (1, .85, 1.15), 'L36': (1.5, 1.21, 1.8)}) == 'identity does not hold' and S0.verdict({'W36': (1, .75, 1.15), 'L36': (1, .9, 1.1)}) == 'not decided')


def planted(drives, days, rng, cut=-.2, SW=0., MI=0., GR=0., rho=-1., noise=.01, by_day=None):
    """Per-photo estimands with planted shares: v_F - v_T = share_F x cut_i + noise, v_HC - v_T(HC) = rho x cut_i + noise."""
    n = len(drives); E = {q: {} for q in ('v', 'lnm', 'eU', 'eK')}
    for q in E:
        base = rng.normal(0, .05, n); c = cut+rng.normal(0, noise, n); sh = dict(SW=np.full(n, SW), MI=np.full(n, MI), GR=np.full(n, GR))
        if by_day:
            for d, (k, val) in by_day.items():
                sh[k][np.asarray(days) == d] = val
        E[q]['T'] = base; E[q]['L'] = base+c; E[q]['ID'] = base; E[q]['RC'] = base+c+rng.normal(0, noise/5, n)
        for f in XF.FILLS:
            E[q][f] = base+sh[f]*c+rng.normal(0, noise, n)
        E[q]['P2'] = base+.3*c; E[q]['P43'] = base+.6*c; E[q]['T@HC'] = base+rng.normal(0, noise, n); E[q]['HC@HC'] = E[q]['T@HC']+rho*c+rng.normal(0, noise, n)
    E['v'] |= {'T@whole': E['v']['T'], 'P2@whole': E['v']['P2'], 'P43@whole': E['v']['P43']}
    return E


def test_analysis():
    ent = json.load(open(f'{P["x17"]}/kitti40.json'))['domains']['kitti']['entries']; drives = [e['scene'] for e in ent]; days = [e['scene'][:10] for e in ent]; ids = [e['source'] for e in ent]
    check('analysis: marks at their boundaries', [XA.mark(t) for t in ((.5, .31, .9), (.5, .3, .9), (.49, .4, .6), (.2, -.1, .34), (.2, -.1, .35), (.21, -.1, .3), (1.2, .9, 1.4), (-.1, -.3, .1))] == ['high', 'middle', 'middle', 'low', 'middle', 'middle', 'high', 'low'])
    check('analysis: verdict 2 boundaries', [XA.verdict2((-1, -2, -.5), r) for r in ((.3, -.49, .49), (.3, -.5, .4), (-.5, -.9, -.21), (-.5, -.9, -.2), (-.49, -.9, -.3))] == ['content-like', 'not decided', 'shape-like', 'not decided', 'not decided'])
    cases = [('shape', dict(SW=0., MI=0., GR=.4, rho=-1.), 'shape', 'shape-like', 'shape'),
             ('content, camera level', dict(SW=0., MI=1., GR=.8, rho=.05), 'content, camera level', 'content-like', 'content, camera level'),
             ('content, scene level', dict(SW=.95, MI=1., GR=1., rho=0.), 'content, scene level', 'content-like', 'content, scene level'),
             ('not decided (MI in the middle)', dict(SW=0., MI=.45, GR=.5, rho=0.), 'not decided', 'content-like', 'not decided'),
             ('not decided (GR low)', dict(SW=0., MI=1., GR=0., rho=0.), 'not decided', 'content-like', 'not decided'),
             ('no cut', dict(cut=0., SW=0., MI=1., GR=1., rho=0., noise=.02), 'no verdict: the interval of the cut effect holds 0', 'no verdict: the interval of the cut effect holds 0', 'no verdict: the interval of the cut effect holds 0'),
             ('rho not decided', dict(SW=0., MI=1., GR=1., rho=-.4), 'content, camera level', 'not decided', 'content, camera level'),
             ('disagreement', dict(SW=0., MI=1., GR=1., rho=-1.), 'content, camera level', 'shape-like', 'not decided: the two verdicts disagree'),
             ('day-dependent', dict(SW=0., MI=1., GR=1., rho=0., by_day={'2011_09_26': ('SW', 0.)} | {d: ('SW', 1.) for d in set(days) - {'2011_09_26'}}), 'not decided', 'content-like', 'day-dependent')]
    for name, kw, w1, w2, wa in cases:
        r = np.random.default_rng(7); E = planted(drives, days, r, **kw); buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            o = XA.run(E, ids, drives, days, True)
        check(f'analysis: planted {name}', o['v1'] == w1 and o['v2'] == w2 and o['answer'].startswith(wa), f'verdict 1 "{o["v1"]}", verdict 2 "{o["v2"]}", answer "{o["answer"]}"'+(f', shares {[round(x[0], 2) for x in o["all"]["v"]["share"].values()]}, rho {o["all"]["v"]["rho"][0]:+.2f}'))
    r = np.random.default_rng(7); E = planted(drives, days, r, SW=0., MI=1., GR=.8, rho=0.); buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        o = XA.run(E, ids, drives, days, False)
    check('analysis: a failed gate gives no verdict', o['answer'] == 'no verdict: a gate fails', o['answer'])
    out = buf.getvalue(); check('analysis: 2011_09_26 alone and every recording day left out are printed', f'{XA.DAY0} alone (31 photos)' in out and all(f'recording day {d} left out' in out for d in set(days)), f'{out.count("left out (")} days left out')
    B = XA.Boot(drives); x = np.arange(40, dtype=float); A = np.array([np.mean([x[i] for i in range(40) if drives[i] == d]) for d in sorted(set(drives))])
    check('analysis: drive-equal mean and the same 10,000 draws, seed 20261225', abs(B.mean(x)[0]-A.mean()) < 1e-12 and B.W.shape == (10001, 28) and np.array_equal(XA.Boot(drives).W, B.W) and np.allclose(B.W.sum(1), 1), f'estimate {B.mean(x)[0]:.4f} = {A.mean():.4f}')


def test_dryrun():
    import x23_run as XR
    want = dict(shape=('shape', 'shape-like'), camera=('content, camera level', 'content-like'), scene=('content, scene level', 'content-like'))
    for mode, (w1, w2) in want.items():
        d = f'{OUT}/dry_{mode}'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO(); t0 = time.time()
        with contextlib.redirect_stdout(buf):
            code, res = XR.dry_run(d, mode, 10)
        txt = buf.getvalue(); open(f'{OUT}/dry_{mode}.log', 'w').write(txt)
        R = XA.load(f'{d}/records.jsonl'); G = res['gates']
        check(f'dry run {mode}: every photo and arm recorded, exit 0, all gates hold', len(R) == 100 and len({(r['id'], r['arm']) for r in R}) == 100 and code == 0 and all(g for g, _ in G.values()),
              f'{len(R)} records, exit {code}, gates {[k for k, (g, _) in G.items() if not g] or "all hold"}, {time.time()-t0:.0f} s')
        check(f'dry run {mode}: planted answer', res['v1'] == w1 and res['v2'] == w2 and res['answer'] == w1, f'verdict 1 "{res["v1"]}", verdict 2 "{res["v2"]}", answer "{res["answer"]}"')
        n_maps = len(glob.glob(f'{d}/maps/*.npz')); ok = 'read back through depth_guard.require_saved' in txt
        check(f'dry run {mode}: 100 maps stored at half size (float16) and read back with require_saved', n_maps == 100 and ok and np.load(glob.glob(f'{d}/maps/*.npz')[0])['points_half'].dtype == np.float16, [l for l in txt.splitlines() if 'require_saved' in l][0] if ok else '')
        r0 = [r for r in R if r['arm'] == 'T'][0]; check(f'dry run {mode}: mask logits are the head\'s output (sigmoid equals the mask)', max(r['mask_check'] for r in R) < 1e-5 and max(r['frame']['rel_U'] for r in R) < 1e-5, f'largest {max(r["mask_check"] for r in R):.1e}; infer depth against (z + shift) m {max(r["frame"]["rel_U"] for r in R):.1e}')
        if mode == 'shape':
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                XA.main(4, 'x23_analyze.py', f'{d}/records.jsonl', '--x17', f'{d}/x17_reference.jsonl', '--expect', '10', '--json', f'{OUT}/dry_shape_analysis.json')
            j = json.load(open(f'{OUT}/dry_shape_analysis.json')); check('dry run: x23_analyze.py command line gives the same answer', j['answer'] == res['answer'] and all(g for g, _ in j['gates'].values()), j['answer'])
        shutil.rmtree(d)                               # keep the logs (selftest_out/dry_<mode>.log) only
    d = f'{OUT}/dry_stop'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code, _ = XR.dry_run(d, 'shape', 10, hard_stop=.5)
    R = [json.loads(x) for x in open(f'{d}/records.jsonl')]
    check('dry run: the hard stop ends the run (exit 3), writes STOPPED and no unfinished photo', code == 3 and R[-1].get('run') == 'STOPPED' and all(len([r for r in R if r.get('id') == i]) == 10 for i in {r.get('id') for r in R if 'arm' in r}), R[-1].get('reason', ''))
    shutil.rmtree(d)
    if P['cv2_standin']:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = XR.main(3, 'x23_run.py', 'no_cohort.json', f'{OUT}/never')
        check('run: a real run is refused while the OpenCV stand-in is active', code == 2 and not os.path.exists(f'{OUT}/never'), buf.getvalue().strip())


def main(argc: int, *argv: str) -> int:
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); want = set(argv[1:]) or {'frames', 'solve', 'identity', 'analysis', 'dryrun'}
    print(f'X23 self-test; OpenCV stand-in active: {P["cv2_standin"]}; torch {torch.__version__}; device for the dry run: {x23_paths.device()}')
    for k, f in (('frames', test_frames), ('solve', test_solve), ('identity', test_identity), ('analysis', test_analysis), ('dryrun', test_dryrun)):
        if k in want:
            print(f'\n--- {k}'); f()
    # bytecode of exactly the read-only modules X23 imports (other sessions may write bytecode of their own modules meanwhile)
    mine = [f'{P["ra"]}/__pycache__/{m}.cpython-*.pyc' for m in ('depth_guard', 'models', 'prep_mogeeval')]+[f'{P["x17"]}/__pycache__/*.pyc', f'{P["moge"]}/**/*.cpython-3[0-9][0-9]*.pyc', f'{P["utils3d"]}/**/*.cpython-3[0-9][0-9]*.pyc']
    new = [p for g in mine for p in glob.glob(g, recursive=True) if os.path.getmtime(p) >= t0]
    check('nothing written outside this folder (no new bytecode of the read-only modules X23 imports)', not new, str(new[:3]))
    bad = [n for n, ok in RESULTS if not ok]; print(f'\n{len(RESULTS)-len(bad)} of {len(RESULTS)} checks pass, {time.time()-t0:.0f} s' + (f'; FAILING: {bad}' if bad else ''))
    return 0 if not bad else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
