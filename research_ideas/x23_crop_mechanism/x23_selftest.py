"""X23 self-test, Mac CPU, synthetic data only, no weights, no cluster, nothing downloaded. Writes only selftest_out/ in this folder
(the dry runs' records and maps are deleted after they are checked; their printed output is kept in selftest_out/dry_<mode>.log). Exit code 0 only if every check passes.
  1 frames      x23_frames on a synthetic 375 x 1242 photo: shapes, pixel maps (against the loader's own warp), windows, ID = T bit for
                bit, HC area = L area (nearest row), tokens per pixel equal to T's, fills, padding, re-crop RC, RL (T resampled onto L's
                grid, G6), a donor of another size
  2 solve       window solve on maps made from a known focal and shift (whole frame, windows, an off-centre axis); the whole-frame window
                against MoGe's own recover_focal_shift, U and K
  3 identity    step 0's predictor on a synthetic scene whose map is not exactly a pinhole view; the step 0 program on made-up X17 files
                (its reading, description only since review round 1); the step-1 identity mark (x23_analyze.identity) on planted records
  4 analysis    marks and verdicts on planted shares: shape (rho -1 and rho near 0), content camera level, content scene level, not
                decided, no cut, verdict 2's labels (no label / opposite direction / not opposite; description only, no veto), day
                dependence by the R8 rule (three cases), failed gate; mark boundaries (two-sided 'low', review round 2 RC1); planted
                negative shares and GR high (not decided); the mechanisms' predicted rho and rho'
  5 dry run     x23_run.py --dry-run with the fake model planted as shape, camera-level content, scene-level content and two content-blind
                fakes (constant focal in MoGe's unit; aspect law in MoGe's unit): all gates hold and each planted answer comes out;
                review round 2's 'bottom rows' fake (camera-level content in both cuts): the answer is camera level, verdict 2 'opposite
                direction'; gates G2, G4 and G6 fail on records with planted faults; the hard stop leaves no map without a record and
                --verify runs; the stored maps read back with require_saved; x23_analyze.py's CLI; no output holds the old verdict-2 names.
                G2 in-job reference (team lead, 2026-12-24): every dry run writes the X17 reference lines (T36 and Lp, U and K per photo)
                and G2 holds; 12 passes per photo in the run log; no ID map, ID's line is input only; G2 fails on planted faults (T's
                'new' U .001 off on one photo, on any GPU; L's fov U .1 degree off on one photo; L's 'new' K .0006 off; a reference line
                missing); the reference lines repeat byte for byte in a second dry run; the forward swap is undone even when the reference
                call raises; the reference pass leaves nothing in X23's own passes; the reference passes count in the hard stop; the
                cross-GPU description prints with planted stored X17 records .0002 and .001 away and changes no gate
Repaired after review round 1 (review_r1/REVIEW.md) and review round 2 (review_r2/REVIEW.md), and changed for the G2 in-job reference; see
NOTES.md.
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
OUTS = []                                              # every captured output of x23_analyze / x23_run (searched for the old verdict-2 names)
OLD_V2 = ('aspect'+'-driven', 'content'+'-like', 'shape'+'-like')   # review round 2, RC2: never printed (split so that this log holds none)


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
    want = dict(T=(H, W, 3), L=(375, 750, 3), SW=(H, W, 3), MI=(H, W, 3), GR=(H, W, 3), ID=(H, W, 3), RC=(hh, ww, 3), RL=(375, 750, 3))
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
    # RL (G6, review round 1 R4): T resampled onto L's exact grid along L's rays; L's K, tokens, truth and pixel map; edge rows from T's edge
    rl = F['RL']; ref = bilinear(T, tx, ty); dr = np.abs(rl['rgb'].astype(np.float64)-ref)[3:-3]; dl = np.abs(rl['rgb'].astype(np.float64)-F['L']['rgb'].astype(np.float64))
    er = np.flatnonzero((rl['content'] == XF.MIRROR).any(1)); tyr = ty[:, 0]
    check('frames: RL = T sampled bilinearly at L\'s rays (L\'s K, tokens, truth, pixel map; float32)', rl['rgb'].dtype == np.float32 and dr.max() < 1e-3 and np.array_equal(rl['K'], KL) and rl['tokens'] == F['L']['tokens']
          and np.array_equal(rl['truth'], F['L']['truth']) and np.array_equal(rl['pix2orig'], pl) and rl['windows'] == F['L']['windows'], f'largest difference to an independent bilinear sample {dr.max():.1e} grey levels')
    check('frames: RL against the loader\'s own L (two resamplings of one photo along the same rays)', np.median(dl) < 2 and np.percentile(dl, 99) < 8, f'median {np.median(dl):.2f}, 99th percentile {np.percentile(dl, 99):.2f} grey levels')
    check('frames: RL\'s rows outside T (L spans about one T row more at top and bottom) take T\'s edge row', set(er.tolist()) == set(np.flatnonzero((tyr < .5) | (tyr > H-.5)).tolist()) and len(er) <= 4
          and np.allclose(rl['rgb'][0], bilinear(T, tx[:1], np.full_like(ty[:1], .5))[0], atol=1e-3), f'edge-filled rows {er.tolist()}; L spans {375*KT[1, 1]/KL[1, 1]:.2f} T rows')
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
    tpp = {a: F[a]['tokens']/(shp[a][0]*shp[a][1]) for a in ('T', 'L', 'HC', 'RC', 'RL')}; tT = 3600/(H*W)
    check('frames: same tokens per pixel as T for L, HC, RC, RL (rounding of one token)', all(abs(tpp[a]-tT)*shp[a][0]*shp[a][1] <= .5 for a in tpp) and F['L']['tokens'] == round(3600*375*750/(H*W)), str({a: F[a]['tokens'] for a in ('T', 'L', 'HC', 'RC', 'RL', 'P2', 'P43', 'SW')}))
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
        check(f'solve: whole-frame window = MoGe\'s recover_focal_shift, focal {f:.0f}', a < .1 and b < .01 and c < .01, f'{a:.2e} degrees, U shift {b:.2e} m, K shift {c:.2e} m')
    # a noisy, not quite pinhole map: G4 tolerance still met, and MoGe's own infer path equals moge_solve
    rng = np.random.default_rng(5); Pm, M, d = XS.made_up_map(hw, 700., .5, 12.); Pm = Pm*(1+rng.normal(0, .02, Pm.shape)).astype(np.float32); mo = XS.moge_solve(Pm, M); full = XS.window_solve(Pm, M, (0, 0, 1242, 375), K, 721.54)
    check('solve: noisy map, whole-frame window = MoGe\'s own', abs(XS.fov_over(full['f_px'], 621)-mo['fov']) < .1 and abs(full['shift']-mo['shift'])*12 < .01, f'{abs(XS.fov_over(full["f_px"], 621)-mo["fov"]):.2e} degrees, shift {abs(full["shift"]-mo["shift"])*12:.2e} m')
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
        check(f'identity: step 0 program (description only), planted D_obs = {factor} x the solve\'s shift, stored pixels over the whole frame, reads "{want}"', o['verdict'] == want, line)
    check('identity: the [.8, 1.2] rule', S0.verdict({'W36': (1, .85, 1.15), 'L36': (1, .81, 1.19)}) == 'identity holds' and S0.verdict({'W36': (1, .85, 1.15), 'L36': (1.5, 1.21, 1.8)}) == 'identity does not hold' and S0.verdict({'W36': (1, .75, 1.15), 'L36': (1, .9, 1.1)}) == 'not decided'
          and [XA.identity_mark(t) for t in ((1, .8, 1.2), (1, .79, 1.2), (.7, .6, .79), (1.3, 1.21, 1.4), (1.2, 1.2, 1.3))] == ['inside', 'neither', 'outside', 'outside', 'neither'])
    # the mark itself (review round 1, R2): step 1's records 'ident' of T and L, on the real cohort's drives and days
    drives = [e['scene'] for e in ent]; days = [e['scene'][:10] for e in ent]; ids = [e['source'] for e in ent]
    for name, fT, fL, sd, want in (('exact', 1., 1., .02, 'identity holds'), ('L off by 1.5', 1., 1.5, .02, 'identity does not hold'), ('wide', 1., 1., .6, 'not decided')):
        r = np.random.default_rng(4); by = {}
        for i in ids:
            pT, pL = .4+.1*r.random(), 2.+r.random()
            by[i] = dict(T=dict(ident=dict(D_pred=pT, D_obs=pT*fT*(1+r.normal(0, sd)))), L=dict(ident=dict(D_pred=pL, D_obs=pL*fL*(1+r.normal(0, sd)))))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            o = XA.identity(ids, by, drives, days)
        check(f'identity: step 1 mark on the full map, planted {name}: "{want}"', o['verdict'] == want and o['whole'] == want, f'R T {o["R"]["T"][0]:.3f} [{o["R"]["T"][1]:.3f}, {o["R"]["T"][2]:.3f}], L {o["R"]["L"][0]:.3f} [{o["R"]["L"][1]:.3f}, {o["R"]["L"][2]:.3f}]')


def planted(drives, days, rng, cut=-.2, SW=0., MI=0., GR=0., rho=-1., noise=.01, by_day=None):
    """Per-photo estimands with planted shares: v_F - v_T = share_F x cut_i + noise, v_HC - v_T(HC) = rho x cut_i + noise.
    by_day: {day: {fill: share}} overrides the shares on that day's photos."""
    n = len(drives); E = {q: {} for q in ('v', 'lnm', 'eU', 'eK')}
    for q in E:
        base = rng.normal(0, .05, n); c = cut+rng.normal(0, noise, n); sh = dict(SW=np.full(n, SW), MI=np.full(n, MI), GR=np.full(n, GR))
        for d, kv in (by_day or {}).items():
            for k, val in kv.items():
                sh[k][np.asarray(days) == d] = val
        E[q]['T'] = base; E[q]['L'] = base+c; E[q]['ID'] = base; E[q]['RC'] = base+c+rng.normal(0, noise/5, n); E[q]['RL'] = base+c+rng.normal(0, noise/5, n)
        for f in XF.FILLS:
            E[q][f] = base+sh[f]*c+rng.normal(0, noise, n)
        E[q]['P2'] = base+.3*c; E[q]['P43'] = base+.6*c; E[q]['T@HC'] = base+rng.normal(0, noise, n); E[q]['HC@HC'] = E[q]['T@HC']+rho*c+rng.normal(0, noise, n)
    E['v'] |= {'T@whole': E['v']['T'], 'P2@whole': E['v']['P2'], 'P43@whole': E['v']['P43']}
    return E


def size_arrays(n):
    """ln(f_true / half diagonal), ln(aspect), ln(width), ln(f_true) of T, L and HC on the 2011_09_26 camera, from X23's own frames."""
    F = XF.build(XF.synthetic_instance(1), XF.synthetic_loader()); z = {}
    for a in ('T', 'L', 'HC'):
        h, w = F[a]['rgb'].shape[:2]; f = F[a]['K'][0, 0]
        z |= {'g'+a: np.full(n, math.log(f/XA.half_diag((h, w)))), 'a'+a: np.full(n, math.log(w/h)), 'w'+a: np.full(n, math.log(w)), 'f'+a: np.full(n, math.log(f))}
    return z


def test_analysis():
    ent = json.load(open(f'{P["x17"]}/kitti40.json'))['domains']['kitti']['entries']; drives = [e['scene'] for e in ent]; days = [e['scene'][:10] for e in ent]; ids = [e['source'] for e in ent]
    check('analysis: marks at their boundaries', [XA.mark(t) for t in ((.5, .31, .9), (.5, .3, .9), (.49, .4, .6), (.2, -.1, .34), (.2, -.1, .35), (.21, -.1, .3), (1.2, .9, 1.4), (-.1, -.3, .1))] == ['high', 'middle', 'middle', 'low', 'middle', 'middle', 'high', 'low'])
    # review round 2, RC1: 'low' is two-sided (|share| <= .2, the whole CI inside (-.35, .35)); a share far below 0 is 'middle'
    mk = [((-.81, -.84, -.78), 'middle'), ((.1, -.3, .3), 'low'), ((.1, -.4, .3), 'middle'), ((-.2, -.34, .1), 'low'), ((-.2, -.35, .1), 'middle'), ((-.21, -.3, .1), 'middle'),
          ((-1.01, -1.04, -.98), 'middle'), ((0., -.36, .34), 'middle'), ((float('nan'),)*3, 'middle')]
    got = [XA.mark(t) for t, _ in mk]
    check('analysis: two-sided "low" (RC1): -.81 [-.84, -.78] middle, .1 [-.3, .3] low, .1 [-.4, .3] middle, and the lower boundary', got == [w for _, w in mk], str(list(zip([t for t, _ in mk], got))))
    NC, AD = XA.V2_NOT, XA.V2_OPP
    check('analysis: verdict 2 boundaries (review round 2, RC2: opposite direction / not opposite / no label)', [XA.verdict2((-1, -2, -.5), r) for r in ((.3, -.49, .49), (.06, .05, .07), (-.5, -.9, -.21), (-.5, -.9, -.2), (-.49, -.9, -.3), (-1., -1.1, -.9))] == [NC, NC, AD, NC, NC, AD]
          and XA.verdict2((-1, -2, .1), (-1., -1.1, -.9)) == "no label: the width cut's interval holds 0" and (NC, AD) == ('not opposite', 'opposite direction'))
    vals = {XA.verdict2((-1, -2, -.5), (r, r-w, r+w)) for r in np.linspace(-3, 3, 61) for w in (0., .1, .5, 2.)}
    check('analysis: verdict 2 gives only "opposite direction" or "not opposite" when D_W is away from 0 (never a cause name)', vals <= {AD, NC} and not any(w in v for v in vals for w in OLD_V2), str(sorted(vals)))
    ND = 'no verdict: the interval of the cut effect holds 0'
    cases = [('shape, v linear in ln(aspect) (rho -1)', dict(SW=0., MI=0., GR=.4, rho=-1.), 'shape', AD, 'shape'),
             ('shape, content-blind size prior (rho +.06; review B1)', dict(SW=0., MI=0., GR=0., rho=.06), 'shape', NC, 'shape'),
             ('content, camera level', dict(SW=0., MI=1., GR=.8, rho=.05), 'content, camera level', NC, 'content, camera level'),
             ('content, scene level', dict(SW=.95, MI=1., GR=1., rho=0.), 'content, scene level', NC, 'content, scene level'),
             ('not decided (MI in the middle)', dict(SW=0., MI=.45, GR=.5, rho=0.), 'not decided', NC, 'not decided'),
             ('not decided (GR low)', dict(SW=0., MI=1., GR=0., rho=0.), 'not decided', NC, 'not decided'),
             ('no cut', dict(cut=0., SW=0., MI=1., GR=1., rho=0., noise=.02), ND, "no label: the width cut's interval holds 0", ND),
             ('rho in the middle', dict(SW=0., MI=1., GR=1., rho=-.4), 'content, camera level', NC, 'content, camera level'),
             ('content + opposite direction: no veto (RC2), the answer is verdict 1\'s', dict(SW=0., MI=1., GR=1., rho=-1.), 'content, camera level', AD, 'content, camera level'),
             ('day-dependent (R8): whole set camera level, 2011_09_26 left out shape', dict(SW=0., MI=1., GR=1., rho=0., by_day={d: dict(MI=0., GR=0.) for d in set(days)-{'2011_09_26'}}), 'content, camera level', NC, 'day-dependent'),
             ('R8: whole set not decided, a subset decided: stays not decided', dict(SW=0., MI=1., GR=1., rho=0., by_day={d: dict(SW=1.) for d in set(days)-{'2011_09_26'}}), 'not decided', NC, 'not decided'),
             ('R8: whole set decided, a subset not decided: stands, the day is named', dict(SW=0., MI=1., GR=1., rho=0., by_day={d: dict(MI=.4) for d in set(days)-{'2011_09_26'}}), 'content, camera level', NC, 'content, camera level')]
    for name, kw, w1, w2, wa in cases:
        r = np.random.default_rng(7); E = planted(drives, days, r, **kw); buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            o = XA.run(E, ids, drives, days, True)
        OUTS.append(buf.getvalue()); extra = True
        if name.startswith('content + opposite'):
            extra = o['answer'] == 'content, camera level' and XA.V2_NOTE in buf.getvalue() and buf.getvalue().count(XA.V2_NOTE) == 1
        if name.startswith('R8: whole set decided'):
            extra = 'stands; leaving out 2011_09_26' in buf.getvalue() and o['lodo']['2011_09_26']['answer'] == 'not decided'
        if name.startswith('R8: whole set not decided'):
            extra = o['lodo']['2011_09_26']['answer'] == 'content, scene level'
        if name.startswith('day-dependent'):
            extra = o['lodo']['2011_09_26']['answer'] == 'shape'
        check(f'analysis: planted {name}', o['v1'] == w1 and o['v2'] == w2 and o['answer'].startswith(wa) and extra, f'verdict 1 "{o["v1"]}", verdict 2 "{o["v2"]}", answer "{o["answer"]}"'+(f', shares {[round(x[0], 2) for x in o["all"]["v"]["share"].values()]}, rho {o["all"]["v"]["rho"][0]:+.2f}; 2011_09_26 left out: "{o["lodo"]["2011_09_26"]["answer"]}"'))
    # review round 2, RC2: no veto and no switch that could turn one back on; verdict 2 is description only for every verdict-1 answer
    r = np.random.default_rng(7); E = planted(drives, days, r, SW=0., MI=1., GR=1., rho=-1.); buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        o = XA.run(E, ids, drives, days, True)
    OUTS.append(buf.getvalue()); v1s = ('content, camera level', 'content, scene level', 'shape', 'not decided', 'not decided: '+XA.GREY, ND)
    same = all(XA.answer({'v': {'v1': a, 'v2': b}}, True) == a for a in v1s for b in (AD, NC, "no label: the width cut's interval holds 0"))
    check('analysis: verdict 2 is description only (RC2): no V2_VETO, no disagree(); answer() returns verdict 1 for every verdict 2',
          not hasattr(XA, 'V2_VETO') and not hasattr(XA, 'disagree') and same and o['answer'] == 'content, camera level' and o['v2'] == AD and 'description only; it never changes the answer' in buf.getvalue(), o['answer'])
    # review round 2, B1 / RC1: planted negative shares and GR high (X17-like cut -.17, tight intervals): verdict 1 per the author's decision
    for name, kw, want in (('MI -.81, GR -.79, SW -.01', dict(MI=-.81, GR=-.79, SW=-.01), 'not decided'),
                           ('MI -1.01, GR +.81, SW -.01', dict(MI=-1.01, GR=.81, SW=-.01), 'not decided'),
                           ('SW -1.01, MI +.99, GR +1.01', dict(SW=-1.01, MI=.99, GR=1.01), 'not decided'),
                           ('GR +1.01, MI and SW 0', dict(GR=1.01, MI=0., SW=0.), 'not decided: '+XA.GREY),
                           ('MI, SW and GR 0', dict(GR=0., MI=0., SW=0.), 'shape')):
        r = np.random.default_rng(11); E = planted(drives, days, r, cut=-.17, rho=0., noise=.01, **kw); buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            o = XA.run(E, ids, drives, days, True)
        OUTS.append(buf.getvalue()); sh = o['all']['v']['share']; mk = o['all']['v']['mark']
        tight = all(sh[f][2]-sh[f][1] < .1 for f in XF.FILLS)
        extra = ('grey sides move the guess as far as the cut does (MI and SW low, GR high)' in buf.getvalue() and f'ANSWER: not decided: {XA.GREY}' in buf.getvalue()) if 'GR +1.01, MI' in name else True
        check(f'analysis: planted {name} (RC1): "{want}"', o['v1'] == want and o['answer'] == want and tight and extra,
              f'verdict 1 "{o["v1"]}", answer "{o["answer"]}"; ' + '; '.join(f'{f} {XA.fmt(sh[f], 2)} {mk[f]}' for f in XF.FILLS))
    r = np.random.default_rng(7); E = planted(drives, days, r, SW=0., MI=1., GR=.8, rho=0.); buf = io.StringIO(); other = np.isin(days, ['2011_09_28', '2011_09_29'])
    with contextlib.redirect_stdout(buf):
        o = XA.run(E, ids, drives, days, False, sw_other=other)
    check('analysis: a failed gate gives no verdict', o['answer'] == 'no verdict: a gate fails', o['answer'])
    out = buf.getvalue(); OUTS.append(out); check('analysis: 2011_09_26 alone, every recording day left out, and the set without other-day SW donors are printed', f'{XA.DAY0} alone (31 photos)' in out and all(f'recording day {d} left out' in out for d in set(days))
                                and 'without the 4 photos whose SW donor is from another day (36 photos)' in out, f'{out.count("left out (")} days left out')
    B = XA.Boot(drives); x = np.arange(40, dtype=float); A = np.array([np.mean([x[i] for i in range(40) if drives[i] == d]) for d in sorted(set(drives))])
    check('analysis: drive-equal mean and the same 10,000 draws, seed 20261225', abs(B.mean(x)[0]-A.mean()) < 1e-12 and B.W.shape == (10001, 28) and np.array_equal(XA.Boot(drives).W, B.W) and np.allclose(B.W.sum(1), 1), f'estimate {B.mean(x)[0]:.4f} = {A.mean():.4f}')
    # the mechanisms' predictions on the 2011_09_26 camera with X17's cut (-.16): the reviews' numbers (round 1 R1; round 2 RC2's labels, with
    # 'v linear in ln(aspect)' -1.00 | +.69 and 'content in the sides only' 0 | +.10; the constant focal is not defined in g)
    z = size_arrays(40); Pd = XA.predictions(z, B, np.full(40, -.16)); g = {k.split(' (')[0]: v for k, v in Pd.items()}
    want = {"aspect law in MoGe's unit": (1.90, -1.00), 'v linear in ln(aspect)': (-1.00, .69), 'content in the sides only': (0., .10), 'focal proportional to the frame width': (0., -.40), "constant focal in MoGe's unit": (.06, 'nan')}
    ok = list(g) == list(want) and all(abs(g[k][0]-a) < .05 and (math.isnan(g[k][1]) if b == 'nan' else abs(g[k][1]-b) < .02) for k, (a, b) in want.items())
    check('analysis: predicted rho (v) and rho\' (g) on the 2011_09_26 camera match the reviews\' (RC2 labels and order)', ok, '; '.join(f'{k} {a:+.2f} | {b:+.2f}' for k, (a, b) in g.items()))


def gate_faults(d, R):
    """Gates G2, G4 and G6 on dry-run records with planted faults (review round 1: B3, B4; G2 as changed on 2026-12-24: X23's T and L against
    the in-job X17 reference, every photo, any GPU). The cross-GPU description against planted stored X17 records (never a gate).
    R: the run's arm records."""
    import copy
    path = f'{d}/records.jsonl'; REF = XA.load_ref(path); runs = XA.load_runs(path)
    x17 = [json.loads(x) for x in open(f'{d}/x17_reference.jsonl')]; n = len({r['id'] for r in R})     # the dry run's stand-in for X17's stored records
    def G(recs, ref=REF, stored=x17, desc=None, out=None):
        ids, drives, days, by = XA.table(recs); buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            g = XA.gates(ids, by, ref, stored, expect=n, say=print, runs=runs, desc=desc)
        OUTS.append(buf.getvalue())
        if out is not None:
            out.append(buf.getvalue())
        return g
    others = lambda g, k: all(v for kk, (v, _) in g.items() if kk != k)
    base = G(R); check('gates on the dry-run records: all hold before any fault is planted', all(g for g, _ in base.values()), str([k for k, (g, _) in base.items() if not g]))
    sx = lambda r, k, v: r.__setitem__(k, v)
    for name, edit, gate, also in (("infer()'s fov 5 degrees off on T (X17's reference moved too)", lambda r: sx(r['infer'], 'fov_U', r['infer']['fov_U']+5.) if r['arm'] == 'T' else None, 'G4', 'G2'),
                                   ("infer()'s depth 20% off the window solve's on T (U)", lambda r: sx(r['frame'], 'rel_U', .2) if r['arm'] == 'T' else None, 'G4', ''),
                                   ("infer()'s K depth 0.2% off on one photo's T", lambda r: sx(r['frame'], 'rel_K', .002) if r['arm'] == 'T' and r['idx'] == 3 else None, 'G4', ''),
                                   ("RL's implied view .6 degree off on one photo", lambda r: sx(r['win']['L'], 'fov', r['win']['L']['fov']+.6) if r['arm'] == 'RL' and r['idx'] == 2 else None, 'G6', ''),
                                   ("RL's implied view .15 degree off on every photo", lambda r: sx(r['win']['L'], 'fov', r['win']['L']['fov']+.15) if r['arm'] == 'RL' else None, 'G6', '')):
        Rx = copy.deepcopy(R)
        for r in Rx:
            edit(r)
        ref = [x | (dict(fov=x['fov']+5.) if x['cam'] == 'U' and x['setting'] == 'T36' else {}) for x in REF] if also == 'G2' else REF     # the in-job reference moved too
        g = G(Rx, ref); check(f'gates: planted fault, {name}: {gate} fails, the others hold', not g[gate][0] and others(g, gate), g[gate][1][:150])
    Rx = copy.deepcopy(R)
    for r in Rx:
        if r['arm'] == 'RC':
            r['win']['L']['fov'] += 3.
    g = G(Rx); check('gates: RC is description only (3 degrees off: G6 still holds)', g['G6'][0], g['G6'][1][-90:])
    # G2 (team lead, 2026-12-24): needs no particular GPU; every photo must pass, on X17's A6000 and on ilab3's card alike (the A6000 branch is gone)
    for gpu in (XA.X17_GPU, 'NVIDIA RTX 4500 Ada Generation'):
        Rx = copy.deepcopy(R)
        for r in Rx:
            r['gpu'] = gpu
            if r['arm'] == 'T' and r['idx'] == 4:
                r['frame']['e_U'] += .001
        g = G(Rx); check(f'gates: G2 with X23\'s T \'new\' U .001 off on one photo, GPU {gpu}: fails (every photo, any GPU), the others hold', not g['G2'][0] and others(g, 'G2') and '1 of 10 photos fail' in g['G2'][1],
                         g['G2'][1][-150:])
    for name, edit, want in (("X23's L fov U .1 degree off on one photo", lambda r: sx(r['infer'], 'fov_U', r['infer']['fov_U']+.1) if r['arm'] == 'L' and r['idx'] == 2 else None, False),
                             ("X23's L 'new' K .0006 off on one photo", lambda r: sx(r['frame'], 'e_K', r['frame']['e_K']+.0006) if r['arm'] == 'L' and r['idx'] == 7 else None, False),
                             ("X23's L 'new' K .0004 off on one photo (inside .0005)", lambda r: sx(r['frame'], 'e_K', r['frame']['e_K']+.0004) if r['arm'] == 'L' and r['idx'] == 7 else None, True),
                             ("X23's T fov U .04 degree off on every photo (inside .05)", lambda r: sx(r['infer'], 'fov_U', r['infer']['fov_U']+.04) if r['arm'] == 'T' else None, True)):
        Rx = copy.deepcopy(R)
        for r in Rx:
            edit(r)
        g = G(Rx); check(f'gates: G2, {name}: {"holds" if want else "fails"}', g['G2'][0] == want and others(g, 'G2'), g['G2'][1][-150:])
    g = G(R, [x for x in REF if not (x['idx'] == 5 and x['setting'] == 'Lp' and x['cam'] == 'K')])
    check('gates: G2 with one in-job reference line missing (photo 5, Lp, K): fails', not g['G2'][0] and others(g, 'G2') and '1 pairs missing' in g['G2'][1], g['G2'][1][-70:])
    g = G(R, None); check('gates: G2 without the in-job reference lines: fails (not checked)', not g['G2'][0] and others(g, 'G2'), g['G2'][1])
    for k, dv, want in (('fov_U', .1, False), ('fov_K', 1., True)):
        Rx = copy.deepcopy(R)
        for r in Rx:
            if r['arm'] in ('T', 'L'):
                r['infer'][k] += dv
        g = G(Rx); check(f'gates: G2 judges infer()\'s fov in U only: every photo {dv} degree off in {k[-1]}: G2 {"holds" if want else "fails"}', g['G2'][0] == want, g['G2'][1][-70:])
    # the cross-GPU description (never a gate): stored X17 records planted .0002 and .001 away from the in-job reference
    for dv, beyond in ((.0002, 0), (.001, n)):
        st = [x | dict(new=x['new']+dv, fov=x['fov']+dv) for x in REF]; out = []; desc = {}; g = G(R, REF, st, desc, out); t = out[0]; cd = desc['cross_gpu']
        ok = (all(v for v, _ in g.values()) and 'cross-GPU description (a description, not a gate' in t and t.index('cross-GPU description') > t.index('G6 ')
              and all(abs(cd[q]['largest']-dv) < 1e-9 and abs(cd[q]['middle']-dv) < 1e-9 for q in ('fov U', 'new U', 'new K')) and cd['fov U']['photos_beyond'] == 0
              and cd['new U']['photos_beyond'] == beyond and cd['new K']['photos_beyond'] == beyond and cd['missing'] == 0 and f'largest {dv:.5f}' in t
              and 'torch' in desc['runs'] and 'CUDA' in desc['runs'] and 'tolerances, stated for reading only: 0.05 degree (fov U), 0.0005' in t)
        check(f'gates: cross-GPU description with stored X17 records {dv} away: printed under its own heading after the gates, with GPU, torch and CUDA; every gate holds; '
              f'{beyond} of {n} photos beyond .0005', ok, ' | '.join(l.strip() for l in desc['lines'][2:5]))


def bottom_fake(XR, kb=.12):
    """Review round 2's 'bottom rows' fake (ported from review_r2/r2_tests.py, not imported): the builder's 'camera' fake (focal x exp(-.12)
    when no side stripes are seen) and, in addition, focal x exp(+kb) when the near-road cue in the frame's bottom rows (period-5 stripes,
    central columns) is not seen. Both cues are content of the same camera: the width cut loses the side cue, the height cut (HC) loses the
    bottom-row cue, every other arm keeps it."""
    class BottomCue(XR.FakeMoGe):
        def __init__(self, mode, kappa=.12):
            super().__init__('camera', kappa)

        def forward(self, image, num_tokens):
            o = super().forward(image, num_tokens); img = image[0].float()*255; H, W = img.shape[1:]
            rows = img[1, int(.92*H):H-1, int(.38*W):int(.62*W)].cpu().numpy().astype(np.float64)
            seen = float(XR._amp(rows, [5.])[5.] > 15)
            o['points'] = o['points'].clone(); o['points'][..., :2] *= math.exp(-kb*(1-seen))      # xy / z = uv / f: focal x exp(kb) when unseen
            return o
    return BottomCue


def bottom_photo(orig):
    """The dry run's synthetic photo with period-5 stripes (green) in the bottom 15% of the rows, central half of the columns (review round 2)."""
    def f(k, cam, scene_period=None):
        q = orig(k, cam, scene_period); img = q['image'].copy(); H, W = img.shape[:2]; y, x = np.mgrid[:H, :W]
        sel = (y >= int(.85*H)) & (np.abs(x+.5-W/2) < .25*W); g = img[..., 1].astype(np.float64)
        g[sel] = 120+60*np.sin(2*np.pi*x[sel]/5.); img[..., 1] = np.clip(np.round(g), 0, 255).astype(np.uint8); q['image'] = img
        return q
    return f


def dry_bottom(XR):
    """Review round 2, B2: content at camera level in both cuts (side stripes and a bottom-row cue). Verdict 1 must say camera level and be the
    answer; verdict 2 says 'opposite direction' (rho -1), a pattern and not a cause, and must not change the answer."""
    op, of = XR.fake_photo, XR.FakeMoGe; XR.fake_photo = bottom_photo(op); XR.FakeMoGe = bottom_fake(XR)
    d = f'{OUT}/dry_bottom'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO(); t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            code, res = XR.dry_run(d, 'camera', 10)
    finally:
        XR.fake_photo, XR.FakeMoGe = op, of
    txt = buf.getvalue(); open(f'{OUT}/dry_bottom.log', 'w').write(txt); OUTS.append(txt); G = res['gates']; v = res['all']['v']
    check('dry run bottom (review round 2, B2: camera-level content in both cuts): all gates hold; answer "content, camera level"; verdict 2 "opposite direction", description only, its note printed once',
          code == 0 and all(g for g, _ in G.values()) and res['v1'] == 'content, camera level' and res['answer'] == 'content, camera level' and res['v2'] == XA.V2_OPP
          and txt.count(XA.V2_NOTE) == 1 and 'ANSWER: content, camera level' in txt,
          f'gates {[k for k, (g, _) in G.items() if not g] or "all hold"}; shares ' + '; '.join(f'{f} {v["share"][f][0]:+.2f}' for f in XA.FILLS)
          + f'; D_W {v["D_W"][0]:+.3f}, D_H {v["D_H"][0]:+.3f}, rho {v["rho"][0]:+.2f} [{v["rho"][1]:+.2f}, {v["rho"][2]:+.2f}]; verdict 1 "{res["v1"]}", verdict 2 "{res["v2"]}", answer "{res["answer"]}", {time.time()-t0:.0f} s')
    shutil.rmtree(d)


def ref_lines(path):
    """The raw lines of the in-job X17 reference (kind 'x17ref'), as written."""
    return [x for x in open(path) if x.strip() and json.loads(x).get('kind') == 'x17ref']


def ref_checks(XR):
    """The in-job X17 reference (G2 change, 2026-12-24) on one synthetic photo, outside a run: X17's Model is made without its __init__ on X23's
    loaded network (no second load); one forward per reference setting; its numbers equal X23's T and L numbers on the same inputs; the
    reference pass leaves nothing in X23's own passes (cached output, mask-head hook); a reference call that raises (planted fake) still puts
    X23's forward wrapper back."""
    class Boom(XR.FakeMoGe):
        boom = False; calls = 0

        def forward(self, image, num_tokens):
            type(self).calls += 1
            if self.boom:
                raise RuntimeError('planted failure in the reference pass')
            return super().forward(image, num_tokens)
    dev = x23_paths.device(); fake = Boom('shape'); net = XR.Net(dev, fake); ref = XR.X17Ref(net); L = XF.synthetic_loader()
    E, Q = XR.dry_entries(2); q, dq = Q[E[0]['source']], Q[E[1]['source']]
    Fr = XF.build(q, L, dict(T=XF.x17.frames(dq, L)['T'][0], id=E[1]['source'], flag='same_day')); f_photo = float(Fr['_photo']['K'][0, 0])
    xref = Fr['L']['rgb'].shape[1]/2*f_photo/float(Fr['L']['K'][0, 0]); fx = Fr['_photo']['x17']; S = XF.x17.settings(fx); base = dict(id=E[0]['source'])
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k not in ('time_s', 'gpu_s')}, sort_keys=True)
    same_map = lambda a, b: all(np.array_equal(a[k], b[k]) for k in a)
    check('in-job reference: X17\'s Model made without its __init__ on X23\'s loaded network (same module object, the original bound forward, no second load)',
          ref.model.g.m is net.m and ref.model.net == net.net and ref.model.kept is None and isinstance(ref.model, XF.x17.Model) and fake.forward == net.once)
    rT, mT, _ = XR.one_pass(net, Fr['T'], f_photo, xref, 'T before', None); rL, mL, _ = XR.one_pass(net, Fr['L'], f_photo, xref, 'L before', None); c0 = Boom.calls
    rows = []
    for s in XR.REF_SETTINGS:
        rows += XR.x17_ref_setting(ref, fx, S, s, base, 'test')[0]
    c1 = Boom.calls; clear = fake.forward == net.once and net.kept is None and net.kept_low is None and net.low is None and ref.model.kept is None
    rT2, mT2, _ = XR.one_pass(net, Fr['T'], f_photo, xref, 'T after', None); rL2, mL2, _ = XR.one_pass(net, Fr['L'], f_photo, xref, 'L after', None)
    check('in-job reference: one forward pass per reference setting (2 for T36 and Lp, X17\'s kept output), one per arm',
          c0 == 2 and c1-c0 == 2 and Boom.calls == 6 and len(rows) == 4 and sorted((r['setting'], r['cam']) for r in rows) == [('Lp', 'K'), ('Lp', 'U'), ('T36', 'K'), ('T36', 'U')], f'forward calls: 2 arms {c0}, 2 reference settings {c1-c0}')
    check('in-job reference: afterwards X23\'s forward wrapper is back, its cached output and hook state are clear, and X23\'s T and L passes repeat exactly (records and maps)',
          clear and strip(rT) == strip(rT2) and strip(rL) == strip(rL2) and same_map(mT, mT2) and same_map(mL, mL2) and max(rT2['mask_check'], rL2['mask_check']) < 1e-5,
          f'mask check after the reference: T {rT2["mask_check"]:.1e}, L {rL2["mask_check"]:.1e}')
    X = {(r['setting'], r['cam']): r for r in rows}
    eq = (X['T36', 'U']['fov'] == rT['infer']['fov_U'] and X['Lp', 'U']['fov'] == rL['infer']['fov_U'] and all(X[s, c]['new'] == r['frame']['e_'+c] for s, r in (('T36', rT), ('Lp', rL)) for c in 'UK')
          and X['T36', 'U']['sha_fed'] == rT['sha_image'] and X['Lp', 'U']['sha_fed'] == rL['sha_image'] and X['T36', 'U']['tokens'] == rT['tokens'] and X['Lp', 'U']['tokens'] == rL['tokens']
          and X['T36', 'U']['hw'] == rT['hw'] and X['Lp', 'K']['fed'] == rL['hw'] and set(X['T36', 'U']) >= {'setting', 'frame', 'cam', 'tokens', 'fed', 'hw', 'fov', 'fov_true', 'new', 'n', 'n_truth', 'old', 'n_old'})
    check('in-job reference: X17\'s own code on the same network gives exactly X23\'s T and L numbers (fov U; new U and K) on the same inputs (T36 = T, Lp = L, same tokens)', eq,
          f'T36 U fov {X["T36", "U"]["fov"]:.4f} vs T {rT["infer"]["fov_U"]:.4f}; Lp K new {X["Lp", "K"]["new"]:+.5f} vs L {rL["frame"]["e_K"]:+.5f}')
    fake.boom = True; err = None
    try:
        XR.x17_ref_setting(ref, fx, S, 'T36', base, 'test')
    except RuntimeError as e:
        err = str(e)
    fake.boom = False
    back = 'forward' in fake.__dict__ and fake.forward == net.once and net.kept is None and net.low is None and ref.model.kept is None
    rT3, mT3, _ = XR.one_pass(net, Fr['T'], f_photo, xref, 'T after the failure', None)
    check('in-job reference: a reference call that raises (planted fake) still puts X23\'s forward wrapper back; X23\'s next pass is unchanged',
          err == 'planted failure in the reference pass' and back and strip(rT3) == strip(rT) and same_map(mT, mT3), f'raised: {err}')


def test_dryrun():
    import x23_run as XR
    OD, NO = XA.V2_OPP, XA.V2_NOT                      # review round 2, RC2: 'opposite direction' / 'not opposite' (description only)
    want = dict(shape=('shape', OD), camera=('content, camera level', NO), scene=('content, scene level', NO), diag=('shape', NO), aspect=('shape', NO))
    na = len(XF.ARMS); nf = len(XR.PASS_ARMS); RL0 = None    # 11 lines per photo (ID's input-only line included), 10 maps (ID has none)
    check('run: 10 arms fed to the model (ID input only), 2 X17 reference settings, 12 passes per photo, 480 for 40 photos; default hard stop 240 s',
          XR.PASS_ARMS == ('T', 'L', 'SW', 'MI', 'GR', 'HC', 'P2', 'P43', 'RC', 'RL') and XR.REF_SETTINGS == ('T36', 'Lp') and XR.PASSES_PER_PHOTO == 12 and 40*XR.PASSES_PER_PHOTO == 480
          and 'default 240' in XR.__doc__ and "opt.get('--hard-stop', 240)" in open(XR.__file__).read())
    ref_checks(XR)
    for mode, (w1, w2) in want.items():
        d = f'{OUT}/dry_{mode}'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO(); t0 = time.time()
        with contextlib.redirect_stdout(buf):
            code, res = XR.dry_run(d, mode, 10)
        txt = buf.getvalue(); open(f'{OUT}/dry_{mode}.log', 'w').write(txt); OUTS.append(txt)
        R = XA.load(f'{d}/records.jsonl'); G = res['gates']; RF = XA.load_ref(f'{d}/records.jsonl'); RM = [r for r in R if not r.get('input_only')]
        check(f'dry run {mode}: every photo and arm recorded, exit 0, all gates hold', len(R) == 10*na and len({(r['id'], r['arm']) for r in R}) == 10*na and code == 0 and all(g for g, _ in G.values()),
              f'{len(R)} records, exit {code}, gates {[k for k, (g, _) in G.items() if not g] or "all hold"}, {time.time()-t0:.0f} s')
        per = {}
        for r in RF:
            per.setdefault(r['id'], []).append((r['setting'], r['cam']))
        dz = res['g2_desc']; dt = dz['determinism']
        check(f'dry run {mode}: the in-job X17 reference: 2 lines per camera per photo (T36 and Lp, U and K), G2 holds, determinism 0 on the fake, the cross-GPU description printed',
              len(RF) == 40 and len(per) == 10 and all(sorted(v) == [('Lp', 'K'), ('Lp', 'U'), ('T36', 'K'), ('T36', 'U')] for v in per.values()) and G['G2'][0]
              and all(dt[a][k] == 0 for a in ('T', 'L') for k in ('fov_U', 'new_U', 'new_K')) and dt['T']['same_input'] == dt['T']['pairs'] == 10 and dt['L']['same_input'] == 10
              and dz['cross_gpu']['missing'] == 0 and 'determinism (a description, not a gate' in txt and 'cross-GPU description (a description, not a gate' in txt,
              f'{len(RF)} reference lines; ' + G['G2'][1][G['G2'][1].index('infer() fov'):][:120])
        done = [json.loads(x) for x in open(f'{d}/records.jsonl') if '"run": "DONE"' in x][-1]
        check(f'dry run {mode}: 12 passes per photo in the run log (10 arms + 2 X17 reference), 120 for 10 photos',
              done['passes'] == 120 and done['photos'] == 10 and done['passes_per_photo'] == [12] and '120 passes for 10 photos: 12 per photo (10 arms + 2 X17 reference)' in txt
              and 'passes per photo: 10 arms (T, L, SW, MI, GR, HC, P2, P43, RC, RL) + 2 X17 reference (T36, Lp' in txt and done['ref_pass_seconds'] > 0,
              [l for l in txt.splitlines() if l.startswith('DONE')][0][-90:])
        idr = [r for r in R if r['arm'] == 'ID']
        check(f'dry run {mode}: no ID map is written; ID\'s line is input only (its input, no pass)', not glob.glob(f'{d}/maps/*_ID.npz*') and len(idr) == 10
              and all(r.get('input_only') and r.get('id_equals_T') and 'win' not in r and 'gpu_s' not in r for r in idr), f'{len(glob.glob(f"{d}/maps/*_ID.npz*"))} ID maps')
        check(f'dry run {mode}: planted answer', res['v1'] == w1 and res['v2'] == w2 and res['answer'] == w1, f'verdict 1 "{res["v1"]}", verdict 2 "{res["v2"]}", answer "{res["answer"]}", rho {res["all"]["v"]["rho"][0]:+.2f}, rho\' {res["all"]["v"]["rhop"][0]:+.2f}')
        check(f'dry run {mode}: the step-0 mark on the full map (an exact pinhole fake): identity holds', res['identity']['verdict'] == 'identity holds', str({a: round(x[0], 4) for a, x in res['identity']['R'].items()}))
        n_maps = len(glob.glob(f'{d}/maps/*.npz')); n_, worst, orphan = res['verify']; ok = 'read back through depth_guard.require_saved' in txt
        check(f'dry run {mode}: {10*nf} maps stored at half size (float16), read back with require_saved; L-window v at half size within .005', n_maps == 10*nf and ok and not orphan and worst <= .005 and not glob.glob(f'{d}/maps/*.part')
              and np.load(glob.glob(f'{d}/maps/*.npz')[0])['points_half'].dtype == np.float16 and '0 records of arms fed to the model without a map' in txt, [l for l in txt.splitlines() if 'require_saved' in l][0] if ok else '')
        check(f'dry run {mode}: mask logits are the head\'s output; infer()\'s depth equals (z + window shift) m', max(r['mask_check'] for r in RM) < 1e-5 and max(r['frame']['rel_U'] for r in RM if r['arm'] == 'T') < 1e-5,
              f'largest {max(r["mask_check"] for r in RM):.1e}; on T {max(r["frame"]["rel_U"] for r in RM if r["arm"] == "T"):.1e}')
        check(f'dry run {mode}: T\'s mask laid on every fill arm (sensitivity line) and the GPU logged', all('v_Tmask' in r['win']['L'] for r in R if r['arm'] in XA.FILLS) and all(r.get('gpu') == 'cpu' for r in R) and 'sensitivity (description)' in txt)
        if mode == 'shape':
            RL0 = ref_lines(f'{d}/records.jsonl')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                XA.main(4, 'x23_analyze.py', f'{d}/records.jsonl', '--x17', f'{d}/x17_reference.jsonl', '--expect', '10', '--json', f'{OUT}/dry_shape_analysis.json')
            OUTS.append(buf.getvalue()); OUTS.append(open(f'{OUT}/dry_shape_analysis.json').read()); j = json.load(open(f'{OUT}/dry_shape_analysis.json')); check('dry run: x23_analyze.py command line gives the same answer', j['answer'] == res['answer'] and all(g for g, _ in j['gates'].values()) and j['identity']['verdict'] == 'identity holds', j['answer'])
            gate_faults(d, R)
        shutil.rmtree(d)                               # keep the logs (selftest_out/dry_<mode>.log) only
    # the reference lines repeat byte for byte in a second dry run of the same fake (a new process state: new fake, new Net, new X17 Model)
    d = f'{OUT}/dry_shape_again'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code, res = XR.dry_run(d, 'shape', 10)
    RL1 = ref_lines(f'{d}/records.jsonl'); OUTS.append(buf.getvalue())
    check('dry run: the X17 reference lines are byte-identical in a second dry run (the fake is deterministic)', code == 0 and RL0 is not None and len(RL0) == 40 and RL1 == RL0,
          f'{len(RL1)} and {len(RL0 or [])} lines, {sum(a != b for a, b in zip(RL1, RL0 or []))} differ')
    shutil.rmtree(d)
    dry_bottom(XR)
    d = f'{OUT}/dry_stop'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code, _ = XR.dry_run(d, 'shape', 10, hard_stop=.5)
    R = [json.loads(x) for x in open(f'{d}/records.jsonl')]; have = {(r['idx'], r['arm']) for r in R if 'arm' in r}
    maps = [os.path.basename(p)[:-4].split('_', 1) for p in glob.glob(f'{d}/maps/*.npz')]
    check('dry run: the hard stop ends the run (exit 3), writes STOPPED and no unfinished photo', code == 3 and R[-1].get('run') == 'STOPPED'
          and all(len([r for r in R if r.get('id') == i and 'arm' in r]) == na and len([r for r in R if r.get('id') == i and r.get('kind') == 'x17ref']) == 4 for i in {r.get('id') for r in R if 'id' in r}), R[-1].get('reason', ''))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            n_, worst, orphan = XR.verify(d)
        err = None
    except Exception as e:                             # noqa: BLE001  (the reviewer's KeyError)
        err = f'{type(e).__name__}: {e}'; orphan = None
    check('dry run: after the hard stop every map has its record, no temporary file is left, and --verify runs (review round 1, note 1)', all((int(a), b) in have for a, b in maps) and not glob.glob(f'{d}/maps/*.part') and err is None and orphan == [],
          f'{len(maps)} maps, {len(have)} records; verify: {err or "ran"}')
    shutil.rmtree(d)
    # the X17 reference passes count in the GPU time and the hard stop like the arms' passes: a reference pass planted to take 100 s more
    # stops the run (limit 50 s) before the next pass, the Lp reference of photo 0; photo 0 leaves no line and no map
    class SlowRef(XR.X17Ref):
        def __call__(self, *a, **k):
            o = super().__call__(*a, **k); self.seconds += 100.
            return o
    d = f'{OUT}/dry_stop_ref'; shutil.rmtree(d, ignore_errors=True); orig = XR.X17Ref; XR.X17Ref = SlowRef
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code, _ = XR.dry_run(d, 'shape', 2, hard_stop=50.)
    finally:
        XR.X17Ref = orig
    R = [json.loads(x) for x in open(f'{d}/records.jsonl')]; st = R[-1]
    check('dry run: the X17 reference passes count in the hard stop (a reference pass planted at +100 s stops the run before the next pass, Lp of photo 0; nothing of photo 0 written)',
          code == 3 and st.get('run') == 'STOPPED' and 'next pass X17 reference Lp; photo 0' in st['reason'] and st['ref_pass_seconds'] >= 100 and st['pass_seconds'] >= st['ref_pass_seconds']
          and st['passes'] == 11 and not [r for r in R if 'id' in r] and not glob.glob(f'{d}/maps/*'), st.get('reason', '')[:160])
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
    # review round 2, RC2: the old verdict-2 names never appear in any output (captured text, and the logs / json written by this run)
    files = [p for p in glob.glob(f'{OUT}/dry_*.log')+glob.glob(f'{OUT}/*.json') if os.path.getmtime(p) >= t0]
    hits = sum(t.count(w) for t in OUTS for w in OLD_V2)+sum(open(p).read().count(w) for p in files for w in OLD_V2)
    if OUTS:
        check('no output of x23_analyze or x23_run holds one of the three old verdict-2 names of review round 2 (RC2)', hits == 0, f'{len(OUTS)} captured outputs and {len(files)} files written by this run searched: {hits} hits')
    bad = [n for n, ok in RESULTS if not ok]; print(f'\n{len(RESULTS)-len(bad)} of {len(RESULTS)} checks pass, {time.time()-t0:.0f} s' + (f'; FAILING: {bad}' if bad else ''))
    return 0 if not bad else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
