"""X23 review round 1: the reviewer's own adversarial synthetic tests. Mac CPU, synthetic data only, no weights, no cluster, no downloads.
Imports the builder's programs read-only from the parent folder; writes only into review_r1/ (dry-run folders are deleted after reading).
usage: python r1_tests.py [pp|sides|known|g4|tokens|window|step0|prior|lodo|stop ...]   (default: all)
  pp      planted principal-point offset: window solve with the true optical centre vs the frame centre
  sides   planted fill that changes the map only outside L's window (and a fill that only changes the mask)
  known   window solve on maps with a known focal: pinhole, and a map whose implied focal varies across the frame
  g4      gate G4 as implemented: compares two calls of the same function; a record with infer() 5 degrees off still passes
  tokens  MoGe-2's own token grid (round) for every arm: pixels per token side
  window  L's view inside T: how many T rows L really spans (window clipped to T's height)
  step0   step 0's subset approximation on KITTI-like ray-cast scenes with LiDAR-like stored pixels: R when the identity holds exactly
  prior   verdict 2 under content-blind fakes (constant focal in MoGe's half-diagonal units; constant horizontal view; aspect law in
          normalised units), run through the builder's whole dry-run pipeline
  lodo    leave-one-day-out power: how often 'day-dependent' comes out when nothing depends on the day (noise from X17's records)
  stop    hard stop, then --verify on the same folder"""
import contextlib
import io
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
sys.dont_write_bytecode = True
sys.path.insert(0, PARENT)
import x23_paths  # noqa: E402

P = x23_paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import x23_analyze as XA  # noqa: E402
import x23_frames as XF  # noqa: E402
import x23_solve as XS  # noqa: E402

OUT = HERE; RES = []


def note(name, ok, detail=''):
    """ok: True (expected behaviour seen), False (a problem confirmed), None (description only)."""
    RES.append((name, ok)); tag = {True: 'ok   ', False: 'ISSUE', None: 'info '}[ok]
    print(f'{tag} {name}' + (f': {detail}' if detail else ''), flush=True)


def pinhole_map(hw, f_px, centre, depth, m=10., shift=.3):
    """Affine map that is exactly a pinhole view at focal f_px about centre (cx, cy), corner convention."""
    h, w = hw; y, x = np.mgrid[:h, :w].astype(np.float64); cx, cy = centre; zn = depth/m
    return np.stack([zn*(x+.5-cx)/f_px, zn*(y+.5-cy)/f_px, zn-shift], -1).astype(np.float32)


def street_depth(hw, K, lateral=8., wall_h=8., far=60., cam_h=1.65, pitch_deg=0., sky=True):
    """Ray-cast depth (z) of a straight street: ground plane cam_h below, facades at +-lateral up to wall_h above ground, a far wall at
    `far` m. Returns (depth, sky mask True where the ray escapes, i.e. MoGe's mask would be off)."""
    h, w = hw; y, x = np.mgrid[:h, :w].astype(np.float64); fx, fy, cx, cy = K
    dx, dy = (x+.5-cx)/fx, (y+.5-cy)/fy; p = math.radians(pitch_deg)
    dyw = dy*math.cos(p)+math.sin(p); dzw = -dy*math.sin(p)+math.cos(p)         # world: y down, z forward
    t = np.full(hw, np.inf)
    g = dyw > 1e-9; t[g] = np.minimum(t[g], cam_h/dyw[g])                         # ground
    s = np.abs(dx) > 1e-9; tw = lateral/np.where(s, np.abs(dx), 1); yw = tw*dyw; ok = s & (yw > -(wall_h-cam_h)); t[ok] = np.minimum(t[ok], tw[ok])
    tf = far/np.maximum(dzw, 1e-9); okf = (tf*dyw > -(wall_h+6-cam_h)); t[okf] = np.minimum(t[okf], tf[okf])
    escaped = ~np.isfinite(t)
    t = np.where(escaped, far*1.5, t)
    return t*dzw, escaped if sky else np.zeros(hw, bool)


# ------------------------------------------------------------------------------------------------------------------------- tests

def t_pp():
    hw = (375, 1242); f = 700.; cpp = (609.559326171875, 172.85400390625)
    d, _ = street_depth(hw, (721.54, 721.54, *cpp), sky=False); Pm = pinhole_map(hw, f, cpp, d); M = np.ones(hw, bool)
    Kt = np.array([[721.54, 0, cpp[0]], [0, 721.54, cpp[1]], [0, 0, 1]]); Kc = np.array([[721.54, 0, 621.], [0, 721.54, 187.5], [0, 0, 1]])
    for name, r in (('whole frame', (0, 0, 1242, 375)), ('L window', (244, 0, 754, 375)), ('HC rows', (0, 74, 1242, 226)), ('left part', (0, 40, 500, 300))):
        a = XS.window_solve(Pm, M, r, Kt, 721.54); b = XS.window_solve(Pm, M, r, Kc, 721.54)
        note(f'pp: off-centre axis ({cpp[0]:.1f}, {cpp[1]:.1f}), {name}: rays from the true centre recover f = 700', abs(a['f_px']/f-1) < 2e-4,
             f'true centre f {a["f_px"]:.2f}; frame centre (MoGe\'s assumption) f {b["f_px"]:.2f}, v error {math.log(b["f_px"]/f):+.4f}')
    mo = XS.moge_solve(Pm, M); note('pp: MoGe\'s own whole-frame solve on the same off-centre map (description)', None, f'f {mo["f_px"]:.2f} px (v error {math.log(mo["f_px"]/f):+.4f})')
    # HC: optical centre half a pixel below the frame centre
    hwh = (226, 1242); d2, _ = street_depth(hwh, (736., 736., 621., 113.5), sky=False); Ph = pinhole_map(hwh, 690., (621., 113.5), d2)
    Kh = np.array([[736., 0, 621], [0, 736., 113.5], [0, 0, 1]]); Kh0 = Kh.copy(); Kh0[1, 2] = 113.
    a = XS.window_solve(Ph, np.ones(hwh, bool), (0, 0, 1242, 226), Kh, 721.54); b = XS.window_solve(Ph, np.ones(hwh, bool), (0, 0, 1242, 226), Kh0, 721.54)
    note('pp: HC\'s half-pixel offset: true centre vs frame centre', abs(math.log(b['f_px']/a['f_px'])) < 2e-3, f'v difference {math.log(b["f_px"]/a["f_px"]):+.5f}')


def t_sides():
    hw = (375, 1242); K = np.array([[736., 0, 621], [0, 736., 187.5], [0, 0, 1]]); win = (244, 0, 754, 375); x0, y0, ww, hh = win
    d, sky = street_depth(hw, (736., 736., 621., 187.5)); M = ~sky
    PT = pinhole_map(hw, 650., (621, 187.5), d); side = XF.sides_mask(hw, win)
    rng = np.random.default_rng(0)
    fills = {'other focal 500 outside': pinhole_map(hw, 500., (621, 187.5), d[:, ::-1].copy()), 'junk outside': rng.normal(0, 5, PT.shape).astype(np.float32),
             'negative z outside': np.where(side[..., None], -PT, PT).astype(np.float32)}
    vT = XS.window_solve(PT, M, win, K, 721.54)['v']; vTf = XS.window_solve(PT, M, (0, 0, 1242, 375), K, 721.54)['v']
    for name, A in fills.items():
        PF = np.where(side[..., None], A, PT).astype(np.float32); vF = XS.window_solve(PF, M, win, K, 721.54)['v']; vFf = XS.window_solve(PF, M, (0, 0, 1242, 375), K, 721.54)['v']
        note(f'sides: fill changes the map only outside the window ({name}): window v unchanged', abs(vF-vT) < 1e-9, f'window v_F - v_T {vF-vT:+.2e}; whole-frame v_F - v_T {vFf-vTf:+.4f} (the sides do reach a whole-frame solve)')
    # the same window map, but the fill turns the model's mask off near the window's edges: on a non-pinhole map v then moves
    y, x = np.mgrid[:375, :1242].astype(np.float64); u = (x+.5-621)/648.7
    Pn = PT.copy(); Pn[..., 0] *= (1+.15*u**2).astype(np.float32)                    # implied focal falls toward the sides (non-pinhole)
    Mf = M.copy(); Mf[:, x0:x0+60] = False; Mf[:, x0+ww-60:x0+ww] = False              # e.g. grey sides read as 'invalid' next to the seam
    a = XS.window_solve(Pn, M, win, K, 721.54)['v']; b = XS.window_solve(Pn, Mf, win, K, 721.54)['v']
    note('sides: same map in the window, fill only shrinks the mask by 60 px at the window edges: v moves (mask artefact, not the view)', None, f'v change {b-a:+.4f} (X17 cut about -.16)')


def t_known():
    hw = (375, 1242); K = np.array([[736., 0, 621], [0, 736., 187.5], [0, 0, 1]]); d, sky = street_depth(hw, (736., 736., 621., 187.5)); M = ~sky
    for f in (600., 736., 900.):
        Pm = pinhole_map(hw, f, (621, 187.5), d, m=7., shift=-.2)
        o = {n: XS.window_solve(Pm, M, r, K, 721.54) for n, r in (('full', (0, 0, 1242, 375)), ('L', (244, 0, 754, 375)), ('HC', (0, 74, 1242, 226)))}
        note(f'known: pinhole at {f:.0f} px with sky masked, windows full / L / HC recover v = {math.log(f/736):+.4f}', all(abs(x['v']-math.log(f/736)) < 2e-4 for x in o.values()),
             ', '.join(f'{n} {x["v"]:+.5f}' for n, x in o.items()))
    # a map whose implied focal varies across the frame (barrel-like): the window decides v, so all arms must share the window (they do)
    y, x = np.mgrid[:375, :1242].astype(np.float64); u = (x+.5-621)/648.7; Pm = pinhole_map(hw, 700., (621, 187.5), d); Pm[..., 0] *= (1+.15*u**2).astype(np.float32)
    o = {n: XS.window_solve(Pm, M, r, K, 721.54)['v'] for n, r in (('full', (0, 0, 1242, 375)), ('L', (244, 0, 754, 375)), ('HC', (0, 74, 1242, 226)))}
    note('known: non-pinhole map (x stretched by 1 + .15 u^2): v depends on the window (description)', None, ', '.join(f'{n} {v:+.4f}' for n, v in o.items()))


def t_g4():
    hw = (375, 1242); K = np.array([[736., 0, 621], [0, 736., 187.5], [0, 0, 1]]); rng = np.random.default_rng(3); worst = 0.
    for k in range(5):
        d, sky = street_depth(hw, (736., 736., 621., 187.5), lateral=5+k); Pm = pinhole_map(hw, 600+40*k, (621, 187.5), d)*(1+rng.normal(0, .05, (375, 1242, 3))).astype(np.float32)
        a = XS.window_solve(Pm, ~sky, (0, 0, 1242, 375), K, 721.54); b = XS.moge_solve(Pm, ~sky); worst = max(worst, abs(a['f_px']-b['f_px']), abs(a['shift']-b['shift']))
    note('g4: on T (principal point exactly at the centre) window solve and moge_solve are the same computation', worst == 0., f'largest difference {worst:.1e} on 5 noisy non-pinhole maps (G4 compares these two)')
    # through the builder's dry run: plant an infer() that disagrees with the solve used for v; G4 still holds
    import x23_run as XR
    d = f'{OUT}/dry_g4'; shutil.rmtree(d, ignore_errors=True)
    with contextlib.redirect_stdout(io.StringIO()):
        XR.dry_run(d, 'shape', 10)
    R = XA.load(f'{d}/records.jsonl'); x17 = [json.loads(x) for x in open(f'{d}/x17_reference.jsonl')]
    for r in R:
        r['infer']['fov_U'] += 5.; r['frame']['rel_U'] = .2                           # infer() 5 degrees and 20% away from what v is built on
    ids, drives, days, by = XA.table(R)
    with contextlib.redirect_stdout(io.StringIO()):
        G = XA.gates(ids, by, [x | (dict(fov=x['fov']+5.) if x['cam'] == 'U' else {}) for x in x17], expect=10, say=print)
    note('g4: records whose infer() fov is 5 degrees off (and depth 20% off) the solve used for v: G4 still holds', not G['G4'][0], G['G4'][1])
    shutil.rmtree(d)


def t_tokens():
    """MoGe-2 forward(): base_h, base_w = round(sqrt(n / a)), round(sqrt(n a)). Arms of a 375 x 1242 photo (2011_09_26)."""
    H, W = 375, 1242; rows = []
    for name, hw, n in (('T', (375, 1242), 3600), ('L', (375, 750), XF.tokens_like_T((375, 750), (H, W))), ('RC', (375, 754), XF.tokens_like_T((375, 754), (H, W))),
                        ('HC', (226, 1242), XF.tokens_like_T((226, 1242), (H, W))), ('P2', (621, 1242), 3600), ('P43', (932, 1242), 3600)):
        a = hw[1]/hw[0]; bh, bw = round((n/a)**.5), round((n*a)**.5); rows.append(f'{name} {hw[1]}x{hw[0]} tokens {n} -> grid {bh}x{bw} ({bh*bw}), px per token {hw[0]/bh:.2f} x {hw[1]/bw:.2f}')
    note('tokens: MoGe-2\'s own grid per arm (description)', None, '; '.join(rows))


def t_window():
    L = XF.synthetic_loader(); out = []
    for hw, K in (((375, 1242), (721.5377197265625, 721.5377197265625, 609.559326171875, 172.85400390625)), ((374, 1238), (718.3350830078126, 718.3350830078125, 600.3890991210938, 181.51220703125)),
                  ((370, 1226), (707.0911865234375, 707.0911865234375, 601.8873291015625, 183.1104125976562))):
        q = XF.synthetic_instance(1, hw, K); fr = XF.x17.frames(q, L); KT, KL = fr['T'][2], fr['L'][2]
        out.append(f'{hw[1]}x{hw[0]}: L spans {750*KT[0, 0]/KL[0, 0]:.2f} x {375*KT[1, 1]/KL[1, 1]:.2f} T pixels, window {XF.window_in_T(KT, hw, KL, (375, 750))[2:]} (T has {hw[0]} rows)')
    note('window: L\'s view in T units; the window is clipped to T\'s height (description)', None, '; '.join(out))


def t_step0():
    """Identity exact on the full map by construction (the map is a pinhole at f_U); D_obs from MoGe's own solves on the full map; D_pred
    from x23_solve.identity_predict on LiDAR-like stored pixels (rows below +2 degrees elevation, depth < 80 m, 15% of them)."""
    rng = np.random.default_rng(11); out = []; Rs = []
    frames = (('W36-like', (375, 1242), (721.54, 721.54, 609.56, 172.85), 721.54*math.exp(-.04)), ('L36-like', (375, 750), (731.9, 731.9, 375., 187.5), 731.9*math.exp(-.21)))
    scenes = (('open road', dict(lateral=40., wall_h=3., far=80.)), ('suburban 8 m', dict(lateral=8., wall_h=8., far=60.)), ('urban canyon 5 m', dict(lateral=5., wall_h=20., far=60.)), ('trees 12 m, far 40 m', dict(lateral=12., wall_h=12., far=40.)))
    for fname, hw, K, fU in frames:
        h, w = hw; horizon = K[3] if fname.startswith('W') else K[3]-K[1]*math.tan(math.radians(1.16))
        for sname, kw in scenes:
            d, sky = street_depth(hw, K, pitch_deg=0. if fname.startswith('W') else 1.16, **kw); M = ~sky; m = 9.
            Pm = pinhole_map(hw, fU, (w/2, h/2), d, m=m, shift=.25)
            u = XS.moge_solve(Pm, M); fov_t = XS.fov_over(K[0], w/2); k = XS.moge_solve(Pm, M, fov_t); D_obs = (k['shift']-u['shift'])*m
            dU = XS.depth_from(Pm, u['shift'], m); full = XS.identity_full(Pm, M, u['shift'], u['focal_n'], m, fov_t)
            y, x = np.mgrid[:h, :w]; lid = (y+.5 > horizon-K[1]*math.tan(math.radians(2.))) & (d < 80) & M & (rng.random(hw) < .15); yy, xx = np.nonzero(lid)
            sp, n = XS.identity_predict(dU[yy, xx], xx, yy, hw, u['f_px'], K[0], mask=M[yy, xx])
            R_full, R_sub = D_obs/full, D_obs/sp; Rs.append(R_sub)
            out.append(f'{fname} {sname}: D_obs {D_obs:+.3f} m, R full map {R_full:.3f}, R stored-like {R_sub:.3f} (masked {100*sky.mean():.0f}%, stored {n})')
    for line in out:
        print('      '+line)
    bad = [r for r in Rs if not .8 <= r <= 1.2]
    note('step0: identity exact on the full map; does the subset approximation alone keep R inside [.8, 1.2]?', len(bad) == 0,
         f'R stored-like ranges {min(Rs):.3f} to {max(Rs):.3f}; {len(bad)} of {len(Rs)} scene/frame cases outside [.8, 1.2]')


def prior_fake_class(XR):
    class PriorFake(XR.FakeMoGe):
        """Content-blind fakes. 'diag': the map's focal is a constant in MoGe's own units (half diagonal), f = 1.0 x half diagonal.
        'hfov': constant horizontal view, f = .55 x width. 'aspect_n': focal in half-diagonal units = 1.13 x (aspect / 3.312)^k, k = -.54
        (fitted so that the width cut gives about X17's -.16). Same depth, shift, scale, mask and per-photo noise as the builder's fake."""
        def forward(self, image, num_tokens):
            img = image[0].float()*255; H, W = img.shape[1:]; code = int(round((float(img[1, H//2-6:H//2+6, W//2-6:W//2+6].median())-20)/8)); n = (H*H+W*W)**.5/2
            base = dict(diag=1.0*n, hfov=.55*W, aspect_n=1.13*n*((W/H)/3.312)**-.54)[self.mode]
            f = base*math.exp(.004*(((code*37) % 11)-5)/5); Z = 2*torch.exp(img[0]/255*math.log(40)); m0 = 6+.3*code; s0 = .4
            yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
            Pm = torch.stack([Z*(xx+.5-W/2)/f, Z*(yy+.5-H/2)/f, Z], -1)/m0; Pm[..., 2] -= s0
            low = torch.full((1, 1, H//4+1, W//4+1), 6.); low[:, :, :max(1, (H//4+1)//30)] = -6.
            lg = torch.nn.functional.interpolate(self.mask_head(low)[-1], (H, W), mode='bilinear', align_corners=False, antialias=False)
            return dict(points=Pm[None].to(image.device), mask=lg[:, 0].sigmoid().to(image.device), metric_scale=torch.tensor([m0], device=image.device))
    return PriorFake


def t_prior():
    import x23_run as XR
    old = XR.FakeMoGe; XR.FakeMoGe = prior_fake_class(XR)
    try:
        for mode in ('diag', 'hfov', 'aspect_n'):
            d = f'{OUT}/dry_{mode}'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO(); t0 = time.time()
            with contextlib.redirect_stdout(buf):
                code, res = XR.dry_run(d, mode, 10)
            open(f'{OUT}/dry_{mode}.log', 'w').write(buf.getvalue()); o = res['all']['v']
            gates = 'all hold' if all(g for g, _ in res['gates'].values()) else str([k for k, (g, _) in res['gates'].items() if not g])
            note(f'prior ({mode}, content-blind): what the verdicts say', None,
                 f'gates {gates}; cut {o["cut"][0]:+.3f}; shares SW {o["share"]["SW"][0]:+.2f} MI {o["share"]["MI"][0]:+.2f} GR {o["share"]["GR"][0]:+.2f}; D_H {o["D_H"][0]:+.3f}; rho {o["rho"][0]:+.2f} '
                 f'-> verdict 1 "{res["v1"]}", verdict 2 "{res["v2"]}", ANSWER "{res["answer"]}" ({time.time()-t0:.0f} s)')
            if mode in ('diag', 'hfov'):
                note(f'prior ({mode}): a content-blind model must not be labelled content-like by verdict 2', res['v2'] != 'content-like', f'verdict 2 "{res["v2"]}"; final answer "{res["answer"]}" (verdict 1 alone would say "{res["v1"]}")')
            shutil.rmtree(d)
    finally:
        XR.FakeMoGe = old


def t_lodo(reps=60):
    """Per-photo estimands with no day dependence. Noise from X17's records (whole-frame U fov, Lp - T36): cut mean -.161, sd .029."""
    ent = json.load(open(f'{P["x17"]}/kitti40.json'))['domains']['kitti']['entries']; drives = [e['scene'] for e in ent]; days = [e['scene'][:10] for e in ent]; ids = [e['source'] for e in ent]
    cases = (('camera level', dict(SW=0., MI=1., GR=.8, rho=0.), 'content, camera level'), ('shape', dict(SW=0., MI=0., GR=.3, rho=0.), 'shape'),
             ('scene level', dict(SW=.9, MI=1., GR=1., rho=0.), 'content, scene level'), ('camera level, weaker MI', dict(SW=.05, MI=.6, GR=.6, rho=0.), 'content, camera level'))
    for sd in (.03, .06, .10):
        for name, sh, want in cases:
            n_want = n_dd = n_left = 0; t0 = time.time()
            for rep in range(reps):
                r = np.random.default_rng(1000*rep+int(sd*1000)); n = 40; base = r.normal(-.03, .07, n); cut = r.normal(-.161, .029, n)
                v = dict(T=base, L=base+cut, ID=base, RC=base+cut+r.normal(0, .003, n), P2=base+.3*cut, P43=base+.6*cut)
                for f in ('SW', 'MI', 'GR'):
                    v[f] = base+sh[f]*cut+r.normal(0, sd, n)
                v['T@HC'] = base+r.normal(0, .01, n); v['HC@HC'] = v['T@HC']+sh['rho']*cut+r.normal(0, sd, n); v |= {'T@whole': base, 'P2@whole': v['P2'], 'P43@whole': v['P43']}
                with contextlib.redirect_stdout(io.StringIO()):
                    o = XA.run({'v': v}, ids, drives, days, True, say=lambda *a: None)
                n_want += o['v1'] == want; n_dd += o['answer'] == 'day-dependent'; n_left += o['lodo']['2011_09_26']['v1'] != o['v1']
            note(f'lodo: per-photo noise of the fills sd {sd:.2f}, planted {name} (no day effect)', None,
                 f'whole set gives "{want}" {n_want}/{reps}; ANSWER "day-dependent" {n_dd}/{reps}; verdict changes when 2011_09_26 is left out {n_left}/{reps} ({time.time()-t0:.0f} s)')


def t_stop():
    import x23_run as XR
    d = f'{OUT}/dry_stop'; shutil.rmtree(d, ignore_errors=True)
    with contextlib.redirect_stdout(io.StringIO()):
        code, _ = XR.dry_run(d, 'shape', 10, hard_stop=.5)
    R = XA.load(f'{d}/records.jsonl'); maps = sorted(os.listdir(f'{d}/maps')); rec = {(r['idx'], r['arm']) for r in R}
    orphan = [m for m in maps if (int(m.split('_')[0]), m[:-4].split('_', 1)[1]) not in rec]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            XR.verify(d)
        err = None
    except Exception as e:
        err = f'{type(e).__name__}: {e}'
    note('stop: after a hard stop the unfinished photo leaves map files with no record, and --verify then crashes', not orphan and err is None,
         f'exit {code}; {len(orphan)} map files without a record ({orphan[:3]}); verify: {err or "ran"}')
    shutil.rmtree(d)


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); want = list(argv[1:]) or ['pp', 'sides', 'known', 'g4', 'tokens', 'window', 'step0', 'prior', 'lodo', 'stop']
    print(f'X23 review r1 tests; OpenCV stand-in {P["cv2_standin"]}; torch {torch.__version__}; device {x23_paths.device()}')
    for k in want:
        print(f'\n--- {k}', flush=True); globals()['t_'+k]()
    issues = [n for n, ok in RES if ok is False]
    print(f'\n{len(RES)} lines: {sum(ok is True for _, ok in RES)} as expected, {len(issues)} issues confirmed, {sum(ok is None for _, ok in RES)} descriptions; {time.time()-t0:.0f} s')
    for n in issues:
        print('  ISSUE:', n)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
