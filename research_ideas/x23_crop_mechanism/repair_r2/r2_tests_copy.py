"""X23 review round 2: adversarial synthetic tests of the repaired programs. Mac CPU, no weights, no cluster, nothing downloaded.
The builder's programs are imported read-only from the parent folder; this file writes only into review_r2/r2_out/.
usage: python r2_tests.py [marks|geometry|ppoffset|sides|bottom|all]
  marks     verdict 1 on planted shares that lie far below 0 (the 'low' mark is one-sided) and with GR high under 'shape'
  geometry  every arm of x23_frames.build fed an exact pinhole map at a planted focal error kappa: the window solve must give v = kappa on
            every window of every arm, on two cameras
  ppoffset  a planted principal-point offset: the window solve with the true centre recovers the focal; MoGe's centred solve is biased
  sides     x23_run.one_pass with a stub network: fills that change the map only outside L's window leave v unchanged; a fill that
            switches the mask off inside the window moves v, and the T-mask line gives T's v back
  bottom    the builder's dry run with a content fake that reads a side cue (width cut) and a bottom-row cue (height cut): camera-level
            content in both cuts; what verdict 2 and the answer say, with the veto on and off"""
import contextlib
import copy
import io
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); X23 = os.path.dirname(HERE); OUT = f'{HERE}/r2_out'
sys.path.insert(0, X23)
import x23_paths  # noqa: E402

P = x23_paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import x23_analyze as XA  # noqa: E402
import x23_frames as XF  # noqa: E402
import x23_solve as XS  # noqa: E402

LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a); LOG.append(s); print(s, flush=True)


def res(kind, name, detail):
    say(f'[{kind}] {name}: {detail}')


def cohort():
    ent = json.load(open(f'{P["x17"]}/kitti40.json'))['domains']['kitti']['entries']
    return [e['source'] for e in ent], [e['scene'] for e in ent], [e['scene'][:10] for e in ent]


def planted(drives, rng, cut=-.17, SW=0., MI=0., GR=0., rho=0., noise=.02):
    """Per-photo v with planted shares (as in the builder's selftest, written again here): v_F - v_T = share_F cut_i + noise."""
    n = len(drives); E = {q: {} for q in ('v', 'lnm', 'eU', 'eK')}
    for q in E:
        base = rng.normal(0, .05, n); c = cut+rng.normal(0, .029, n)
        E[q]['T'] = base; E[q]['L'] = base+c; E[q]['ID'] = base; E[q]['RC'] = base+c; E[q]['RL'] = base+c
        for f, s in (('SW', SW), ('MI', MI), ('GR', GR)):
            E[q][f] = base+s*c+rng.normal(0, noise, n)
        E[q]['P2'] = base; E[q]['P43'] = base; E[q]['T@HC'] = base+rng.normal(0, noise, n); E[q]['HC@HC'] = E[q]['T@HC']+rho*c+rng.normal(0, noise, n)
    E['v'] |= {'T@whole': E['v']['T'], 'P2@whole': E['v']['P2'], 'P43@whole': E['v']['P43']}
    return E


def test_marks():
    say('\n--- marks: verdict 1 on planted shares (40 cohort photos, 28 drives, X17-like cut -.17, sd .029; fill noise .02)')
    ids, drives, days = cohort()
    cases = [('control: all three shares 0', dict(), 'shape', 'correct'),
             ('MI and GR move v the opposite way by .8 of the cut, SW 0', dict(MI=-.8, GR=-.8), None, 'H-shape predicts every share about 0'),
             ('MI moves v the opposite way by the full cut, GR .8, SW 0', dict(MI=-1., GR=.8), None, 'H-shape predicts every share about 0'),
             ('GR moves v as far as the cut, MI and SW 0', dict(GR=1.), None, 'H-shape predicts GR about 0 (RULES section 3)'),
             ('SW moves v the opposite way by the full cut, MI 1, GR 1', dict(SW=-1., MI=1., GR=1.), None, 'H-content-camera predicts Share_SW about 0')]
    for name, kw, want, why in cases:
        E = planted(drives, np.random.default_rng(11), **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            o = XA.run(E, ids, drives, days, True)
        sh = '; '.join(f'{f} {o["all"]["v"]["share"][f][0]:+.2f} [{o["all"]["v"]["share"][f][1]:+.2f}, {o["all"]["v"]["share"][f][2]:+.2f}] {o["all"]["v"]["mark"][f]}' for f in XA.FILLS)
        if want is not None:
            res('as expected' if o['answer'] == want else 'ISSUE', name, f'answer "{o["answer"]}" ({sh})')
        else:
            bad = o['answer'] in XA.DECIDED
            res('ISSUE' if bad else 'as expected', name, f'answer "{o["answer"]}" although {why} ({sh})')


def pinhole_map(hw, K, kappa, m=10., shift=.3, seed=0, distort=0.):
    """An affine map that is exactly a pinhole view about K's principal point at focal K_fx exp(kappa) (z_net = depth/m - shift).
    distort > 0 bends it (xy times 1 + distort r^2, r in half-diagonal units) so that v depends on which pixels are solved."""
    h, w = hw; cx, cy = float(K[0, 2]), float(K[1, 2]); f = float(K[0, 0])*math.exp(kappa); y, x = np.mgrid[:h, :w].astype(np.float64)
    rng = np.random.default_rng(seed); d = 4+56*np.clip(1-((y+.5)/h)**.7, 0, 1)*(.6+.4*np.cos(x/(w/6)))+rng.uniform(0, .5, hw)
    zn = d/m; X, Y = zn*(x+.5-cx)/f, zn*(y+.5-cy)/f
    if distort:
        n = XS.half_diag(hw); r2 = ((x+.5-cx)**2+(y+.5-cy)**2)/n**2; X, Y = X*(1+distort*r2), Y*(1+distort*r2)
    return np.stack([X, Y, zn-shift], -1).astype(np.float32), np.ones(hw, bool), d


def cams():
    return [((375, 1242), (721.5377197265625, 721.5377197265625, 609.559326171875, 172.85400390625)),
            ((370, 1226), (707.0911865234375, 707.0911865234375, 601.8873291015625, 183.1104125976562))]


def test_geometry():
    say('\n--- geometry: exact pinhole maps at a planted kappa about each frame\'s true principal point; window solve on every window of every arm')
    L = XF.synthetic_loader()
    for ci, (hw, K) in enumerate(cams()):
        q = XF.synthetic_instance(1, hw, K); dq = XF.synthetic_instance(2, hw, K); dT = XF.x17.frames(dq, L)['T'][0]
        F = XF.build(q, L, dict(T=dT, id='d', flag='same_day')); worst = 0.; rows = []
        for kappa in (-.2, 0., .15):
            for a in XF.ARMS:
                fr = F[a]; Pm, M, _ = pinhole_map(fr['rgb'].shape[:2], fr['K'], kappa, seed=ci)
                for wn, rect in fr['windows'].items():
                    o = XS.window_solve(Pm, M, rect, fr['K'], float(F['_photo']['K'][0, 0])); e = abs(o['v']-kappa); worst = max(worst, e)
                    if e > 1e-4:
                        rows.append((a, wn, kappa, o['v']))
        res('as expected' if not rows else 'ISSUE', f'camera {hw}', f'largest |v - kappa| over 11 arms x their windows x 3 kappas: {worst:.1e}' + (f'; failing {rows[:4]}' if rows else ''))
        # the implied view on L's window in photo units, kappa = 0: every arm on L's window gives the photo's true view over that window
        xref = F['L']['rgb'].shape[1]/2*float(F['_photo']['K'][0, 0])/float(F['L']['K'][0, 0]); fv = {}
        for a in XF.ARMS:
            fr = F[a]
            if 'L' in fr['windows']:
                Pm, M, _ = pinhole_map(fr['rgb'].shape[:2], fr['K'], 0., seed=ci); o = XS.window_solve(Pm, M, fr['windows']['L'], fr['K'], float(F['_photo']['K'][0, 0])); fv[a] = XS.fov_over(o['f_orig'], xref)
        true = XS.fov_over(float(F['_photo']['K'][0, 0]), xref); spread = max(abs(v-true) for v in fv.values())
        res('as expected' if spread < 1e-3 else 'ISSUE', f'camera {hw}: implied view on L\'s window at kappa 0', f'true {true:.3f} degrees; largest difference over arms {spread:.1e}')
        # L's window in T against L's own frame: the same view, in T pixels
        x0, y0, ww, hh = F['_photo']['window']; s = F['T']['K'][0, 0]/F['L']['K'][0, 0]
        say(f'   [description] camera {hw}: L\'s window in T {ww} x {hh} at ({x0}, {y0}); L\'s view in T pixels {750*s:.2f} x {375*F["T"]["K"][1, 1]/F["L"]["K"][1, 1]:.2f}; HC {F["HC"]["rgb"].shape[:2]}, tokens T {F["T"]["tokens"]} L {F["L"]["tokens"]} HC {F["HC"]["tokens"]} RL {F["RL"]["tokens"]}')


def test_ppoffset():
    say('\n--- ppoffset: planted principal-point offsets on a 375 x 1242 frame (true focal 736 px, kappa -.15)')
    hw = (375, 1242); rect_L = (244, 0, 754, 375)
    for dx, dy in ((.5, 0.), (0., .5), (5., -3.), (-11.4, -14.6), (20., 10.)):
        K = np.array([[736., 0, 621+dx], [0, 736., 187.5+dy], [0, 0, 1]]); Kc = K.copy(); Kc[0, 2], Kc[1, 2] = 621, 187.5
        Pm, M, _ = pinhole_map(hw, K, -.15, seed=3)
        a = XS.window_solve(Pm, M, rect_L, K, 721.54)['v']; b = XS.window_solve(Pm, M, rect_L, Kc, 721.54)['v']; c = XS.window_solve(Pm, M, (0, 0, 1242, 375), Kc, 721.54)['v']
        mo = math.log(XS.moge_solve(Pm, M)['f_px']/736.)
        res('as expected' if abs(a+.15) < 1e-4 else 'ISSUE', f'offset ({dx:+.1f}, {dy:+.1f}) px', f'window solve with the true centre v {a:+.5f}; with the frame centre assumed: L window {b:+.5f}, whole frame {c:+.5f}; MoGe\'s own whole-frame solve {mo:+.5f}')


class Stub:
    """Stands in for x23_run.Net: returns a given affine map; 'infer' outputs from MoGe's own solve on it (CPU)."""
    def __init__(self):
        self.maps = {}

    def __call__(self, rgb, tokens, fov, where):
        Pm, M, m = self.maps[where]; out = {}
        import x23_run as XR
        for c, fv in (('U', None), ('K', fov), ('X', XR.fov_x110(fov))):
            mo = XS.moge_solve(Pm, M, fv); d = XS.depth_from(Pm, mo['shift'], m).astype(np.float32); d[~(d > 0)] = np.nan; out[c] = (d, M & (d > 0), mo['fov'])
        lg = torch.where(torch.from_numpy(M), torch.tensor(6.), torch.tensor(-6.)); self.seconds = 0.
        return out, dict(points=torch.from_numpy(Pm), prob=torch.sigmoid(lg), logits=lg, m=m)


def test_sides():
    import x23_run as XR
    say('\n--- sides: x23_run.one_pass with a stub network on the real frames (2011_09_26 camera), a bent (not pinhole) map')
    L = XF.synthetic_loader(); hw, Kc = cams()[0]; q = XF.synthetic_instance(1, hw, Kc); dq = XF.synthetic_instance(2, hw, Kc); dT = XF.x17.frames(dq, L)['T'][0]
    F = XF.build(q, L, dict(T=dT, id='d', flag='same_day')); fT = F['T']; f_photo = float(F['_photo']['K'][0, 0]); xref = F['L']['rgb'].shape[1]/2*f_photo/float(F['L']['K'][0, 0])
    x0, y0, ww, hh = fT['windows']['L']; side = XF.sides_mask(fT['rgb'].shape[:2], fT['windows']['L'])
    PT, MT, _ = pinhole_map(fT['rgb'].shape[:2], fT['K'], -.1, seed=5, distort=.08); net = Stub(); m = 9.
    net.maps['T'] = (PT, MT, m); rT, _, Mt = XR.one_pass(net, fT, f_photo, xref, 'T'); mTw = Mt[y0:y0+hh, x0:x0+ww].clone()
    # fills that change only the outside of the window: another focal, junk, negative z, the mask off
    Pj = PT.copy(); Pj[side] = np.random.default_rng(1).normal(0, 3, (int(side.sum()), 3)).astype(np.float32); Mj = MT.copy(); Mj[side] = False
    Pf, _, _ = pinhole_map(fT['rgb'].shape[:2], fT['K'], -.4, seed=6); Pf[~side] = PT[~side]
    Pn = PT.copy(); Pn[side, 2] = -5.
    for name, (Pm, M) in (('outside: junk xyz, mask off', (Pj, Mj)), ('outside: a pinhole at another focal (kappa -.4)', (Pf, MT)), ('outside: negative z', (Pn, MT))):
        net.maps['MI'] = (Pm, M, m); r, _, _ = XR.one_pass(net, F['MI'], f_photo, xref, 'MI', mTw)
        d = max(abs(r['win']['L'][k]-rT['win']['L'][k]) for k in ('v', 'e_U', 'e_K', 'e_X')); dh = abs(r['win']['HC']['v']-rT['win']['HC']['v'])
        res('as expected' if d == 0. else 'ISSUE', f'fill changes the map {name}', f'largest change of v, e_U, e_K, e_X on L\'s window {d:.1e}; v on HC\'s rows (which include the sides) moves {dh:.1e}')
    # the mask switched off inside the window, 40 px at its left and right edges: v moves; the T-mask line gives T's v back
    Mi = MT.copy(); Mi[:, x0:x0+40] = False; Mi[:, x0+ww-40:x0+ww] = False
    net.maps['GR'] = (PT, Mi, m); r, _, _ = XR.one_pass(net, F['GR'], f_photo, xref, 'GR', mTw)
    res('as expected' if abs(r['win']['L']['v_Tmask']-rT['win']['L']['v']) < 1e-9 else 'ISSUE', 'fill switches the mask off 40 px inside both window edges',
        f'v moves by {r["win"]["L"]["v"]-rT["win"]["L"]["v"]:+.4f} (bent map); with T\'s mask (v_Tmask) {r["win"]["L"]["v_Tmask"]-rT["win"]["L"]["v"]:+.1e}')
    res('description', 'one_pass record on T', f'v on L\'s window {rT["win"]["L"]["v"]:+.4f}, on the whole frame {rT["win"]["full"]["v"]:+.4f}, on HC\'s rows {rT["win"]["HC"]["v"]:+.4f}; '
        f'G4 fields: fov_frame - infer fov {rT["win"]["full"]["fov_frame"]-rT["infer"]["fov_U"]:+.1e}, rel_U {rT["frame"]["rel_U"]:.1e}, rel_K {rT["frame"]["rel_K"]:.1e}; ident D_obs {rT["ident"]["D_obs"]:+.3f} m, D_pred {rT["ident"]["D_pred"]:+.3f} m')


def bottom_fake(kb):
    import x23_run as XR

    class BottomCue(XR.FakeMoGe):
        """The builder's 'camera' fake (focal read from the ruler; exp(-.12) when no side stripes are seen) and, in addition, exp(+kb) when the
        near-road cue in the frame's bottom rows (period-5 stripes, central columns) is not seen. Both are content of the same camera."""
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
    def f(k, cam, scene_period=None):
        q = orig(k, cam, scene_period); img = q['image'].copy(); H, W = img.shape[:2]; y, x = np.mgrid[:H, :W]
        sel = (y >= int(.85*H)) & (np.abs(x+.5-W/2) < .25*W); g = img[..., 1].astype(np.float64)
        g[sel] = 120+60*np.sin(2*np.pi*x[sel]/5.); img[..., 1] = np.clip(np.round(g), 0, 255).astype(np.uint8); q['image'] = img
        return q
    return f


def test_bottom():
    import x23_run as XR
    say('\n--- bottom: dry run, content fake: side stripes (lost by the width cut) and a near-road cue in the bottom rows (lost by the height cut)')
    op, of = XR.fake_photo, XR.FakeMoGe; XR.fake_photo = bottom_photo(op); XR.FakeMoGe = bottom_fake(.12)
    try:
        for veto in (True, False):
            d = f'{OUT}/dry_bottom_veto_{"on" if veto else "off"}'; shutil.rmtree(d, ignore_errors=True); buf = io.StringIO(); XA.V2_VETO = veto; t0 = time.time()
            with contextlib.redirect_stdout(buf):
                code, r = XR.dry_run(d, 'camera', 10)
            open(f'{d}.log', 'w').write(buf.getvalue()); G = r['gates']; v = r['all']['v']
            detail = (f'gates {"all hold" if all(g for g, _ in G.values()) else [k for k, (g, _) in G.items() if not g]}; shares ' + '; '.join(f'{f} {v["share"][f][0]:+.2f}' for f in XA.FILLS)
                      + f'; D_W {v["D_W"][0]:+.3f}, D_H {v["D_H"][0]:+.3f}, rho {v["rho"][0]:+.2f} [{v["rho"][1]:+.2f}, {v["rho"][2]:+.2f}]; verdict 1 "{r["v1"]}", verdict 2 "{r["v2"]}", ANSWER "{r["answer"]}" ({time.time()-t0:.0f} s)')
            bad = r['v2'] == 'aspect-driven' or r['answer'] != 'content, camera level'
            res('ISSUE' if bad else 'as expected', f'V2_VETO {veto}', detail)
            shutil.rmtree(d)
    finally:
        XR.fake_photo, XR.FakeMoGe = op, of; XA.V2_VETO = True


def test_verify():
    """x23_run.verify on exact pinhole maps (v = kappa on every window at full size): how far the half-size repeat moves v by itself."""
    import x23_run as XR
    say('\n--- verify: x23_run.verify on exact pinhole maps stored by one_pass (a stub network), kappa -.15')
    L = XF.synthetic_loader(); hw, Kc = cams()[0]; q = XF.synthetic_instance(1, hw, Kc); F = XF.build(q, L); f_photo = float(F['_photo']['K'][0, 0])
    xref = F['L']['rgb'].shape[1]/2*f_photo/float(F['L']['K'][0, 0]); d = f'{OUT}/verify_bias'; shutil.rmtree(d, ignore_errors=True); os.makedirs(f'{d}/maps'); net = Stub(); rows = []
    for n, a in enumerate(('T', 'L', 'P2', 'HC')):
        fr = F[a]; net.maps[a] = pinhole_map(fr['rgb'].shape[:2], fr['K'], -.15, seed=2)[:2]+(9.,); r, mp, _ = XR.one_pass(net, fr, f_photo, xref, a)
        r = dict(id='p', idx=n, scene='s', day='d', arm=a) | r; rows.append(r)
        with open(f'{d}/maps/{n:02d}_{a}.npz', 'wb') as fh:
            np.savez_compressed(fh, id='p', arm=a, **mp)
    open(f'{d}/records.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in rows)
    for n, a in enumerate(('T', 'L', 'P2', 'HC')):
        sub = f'{d}/one_{a}'; os.makedirs(f'{sub}/maps'); shutil.copy(f'{d}/maps/{n:02d}_{a}.npz', f'{sub}/maps/'); open(f'{sub}/records.jsonl', 'w').write(json.dumps(rows[n])+'\n')
        with contextlib.redirect_stdout(io.StringIO()):
            k, worst, orphan = XR.verify(sub)
        h, w = rows[n]['hw']; hh, hw2 = int(round(h/2)), int(round(w/2)); has = 'L' in rows[n]['win']
        res('description', f'{a} ({h} x {w}, half {hh} x {hw2}: row scale {hh/h:.5f}, column scale {hw2/w:.5f})',
            (f'full-size v on L\'s window {rows[n]["win"]["L"]["v"]:+.5f}; verify\'s largest half-size difference {worst:.4f} (of the .005 allowed)' if has else 'no L window: verify does not repeat a solve'))
    shutil.rmtree(d)


def low2(t):
    """The two-sided 'low' proposed in review round 2: |share| <= .2 with the CI inside (-.35, .35)."""
    s, lo, hi = t
    return 'low' if abs(s) <= .2 and lo > -.35 and hi < .35 else 'high' if s >= .5 and lo > .3 else 'middle'


def test_lowsim():
    """What the two-sided 'low' costs in decisiveness: planted shares SW 0 (camera level) or all 0 (shape), X17-like cut (-.17, sd .029)."""
    say('\n--- lowsim: share of runs in which SW (shares 0) is marked "low", one-sided rule (RULES) against two-sided (proposed); 200 runs each')
    ids, drives, days = cohort(); B = XA.Boot(drives); n = len(drives)
    for noise in (.03, .06, .10):
        r = np.random.default_rng(int(noise*1000)); a = b = 0
        for _ in range(200):
            c = -.17+r.normal(0, .029, n); s = r.normal(0, noise, n); t = B.ratio(s, c)
            a += XA.mark(t) == 'low'; b += low2(t) == 'low'
        res('description', f'fill noise {noise:.2f} per photo', f'SW marked low: one-sided {a}/200, two-sided {b}/200')


def main(argc: int, *argv: str) -> int:
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); want = set(argv[1:]) - {'all'} or {'marks', 'geometry', 'ppoffset', 'sides', 'verify', 'lowsim', 'bottom'}
    say(f'X23 review round 2 tests; torch {torch.__version__}; cv2 stand-in {P["cv2_standin"]}; device {x23_paths.device()}')
    for k, f in (('marks', test_marks), ('geometry', test_geometry), ('ppoffset', test_ppoffset), ('sides', test_sides), ('verify', test_verify), ('lowsim', test_lowsim), ('bottom', test_bottom)):
        if k in want:
            f()
    n = {k: sum(1 for s in LOG if s.startswith(f'[{k}]')) for k in ('as expected', 'ISSUE', 'description')}
    say(f'\n{n["as expected"]} as expected, {n["ISSUE"]} issues, {n["description"]} descriptions; {time.time()-t0:.0f} s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
