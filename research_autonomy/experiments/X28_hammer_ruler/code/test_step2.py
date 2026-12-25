"""X28: made-up geometry through step2_pnp.py's functions (needs OpenCV; runs on iLab). No photo, depth or pose is read.
usage: python test_step2.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step2_pnp as T  # noqa: E402


def scene(rng, K, n=600, t=(.06, -.01, .02), rv=(.02, -.05, .01), noise=.3):
    import cv2
    uv = np.c_[rng.uniform(50, 1800, n), rng.uniform(50, 780, n)]; ray = np.c_[(uv-K[:2, 2])/K[[0, 1], [0, 1]], np.ones(n)]
    nn = np.array([0, -.6, -.8]); nn /= np.linalg.norm(nn); z = -.7/(ray @ nn); obj = rng.random(n) < .3; z[obj] -= rng.uniform(.03, .15, obj.sum())
    P = ray*z[:, None]; R, _ = cv2.Rodrigues(np.array(rv)); t = np.array(t); Q = P @ R.T+t; q = Q @ K.T; pb = q[:, :2]/q[:, 2:]+rng.normal(0, noise, (n, 2))
    return uv, pb, z, Q[:, 2], obj, np.linalg.norm(t)


def main(argc: int, *argv: str) -> int:
    rng = np.random.default_rng(3); K = np.array([[1322.8, 0, 952.], [0, 1318.2, 433.], [0, 0, 1]])
    pa, pb, z, zb, obj, tn = scene(rng, K)
    dist = T.pnp_dist(T.lift(pa, z, K), pb, K); print(f'|t| true {tn:.5f}, PnP {dist:.5f}'); assert abs(dist/tn-1) < .02
    back = T.pnp_dist(T.lift(pb, zb, K), pa, K); print(f'backward {back:.5f}; forward-backward ln {np.log(dist/back):+.4f}'); assert abs(np.log(dist/back)) < .02
    d9 = T.pnp_dist(T.lift(pa, z*.9, K), pb, K); print(f'A x .90 against the backward solve: {np.log(d9/back):+.4f}'); assert abs(np.log(d9/back)-np.log(.9)) < .02
    d, nrm, off = T.plane(T.lift(pa, z, K)); tab = d <= T.PLANE_IN; print('plane inliers', int(tab.sum()), 'of', int((~obj).sum()), 'table points; normal', np.round(nrm, 3), 'distance', round(off, 3))
    assert (tab == ~obj).mean() > .95 and nrm[2] < 0 and abs(off-.7) < .01
    zt = np.where(tab, z*.9, z); dt = T.pnp_dist(T.lift(pa, zt, K)[tab], pb[tab], K); dtb = T.pnp_dist(T.lift(pa, z, K)[tab], pb[tab], K)
    print(f'table x .90 on the table reading: {np.log(dt/dtb):+.4f}'); assert abs(np.log(dt/dtb)-np.log(.9)) < .01
    # depth_ok on a made-up map: a step edge is refused, flat parts kept
    dm = np.full((50, 60), .7); dm[:, 30:] = .5; dm[10, 10] = 0; ok, zz = T.depth_ok(dm, np.array([[5., 5.], [30., 20.], [10., 10.], [45., 40.], [.5, .5]])); print('depth_ok', ok, zz); assert list(ok) == [True, False, False, True, False]
    # noisy pairs: forward-backward scatter gives a standard error; the check passes on consistent pairs and fails on asymmetric ones
    def pairs(asym):
        R = []
        for k in range(70):
            s = f'scene{[2, 3, 4, 5, 8, 9, 10][k % 7]}_traj1_1/{k:06d}'; pa, pb, z, zb, obj, tn = scene(np.random.default_rng(100+k), K, noise=1.0)
            zb2 = zb*(1.05 if (asym and k % 7 < 3) else 1.)                                       # three scenes whose B truth is 5% farther: forward and backward disagree
            f = T.pnp_dist(T.lift(pa, z, K), pb, K); b = T.pnp_dist(T.lift(pb, zb2, K), pa, K); fp = T.pnp_dist(T.lift(pa, z*.9, K), pb, K)
            R.append(dict(a=s, b=s, run='main', fb=dict(all=float(np.log(f/b)), table=float(np.log(f/b))), fb_planted=float(np.log(fp/b)), mech_all=float(np.log(fp/f)), mech_table=float(np.log(.9)), table_plant_seen_globally=-.07))
        return R
    lines, ok = T.control_summary(pairs(False), 70); print('\n'.join(lines)); assert ok
    lines, ok = T.control_summary(pairs(True), 70); print(lines[-4]); assert not ok
    c = ['scene5', 'scene10']; ss = ['scene2', 'scene3', 'scene4', 'scene5', 'scene8', 'scene9', 'scene10']
    mk = lambda v, n=25, sd=.01: {s: list(np.random.default_rng(k).normal(v[k], sd, n)) for k, s in enumerate(ss)}
    fb = mk([0]*7, 25, .01)
    assert T.scene_marks(mk([0]*7), fb, c)[0] == 'AGREE'
    assert T.scene_marks(mk([0]*7), fb | {'scene5': list(np.random.default_rng(1).normal(0, .2, 25))}, c)[0] == 'CANNOT SAY'      # a carrying scene too imprecise for AGREE
    assert T.scene_marks(mk([-.1]*7), fb, c)[0] == 'TOO NEAR'
    noisy = {s: list(np.random.default_rng(k).normal(0, .3, 25)) for k, s in enumerate(ss)}
    assert T.scene_marks(mk([-.1]*7), noisy, c)[0] == 'CANNOT SAY'                                                              # every scene dropped: SE above .03
    assert T.scene_marks(mk([0, 0, 0, -.12, 0, 0, -.12]), fb, c)[0] == 'TOO NEAR (per-scene)'
    assert T.scene_marks(mk([0, 0, 0, -.12, 0, 0, -.12]), fb, c, use_per_scene=False)[0] == 'CANNOT SAY'
    assert T.scene_marks(mk([0, 0, 0, -.05, 0, 0, -.05]), fb, c)[0] == 'CANNOT SAY'
    assert T.scene_marks(mk([.1]*7), fb, c)[0].startswith('CANNOT SAY (description: TOO FAR')
    assert T.scene_marks(mk([0]*7, n=10), fb, c)[0].startswith('CANNOT SAY (floor')                                                # fewer than 20 pairs per scene
    three = {s: v for s, v in mk([0, 0, 0, -.12, 0, 0, -.12]).items() if s in ('scene2', 'scene5', 'scene10')}
    F = ['scene2', 'scene5', 'scene10']
    assert T.scene_marks(three, fb, c, two_scene=True, fetched=F)[0] == 'TOO NEAR (per-scene)' and T.scene_marks(three, fb, c)[0].startswith('CANNOT SAY (floor')
    zero3 = {s: v for s, v in mk([0]*7).items() if s in F}
    assert T.scene_marks(zero3, fb, c, two_scene=True, fetched=F)[0] == 'AGREE (fetched scenes only)'
    assert T.scene_marks(zero3 | {'scene2': zero3['scene2'][:10]}, fb, c, two_scene=True, fetched=F)[0] == 'CANNOT SAY'                    # a fetched scene with 10 values is not read
    f40 = {s: list(np.random.default_rng(k).normal(0, .045, 40)) for k, s in enumerate(F)}
    assert T.scene_marks(f40, f40, c, two_scene=True, fetched=F, block=1)[0] == 'AGREE (fetched scenes only)' and T.scene_marks(f40, f40, c, two_scene=True, fetched=F, block=5)[0] == 'CANNOT SAY'
    try: T.scene_marks(mk([0]*7), fb, []); raise SystemExit('carry=[] accepted')
    except AssertionError: pass
    assert T.step2_mark({'global': 'AGREE', 'table': 'AGREE'}, {}, True, False) == 'AGREE'
    assert T.step2_mark({'global': 'AGREE', 'table': 'AGREE'}, {}, True, True) == 'CANNOT SAY'
    assert T.step2_mark({'global': 'TOO NEAR', 'table': 'AGREE'}, {}, False, False) == 'CANNOT SAY'
    assert T.step2_mark({'global': 'CANNOT SAY', 'table': 'TOO NEAR (per-scene)'}, {}, True, False).startswith('TOO NEAR (2a table')
    assert T.step2_mark({}, {'dtof': 'TOO NEAR (per-scene)'}, True, False) == 'CANNOT SAY' and T.step2_mark({}, {'dtof': 'TOO NEAR (per-scene)', 'itof': 'TOO NEAR (per-scene)'}, True, False) == 'TOO NEAR (2b dtof: TOO NEAR (per-scene), 2b itof: TOO NEAR (per-scene))'
    # run summary on made-up pose results
    Rr = []
    for k in range(280):
        s = ss[k % 7]; nk = '_naked' if k % 2 else ''; v = -.1 if s in c else 0.; e = np.random.default_rng(k).normal(0, .01)
        Rr.append(dict(a=f'{s}_traj1{nk}_1/{k:06d}', b='x', eps=0., run='main', normal=[0, -.6, -.8] if k % 9 else [1, 0, 0], ln_s=dict(all=v+e, table=v, off=v), fb=dict(all=e, table=e, off=e)))
    Rr += [dict(r, run='focal', eps=.02, ln_s={k: v+.01 for k, v in r['ln_s'].items()}) for r in Rr[:70]]
    out, words = T.run_summary(Rr, c, {s: .4 for s in ss}, True); print('\n'.join(out)); assert words['global'] == 'TOO NEAR (per-scene)' and words['table'] == 'TOO NEAR (per-scene)' and 'off-plane (description)' not in words
    jobs = T.jobs_of([dict(a='scene5_traj1_1/000000', b='scene5_traj1_1/000010', usable=True, ln=.02, n=80), dict(a='scene2_traj1_1/000000', b='scene2_traj1_1/000010', usable=True, ln=0., n=80), dict(a='scene2_traj1_1/000010', b='scene2_traj1_1/000020', usable=False, n=70)], 'run')
    assert [j[4] for j in jobs] == ['main', 'main', 'focal', 'desc'] and jobs[2][3] == .02, jobs
    print('ALL TESTS PASS'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
