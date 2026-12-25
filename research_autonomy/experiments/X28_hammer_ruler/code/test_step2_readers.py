"""X28: made-up files through step2_readers and step2_run.c4_summary (needs OpenCV; runs on iLab). No file of the release is read.
usage: python test_step2_readers.py <scratch folder>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step2_readers as SR  # noqa: E402
import step2_run as S2  # noqa: E402


def rotz(a, ax):
    import cv2
    v = np.zeros(3); v[ax] = np.radians(a); return cv2.Rodrigues(v)[0]


def main(argc: int, *argv: str) -> int:
    import cv2
    tmp = argv[1]; rng = np.random.default_rng(0)
    # poses written in both conventions, in millimetres
    rec = 'scene5_traj1_1'; os.makedirs(f'{tmp}/{rec}/l515_rgb/_pose', exist_ok=True); C = {}; Rc = {}
    for k in range(6):
        f = f'{k*10:06d}'; R = rotz(4*k, 1) @ rotz(3*k, 0); c = np.array([.02*k, .01*k, .5]); C[f'{rec}/{f}'] = c; Rc[f'{rec}/{f}'] = R   # camera-to-world
        T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = -R.T @ c*1000                                            # stored as world-to-camera, in mm
        np.savetxt(f'{tmp}/{rec}/l515_rgb/_pose/{f}.txt', T)
    pairs = [(f'{rec}/{k*10:06d}', f'{rec}/{(k+1)*10:06d}') for k in range(5)]
    pnp = {(a, b): Rc[b].T @ Rc[a] for a, b in pairs}                                                        # what PnP returns: A to B
    conv, share = SR.decide_convention(pairs, tmp, pnp); print('convention', conv, share); assert conv == ('w2c', 'cv')
    P = SR.Poses(tmp, *conv[:1], 1., conv[1]); unit, med = SR.decide_unit([P.robot_centre_distance(a, b) for a, b in pairs]); print('unit', unit, med); assert unit == .001
    P = SR.Poses(tmp, conv[0], unit, conv[1]); d = P.robot_centre_distance(*pairs[0]); assert abs(d-np.linalg.norm(C[pairs[0][1]]-C[pairs[0][0]])) < 1e-9
    pnp_gl = {(a, b): SR.FLIP @ R @ SR.FLIP for (a, b), R in pnp.items()}                                   # the same poses, if the files used OpenGL camera axes
    assert SR.decide_convention(pairs, tmp, pnp_gl)[0] == ('w2c', 'gl'); print('OpenGL axes recognised')
    assert np.allclose(P.relative_rotation(*pairs[2]), pnp[pairs[2]])
    T0 = np.loadtxt(f'{tmp}/{rec}/l515_rgb/_pose/000000.txt'); np.savetxt(f'{tmp}/{rec}/l515_rgb/_pose/000000.txt', T0.T)
    try: SR.mat(f'{tmp}/{rec}/l515_rgb/_pose/000000.txt'); raise SystemExit('a transposed pose was accepted')
    except ValueError: print('a transposed (column-major) pose is refused')
    np.savetxt(f'{tmp}/{rec}/l515_rgb/_pose/000000.txt', T0)
    print('a convention that cannot be told apart reads None:', SR.decide_convention(pairs, tmp, {k: np.eye(3) for k in pnp})[0])
    assert SR.decide_unit([5e-5])[0] is None and SR.decide_unit([.05])[0] == 1.
    # D-ToF into the RGB view: a made-up plane seen by both cameras; truth against truth picks the right direction
    os.makedirs(f'{tmp}/{rec}/l515_depth/_gt', exist_ok=True); os.makedirs(f'{tmp}/{rec}/l515_depth/depth', exist_ok=True); os.makedirs(f'{tmp}/{rec}/l515_rgb/_gt', exist_ok=True); os.makedirs(f'{tmp}/{rec}/extrinsics', exist_ok=True)
    Kd = np.array([[732.3, 0, 481.], [0, 734., 418.6], [0, 0, 1]]); Kr = np.array([[661.4, 0, 476.], [0, 659.1, 216.5], [0, 0, 1]]); hd, wd, hr, wr = 768, 960, 416, 928
    T = np.eye(4); T[:3, :3] = rotz(1.5, 0); T[:3, 3] = [-.0005, .014, -.0026]; np.savetxt(f'{tmp}/{rec}/extrinsics/l515_depth_to_rgb.txt', T); np.savetxt(f'{tmp}/{rec}/l515_depth/intrinsics.txt', Kd)
    n = np.array([0, -.6, -.8]); n /= np.linalg.norm(n); dp = .6
    def plane_depth(K, h, w, Rw=np.eye(3), tw=np.zeros(3)):
        y, x = np.mgrid[:h, :w]; r = np.stack([(x+.5-K[0, 2])/K[0, 0], (y+.5-K[1, 2])/K[1, 1], np.ones((h, w))], -1)
        nn = Rw @ n; dd = dp+nn @ tw*0 - (nn @ tw); z = dd/-(r @ nn); return np.where(z > 0, z, 0)
    zd = plane_depth(Kd, hd, wd); Rr, tr = T[:3, :3], T[:3, 3]
    nr = Rr @ n; dr = dp - nr @ tr                                                                            # the plane in the RGB camera's frame: nr . X = -dr
    y, x = np.mgrid[:hr, :wr]; r = np.stack([(x+.5-Kr[0, 2])/Kr[0, 0], (y+.5-Kr[1, 2])/Kr[1, 1], np.ones((hr, wr))], -1); zr = dr/-(r @ nr); zr = np.where(zr > 0, zr, 0)
    cv2.imwrite(f'{tmp}/{rec}/l515_depth/_gt/000000.png', np.round(zd*1000).astype(np.uint16)); cv2.imwrite(f'{tmp}/{rec}/l515_rgb/_gt/000000.png', np.round(zr*1000).astype(np.uint16))
    cv2.imwrite(f'{tmp}/{rec}/l515_depth/depth/000000.png', np.round(zd*1000*1.05).astype(np.uint16))      # a sensor 5% farther
    np.savetxt(f'{tmp}/{rec}/l515_depth/intrinsics.txt', Kd-np.array([[0, 0, .5], [0, 0, .5], [0, 0, 0]]))       # the release writes pixel centres at whole numbers
    inv, r0, r1 = SR.extrinsic_direction(tmp, f'{rec}/000000', Kr, (hr, wr)); print(f'extrinsic direction: as given {r0:.5f}, inverted {r1:.5f}'); assert r0 < .002 < r1 and not inv
    s = SR.tof_in_rgb(tmp, f'{rec}/000000', Kr, (hr, wr), inv); k = (s > 0) & (zr > 0)
    v = np.median(np.log(zr[k]/s[k])); print(f'D-ToF 5% farther, read in the RGB view: ln(truth / sensor) {v:+.4f} (expected -.0488)'); assert abs(v-np.log(1/1.05)) < .003
    # C4 statistic and summary
    a = rng.uniform(.4, 1., (100, 120)); assert abs(SR.c4_frame(a, a*1.02)['med']-np.log(1.02)) < 1e-9 and SR.c4_frame(a, a)['within'] == 1.
    ids = [f'scene{s}_traj1_1/{k:06d}' for s in (2, 5, 10) for k in range(0, 300, 10)]
    base = dict(med=0., within=.99, p5=-.002, p95=.002, plant95=float(np.log(.95)), shift_up=0., shift_down=0., shift_left=0., shift_right=0.)
    R = [dict(base, id=i) for i in ids]; out, mk = S2.c4_summary(R, ids); print('\n'.join(out)); assert mk == 'SAME METRES'
    ids2 = [f'scene{s}_traj1_1/{k:06d}' for s in (2, 3, 4, 8, 9, 10) for k in range(0, 1230, 10)]+[f'scene5_traj1_1/{k:06d}' for k in range(0, 380, 10)]
    R = [dict(base, id=i, med=(-.3 if i.startswith('scene5') else 0.)) for i in ids2]; _, mk = S2.c4_summary(R, ids2); print(mk); assert mk.startswith('MISMATCH (scale: scene5')    # the review's hidden-scene case
    R = [dict(r, p5=-.2, p95=.1) for r in R]; _, mk = S2.c4_summary(R, ids2); print(mk); assert mk.startswith('MISMATCH (structured')
    R = [dict(base, id=i, med=float(np.log(1000))) for i in ids]; _, mk = S2.c4_summary(R, ids); print(mk); assert mk.startswith('UNIT DIFFERENCE')
    R = [dict(base, id=i, plant95=0.) for i in ids]; _, mk = S2.c4_summary(R, ids); assert mk.startswith('UNCLEAR')
    print('ALL TESTS PASS'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
