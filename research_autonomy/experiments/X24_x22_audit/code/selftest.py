"""X24 self-test, no model and no GPU.
usage: python selftest.py [--io]     --io also runs the reading tests against MoGe's own reader and writer (needs OpenCV: run it on the cluster,
                                     with VO set). Without --io: score, camera, compare logic and G1, which run anywhere."""
import json
import math
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402
import x24_io as io24  # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name} {detail}', flush=True)
    if not ok:
        FAILS.append(name)


def test_score():
    rng = np.random.default_rng(1)
    t = rng.uniform(1, 80, (60, 90))
    t[:3] = np.nan; t[3, :5] = np.inf; t[4, :5] = 0
    p = t*math.exp(.1)
    e, n, nt, cov = io24.score(p, t)
    check('score: pred = truth x e^.1 gives .1', e is not None and abs(e - .1) < 1e-12, f'{e}')
    check('score: unknown, infinite and zero truth are not measured', nt == 60*90 - 3*90 - 10, f'{nt}')
    q = p.copy(); m = io24.measured(t); idx = np.flatnonzero(m.ravel())
    q.ravel()[idx[:int(.005*len(idx))]] = np.nan
    e2, n2, nt2, c2 = io24.score(q, t)
    check('score: 0.5% missing prediction is scored', e2 is not None and c2 >= .99, f'{c2:.4f}')
    q.ravel()[idx[:int(.02*len(idx))]] = -1
    e3, _, _, c3 = io24.score(q, t)
    check('score: 2% missing prediction is lost', e3 is None and c3 < .99, f'{c3:.4f}')
    mask = np.zeros_like(m); mask[10:20] = True
    e4, n4, nt4, _ = io24.score(p, t, mask)
    check('score: a mask restricts the points', nt4 == int((mask & m).sum()) and abs(e4 - .1) < 1e-12)
    r = np.log(np.array([1, 2, 4, 8.]))
    e5, *_ = io24.score(np.exp(r), np.ones(4))
    check('score: even count takes the mean of the two middle values', abs(e5 - (math.log(2) + math.log(4))/2) < 1e-12)


def test_camera():
    Kn = np.array([[.5, 0, .5], [0, 1.0, .5], [0, 0, 1]])
    K = io24.K_pixels(Kn, 300, 600)
    check('camera: fx = .5 W gives 90 degrees', abs(io24.fov_x_deg(K, 600) - 90) < 1e-9)
    check('camera: centre .5 maps to (W-1)/2', abs(K[0, 2] - 299.5) < 1e-12 and abs(K[1, 2] - 149.5) < 1e-12)
    t = np.full((10, 10), 2.0); t[0, 0] = 2.0*1001
    check('far cut: a point beyond 1000 x the 1st percentile is counted', io24.far_cut_count(t) == 1)


def fake_x22(photos, seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for p in photos:
        for mo in compare.MODELS:
            for c in compare.CAMS:
                k = (p['set'], p['id'], 'W', mo, c)
                out[k] = dict(set=p['set'], id=p['id'], place=p['place'], frame='W', model=mo, cam=c, e=float(rng.normal(0, .2)), n=1000, n_truth=1000,
                              fed=[10, 20], tokens=3600 if mo in compare.MOGE_LIKE else None, fov_true=50.0)
    return out


def noisy(x22, sd=.0005, seed=11):
    rng = np.random.default_rng(seed)
    return {k: dict(v, e=v['e'] + float(rng.normal(0, sd))) for k, v in sorted(x22.items())}


def test_compare():
    photos = [dict(set=s, id=f'{s}_{i}', place=f'{s}_p{i % 3}') for s, n in (('HAMMER', 9), ('KITTI', 6), ('NYUv2', 3), ('ETH3D', 2), ('iBims-1', 3), ('DDAD', 3))
              for i in range(n)]
    x22 = fake_x22(photos)
    ok, r = compare.g3(x22, photos)
    check('compare: every G3 plant gives its expected marks', ok, str(r))
    mine = noisy(x22)
    _, marks, _ = compare.judge(mine, x22, photos)
    check('compare: noise of .0005 is "same" everywhere', all(v == 'REPRODUCED' for v in marks.values()), str(marks))
    m = {k: dict(v) for k, v in mine.items()}
    for k in m:
        if k[0] == 'DDAD' and k[3] == 'unidepth_v2' and k[4] == 'K':
            m[k]['e'] += .05
    _, mk, _ = compare.judge(m, x22, photos)
    check('compare (B1): +.05 on one small set and cell (DDAD) makes OTHER NOT REPRODUCED', mk['OTHER'] == 'NOT REPRODUCED' and mk['HAMMER'] == 'REPRODUCED', str(mk))
    m = {k: dict(v) for k, v in mine.items()}
    for k in m:
        if k[0] == 'HAMMER' and k[1] in ('HAMMER_0', 'HAMMER_3'):
            m[k]['e'] += .05
    _, mk, _ = compare.judge(m, x22, photos)
    check('compare (B2): two photos of 9 off by .05 make HAMMER NOT REPRODUCED', mk['HAMMER'] == 'NOT REPRODUCED', mk['HAMMER'])
    m = {k: dict(v) for k, v in mine.items()}
    k1 = ('KITTI', 'KITTI_0', 'W', 'moge2', 'U'); m[k1]['e'] += .03
    _, mk, _ = compare.judge(m, x22, photos)
    check('compare: one photo off by .03 makes KITTI CLOSE', mk['KITTI'].startswith('CLOSE'), mk['KITTI'])
    m = {k: dict(v) for k, v in mine.items()}
    k0 = ('NYUv2', 'NYUv2_1', 'W', 'unidepth_v2', 'K'); m[k0]['n_truth'] = 999
    _, mk, _ = compare.judge(m, x22, photos)
    check('compare: one n_truth difference makes OTHER NOT REPRODUCED', mk['OTHER'] == 'NOT REPRODUCED' and mk['HAMMER'] == 'REPRODUCED', str(mk))
    m = {k: dict(v) for k, v in mine.items()}
    m[('HAMMER', 'HAMMER_2', 'W', 'foundationgeo', 'K')]['tokens'] = 3601
    _, mk, _ = compare.judge(m, x22, photos)
    check('compare: a token difference makes HAMMER CLOSE', mk['HAMMER'].startswith('CLOSE'), mk['HAMMER'])
    m = {k: v for k, v in mine.items() if k != ('HAMMER', 'HAMMER_0', 'W', 'unik3d', 'U')}
    _, mk, miss = compare.judge(m, x22, photos)
    check('compare: a missing map gives HAMMER no mark (G4)', mk['HAMMER'].startswith('NO MARK') and len(miss['HAMMER']) == 1, mk['HAMMER'])
    m = {k: dict(v) for k, v in mine.items()}
    m[k1]['e'] = None
    _, mk, _ = compare.judge(m, x22, photos)
    check('compare: a lost map (e = null) gives KITTI no mark', mk['KITTI'].startswith('NO MARK'), mk['KITTI'])
    # code identity (B4)
    here = compare.HERE
    good = {'run.py': compare.sha(os.path.join(here, 'run.py')), 'x24_io.py': compare.sha(os.path.join(here, 'x24_io.py')), **compare.SHARED}
    runs = [dict(run='start', model=mo, code=dict(good), index_sha256='abc') for mo in compare.MODELS]
    check('identity: committed code and X22\'s shared files pass', compare.identity(runs, {'index_sha256': 'abc'})[0])
    bad = [dict(r) for r in runs]; bad[2] = dict(bad[2], code=dict(good, **{'run.py': '0'*64}))
    check('identity: another run.py fails', not compare.identity(bad, {'index_sha256': 'abc'})[0])
    check('identity: a second start record (a restart) fails', not compare.identity(runs + [runs[0]], {'index_sha256': 'abc'})[0])
    check('identity: another cache index fails', not compare.identity(runs, {'index_sha256': 'xyz'})[0])
    # G1 against a made-up published file
    gates = [dict(set=s, id=f'{s}_g{i}', place='p') for s, n in (('HAMMER', 4), ('KITTI', 4), ('NYUv2', 3), ('iBims-1', 3)) for i in range(n)]
    runs_ = [mo + x for mo in compare.MODELS for x in ('', '_withK')]
    E = np.random.default_rng(5).normal(0, .2, (len(gates), len(runs_)))
    with tempfile.TemporaryDirectory() as d:
        npz = os.path.join(d, 'e.npz')
        np.savez(npz, E=E, runs=np.array(runs_), ds=np.array([p['set'] for p in gates]), fn=np.array([p['id'] for p in gates]), pl=np.array(['p']*len(gates)))
        mineL = {}
        for i, p in enumerate(gates):
            for j, r in enumerate(runs_):
                mo, c = (r[:-6], 'K') if r.endswith('_withK') else (r, 'U')
                mineL[(p['set'], p['id'], 'L', mo, c)] = dict(e=float(E[i, j]) + .0003)
        ok1, sb, _ = compare.g1(mineL, gates, npz)
        check('G1: .0003 off everywhere passes', ok1 and not sb)
        k3 = ('iBims-1', 'iBims-1_g0', 'L', 'moge2', 'K'); k4 = ('iBims-1', 'iBims-1_g1', 'L', 'moge2', 'K')
        mineL[k3]['e'] += .02; mineL[k4]['e'] += .02
        ok2, sb2, _ = compare.g1(mineL, gates, npz)
        check('G1 (B3): two iBims-1 photos off by .02 fail only that set; the 40-photo limit holds', ok2 and sb2 == {'iBims-1'}, str(sb2))
        del mineL[k3]
        ok3, _, r3 = compare.g1(mineL, gates, npz)
        check('G1: a missing cut photo fails globally', not ok3 and r3[('moge2', 'K')]['missing'] == 1)


def test_io():
    VO = os.environ.get('VO', f"/common/users/{os.environ.get('USER', '')}/vo")
    sys.path[:0] = [f'{VO}/code/third_party/moge_pinned', f'{VO}/code/third_party/utils3d_moge_pinned']
    p = types.ModuleType('pipeline'); p.Sequential = p.Parallel = p.Buffer = lambda *a, **k: None; sys.modules['pipeline'] = p
    import cv2
    from moge.utils.io import read_depth, read_image, write_depth
    rng = np.random.default_rng(7)
    d = rng.uniform(.5, 120, (40, 70)).astype(np.float32); d[:2] = np.nan; d[2, :4] = np.inf
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, 'depth.png'); write_depth(f, d)
        a, b = io24.read_depth(f), read_depth(f)
        ma, mb = io24.measured(a), np.isfinite(b) & (b > 0)
        check('io: same measured points as MoGe read_depth', np.array_equal(ma, mb))
        check('io: depth within 1e-5 of MoGe read_depth', float(np.max(np.abs(a[ma] - b[ma])/b[ma])) <= 1e-5, f'{np.max(np.abs(a[ma]-b[ma])/b[ma]):.2e}')
        check('io: the written depth comes back within the 16-bit step', float(np.nanmax(np.abs(a[ma]/d[ma] - 1))) < 2e-4)
        img = rng.integers(0, 256, (40, 70, 3), dtype=np.uint8)
        g = os.path.join(tmp, 'image.jpg'); cv2.imwrite(g, img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        check('io: photo equals MoGe read_image bit for bit', np.array_equal(io24.read_rgb(g), read_image(g)))
        json.dump({'intrinsics': [[.6, 0, .51], [0, 1.2, .49], [0, 0, 1]]}, open(os.path.join(tmp, 'meta.json'), 'w'))
        rgb, depth, Kn, K = io24.read_photo(tmp)
        check('io: read_photo puts the pieces together', rgb.shape == (40, 70, 3) and abs(K[0, 0] - 42) < 1e-12 and abs(K[1, 2] - (.49*40 - .5)) < 1e-12)


def main(argc: int, *argv: str) -> int:
    test_score(); test_camera(); test_compare()
    if '--io' in argv:
        test_io()
    else:
        print('(reading tests skipped: run with --io on the cluster)')
    print(f'{"ALL PASS" if not FAILS else "FAILED: " + ", ".join(FAILS)}')
    return 0 if not FAILS else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
