"""Tests of depth_guard.py and of its place in models.py and predict.py.

usage: python test_depth_guard.py                               no weights, no GPU: made-up maps and the padding rule (pytest finds the same tests)
       python test_depth_guard.py gpu <old code dir> <out json> [model,model,...]    on a GPU node: real models on exposed photos (data/mb), old code twice against new code once"""
import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

os.environ.setdefault('USER', 'nobody')
HERE = os.path.dirname(os.path.abspath(__file__)); BAD = ((765, 1024), (956, 1024), (370, 494), (809, 1024)); BOUNDS = (.5, 2.5)
MODELS = ('moge2', 'moge2_normal', 'moge3', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')


# ---- the makers' function, word for word, for machines without UniDepth (github.com/lpiccinelli-eth/UniDepth, L. Piccinelli, CC BY-NC 4.0). The gpu part compares it with the installed one.
def get_paddings(original_shape, aspect_ratio_range):
    # Original dimensions
    H_ori, W_ori = original_shape
    orig_aspect_ratio = W_ori / H_ori

    # Determine the closest aspect ratio within the range
    min_ratio, max_ratio = aspect_ratio_range
    target_aspect_ratio = min(max_ratio, max(min_ratio, orig_aspect_ratio))

    if orig_aspect_ratio > target_aspect_ratio:  # Too wide
        W_new = W_ori
        H_new = int(W_ori / target_aspect_ratio)
        pad_top = (H_new - H_ori) // 2
        pad_bottom = H_new - H_ori - pad_top
        pad_left, pad_right = 0, 0
    else:  # Too tall
        H_new = H_ori
        W_new = int(H_ori * target_aspect_ratio)
        pad_left = (W_new - W_ori) // 2
        pad_right = W_new - W_ori - pad_left
        pad_top, pad_bottom = 0, 0

    return (pad_left, pad_right, pad_top, pad_bottom), (H_new, W_new)


def cut(p):
    """Shape of the map that UniDepthV2 returns with these paddings (the slice in its _postprocess)."""
    (l, r, t, b), (h, w) = p; return len(range(h)[t:h-b]), len(range(w)[l:w-r])


def hit(h, w):
    return BOUNDS[0] <= w/h <= BOUNDS[1] and int(h*(w/h)) != w


def stops(fn, *say):
    from depth_guard import BadDepth
    try:
        fn()
    except BadDepth as e:
        assert all(s in str(e) for s in say), (say, str(e)); return str(e)
    raise AssertionError('did not stop')


# ---- without weights
def test_named_sizes():
    from depth_guard import no_needless_padding
    new = no_needless_padding(get_paddings)
    for h, w in BAD:
        assert hit(h, w) and cut(get_paddings((h, w), BOUNDS)) == (h, 1)
        assert new((h, w), BOUNDS) == ((0, 0, 0, 0), (h, w)) and cut(new((h, w), BOUNDS)) == (h, w)


def test_sweep_of_sizes():
    """The makers' function fails exactly where the rule says so; the repaired one never, and it differs nowhere else."""
    from depth_guard import no_needless_padding
    new = no_needless_padding(get_paddings); g = np.random.default_rng(0); S = {(h, w) for h in range(100, 1300, 7) for w in range(100, 1300, 3)} | set(map(tuple, g.integers(60, 4100, (200000, 2)).tolist())); inside = bad = 0
    for h, w in S:
        a, b = get_paddings((h, w), BOUNDS), new((h, w), BOUNDS); x = hit(h, w); inside += BOUNDS[0] <= w/h <= BOUNDS[1]; bad += x
        assert cut(a) == ((h, 1) if x else (h, w)) and cut(b) == (h, w) and (x or a == b), (h, w)
    print(f'   {len(S)} sizes, {inside} inside the ratios, {bad} of these fail without the repair ({100*bad/inside:.1f}%)'); assert .03 < bad/inside < .08


def test_repair_in_load():
    """models.load names every model and repairs UniDepthV2's module, and only that; a second repair changes nothing."""
    import types
    import depth_guard
    import models
    u = types.ModuleType('fake_unidepth'); u.get_paddings = get_paddings; sys.modules['fake_unidepth'] = u; build = models.build; models.build = lambda name, dev: types.SimpleNamespace(m=type('Net', (), dict(__module__='fake_unidepth'))())
    try:
        assert models.load('unik3d').name == 'unik3d' and u.get_paddings is get_paddings; m = models.load('unidepth_v2'); one = u.get_paddings; assert m.name == 'unidepth_v2' and one.__wrapped__ is get_paddings and one((765, 1024), BOUNDS) == ((0, 0, 0, 0), (765, 1024)); depth_guard.repair_unidepth(m.m); assert u.get_paddings is one
    finally:
        models.build = build; del sys.modules['fake_unidepth']


def test_check():
    from depth_guard import check
    hw = (60, 80); good = np.full(hw, 2., np.float32); part = np.full(hw, np.nan, np.float32); part[3, 4] = 1.5
    assert check(good, hw, 'm', 'p') is good and check(part, hw, 'm', 'p') is part
    for shape in ((60, 1), (80, 60), (60, 79), (30, 40), (1, 60, 80), (0, 80)):
        stops(lambda: check(np.ones(shape, np.float32), hw, 'moge2', 'photo_7'), 'wrong shape', 'moge2', 'photo_7', str(shape), str(hw), 'Usable values')
    for v in (np.nan, 0, np.inf, -np.inf, -1):
        stops(lambda: check(np.full(hw, v, np.float32), hw, 'moge2', 'photo_7'), 'no usable value', 'moge2', 'photo_7', str(hw), '(0.0%)')
    assert '25.0%' in stops(lambda: check(np.where(np.arange(80) < 20, 1., np.nan)[None].repeat(59, 0), hw, 'm'), 'not named')


def test_only_declared_sizes_are_resized():
    import depth_guard
    assert depth_guard.OUTPUT_SIZE == {}; a = np.arange(1, 1201, dtype=np.float32).reshape(30, 40); stops(lambda: depth_guard.check(a, (60, 80), 'half'), 'wrong shape')
    depth_guard.OUTPUT_SIZE['half'] = lambda h, w: (h//2, w//2)
    try:
        b = depth_guard.check(a, (60, 80), 'half'); assert b.shape == (60, 80) and np.array_equal(b[::2, ::2], a); stops(lambda: depth_guard.check(np.ones((60, 1)), (60, 80), 'half'), 'wrong shape', '(30, 40)'); stops(lambda: depth_guard.check(a, (60, 80), 'other'), 'wrong shape')
    finally:
        del depth_guard.OUTPUT_SIZE['half']


def broken(hw):
    """name -> map that must stop."""
    o = {k: np.full(hw, v, np.float32) for k, v in dict(nan=np.nan, zero=0, inf=np.inf).items()}; o.update(one_pixel=np.ones((hw[0], 1), np.float32), turned=np.ones(hw[::-1], np.float32)); return o


def test_models():
    """Both wrappers in models.py stop on a broken map and hand a good one through; the net is made up."""
    import torch
    import models
    hw = (48, 64); rgb = np.zeros((*hw, 3), np.uint8); t = torch.from_numpy; I = torch.eye(3)
    part = np.full(hw, 3., np.float32); part[:40] = -1

    def moge(d):
        m = models.MoGeLike.__new__(models.MoGeLike); m.dev, m.key, m.name = 'cpu', 'depth', 'moge2'; m.m = type('Net', (), dict(infer=lambda s, x, **k: dict(depth=t(d.copy()), intrinsics=I)))(); return m

    def uni(d, kind):
        m = models.Uni.__new__(models.Uni); m.dev, m.kind, m.name = 'cpu', kind, kind; p = t(d.copy())[None].repeat(3, 1, 1)[None]
        m.m = type('Net', (), dict(infer=lambda s, x, c: dict(points=p, depth=p[:, 2:]) if kind == 'unik3d' else dict(points=p, depth=p[:, 2:], intrinsics=I[None])))(); return m
    for make in (moge, lambda d: uni(d, 'unidepth'), lambda d: uni(d, 'unik3d')):
        for k, d in broken(hw).items():
            m = make(d); stops(lambda: m.predict(rgb, None, where='photo_7'), m.name, 'photo_7', str(d.shape), str(hw))
        d = make(part).predict(rgb)['depth']; assert d.shape == hw and np.isnan(d[:40]).all() and (d[40:] == 3).all()


def test_predict():
    """predict.py stops at the broken photo, names it, and writes no line for it; truth of another size than the photo is still allowed."""
    import depth_guard
    import models
    import predict
    hw = (48, 64); load = models.load; g = np.full(hw, 2., np.float32)

    class Net:                     # the first photo is good; a model that does not check its own map must be caught by predict.py too
        def __init__(s, d, own):
            s.d, s.own, s.n = d, own, 0

        def predict(s, rgb, K=None):
            s.n += 1; d = g*2 if s.n == 1 else s.d; return dict(depth=depth_guard.check(d, rgb.shape[:2], 'moge2') if s.own else d, fov_x=60.)
    try:
        for own in (True, False):
            for k, d in broken(hw).items():
                with tempfile.TemporaryDirectory() as t:
                    I = [dict(id=f's/{i}', family='F', scene='s', npz=f'{i}.npz') for i in range(3)]; open(f'{t}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); [np.savez(f'{t}/{i}.npz', rgb=np.zeros((*hw, 3), np.uint8), depth=g[::2, ::2], K=np.eye(3, dtype=np.float32)*50) for i in range(3)]
                    models.load = lambda name: Net(d, own); stops(lambda: predict.main(6, 'predict.py', 'moge2', t, f'{t}/out', 'U', '--maps'), 'moge2', 's/1', '1.npz', str(d.shape), str(hw))
                    R = [json.loads(x) for x in open(f'{t}/out/moge2.jsonl')]; assert [r['id'] for r in R] == ['s/0'] and abs(R[0]['e_med']-math.log(2)) < 1e-6 and os.listdir(f'{t}/out/maps/moge2_U') == ['s__0.npy']
    finally:
        models.load = load


def test_score():
    from predict import score
    g = np.full((48, 64), 2., np.float32); assert abs(score(g*2, g)['e_med']-math.log(2)) < 1e-6 and score(g*2, g[::2, ::2], (48, 64))['n'] == 24*32; few = np.zeros_like(g); few[0, :10] = 2; assert score(g, few) is None      # too little truth is no fault of the map
    stops(lambda: score(np.ones((48, 1), np.float32), g), 'wrong shape'); stops(lambda: score(g[::2, ::2], g), 'wrong shape'); stops(lambda: score(np.ones((48, 1), np.float32), g[::2, ::2], (48, 64)), 'wrong shape'); stops(lambda: score(g*np.nan, g), 'no usable value')


def test_saved_size():
    from depth_guard import saved_hw
    assert saved_hw((765, 1024), 256) == (191, 256) and saved_hw((765, 1024), 384) == (287, 384) and saved_hw((200, 100), 256) == (200, 100) and saved_hw((511, 1022), 256) == (128, 256)


def test_saved_maps():
    """Maps read from disk: arms.py and b_panel.py stretch them to the photo or the truth, so the proportions are checked first."""
    import arms
    from depth_guard import require_saved, saved_hw
    for hw in ((765, 1024), (956, 1024), (370, 494), (511, 1022), (1024, 765), (200, 100), (60, 2000)):
        for side in (256, 384, 4096):
            m = np.full(saved_hw(hw, side), 2., np.float32); assert require_saved(m, hw, 'm') is m
            for k in (1, 2, 8):                      # truth kept at a coarser size than the photo
                t = (round(hw[0]/k), round(hw[1]/k)); assert require_saved(m, t, 'm') is m and arms.up(np.log(m), t).shape == t
        stops(lambda: require_saved(np.ones((hw[0], 1), np.float32), hw, 'unidepth_v2', 'photo_7'), 'wrong shape', 'unidepth_v2', 'photo_7'); stops(lambda: arms.up(np.zeros((hw[0], 1), np.float32), hw), 'wrong shape')
    m = np.ones((192, 256), np.float32); stops(lambda: require_saved(m.T, (765, 1024), 'm'), 'wrong shape'); stops(lambda: require_saved(m[None], (765, 1024), 'm'), 'wrong shape'); stops(lambda: require_saved(m*np.nan, (765, 1024), 'm'), 'no usable value'); stops(lambda: arms.up(m*np.nan, (765, 1024)), 'no usable value')


def test_message_for_a_tensor():
    import torch
    from depth_guard import check
    stops(lambda: check(torch.ones(765, 1), (765, 1024), 'unidepth_v2', 'photo_7'), 'wrong shape', '(765, 1)', '765 of 765')


# ---- with weights. Every (code, model) runs in a process of its own
def photos(vo):
    """Unaffected sizes: one whole photo of each exposed set, a tall cut, and two cuts outside the allowed ratios (there the padding is really used). name -> rgb, depth, K"""
    o = {}
    for s in ('DDAD', 'DIODE', 'ETH3D', 'HAMMER', 'KITTI', 'NYUv2', 'iBims-1'):
        R = [json.loads(x) for x in open(f'{vo}/data/mb/{s}/index.jsonl')]; z = np.load(f"{vo}/data/mb/{s}/{R[len(R)//2]['npz']}"); o[s] = z['rgb'], z['depth'], z['K'].astype(np.float32)
    o['DIODE tall'] = middle(o['DIODE'], 700, 500); o['ETH3D narrow'] = middle(o['ETH3D'], 680, 300); o['KITTI wide'] = middle(o['KITTI'], 250, 750); assert not any(hit(*x[0].shape[:2]) for x in o.values()); return o


def middle(x, h, w):
    a, d, K = x; y, c = (a.shape[0]-h)//2, (a.shape[1]-w)//2; K = K.copy(); K[0, 2] -= c; K[1, 2] -= y; return np.ascontiguousarray(a[y:y+h, c:c+w]), np.ascontiguousarray(d[y:y+h, c:c+w]), K


def bad_photos(vo):
    """The affected sizes, cut from three DIODE photos. For 956 rows the photo is enlarged by 1.25 first (none has so many). Each with an unaffected cut of the same photo that is up to a few columns narrower."""
    R = [json.loads(x) for x in open(f'{vo}/data/mb/DIODE/index.jsonl')]
    for i in (len(R)//5, len(R)//2, len(R)-9):
        z = np.load(f"{vo}/data/mb/DIODE/{R[i]['npz']}"); x = z['rgb'], z['depth'], z['K'].astype(np.float32); K = x[2].copy(); K[:2] *= 1.25; big = cv2.resize(x[0], (1280, 960), interpolation=cv2.INTER_CUBIC), cv2.resize(x[1], (1280, 960), interpolation=cv2.INTER_NEAREST), K
        for h, w in BAD:
            w2 = next(v for v in range(w-1, 0, -1) if not hit(h, v)); p = middle(big if h > 768 else x, h, w); yield f"{R[i]['id']} {h}x{w}", p, tuple(np.ascontiguousarray(v[:, :w2]) for v in p[:2])+(p[2],)


def one(code, name, out, vo):
    """All predictions of one model with the code in `code`: raw maps, then predict.py itself on the same photos as a panel."""
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, code); import models, predict; assert {os.path.dirname(os.path.abspath(q.__file__)) for q in (models, predict)} == {os.path.abspath(code)}
    os.makedirs(f'{out}/panel'); m = models.load(name); P = photos(vo); A, fov, I = {}, {}, []
    for i, (k, (x, d, K)) in enumerate(P.items()):
        for q in 'UK':
            o = m.predict(x, K if q == 'K' else None); A[f'{k}|{q}'] = o['depth']; fov[f'{k}|{q}'] = o['fov_x']
        np.savez(f'{out}/panel/{i}.npz', rgb=x, depth=d if i % 2 else d[::2, ::2], K=K); I.append(dict(id=k.replace(' ', '/'), family='exposed', scene=str(i), npz=f'{i}.npz'))          # every second truth at half size, as in sets with a small depth sensor
    np.savez(f'{out}/maps.npz', **A); open(f'{out}/panel/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); json.dump({str(i): .8*x[2][0, 0].item() for i, x in enumerate(P.values())}, open(f'{out}/focal.json', 'w')); models.load = lambda n: m
    predict.main(8, 'predict.py', name, f'{out}/panel', f'{out}/run', 'U,K,S', '--maps', '--mapsize=384', f'--focal={out}/focal.json'); o = dict(fov=fov, affected={})
    if name == 'unidepth_v2':
        u = sys.modules[type(m.m).__module__]; f = u.get_paddings; own = getattr(f, '__wrapped__', f); assert inspect.getsource(own) == inspect.getsource(get_paddings), 'the installed get_paddings is not the one tested here'
        for k, (x, d, K), (x2, _, _) in bad_photos(vo):
            for q in 'UK':
                a, b = (m.predict(y, K if q == 'K' else None)['depth'] for y in (x, x2)); v = np.isfinite(a) & (a > 0); r = dict(shape=a.shape, photo=x.shape[:2], usable=float(v.mean())); o['affected'][f'{k}|{q}'] = r
                if a.shape == x.shape[:2]:          # beside the unaffected cut (same left edge), and against the truth
                    c = np.abs(np.log(a[:, :b.shape[1]]/b)); r.update(narrower=b.shape, median_ln=float(np.nanmedian(c)), p99_ln=float(np.nanpercentile(c, 99)), e=predict.score(a, d)['e_med'], e_narrower=predict.score(b, d[:, :b.shape[1]])['e_med'])
                if f is not own:                    # the guard alone, on the real fault
                    u.get_paddings = own; r['without_repair'] = stops(lambda: m.predict(x, K if q == 'K' else None, where=k), 'unidepth_v2', k, str((x.shape[0], 1)), str(x.shape[:2])); u.get_paddings = f
    json.dump(o, open(f'{out}/o.json', 'w'))


def differ(a, b):
    """Largest difference between two runs: raw maps in metres and relative, pixels that are empty in only one, field of view, predict.py's lines and saved maps."""
    A, B = np.load(f'{a}/maps.npz'), np.load(f'{b}/maps.npz'); assert list(A) == list(B) and all(A[k].shape == B[k].shape and A[k].dtype == B[k].dtype for k in A); D = [np.abs(A[k]-B[k]) for k in A]; oa, ob = (json.load(open(f'{x}/o.json'))['fov'] for x in (a, b))
    ls = lambda x: sorted(os.path.relpath(f'{d}/{f}', x) for d, _, F in os.walk(x) for f in F); fa, fb = ls(f'{a}/run'), ls(f'{b}/run'); assert fa == fb and len(fa) == 1+3*len(A)//2, (fa, fb); same = lambda f: open(f'{a}/run/{f}', 'rb').read() == open(f'{b}/run/{f}', 'rb').read()
    return dict(metres=float(max(np.nanmax(d) for d in D)), relative=float(max(np.nanmax(d/A[k]) for d, k in zip(D, A))), empty_in_one=int(sum((np.isnan(A[k]) != np.isnan(B[k])).sum() for k in A)), fov=max(abs(oa[k]-ob[k]) for k in oa), maps=len(D), lines_same=same([f for f in fa if f.endswith('.jsonl')][0]), saved_maps_same=sum(same(f) for f in fa if f.endswith('.npy')), saved_maps=len(fa)-1)


def whole(run, old, w, vo):
    """predict.py from the command line on the affected sizes, old and new code: one line per photo and setting."""
    from depth_guard import saved_hw
    os.makedirs(f'{w}/bad'); I = []
    for i, (k, (x, d, K), _) in enumerate(bad_photos(vo)):
        np.savez(f'{w}/bad/{i}.npz', rgb=x, depth=d, K=K); I.append(dict(id=str(i), family='exposed', scene=k, npz=f'{i}.npz', hw=x.shape[:2]))
    open(f'{w}/bad/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); run(f'{old}/predict.py', 'unidepth_v2', f'{w}/bad', f'{w}/bad_old', 'U,K'); run(f'{HERE}/predict.py', 'unidepth_v2', f'{w}/bad', f'{w}/bad_new', 'U,K', '--maps')          # the old code cannot save such a map
    a, b = ({(r['id'], r['reg']): r for r in map(json.loads, open(f'{w}/bad_{t}/unidepth_v2.jsonl'))} for t in ('old', 'new')); assert len(a) == len(b) == 2*len(I) and all(np.load(f"{w}/bad_new/maps/unidepth_v2_{q}/{r['id']}.npy").shape == saved_hw(r['hw'], 256) for r in I for q in 'UK')
    return [dict(photo=r['scene'], setting=q, error_old=round(a[r['id'], q]['e_med'], 3), error_new=round(b[r['id'], q]['e_med'], 3)) for r in I for q in 'UK']


def gpu(old, res, names=','.join(MODELS)):
    vo = os.environ['VO']; md5 = lambda d: {f: hashlib.md5(open(f'{d}/{f}', 'rb').read()).hexdigest() for f in ('models.py', 'predict.py', 'depth_guard.py') if os.path.exists(f'{d}/{f}')}; R = json.load(open(res)) if os.path.exists(res) else dict(code=dict(old=md5(old), new=md5(HERE)), photos={k: x[0].shape[:2] for k, x in photos(vo).items()}, models={}); assert R['code'] == dict(old=md5(old), new=md5(HERE)), 'the code changed: use a new result file'
    print(json.dumps(R['code']), '\n', R['photos'], flush=True); run = lambda *a: subprocess.run([sys.executable, *a], check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True); ok = True
    for n in names.split(','):
        if n in R['models']:
            continue
        w = tempfile.mkdtemp(prefix=f'guard_{n}_'); t0 = time.time()
        try:
            for tag, code in (('old1', old), ('old2', old), ('new', HERE)):
                run(os.path.abspath(__file__), 'one', code, n, f'{w}/{tag}', vo)
            r = R['models'][n] = dict(noise=differ(f'{w}/old1', f'{w}/old2'), old_new=differ(f'{w}/old1', f'{w}/new')); print(n, '\n   old against old', r['noise'], '\n   old against new', r['old_new'], flush=True)
            if any(r['old_new'][k] > r['noise'][k] for k in ('metres', 'relative', 'empty_in_one', 'fov')) or not r['old_new']['lines_same']:
                print('DIFFERENT', n, flush=True); ok = False
            if n == 'unidepth_v2':
                r['affected'] = A = {k: dict(v, old_shape=json.load(open(f'{w}/old1/o.json'))['affected'][k]['shape']) for k, v in json.load(open(f'{w}/new/o.json'))['affected'].items()}; r['predict_py'] = whole(run, old, w, vo)
                assert all(v['old_shape'] == [v['photo'][0], 1] and v['shape'] == v['photo'] and v['usable'] > .99 and v['without_repair'] for v in A.values()); print('  ', len(A), 'runs on affected sizes: old maps one pixel wide, new maps whole; without the repair the guard stops each. Against a cut a few columns narrower: median |ln| at most %.3f' % max(v['median_ln'] for v in A.values())); [print('   predict.py', q, flush=True) for q in r['predict_py']]
            r['seconds'] = round(time.time()-t0); R.get('failed', {}).pop(n, None)
        except subprocess.CalledProcessError as e:
            R.setdefault('failed', {})[n] = f"{'old' if old in ' '.join(e.cmd) else 'new'} code: {e.stderr.strip().splitlines()[-1]}"; print('FAILED', n, R['failed'][n], flush=True); ok = False
        finally:
            shutil.rmtree(w, ignore_errors=True)
        json.dump(R, open(res+'.tmp', 'w'), indent=1); os.replace(res+'.tmp', res)
    return 0 if ok else 1


def main(argc, *argv):
    if argc > 1:
        return dict(gpu=gpu, one=one)[argv[1]](*argv[2:]) or 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k, flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
