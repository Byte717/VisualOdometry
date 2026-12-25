"""X24 step A (cluster CPU, no model). Reads the sample with X24's own reader and with MoGe's (G0), makes the 40 cut photos through
MoGe's own loader, hashes the five weight files (G2) and writes the input cache for run.py.
usage: python prep.py <sample.json> <cache dir> <summary.json>
Environment: VO (default /common/users/$USER/vo). Stops before writing more than 3 GB."""
import hashlib
import json
import os
import socket
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x24_io as io24  # noqa: E402

VO = os.environ.get('VO', f"/common/users/{os.environ.get('USER', '')}/vo")
DATA = f'{VO}/data/moge_eval'
CAP_BYTES = 3_000_000_000
# MoGe benchmark settings, from FoundationGeo/configs/eval/all_benchmarks.json on the cluster (md5 d201d76f22053aeec19d6f1752372696)
SETTINGS = {'NYUv2': (640, 480, {}), 'KITTI': (750, 375, {}), 'ETH3D': (2048, 1365, {}), 'iBims-1': (640, 480, {'has_sharp_boundary': True}),
            'DDAD': (1400, 700, {}), 'HAMMER': (1664, 832, {'has_sharp_boundary': True})}
# reports/weights.csv: model -> (repository, file pattern, sha256)
WEIGHTS = {
    'moge2': ('microsoft/moge-2-vitl', '*.pt', '3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5'),
    'metricanything_pointmap': ('yjh001/metricanything_student_pointmap', '*.pt', 'f3b49bf78bc2699e79a7c8a53498d4520b30d2c1620c5c4f6f02cc7e94229d58'),
    'foundationgeo': ('mxliu-hku/FoundationGeo-1.1', '*.pt', '029f04f3afeafc223886ae92d136f0257d8e341ec31883351123890947301ea5'),
    'unidepth_v2': ('lpiccinelli/unidepth-v2-vitl14', 'model.safetensors', 'ba73d3de735302ccc64a50f1e557122050c4b1893e6060b28dba05d6af3e67c6'),
    'unik3d': ('lpiccinelli/unik3d-vitl', 'model.safetensors', '890be79699dd68abb3c9a3aab24b528bf09d97eca4dd073e3e83c0a2028566b2'),
}


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def say(*a):
    print(*a, flush=True)


def moge_tools():
    sys.path[:0] = [f'{VO}/code/third_party/moge_pinned', f'{VO}/code/third_party/utils3d_moge_pinned']
    p = types.ModuleType('pipeline')          # the loader's threading helper is not needed: its two stages are called directly
    p.Sequential = p.Parallel = lambda *a, **k: None
    p.Buffer = lambda *a, **k: None
    sys.modules['pipeline'] = p
    from moge.test.dataloader import EvalDataLoaderPipeline
    from moge.utils.io import read_depth, read_image, read_json
    return EvalDataLoaderPipeline, read_image, read_depth, read_json


SHARED = {'models.py': 'f6d974eabf832134efe29d24b31a19c2e798cce27b9c91916188262cf8a79e8d',     # as X22 ran them (7ea9672)
          'depth_guard.py': '11f2a0dbbe6a3287f87aab9564cdec2e99f4ce3a3eab835577754d41795d1ee4'}


def shared_code():
    bad = [f for f, v in SHARED.items() if sha(f'{VO}/code/ra/{f}') != v]
    for f in SHARED:
        say(f'shared {f} {sha(f"{VO}/code/ra/{f}")} {"ok" if f not in bad else "DIFFERS from the version X22 ran"}')
    return not bad


def weights():
    sys.path.insert(0, f'{VO}/code/ra')
    import models
    out, ok = {}, True
    for name, (repo, pat, want) in WEIGHTS.items():
        p = models.snap(repo, pat) if pat != 'model.safetensors' else os.path.join(os.path.dirname(models.snap(repo, 'config.json')), 'model.safetensors')
        got = sha(p)
        out[name] = dict(path=p, sha256=got, match=got == want)
        ok &= got == want
        say(f'G2 {name}: {"match" if got == want else "MISMATCH"} {got[:16]} {p}')
    return ok, out


def main(argc: int, *argv: str) -> int:
    if argc != 4:
        print(__doc__); return 2
    sample, cache, summary = argv[1], argv[2], argv[3]
    os.makedirs(cache, exist_ok=False)                   # a fresh folder: nothing old is mixed in
    t0 = time.time()
    say(f'X24 prep {time.strftime("%Y-%m-%dT%H:%M:%S%z")} host {socket.gethostname()} VO {VO}')
    for f in ('prep.py', 'x24_io.py', 'run.py', 'sample.py'):
        say(f'code {f} {sha(os.path.join(HERE, f))}')
    say(f'sample {sample} {sha(sample)}')
    J = json.load(open(sample))
    S, seen = [], {}
    for p in J['photos']:                                # the main sample, frame W, in its order; then gate photos not in it, frame L only
        seen[(p['set'], p['id'])] = len(S); S.append(dict(p, W=True, gate=False))
    for p in J['gate']:
        if (p['set'], p['id']) in seen:
            S[seen[(p['set'], p['id'])]]['gate'] = True
        else:
            S.append(dict(p, W=False, gate=True))
    assert sum(p['W'] for p in S) == 156 and sum(p['gate'] for p in S) == 40
    Loader, read_image, read_depth, read_json = moge_tools()
    loaders = {}
    if not shared_code():
        say('STOP: the shared model code differs from X22\'s; no run'); return 5
    g2, wts = weights()
    index, g0_bad, used = [], [], 0
    for k, p in enumerate(S):
        s, pid = p['set'], p['id']
        folder = os.path.join(DATA, s, pid)
        files = {f: sha(os.path.join(folder, f)) for f in ('image.jpg', 'depth.png', 'meta.json')}
        rgb, depth, Kn, K = io24.read_photo(folder)
        h, w = rgb.shape[:2]
        ref_img = read_image(os.path.join(folder, 'image.jpg'))
        ref_d = read_depth(os.path.join(folder, 'depth.png'))
        ref_K = np.array(read_json(os.path.join(folder, 'meta.json'))['intrinsics'], dtype=np.float32)
        if s not in loaders:
            W, H, kw = SETTINGS[s]
            loaders[s] = Loader(os.path.join(DATA, s), W, H, depth_unit=1.0, **kw)
        L = loaders[s]
        idx = L.filenames.index(pid)
        inst = L._load_instance(idx)
        m_mine, m_ref = io24.measured(depth), np.isfinite(ref_d) & (ref_d > 0)
        rel = float(np.max(np.abs(depth[m_mine] - ref_d[m_mine])/ref_d[m_mine])) if m_mine.any() else float('nan')
        g0 = dict(image=bool(np.array_equal(rgb, ref_img)), mask=bool(np.array_equal(m_mine, m_ref)), depth_rel=rel,
                  depth=bool(rel <= 1e-5), K=bool(np.array_equal(Kn.astype(np.float32), ref_K)),
                  loader_K=bool(np.array_equal(inst['intrinsics'], ref_K)), loader_image=bool(np.array_equal(inst['image'], rgb)))
        ok = all(v for key, v in g0.items() if key != 'depth_rel')
        if not ok:
            g0_bad.append(f'{s}/{pid}')
        e = dict(k=k, set=s, id=pid, place=p['place'], gate=p['gate'], main=p['W'], files=files, g0=g0,
                 W=dict(shape=[h, w], K=K.tolist(), fov_true=io24.fov_x_deg(K, w), n_truth=int(m_mine.sum()), far_cut=io24.far_cut_count(depth)))
        if p['W']:
            np.save(os.path.join(cache, f'{k:03d}_W_rgb.npy'), rgb)
            np.save(os.path.join(cache, f'{k:03d}_W_truth.npy'), depth.astype(np.float32))
            used += rgb.nbytes + depth.size*4
        if p['gate']:
            q = L._process_instance(L._load_instance(idx))
            if q.get('label_type') == 'invalid':
                raise RuntimeError(f'{s}/{pid}: the loader marks the cut photo invalid')
            img = q['image'].permute(1, 2, 0).numpy()*255.0
            rgbL = np.rint(img).astype(np.uint8)
            assert np.max(np.abs(img - rgbL)) < 1e-3, 'cut photo is not whole grey levels'
            truthL = q['depth'].numpy().astype(np.float32)
            maskL = q['depth_mask'].numpy().astype(bool)
            hL, wL = rgbL.shape[:2]
            KL = io24.K_pixels(q['intrinsics'].numpy().astype(np.float64), hL, wL)
            np.save(os.path.join(cache, f'{k:03d}_L_rgb.npy'), rgbL)
            np.save(os.path.join(cache, f'{k:03d}_L_truth.npy'), truthL)
            np.save(os.path.join(cache, f'{k:03d}_L_mask.npy'), maskL)
            used += rgbL.nbytes + truthL.nbytes + maskL.nbytes
            e['L'] = dict(shape=[hL, wL], K=KL.tolist(), fov_true=io24.fov_x_deg(KL, wL), n_truth=int((maskL & io24.measured(truthL.astype(np.float64))).sum()))
        index.append(e)
        say(f'{k:3d} {s:8s} {pid:48s} {"main" if p["W"] else "gate"} W {h}x{w} n {e["W"]["n_truth"]:8d} far_cut {e["W"]["far_cut"]:6d} G0 {"ok" if ok else "FAIL " + json.dumps(g0)}'
            + (f' L {e["L"]["shape"][0]}x{e["L"]["shape"][1]}' if p['gate'] else ''))
        if used > CAP_BYTES:
            say(f'STOP: cache would pass {CAP_BYTES} bytes'); return 3
    json.dump(index, open(os.path.join(cache, 'index.json'), 'w'))
    out = dict(G0=not g0_bad, G0_failed=g0_bad, G2=g2, weights=wts, photos=sum(e['main'] for e in index), gate=sum(e['gate'] for e in index),
               read=len(index),
               cache=cache, cache_bytes=used, seconds=round(time.time() - t0), index_sha256=sha(os.path.join(cache, 'index.json')))
    json.dump(out, open(summary, 'w'), indent=1)
    say(f'G0 {"PASS" if not g0_bad else "FAIL " + str(len(g0_bad))}  G2 {"PASS" if g2 else "FAIL"}  photos {out["photos"]} gate {out["gate"]} read {len(index)} '
        f'cache {used/1e9:.2f} GB  {out["seconds"]} s')
    return 0 if g2 else 1                               # a G0 failure removes only its group's mark (RULES.md); step B still runs


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
