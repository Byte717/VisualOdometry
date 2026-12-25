"""X24 step B (cluster GPU). One model per process (package names clash). Order: the 40 cut photos (L), then every photo whole (W),
HAMMER, KITTI, then the other sets, as in the cache index. Cameras U (none) and K (true). One flushed line per map.
usage: python run.py <model> <cache dir> <out.jsonl> [--deadline <unix time>]
--deadline: no map starts after it (the job gives model i the deadline job start + (i+1) x 200 s), so every model reaches L, HAMMER and KITTI.
A repeat after a fault in this program writes to a new records folder (RULES.md); maps already in <out.jsonl> are skipped only within one run.
Environment: VO (default /common/users/$USER/vo)."""
import hashlib
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x24_io as io24  # noqa: E402

VO = os.environ.get('VO', f"/common/users/{os.environ.get('USER', '')}/vo")
MOGE_LIKE = ('moge2', 'metricanything_pointmap', 'foundationgeo')
MODELS = MOGE_LIKE + ('unik3d', 'unidepth_v2')
LEVEL = 9                                   # the MoGe-like packages' own default; tokens = int(min + level/9 * (max - min))
EXPECTED_TOKENS = {'moge2': 3600, 'metricanything_pointmap': 3600, 'foundationgeo': 2500}


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(argc: int, *argv: str) -> int:
    a = list(argv[1:]); deadline = None
    if '--deadline' in a:
        i = a.index('--deadline'); deadline = float(a[i + 1]); del a[i:i + 2]
    if len(a) != 3 or a[0] not in MODELS:
        print(__doc__); return 2
    name, cache, out = a
    import torch
    if not torch.cuda.is_available():
        print('no GPU: this program runs only in the Slurm job'); return 2
    sys.path.insert(0, f'{VO}/code/ra')
    import depth_guard
    import models
    t0 = time.time()
    m = models.load(name, 'cuda')
    kw, tokens = {}, None
    if name in MOGE_LIKE:
        lo, hi = m.m.num_tokens_range
        tokens, kw = int(lo + (LEVEL/9)*(hi - lo)), dict(resolution_level=LEVEL)
        import inspect
        if tokens != EXPECTED_TOKENS[name] or 'resolution_level' not in inspect.signature(m.m.infer).parameters:
            print(f'{name}: tokens {tokens} (expected {EXPECTED_TOKENS[name]}) or infer() has no resolution_level: stop before any map'); return 4
    load_s = time.time() - t0
    index = json.load(open(os.path.join(cache, 'index.json')))
    todo = [(e, 'L') for e in index if e['gate']] + [(e, 'W') for e in index if e['main']]
    done = set()
    if os.path.exists(out):                  # a restart after a fault in this program skips maps already written
        for line in open(out):
            r = json.loads(line)
            if 'frame' in r:
                done.add((r['set'], r['id'], r['frame'], r['cam']))
    f = open(out, 'a')

    def put(d):
        f.write(json.dumps(d) + '\n'); f.flush()

    put(dict(run='start', model=name, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), host=socket.gethostname(),
             gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda, load_s=round(load_s, 1), tokens=tokens,
             code={k: sha(p) for k, p in (('run.py', __file__), ('x24_io.py', io24.__file__), ('models.py', models.__file__),
                                         ('depth_guard.py', depth_guard.__file__))},
             index_sha256=sha(os.path.join(cache, 'index.json')), done_before=len(done), deadline=deadline))
    n, cut = 0, False
    for e, fr in todo:
        if deadline is not None and time.time() > deadline:
            cut = True; break
        if all((e['set'], e['id'], fr, c) in done for c in ('U', 'K')):
            continue
        rgb = np.load(os.path.join(cache, f'{e["k"]:03d}_{fr}_rgb.npy'))
        truth = np.load(os.path.join(cache, f'{e["k"]:03d}_{fr}_truth.npy')).astype(np.float64)
        mask = np.load(os.path.join(cache, f'{e["k"]:03d}_{fr}_mask.npy')) if fr == 'L' else None
        K = np.array(e[fr]['K'])
        h, w = rgb.shape[:2]
        for cam in ('U', 'K'):
            if (e['set'], e['id'], fr, cam) in done:
                continue
            where = f'{e["set"]}/{e["id"]}/{fr}/{cam}'
            t = time.time(); lost = None
            try:
                o = m.predict(rgb, None if cam == 'U' else K, where=where, **kw)
                res, fov = io24.score(o['depth'], truth, mask), o['fov_x']
            except (depth_guard.BadDepth, torch.cuda.OutOfMemoryError) as ex:
                torch.cuda.empty_cache()
                res, fov, lost = (None, 0, int(((mask if mask is not None else True) & io24.measured(truth)).sum()), 0.0), None, f'{type(ex).__name__}: {ex}'
            ev, ns, nt, cover = res
            if ev is None and lost is None:
                lost = f'cover {cover:.4f} below .99'
            put(dict(set=e['set'], id=e['id'], place=e['place'], frame=fr, model=name, cam=cam, e=ev, n=ns, n_truth=nt, cover=cover,
                     fed=[h, w], tokens=tokens, fov=fov, fov_true=e[fr]['fov_true'], sec=round(time.time() - t, 3), lost=lost))
            n += 1
    put(dict(run='end', model=name, maps=n, seconds=round(time.time() - t0, 1), cut_by_deadline=cut))
    print(f'{name}: {n} maps, {time.time() - t0:.0f} s (load {load_s:.0f} s){", CUT BY ITS DEADLINE" if cut else ""}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
