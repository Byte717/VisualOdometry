"""X39 stage 0 runtime check on made-up data (CPU). Two parts, because a 40k x 6 set of realistic labels (~70 GB) does not belong on a laptop:
  io:   per-label cost of stage0.label_scalars (scalars only; and with the depth median of the close-focus fallback) vs shards.decode_label
        on N realistic-size labels (smooth log depth + noise, float16)
  core: stage0.run on a 40k-photo manifest with the label reader replaced by made-up U fields of view (everything but label IO)
usage: python bench_stage0.py TMPDIR [N_IO=200] [N_CORE=40000] [BOOT=2000]"""
import json
import math
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import acquire  # noqa: E402
import stage0 as s0  # noqa: E402
import shards  # noqa: E402
import test_x39 as tx  # noqa: E402


def bench_io(tmp, n):
    g = np.random.default_rng(0)
    p = os.path.join(tmp, 'io', 'shard-000000.tar')
    hw = shards.label_size(683, 1024)
    yy, xx = np.mgrid[0:hw[0], 0:hw[1]]
    with shards.ShardWriter(p) as w:
        for i in range(n):
            logd = 1.5 + .002 * yy - .001 * xx + .02 * g.standard_normal(hw)
            w.add(f'k{i:05d}.npz', shards.encode_label(logd, g.random(hw) > .05, 1, 55. + i % 10, 'moge2', 'U', 1024, 1024, 683))
    size = os.path.getsize(p) / n
    ti = shards.TarIndex(p)
    t = time.time()
    with open(p, 'rb') as f:
        for k, m in ti.members.items():
            s0.label_scalars(f, *m)
    t_scal = (time.time() - t) / n
    t = time.time()
    with open(p, 'rb') as f:
        for k, m in ti.members.items():
            s0.label_scalars(f, *m, want_depth=True)
    t_depth = (time.time() - t) / n
    t = time.time()
    for k in ti.members:
        shards.decode_label(ti.read(k))
    t_full = (time.time() - t) / n
    return dict(labels=n, bytes_per_label=int(size), s_per_label_scalars=t_scal, s_per_label_depth=t_depth, s_per_label_full=t_full)


def bench_core(tmp, n, boot):
    reps = int(math.ceil(n / len(tx.photo_specs(.12))))
    root = os.path.join(tmp, 'core')
    os.makedirs(root, exist_ok=True)
    specs = []
    for r in range(reps):                                            # the made-up pool, repeated with new keys and camera models
        for p in tx.photo_specs(.12, seed=r):
            specs.append(dict(p, key=f"{p['key']}_{r}", model0=p['model'], model=(p['model'] + f' r{r % 300}') if p['model'] else ''))
    specs = specs[:n]
    man, cands, fovs = [], [], {t: {} for t in s0.TEACHERS}             # manifest and candidates on disk; labels made up in memory
    for i, p in enumerate(specs):
        if p['f35'] is None:
            f35, src = round(p['fmm'] * acquire.FF_DIAG / math.hypot(*acquire.sensor_for(p['make'], p['model0'])), 3), 'table'
        else:
            f35, src = float(p['f35']), 'exif'
        fov = round(acquire.fov_x_deg(f35, p['w'], p['h']), 4)
        man.append(dict(key=p['key'], source='commons', licence='cc-by-4.0', url='u', w0=p['w'], h0=p['h'], w=p['w'], h=p['h'],
                        exif=dict(focal_mm=p['fmm'], focal35_mm=f35, make=p['make'], model=p['model']), fov_x_exif=fov, phash='0' * 16,
                        split='train', group=f'g{i}', fov_rule='ok', focal35_source=src, shard=i // 1000))
        cands.append(dict(key=p['key'], w_file=p['w'] * 4, h_file=p['h'] * 4,
                          exif=dict(software=p['sw'], px_w=p['w'] * 4, px_h=p['h'] * 4, focal35_mm=f35 if src == 'exif' else None)))
        for t in s0.TEACHERS:
            fovs[t][p['key']] = float(s0.fov_of(s0.lt(fov) + p['delta'] + tx.OFFSETS[t]))
    os.makedirs(os.path.join(root, 'manifests'), exist_ok=True)
    os.makedirs(os.path.join(root, 'stage', 'commons'), exist_ok=True)
    with open(os.path.join(root, 'manifests', 'images.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in man)
    with open(os.path.join(root, 'stage', 'commons', 'candidates.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in cands)

    def fake_reader(root_, teacher, cam, keys, shard_of, sizes, full_check=False, depth=None):
        lnd = np.where(depth, math.log(3.), np.nan) if depth is not None else np.full(len(keys), np.nan)
        return np.array([fovs[teacher][k] for k in keys]), lnd, Counter(labelled=len(keys)), dict(dir='made-up')
    real = s0.read_teacher
    s0.read_teacher = fake_reader
    try:
        t = time.time()
        code, S = s0.run(s0.parse(['--root', root, '--out', os.path.join(tmp, 'core_out'), '--boot', str(boot), '--k-sample', '0']))
        dt = time.time() - t
    finally:
        s0.read_teacher = real
    return dict(photos=n, boot=boot, seconds=round(dt, 1), status=S['mark']['status'], F=S['mark']['primary']['F'], T=S['sets']['T'], clusters=S['sets']['T_clusters'])


def main(argc: int, *argv: str) -> int:
    if argc < 2:
        print(__doc__)
        return 2
    tmp = os.path.join(argv[1], 'x39_bench')
    os.makedirs(tmp, exist_ok=True)
    try:
        io_ = bench_io(tmp, int(argv[2]) if argc > 2 else 200)
        print('IO', io_, flush=True)
        core = bench_core(tmp, int(argv[3]) if argc > 3 else 40000, int(argv[4]) if argc > 4 else 2000)
        print('CORE', core, flush=True)
        n = core['photos'] * len(s0.TEACHERS)
        n5 = core['photos'] * len(s0.POOL)
        print(f"ESTIMATE {n} labels: scalars {n * io_['s_per_label_scalars'] / 60:.1f} min; with the depth fallback on every pool label "
              f"{(n5 * io_['s_per_label_depth'] + (n - n5) * io_['s_per_label_scalars']) / 60:.1f} min (--full-check {n * io_['s_per_label_full'] / 60:.1f} min) "
              f"+ core {core['seconds'] / 60:.1f} min (this machine, 1 thread)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
