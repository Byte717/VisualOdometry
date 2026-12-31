"""X38 teacher labels (NEXTGEN, PROJECT_CONTEXT/plans/NEXTGEN/SHARD_FORMAT.md, labels v1.2): one public depth model of models.py, one camera mode, a range of image shards -> label shards.

usage: python label.py --teacher NAME --cam U|K --shards START:END --root $NG [--tokens N] [--dtype fp32|bf16] [--limit N] [--device auto|cuda|mps|cpu] [--max-fail F] [--time-left T] [--workers N] [--smoke-fov DEG]
  --shards A:B   image shards A .. B-1 ($NG/images/shard-%06d.tar); absent ones are listed and left alone
  --cam K        the camera from the photo's fov_x_exif (square pixels, principal point at the centre); photos without it are skipped and counted
  --tokens N     MoGe-family models only: base ViT tokens (default: the model's own top level). Recorded in every label and done line
  --dtype bf16   bfloat16 autocast around predict() and around the network's own forward (MoGe's infer switches autocast off there); default fp32 = the models as models.py runs them.
                 Depth Pro 2 H runs in bfloat16 either way
  --limit N      at most N photos per shard (smoke tests, timing). Such shards are recorded as partial; a run without --limit redoes them
  --max-fail F   a shard with more than F of its tried photos failed (and at least 3) stops the run unmarked (default .05); 20 failures above half of the tried photos stop it at once
  --time-left T  Slurm time left (squeue -o %L); no shard starts that would not end 5 minutes before it
  --smoke-fov D  SMOKE TESTS ONLY, K mode: a made-up field of view D for every photo instead of fov_x_exif; refused for a photo whose source is not 'smoke'; recorded in every done line
--tokens, --dtype and --smoke-fov must be the same for every run into one label directory (exit 2 otherwise).
valid = finite, > 0, and the model's own mask where models.py returns one (own_mask = 1), else depth < 1000 m (own_mask = 0); resized by nearest; logd = 0 where not valid.
Labels: $NG/labels/<teacher>_<cam>/shard-%06d.tar, written to .part, fsynced, renamed. Then failures.jsonl (one line per photo without a usable map) and done.jsonl (one line per shard).
A shard is done only with its done line; done shards are skipped, and a shard that another process is writing is skipped. One teacher per process: package names clash (models.py:1).
Exit 0: every shard of the range is done, absent, busy, or left for lack of time (all listed); 3: too many failures in a shard (see failures.jsonl); 2: bad arguments, a label directory made otherwise,
or --cam U for a model that needs the camera (models.NEEDS_K, or NEEDS_K on its class, e.g. da3metric_l).
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import queue
import socket
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import shards  # noqa: E402
import depth_guard  # noqa: E402
import models  # noqa: E402

MIN_FAIL, EARLY_FAIL, MARGIN, WINDOW = 3, 20, 300, 8


def parse(argv):
    p = argparse.ArgumentParser(prog='label.py', description='X38 teacher labels (SHARD_FORMAT.md v1)')
    p.add_argument('--teacher', required=True); p.add_argument('--cam', required=True, choices=shards.CAMS); p.add_argument('--shards', required=True); p.add_argument('--root', required=True)
    p.add_argument('--tokens', type=int); p.add_argument('--limit', type=int); p.add_argument('--device', default='auto'); p.add_argument('--max-fail', type=float, default=.05)
    p.add_argument('--time-left'); p.add_argument('--workers', type=int, default=2); p.add_argument('--dtype', default='fp32', choices=('fp32', 'bf16')); p.add_argument('--smoke-fov', type=float)
    a = p.parse_args(argv)
    try:
        a.start, a.end = (int(x) for x in a.shards.split(':'))
    except ValueError:
        p.error('--shards START:END')
    if not 0 <= a.start < a.end or (a.limit is not None and a.limit < 1) or (a.tokens is not None and a.tokens < 1):
        p.error('need 0 <= START < END, --limit >= 1, --tokens >= 1')
    if a.smoke_fov is not None and (a.cam != 'K' or not 0 < a.smoke_fov < 180):
        p.error('--smoke-fov is for --cam K, with 0 < degrees < 180')
    return a


def settings(a):
    """what must not change within one label directory"""
    return dict(tokens_arg=a.tokens, dtype=a.dtype, smoke_fov=a.smoke_fov)


def set_precision(m, dtype, dev):
    """-> (context manager factory for predict(), counter of autocast forward calls). bf16: autocast around predict() and around the network's forward,
    because MoGe's infer() wraps forward in autocast(enabled=use_fp16) and models.py passes use_fp16=False, which would switch an outer autocast off."""
    calls = [0]
    if dtype == 'fp32':
        return contextlib.nullcontext, calls
    kind = torch.device(dev).type; net = getattr(m, 'm', None)
    if isinstance(net, torch.nn.Module):
        fwd = net.forward

        def forward(*x, **k):
            calls[0] += 1
            with torch.autocast(kind, dtype=torch.bfloat16):
                return fwd(*x, **k)
        net.forward = forward
    return (lambda: torch.autocast(kind, dtype=torch.bfloat16)), calls


def slurm_seconds(s):
    """Slurm duration '[D-]HH:MM:SS', 'MM:SS' -> seconds"""
    days, _, rest = s.strip().rpartition('-'); q = [int(x) for x in rest.split(':')]
    if not 1 <= len(q) <= 3:
        raise ValueError(s)
    q = [0]*(3-len(q))+q
    return (int(days) if days else 0)*86400+q[0]*3600+q[1]*60+q[2]


def pick_device(want):
    if want != 'auto':
        return want
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def device_name(dev):
    return torch.cuda.get_device_name(torch.device(dev)) if dev.startswith('cuda') and torch.cuda.is_available() else dev


def code_identity():
    """sha256 of label.py + models.py + shards.py (concatenated in this order), and of each file and of depth_guard.py"""
    h, each = hashlib.sha256(), {}
    for k, p in (('label', os.path.abspath(__file__)), ('models', models.__file__), ('shards', shards.__file__)):
        with open(p, 'rb') as f:
            b = f.read()
        h.update(b); each[k] = hashlib.sha256(b).hexdigest()
    each['depth_guard'] = shards.sha256_file(depth_guard.__file__)
    return h.hexdigest(), each


def weight_identity(name):
    """{weights file relative to $VO: sha256} from models.weights(); 'unknown' with the reason when models.py names no file"""
    try:
        paths = models.weights(name)
    except (ValueError, FileNotFoundError) as e:
        return {'unknown': f'{type(e).__name__}: {e}'}
    base = os.path.abspath(models.BASE)+os.sep
    return {(p[len(base):] if os.path.abspath(p).startswith(base) else os.path.basename(p)): models.sha256(p) for p in paths}


def model_tokens(m, asked):
    """the tokens value written into every label (SHARD_FORMAT: tokens, or resolution level)"""
    if isinstance(m, models.MoGeLike):
        r = getattr(m.m, 'num_tokens_range', None)
        return asked if asked is not None else (int(r[1]) if r is not None else -1)        # infer() at its default resolution_level 9 uses the top of the range
    if asked is not None:
        raise SystemExit(f'--tokens applies to the MoGe-family models only, not to {type(m).__name__}')
    if isinstance(m, models.Uni):
        return int(m.m.resolution_level)
    if isinstance(m, models.DepthPro2H):
        return 0
    return int(getattr(m, 'tokens', -1))


def camera(fov_x, w, h):
    """3x3 pixel matrix: horizontal field of view fov_x (degrees) over w pixels, square pixels, principal point at the centre"""
    f = w/(2*math.tan(math.radians(fov_x)/2))
    return np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]], np.float64)


def photos(path, cam, smoke_fov=None):
    """(key, meta, rgb or None, error or None, skipped) per photo of an image shard; in K mode a photo without fov_x_exif is skipped undecoded (not with --smoke-fov)"""
    for key, g in shards.iter_members(path):
        if 'jpg' not in g or 'json' not in g:
            yield key, None, None, f'missing member: the shard has {sorted(g)} for this key', False; continue
        try:
            meta = json.loads(g['json'])
        except ValueError as e:
            yield key, None, None, f'meta: {e}', False; continue
        if smoke_fov is not None and meta.get('source') != 'smoke':
            raise SystemExit(f'--smoke-fov is for smoke shards only; {key} has source {meta.get("source")!r}')
        if cam == 'K' and smoke_fov is None and meta.get('fov_x_exif') is None:
            yield key, meta, None, None, True; continue
        try:
            rgb = shards.decode_jpg(g['jpg'])
        except Exception as e:
            yield key, meta, None, f'decode: {type(e).__name__}: {e}', False; continue
        if (meta.get('w'), meta.get('h')) != (rgb.shape[1], rgb.shape[0]):
            yield key, meta, None, f'stored photo is {rgb.shape[1]}x{rgb.shape[0]}, meta says {meta.get("w")}x{meta.get("h")}', False; continue
        yield key, meta, rgb, None, False


class Prefetch:
    """Runs a generator in a thread, a few items ahead. close() stops the thread."""
    END = object()

    def __init__(self, gen, n=4):
        self.q, self.stop = queue.Queue(n), threading.Event(); self.t = threading.Thread(target=self._run, args=(gen,), daemon=True); self.t.start()

    def _put(self, x):
        while not self.stop.is_set():
            try:
                self.q.put(x, timeout=.2); return True
            except queue.Full:
                pass
        return False

    def _run(self, gen):
        try:
            for x in gen:
                if not self._put((x, None)):
                    gen.close(); return
        except BaseException as e:
            self._put((None, e)); return
        self._put((self.END, None))

    def __iter__(self):
        while True:
            x, e = self.q.get()
            if e is not None:
                raise e
            if x is self.END:
                return
            yield x

    def close(self):
        self.stop.set(); self.t.join(5)


def make_label(depth, mask, fov, hw, teacher, cam, tokens):
    """model map (photo size, metres, nan = invalid) and the model's own mask (photo size, or None) -> (npz bytes, None, summary) or (None, reason, None).
    valid = finite & > 0 & (own mask if there is one, else < 1000 m)"""
    h, w = hw; d = np.asarray(depth, np.float32)
    if d.shape != (h, w):
        return None, f'map shape {d.shape}, photo {(h, w)}', None
    v = np.isfinite(d) & (d > 0)
    if mask is not None:
        mk = np.asarray(mask)
        if mk.shape != (h, w) and mk.squeeze().shape == (h, w):
            mk = mk.squeeze()
        if mk.shape != (h, w):
            return None, f'own mask shape {mk.shape}, photo {(h, w)}', None
        v &= mk.astype(bool)
    else:
        v &= d < shards.FAR_M
    logd, valid = shards.resize_log_depth(np.log(np.where(v, d, 1)), v, shards.label_size(h, w))
    if not valid.any():
        return None, f'no valid pixel after resizing to the label size ({int(v.sum())} valid of {v.size} at the photo size; own mask: {mask is not None})', None
    if not (math.isfinite(fov) and 0 < fov < 180):
        return None, f'field of view {fov} degrees', None
    return shards.encode_label(logd, valid, mask is not None, fov, teacher, cam, tokens, w, h), None, (float(valid.mean()), float(np.median(logd[valid])), mask is not None)


def label_shard(i, src, writer, m, a, tokens, pool, ctx=contextlib.nullcontext):
    """Labels one image shard into writer (not committed). -> (counts, failures [(key, reason)], summary, stopped early)"""
    c = dict(photos=0, tried=0, labelled=0, failed=0, skipped_no_exif=0, own_mask=0, model_seconds=0.); fails, vals, meds, fovs, times, dev_k = [], [], [], [], [], 0.
    pending, kw = deque(), ({} if a.tokens is None else dict(num_tokens=a.tokens))

    def drain(keep):
        while len(pending) > keep:
            key, fov, fut = pending.popleft(); data, err, s = fut.result()
            if err is not None:
                fails.append((key, err)); c['failed'] += 1
            else:
                writer.add(f'{key}.npz', data); c['labelled'] += 1; c['own_mask'] += s[2]; vals.append(s[0]); meds.append(s[1]); fovs.append(fov)

    pf = Prefetch(photos(src, a.cam, a.smoke_fov))
    try:
        for key, meta, rgb, err, skip in pf:
            if a.limit is not None and c['tried'] >= a.limit:
                break
            c['photos'] += 1
            if skip:
                c['skipped_no_exif'] += 1; continue
            c['tried'] += 1
            if err is None:
                h, w = rgb.shape[:2]; given = None if a.cam == 'U' else (a.smoke_fov if a.smoke_fov is not None else float(meta['fov_x_exif']))
                if given is not None and not 0 < given < 180:
                    err = f'fov_x_exif {given}'
            if err is None:
                t = time.time()
                try:
                    with ctx():
                        p = m.predict(rgb, None if given is None else camera(given, w, h), where=f'shard-{i:06d}/{key}', return_mask=True, **kw)
                except depth_guard.BadDepth as e:
                    err = f'BadDepth: {e}'
                except Exception as e:                       # systematic errors stop the run through the failure limits
                    err = f'{type(e).__name__}: {e}'
                    if isinstance(e, torch.cuda.OutOfMemoryError) and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                times.append(time.time()-t); c['model_seconds'] += times[-1]
            if err is not None:
                fails.append((key, err)); c['failed'] += 1
            else:
                fov = float(p['fov_x']) if given is None else given
                if given is not None and math.isfinite(float(p['fov_x'])):
                    dev_k = max(dev_k, abs(float(p['fov_x'])-given))
                pending.append((key, fov, pool.submit(make_label, p['depth'], p.get('mask'), fov, (h, w), a.teacher, a.cam, tokens))); drain(WINDOW)
            if c['failed'] >= EARLY_FAIL and c['failed'] > .5*c['tried']:
                drain(0); return c, fails, None, True
        drain(0)
    finally:
        pf.close()
    s = dict(valid_mean=float(np.mean(vals)) if vals else None, depth_median_m=float(np.exp(np.median(meds))) if meds else None,
             fov_median_deg=float(np.median(fovs)) if fovs else None, s_per_photo_median=round(float(np.median(times)), 4) if times else None) | (dict(fov_k_max_dev_deg=dev_k) if a.cam == 'K' else {})
    return c, fails, s, False


def needs_camera(name, m=None):
    """a model that cannot label without a camera: listed in models.NEEDS_K, or (once loaded) its class says NEEDS_K"""
    return name in getattr(models, 'NEEDS_K', ()) or bool(getattr(m, 'NEEDS_K', False))


def main(argc: int, *argv: str) -> int:
    a = parse(list(argv[1:])); t0 = time.time(); run = time.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
    no_u = f'STOP: {a.teacher} needs the camera (NEEDS_K: it has no focal estimator), so it cannot make --cam U labels; use --cam K'
    if a.cam == 'U' and needs_camera(a.teacher):
        print(no_u, flush=True); return 2
    deadline = None
    if a.time_left:
        try:
            deadline = t0+slurm_seconds(a.time_left)-MARGIN
        except ValueError:
            print(f'time left {a.time_left!r} not understood; no time limit used', flush=True)
    ldir = shards.label_dir(a.root, a.teacher, a.cam); os.makedirs(ldir, exist_ok=True); done = shards.read_done(ldir); here = os.path.relpath(ldir, a.root)
    mine = settings(a); other = sorted({json.dumps({k: r.get(k, dict(dtype='fp32').get(k)) for k in mine}, sort_keys=True) for r in shards.read_done(ldir, complete_only=False).values()}
                                       - {json.dumps(mine, sort_keys=True)})
    if other:
        print(f'STOP: {here} holds labels made with {other}, this run asks for {mine}; use another root', flush=True); return 2
    want = [i for i in range(a.start, a.end) if i not in done]; absent = [i for i in want if not os.path.exists(shards.image_shard(a.root, i))]
    todo = [i for i in want if i not in absent]; digest, code = code_identity()
    print(f'X38 label run {run}: teacher {a.teacher}, camera {a.cam}, shards {a.start}:{a.end}: {len(todo)} to do, {a.end-a.start-len(want)} done before, {len(absent)} absent'
          + (f' {absent[:10]}{"..." if len(absent) > 10 else ""}' if absent else '') + f'; code {digest[:16]}', flush=True)
    if not todo:
        print('NOTHING TO DO', flush=True); return 0
    wsha = weight_identity(a.teacher); seen = {json.dumps(r.get('weights'), sort_keys=True) for r in done.values()} - {json.dumps(wsha, sort_keys=True)}
    if seen and 'unknown' not in wsha:
        print(f'STOP: {here} holds labels of other weights {sorted(seen)}; these are {wsha}', flush=True); return 2
    dev = pick_device(a.device); gpu = device_name(dev); ta = time.time(); m = models.load(a.teacher, dev)
    if a.cam == 'U' and needs_camera(a.teacher, m):
        print(no_u, flush=True); return 2
    tokens = model_tokens(m, a.tokens); ctx, calls = set_precision(m, a.dtype, dev)
    print(f'model {a.teacher} on {dev} ({gpu}) loaded in {time.time()-ta:.0f} s; tokens {tokens}; {a.dtype}; weights '
          + (wsha['unknown'] if 'unknown' in wsha else ', '.join(f'{os.path.basename(k)} {v[:16]}' for k, v in wsha.items()))
          + f'; torch {torch.__version__}, python {platform.python_version()}' + (f'; SMOKE: made-up field of view {a.smoke_fov} degrees for every photo' if a.smoke_fov is not None else ''), flush=True)
    env = dict(gpu=gpu, device=dev, host=socket.gethostname(), slurm=os.environ.get('SLURM_JOB_ID'), slurm_array=os.environ.get('SLURM_ARRAY_JOB_ID'), slurm_task=os.environ.get('SLURM_ARRAY_TASK_ID'),
               torch=torch.__version__, python=platform.python_version(), numpy=np.__version__, code_digest=digest, code=code, weights=wsha, dtype=a.dtype, smoke_fov=a.smoke_fov)
    longest, total, n_shards, left = 0., 0, 0, []
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        for k, i in enumerate(todo):
            if deadline is not None and time.time()+longest > deadline:
                left = todo[k:]; break
            try:
                w = shards.ShardWriter(shards.label_shard(a.root, a.teacher, a.cam, i))
            except shards.Busy:
                print(f'shard {i:06d}: another process is writing it; left alone', flush=True); continue
            with w:
                if i in shards.read_done(ldir):
                    w.abort(); print(f'shard {i:06d}: finished by another process meanwhile', flush=True); continue
                ts = time.time(); c, fails, s, early = label_shard(i, shards.image_shard(a.root, i), w, m, a, tokens, pool, ctx); dt = time.time()-ts
                frec = [dict(shard=i, key=key, reason=r, run=run, teacher=a.teacher, cam=a.cam) for key, r in fails]
                if early or (c['failed'] >= MIN_FAIL and c['failed'] > a.max_fail*c['tried']):
                    w.abort(); shards.append_jsonl(os.path.join(ldir, 'failures.jsonl'), [r | dict(stopped=True) for r in frec])
                    print(f'STOP: shard {i:06d}: {c["failed"]} of {c["tried"]} tried photos failed{" (stopped early)" if early else ""}, above the limit; not marked done. '
                          f'First reasons: {[r for _, r in fails[:3]]}. All in failures.jsonl (run {run})', flush=True)
                    return 3
                w.commit(); out = shards.label_shard(a.root, a.teacher, a.cam, i)
                rec = dict(shard=i, teacher=a.teacher, cam=a.cam, tokens=tokens, tokens_arg=a.tokens, limit=a.limit, complete=a.limit is None, run=run, **c, seconds=round(dt, 3),
                           s_per_photo=round(c['model_seconds']/max(c['tried'], 1), 4), **s, image_sha256=shards.sha256_file(shards.image_shard(a.root, i)),
                           label_sha256=shards.sha256_file(out), label_bytes=os.path.getsize(out), time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **env,
                           peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 2) if dev.startswith('cuda') and torch.cuda.is_available() else None,
                           autocast_forward_calls=calls[0] if a.dtype != 'fp32' else None)
                shards.append_jsonl(os.path.join(ldir, 'failures.jsonl'), frec); shards.append_jsonl(os.path.join(ldir, 'done.jsonl'), [rec])
            longest, total, n_shards = max(longest, dt), total+c['labelled'], n_shards+1; el = time.time()-t0
            print(f'shard {i:06d} [{k+1}/{len(todo)}]: {c["labelled"]} labelled, {c["failed"]} failed, {c["skipped_no_exif"]} skipped (no EXIF angle) of {c["photos"]} photos '
                  f'in {dt:.0f} s = {c["labelled"]/max(dt, 1e-9):.2f} photos/s (model {rec["s_per_photo"]:.3f} s/photo); run: {total} labelled in {el:.0f} s, '
                  f'{total/max(el, 1e-9):.2f} photos/s, about {(len(todo)-k-1)*el/n_shards/60:.0f} min left', flush=True)
    if left:
        print(f'TIME: {len(left)} shards left for another run (first {left[0]:06d}); done shards will be skipped', flush=True)
    print(f'DONE run {run}: {n_shards} shards, {total} photos labelled in {time.time()-t0:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
