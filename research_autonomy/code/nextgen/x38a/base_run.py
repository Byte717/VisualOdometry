"""X38a step 3 (GPU): MoGe-2 ViT-B ('B', models.py moge2_vitb, camera unknown, its top tokens, fp32, exactly as models.py runs it) over image shards,
on the whole photo (view 0) and, for training photos, on N_CROPS crop views (x38a_common.crop_box; the teachers never see these crops).

usage: python base_run.py --root $NG --shards A:B [--device auto] [--limit N] [--time-left T] [--max-fail .05]
Per image shard i, written atomically, then one line in $NG/x38a/base/done.jsonl (a shard is done only with that line; done shards are skipped):
  $NG/x38a/base/shard-%06d.tar   <key>-v<j>.npz: logd (float16, ln of B's depth) and valid (uint8: finite, > 0, inside B's mask > .5) at the view's
                                 box in label pixels (view 0: the label size of SHARD_FORMAT; bilinear on log depth, shards.resize_log_depth)
  $NG/x38a/base/shard-%06d.npz   per view: key, j, box (label px y0 y1 x0 x1), pbox (photo px), ln_s (B's scale-head output = ln s_B), cls (float16,
                                 the scale head's input), fov_x, valid_frac
Training photos: json x38a_role 'train', or no x38a_role and split 'train'. The maps are deleted after build_targets.py (RULES §8).
Exit 0: all shards done or absent; 3: a shard had more than --max-fail of its photos fail (not marked done); 2: bad arguments."""
import argparse
import io
import os
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x38a_common as xc  # noqa: E402
import shards  # noqa: E402


def base_dir(root):
    return f'{root}/x38a/base'


class Hooked:
    """B with a forward hook on its scale head: every predict() also gives ln s_B and the class token the head saw."""
    def __init__(self, m):
        self.m, self.cap = m, []
        m.m.scale_head.register_forward_hook(lambda mod, inp, out: self.cap.append((inp[0].detach().float().cpu().numpy(), out.detach().float().cpu().numpy())))
        r = getattr(m.m, 'num_tokens_range', None); self.tokens = int(r[1]) if r is not None else -1

    def __call__(self, rgb, where):
        """-> depth (photo size, nan = invalid), mask (bool or None), fov_x, ln_s, cls"""
        self.cap.clear(); p = self.m.predict(np.ascontiguousarray(rgb), None, where=where, return_mask=True)
        assert len(self.cap) == 1 and self.cap[0][1].shape == (1, 1), f'{where}: scale head ran {len(self.cap)} times'
        cls, ln_s = self.cap[0]; return p['depth'], p.get('mask'), float(p['fov_x']), float(ln_s[0, 0]), cls[0]


def b_map(depth, mask, hw):
    """B's map -> (logd float32, valid bool) at hw (label pixels); valid = finite, > 0, inside B's own mask."""
    d = np.asarray(depth, np.float32); v = np.isfinite(d) & (d > 0)
    if mask is not None:
        v &= np.asarray(mask, bool)
    L, V = shards.resize_log_depth(np.log(np.where(v, d, 1)), v, hw)
    if not V.any():
        raise ValueError('no valid pixel of B at the label size')
    return L, V


def is_train(meta):
    return meta.get('x38a_role', 'train' if meta.get('split') == 'train' else 'holdout') == 'train'


def base_shard(i, root, model, limit=None, max_fail=.05):
    """B over the views of image shard i -> (ok, counts, failures). model(rgb, where) as Hooked."""
    out = base_dir(root); os.makedirs(out, exist_ok=True); A = {k: [] for k in ('key', 'j', 'box', 'pbox', 'ln_s', 'cls', 'fov_x', 'valid_frac')}; fails, photos = [], 0; t0 = time.time()
    with shards.ShardWriter(f'{out}/shard-{i:06d}.tar') as w:
        for n, (key, meta, rgb) in enumerate(shards.iter_images(shards.image_shard(root, i))):
            if limit is not None and n >= limit:
                break
            h, wd = rgb.shape[:2]; hl, wl = shards.label_size(h, wd); views = range(1+xc.N_CROPS) if is_train(meta) else (0,); photos += 1
            for j in views:
                box = xc.crop_box(key, j, hl, wl); pb = xc.photo_box(box, hl, wl, h, wd)
                try:
                    d, mk, f, s, c = model(rgb[pb[0]:pb[1], pb[2]:pb[3]], f'shard-{i:06d}/{key}/v{j}'); L, V = b_map(d, mk, (box[1]-box[0], box[3]-box[2]))
                except Exception as e:
                    fails.append(dict(shard=i, key=key, j=j, reason=f'{type(e).__name__}: {e}')); continue
                w.add(f'{key}-v{j}.npz', shards.npz_bytes(dict(logd=np.where(V, L, 0).astype(np.float16), valid=V.astype(np.uint8))))
                for k, v in zip(A, (key, j, box, pb, s, c, f, float(V.mean()))):
                    A[k].append(v)
        tried = len(A['key'])+len(fails)
        if tried == 0 or len(fails) > max(2, max_fail*tried):
            w.abort(); return False, dict(photos=photos, views=tried, failed=len(fails)), fails
        xc.save_npz_atomic(f'{out}/shard-{i:06d}.npz', key=np.array(A['key']), j=np.array(A['j'], np.int16), box=np.array(A['box'], np.int32), pbox=np.array(A['pbox'], np.int32),
                           ln_s=np.array(A['ln_s'], np.float32), cls=np.stack(A['cls']).astype(np.float16), fov_x=np.array(A['fov_x'], np.float32), valid_frac=np.array(A['valid_frac'], np.float32))
    dt = time.time()-t0; return True, dict(photos=photos, views=tried, failed=len(fails), seconds=round(dt, 2), s_per_view=round(dt/max(tried, 1), 4)), fails


def read_maps(root, i):
    """{(key, j): (logd float32, valid bool)} and the scalars of base shard i"""
    S = dict(np.load(f'{base_dir(root)}/shard-{i:06d}.npz')); M = {}
    for name, g in shards.iter_members(f'{base_dir(root)}/shard-{i:06d}.tar'):
        k, _, j = name.rpartition('-v'); z = np.load(io.BytesIO(g['npz'])); M[k, int(j)] = (z['logd'].astype(np.float32), z['valid'].astype(bool))
    return M, S


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(prog='base_run.py'); p.add_argument('--root', required=True); p.add_argument('--shards', required=True); p.add_argument('--device', default='auto')
    p.add_argument('--limit', type=int); p.add_argument('--time-left'); p.add_argument('--max-fail', type=float, default=.05); a = p.parse_args(list(argv[1:]))
    s0, s1 = (int(x) for x in a.shards.split(':')); t0 = time.time(); out = base_dir(a.root); os.makedirs(out, exist_ok=True)
    deadline = t0+xc.slurm_seconds(a.time_left)-300 if a.time_left else None
    done = {int(r['shard']) for r in shards.read_jsonl(f'{out}/done.jsonl') if r.get('complete', True)}
    todo = [i for i in range(s0, s1) if i not in done and os.path.exists(shards.image_shard(a.root, i))]
    print(f'X38a base run: shards {s0}:{s1}, {len(todo)} to do', flush=True)
    if not todo:
        print('NOTHING TO DO', flush=True); return 0
    import torch
    import models
    dev = xc.pick_device(a.device); m = models.load(xc.B_NAME, dev); model = Hooked(m); digest, code = xc.code_identity()
    env = dict(device=dev, gpu=torch.cuda.get_device_name() if xc.is_cuda(dev) else dev, host=socket.gethostname(), slurm=os.environ.get('SLURM_JOB_ID'), torch=torch.__version__,
               code_digest=digest, weights={os.path.basename(q): models.sha256(q) for q in models.weights(xc.B_NAME)}, tokens=model.tokens,
               b_params=sum(q.numel() for q in m.m.parameters()), b_scale_head_params=sum(q.numel() for q in m.m.scale_head.parameters()))
    longest = 0.
    for k, i in enumerate(todo):
        if deadline is not None and time.time()+longest > deadline:
            print(f'TIME: {len(todo)-k} shards left (first {i:06d})', flush=True); break
        try:
            ok, c, fails = base_shard(i, a.root, model, a.limit, a.max_fail)
        except shards.Busy:
            print(f'shard {i:06d}: another process is writing it', flush=True); continue
        shards.append_jsonl(f'{out}/failures.jsonl', fails)
        if not ok:
            print(f'STOP: shard {i:06d}: {c["failed"]} of {c["views"]} views failed; first {fails[:2]}', flush=True); return 3
        shards.append_jsonl(f'{out}/done.jsonl', [dict(shard=i, complete=a.limit is None, time=time.strftime('%Y-%m-%dT%H:%M:%S'), **c, **env,
                                                        peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 2) if xc.is_cuda(dev) else None)])
        longest = max(longest, c['seconds']); print(f'shard {i:06d} [{k+1}/{len(todo)}]: {c["photos"]} photos, {c["views"]} views, {c["failed"]} failed, {c["s_per_view"]:.3f} s/view', flush=True)
    print(f'DONE in {time.time()-t0:.0f} s', flush=True); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
