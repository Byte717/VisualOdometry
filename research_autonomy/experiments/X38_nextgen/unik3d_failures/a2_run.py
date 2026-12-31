"""Step 2: UniK3D ViT-L (models.load('unik3d'), U mode) on the copied photos; raw output at network, photo and label size, and the labeler's own make_label verdict.
Variants (diagnostic only): K from MoGe-2's predicted fov; resolution_level 0; the photo shrunk to long side 512."""
import json
import math
import os
import sys
import time

import numpy as np
import torch


def stats(a):
    a = np.asarray(a, np.float64); f = np.isfinite(a); g = a[f]
    q = np.quantile(g, [0, .01, .5, .99, 1]).tolist() if g.size else [None]*5
    return dict(n=int(a.size), nonfinite=float(1-f.mean()), le0=float((g <= 0).sum()/a.size), ge1000=float((g >= 1000).sum()/a.size),
                ok=float(((g > 0) & (g < 1000)).sum()/a.size), q=[None if x is None else round(x, 4) for x in q])


def main(argc: int, *argv: str) -> int:
    code, d = argv[1], argv[2]
    sys.path[:0] = [f'{code}/nextgen', code]
    import label, models, shards, depth_guard
    dev = 'cuda'; t0 = time.time(); m = models.load('unik3d', dev); net = m.m
    print('loaded', round(time.time()-t0, 1), 's', torch.cuda.get_device_name(0), torch.__version__, 'resolution_level', net.resolution_level, 'interp', net.interpolation_mode,
          'shape_constraints', net.shape_constraints, flush=True)
    cap = {}

    def hook(mod, inp, out):
        if isinstance(out, dict) and 'distance' in out and 'confidence' in out:
            cap['dist'] = out['distance'].detach().float().cpu().numpy(); cap['conf'] = out['confidence'].detach().float().cpu().numpy()
    for _, ch in net.named_children():
        ch.register_forward_hook(hook)
    sel = json.load(open(f'{d}/a2_sel.json')); out = open(f'{d}/a2_out.jsonl', 'w'); RMAX = math.exp(10.)

    def run(rgb, K=None):
        cap.clear()
        with torch.inference_mode():
            x = torch.from_numpy(rgb).permute(2, 0, 1); cam = None
            if K is not None:
                from unik3d.utils.camera import Pinhole
                cam = Pinhole(K=torch.from_numpy(np.asarray(K, np.float32))[None])
            o = net.infer(x, cam)
        p = o['points'][0].float().cpu().numpy(); q = p[:, p.shape[1]//2]; a = np.degrees(np.arctan2(q[0], q[2]))
        return p, float(a[-1]-a[0]), dict(cap)

    for r in sel:
        key = r['key']; rgb = shards.decode_jpg(open(f'{d}/photos/{key}.jpg', 'rb').read()); h, w = rgb.shape[:2]; rec = dict(key=key, cls=r['cls'], w=w, h=h, moge2_fov=r['moge2_fov'], moge2_med=r['moge2_med'])
        p, fov, c = run(rgb); z = p[2]
        rec['full'] = dict(z=stats(z), dist=stats(np.linalg.norm(p, axis=0)), fov_mid_row=round(fov, 3))
        if 'dist' in c:
            nd = c['dist']; rec['net'] = dict(shape=list(nd.shape), radius=stats(nd), sat_hi=float((nd >= RMAX*.999).mean()), sat_lo=float((nd <= math.exp(-6)*1.001).mean()),
                                               conf_median=float(np.median(c['conf'])))
        lh, lw = shards.label_size(h, w); rows = np.minimum(((np.arange(lh)+.5)*h/lh).astype(int), h-1); cols = np.minimum(((np.arange(lw)+.5)*w/lw).astype(int), w-1)
        rec['label_grid_z'] = stats(z[rows[:, None], cols[None, :]]); rec['label_hw'] = [lh, lw]
        try:                                                     # the labeler's own path: models.py predict, then label.make_label
            pr = m.predict(rgb, None, where=key, return_mask=True)
            data, err, s = label.make_label(pr['depth'], pr.get('mask'), float(pr['fov_x']), (h, w), 'unik3d', 'U', label.model_tokens(m, None))
            rec['labeler'] = dict(fov_x=float(pr['fov_x']), err=err, valid_mean=None if s is None else s[0], median_m=None if s is None else math.exp(s[1]))
        except depth_guard.BadDepth as e:
            rec['labeler'] = dict(err=f'BadDepth: {e}')
        pK, _, _ = run(rgb, label.camera(r['moge2_fov'], w, h)); rec['K_moge2_fov'] = dict(z=stats(pK[2]))
        net.resolution_level = 0; p0, f0, _ = run(rgb); net.resolution_level = 9; rec['res_level0'] = dict(z=stats(p0[2]), fov_mid_row=round(f0, 3))
        from PIL import Image
        k = 512/max(h, w); small = np.asarray(Image.fromarray(rgb).resize((max(1, round(w*k)), max(1, round(h*k))), Image.BILINEAR))
        ps, fs, _ = run(small); rec['small512'] = dict(z=stats(ps[2]), fov_mid_row=round(fs, 3))
        out.write(json.dumps(rec)+'\n'); out.flush()
        print(key, r['cls'], 'fov', rec['full']['fov_mid_row'], 'z ok', round(rec['full']['z']['ok'], 4), 'z q', rec['full']['z']['q'], 'net sat_hi', rec.get('net', {}).get('sat_hi'),
              '| labeler', rec['labeler'].get('err'), '| K(moge2 fov) ok', round(rec['K_moge2_fov']['z']['ok'], 3), 'med', rec['K_moge2_fov']['z']['q'][2],
              '| lvl0 ok', round(rec['res_level0']['z']['ok'], 3), 'fov', rec['res_level0']['fov_mid_row'], '| 512 ok', round(rec['small512']['z']['ok'], 3), 'fov', rec['small512']['fov_mid_row'], flush=True)
    out.close(); print('DONE', round(time.time()-t0, 1), 's, peak GB', round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
