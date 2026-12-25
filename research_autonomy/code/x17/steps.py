"""X17: MoGe-2 (the version with normals) on 40 photos of KITTI, fed in 11 ways, without and with the true field of view. Rules: experiments/X17_feeding_steps/SPEC.md. Runs on the cluster, one GPU.
The camera setting X is a control: the true focal length times 1.10, on W36 and L36 only.
usage: python steps.py --smoke                     a made-up picture; tests program and speed, opens no photo
       python steps.py <cohort_v1.json> <out dir>  one line per photo, setting and camera in records.jsonl (resumable by photo); values at the measured points in points/<n>.npz
Truth is used for scoring only."""
import json
import hashlib
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

VO = os.environ['VO']; sys.path.insert(0, f'{VO}/code/ra')
import depth_guard
import models

KITTI = f'{VO}/data/moge_eval/KITTI'; WEIGHTS = '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01'
LONG = 3600; SHORT = 1800        # image tokens: level 9 of the published runs; the old runs


def old_resize(rgb, short=384):
    """The old runs' resize (research_reset/data/interface.py, resize_short_side): bilinear with antialiasing, rounded to 8 bit."""
    H, W = rgb.shape[:2]; h, w = short, int(round(W*short/H)); assert H <= W
    t = F.interpolate(torch.from_numpy(rgb).permute(2, 0, 1)[None].float(), (h, w), mode='bilinear', align_corners=False, antialias=True)
    return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def to_truth(d, ok, hw):
    """The old runs' way back to the size of the truth (research_reset/evaluation/metrics.py, to_gt_grid)."""
    d, ok = torch.from_numpy(d), torch.from_numpy(ok); ok = ok & torch.isfinite(d) & (d > 0); d = torch.where(ok, d, torch.zeros_like(d))
    if tuple(d.shape) == tuple(hw): return d.numpy(), ok.numpy()
    f = lambda x: F.interpolate(x[None, None].float(), tuple(hw), mode='bilinear', align_corners=False)[0, 0]
    return f(d).numpy(), (f(ok) >= 1-1e-6).numpy()


def frames(q, loader):
    """name -> (rgb, depth with 0 = none, K in pixels). q: the loader's own reading of one stored photo."""
    rgb, K = q['image'], q['intrinsics'].astype(np.float64).copy(); H, W = rgb.shape[:2]; K[0] *= W; K[1] *= H
    d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float32); out = {'W': (rgb, d, K)}
    def cut(w, h):
        x, y = (W-w)//2, (H-h)//2; k = K.copy(); k[0, 2] -= x; k[1, 2] -= y; return np.ascontiguousarray(rgb[y:y+h, x:x+w]), d[y:y+h, x:x+w].copy(), k
    def turn(w, h):
        p = loader._process_instance({**{k: (v.copy() if hasattr(v, 'copy') else v) for k, v in q.items()}, 'width': w, 'height': h}); assert p.get('label_type') != 'invalid'
        k = p['intrinsics'].numpy().astype(np.float64).copy(); k[0] *= w; k[1] *= h
        return (p['image'].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8), np.where(p['depth_mask'].numpy(), p['depth'].numpy(), 0).astype(np.float32), k
    out |= dict(T=turn(W, H), C=cut(2*H, H), L=turn(750, 375), S=cut(2*H, round(2*H*H/W)))
    return out


def settings(fr):
    """name -> (frame, photo as fed, tokens)"""
    s = {'A0': ('W', old_resize(fr['W'][0]), SHORT)}
    for f in 'WTCL':
        for t in (SHORT, LONG): s[f'{f}{t//100}'] = (f, fr[f][0], t)
    a = lambda f: fr[f][0].shape[0]*fr[f][0].shape[1]
    s['S36'] = ('S', fr['S'][0], LONG); s['Lp'] = ('L', fr['L'][0], round(LONG*a('L')/a('W')))
    return s


class Model:
    """MoGe-2's own infer(), full precision, no mask applied. The network runs once per picture; infer() is then called for both cameras on copies of its output."""
    def __init__(self):
        self.g = models.load('moge2_normal'); p = models.snap('microsoft/moge-2-vitl-normal', '*.pt'); assert hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest() == WEIGHTS; assert list(self.g.m.num_tokens_range) == [1200, 3600]
        self.net = self.g.m.forward; self.kept = None; self.g.m.forward = self.once

    def once(self, image, num_tokens):
        if self.kept is None: self.kept = self.net(image, num_tokens=num_tokens)
        return {k: v.clone() for k, v in self.kept.items()}

    @torch.inference_mode()
    def __call__(self, rgb, tokens, fov, where, control=False):
        self.kept = None; x = torch.from_numpy(rgb).to(self.g.dev).permute(2, 0, 1).float()/255; out = {}
        for cam, v in (('U', None), ('K', fov), ('X', float(np.degrees(2*np.arctan(np.tan(np.radians(fov/2))/1.1)))))[:3 if control else 2]:
            o = self.g.m.infer(x, num_tokens=tokens, fov_x=v, apply_mask=False, use_fp16=False); d = o['depth'].float().cpu().numpy(); d[~np.isfinite(d) | (d <= 0)] = np.nan
            out[cam] = depth_guard.check(d, rgb.shape[:2], 'moge2_normal', where), o['mask'].cpu().numpy().astype(bool), float(np.degrees(2*np.arctan(.5/float(o['intrinsics'][0, 0]))))
        return out


def line(d, ok, g, win=None):
    """d, ok: map and the model's own mask as the model gave them; g: truth, 0 = none. New score, old score, new score in the window."""
    nan = np.isnan(d); D, _ = to_truth(np.where(nan, 0, d), ~nan, g.shape); DM, M = to_truth(np.where(nan, 0, d), ok & ~nan, g.shape); m = (g > 0) & (D > 0); r = np.log(D[m].astype(np.float64)/g[m])
    o = (g >= .1) & (g <= 80) & M & (DM > 0); e = dict(new=float(np.median(r)), n=int(m.sum()), n_truth=int((g > 0).sum()), old=float(np.log(np.median(DM[o].astype(np.float64)))-np.log(np.median(g[o].astype(np.float64)))), n_old=int(o.sum()))
    if win is not None: x, y, w, h = win; k = np.zeros_like(m); k[y:y+h, x:x+w] = True; k &= m; e |= dict(window=float(np.median(np.log(D[k].astype(np.float64)/g[k]))), n_window=int(k.sum()))
    return e, D[g > 0].astype(np.float32), (M & (DM > 0))[g > 0], DM[g > 0].astype(np.float32)


def smoke():
    rng = np.random.default_rng(0); y, x = np.mgrid[:375, :1242]; rgb = np.stack([x/1242*200, y/375*200, (x+y) % 60*3], -1); rgb = (rgb+rng.normal(0, 8, rgb.shape)).clip(0, 255).astype(np.uint8); m = Model(); fov = 81.4
    for t in (LONG, LONG, SHORT):
        torch.cuda.synchronize(); a = time.time(); o = m(rgb, t, fov, 'made-up'); torch.cuda.synchronize(); print(f'{t} tokens, both cameras: {time.time()-a:.2f} s; U {np.nanmedian(o["U"][0]):.4f} m at {o["U"][2]:.1f} degrees, K {np.nanmedian(o["K"][0]):.4f} m at {o["K"][2]:.1f}')
    m.g.m.forward = m.net; z = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float()/255
    for c, v in (('U', None), ('K', fov)):
        p = m.g.m.infer(z, num_tokens=SHORT, fov_x=v, apply_mask=False, use_fp16=False)['depth'].cpu().numpy(); print('kept output against a plain call,', c, 'largest relative difference', float(np.nanmax(np.abs(p/o[c][0]-1))))
    g = np.where(rng.random(rgb.shape[:2]) < .05, np.nan_to_num(o['K'][0])*np.exp(-.1), 0).astype(np.float32); e = line(o['K'][0], o['K'][1], g, (246, 0, 750, 375))[0]; print('planted error +.1:', e); return 0


def main(argc: int, *argv: str) -> int:
    if argv[1] == '--smoke': return smoke()
    import prep_mogeeval as pm
    out = argv[2]; os.makedirs(f'{out}/points', exist_ok=True); path = f'{out}/records.jsonl'; entries = json.load(open(argv[1]))['domains']['kitti']['entries']; assert len(entries) == 40
    done = {json.loads(x)['id'] for x in open(path)} if os.path.exists(path) else set(); L = pm.EvalDataLoaderPipeline(KITTI, 750, 375); at = {s: i for i, s in enumerate(L.filenames)}; m = Model(); t0 = time.time()
    for n, r in enumerate(entries):
        i = r['source']
        if i in done: continue
        q = L._load_instance(at[i]); H, W = q['image'].shape[:2]; assert [H, W] == r['hw'], i; same = hashlib.sha256(q['image'].tobytes()).hexdigest() == r['rgb_sha256']
        fr = frames(q, L); rows, keep = [], {f'truth_{f}': fr[f][1][fr[f][1] > 0] for f in fr}; keep |= {f'at_{f}': np.flatnonzero(fr[f][1] > 0).astype(np.int32) for f in fr}; keep |= {f'shape_{f}': np.array(fr[f][1].shape) for f in fr}
        for s, (f, rgb, tokens) in settings(fr).items():
            g, K = fr[f][1:]; fov = models.fov_from_K(K, g.shape[1])
            for cam, (d, ok, seen) in m(rgb, tokens, fov, f'{i} {s}', s in ('W36', 'L36')).items():
                e, v, mask, vm = line(d, ok, g, ((W-2*H)//2, 0, 2*H, H) if f == 'W' else None); keep |= {f'{s}_{cam}': v, f'{s}_{cam}_mask': mask}
                if s == 'A0': keep[f'{s}_{cam}_masked'] = vm
                rows.append(dict(id=i, scene=r['scene'], same_pixels=same, setting=s, frame=f, cam=cam, hw=list(g.shape), fed=list(rgb.shape[:2]), tokens=tokens, fov=seen, fov_true=fov, **e))
        np.savez_compressed(f'{out}/points/{n:02d}.npz', id=i, **keep)
        with open(path, 'a') as h: h.write(''.join(json.dumps(x)+'\n' for x in rows))
        if n % 5 == 0: print(n+1, 'photos', round(time.time()-t0), 's', flush=True)
    print('DONE', round(time.time()-t0), 's', flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
