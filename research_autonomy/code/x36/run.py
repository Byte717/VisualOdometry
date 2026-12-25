"""X36: the largest Depth Pro 2 on the photos of X22, whole (W) and cut (L, every 20th), without (U) and with (K) the true camera. Rules: experiments/X36_depthpro2_giant/RULES.md. Runs on the cluster, one GPU.
Photos, truth, frames, cameras and score are X22's own code (code/x22/run.py), imported, not copied. Truth is used for scoring only.
The model as the published runs used it (DIMED, eval/baselines/depth_pro2.py): stored size, padded by the model to a multiple of 32, bfloat16; K = fx in pixels only; far values cut at 1000 m; no camera = the makers' own focal estimator.
usage: python run.py --smoke                                    a made-up picture; opens no photo
       python run.py <list.json> <out dir> <stage 1 or 2>       one line per photo and way in depthpro2_h_<stage>.jsonl; picks up where it stopped"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

VO = os.environ['VO']; sys.path[:0] = [f'{VO}/code/ra', f'{VO}/code/x16']
S = importlib.util.spec_from_file_location('x22run', f'{VO}/code/x22/run.py'); X = importlib.util.module_from_spec(S); S.loader.exec_module(X)
import models

NAME = 'depthpro2_h'; REPO = f'{VO}/code/ml-depth-pro-2'; COMMIT = 'aa389cbb0b74341664ed663a0966c859905cd6c0'; W = f'{VO}/weights/apple'
SHA = {'DepthPro2-H': 'cfc532336019abd2128b04be2c2967175522e46de69222ef72b87c6675ee3b17', 'DepthPro2-focal': '8f567d1c97ff916137288668f6bd306ce2094da2e2b852b0e4539dbb139c8c86'}
SHA_X22 = '67875b811b28432b6fad2546410c9813fb45e2f97b3210875ccb9464bb800c24'; SHA_LIST = 'eeb3ded05e68869765141021220b3a26e7038e3e3d7ca16400aa0d98edf0bd32'; FAR = 1000.


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


class Giant:
    """The network runs once per picture; the camera enters only afterwards: depth = f / (width x inverse depth)."""
    def __init__(self):
        for k, v in SHA.items(): assert sha(f'{W}/{k}/model.safetensors') == v, ('another weights file', k)
        git = lambda *a: subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True, check=True).stdout.strip(); assert git('rev-parse', 'HEAD') == COMMIT and not git('status', '--porcelain', '--untracked-files=no'), 'another code'
        import timm, torchvision                                # before the empty stand-ins below, which would disturb their own checks
        for k in ('av', 'pillow_heif'): sys.modules[k] = types.ModuleType(k)            # only for video and HEIC files, which are not used here
        sys.modules['pillow_heif'].register_heif_opener = lambda: None
        sys.path.insert(0, f'{REPO}/src')
        from safetensors.torch import load_file
        from depth_pro_2.model import DepthPro2, to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator
        m = DepthPro2.from_pretrained(f'{W}/DepthPro2-H', precision=torch.bfloat16, strict=True); m.fov = FOVEstimator(torch.bfloat16); m.fov.load_state_dict(load_file(f'{W}/DepthPro2-focal/model.safetensors'), strict=True)
        self.m = m.to('cuda').eval(); self.norm = to_normalized_tensor; print(NAME, 'runs', sys.modules['depth_pro_2.model'].__file__.split('/vo/')[-1], COMMIT[:8], f'{sum(p.numel() for p in m.parameters())/1e6:.1f} M parameters with the focal estimator', flush=True)

    @torch.inference_mode()
    def __call__(self, rgb, cams, where):
        x = self.norm(rgb, torch.device('cuda')); inv = self.m.predict_inverse_depth(x[None])[0].float(); out = {}; w = rgb.shape[1]
        for c, K in cams.items():
            f = float(self.m.fov.focal_length_px(x[None])) if K is None else float(K[0, 0]); d = f/(w*inv); d = torch.nan_to_num(d, nan=0., posinf=FAR).clamp_max(FAR).cpu().numpy(); d[d <= 0] = np.nan
            try: d = models.depth_guard.check(d, rgb.shape[:2], NAME, f'{where} {c}')
            except models.depth_guard.BadDepth as e: print('LOST', e, flush=True); d = np.full(rgb.shape[:2], np.nan, np.float32)
            out[c] = dict(depth=d, fov_x=float(np.degrees(2*np.arctan(w/(2*f)))))
        return out


def smoke():
    rng = np.random.default_rng(0); m = Giant()
    for h, w in ((375, 1242), (1366, 2048), (1216, 1936)):
        y, x = np.mgrid[:h, :w]; rgb = (np.stack([x/w*200, y/h*200, (x+y) % 60*3], -1)+rng.normal(0, 8, (h, w, 3))).clip(0, 255).astype(np.uint8); K = np.array([[.58*w, 0, w/2], [0, .58*w, h/2], [0, 0, 1]]); cams = dict(U=None, K=K, X=X.longer(K))
        for _ in range(2): torch.cuda.synchronize(); a = time.time(); o = m(rgb, cams, 'made-up'); torch.cuda.synchronize(); a = time.time()-a
        with torch.inference_mode(): t = m.norm(rgb, torch.device('cuda')); plain = {c: torch.nan_to_num(m.m.infer(t, f_px=None if k is None else k[0, 0])['depth'].float(), posinf=FAR).clamp_max(FAR).cpu().numpy() for c, k in cams.items()}
        print(f'{h} x {w}: {a:.2f} s, middle depth', {c: round(float(np.nanmedian(v["depth"])), 4) for c, v in o.items()}, 'angle', {c: round(v['fov_x'], 1) for c, v in o.items()}, 'against the makers\' infer(), largest relative difference', {c: float(np.nanmax(np.abs(plain[c]/o[c]['depth']-1))) for c in cams}, f'memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB', flush=True)
        far = {c: float(np.nanmax(np.abs(plain[c]/o[c]['depth']-1))) for c in cams}; assert max(far.values()) <= 1e-4 and np.isfinite(o['K']['depth']).mean() >= .99, ('not the makers\' own answer', far)
        g = np.where(rng.random((h, w)) < .05, np.nan_to_num(o['K']['depth'])*np.exp(-.1), 0); print('  planted error +.1:', X.score(o['K']['depth'], g))
    return 0


def main(argc: int, *argv: str) -> int:
    assert sha(f'{VO}/code/x22/run.py') == SHA_X22, 'another X22 program'
    if argv[1] == '--smoke': return smoke()
    assert sha(argv[1]) == SHA_LIST, 'another list'; P = X.Photos(argv[1]); out, stage = argv[2], argv[3]; assert stage in '12'; os.makedirs(out, exist_ok=True); path = f'{out}/{NAME}_{stage}.jsonl'; first = lambda s, k: s == 'KITTI' or k % 20 == 0; done = set()
    if os.path.exists(path):           # a line cut off by a stop is dropped; a photo counts as done only with all its lines
        good = open(path).read().split('\n')[:-1]; done = {(r['set'], r['id']) for r in map(json.loads, good) if r['last']}; good = [q for q in good if (lambda r: (r['set'], r['id']) in done)(json.loads(q))]; open(path, 'w').write(''.join(q+'\n' for q in good))
    jobs = [(s, k) for s, v in P.list.items() for k in range(len(v)) if first(s, k) == (stage == '1') and (s, v[k][0]) not in done]; m = Giant(); t0 = time.time(); torch.set_num_threads(4)
    with ThreadPoolExecutor(4) as ex, open(path, 'a') as f:
        for a in range(0, len(jobs), 12):
            for s, i, place, rgb, d, K, part, cut in ex.map(P.read, jobs[a:a+12]):
                rows = []
                for frame, p, g, k, inn in [('W', rgb, d, K, part)]+([('L', *cut, None)] if cut is not None else []):
                    cams = dict(U=None, K=k) | (dict(X=X.longer(k)) if frame == 'W' and cut is not None else {})
                    rows += [dict(set=s, id=i, place=place, model=NAME, frame=frame, cam=c, fed=list(p.shape[:2]), tokens=None, fov=o['fov_x'], fov_true=models.fov_from_K(k, p.shape[1]), last=False, **X.score(o['depth'], g, inn)) for c, o in m(p, cams, f'{s} {i} {frame}').items()]
                rows[-1]['last'] = True; f.write(''.join(json.dumps(r)+'\n' for r in rows)); f.flush()
            if a % 120 == 0: print(f'stage {stage}: {min(a+12, len(jobs))} of {len(jobs)} photos, {time.time()-t0:.0f} s', flush=True)
    print('DONE', NAME, stage, len(jobs), 'photos', round(time.time()-t0), 's', f'memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
