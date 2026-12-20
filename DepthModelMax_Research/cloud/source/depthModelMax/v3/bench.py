"""Bounded GPU preflight and throughput benchmark (Lambda only; launched by train_v3.sh, one process per GPU).

    python -m depthModelMax.v3.bench gpu --archs direct,scale,geometry --out OUT.json [--time-limit S] [--try-compile]
    python -m depthModelMax.v3.bench share --arch direct --micro 4 --grad-ckpt --seconds 60 --out OUT.json
    python -m depthModelMax.v3.bench loader --workers 4,6,8 --micro 8 --out OUT.json

``gpu``, per architecture (synthetic batches with smooth plausible depth; pretrained DINOv2-L from the local
cache, offline):
  1. correctness at stage-3 (every block trainable): finite forward / depth > 0 / finite loss / finite gradients /
     every component receives gradient; camera dependence (camera-aware models) and the unknown-camera path;
     padded inference through ``predict``;
  2. a small configuration search at the real crop (336x448) and global batch 16: micro-batch 4 / 8 / 16 x
     activation checkpointing on / off, full optimizer steps (fused AdamW, bf16 autocast, TF32, SDPA attention,
     EMA copy included in memory); larger micro-batches are skipped after an out-of-memory;
  3. for the fastest configuration that fits (peak reserved <= card - margin): stage-2 timing (backbone frozen),
     channels-last on/off, evaluation latency per validation image, optional regional torch.compile;
  4. GPU temperature / clocks after each configuration.
Results are appended to OUT.json as they come, so a timeout keeps everything measured so far.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from .config import LossConfig, SHARED, preset
from .model import SGTT, component_of, count_parameters

CANDIDATES = ((4, True), (8, True), (4, False), (8, False), (16, True), (16, False))
MARGIN_GIB = 2.5


def is_oom(error: BaseException) -> bool:
    """CUDA allocator OOM, or a cuBLAS / cuDNN workspace allocation failure (also memory exhaustion)."""
    if isinstance(error, torch.OutOfMemoryError):
        return True
    msg = str(error)
    return 'out of memory' in msg or 'ALLOC_FAILED' in msg or 'CUDNN_STATUS_ALLOC' in msg


def write(path: Path, obj) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def gpu_now() -> dict:
    from .train import gpu_sample
    return gpu_sample(os.environ.get('MAX_GPU_UUIDS', '').split(',')[0] or None)


def synthetic_batch(B: int, H: int, W: int, device, seed: int = 0) -> dict:
    """Random texture + a smooth depth field of a tilted floor/wall room (0.5-12 m). Plausible magnitudes only."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    rgb = (torch.rand(B, 3, H, W, generator=g) * 255).to(torch.uint8)
    yy = torch.linspace(0, 1, H).view(1, 1, H, 1)
    xx = torch.linspace(0, 1, W).view(1, 1, 1, W)
    base = 1.0 + 6.0 * torch.rand(B, 1, 1, 1, generator=g)
    depth = (base * (1.6 - yy) * (1 + 0.3 * xx)).clamp(0.5, 12.0).expand(B, 1, H, W).contiguous()
    f = 0.9 * W
    cam = torch.tensor([[f, f, (W - 1) / 2, (H - 1) / 2]] * B)
    return {'rgb': rgb.to(device), 'depth': depth.to(device), 'mask': torch.ones(B, 1, H, W, dtype=torch.bool, device=device),
            'camera': cam.to(device), 'camera_ok': torch.ones(B, dtype=torch.bool, device=device)}


def build(arch: str, device, grad_ckpt: bool, pretrained: bool = True):
    cfg = preset(arch, grad_checkpointing=grad_ckpt, pretrained=pretrained)
    model = SGTT(cfg).to(device)
    return cfg, model


def make_opt(model, device):
    from .train import param_groups
    groups = param_groups(model, SHARED)
    try:
        return torch.optim.AdamW(groups, fused=device.type == 'cuda')
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups)


def checks(arch: str, device) -> dict:
    """Correctness of the full-size model at stage 3 on this GPU."""
    from .train import micro_step
    cfg, model = build(arch, device, True)
    lcfg = LossConfig()
    res: dict = {'arch': arch}
    model.pyramid.set_trainable_blocks(-1)
    amp = torch.cuda.is_bf16_supported()
    batch = synthetic_batch(2, *SHARED['crop'], device)
    terms = micro_step(model, cfg, lcfg, batch, device, amp, 1.0)
    res['losses'] = {k: float(v) for k, v in terms.items()}
    res['finite_loss'] = all(math.isfinite(float(v)) for v in terms.values())
    # Several output layers start at exactly zero (identity refiner, constant initial depth), so at step 0 no
    # gradient reaches the shared trunk. One small update makes them non-zero; then every branch must get gradient.
    opt = make_opt(model, device)
    for g in opt.param_groups:
        g['lr'] = 1e-4
    opt.step()
    opt.zero_grad(set_to_none=True)
    terms2 = micro_step(model, cfg, lcfg, batch, device, amp, 1.0)
    res['finite_loss'] = res['finite_loss'] and all(math.isfinite(float(v)) for v in terms2.values())
    del opt
    comp_grad: dict[str, float] = {}
    bad = []
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            bad.append(n)
        c = component_of(n)
        comp_grad[c] = max(comp_grad.get(c, 0.0), float(p.grad.abs().max()))
    res['nonfinite_grads'] = bad[:10]
    res['component_max_grad'] = comp_grad
    expected = {'backbone', 'pyramid', 'depth_head', 'refiner'} | ({'scale'} if cfg.scale_branch else set()) | (
        {'surface'} if cfg.surface_branch else set())
    res['components_without_grad'] = sorted(c for c in expected if comp_grad.get(c, 0.0) <= 0.0)
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16, enabled=amp):
        x = (batch['rgb'].float() / 255 - 0.45) / 0.225
        o1 = model(x, batch['camera'] if cfg.uses_camera else None)
        res['depth_min'] = float(o1['depth'].min())
        res['depth_finite'] = bool(torch.isfinite(o1['depth']).all())
        if cfg.uses_camera:
            K2 = batch['camera'].clone()
            K2[:, :2] *= 1.2
            o2 = model(x, K2)
            res['camera_dependence'] = float((o2['log_depth'] - o1['log_depth']).abs().mean())
            o3 = model(x, None)
            res['unknown_camera_finite'] = bool(torch.isfinite(o3['depth']).all())
        if cfg.surface_branch:
            res['plane_valid_frac'] = float(o1['plane_valid'].float().mean())
            res['gate_mean'] = float(o1['gate'].mean())
        rgb = torch.rand(1, 3, 384, 512, device=device)
        d = model.predict(rgb, (400.0, 400.0, 255.5, 191.5) if cfg.uses_camera else None)
        res['predict_ok'] = bool(torch.isfinite(d).all() and (d > 0).all() and tuple(d.shape[-2:]) == (384, 512))
    res['parameters'] = count_parameters(model)
    res['ok'] = (res['finite_loss'] and not bad and not res['components_without_grad'] and res['depth_finite']
                 and res['depth_min'] > 0 and res['predict_ok']
                 and (not cfg.uses_camera or (res['camera_dependence'] > 1e-4 and res['unknown_camera_finite'])))
    del model
    torch.cuda.empty_cache()
    return res


def time_config(arch: str, device, micro: int, ckpt: bool, stage: int, steps: int = 5, channels_last: bool = False,
                compile_blocks: bool = False) -> dict:
    """Median seconds per full optimizer step (global batch 16) and peak memory, EMA copy included."""
    from .train import ema_update, micro_step
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cfg, model = build(arch, device, ckpt, pretrained=False)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    model.pyramid.set_trainable_blocks(-1 if stage == 3 else 0)
    opt = make_opt(model, device)
    for g in opt.param_groups:
        g['lr'] = 0.0
    if compile_blocks:
        for blk in model.pyramid.vit.blocks:
            blk.compile()
    lcfg = LossConfig()
    accum = SHARED['global_batch'] // micro
    batches = [synthetic_batch(micro, *SHARED['crop'], device, seed=i) for i in range(2)]
    amp = torch.cuda.is_bf16_supported()
    times = []
    t_first = None
    try:
        for i in range(steps + 2):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for a in range(accum):
                micro_step(model, cfg, lcfg, batches[a % 2], device, amp, 1.0 / accum, 0.0, channels_last)
            params = [p for p in model.parameters() if p.grad is not None]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            ema_update(ema, model, 0.999)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if i == 0:
                t_first = dt
            if i >= 2:
                times.append(dt)
        times.sort()
        step_s = times[len(times) // 2]
        res = {'micro': micro, 'accum': accum, 'grad_ckpt': ckpt, 'stage': stage, 'channels_last': channels_last,
               'compile': compile_blocks, 'step_s': step_s, 'img_s': SHARED['global_batch'] / step_s,
               'first_step_s': t_first, 'peak_alloc_gib': torch.cuda.max_memory_allocated(device) / 2**30,
               'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30, 'ok': True}
    except (torch.OutOfMemoryError, RuntimeError) as error:
        if not is_oom(error):
            raise
        res = {'micro': micro, 'accum': accum, 'grad_ckpt': ckpt, 'stage': stage, 'ok': False, 'oom': True,
               'error': str(error)[:200]}
    finally:
        del model, ema, opt
        torch.cuda.empty_cache()
    res['gpu'] = gpu_now()
    return res


def eval_latency(arch: str, device, images: int = 6) -> float:
    cfg, model = build(arch, device, False, pretrained=False)
    model.eval()
    rgb = torch.rand(1, 3, 384, 512, device=device)
    K = (443.0, 443.0, 255.5, 191.5) if cfg.uses_camera else None
    amp = torch.cuda.is_bf16_supported()
    ts = []
    with torch.autocast('cuda', torch.bfloat16, enabled=amp):
        for i in range(images + 1):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model.predict(rgb, K)
            torch.cuda.synchronize(device)
            if i:
                ts.append(time.perf_counter() - t0)
    del model
    torch.cuda.empty_cache()
    return sorted(ts)[len(ts) // 2]


def bench_arch(arch: str, device, total: float, r: dict, flush, t_start: float, time_limit: float) -> None:
    """Checks, configuration search, channels-last, stage-2 timing and evaluation latency of one architecture."""
    r['checks'] = checks(arch, device)
    flush()
    if not r['checks'].get('ok'):
        return
    oom_at: dict[bool, int] = {}
    for micro, ckpt in CANDIDATES:
        if time.time() - t_start > time_limit:
            r['note'] = 'time limit reached during the configuration search'
            break
        if micro >= oom_at.get(ckpt, 10**9) or (not ckpt and micro >= oom_at.get(True, 10**9)):
            continue
        c = time_config(arch, device, micro, ckpt, 3)
        r['configs'].append(c)
        flush()
        if not c['ok'] or c['peak_reserved_gib'] > total - MARGIN_GIB:
            oom_at[ckpt] = min(oom_at.get(ckpt, 10**9), micro)
    fits = [c for c in r['configs'] if c['ok'] and c['peak_reserved_gib'] <= total - MARGIN_GIB]
    if not fits:
        r['error'] = 'no configuration fits the GPU with the safety margin'
        return
    sel = dict(min(fits, key=lambda c: c['step_s']))
    lowmem = min(fits, key=lambda c: c['peak_reserved_gib'])
    r['lowmem'] = {k: lowmem[k] for k in ('micro', 'grad_ckpt', 'step_s', 'peak_reserved_gib')}
    try:
        cl = time_config(arch, device, sel['micro'], sel['grad_ckpt'], 3, channels_last=True)
        r['channels_last'] = cl
        if cl['ok'] and cl['step_s'] < 0.97 * sel['step_s'] and cl['peak_reserved_gib'] <= total - MARGIN_GIB:
            sel = {**sel, 'channels_last': True, 'step_s': cl['step_s'], 'img_s': cl['img_s'],
                   'peak_reserved_gib': cl['peak_reserved_gib']}
    except Exception as error:  # noqa: BLE001
        r['channels_last'] = {'ok': False, 'error': str(error)}
    s2 = time_config(arch, device, sel['micro'], sel['grad_ckpt'], 2, channels_last=sel.get('channels_last', False))
    r['stage2'] = s2
    r['eval_s_per_image'] = eval_latency(arch, device)
    r['selected'] = {**sel, 't2': s2['step_s'] if s2.get('ok') else sel['step_s'] * 0.6, 't3': sel['step_s']}


def gpu_mode(a) -> int:
    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    prop = torch.cuda.get_device_properties(device)
    total = prop.total_memory / 2**30
    t_start = time.time()
    out = {'gpu': {'name': prop.name, 'total_gib': total, 'uuid': str(getattr(prop, 'uuid', '')),
                   'physical': os.environ.get('MAX_GPU_IDS'), 'bf16': torch.cuda.is_bf16_supported(),
                   'sdpa_flash': torch.backends.cuda.flash_sdp_enabled(),
                   'sdpa_mem_efficient': torch.backends.cuda.mem_efficient_sdp_enabled()},
           'torch': torch.__version__, 'archs': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    path = Path(a.out)
    write(path, out)
    archs = a.archs.split(',')
    for arch in archs:
        r: dict = {'checks': None, 'configs': []}
        out['archs'][arch] = r
        if time.time() - t_start > a.time_limit:
            r['error'] = 'time limit reached before this architecture'
            break
        try:
            bench_arch(arch, device, total, r, lambda: write(path, out), t_start, a.time_limit)
        except Exception as error:  # noqa: BLE001  one architecture's failure must not hide the others
            r['error'] = f'{type(error).__name__}: {error}'
            torch.cuda.empty_cache()
        write(path, out)
    # optional: ONE regional-compile probe per GPU, last, and only if its full timeout still fits the time limit
    first = out['archs'].get(archs[0], {})
    if a.try_compile and first.get('selected') and time.time() - t_start + a.compile_timeout < a.time_limit + 120:
        sel = first['selected']
        cp = compile_probe(archs[0], sel, a.compile_timeout)
        first['compile'] = cp
        if cp.get('ok') and cp['step_s'] < 0.92 * sel['step_s'] and cp.get('compile_s', 1e9) < 300:
            first['selected'] = {**sel, 'compile': True, 'step_s': cp['step_s'], 'img_s': cp['img_s'], 't3': cp['step_s']}
    elif a.try_compile:
        first['compile'] = {'ok': False, 'error': 'skipped: not enough benchmark time left'}
    out['seconds'] = round(time.time() - t_start, 1)
    out['gpu_after'] = gpu_now()
    write(path, out)
    return 0


def compile_probe(arch: str, sel: dict, timeout: float) -> dict:
    """Regional compile measured in a child process (a hung compile cannot block the benchmark)."""
    cmd = [sys.executable, '-m', 'depthModelMax.v3.bench', '_compile', '--arch', arch, '--micro', str(sel['micro'])]
    if sel['grad_ckpt']:
        cmd.append('--grad-ckpt')
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=os.environ.copy())
    except subprocess.TimeoutExpired:
        return {'ok': False, 'error': f'compile probe exceeded {timeout:.0f} s'}
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith('{'):
            res = json.loads(line)
            res['wall_s'] = time.time() - t0
            return res
    return {'ok': False, 'error': (r.stderr or r.stdout)[-400:]}


def compile_mode(a) -> int:
    device = torch.device('cuda:0')
    t0 = time.time()
    try:
        res = time_config(a.arch, device, a.micro, a.grad_ckpt, 3, steps=5, compile_blocks=True)
        res['compile_s'] = (res.get('first_step_s') or 0) - res.get('step_s', 0)
    except Exception as error:  # noqa: BLE001
        res = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
    res['total_s'] = time.time() - t0
    print(json.dumps(res, default=str), flush=True)
    return 0


def share_mode(a) -> int:
    """One of two concurrent copies on the same GPU: steady img/s over ``seconds`` (after warmup)."""
    from .train import micro_step
    device = torch.device('cuda:0')
    cfg, model = build(a.arch, device, a.grad_ckpt, pretrained=False)
    model.pyramid.set_trainable_blocks(-1)
    opt = make_opt(model, device)
    for g in opt.param_groups:
        g['lr'] = 0.0
    lcfg = LossConfig()
    accum = SHARED['global_batch'] // a.micro
    batch = synthetic_batch(a.micro, *SHARED['crop'], device)
    amp = torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats(device)
    images, t0, warm = 0, None, 2
    while True:
        for _ in range(accum):
            micro_step(model, cfg, lcfg, batch, device, amp, 1.0 / accum)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        if warm:
            warm -= 1
            if not warm:
                t0 = time.perf_counter()
            continue
        images += SHARED['global_batch']
        if time.perf_counter() - t0 >= a.seconds:
            break
    dt = time.perf_counter() - t0
    res = {'img_s': images / dt, 'seconds': dt, 'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30,
           'gpu': gpu_now()}
    write(Path(a.out), res)
    return 0


def loader_mode(a) -> int:
    """DataLoader throughput (CPU only) on the real training caches for several worker counts."""
    from torch.utils.data import DataLoader
    from .data import TrainDataset, WeightedDistributedSampler, build as build_data
    from .data import _worker_init
    train, _, _, info = build_data(Path(a.data_root), SHARED['datasets'], SHARED['seed'], 4, SHARED['nyu_guard'], 0)
    ds = TrainDataset(train, SHARED['crop'], augment=True, scale_aug=SHARED['scale_aug'],
                      scale_aug_prob=SHARED['scale_aug_prob'], zoom_mode='camera')
    w = info['weights']
    res = {'workers': {}, 'micro': a.micro, 'cpus': os.cpu_count()}
    for nw in [int(x) for x in a.workers.split(',')]:
        sampler = WeightedDistributedSampler(ds, [w[s.name] for s in train], 4000, 0, 1, 1, domain_balance=True)
        dl = DataLoader(ds, batch_size=a.micro, sampler=sampler, num_workers=nw, pin_memory=False, drop_last=True,
                        prefetch_factor=4 if nw else None, worker_init_fn=_worker_init if nw else None,
                        persistent_workers=False)
        it = iter(dl)
        for _ in range(4):
            next(it)
        t0 = time.perf_counter()
        n = 0
        for _ in range(a.batches):
            next(it)
            n += a.micro
        res['workers'][str(nw)] = n / (time.perf_counter() - t0)
        del it, dl
    write(Path(a.out), res)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    g = sub.add_parser('gpu')
    g.add_argument('--archs', default='direct,scale,geometry')
    g.add_argument('--out', required=True)
    g.add_argument('--time-limit', type=float, default=1500.0)
    g.add_argument('--try-compile', action='store_true')
    g.add_argument('--compile-timeout', type=float, default=420.0)
    c = sub.add_parser('_compile')
    c.add_argument('--arch', required=True)
    c.add_argument('--micro', type=int, required=True)
    c.add_argument('--grad-ckpt', action='store_true')
    s = sub.add_parser('share')
    s.add_argument('--arch', default='direct')
    s.add_argument('--micro', type=int, default=4)
    s.add_argument('--grad-ckpt', action='store_true')
    s.add_argument('--seconds', type=float, default=60.0)
    s.add_argument('--out', required=True)
    lo = sub.add_parser('loader')
    lo.add_argument('--data-root', default=os.environ.get('MAX_DATA', str(Path.home() / 'vo_max' / 'data')))
    lo.add_argument('--workers', default='4,6,8')
    lo.add_argument('--micro', type=int, default=8)
    lo.add_argument('--batches', type=int, default=30)
    lo.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.mode != 'loader' and not torch.cuda.is_available():
        print('bench: CUDA is not available', file=sys.stderr)
        return 2
    return {'gpu': gpu_mode, '_compile': compile_mode, 'share': share_mode, 'loader': loader_mode}[a.mode](a)


if __name__ == '__main__':
    raise SystemExit(main())
