"""Profile student training steps by component (Y2, X38 speed; results in TRAIN_SPEED.md). CUDA-synchronised timers.

usage: python profile_step.py --config configs/p2a_selfdistill_vitb.json --workspace W --out J [--set k=json ...] [--option NAME ...]
                              [--B 4] [--area 300000] [--tokens 2400] [--random-views] [--steps 6] [--parts N] [--trace] [--compare N]
Two measurements on the trainer's own model, data, loss and optimizer (Trainer from train_student.py), every view at one fixed size
(area px, tokens; the photo aspect within x/÷1.33 as in training):
  step     Trainer.train_step() as in a run (one micro-step of B views), wall time with a synchronise at both ends
  parts    the same work split up, with torch.cuda.synchronize() around every part: data wait, host-to-device, encoder / neck / heads
           forward, each loss term's forward and its own backward to the network outputs (autograd.grad on detached outputs: the cost of
           that term alone), the network backward from the outputs' gradients, gradient clipping, optimizer, EMA. The parts add up to more
           than the step (each part waits for the GPU and the terms' backward passes are separate) but rank the costs.
--trace: torch.profiler over one step; the top CUDA kernels and the count of host-device synchronisations go into the output.
--random-views: the config's own view distribution (paired across options: the views depend on the seed, not on the option, except
the token range); views/s = views / total time. Out of memory: recorded with exit code 4. bench_options.sh runs the OPTIONS matrix.
"""
import argparse
import contextlib
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastloss as FL  # noqa: E402
import train_student as T  # noqa: E402


class Clock:
    def __init__(self, dev):
        self.cuda = dev.type == 'cuda'
        self.acc = defaultdict(list)
        self.cur = defaultdict(float)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    @contextlib.contextmanager
    def __call__(self, name):
        self.sync()
        t = time.perf_counter()
        yield
        self.sync()
        self.cur[name] += time.perf_counter() - t

    def close_step(self):
        for k, v in self.cur.items():
            self.acc[k].append(v)
        self.cur = defaultdict(float)

    def table(self):
        return {k: st.median(v) for k, v in self.acc.items()}


def hook_modules(model, clock):
    """forward times of encoder, neck, each head (pre/post hooks with a synchronise)."""
    hs, t0 = [], {}
    for name in ('encoder', 'neck', 'points_head', 'normal_head', 'mask_head', 'scale_head'):
        m = getattr(model, name, None)
        if m is None:
            continue

        def pre(_m, _a, name=name):
            clock.sync(); t0[name] = time.perf_counter()

        def post(_m, _a, _o, name=name):
            clock.sync(); clock.cur[f'fwd/{name}'] += time.perf_counter() - t0[name]
        hs += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
    return hs


def timed_terms(clock, leaves):
    """Patch the loss functions moge_loss/objective call so that each one's forward and its own backward to `leaves` are timed."""
    import moge.train.losses as L
    import moge.utils.geometry_torch as G
    saved = []

    def wrap(mod, name, label, grad=True):
        fn = getattr(mod, name)
        saved.append((mod, name, fn))

        def w(*a, **k):
            with clock(f'loss_fwd/{label}'):
                r = fn(*a, **k)
            v = r[0] if isinstance(r, tuple) else r
            if grad and torch.is_tensor(v) and v.requires_grad:
                ins = [x for x in leaves if x.requires_grad]
                with clock(f'loss_bwd/{label}'):
                    torch.autograd.grad(v.float().sum(), ins, retain_graph=True, allow_unused=True)
            return r
        setattr(mod, name, w)

    wrap(L, 'affine_invariant_global_loss', 'global')
    orig_local = L.affine_invariant_local_loss
    saved.append((L, 'affine_invariant_local_loss', orig_local))

    def local(*a, level=None, **k):
        lab = f'patch_{level}'
        with clock(f'loss_fwd/{lab}'):
            r = orig_local(*a, level=level, **k)
        if r[0].requires_grad:
            with clock(f'loss_bwd/{lab}'):
                torch.autograd.grad(r[0].sum(), [x for x in leaves if x.requires_grad], retain_graph=True, allow_unused=True)
        return r
    L.affine_invariant_local_loss = local
    wrap(L, 'compute_anchor_sampling_weight', 'local:anchor_weights', grad=False)
    wrap(L, 'edge_loss', 'edge')
    wrap(L, 'normal_map_loss', 'normal_map')
    wrap(L, 'metric_scale_loss', 'metric_scale')
    wrap(T, 'mask_bce_margin_loss', 'mask')
    wrap(T, 'predicted_log_tan_half_fov', 'focal')
    wrap(G, 'recover_focal_shift', 'focal:moge_scipy_solve', grad=False)
    import moge.utils.alignment as A
    for n in ('align_points_scale_z_shift', 'align_points_scale_xyz_shift'):
        wrap(A, n, f'align:{n}', grad=False)
        wrap(FL, n, f'align_fast:{n}', grad=False)               # loss.solver 'fast' (fastloss.solvers binds these at entry)
        if hasattr(L, n):
            setattr(L, n, getattr(A, n))
    wrap(FL, 'compute_anchor_sampling_weight', 'local:anchor_weights_fast', grad=False)

    def restore():
        for mod, name, fn in reversed(saved):
            setattr(mod, name, fn)
        import moge.utils.alignment as A2
        for n in ('align_points_scale_z_shift', 'align_points_scale_xyz_shift'):
            if hasattr(L, n):
                setattr(L, n, getattr(A2, n))
    return restore


def parts_step(tr, clock):
    """One micro-step split into timed parts (see the module doc)."""
    tr.net.train()
    tr._seed_all(tr.step + 1)
    with clock('data_wait'):
        batch = next(tr.it)
    with clock('h2d'):
        image = batch['image'].to(tr.device, non_blocking=True)
        batch = tr._to(batch, tr.loss_device)
    if tr.teacher is not None:                                  # target.online_teacher (P2(a))
        with clock('teacher_fwd+targets'), torch.no_grad():
            tr.teacher.train()
            t = {k: v.float() for k, v in tr.teacher(image, num_tokens=batch['tokens']).items()}
            batch, _, _ = T.online_targets(t, batch)
            del t
    hs = hook_modules(tr.base, clock)
    try:
        with clock('fwd/total'):
            out = tr.net(image, num_tokens=batch['tokens'])
            out = {k: v.float() for k, v in out.items()}
    finally:
        for h in hs:
            h.remove()
    leaves = {k: v.detach().requires_grad_(v.requires_grad) for k, v in out.items()}
    restore = timed_terms(clock, list(leaves.values()))
    try:
        loss, _ = T.objective(leaves, batch, tr.cfg['loss'], tr.loss_device)
    finally:
        restore()
    with clock('loss_total_fwd_uninstrumented'):
        loss, _ = T.objective(leaves, batch, tr.cfg['loss'], tr.loss_device)
    with clock('loss_total_bwd_to_outputs'):
        loss.backward()
    with clock('bwd/network'):
        ks = [k for k in out if out[k].requires_grad and leaves[k].grad is not None]
        torch.autograd.backward([out[k] for k in ks], [leaves[k].grad for k in ks])
    with clock('clip'):
        gn = torch.nn.utils.clip_grad_norm_(tr.trainable, float(tr.cfg['optim']['clip']))
        ok = bool(torch.isfinite(gn))
    with clock('optimizer'):
        if ok:
            if tr.decay is not None:
                tr.decay.step(tr.opt.param_groups)
            tr.opt.step()
        tr.opt.zero_grad(set_to_none=True)
        tr.sched.step()
    with clock('ema'):
        if tr.ema is not None:
            tr.ema.update(tr.base)
    tr.step += 1
    tr.samples += tr.E
    clock.close_step()


@torch.no_grad()
def compare(tr, n: int) -> dict:
    """Loss values on n real micro-batches: MoGe's exact solvers vs loss.solver 'fast' (same outputs, same per-sample seeds), and
    neck/heads in fp32 vs bf16 (same weights, exact solvers). Relative differences |a - b| / |a| per logged term."""
    lc = tr.cfg['loss']
    rel = {'fast_vs_exact': {}, 'bf16heads_vs_fp32': {}}
    for _ in range(n):
        batch = next(tr.it)
        image = batch['image'].to(tr.device)
        batch = tr._to(batch, tr.loss_device)
        if tr.bf16:
            T.set_mixed_precision(tr.base, 'fp32')
        out = tr.net(image, num_tokens=batch['tokens'])
        ex = T.objective(out, batch, {**lc, 'solver': 'exact'}, tr.loss_device)
        fa = T.objective(out, batch, {**lc, 'solver': 'fast'}, tr.loss_device)
        if tr.bf16:
            T.set_mixed_precision(tr.base, 'bf16')
            out16 = tr.net(image, num_tokens=batch['tokens'])
            T.set_mixed_precision(tr.base, tr.cfg.get('heads_precision', 'fp32'))
            hb = T.objective({k: v.float() for k, v in out16.items()}, batch, {**lc, 'solver': 'exact'}, tr.loss_device)
        for tag, other in (('fast_vs_exact', fa), ('bf16heads_vs_fp32', hb if tr.bf16 else None)):
            if other is None:
                continue
            vals = {'total': (float(ex[0]), float(other[0]))} | {k: (ex[1][k], other[1][k]) for k in ex[1] if k.startswith('loss/')}
            for k, (x, y) in vals.items():
                rel[tag].setdefault(k, []).append(abs(x - y) / max(abs(x), 1e-12))
    return {tag: {k: {'max': max(v), 'median': st.median(v)} for k, v in d.items()} for tag, d in rel.items()}


def trace_step(tr, out_dir: Path):
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if tr.device.type == 'cuda' else [])
    with profile(activities=acts, record_shapes=False) as prof:
        tr.train_step()
        if tr.device.type == 'cuda':
            torch.cuda.synchronize()
    ev = prof.key_averages()
    key = 'self_device_time_total' if hasattr(ev[0], 'self_device_time_total') else 'self_cuda_time_total'
    top = sorted(ev, key=lambda e: -getattr(e, key, 0))[:25]
    syncs = {e.key: e.count for e in ev if e.key in ('cudaStreamSynchronize', 'cudaDeviceSynchronize', 'cudaEventSynchronize', 'cudaMemcpyAsync', 'aten::item', 'aten::_local_scalar_dense', 'aten::nonzero')}
    (out_dir / 'trace_table.txt').write_text(ev.table(sort_by=key.replace('_total', '_total'), row_limit=40))
    return {'top_cuda_ms': [(e.key[:80], round(getattr(e, key, 0) / 1e3, 2), e.count) for e in top], 'sync_like_calls': syncs,
            'cuda_total_ms': round(sum(getattr(e, key, 0) for e in ev) / 1e3, 1), 'cpu_total_ms': round(sum(e.self_cpu_time_total for e in ev) / 1e3, 1)}


# Throughput options for the P2/P3 recipe (lead R3 (3)); bench_options.sh measures each (views/s, memory, projected GPU-h)
OPTIONS = {
    'base': [],                                                  # the recipe as configured: tokens 1200-3600, MoGe's checkpointing
    'tok2500': ['augment.tokens=[1200,2500]'],                   # (a) token range capped at 2500
    'freeze4': ['optim.freeze_blocks=4'],                        # (b) bottom 4 DINOv2 blocks frozen, no backward through them
    'freeze6': ['optim.freeze_blocks=6'],
    'nockpt': ['grad_checkpointing=false'],                      # (c) no activation checkpointing
    'ckpt_encoder': ['grad_checkpointing=encoder'],              # (c') checkpoint the encoder only (neck and heads stored)
    'combo4': ['augment.tokens=[1200,2500]', 'optim.freeze_blocks=4', 'grad_checkpointing=false'],
    'combo6': ['augment.tokens=[1200,2500]', 'optim.freeze_blocks=6', 'grad_checkpointing=false'],
    'online': ['target.online_teacher=true'],                    # P2(a): + the frozen teacher's forward
}
VIEWS = {'P2': 2000 * 32, 'P3': 4000 * 32}                       # views per run (steps x effective batch)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--workspace', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--option', action='append', default=[], choices=sorted(OPTIONS), help='preset --set lists (OPTIONS), combinable')
    ap.add_argument('--B', type=int, default=4)
    ap.add_argument('--area', type=int, default=300000)
    ap.add_argument('--tokens', type=int, default=2400)
    ap.add_argument('--random-views', action='store_true', help="the config's own view distribution (area, tokens, aspect) instead of one size")
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--parts', type=int, help='decomposed steps (default --steps; 0 = none)')
    ap.add_argument('--device')
    ap.add_argument('--trace', action='store_true')
    ap.add_argument('--compare', type=int, default=0, help='also compare loss values (exact vs fast solver; fp32 vs bf16 heads) on N micro-batches')
    a = ap.parse_args(argv[1:])
    T.os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    opt_sets = [x for o in a.option for x in OPTIONS[o]]
    sets = a.set + opt_sets + [f'batch_per_gpu={a.B}', f'effective_batch={a.B}', 'probe.n=0', 'checkpoint_every=0', 'steps=100000']
    if not a.random_views:
        sets += [f'augment.image_area=[{a.area},{a.area}]', f'augment.tokens=[{a.tokens},{a.tokens}]']
    ws = Path(a.workspace)
    if a.config == 'dry':                                       # the synthetic --dry setup of train_student.py (tests)
        T.add_third_party()
        cfg = T.dry_config(ws, sets)
    else:
        cfg = T.load_config(a.config, sets)
    tr = T.Trainer(cfg, ws, a.device)
    cuda = tr.device.type == 'cuda'
    clock = Clock(tr.device)
    res = {'device': torch.cuda.get_device_name(tr.device) if cuda else str(tr.device), 'host': T.socket.gethostname(), 'B': a.B,
           'area': None if a.random_views else a.area, 'tokens': None if a.random_views else a.tokens, 'random_views': a.random_views,
           'image_area_range': cfg['augment']['image_area'], 'tokens_range': cfg['augment']['tokens'], 'torch': torch.__version__,
           'code': T.code_digest(), 'options': a.option, 'sets': a.set + opt_sets, 'bf16': tr.bf16, 'grad_checkpointing': cfg.get('grad_checkpointing'),
           'freeze_blocks': cfg['optim'].get('freeze_blocks'), 'decay_to': cfg['optim'].get('decay_to'), 'online_teacher': cfg['target'].get('online_teacher'),
           'heads_precision': cfg.get('heads_precision'), 'solver': cfg['loss'].get('solver'), 'n_frozen': len(tr.frozen),
           'trainable_params': sum(p.numel() for g in tr.groups for p in g['params'])}
    steps, logs_all = [], []
    try:
        for _ in range(2):                                      # warm-up (allocator, kernels)
            tr.train_step()
        if cuda:
            torch.cuda.reset_peak_memory_stats(tr.device)
        r0 = torch.cuda.memory_stats(tr.device).get('num_alloc_retries', 0) if cuda else 0
        for _ in range(a.steps):
            clock.sync(); t = time.perf_counter()
            logs, _ = tr.train_step()
            clock.sync(); steps.append(time.perf_counter() - t)
            logs_all.append(logs)
    except torch.OutOfMemoryError as e:                         # recorded, exit 4: the caller tries a smaller batch
        res.update(oom=True, error=str(e)[:300], step_s_all=[round(x, 3) for x in steps])
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({'oom': True, 'B': a.B, 'options': a.option}))
        return 4
    res['oom'] = False
    res['step_s'] = st.median(steps)
    res['views_per_s'] = a.B / res['step_s'] if not a.random_views else a.B * len(steps) / sum(steps)
    res['step_s_all'] = [round(x, 3) for x in steps]
    res['mem_gb'] = max(l.get('mem_gb', 0.0) for l in logs_all)
    res['mem_gb_device_total'] = torch.cuda.get_device_properties(tr.device).total_memory / 2 ** 30 if cuda else None
    res['alloc_retries'] = (torch.cuda.memory_stats(tr.device).get('num_alloc_retries', 0) - r0) if cuda else 0
    res['data_s'] = sum(l.get('data_s', 0.0) for l in logs_all)
    res['hw_mean'] = st.mean(l.get('hw', 0.0) for l in logs_all)
    res['tokens_mean'] = st.mean(l.get('tokens', 0.0) for l in logs_all)
    res['hw'] = logs_all[-1].get('hw')
    res['projected_gpu_h'] = {k: round(v / res['views_per_s'] / 3600, 2) for k, v in VIEWS.items()}
    for _ in range(a.steps if a.parts is None else a.parts):
        parts_step(tr, clock)
    res['parts_s'] = {k: round(v, 4) for k, v in sorted(clock.table().items(), key=lambda kv: -kv[1])}
    if a.trace:
        res['trace'] = trace_step(tr, Path(a.out).parent)
    if a.compare:
        res['compare'] = compare(tr, a.compare)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('device', 'B', 'options', 'step_s', 'views_per_s', 'mem_gb', 'alloc_retries', 'data_s', 'hw_mean', 'tokens_mean', 'projected_gpu_h')}))
    if res['parts_s']:
        print(json.dumps(res['parts_s'], indent=0))
    if 'trace' in res:
        print(json.dumps(res['trace']['sync_like_calls']), res['trace']['cuda_total_ms'], res['trace']['cpu_total_ms'])
    if 'compare' in res:
        print(json.dumps(res['compare']))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
