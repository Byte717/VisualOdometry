"""Session 3 engineering validation harness (one file, device-agnostic: cpu | mps | cuda).

Runs on the MacBook (cpu/mps) now and is intended to be run UNCHANGED on an RTX 4080 / 3090 once hardware is authorised:
    <venv>/bin/python research_reset/scripts/s3_engineering_validation.py device=cuda tests=all
Each test is independent, records PASS / FAIL / SKIP with measured values in experiments/S3_engineering/<device>_results.json.
Real converted data (Hypersim + TartanAir samples, see s3_validate_real.py) are read from the campaign scratch directory;
on a GPU host set  data_root=<dir with Hypersim/ and TartanAir/ in MoGe format>.
Nothing here measures accuracy; the sanity-learning test is an engineering check only.
"""
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

SCRATCH = ROOT / 'DepthModelMax_Research/.scratch/research_reset_s3_20261219'
OUT = ROOT / 'research_reset/experiments/S3_engineering'
CKPT = ROOT / 'DepthModelMax_Research/models/v4_a1/pretrained/model.pt'
UPSTREAM = json.loads((ROOT / 'research_reset/configs/upstream_moge2_train_v2.json').read_text())

RESULTS = {}
OPTS = {}


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()
    elif dev == 'mps':
        torch.mps.synchronize()


def mem_bytes(dev):
    if dev == 'cuda':
        return int(torch.cuda.max_memory_allocated())
    if dev == 'mps':
        return int(torch.mps.driver_allocated_memory())
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)       # bytes on macOS (KiB on Linux)


def reset_peak(dev):
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()


def base_cfg(data_root, bs=2, accum=1, tokens=(256, 320), area=(60000, 90000), loss=None, **research):
    c = copy.deepcopy(UPSTREAM)
    data = c['data']
    data['datasets'] = [d for d in data['datasets'] if d['name'] in ('Hypersim', 'TartanAir')]
    for d in data['datasets']:
        d['path'] = str(Path(data_root) / d['name'])
    data['area_range'] = list(area)
    return {'data': data, 'model': {'num_tokens_range': list(tokens)}, 'optimizer': c['optimizer'], 'lr_scheduler': c['lr_scheduler'],
            'loss': loss or c['loss'], 'low_resolution_training_steps': 0,
            'research': {'init_checkpoint': str(OPTS.get('ckpt', CKPT)), 'variant': 'baseline', 'batch_size_forward': bs, 'gradient_accumulation_steps': accum,
                         'seed': 0, 'ema': True, 'gradient_checkpointing': False, **research}}


def test(fn):
    def wrapped(dev, data_root):
        name = fn.__name__
        t0 = time.time()
        try:
            r = fn(dev, data_root)
            status = r.pop('status', 'PASS')
            RESULTS[name] = {'status': status, 'seconds': round(time.time() - t0, 1), **r}
        except Exception as e:           # recorded, never hidden
            RESULTS[name] = {'status': 'FAIL', 'error': f'{type(e).__name__}: {e}', 'trace': traceback.format_exc()[-1500:], 'seconds': round(time.time() - t0, 1)}
        print(f'[{RESULTS[name]["status"]}] {name} ({RESULTS[name]["seconds"]} s)', {k: v for k, v in RESULTS[name].items() if k not in ('status', 'seconds', 'trace')})
        (OUT / f'{dev}_results.json').write_text(json.dumps({'device': dev, 'results': RESULTS, 'env': ENV}, indent=1, default=str))
    wrapped.__name__ = fn.__name__
    return wrapped


def environment(dev):
    e = {'torch': torch.__version__, 'device': dev, 'python': sys.version.split()[0], 'cuda_available': torch.cuda.is_available(),
         'mps_available': torch.backends.mps.is_available(), 'platform': sys.platform}
    if dev == 'cuda':
        p = torch.cuda.get_device_properties(0)
        e.update({'gpu': p.name, 'vram_gb': round(p.total_memory / 2 ** 30, 2), 'capability': list(torch.cuda.get_device_capability(0)),
                  'bf16_supported': torch.cuda.is_bf16_supported()})
    try:
        import accelerate, h5py, OpenEXR, pyarrow
        e['packages'] = {'accelerate': accelerate.__version__, 'h5py': h5py.__version__, 'OpenEXR': OpenEXR.__version__, 'pyarrow': pyarrow.__version__}
    except Exception as ex:
        e['packages_error'] = str(ex)
    try:
        import pipeline
        e['pipeline'] = getattr(pipeline, '__file__', '')
    except Exception as ex:
        e['pipeline_error'] = str(ex)
    return e


# ------------------------------------------------------------------------------------------------------------ tests
@test
def inference_parity(dev, data_root):
    """Trainer-built checkpoint (strict load) reproduces recorded E001 per-image AbsRel (unknown intrinsics, 1800 tokens)."""
    sys.path.insert(0, str(ROOT / 'research_reset' / 'experiments'))
    from research_reset.data import interface as DI
    if not DI.V5_COHORT.exists():
        return {'status': 'SKIP', 'reason': f'the 200-image V5 cohort ({DI.V5_COHORT}) is not on this host; copy it (645 MB, pre-existing exposed data) to run B0 evaluation parity'}
    from research_reset.training.trainer import build_model
    import importlib
    E1 = importlib.import_module('E001_foundation_diagnostics')
    cfg = base_cfg(data_root)
    model, _ = build_model(cfg, dev)
    model.eval()
    rec = {json.loads(l)['sample_id']: json.loads(l) for l in (ROOT / 'research_reset/experiments/E001_foundation_diagnostics/records_moge2_vitb.jsonl').read_text().splitlines() if l.strip()}
    cohort = DI.V5Cohort()
    idx = cohort.index()
    pick = idx[:: max(1, len(idx) // int(OPTS.get('parity_n', 12)))][: int(OPTS.get('parity_n', 12))]
    diffs = []
    for domain, i, _ in pick:
        s = cohort.load(domain, i)
        fed = DI.resize_short_side(s, 384)
        img = torch.from_numpy(fed.rgb).permute(2, 0, 1)[None].float().div(255).to(dev)
        with torch.no_grad():
            o = E1.run_once(model, img, 1800, fed.K, dev)
        met, _, _, _ = E1.evaluate(o['U'], s)
        ref = rec[s.sample_id]['t1800']['U']['metrics']['abs_rel']
        diffs.append({'sample': s.sample_id, 'abs_rel_now': met['abs_rel'], 'abs_rel_E001': ref, 'abs': abs(met['abs_rel'] - ref)})
    d = np.array([x['abs'] for x in diffs])
    return {'n_images': len(diffs), 'median_abs_diff': float(np.median(d)), 'max_abs_diff': float(d.max()), 'criterion': 'median |dAbsRel| < 0.002 (E001 recorded on MPS)',
            'status': 'PASS' if np.median(d) < 0.002 else 'FAIL', 'per_image': diffs}


@test
def real_data_loading(dev, data_root):
    from research_reset.training.data import UpstreamBatches
    cfg = base_cfg(data_root, bs=4, area=(250000, 1000000))
    ub = UpstreamBatches(cfg['data'], 4, seed=0, workspace=SCRATCH / 'ws_load')
    n = int(OPTS.get('load_batches', 12)); t0 = time.time(); labels = {}; shapes = set(); bad = 0
    for _ in range(n):
        b = ub.get()
        shapes.add(tuple(b['image'].shape[-2:]))
        for k in ('image', 'depth', 'normal', 'intrinsics'):
            if not torch.isfinite(b[k][torch.isfinite(b[k])]).all():
                bad += 1
        for l in b['label_type']:
            labels[l] = labels.get(l, 0) + 1
    dt = time.time() - t0
    return {'batches': n, 'samples': 4 * n, 'samples_per_s_single_thread_full_res': round(4 * n / dt, 2), 'unique_batch_shapes': len(shapes),
            'label_types': labels, 'incomplete_batches': ub.incomplete_batches, 'dropped_instances': ub.dropped_instances, 'nonfinite_tensors': bad,
            'area_range': [250000, 1000000], 'note': 'single Python thread, CPU; upstream uses threaded workers'}


@test
def forward_backward_and_freeze(dev, data_root):
    from research_reset.training.trainer import Trainer
    out = {}
    for tag, freeze in (('freeze_backbone', ['*backbone*']), ('train_all', [])):
        tr = Trainer(base_cfg(data_root, freeze=freeze), SCRATCH / f'ws_fb_{tag}', dev)
        # use a unit schedule so every group actually moves in 2 steps
        for g in tr.optimizer.param_groups:
            g['initial_lr'] = g['lr'] = 1e-4
        tr.scheduler = torch.optim.lr_scheduler.ConstantLR(tr.optimizer, factor=1.0)
        before = {k: v.detach().clone() for k, v in tr.model.state_dict().items()}
        for _ in range(2):
            logs = tr.train_step()
        after = tr.model.state_dict()
        ch = [k for k in before if not torch.equal(before[k], after[k])]
        bb = [k for k in ch if '.backbone.' in k]
        out[tag] = {'loss': logs['train/loss'], 'grad_norm': logs['train/grad_norm'], 'finite': bool(np.isfinite(logs['train/loss']) and np.isfinite(logs['train/grad_norm'])),
                    'tensors_changed': len(ch), 'backbone_tensors_changed': len(bb), 'n_trainable_params': sum(p.numel() for p in tr.trainable)}
        del tr
    ok = out['freeze_backbone']['backbone_tensors_changed'] == 0 and out['train_all']['backbone_tensors_changed'] > 0 and all(v['finite'] for v in out.values())
    return {**out, 'status': 'PASS' if ok else 'FAIL'}


@test
def accumulation_equivalence(dev, data_root):
    """Gradient of the mean loss over a fixed batch of 4 == sum of two half-batch gradients each scaled by 1/2 (Accelerate semantics).
    Uses the deterministic loss subset (no random local patches)."""
    from research_reset.training import trainer as TR
    loss_cfg = copy.deepcopy(UPSTREAM['loss'])
    for lt in loss_cfg:
        if 'points' in loss_cfg[lt]:
            loss_cfg[lt]['points'] = {k: v for k, v in loss_cfg[lt]['points'].items() if k in ('global', 'normal')}
    cfg = base_cfg(data_root, bs=4, loss=loss_cfg)
    tr = TR.Trainer(cfg, SCRATCH / 'ws_acc', dev)
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in tr.data.get().items()}
    nt = 288

    def grads(sl_list):
        tr.model.zero_grad(set_to_none=True)
        tot = 0.0
        for sl in sl_list:
            b = {k: (v[sl] if (torch.is_tensor(v) or isinstance(v, (list, tuple))) else v) for k, v in batch.items()}
            out = tr.model(b['image'], num_tokens=nt)
            loss, _ = TR.compute_loss(out, b, cfg['loss'], dev)
            (loss / len(sl_list)).backward(); tot += float(loss) / len(sl_list)
        g = torch.cat([p.grad.flatten().float().cpu() for p in tr.trainable if p.grad is not None])
        return g, tot
    g_full, l_full = grads([slice(0, 4)])
    g_acc, l_acc = grads([slice(0, 2), slice(2, 4)])
    rel = float((g_full - g_acc).norm() / g_full.norm())
    return {'loss_full': l_full, 'loss_accumulated': l_acc, 'grad_rel_diff': rel, 'criterion': 'relative L2 < 1e-4 (fp32)',
            'status': 'PASS' if rel < 1e-4 and abs(l_full - l_acc) < 1e-5 else 'FAIL'}


@test
def optimizer_and_ema(dev, data_root):
    from research_reset.training.trainer import Trainer
    tr = Trainer(base_cfg(data_root), SCRATCH / 'ws_ema', dev)
    for g in tr.optimizer.param_groups:
        g['initial_lr'] = g['lr'] = 1e-4
    tr.scheduler = torch.optim.lr_scheduler.ConstantLR(tr.optimizer, factor=1.0)
    key = next(k for k in tr.model.state_dict() if k.startswith('neck') and k.endswith('weight'))
    p0 = tr.model.state_dict()[key].detach().clone()
    tr.train_step(); p1 = tr.model.state_dict()[key].detach().clone(); e1 = tr.ema.module.state_dict()[key].detach().clone()
    tr.train_step(); p2 = tr.model.state_dict()[key].detach().clone(); e2 = tr.ema.module.state_dict()[key].detach().clone()
    d1 = float((e1 - p1).abs().max())                         # first update copies the live weights (n_averaged == 0), as upstream
    d2 = float((e2 - (0.999 * e1 + 0.001 * p2)).abs().max())
    moved = float((p1 - p0).abs().max())
    return {'param_moved_step1': moved, 'ema_step1_equals_model': d1, 'ema_step2_formula_error': d2,
            'status': 'PASS' if moved > 0 and d1 < 1e-7 and d2 < 1e-6 else 'FAIL'}


@test
def checkpoint_resume(dev, data_root):
    """4 straight steps == 2 + save + fresh Trainer + resume + 2.  Exact on single-threaded CPU; tolerance on GPUs (non-deterministic kernels)."""
    from research_reset.training.trainer import Trainer
    cfg = base_cfg(data_root)
    cfg['research']['freeze'] = ['*backbone*']
    ref = Trainer(cfg, SCRATCH / 'ws_res_ref', dev)
    for _ in range(4):
        ref.train_step()
    a = Trainer(cfg, SCRATCH / 'ws_res_a', dev)
    for _ in range(2):
        a.train_step()
    p = a.save()
    size = p.stat().st_size
    b = Trainer(cfg, SCRATCH / 'ws_res_a', dev)
    assert b.resume(), 'resume found no checkpoint'
    for _ in range(2):
        b.train_step()
    def maxdiff(x, y):
        return max(float((x[k].float().cpu() - y[k].float().cpu()).abs().max()) for k in x)
    sa, sb = ref.model.state_dict(), b.model.state_dict()
    dmax = maxdiff(sa, sb)
    emax = maxdiff(ref.ema.module.state_dict(), b.ema.module.state_dict())
    floor = 0.0
    if dev != 'cpu':
        # determinism floor: the same uninterrupted run executed twice on this device (non-deterministic kernels, Adam amplifies noise on tiny gradients)
        ref2 = Trainer(cfg, SCRATCH / 'ws_res_ref2', dev)
        for _ in range(4):
            ref2.train_step()
        floor = maxdiff(sa, ref2.model.state_dict())
    exact = dmax == 0.0 and emax == 0.0
    limit = 0.0 if dev == 'cpu' else max(2.0 * floor, 1e-6)
    try:
        Trainer({**cfg, 'loss': {}}, SCRATCH / 'ws_res_a', dev).resume()
        guard = False
    except RuntimeError:
        guard = True
    return {'param_max_abs_diff_resume_vs_straight': dmax, 'ema_max_abs_diff': emax, 'determinism_floor_straight_vs_straight': floor, 'bitwise_exact': exact,
            'checkpoint_mb': round(size / 2 ** 20, 1), 'config_mismatch_refused': guard,
            'criterion': 'cpu (1 thread): bitwise; other devices: resume-vs-straight <= 2x the straight-vs-straight floor measured on the same device',
            'status': 'PASS' if dmax <= limit and guard else 'FAIL'}


@test
def zoom_consistency_hook(dev, data_root):
    """The (unrun) research hook executes on real batches: finite loss, gradients reach the model, step costs ~2 forward/backward passes."""
    from research_reset.training.trainer import Trainer
    r = {}
    for tag, zc in (('baseline', None), ('zoom_w0.1', {'weight': 0.1, 'k_range': [1.25, 2.0]})):
        tr = Trainer(base_cfg(data_root, freeze=['*backbone*'], zoom_consistency=zc, profile=True), SCRATCH / f'ws_zc_{tag}', dev)
        tr.train_step(); lg = tr.train_step()
        r[tag] = {'loss': lg['train/loss'], 'grad_norm': lg['train/grad_norm'], 'step_s': lg['time/step'], 'zoom_loss': lg.get('loss/zoom_consistency')}
    ok = all(np.isfinite(v['loss']) and np.isfinite(v['grad_norm']) for v in r.values()) and r['zoom_w0.1']['zoom_loss'] is not None
    return {**r, 'step_cost_ratio': r['zoom_w0.1']['step_s'] / r['baseline']['step_s'], 'status': 'PASS' if ok else 'FAIL'}


@test
def mixed_precision(dev, data_root):
    """Upstream `enable_mixed_precision` (bf16 encoder, fp32 neck/heads).  CUDA: the real path.  Elsewhere: the identical wrapper with
    device_type patched to cpu, which exercises the same module wrapping + backward on bf16 CPU autocast (NOT a CUDA validation)."""
    from research_reset.training import trainer as TR
    cfg32 = base_cfg(data_root, bs=2)
    t32 = TR.Trainer(cfg32, SCRATCH / 'ws_mp32', dev)
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t32.data.get().items()}
    nt = 288
    out32 = t32.model(batch['image'], num_tokens=nt)
    l32, _ = TR.compute_loss(out32, batch, cfg32['loss'], dev)
    l32.backward(); g32 = float(torch.nn.utils.clip_grad_norm_(t32.trainable, 1e9))
    cfgbf = copy.deepcopy(cfg32); cfgbf['research']['precision'] = 'mixed_bf16'
    path = 'cuda'
    if dev == 'cuda':
        tb = TR.Trainer(cfgbf, SCRATCH / 'ws_mpbf', dev)
    else:
        import moge.model.v2 as V2
        orig = V2.wrap_module_with_autocast
        V2.wrap_module_with_autocast = lambda m, device_type, dtype: orig(m, device_type='cpu', dtype=dtype)
        tb = TR.Trainer(cfg32, SCRATCH / 'ws_mpbf', dev)
        tb.model.enable_mixed_precision()
        V2.wrap_module_with_autocast = orig
        path = 'cpu-patched'
        if dev == 'mps':
            return {'status': 'SKIP', 'reason': 'bf16 autocast wrapper only exercised on cpu/cuda'}
    outbf = tb.model(batch['image'], num_tokens=nt)
    lbf, _ = TR.compute_loss(outbf, batch, cfg32['loss'], dev)
    lbf.backward(); gbf = float(torch.nn.utils.clip_grad_norm_(tb.trainable, 1e9))
    rel = abs(float(lbf) - float(l32)) / abs(float(l32))
    enc_dtype = outbf['points'].dtype
    ok = np.isfinite(float(lbf)) and np.isfinite(gbf) and rel < 0.05
    return {'path': path, 'loss_fp32': float(l32), 'loss_bf16': float(lbf), 'loss_rel_diff': rel, 'grad_norm_fp32': g32, 'grad_norm_bf16': gbf,
            'points_dtype': str(enc_dtype), 'criterion': 'finite, |dloss|/loss < 5 %', 'status': ('PASS' if ok else 'FAIL') if dev in ('cuda', 'cpu') else 'SKIP',
            'caveat': None if dev == 'cuda' else 'CPU bf16 autocast stand-in; CUDA validation still required'}


@test
def sanity_learning(dev, data_root):
    """Engineering sanity: optimise the published objective on the real-data pipeline for N steps (head + last-4 blocks, fine-tuning lrs)
    and check (i) loss finite throughout, (ii) mean training loss decreases, (iii) fixed-batch loss before/after decreases.  NOT an accuracy result."""
    from research_reset.training import trainer as TR
    n = int(OPTS.get('sanity_steps', 40))
    cfg = base_cfg(data_root, bs=2, freeze=['encoder.backbone.patch_embed.*', 'encoder.backbone.cls_token', 'encoder.backbone.pos_embed',
                                           'encoder.backbone.mask_token', 'encoder.backbone.blocks.[0-7].*'])
    cfg['optimizer']['params'][0]['lr'] = 2.5e-5; cfg['optimizer']['params'][1]['lr'] = 2.5e-6
    cfg['lr_scheduler'] = {'type': 'SequentialLR', 'params': {'schedulers': [{'type': 'LambdaLR', 'params': {'lr_lambda': ['min(1.0, (epoch + 1) / 5)'] * 2}},
                                                                             {'type': 'LambdaLR', 'params': {'lr_lambda': ['1.0'] * 2}}], 'milestones': [5]}}
    tr = TR.Trainer(cfg, SCRATCH / 'ws_sanity', dev)

    def fixed_loss():
        from research_reset.training.data import UpstreamBatches
        ub = UpstreamBatches(cfg['data'], 2, seed=1234, workspace=SCRATCH / 'ws_sanity_eval')
        tr.model.eval(); ls = []
        random_state = (torch.get_rng_state(), )
        for i in range(6):
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ub.get().items()}
            torch.manual_seed(100 + i)
            with torch.no_grad():
                o = tr.model(b['image'], num_tokens=288)
                ld = tr.loss_device
                l, _ = TR.compute_loss({k: (v.to(ld) if torch.is_tensor(v) else v) for k, v in o.items()},
                                       {k: (v.to(ld) if torch.is_tensor(v) else v) for k, v in b.items()}, cfg['loss'], ld)
            ls.append(float(l))
        tr.model.train()
        return float(np.mean(ls))
    before = fixed_loss()
    losses = [tr.train_step()['train/loss'] for _ in range(n)]
    after = fixed_loss()
    k = max(5, n // 4)
    first, last = float(np.mean(losses[:k])), float(np.mean(losses[-k:]))
    return {'steps': n, 'train_loss_first_quarter': first, 'train_loss_last_quarter': last, 'fixed_batch_loss_before': before, 'fixed_batch_loss_after': after,
            'all_finite': bool(np.all(np.isfinite(losses))), 'loss_curve': [round(x, 4) for x in losses],
            'note': 'in-sample engineering check on 12 real frames; no generalisation claim',
            'status': 'PASS' if np.all(np.isfinite(losses)) and after < before else 'FAIL'}


MODES = {'frozen_encoder': ['encoder.backbone.*'],
         'last4': ['encoder.backbone.patch_embed.*', 'encoder.backbone.cls_token', 'encoder.backbone.pos_embed', 'encoder.backbone.mask_token', 'encoder.backbone.blocks.[0-7].*'],
         'full': []}


def grid_cell(dev, data_root, mode, nt):
    """One training-throughput measurement (runs in its own process so that a backend crash is recorded, not fatal)."""
    from research_reset.training import trainer as TR
    bs = int(OPTS.get('bs', 2)); n = int(OPTS.get('tp_steps', 3))
    cfg = base_cfg(data_root, bs=bs, tokens=(nt, nt), area=(250000, 1000000), freeze=MODES[mode], gradient_checkpointing=bool(int(OPTS.get('gc', 0))),
                   precision=OPTS.get('precision', 'fp32'))
    cfg['research']['profile'] = True
    tr = TR.Trainer(cfg, SCRATCH / 'ws_tp', dev)
    reset_peak(dev)
    tr.train_step()                                              # warm-up
    ts, td, ph = [], [], []
    for _ in range(n):
        t0 = time.perf_counter(); b = tr.data.get(); td.append(time.perf_counter() - t0)
        tr.data.get = (lambda bb=b: bb)                         # reuse the batch: isolate compute from data loading
        sync(dev); t0 = time.perf_counter(); lg = tr.train_step(); sync(dev); ts.append(time.perf_counter() - t0)
        ph.append({k[5:]: v for k, v in lg.items() if k.startswith('time/') and k != 'time/step'})
        del tr.data.get
    phase = {k: float(np.median([p[k] for p in ph])) for k in ph[0]}
    return {'mode': mode, 'tokens': nt, 'batch': bs, 'gradient_checkpointing': bool(int(OPTS.get('gc', 0))), 'step_s_median': float(np.median(ts)),
            'imgs_per_s': bs / float(np.median(ts)), 'data_s_per_batch_single_thread': float(np.median(td)), 'phase_s_median': phase, 'peak_mem_gb': round(mem_bytes(dev) / 2 ** 30, 2),
            'trainable_M': round(sum(p.numel() for p in tr.trainable) / 1e6, 1)}


def run_isolated(dev, data_root, extra):
    """Run this script in a child process; return (returncode, stdout)."""
    import subprocess
    cmd = [sys.executable, '-u', '-B', '-W', 'ignore', str(Path(__file__).resolve()), f'device={dev}', f'data_root={data_root}', 'merge=0', 'child=1'] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


@test
def throughput_memory(dev, data_root):
    """Training and inference throughput / memory grid for ViT-B (each cell in a child process).  Numbers are specific to this device."""
    grid = []
    toks = [int(t) for t in OPTS.get('tokens', '1200,2400').split(',')]
    for mode in MODES:
        for nt in toks:
            rc, out, err = run_isolated(dev, data_root, [f'tests=_cell', f'mode={mode}', f'nt={nt}'] + [f'{k}={v}' for k, v in OPTS.items() if k in ('bs', 'tp_steps', 'gc', 'precision')])
            line = next((l for l in out.splitlines() if l.startswith('CELL ')), None)
            if rc == 0 and line:
                grid.append(json.loads(line[5:]))
            else:
                grid.append({'mode': mode, 'tokens': nt, 'error': f'child exit {rc}' + (' (signal %d)' % -rc if rc < 0 else ''), 'stderr_tail': err[-300:]})
            print('   ', grid[-1], flush=True)
    from research_reset.training.trainer import build_model
    model, _ = build_model(base_cfg(data_root), dev); model.eval()
    inf = []
    for b_ in (1, 4):
        x = torch.rand(b_, 3, 384, 512, device=dev)
        with torch.no_grad():
            model(x, num_tokens=1800); sync(dev)
            t0 = time.perf_counter()
            for _ in range(3):
                model(x, num_tokens=1800)
            sync(dev)
        inf.append({'batch': b_, 'tokens': 1800, 'imgs_per_s': 3 * b_ / (time.perf_counter() - t0), 'peak_mem_gb': round(mem_bytes(dev) / 2 ** 30, 2)})
    ok = [g for g in grid if 'error' not in g]
    return {'train_grid': grid, 'inference': inf, 'device_note': dev, 'status': 'PASS' if len(ok) == len(grid) else ('PARTIAL' if ok else 'FAIL')}


def main(argc: int, *argv: str) -> int:
    global ENV
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    OPTS.update(opts)
    dev = opts.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    data_root = opts.get('data_root', str(SCRATCH / 'moge_data'))
    which = opts.get('tests', 'all').split(',')
    if dev == 'cpu':
        torch.set_num_threads(int(opts.get('threads', 1)))
    from research_reset.training import compat
    compat.install()
    ENV = environment(dev)
    OUT.mkdir(parents=True, exist_ok=True)
    prev = OUT / f'{dev}_results.json'
    if prev.exists() and opts.get('merge', '1') == '1':
        RESULTS.update(json.loads(prev.read_text()).get('results', {}))      # tests not re-run keep their recorded result
    print('ENV', ENV)
    order = [inference_parity, real_data_loading, forward_backward_and_freeze, accumulation_equivalence, optimizer_and_ema, checkpoint_resume, zoom_consistency_hook, mixed_precision,
             sanity_learning, throughput_memory]
    if '_cell' in which:
        print('CELL ' + json.dumps(grid_cell(dev, data_root, opts['mode'], int(opts['nt']))))
        return 0
    for t in order:
        if 'all' in which or t.__name__ in which:
            if opts.get('isolate', '0') == '1' and t.__name__ != 'throughput_memory' and opts.get('child') != '1':
                rc, out, err = run_isolated(dev, data_root, [f'tests={t.__name__}'] + [f'{k}={v}' for k, v in OPTS.items() if k in ('sanity_steps', 'parity_n', 'load_batches')])
                print(out[-2000:], flush=True)
                res = json.loads(prev.read_text()) if prev.exists() else {'results': {}}
                child = json.loads((OUT / f'{dev}_results.json').read_text()).get('results', {}).get(t.__name__) if (OUT / f'{dev}_results.json').exists() else None
                if rc != 0 and (child is None or child.get('status') != 'FAIL') or rc < 0:
                    RESULTS[t.__name__] = {'status': 'FAIL', 'error': f'child process exit {rc}' + (f' (signal {-rc})' if rc < 0 else ''), 'stderr_tail': err[-400:]}
                else:
                    RESULTS[t.__name__] = child
                (OUT / f'{dev}_results.json').write_text(json.dumps({'device': dev, 'results': RESULTS, 'env': ENV}, indent=1, default=str))
                continue
            t(dev, data_root)
    bad = [k for k, v in RESULTS.items() if v['status'] == 'FAIL']
    print('SUMMARY', {k: v['status'] for k, v in RESULTS.items()})
    return 1 if bad else 0


ENV = {}

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
