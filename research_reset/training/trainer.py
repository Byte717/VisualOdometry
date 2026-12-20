"""research_reset trainer: a faithful single-process port of `moge/train/train_moge12.py` (pinned copy) plus controlled
research hooks.  Upstream components are imported, not re-implemented: TrainDataLoaderPipeline (via
`training/data.py`), all loss functions, `build_optimizer`, `build_lr_scheduler`, utils3d geometry.

Ported verbatim in behaviour (see the upstream file for line references):
  * GT points from depth + normalised intrinsics; gt_points_mask = finite; gt_focal = 1/sqrt(1/fx^2 + 1/fy^2)
  * num_tokens: num_tokens_range[0] for i_step <= low_resolution_training_steps, else
    random.Random(f'num_tokens-{seed}-{i_step}-{i_accumulate}').randint(*num_tokens_range)
  * per-instance loss dispatch on label_type (points: global -> gt_metric_scale, local, normal_loss, edge_loss;
    normal_map; mask; metric_scale only if is_metric), weighted sum, batch mean
  * loss / gradient_accumulation_steps (Accelerator.backward semantics), clip_grad_norm 1.0, optimiser step skipped
    when the gradient norm is non-finite, lr_scheduler.step() per optimiser step, EMA = AveragedModel(0.999)
Differences (stated, not hidden): single process (no Accelerate/DDP), synchronous data, no visualisation/MLflow;
mixed_bf16 uses upstream `enable_mixed_precision` (CUDA autocast) and is a no-op on CPU/MPS.
Research hooks (all off in the baseline): `variant` (ModifiedMoGe), `freeze` (glob patterns), `zoom_consistency`.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.training import compat  # noqa: E402
from research_reset.training.data import ThreadedBatches, UpstreamBatches  # noqa: E402


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def build_model(cfg: dict, device: str, runtime_features: bool = True):
    """Model from the init checkpoint (strict load), selective freezing, and (runtime_features) gradient checkpointing / bf16 autocast.
    Upstream order is: build -> EMA copy -> gradient checkpointing -> mixed precision; `Trainer` therefore calls this with runtime_features=False and then
    `enable_runtime_features` after creating the EMA, so that the EMA copy is a plain module."""
    compat.install()
    from moge.model.v2 import MoGeModel
    from research_reset.models.modules import ModifiedMoGe
    r = cfg['research']
    blob = torch.load(r['init_checkpoint'], map_location='cpu', weights_only=True)
    base = MoGeModel(**blob['model_config'])
    base.load_state_dict(blob['model'], strict=True)
    if r.get('variant') == 'architecture_v1':
        from research_reset.architecture_v1.model import Architecture
        from research_reset.architecture_v1.branches import verify_moge
        verify_moge(r['init_checkpoint'], r.get('backbone', 'vitb'))
        model = Architecture(base, **r['variant_kwargs'])
    else:
        model = base if r.get('variant', 'baseline') == 'baseline' else ModifiedMoGe(base, r['variant'], **r.get('variant_kwargs', {}))
    for name, p in model.named_parameters():
        if any(fnmatch.fnmatch(name, pat) for pat in r.get('freeze', [])):
            p.requires_grad_(False)
    model = model.to(device)
    if runtime_features:
        enable_runtime_features(model, cfg, device)
    return model, blob['model_config']


def enable_runtime_features(model, cfg: dict, device: str) -> None:
    r = cfg['research']
    base = getattr(model, 'module', model)
    if r.get('gradient_checkpointing', False):
        base.enable_gradient_checkpointing()
    if r.get('precision', 'fp32') == 'mixed_bf16':
        if not str(device).startswith('cuda'):
            raise RuntimeError('mixed_bf16 uses upstream enable_mixed_precision, which hard-codes device_type="cuda"')
        base.enable_mixed_precision()


def cuda_setup() -> None:
    """Process-wide flags that `train_moge12.py` sets at import time (the port does not import that module)."""
    torch._dynamo.config.disable = True
    torch.backends.cudnn.benchmark = False                       # varying input sizes
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)              # upstream: cuDNN attention on H100 sm90 can produce NaN gradients


def compute_loss(output: Dict[str, torch.Tensor], batch: Dict[str, Any], loss_cfg: dict, device) -> (torch.Tensor, Dict[str, float]):
    import utils3d
    from moge.train.losses import (affine_invariant_global_loss, affine_invariant_local_loss, edge_loss, mask_bce_loss,
                                   mask_l2_loss, metric_scale_loss, normal_loss, normal_map_loss)
    from moge.utils.tools import flatten_nested_dict
    gt_depth, gt_normal, gt_intr = batch['depth'], batch['normal'], batch['intrinsics']
    gt_points_raw = utils3d.pt.depth_map_to_point_map(gt_depth, intrinsics=gt_intr)
    gt_points_mask = torch.isfinite(gt_points_raw).all(dim=-1)
    gt_points = torch.where(gt_points_mask[..., None], gt_points_raw, 1)
    gt_focal = 1 / (1 / gt_intr[..., 0, 0] ** 2 + 1 / gt_intr[..., 1, 1] ** 2) ** 0.5
    pred_points, pred_mask, pred_normal, pred_scale = (output.get(k) for k in ('points', 'mask', 'normal', 'metric_scale'))
    logs: Dict[str, float] = {}
    losses = []
    for i in range(gt_depth.shape[0]):
        gt_metric_scale = None
        ld, wd = {}, {}
        lc = loss_cfg[batch['label_type'][i]]
        for name, spec in lc.get('points', {}).items():
            wd[name] = spec['weight']; fn = spec['function']; params = spec.get('params', {})
            if fn == 'affine_invariant_global_loss':
                ld[name], _, gt_metric_scale, _ = affine_invariant_global_loss(pred_points[i], gt_points[i], gt_points_mask[i], **params)
                gt_metric_scale = gt_metric_scale.detach()
            elif fn == 'affine_invariant_local_loss':
                ld[name], _ = affine_invariant_local_loss(pred_points[i], gt_points[i], gt_points_mask[i], gt_focal[i], gt_metric_scale, **params)
            elif fn == 'normal_loss':
                ld[name], _ = normal_loss(pred_points[i], gt_points_raw[i])
            elif fn == 'edge_loss':
                ld[name], _ = edge_loss(pred_points[i], gt_points[i], gt_points_mask[i])
            else:
                raise ValueError(fn)
        for name, spec in lc.get('normal', {}).items():
            wd[name] = spec['weight']
            ld[name], _ = normal_map_loss(pred_normal[i], gt_normal[i], **spec.get('params', {}))
        for name, spec in lc.get('mask', {}).items():
            wd[name] = spec['weight']
            fn = mask_bce_loss if spec['function'] == 'mask_bce_loss' else mask_l2_loss
            ld[name], _ = fn(pred_mask[i], batch['depth_mask_fin'][i], batch['depth_mask_inf'][i], **spec.get('params', {}))
        for name, spec in lc.get('metric_scale', {}).items():
            wd[name] = spec['weight']
            if bool(batch['is_metric'][i]) and pred_scale is not None and gt_metric_scale is not None:
                ld[name], _ = metric_scale_loss(pred_scale[i], gt_metric_scale, **spec.get('params', {}))
        wd = {'.'.join(k): v for k, v in flatten_nested_dict(wd).items()}
        ld = {'.'.join(k): v for k, v in flatten_nested_dict(ld).items()}
        losses.append(sum([wd[k] * ld[k] for k in ld], start=torch.tensor(0.0, device=device)))
        for k, v in ld.items():
            logs[f'loss/{k}'] = logs.get(f'loss/{k}', 0.0) + float(v.detach().mean()) / gt_depth.shape[0]
    loss = sum(losses) / len(losses)
    if loss_cfg.get('distribution_weight', 0):
        from research_reset.architecture_v1.decoders import distribution_loss
        auxiliary = distribution_loss(output, batch)
        loss = loss + loss_cfg['distribution_weight'] * auxiliary
        logs['loss/distribution'] = float(auxiliary.detach())
    return loss, logs


def _metric_depth(output, image_hw):
    """Metric depth from model outputs with the model's own detached focal/shift solve (label-free; zoom hook)."""
    from moge.utils.geometry_torch import recover_focal_shift
    pts, mask = output['points'], output['mask'] > 0.5
    with torch.no_grad():
        _, shift = recover_focal_shift(pts.detach().float(), mask)
    z = pts[..., 2] + shift[:, None, None]
    return output['metric_scale'][:, None, None] * z, mask & (z > 0)


class Trainer:
    def __init__(self, cfg: dict, workspace: Path, device: str = 'cpu'):
        compat.install()
        from moge.train.utils import build_lr_scheduler, build_optimizer
        self.cfg, self.ws, self.device = cfg, Path(workspace), device
        self.ws.mkdir(parents=True, exist_ok=True)
        r = cfg['research']
        self.seed = int(r.get('seed', 0))
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        cuda_setup()
        self.model, self.model_config = build_model(cfg, device, runtime_features=False)
        model_cfg = {**self.model_config, **cfg.get('model', {})}
        self.num_tokens_range = model_cfg['num_tokens_range']
        self.optimizer = build_optimizer(self.model, cfg['optimizer'])
        self.scheduler = build_lr_scheduler(self.optimizer, cfg['lr_scheduler'])
        self.ema = None
        if r.get('ema', True):
            self.ema = torch.optim.swa_utils.AveragedModel(self.model, device=device, avg_fn=lambda a, c, _: 0.999 * a + 0.001 * c)
        enable_runtime_features(self.model, cfg, device)                  # after the EMA copy, as upstream
        mode = r.get('data_mode') or ('threaded' if (str(device).startswith('cuda') and compat.REAL_PIPELINE[0]) else 'sync')
        Loader = ThreadedBatches if mode == 'threaded' else UpstreamBatches
        self.data_mode = mode
        self.data = Loader(cfg['data'], int(r.get('batch_size_forward', 8)), seed=self.seed, workspace=self.ws)
        self.data2 = Loader(cfg['data'], int(r.get('batch_size_forward', 8)), seed=self.seed, workspace=self.ws, alt_view=True) if r.get('second_view') else None
        self.accum = int(r.get('gradient_accumulation_steps', 1))
        # The upstream local loss calls torch.multinomial; on torch 2.8 / macOS (MPS) this segfaults in MPSGraph for some inputs
        # (session 3, reproduced).  On MPS the loss therefore runs on the CPU (autograd flows through .cpu()); same maths, same code.
        self.loss_device = r.get('loss_device', 'cpu' if device == 'mps' else device)
        self.step = 0
        self.log_path = self.ws / 'metrics.jsonl'
        (self.ws / 'config.json').write_text(json.dumps(cfg, indent=1))
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.reseed()

    def _tick(self, name: str) -> None:
        """Phase timer (only when research.profile is set; synchronises the device so the phases are attributable)."""
        if not self.cfg['research'].get('profile', False):
            return
        if self.device == 'cuda':
            torch.cuda.synchronize()
        elif self.device == 'mps':
            torch.mps.synchronize()
        now = time.time()
        self._prof[name] = self._prof.get(name, 0.0) + now - self._t
        self._t = now

    def reseed(self) -> None:
        """Upstream calls `set_seed(seed + initial_step)` immediately before the training loop (after model construction, which
        consumes RNG).  The losses draw from the torch and Python global generators (random patches, ROE partition), so the stream
        must be re-aligned for step-for-step parity with `train_moge12.py`."""
        random.seed(self.seed + self.step); np.random.seed((self.seed + self.step) % (2 ** 32)); torch.manual_seed(self.seed + self.step)

    # ------------------------------------------------------------------ checkpoints
    def state(self) -> dict:
        return {'step': self.step, 'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'lr_scheduler': self.scheduler.state_dict(), 'ema': self.ema.state_dict() if self.ema else None,
                'data': self.data.state_dict(), 'data2': self.data2.state_dict() if self.data2 is not None else None, 'config_hash': config_hash(self.cfg),
                'rng': {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}}

    def save(self, name: Optional[str] = None) -> Path:
        p = self.ws / 'checkpoints' / (name or f'{self.step:08d}.pt')
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        torch.save(self.state(), tmp)
        tmp.replace(p)                                                  # atomic
        (self.ws / 'checkpoints' / 'latest.txt').write_text(p.name)
        return p

    def resume(self, path: Optional[Path] = None) -> bool:
        if path is None:
            lt = self.ws / 'checkpoints' / 'latest.txt'
            if not lt.exists():
                return False
            path = self.ws / 'checkpoints' / lt.read_text().strip()
        # Load on the CPU: tensors are moved by load_state_dict, and RNG states must stay CPU ByteTensors.  (Session 3: loading with
        # map_location=<device> broke resume on any non-CPU device with "RNG state must be a torch.ByteTensor".)
        st = torch.load(path, map_location='cpu', weights_only=False)           # own checkpoint (contains RNG state objects)
        if st['config_hash'] != config_hash(self.cfg):
            raise RuntimeError('checkpoint was written with a different configuration')
        self.model.load_state_dict(st['model']); self.optimizer.load_state_dict(st['optimizer'])
        self.scheduler.load_state_dict(st['lr_scheduler'])
        if self.ema and st['ema']:
            self.ema.load_state_dict(st['ema'])
        self.data.load_state_dict(st['data']); self.step = st['step']
        if self.data2 is not None and st.get('data2') is not None:
            self.data2.load_state_dict(st['data2'])                      # B1x: both views must stay aligned on the same instances
        random.setstate(st['rng']['python']); np.random.set_state(st['rng']['numpy']); torch.set_rng_state(st['rng']['torch'])
        return True

    # ------------------------------------------------------------------ training
    def train_step(self) -> Dict[str, float]:
        from research_reset.models.losses import make_zoomed, sample_zoom, zoom_consistency_loss
        r = self.cfg['research']
        zc = r.get('zoom_consistency') or {}
        self.model.train()
        logs: Dict[str, float] = {}
        self._prof = {}
        t0 = time.time(); self._t = t0
        for i_acc in range(self.accum):
            batch = self.data.get()
            batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if self.step <= self.cfg.get('low_resolution_training_steps', 0):
                num_tokens = self.num_tokens_range[0]
            else:
                num_tokens = random.Random(f'num_tokens-{self.seed}-{self.step}-{i_acc}').randint(*self.num_tokens_range)
            self._tick('data')
            output = self.model(batch['image'], num_tokens=num_tokens)
            self._tick('forward')
            if self.loss_device != self.device:
                out_l = {k: (v.to(self.loss_device) if torch.is_tensor(v) else v) for k, v in output.items()}
                batch_l = {k: (v.to(self.loss_device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                loss, ll = compute_loss(out_l, batch_l, self.cfg['loss'], self.loss_device)
            else:
                loss, ll = compute_loss(output, batch, self.cfg['loss'], self.device)
            self._tick('loss')
            if self.data2 is not None:
                # equal-compute control B1x: a second SUPERVISED view of the same images (independent FoV/crop/rotation/flip/colour augmentation);
                # loss = mean of the two views, so the gradient scale matches B1 and only the extra compute / augmentation sampling differs
                b2 = self.data2.get()
                b2 = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in b2.items()}
                out2 = self.model(b2['image'], num_tokens=num_tokens)
                if self.loss_device != self.device:
                    l2, ll2 = compute_loss({k: (v.to(self.loss_device) if torch.is_tensor(v) else v) for k, v in out2.items()},
                                           {k: (v.to(self.loss_device) if torch.is_tensor(v) else v) for k, v in b2.items()}, self.cfg['loss'], self.loss_device)
                else:
                    l2, ll2 = compute_loss(out2, b2, self.cfg['loss'], self.device)
                loss = (loss + l2) / 2
                ll['loss/view2_total'] = float(l2.detach())
            if zc.get('weight', 0) > 0:
                g = torch.Generator().manual_seed(hash((self.seed, self.step, i_acc)) % (2 ** 31))
                k, off = sample_zoom(batch['image'].shape[0], tuple(zc.get('k_range', (1.25, 2.0))), g, self.device)
                out_z = self.model(make_zoomed(batch['image'], k, off), num_tokens=num_tokens)
                d_o, v_o = _metric_depth(output, batch['image'].shape[-2:]); d_z, v_z = _metric_depth(out_z, batch['image'].shape[-2:])
                lz = zoom_consistency_loss(d_o, v_o, d_z, v_z, k, off, mode=zc.get('mode', 'asym'))['loss']
                loss = loss + zc['weight'] * lz
                ll['loss/zoom_consistency'] = float(lz.detach())
            (loss / self.accum).backward()
            self._tick('backward')
            for k_, v_ in ll.items():
                logs[k_] = logs.get(k_, 0.0) + v_ / self.accum
            logs['train/loss'] = logs.get('train/loss', 0.0) + float(loss.detach()) / self.accum
        gn = torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
        logs['train/grad_norm'] = float(gn)
        if torch.isfinite(gn):
            self.optimizer.step()
        else:
            logs['train/skipped_nonfinite'] = 1.0
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update_parameters(self.model)
        self.step += 1
        logs['step'] = self.step; logs['time/step'] = time.time() - t0
        if self.cfg['research'].get('profile', False):
            logs.update({f'time/{k}': v for k, v in self._prof.items()})
        logs['lr'] = [g['lr'] for g in self.optimizer.param_groups]
        with open(self.log_path, 'a') as fh:
            fh.write(json.dumps(logs) + '\n')
        return logs

    def close(self) -> None:
        for d in (self.data, getattr(self, 'data2', None)):
            if d is not None:
                d.close()

    def run(self, num_iterations: int, checkpoint_every: int = 0) -> None:
        while self.step < num_iterations:
            self.train_step()
            if checkpoint_every and self.step % checkpoint_every == 0:
                self.save()


def main(argc: int, *argv: str) -> int:
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    cfg = json.loads(Path(opts['config']).read_text())
    device = opts.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    tr = Trainer(cfg, Path(opts['workspace']), device)
    if opts.get('resume', '1') == '1':
        tr.resume()
    tr.run(int(opts.get('num_iterations', cfg['research'].get('num_iterations', 1000))), int(cfg['research'].get('checkpoint_every', 0)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
