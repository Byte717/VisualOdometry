"""V5 student, with label-independent log-depth correction and anchored adaptation."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from ..v4.estimators import MetricDepthEstimator, Prediction, check_intrinsics, finish, to_rgb01
    from ..v4.gpsd import GPSDStudent, cam_features_batch, depth_from_output
else:  # The standalone export bundles these exact sources.
    from estimators import MetricDepthEstimator, Prediction, check_intrinsics, finish, to_rgb01
    from gpsd_model import GPSDStudent, cam_features_batch, depth_from_output


def centered_correction(proposal, weight):
    """Zero full-grid mean, including after weighting. Zero weight leaves a pixel untouched."""
    proposal, weight = proposal.float(), weight.float()
    mean = (proposal * weight).sum((-2, -1), keepdim=True) / weight.sum((-2, -1), keepdim=True).clamp_min(1e-8)
    return weight * (proposal - mean)


class DecomposedStudent(GPSDStudent):
    """MoGe-2 plus V4 correction heads. V5 controls where scale gradients flow."""

    def __init__(self, base, spec, *, centered=True, anchored=True, solver=None):
        super().__init__(base, spec, solver)
        self.centered = centered
        self.anchored = anchored

    def forward(self, image, num_tokens, fov_x=None, cam=None, autocast_dtype=None):
        out = super().forward(image, num_tokens, fov_x=fov_x, cam=cam, autocast_dtype=autocast_dtype)
        base = out['log_depth_base']
        route = base
        if self.training and self.anchored:
            mean = base.mean((-2, -1), keepdim=True)
            route = base - (mean - mean.detach())
        local = out['delta_local']
        if local is None:
            correction = torch.zeros_like(base)
        else:
            proposal, gate = local[:, 0].float(), out['gate'][:, 0].float()
            correction = centered_correction(proposal, gate) if self.centered else proposal * gate
        out['local_centered'] = correction
        out['log_depth'] = route + out['delta_global'][:, None, None] + correction
        return out


def make_student(base, spec, arm):
    return DecomposedStudent(base, SimpleNamespace(**spec), centered=arm != 'Eraw', anchored=arm != 'B')


class StudentEstimator(MetricDepthEstimator):
    def __init__(self, model, device, tokens, calibration=None):
        self.model, self.device = model.eval(), device
        self.tokens, self.calibration = tokens, calibration

    def modules(self):
        return [self.model]

    @torch.inference_mode()
    def forward_rgb(self, image, intrinsics=None):
        img = to_rgb01(image, self.device)
        h, w = img.shape[-2:]
        camera = check_intrinsics(intrinsics, h, w)
        cam, fovs = cam_features_batch([camera], h, w, self.device)
        dtype = torch.float16 if self.device.type == 'cuda' else None
        return self.model(img[None], self.tokens, fov_x=fovs, cam=cam, autocast_dtype=dtype)

    def _predict(self, image, intrinsics, unmasked):
        out = self.forward_rgb(image, intrinsics)
        depth = out['log_depth'][0].float().exp()
        if self.calibration:
            a, b = self.calibration['a'], self.calibration['b']
            depth = a * depth if self.calibration['kind'] == 'scalar_depth' else (a / depth + b).reciprocal()
        model_mask = out['valid'][0]
        valid = out['raw_depth_valid'][0] if unmasked else model_mask
        depth, valid = finish(depth, valid, depth.shape)
        h, w = depth.shape
        aspect = w / h
        effective = (round((self.tokens / aspect) ** .5) * 14, round((self.tokens * aspect) ** .5) * 14)
        meta = {'camera': 'known' if intrinsics else 'estimated', 'model_valid_mask': model_mask,
                'input_hw': tuple(depth.shape), 'internal_hw': effective}
        if getattr(self, 'inspect_validity', False):
            meta['validity_diagnostics'] = {
                'nonpositive_or_nonfinite_base_pixels': int((~out['raw_depth_valid'][0]).sum()),
                'nonfinite_log_output_pixels': int((~torch.isfinite(out['log_depth'][0])).sum()),
                'precision': 'fp16 autocast' if self.device.type == 'cuda' else 'fp32'}
        if getattr(self, 'collect_diagnostics', False) and out.get('gate_logit') is not None:
            meta['correction_diagnostics'] = {key: out[key] for key in ('gate', 'log_depth_base', 'delta_local')}
        return Prediction(depth, valid, None, meta)

    def predict(self, image, intrinsics=None):
        return self._predict(image, intrinsics, False)

    def predict_for_evaluation(self, image, intrinsics=None):
        return self._predict(image, intrinsics, True)


class LoRALinear(nn.Module):
    """Low-rank updates to DINO attention QKV projections. Mergeable for inference."""

    def __init__(self, linear, rank=8):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.up = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.linear(x) + self.up(self.down(x))

    @torch.no_grad()
    def merge(self):
        self.linear.weight.add_(self.up.weight @ self.down.weight)
        return self.linear


def install_lora(student):
    for block in student.base.encoder.backbone.blocks[-4:]:
        block.attn.qkv = LoRALinear(block.attn.qkv)


def merge_lora(student):
    for block in student.base.encoder.backbone.blocks[-4:]:
        if isinstance(block.attn.qkv, LoRALinear):
            block.attn.qkv = block.attn.qkv.merge()


@torch.no_grad()
def reference_depth(reference, rgb, tokens, fovs):
    raw = reference(rgb, num_tokens=tokens)
    return depth_from_output(raw, fovs)['depth'].clamp_min(1e-3).log()


def masked_mean(value, mask):
    count = mask.flatten(1).sum(1)
    total = torch.where(mask, value, 0.).flatten(1).sum(1)
    return total / count.clamp_min(1), count


def _reduce(value, mask, minimum=64):
    means, count = masked_mean(value, mask)
    keep = count >= minimum
    return torch.where(keep, means, 0.).sum() / keep.sum().clamp_min(1)


def split_target(error, mask):
    mean, count = masked_mean(error, mask)
    return mean, error - mean[:, None, None], count >= 64


def supervised_terms(out, gt, gt_mask, log_anchor=None):
    base = out['log_depth_base']
    mask = gt_mask & torch.isfinite(gt) & (gt > 0)
    target = torch.where(mask, gt, 1.).log()
    scale, local_target, keep = split_target((target - base.detach()).detach(), mask)
    local = out['local_centered']
    observed_mean, _ = masked_mean(local, mask)
    terms = {'metric': _reduce((out['log_depth'] - target).abs(), mask),
             'global': torch.where(keep, (out['delta_global'] - scale).abs(), 0.).sum() / keep.sum().clamp_min(1),
             'local': _reduce((local - observed_mean[:, None, None] - local_target).abs(), mask)}
    if log_anchor is not None:
        terms['anchor'] = (base - log_anchor.detach()).mean((-2, -1)).abs().mean()
    return terms


def correction_benefit(out, gt, mask):
    """GT-only training/evaluation target. A 5x5 neighborhood must support the proposed change."""
    base = out['log_depth_base'].detach()
    proposal = out['delta_local'][:, 0].detach().float()
    log_gt = torch.where(mask, gt, 1.).log()
    _, required, enough = split_target(log_gt - base, mask)
    _, centered, _ = split_target(proposal, mask)
    improvement = required.abs() - (required - centered).abs()
    pool = lambda x: F.avg_pool2d(x[:, None], 5, stride=1, padding=2)[:, 0]
    mass = pool(mask.float())
    benefit = pool(torch.where(mask, improvement, 0.)) / mass.clamp_min(1e-6)
    observable = mask & enough[:, None, None] & (mass >= 0.12) & (centered.abs() > 0.005)
    return (benefit > 0.002), observable


def teacher_loss(out, gt, gt_mask, teacher, mode):
    """Separate evidence for teacher scale and shape, with a joint-evidence control."""
    pred, base = out['log_depth'], out['log_depth_base'].detach()
    present = torch.isfinite(teacher) & (teacher > 0)
    tlog = torch.where(present, teacher, 1.).log()
    if mode == 'uniform':
        return _reduce((pred - tlog).abs(), present)
    common = gt_mask & present & (gt > 0)
    glog = torch.where(common, gt, 1.).log()
    base_scale, base_shape, enough = split_target(base - glog, common)
    teacher_scale, teacher_shape, _ = split_target(tlog - glog, common)
    scale_ok = enough & (teacher_scale.abs() + 0.01 < base_scale.abs())
    # Compare centered errors locally so a good teacher shape may teach despite bad metric scale.
    def neighborhood(x):
        result = F.avg_pool2d(torch.where(common, x, 0.)[:, None], 5, 1, 2)[:, 0]
        density = F.avg_pool2d(common[:, None].float(), 5, 1, 2)[:, 0]
        return result / density.clamp_min(1e-6), density
    t_error, density = neighborhood(teacher_shape.abs())
    b_error, _ = neighborhood(base_shape.abs())
    shape_ok = present & enough[:, None, None] & (density >= .12) & (t_error + .01 < b_error)
    if mode == 'shared':
        # Same teacher targets and losses. Require both kinds of evidence to admit supervision.
        shape_ok = shape_ok & scale_ok[:, None, None]
        scale_ok = scale_ok & (shape_ok.flatten(1).sum(1) >= 64)
    correction_scale, _, _ = split_target(tlog - base, common)
    scale_term = torch.where(scale_ok, (out['delta_global'] - correction_scale).abs(), 0.).sum() / scale_ok.sum().clamp_min(1)
    _, pred_shape, _ = split_target(pred, common)
    _, target_shape, _ = split_target(tlog, common)
    return scale_term + _reduce((pred_shape - target_shape).abs(), shape_ok)


def training_loss(out, batch, recipe, anchor):
    from .config import ANCHOR_WEIGHT, BRANCH_WEIGHT, TEACHER_WEIGHT

    gt, mask = batch['gt'], batch['gt_mask']
    terms = supervised_terms(out, gt, mask, anchor)
    if not recipe.separated:
        del terms['global'], terms['local']
    total = terms['metric'] + ANCHOR_WEIGHT * terms.get('anchor', 0)
    if recipe.separated:
        total = total + BRANCH_WEIGHT * (terms['global'] + terms['local'])
    mode = {'G': 'separate', 'Gshared': 'shared'}.get(recipe.arm, 'uniform')
    terms['teacher'] = teacher_loss(out, gt, mask, batch['teacher'], mode)
    total = total + TEACHER_WEIGHT * terms['teacher']
    if recipe.arm in ('G', 'Gshared'):
        beneficial, observable = correction_benefit(out, gt, mask)
        logits = out['gate_logit'][:, 0]
        gate_bce = F.binary_cross_entropy_with_logits(logits, beneficial.float(), reduction='none')
        terms['gate'] = _reduce(gate_bce, observable)
        terms['preserve'] = _reduce(out['local_centered'].abs(), observable & ~beneficial)
        # Preserve shape only where the initialization agrees with observed relative depth.
        # The target uses the same camera, crop and RGB augmentation as the optimized student.
        log_gt = torch.where(mask, gt, 1.).log()
        _, frozen_error, enough = split_target(anchor.detach() - log_gt, mask)
        reliable = mask & enough[:, None, None] & (frozen_error.abs() < .03)
        _, shape_change, _ = split_target(out['log_depth'] - anchor.detach(), mask)
        terms['frozen_geometry'] = _reduce(shape_change.abs(), reliable)
        total = total + .1 * (terms['gate'] + terms['preserve'] + terms['frozen_geometry'])
    return total, terms
