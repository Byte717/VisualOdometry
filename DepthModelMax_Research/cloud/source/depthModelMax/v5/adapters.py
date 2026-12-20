"""Pinned official frontier adapters, with runtime reference and camera checks."""
from __future__ import annotations

import math
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from ..v4.estimators import (IntrinsicsRequired, Metric3DV2Estimator, MetricDepthEstimator, MoGeEstimator,
                             Prediction, UniDepthV2Estimator, check_intrinsics, finish, to_rgb01)
from .config import CONTROLLED_TOKENS, GIANT, NATIVE_TOKENS, STUDENTS, TEACHER
from .models import verified_checkpoint


def token_grid(tokens, height, width):
    aspect = width / height
    return round((tokens / aspect) ** .5) * 14, round((tokens * aspect) ** .5) * 14


class MoGe(MoGeEstimator):
    def set_resolution(self, protocol):
        self.kw['num_tokens'] = self.native_tokens if protocol == 'native' else CONTROLLED_TOKENS

    def _predict(self, image, intrinsics, unmasked):
        result = super()._predict(image, intrinsics, unmasked)
        tokens = self.kw['num_tokens']
        if tokens is None:
            tokens = self.model.num_tokens_range[1]
        result.meta['internal_hw'] = token_grid(tokens, *result.meta['input_hw'])
        return result


class UniDepth(UniDepthV2Estimator):
    def __init__(self, checkpoint, device):
        from unidepth.models import UniDepthV2

        self.device, self.name = device, 'unidepth_v2_vitl14'
        self.model = UniDepthV2.from_pretrained(str(checkpoint.parent), local_files_only=True, strict=True).to(device).eval()
        self.native_level = getattr(self.model, 'resolution_level', None)

    def set_resolution(self, protocol):
        if protocol == 'common':
            self.model.resolution_level = 4
        elif self.native_level is None:
            if hasattr(self.model, 'resolution_level'):
                del self.model.resolution_level
        else:
            self.model.resolution_level = self.native_level

    def predict(self, image, intrinsics=None):
        from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

        result = super().predict(image, intrinsics)
        h, w = result.meta['input_hw']
        bounds = self.model.shape_constraints
        _, padded = get_paddings((h, w), bounds['ratio_bounds'])
        lo, hi = bounds['pixels_min'], bounds['pixels_max']
        level = getattr(self.model, 'resolution_level', None)
        if level is not None:
            interval = (hi - lo) / 10.
            lo, hi = lo + level * interval, lo + (level + 1) * interval
        _, hw = get_resize_factor(padded, (lo, hi))
        result.meta['internal_hw'] = tuple(hw)
        return result


def camera_matrix(K):
    fx, fy, cx, cy = K
    return np.asarray([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dtype=np.float32)


def _uint8(image):
    if isinstance(image, np.ndarray) and image.dtype == np.uint8:
        return image
    return (to_rgb01(image).permute(1, 2, 0).clamp(0, 1) * 255.).round().to(torch.uint8).cpu().numpy()


def _meter_prediction(raw, image_hw, device, internal_hw):
    raw = torch.as_tensor(raw, dtype=torch.float32, device=device)
    valid = torch.isfinite(raw) & (raw > 0)
    depth, valid = finish(torch.where(valid, raw, 0.), valid, image_hw)
    return Prediction(depth, valid, None, {'camera': 'known', 'input_hw': image_hw, 'internal_hw': internal_hw})


class DA3Metric(MetricDepthEstimator):
    """Canonical depth from the official monocular checkpoint, scaled by processed focal / 300."""

    requires_intrinsics = True

    def __init__(self, checkpoint, device):
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained(str(checkpoint.parent), local_files_only=True, strict=True).to(device).eval()
        self.device, self.resolution = device, 504

    def set_resolution(self, protocol):
        self.resolution = 504

    def modules(self):
        return [self.model]

    @torch.inference_mode()
    def predict(self, image, intrinsics=None):
        if intrinsics is None:
            raise IntrinsicsRequired('DA3 Metric Large uses a calibrated focal length')
        rgb = _uint8(image)
        h, w = rgb.shape[:2]
        fx, fy, _, _ = check_intrinsics(intrinsics, h, w)
        result = self.model.inference([rgb], process_res=self.resolution, process_res_method='upper_bound_resize')
        depth = result.depth[0]
        dh, dw = depth.shape
        metric = depth * ((fx * dw / w + fy * dh / h) / (2 * 300.))
        return _meter_prediction(metric, (h, w), self.device, (dh, dw))


class Metric3D(Metric3DV2Estimator):
    """The ViT Hub demo's preprocessing and canonical conversion with dense metric output."""

    def __init__(self, checkpoint, source, device, name):
        from mmengine import Config
        from mono.model.monodepth_model import get_configured_monodepth_model

        cfg = Config.fromfile(str(source / 'mono/configs/HourglassDecoder/vit.raft5.large.py'))
        self.device, self.name = device, name
        self.model = get_configured_monodepth_model(cfg)
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
        missing, unexpected = self.model.load_state_dict(weights, strict=False)
        # The official Hub loads with strict=False. This one omitted parameter is
        # used only with explicitly masked encoder inputs. Dense inference passes none.
        if set(missing) - {'depth_model.encoder.mask_token'} or unexpected:
            raise RuntimeError(f'Metric3D checkpoint mismatch: missing={missing}, unexpected={unexpected}')
        self.load_report = {'missing': list(missing), 'unexpected': list(unexpected)}
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, image, intrinsics=None):
        import cv2
        if intrinsics is None:
            raise IntrinsicsRequired('Metric3D v2 requires focal length for metric conversion')
        rgb = _uint8(image)
        h, w = rgb.shape[:2]
        fx, _, _, _ = check_intrinsics(intrinsics, h, w)
        target_h, target_w = self.INPUT
        resize = min(target_h / h, target_w / w)
        nh, nw = max(1, int(h * resize)), max(1, int(w * resize))
        top, left = (target_h - nh) // 2, (target_w - nw) // 2
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(rgb, top, target_h - top - nh, left, target_w - left - nw,
                                    cv2.BORDER_CONSTANT, value=self.PAD)
        x = torch.from_numpy(padded).to(self.device).permute(2, 0, 1).float()
        mean = x.new_tensor([123.675, 116.28, 103.53])[:, None, None]
        std = x.new_tensor([58.395, 57.12, 57.375])[:, None, None]
        raw, _, _ = self.model.inference({'input': ((x - mean) / std)[None]})
        raw = raw.reshape(-1, *raw.shape[-2:])[0][top:top + nh, left:left + nw].float()
        return _meter_prediction(raw * (fx * resize / 1000.), (h, w), self.device, self.INPUT)


def load_frontier(paths, name, device):
    path = verified_checkpoint(paths, name)
    if name in (TEACHER, GIANT):
        model = MoGe(path, 'MoGe-3', device, name=name)
        model.native_tokens = None
    elif name in STUDENTS.values():
        model = MoGe(path, 'MoGe-2', device, name=name)
        model.native_tokens = next(NATIVE_TOKENS[k] for k, value in STUDENTS.items() if value == name)
    elif name in ('da3_metric_large', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large'):
        source = paths.state / 'upstream' / name
        if not source.is_dir():
            # A user can prepare official packages in the existing environment; pinned clones are the default.
            source = paths.third_party / 'Metric3D' if name == 'metric3d_v2_vit_large' else source
        if source.is_dir():
            sys.path.insert(0, str(source / 'src' if name == 'da3_metric_large' else source))
        if name == 'da3_metric_large':
            model = DA3Metric(path, device)
        elif name == 'unidepth_v2_vitl14':
            model = UniDepth(path, device)
        else:
            model = Metric3D(path, source, device, name=name)
    else:
        raise ValueError(f'unknown frontier adapter {name}')
    return model


def set_resolution(estimator, protocol):
    if hasattr(estimator, 'set_resolution'):
        estimator.set_resolution(protocol)


def snapshot_arguments(args):
    # UniDepth wraps the supplied tensor in Pinhole, which can mutate its storage.
    return tuple(arg.detach().clone() if torch.is_tensor(arg) else arg for arg in args)


def _call_and_capture(est, img, K, owner, method):
    call = getattr(owner, method)
    calls = []
    def saved(*args, **kwargs):
        before = snapshot_arguments(args)
        result = call(*args, **kwargs)
        calls.append((before, kwargs, result))
        return result
    with patch.object(owner, method, new=saved):
        pred = est.predict(to_rgb01(img, est.device), K)
    if len(calls) != 1:
        raise RuntimeError(f'{method}: expected one upstream call, got {len(calls)}')
    return pred, calls[0]


@torch.inference_mode()
def verify_parity(est, images):
    """Compare the adapter against upstream outputs and independently validate camera transformations."""
    checks = []
    for protocol in ('native', 'common'):
        set_resolution(est, protocol)
        for image, camera in images:
            h, w = image.shape[:2]
            for K in ([camera] if est.requires_intrinsics else [None, camera]):
                if est.requires_intrinsics and K is None:
                    continue
                if isinstance(est, MoGe):
                    output, (args, kwargs, result) = _call_and_capture(est, image, K, est.model, 'infer')
                    fov = math.degrees(2 * math.atan(w / (2 * K[0]))) if K else None
                    if kwargs['fov_x'] != fov or args[0].shape != (3, h, w):
                        raise RuntimeError('MoGe reference was called with different camera or image dimensions')
                    official = result['depth'].float()
                    mask = result.get('mask')
                    reference_valid = torch.isfinite(official) & (official > 0)
                    if mask is not None:
                        reference_valid &= mask
                elif isinstance(est, UniDepth):
                    output, (args, _, result) = _call_and_capture(est, image, K, est.model, 'infer')
                    if K is not None and not np.array_equal(args[1].detach().cpu().numpy(), camera_matrix(K)):
                        raise RuntimeError('UniDepthV2 received incorrect intrinsics')
                    if K is None and args[1] is not None:
                        raise RuntimeError('UniDepthV2 received camera data in unknown mode')
                    if not np.array_equal(args[0].permute(1, 2, 0).cpu().numpy(), image):
                        raise RuntimeError('UniDepthV2 received incorrect RGB order/range')
                    official = result['points'][0, 2].float()
                    reference_valid = torch.isfinite(official) & (official > 0)
                elif isinstance(est, DA3Metric):
                    output, (args, _, result) = _call_and_capture(est, image, K, est.model, 'inference')
                    if not np.array_equal(args[0][0], image):
                        raise RuntimeError('DA3 Metric received incorrect RGB order/range')
                    resized, _, converted = est.model.input_processor([image], extrinsics=None,
                                                                       intrinsics=np.array([camera_matrix(K)]),
                                                                       process_res=est.resolution,
                                                                       process_res_method='upper_bound_resize')
                    # The official preprocessor independently transforms K to the encoder grid.
                    focal = float((converted[0, 0, 0] + converted[0, 1, 1]) / 2)
                    if tuple(resized.shape[-2:]) != result.depth[0].shape:
                        raise RuntimeError('DA3 Metric output is not on the official resize grid')
                    raw = torch.as_tensor(result.depth[0], device=est.device)
                    native = raw * (focal / 300.)
                    official = F.interpolate(native[None, None].float(), (h, w), mode='bilinear', align_corners=False)[0, 0]
                    reference_valid = torch.isfinite(official) & (official > 0)
                else:
                    import cv2
                    output, (args, _, result) = _call_and_capture(est, image, K, est.model, 'inference')
                    ih, iw = est.INPUT
                    scale = min(616 / h, 1064 / w)
                    resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
                    dh, dw = ih - resized.shape[0], iw - resized.shape[1]
                    padded = cv2.copyMakeBorder(resized, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_CONSTANT,
                                                value=(123.675, 116.28, 103.53))
                    actual = args[0]['input'][0]
                    mean = torch.tensor([123.675, 116.28, 103.53], device=est.device)[:, None, None]
                    std = torch.tensor([58.395, 57.12, 57.375], device=est.device)[:, None, None]
                    official_input = (torch.from_numpy(padded).to(est.device).permute(2, 0, 1).float() - mean) / std
                    if not torch.allclose(actual, official_input, atol=1e-6, rtol=1e-6):
                        raise RuntimeError('Metric3D adapter preprocessing differs from official Hub example')
                    depth = result[0].squeeze().float()
                    crop = depth[dh // 2: ih - (dh - dh // 2), dw // 2: iw - (dw - dw // 2)]
                    official = F.interpolate(crop[None, None], (h, w), mode='bilinear', align_corners=False)[0, 0] * (K[0] * scale / 1000.)
                    reference_valid = torch.isfinite(official) & (official > 0)
                if tuple(official.shape) != tuple(output.depth.shape) or not torch.equal(reference_valid, output.valid):
                    raise RuntimeError('official metric output and adapter do not agree on shape and validity')
                if float(reference_valid.float().mean()) < .05:
                    raise RuntimeError('insufficient positive depth on parity image')
                distance = (output.depth[reference_valid] - official[reference_valid]).abs() / official[reference_valid].clamp_min(1e-5)
                maximum = float(distance.max())
                if not math.isfinite(maximum) or maximum > .002:
                    raise RuntimeError(f'adapter and reference differ by {maximum:.3g} relative')
                checks.append({'camera': 'known' if K else 'unknown', 'protocol': protocol, 'input_hw': [h, w],
                               'max_relative_difference': maximum, **({'checkpoint_load': est.load_report} if isinstance(est, Metric3D) else {})})
    required = {(p, c) for p in ('native', 'common') for c in (('known',) if est.requires_intrinsics else ('known', 'unknown'))}
    if {(check['protocol'], check['camera']) for check in checks} != required:
        raise RuntimeError('reference parity requires documented test camera calibration')
    return checks
