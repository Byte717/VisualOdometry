"""Build the frozen HYB221 diagnostic model once; reload a tensor-only package in a fresh process."""

import hashlib
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research_reset.vodepth import assets as A, harness as HA, heal as H
from research_reset.vodepth import p1 as P, scalefit as SF, teacher_eval as TE, tying as T


IDENTITY = 'a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f'
HYB_TAG = 'ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0'
FRAME_ID = '37735e05ee01fdfe'
REFERENCE_TOTAL = 247_439_912
PARAMETER_CAP = 248_176_158
EXPORT_LIMIT = 1_050_000_000
CAMPAIGN = Path('DepthModelMax_Research/campaigns/v5_macos_20261216')
EXPERIMENT = CAMPAIGN / 'experiments/VOD-E028_spr'
MANIFEST = A.SCRATCH / 'vod/data/native/frames.jsonl'
DEVICE = torch.device('mps')


class CappedWriter:
    def __init__(self, file, limit):
        self.file = file
        self.limit = limit

    def write(self, data):
        if self.file.tell() + len(data) > self.limit:
            raise OSError(f'tensor package would exceed {self.limit} bytes')
        return self.file.write(data)

    def flush(self):
        self.file.flush()


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def make_guard():
    limits = H.GuardLimits(swap0_mib=P.mac_memory()[0])

    def check(label):
        reading = H.memory_reading(DEVICE)
        decision = H.guard_decision(reading, limits, 1)
        print(json.dumps({'stage': label, 'memory': reading, 'decision': decision}), flush=True)
        if decision:
            raise RuntimeError(f'{label}: {decision[1]}')
        return reading

    return check


def aliases(model):
    duplicates = {}
    for named in (model.named_parameters, model.named_buffers):
        canonical = {}
        for name, value in named(remove_duplicate=False):
            first = canonical.setdefault(id(value), name)
            if first != name:
                duplicates[name] = first
    return dict(sorted(duplicates.items()))


def describe(model, alias_map):
    layout = []
    matrices = ('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2')
    for index, block in enumerate(model.encoder.backbone.blocks):
        linears = {}
        for name in matrices:
            submodule = block.get_submodule(name)
            if isinstance(submodule, T.TiedLinear):
                key = f'encoder.backbone.blocks.{index}.{name}.shared_weight'
                linears[name] = dict(
                    kind='tied', shape=list(submodule.shared_weight.shape), bias=submodule.bias is not None,
                    weight=alias_map.get(key, key), rank=submodule.rank, scale=submodule.scale,
                )
            elif isinstance(submodule, nn.Linear):
                linears[name] = dict(kind='dense', shape=list(submodule.weight.shape), bias=submodule.bias is not None)
            else:
                raise TypeError(f'unsupported backbone matrix: {index}.{name}: {type(submodule)}')
        mlp = block.mlp
        composed = dict(kappa=mlp.kappa, keep_sha256=mlp.keep_sha256) if isinstance(mlp, T.ComposedMLP) else None
        layout.append(dict(linears=linears, composed=composed))
    return layout


def restore_layout(model, layout):
    if len(model.encoder.backbone.blocks) != len(layout):
        raise ValueError('backbone depth disagrees with package layout')
    shared = {}
    for block, entry in zip(model.encoder.backbone.blocks, layout):
        for name, spec in entry['linears'].items():
            parent, attribute = name.split('.')
            owner = getattr(block, parent)
            output_dim, input_dim = spec['shape']
            old = getattr(owner, attribute)
            if spec['kind'] == 'dense':
                if (list(old.weight.shape), old.bias is not None) == (spec['shape'], spec['bias']):
                    continue
                replacement = nn.Linear(input_dim, output_dim, bias=spec['bias'])
            elif spec['kind'] == 'tied':
                key = spec['weight']
                if key not in shared:
                    shared[key] = nn.Parameter(torch.empty(output_dim, input_dim))
                weight = shared[key]
                if list(weight.shape) != spec['shape']:
                    raise ValueError(f'incompatible shared weight shape: {key}')
                rank = spec['rank']
                bias = torch.empty(output_dim) if spec['bias'] else None
                factor_a = torch.empty(rank, input_dim) if rank else None
                factor_b = torch.empty(output_dim, rank) if rank else None
                replacement = T.TiedLinear(weight, bias, factor_a, factor_b)
                replacement.scale = spec['scale']
            else:
                raise ValueError(f'unsupported package matrix kind: {spec["kind"]}')
            setattr(owner, attribute, replacement)
        if entry['composed'] is not None:
            mlp = block.mlp
            block.mlp = T.ComposedMLP(mlp.fc1, mlp.act, mlp.fc2, mlp.drop, **entry['composed'])


def signature(value):
    array = np.ascontiguousarray(value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value)
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=hashlib.sha256(array.tobytes()).hexdigest())


def probe(model, tokens):
    from research_reset.models import moge_adapter as MA

    def forward(rgb, n):
        encoded = MA.encode(model, rgb.to(DEVICE), n)
        outputs = MA.decode(model, encoded)
        torch.mps.synchronize()
        return outputs, [encoded['base_h'], encoded['base_w']]

    def forward_signature(outputs):
        result = {}
        for name, value in outputs.items():
            if isinstance(value, torch.Tensor):
                if not torch.isfinite(value).all():
                    raise ValueError(f'non-finite output in {name}')
                result[name] = signature(value)
        return result

    synthetic = torch.linspace(0, 1, 3 * 56 * 70).reshape(1, 3, 56, 70)
    out, grid = forward(synthetic, 64)
    smoke = dict(input=signature(synthetic), tokens=64, grid=grid, outputs=forward_signature(out))
    del out
    frames = P.load_frames(MANIFEST, None, None, ['dev_select'])
    frame = next(frame for frame in frames if frame.id == FRAME_ID)
    rgb = HA.rgb_input(frame.path)
    out, grid = forward(rgb, tokens)
    real = dict(frame=frame.id, input=signature(rgb), tokens=tokens, grid=grid, outputs=forward_signature(out))
    readout = TE.readout(out, None)
    if not readout['valid'].any():
        raise ValueError('U readout has no valid depth')
    real['U'] = {k: signature(readout[k]) for k in ('depth', 'valid', 'valid_masked')}
    real['U_scalars'] = {k: readout[k] for k in ('focal', 'shift', 'log_scale')}
    return dict(synthetic=smoke, rgb_only=real)


def count(model):
    total = HA.count_params(model)
    if total != REFERENCE_TOTAL or total > PARAMETER_CAP:
        raise ValueError(f'diagnostic harness has {total} parameters; expected {REFERENCE_TOTAL}, cap {PARAMETER_CAP}')
    return total


@torch.no_grad()
def build(out, package, guard):
    from research_reset.models import moge_adapter as MA

    A.footprint(cap=A.DISK_CAP, extra=EXPORT_LIMIT, min_free=A.MIN_FREE)
    config = json.loads((EXPERIMENT / 'config.json').read_text())
    recorded = json.loads((EXPERIMENT / 'subjects' / HYB_TAG / 'subject.json').read_text())['identity']
    subject = next(text for text in config['subject'] if text == recorded['spec'])
    teacher = HA.load_teacher(DEVICE)
    model_config = teacher.harness_record['teacher']['config']
    sbb, ident = SF.build_hyb(teacher, SF.parse_subject(subject), int(config['tokens']), MANIFEST, 'mps', guard)
    for key in ('backbone_sha256', 'composed_sha256', 'stats_sha256', 'stats_ids_sha256', 'hyb_moments_sha256'):
        if ident[key] != recorded[key]:
            raise ValueError(f'frozen E028 identity mismatch: {key}, built {ident[key]}, expected {recorded[key]}')
    model = teacher.m
    model.encoder.backbone = sbb
    model.to(DEVICE).eval().requires_grad_(False)
    guard('factorized model built and moved to MPS')
    alias_map = aliases(model)
    if not any(name.endswith('.shared_weight') for name in alias_map):
        raise ValueError('build lost the shared backbone parameters')
    total = count(model)
    probes = probe(model, int(config['tokens']))
    guard('original probes complete')

    weights = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()
               if name not in alias_map}
    tensor_bytes = sum(t.numel() * t.element_size() for t in weights.values())
    partial = package.with_suffix('.pt.part')
    if package.exists():
        raise FileExistsError(package)
    with partial.open('xb') as f:
        torch.save(weights, CappedWriter(f, EXPORT_LIMIT))
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, package)
    A.footprint(cap=A.DISK_CAP, min_free=A.MIN_FREE)
    guard('factorized package saved')
    write_json(out / 'build.json', dict(
        status='complete', code_identity=IDENTITY, check_script_sha256=MA.sha256_file(Path(__file__)),
        config=model_config, layout=describe(model, alias_map), aliases=alias_map, probe=probes,
        params=total, backbone_params=HA.count_params(sbb), cap=PARAMETER_CAP,
        backbone_sha256=ident['backbone_sha256'], weights_bytes=package.stat().st_size,
        tensor_bytes=tensor_bytes, weights_sha256=MA.sha256_file(package),
        stats_ids_sha256=ident['stats_ids_sha256'], stats_sha256=ident['stats_sha256'],
        hyb_moments_sha256=ident['hyb_moments_sha256'], composed_sha256=ident['composed_sha256'],
        teacher_archive_sha256=teacher.harness_record['weights']['sha256'],
    ))


@torch.no_grad()
def reload(out, package, guard):
    from research_reset.models import moge_adapter as MA
    from research_reset.training import compat

    expected = json.loads((out / 'build.json').read_text())
    if expected['status'] != 'complete' or expected['code_identity'] != IDENTITY:
        raise ValueError('package manifest is not a completed build with the expected source identity')
    if package.is_symlink() or package.stat().st_size != expected['weights_bytes']:
        raise ValueError('package is a symlink or has the wrong size')
    if MA.sha256_file(package) != expected['weights_sha256']:
        raise ValueError('package SHA-256 does not match the build')
    guard('package verified')
    compat.install()
    MA.add_pinned_moge()
    from moge.model.v2 import MoGeModel

    # The local vendored constructor uses pretrained=False. No teacher checkpoint or fit is used on reload.
    model = MoGeModel(**expected['config'])
    restore_layout(model, expected['layout'])
    if aliases(model) != expected['aliases']:
        raise ValueError('fresh CPU topology did not reconstruct the saved shared parameters')
    weights = torch.load(package, map_location='cpu', weights_only=True, mmap=True)
    if set(weights) | set(expected['aliases']) != set(model.state_dict()) or set(weights) & set(expected['aliases']):
        raise ValueError('canonical and alias keys do not partition the expected model state')
    full_state = dict(weights)
    full_state.update({name: weights[key] for name, key in expected['aliases'].items()})
    model.load_state_dict(full_state, strict=True)
    del weights, full_state
    model.to(DEVICE).eval().requires_grad_(False)
    guard('reloaded model moved to MPS')
    reloaded = dict(status='complete', code_identity=IDENTITY, aliases_identical=aliases(model)==expected['aliases'],
                    weights_sha256=expected['weights_sha256'], params=count(model),
                    backbone_params=HA.count_params(model.encoder.backbone),
                    backbone_sha256=HA.backbone_digest(model.encoder.backbone), device=str(DEVICE),
                    probe=probe(model, int(expected['probe']['rgb_only']['tokens'])))
    reloaded['bit_identical_probe']=reloaded['probe']==expected['probe']
    if not (reloaded['aliases_identical'] and reloaded['backbone_sha256']==expected['backbone_sha256']
            and reloaded['bit_identical_probe']):
        reloaded['status']='mismatch'
    guard('reload probes complete')
    write_json(out / 'reload.json', reloaded)
    if reloaded['status'] != 'complete':
        raise ValueError('reload mismatch; see reload.json and build.json')


def main(argc: int, *argv: str) -> int:
    if argc != 4 or argv[1] not in ('build', 'reload'):
        raise SystemExit('usage: verify_hyb221_export.py {build|reload} <report-dir> <scratch-package.pt>')
    identity = TE.vodepth_digest()['combined']
    if identity != IDENTITY:
        raise ValueError(f'frozen code identity changed: {identity}')
    out, package = map(Path, argv[2:])
    if not package.parent.resolve(strict=True).is_relative_to(A.SCRATCH.resolve(strict=True)):
        raise ValueError('package must be inside campaign scratch')
    TE.prepare_env()
    if not torch.backends.mps.is_available():
        raise RuntimeError('expected MPS is unavailable')
    torch.set_num_threads(2)

    def timed_out(signum, frame):
        raise TimeoutError(f'{argv[1]} reached its wall-time limit')

    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(1200 if argv[1] == 'build' else 600)
    try:
        (build if argv[1]=='build' else reload)(out, package, make_guard())
    finally:
        signal.alarm(0)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
