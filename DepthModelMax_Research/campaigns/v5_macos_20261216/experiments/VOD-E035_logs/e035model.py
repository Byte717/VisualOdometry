"""VOD-E035: models and predictions.  Teacher, H0 (HYB221 from its frozen package), the SW build (vodepth's own HYB
build with another composed file), knock-in variants, teacher-relative comparison, and the saved tensors of an arm.

All forwards are MPS fp32, batch 1, through the evaluated path (harness.encode, moge_adapter.decode,
teacher_eval.readout).  Only RGB is read here."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

import e035lib as L

DEVICE = 'mps'
KEY_PREFIX = 'encoder.backbone.'


def setup(P):
    """Imports, threads and the teacher; the code identity is asserted before anything is loaded."""
    L.use_repo(P.repo)
    L.assert_identity()
    if not torch.backends.mps.is_available():
        raise L.Hold('MPS is not available (the registered device)')
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    from research_reset.vodepth import harness as HA
    teacher = HA.load_teacher(DEVICE)
    if P.smoke:         # temporary files of a smoke test stay out of the campaign scratch
        import os
        import tempfile
        tmp = P.logs / 'tmp'
        tmp.mkdir(parents=True, exist_ok=True)
        os.environ['TMPDIR'], tempfile.tempdir = str(tmp), None
    return teacher


def teacher_unchanged(teacher) -> None:
    from research_reset.vodepth import harness as HA
    if HA.backbone_digest(HA.teacher_backbone(teacher)) != teacher.harness_record['backbone_sha256']:
        raise L.CheckFailed('the teacher backbone changed')


def _export_module(P):
    L.check_sha(P.export_check / 'verify_hyb221_export.py', L.VERIFY_SHA)
    L.check_sha(P.export_check / 'build.json', L.BUILD_SHA)
    spec = importlib.util.spec_from_file_location('hyb221_export', P.export_check / 'verify_hyb221_export.py')
    VX = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(VX)
    return VX, L.read_json(P.export_check / 'build.json')


def check_package(P) -> None:
    p = P.package
    if p.is_symlink() or not p.is_file() or p.stat().st_size != L.PACKAGE_BYTES:
        raise L.CheckFailed(f'package {p} is missing, a symlink or has the wrong size')
    L.check_sha(p, L.PACKAGE_SHA)


def empty_model(P, VX, expected, layout, aliases):
    """A MoGe-2 module with `layout`'s tied and composed blocks; its values are meaningless until loaded."""
    from research_reset.models import moge_adapter as MA
    from research_reset.training import compat
    compat.install()
    MA.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    model = MoGeModel(**expected['config'])
    VX.restore_layout(model, layout)
    if VX.aliases(model) != aliases:
        raise L.CheckFailed('topology did not reconstruct the saved shared parameters')
    return model


def load_h0(P, teacher):
    """HYB221 from its frozen tensor package (the E034 loader): strict load, shared parameters kept shared, digest."""
    from research_reset.vodepth import harness as HA
    VX, expected = _export_module(P)
    check_package(P)
    model = empty_model(P, VX, expected, expected['layout'], expected['aliases'])
    weights = torch.load(P.package, map_location='cpu', weights_only=True, mmap=True)
    full = dict(weights)
    full.update({n: weights[k] for n, k in expected['aliases'].items()})
    model.load_state_dict(full, strict=True)        # copies into the model's own memory (never assign=True)
    del weights, full
    model.eval().requires_grad_(False)
    own, pk = dict(teacher.m.named_parameters()), dict(model.named_parameters())
    if not all(torch.equal(own[n].cpu(), pk[n]) for n in HA.head_param_names(teacher.m)):
        raise L.CheckFailed('the package heads are not the teacher heads')
    bb = model.encoder.backbone
    digest, n = HA.backbone_digest(bb), HA.count_params(bb)
    if digest != L.H0_DIGEST or n != L.H0_BACKBONE_PARAMS:
        raise L.CheckFailed(f'H0 backbone digest {digest} / {n} parameters are not the frozen ones')
    del model, own, pk
    return bb.to(DEVICE).eval().requires_grad_(False)


def build_hyb(P, teacher, composed: Path, guard):
    """vodepth's HYB221 construction (same 48 statistics frames, block-0 splice, heads) with `composed`'s allocation."""
    from research_reset.vodepth import harness as HA, p1, scalefit as SF
    X = P.wridge_plan
    p1.free(torch.device(DEVICE))
    s = SF.parse_subject(f'tied:{X}:ps:mlp={composed}:wplan={X}:wname=Wobs-global+ridge:wblocks=0')
    guard('before HYB build', force=True)
    guard.headroom('before HYB build', L.BUILD_BYTES)
    with guard.watch('HYB build'):
        bb, ident = SF.build_hyb(teacher, s, L.TOKENS, P.native, DEVICE, lambda where: guard(where, force=True))
    bb = bb.to(DEVICE).eval().requires_grad_(False)
    heads = sum(dict(teacher.m.named_parameters())[n].numel() for n in HA.head_param_names(teacher.m))
    n = HA.count_params(bb)
    if n > L.H0_BACKBONE_PARAMS or n + heads > L.TOTAL_CAP:
        raise L.CheckFailed(f'build has {n} backbone and {n + heads} complete parameters (H0 {L.H0_BACKBONE_PARAMS}, '
                            f'cap {L.TOTAL_CAP})')
    teacher_unchanged(teacher)
    return bb, dict(backbone_sha256=ident['backbone_sha256'], backbone_params=n, total_params=n + heads,
                    label=ident['harness_label'], stats_ids_sha256=ident['stats_ids_sha256'],
                    composed_sha256=ident['composed_sha256'], deviations=ident['deviations'])


def describe(P, teacher, bb) -> tuple:
    """(layout, aliases) of the teacher with `bb` as its backbone, as the export check records them."""
    VX, _ = _export_module(P)
    with student_in(teacher, bb):
        aliases = VX.aliases(teacher.m)
        return VX.describe(teacher.m, aliases), aliases


def sw_model(P, teacher, composed: Path, guard, store):
    """build_hyb, or the same model from the resume file of an earlier attempt (checked by the backbone digest)."""
    from research_reset.vodepth import harness as HA
    got = store.load('sw')
    if got is None:
        bb, rec = build_hyb(P, teacher, composed, guard)
        layout, aliases = describe(P, teacher, bb)
        weights = {k: v for k, v in state_cpu(bb).items() if KEY_PREFIX + k not in aliases}
        store.save('sw', dict(weights=weights, layout=json.dumps(layout), aliases=json.dumps(aliases),
                              record=json.dumps(rec)), sum(4 * v.numel() for v in weights.values()))
        return bb, rec
    VX, expected = _export_module(P)
    rec, aliases = json.loads(got['record']), json.loads(got['aliases'])
    bb = empty_model(P, VX, expected, json.loads(got['layout']), aliases).encoder.backbone
    n = len(KEY_PREFIX)
    bb.load_state_dict({**got['weights'], **{k[n:]: got['weights'][v[n:]] for k, v in aliases.items()
                                             if k.startswith(KEY_PREFIX)}}, strict=True)
    bb = bb.to(DEVICE).eval().requires_grad_(False)
    if HA.backbone_digest(bb) != rec['backbone_sha256'] or HA.count_params(bb) != rec['backbone_params']:
        raise L.CheckFailed('the SW resume file does not give the model that was built')
    L.log('SW build taken from the resume file, digest checked')
    return bb, rec


# ------------------------------------------------------------------------------------------------ prediction
def rgb(frame) -> torch.Tensor:
    from research_reset.vodepth import harness as HA
    return HA.rgb_input(Path(frame['path'])).to(DEVICE)


def predict(teacher, x) -> dict:
    """The U readout of the teacher object as it stands (possibly with swapped blocks or backbone)."""
    from research_reset.models import moge_adapter as MA
    from research_reset.vodepth import harness as HA, teacher_eval as TE
    return TE.readout(MA.decode(teacher.m, HA.encode(teacher.m, x, L.TOKENS)), None)


@contextlib.contextmanager
def student_in(teacher, bb):
    """teacher.m with `bb` as its backbone (as harness.read_backbone does); restored on exit."""
    old = teacher.m.encoder.backbone
    teacher.m.encoder.backbone = bb
    try:
        yield teacher
    finally:
        teacher.m.encoder.backbone = old


def mixed_block(tb, sb, attn: bool, mlp: bool):
    """The teacher block with the student's attention part (norm1, attn, ls1) and / or MLP part (norm2, mlp, ls2)."""
    m = copy.copy(tb)
    m._modules = dict(tb._modules)
    for n in (('norm1', 'attn', 'ls1') if attn else ()) + (('norm2', 'mlp', 'ls2') if mlp else ()):
        m._modules[n] = sb._modules[n]
    return m


def variants() -> dict:
    """name -> (blocks with student attention, blocks with student MLP); the registered 23 knock-in sets."""
    every = frozenset(range(24))
    v = {'none': (frozenset(), frozenset()), 'all': (every, every), 'allattn': (every, frozenset()),
         'allmlp': (frozenset(), every), 'b0': (frozenset({0}), frozenset({0}))}
    for p in L.PAIRS:
        b = frozenset(int(k) for k in p.split('-'))
        v['attn' + p] = (b, frozenset())
        v['mlp' + p] = (frozenset(), b)
    return v


def compare(rt: dict, rs: dict) -> dict:
    """Variance of 100 ln(D_variant / D_teacher) on mutually valid pixels (teacher mask applied), and the log-scale and
    focal differences, all in lp."""
    m = rt['valid_masked'] & rs['valid']
    n = int(m.sum())
    if n < 50:
        raise L.CheckFailed(f'only {n} mutually valid pixels')
    d = 100 * np.log(rs['depth'][m].astype(np.float64) / rt['depth'][m].astype(np.float64))
    if not np.isfinite(d).all():
        raise L.CheckFailed('non-finite depth ratio')
    return dict(n=n, var=float(d.var()), median=float(np.median(d)), dls=100 * (rs['log_scale'] - rt['log_scale']),
                dfocal=100 * float(np.log(rs['focal'] / rt['focal'])))


def save_prediction(path: Path, r: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, depth=r['depth'].astype(np.float32), valid=np.packbits(r['valid']), shape=np.array(r['valid'].shape),
             focal=r['focal'], log_scale=r['log_scale'])
    tmp.replace(path)
    return L.sha256_file(path)


def load_prediction(path: Path) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(int(v) for v in z['shape'])
        return z['depth'].astype(np.float64), np.unpackbits(z['valid'], count=shape[0] * shape[1]).reshape(shape) > 0


# ------------------------------------------------------------------------------------------------ saved tensors
def state_cpu(bb) -> dict:
    return {k: v.detach().cpu().contiguous().clone() for k, v in bb.state_dict().items()}


def state_dict_digest(state: dict) -> str:
    """harness.backbone_digest over a plain CPU state dict."""
    h = hashlib.sha256()
    for name, t in sorted(state.items()):
        h.update(f'{name}:{list(t.shape)}:{t.dtype}\n'.encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def from_files(package: dict, tensors: dict, m: dict) -> dict:
    """The arm's backbone state as map.json['use'] describes it."""
    return {k: tensors[m['changed_keys'][k]] if k in m['changed_keys'] else package[m['package_keys'][k]]
            for k in m['all_keys']}


def saved_arm_ok(P, saved: dict) -> bool:
    """Whether the saved primary is still the one recorded in final_arms.json."""
    return all((P.export / n).is_file() and L.sha256_file(P.export / n) == saved[k]
               for n, k in (('tensors.pt', 'tensors_sha256'), ('map.json', 'map_sha256')))


def save_arm(P, teacher, bb, h0_state: dict, meta: dict, guard) -> dict:
    """The primary arm's tensors that differ from H0 (each shared tensor once) and the map needed to use them.  The
    package file plus these files reproduce the arm's backbone digest, checked from the files before returning."""
    from research_reset.vodepth import harness as HA
    _, expected = _export_module(P)
    P.export.mkdir(parents=True, exist_ok=True)
    pre = KEY_PREFIX
    layout, aliases = describe(P, teacher, bb)
    alias = {k[len(pre):]: v[len(pre):] for k, v in aliases.items() if k.startswith(pre)}
    state = state_cpu(bb)
    changed = [k for k, v in state.items()
               if k not in h0_state or v.shape != h0_state[k].shape or not torch.equal(v, h0_state[k])]
    tensors = {alias.get(k, k): state[alias.get(k, k)] for k in changed}
    guard('save primary', extra=sum(t.numel() * 4 for t in tensors.values()), force=True)
    tmp = P.export / 'tensors.pt.tmp'
    torch.save(tensors, tmp)
    tmp.replace(P.export / 'tensors.pt')
    digest = HA.backbone_digest(bb)
    doc = dict(meta, smoke=P.smoke, backbone_sha256=digest, package_sha256=L.PACKAGE_SHA, key_prefix=pre,
               changed_keys={k: alias.get(k, k) for k in changed}, aliases=alias, layout=layout,
               all_keys=sorted(state), removed_keys=sorted(set(h0_state) - set(state)),
               tensors_sha256=L.sha256_file(P.export / 'tensors.pt'),
               package_keys={k: expected['aliases'].get(pre + k, pre + k) for k in sorted(state) if k not in changed},
               use='state[k] = tensors[changed_keys[k]] if k in changed_keys else package[package_keys[k]]; the package '
                   'holds each shared tensor under one name only, which package_keys gives',
               note='raw O3 weights; before any export, heal or fp16 use apply the exact rescale of Amendment 35 section 8')
    L.write_json(P.export / 'map.json', doc)
    back = torch.load(P.export / 'tensors.pt', map_location='cpu', weights_only=True)
    m = json.loads((P.export / 'map.json').read_text())
    package = torch.load(P.package, map_location='cpu', weights_only=True, mmap=True)
    if state_dict_digest(from_files(package, back, m)) != digest:
        raise L.CheckFailed('the saved primary tensors do not reproduce the arm')
    return dict(path=str(P.export), tensors=len(tensors), changed_keys=len(changed), backbone_sha256=digest,
                bytes=(P.export / 'tensors.pt').stat().st_size, tensors_sha256=doc['tensors_sha256'],
                map_sha256=L.sha256_file(P.export / 'map.json'))
