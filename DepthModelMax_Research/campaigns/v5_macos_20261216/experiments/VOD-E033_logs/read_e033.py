"""VOD-E033 (Amendment 33) reader: HYB221 from its frozen tensor package, plus the ViT-L / ViT-B control rows.

Modes
  g33b  OUT_DIR                 read S (default split dev_select) on the existing dev manifest, for the G33b identity
                                gate against the E024 row (compare afterwards with VOD-A26merge_logs/rows_eq.py).
  conf  OUT_DIR NEW_MANIFEST    read R (vitl), B (vitb) and S on the fresh cohort with splits='train'.

S is never rebuilt: the package is checked against build.json (size, sha256), the topology is restored exactly as
session_reports/hyb221_export_check/verify_hyb221_export.py does, the state is loaded strictly (weights_only), and the
backbone digest must equal the E024 row's (G33a) before any frame is read. Only S's backbone is injected into the
teacher (read_backbone); the package's neck and heads are checked equal to the teacher's (descriptive record).
"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path('/Users/Shared/Code/Projects/VisualOdometry')
CAMPAIGN = ROOT / 'DepthModelMax_Research/campaigns/v5_macos_20261216'
EXPORT = CAMPAIGN / 'session_reports/hyb221_export_check'
PACKAGE = ROOT / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/exports/HYB221_opencheck_20261225/hyb221.pt'
OLD_MANIFEST = ROOT / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl'
BACKBONE_SHA = '13b3f2688ee528382194c60b1d0fd984818c563230b3cb7e07a3df1f9cfddda2'
PACKAGE_SHA = 'd4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa'
LABEL = 'hyb221pkg'


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def load_student(teacher):
    """The HYB221 MoGe model from the package (CPU), its backbone moved to the teacher's device. G33a inside."""
    from research_reset.vodepth import harness as HA
    from research_reset.models import moge_adapter as MA
    from research_reset.training import compat
    spec = importlib.util.spec_from_file_location('hyb221_export', EXPORT / 'verify_hyb221_export.py')
    VX = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(VX)
    expected = json.loads((EXPORT / 'build.json').read_text())
    if expected['status'] != 'complete' or expected['weights_sha256'] != PACKAGE_SHA:
        raise ValueError('build.json is not the completed HYB221 build')
    if PACKAGE.is_symlink() or PACKAGE.stat().st_size != expected['weights_bytes']:
        raise ValueError('package is a symlink or has the wrong size')
    got = sha256_file(PACKAGE)
    if got != PACKAGE_SHA:
        raise ValueError(f'package sha256 {got} != {PACKAGE_SHA}')
    compat.install()
    MA.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    model = MoGeModel(**expected['config'])
    VX.restore_layout(model, expected['layout'])
    if VX.aliases(model) != expected['aliases']:
        raise ValueError('topology did not reconstruct the saved shared parameters')
    weights = torch.load(PACKAGE, map_location='cpu', weights_only=True, mmap=True)
    full = dict(weights)
    full.update({n: weights[k] for n, k in expected['aliases'].items()})
    model.load_state_dict(full, strict=True)
    del weights, full
    model.eval().requires_grad_(False)
    bb = model.encoder.backbone
    digest = HA.backbone_digest(bb)
    rec = dict(package=str(PACKAGE), package_sha256=got, backbone_sha256=digest,
               backbone_params=HA.count_params(bb), total_params=HA.count_params(model),
               g33a=digest == BACKBONE_SHA)
    # descriptive: the package's neck and heads equal the teacher's (the diagnostic model keeps them)
    names = HA.head_param_names(teacher.m)
    own = dict(teacher.m.named_parameters())
    pk = dict(model.named_parameters())
    rec['heads_equal_teacher'] = all(torch.equal(own[n].detach().cpu(), pk[n].detach().cpu()) for n in names)
    if not rec['g33a']:
        raise ValueError(f'G33a FAILED: backbone digest {digest} != {BACKBONE_SHA}')
    dev = next(teacher.m.parameters()).device
    bb = bb.to(dev).eval().requires_grad_(False)
    del model
    return bb, rec


def main(argc: int, *argv: str) -> int:
    if argc < 3 or argv[1] not in ('g33b', 'conf') or (argv[1] == 'conf' and argc != 4):
        print(__doc__)
        return 2
    from research_reset.vodepth import assets as A
    mode, out = argv[1], Path(argv[2])
    config = dict(amendment=33, mode=mode, out=str(out), manifest=str(OLD_MANIFEST if mode == 'g33b' else argv[3]),
                  package=str(PACKAGE), package_sha256=PACKAGE_SHA, backbone_sha256=BACKBONE_SHA, label=LABEL,
                  tokens=1200, device='mps', script_sha256=sha256_file(Path(__file__)))
    with A.Experiment(out, list(argv), config) as exp:
        exp.rc = run(mode, out, argv)
    return exp.rc


def run(mode, out, argv) -> int:
    from research_reset.vodepth import harness as HA
    torch.set_num_threads(2)
    log(f'code identity {HA.code_identity()}')
    teacher = HA.load_teacher('mps')
    bb, rec = load_student(teacher)
    rec.update(mode=mode, code_identity=HA.code_identity(), t=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (out / f'student_{mode}.json').write_text(json.dumps(rec, indent=1))
    log(f'G33a passed: {rec}')
    results = {}
    if mode == 'g33b':
        r = HA.read_backbone(bb, teacher=teacher, label=LABEL, out_dir=out, manifest=OLD_MANIFEST, device='mps')
        results[LABEL] = r
        log(f'S dev read: {r["status"]} n_ok={r["n_ok"]}')
    else:
        manifest = Path(argv[3])
        for key in ('vitl', 'vitb'):
            # vitl: the loaded teacher object (backbone unmodified, checked); vitb: teacher_eval loads the pinned weights
            r = HA.read_control(key, out_dir=out, manifest=manifest, device='mps', splits='train',
                                teacher=teacher if key == 'vitl' else None)
            results[key] = r
            log(f'control {key}: {r["status"]} n_ok={r["n_ok"]}')
        r = HA.read_backbone(bb, teacher=teacher, label=LABEL, out_dir=out, manifest=manifest, device='mps',
                             splits='train')
        results[LABEL] = r
        log(f'S conf read: {r["status"]} n_ok={r["n_ok"]}')
    (out / f'reads_{mode}.json').write_text(json.dumps(results, indent=1, default=str))
    bad = [k for k, v in results.items() if v.get('status') != 'complete']
    if bad:
        log(f'rows not complete: {bad}')
        return 3
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
