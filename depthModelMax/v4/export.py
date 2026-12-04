"""Standalone export of the selected models (accuracy and efficiency winners).

An artifact directory contains everything needed to run single-image metric depth WITHOUT the repository, the teacher or
the training data: weights, the exact model config, ``gpsd_model.py`` + ``estimators.py`` (verbatim copies: they have no
other V4 imports), ``inference.py`` (CLI + importable ``load``), preprocessing / camera / unit specs, dependency versions,
licence + checkpoint provenance (SHA-256), development and held-out metrics, parameter count / latency / VRAM / FLOPs as
measured, reproducibility metadata and a minimal example. ``verify`` runs the artifact in a clean interpreter
(``python -I``) on a real image and checks agreement with the in-process prediction and that no teacher code was loaded.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import textwrap
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from . import registry
from .common import Paths, git_identity, now, sha256_file, write_json

V4 = Path(__file__).resolve().parent

INFERENCE_PY = '''\
"""Standalone single-image metric depth (meters). Unknown camera by default; known intrinsics optional.

    python inference.py IMAGE.(png|jpg|npy) [--fx F --fy F --cx C --cy C] [--out depth.npy] [--device cuda]

Input: RGB image. Output: float32 (H, W) planar depth in meters (0 = invalid). No ground truth, no teacher, no video.
"""
import argparse, json, sys, types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from estimators import build_adapter  # noqa: E402


def load(device="cuda"):
    cfg = json.loads((HERE / "config.json").read_text())
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    if cfg["kind"] == "gpsd":
        from moge.model.v2 import MoGeModel
        from gpsd_model import GPSDEstimator, GPSDStudent
        blob = torch.load(HERE / cfg["weights"], map_location="cpu", weights_only=False)
        base = MoGeModel(**blob["model_config"]).to(device)
        student = GPSDStudent(base, types.SimpleNamespace(**cfg["gpsd_spec"]))
        student.load_state_dict(blob["student_state"])
        return GPSDEstimator(student, device, num_tokens=cfg["num_tokens"], name=cfg["name"])
    repo = str(HERE) if cfg.get("repo_or_dir") == "." else cfg.get("repo_or_dir")
    return build_adapter(cfg["family"], device, checkpoint=HERE / cfg["weights"], version=cfg.get("version", ""),
                         repo_or_dir=repo, code_dir=cfg.get("code_dir"), **cfg.get("adapter_kwargs", {}))


def read_image(path):
    if path.suffix == ".npy":
        return np.load(path)
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))
    except ImportError:
        import cv2
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--fx", type=float); p.add_argument("--fy", type=float)
    p.add_argument("--cx", type=float); p.add_argument("--cy", type=float)
    p.add_argument("--out", type=Path); p.add_argument("--device", default="cuda")
    a = p.parse_args()
    est = load(a.device)
    img = read_image(a.image)
    K = (a.fx, a.fy or a.fx, a.cx if a.cx is not None else img.shape[1] / 2, a.cy if a.cy is not None else img.shape[0] / 2) if a.fx else None
    depth, valid, conf, meta = est.predict(img, K)
    if a.out:
        np.save(a.out, depth.cpu().numpy())
    print(json.dumps({"shape": list(depth.shape), "median_m": float(depth[valid].median()), "valid_fraction": float(valid.float().mean()),
                      "camera": meta["camera"], "teacher_loaded": "moge.model.v3" in sys.modules}))


if __name__ == "__main__":
    main()
'''

EXAMPLE_PY = '''\
"""Minimal example: python example.py IMAGE.png"""
import sys
from pathlib import Path
import numpy as np
from inference import load, read_image

est = load()
image = read_image(Path(sys.argv[1]))                 # (H, W, 3) uint8 RGB
depth, valid, confidence, meta = est.predict(image)   # unknown camera (default); pass intrinsics=(fx, fy, cx, cy) in pixels to use them
print("median depth (m):", float(depth[valid].median()), "| camera:", meta["camera"])
'''


def _versions() -> Dict[str, str]:
    out = {'python': platform.python_version(), 'platform': platform.platform()}
    for mod in ('torch', 'numpy', 'moge', 'huggingface_hub'):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, '__version__', 'unknown')
        except Exception:  # noqa: BLE001
            out[mod] = 'not installed'
    return out


def _metrics(ctx: Dict[str, Any], tag: str) -> Dict[str, Any]:
    dev = (ctx.get('dev') or {}).get(tag) or {}
    test = (ctx.get('tests') or {}).get(tag) or {}
    return {'development_validation': {k: dev.get(k) for k in ('score', 'abs_rel_by_domain')}, 'held_out_test': test.get('evals'),
            'held_out_primary': test.get('primary'), 'compute': test.get('profile') or dev.get('profile'),
            'notes': ['development-validation numbers selected the model; held-out numbers were measured once after the selection was frozen',
                      'internal reproduction of the standard protocols; not comparable with other protocols or leaderboards']}


def copy_checkpoint(source: Path, destination: Path) -> None:
    """Link the actual checkpoint contents, not a relative Hugging Face cache symlink."""
    resolved = Path(source).resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(f'checkpoint is not a file: {source}')
    try:
        os.link(resolved, destination)
    except OSError:
        shutil.copy(resolved, destination)


def export_candidate(P: Paths, tag: str, role: str, ctx: Dict[str, Any], device: Any) -> Dict[str, Any]:
    import torch
    if tag in registry.REGISTRY or tag in ('A0', 'A0S'):
        registry.require_enabled({'A0': 'moge2_vitb_normal', 'A0S': 'moge2_vits_normal'}.get(tag, tag))
    elif tag == 'A7':
        raise ValueError('A7: EXCLUDED by the initial campaign model scope')
    from .storage import require_space
    require_space(P.exports, 5 * 2**30)
    final = P.exports / f'{role}_{tag}'
    if final.exists():
        raise FileExistsError(f'{final} already exists; refusing to overwrite an existing export')
    out = P.exports / f'.{role}_{tag}.staging-{uuid.uuid4().hex}'
    out.mkdir(parents=True)
    shutil.copy(V4 / 'estimators.py', out / 'estimators.py')
    (out / 'inference.py').write_text(INFERENCE_PY)
    (out / 'example.py').write_text(EXAMPLE_PY)
    prov: Dict[str, Any] = {'exported': now(), 'role': role, 'git': git_identity(), 'versions': _versions()}
    if tag in registry.REGISTRY or tag in ('A0', 'A0S'):
        rid = {'A0': 'moge2_vitb_normal', 'A0S': 'moge2_vits_normal'}.get(tag, tag)
        spec = registry.get(rid)
        st = registry.verify(rid, P.hf)
        if not st.ok:
            raise RuntimeError(f'{rid}: {st.reason}')
        dst = out / spec.hf_file
        copy_checkpoint(Path(st.path), dst)
        cfg: Dict[str, Any] = {'kind': 'pretrained', 'name': rid, 'family': spec.family, 'version': spec.version, 'weights': spec.hf_file}
        if spec.family == 'metric3d':
            raise NotImplementedError('Metric3D v2 needs its third-party code tree and intrinsics: not exported (it cannot be an unknown-camera winner)')
        if spec.family in ('da3', 'unidepth'):
            for extra in spec.hf_extra:                      # config.json next to the weights: the artifact is its own local "repo"
                shutil.copy(Path(st.path).parent / extra, out / extra)
            cfg['repo_or_dir'] = '.'
        if spec.family == 'moge':
            cfg['adapter_kwargs'] = {'num_tokens': 1800} if tag in ('A0', 'A0S') else {}
        prov['pretrained'] = {**spec.to_dict(), 'verified': st.to_dict()}
        prov['training'] = 'none: official pretrained checkpoint, unmodified'
        prov['depends_on_teacher'] = False
        nparams = None
    else:
        from . import bench, config as C
        c = ctx['candidates'][tag]
        cfg_obj = C.load_frozen(Path(c['config_path']))
        est, meta = bench.load_student(P, cfg_obj, Path(c['best_ckpt']), device)
        base_ck = torch.load(registry.local_checkpoint(cfg_obj.model.student, P.hf), map_location='cpu', weights_only=True)
        state = {k: v.detach().cpu() for k, v in est.student.state_dict().items()}
        torch.save({'student_state': state, 'model_config': base_ck['model_config'], 'config_digest': cfg_obj.digest()}, out / 'model.pt')
        cfg = {'kind': 'gpsd', 'name': tag, 'weights': 'model.pt', 'gpsd_spec': asdict(cfg_obj.model), 'num_tokens': cfg_obj.train.tokens_eval}
        shutil.copy(V4 / 'gpsd.py', out / 'gpsd_model.py')
        nparams = sum(p.numel() for p in est.student.parameters())
        base_spec = registry.get(cfg_obj.model.student)
        prov['pretrained_initialisation'] = {**base_spec.to_dict(), 'verified': meta.get('pretrained')}
        prov['training'] = {'candidate': cfg_obj.to_dict(), 'digest': cfg_obj.digest(), 'checkpoint': str(c['best_ckpt']),
                            'checkpoint_sha256': sha256_file(Path(c['best_ckpt'])), 'parent': (ctx.get('parents') or {}).get(tag),
                            'teacher_used_for_training_only': cfg_obj.teacher,
                            'teacher_license': registry.get(cfg_obj.teacher).license if cfg_obj.teacher else None,
                            'training_data': 'NYU Depth V2 (CC BY-NC-SA 3.0 conversion), DIODE (MIT), Hypersim (CC BY-SA 3.0), Virtual KITTI 2 (CC BY-NC-SA 3.0)'}
        prov['depends_on_teacher'] = False
        prov['license_note'] = ('derived from MoGe-2 (MIT) and distilled from a teacher; trained on datasets with non-commercial / share-alike '
                                'terms: review them before any commercial use')
        del est
        torch.cuda.empty_cache()
    write_json(out / 'config.json', cfg)
    write_json(out / 'preprocessing.json', {'input': 'RGB image; float tensor (3,H,W) in [0,1] or numpy (H,W,3) uint8', 'resize': 'internal (model-specific; see config)',
                                            'output_resolution': 'same as the input image', 'padding': 'none by the caller'})
    write_json(out / 'camera.json', {'default': 'unknown camera (no intrinsics needed)', 'optional_intrinsics': '(fx, fy, cx, cy) in pixels of the SAME image passed to predict',
                                     'never_invented': 'no focal length is ever guessed; models that require K raise IntrinsicsRequired'})
    write_json(out / 'units.json', {'depth': 'meters', 'kind': 'planar z-depth (camera coordinates, OpenCV)', 'invalid': '0 (see the valid mask)'})
    write_json(out / 'requirements.json', prov['versions'])
    write_json(out / 'PROVENANCE.json', prov)
    write_json(out / 'metrics.json', {**_metrics(ctx, tag), 'parameters': nparams})
    write_json(out / 'reproducibility.json', {'git': prov['git'], 'versions': prov['versions'], 'seeds': {'train': 0}, 'config_digest': cfg.get('config_digest'),
                                              'campaign': ctx.get('campaign')})
    (out / 'README.md').write_text(textwrap.dedent(f'''\
        # {tag} ({role} winner)

        Single-image metric depth in meters. `python inference.py IMAGE.png` (unknown camera) or add `--fx .. --cx ..`.
        See PROVENANCE.json (checkpoint hashes, licences), metrics.json (development + held-out, one shot), config.json.
        This is an internal evaluation; no improvement over the baselines is claimed beyond metrics.json.
        '''))
    verification = verify(out, P, tag, device, ctx)
    if not verification.get('passed'):
        raise RuntimeError(f'export verification failed; staging artifact retained at {out}: {verification}')
    from .integrity import export_file_hash, export_is_verified
    files = {p.relative_to(out).as_posix(): export_file_hash(p) for p in sorted(out.rglob('*')) if p.is_file()}
    write_json(out / 'artifact_manifest.json', {'schema': 1, 'files': files})
    if not export_is_verified(out):
        raise RuntimeError(f'export manifest verification failed; staging artifact retained at {out}')
    if final.exists():
        raise FileExistsError(f'{final} appeared during export; staging artifact retained at {out}')
    out.rename(final)
    res = {'tag': tag, 'role': role, 'path': str(final), 'bytes': sum(f.stat().st_size for f in final.rglob('*') if f.is_file()),
           'verify': verification}
    return res


def verify(out: Path, P: Paths, tag: str, device: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Run the artifact in a clean interpreter on a real dev image; compare with the in-process model."""
    import numpy as np
    import torch
    from . import bench, config as C
    from .config import DataSpec
    from .datasets import dev_sets
    es = [e for e in dev_sets(P.data, DataSpec()) if e.score_key == 'nyu'][0]
    rgb_arr, _ = es.open()
    img = np.asarray(rgb_arr[int(es.rows[0])])
    cfg = json.loads((out / 'config.json').read_text())
    required = ['config.json', 'inference.py', 'estimators.py', cfg['weights'], 'units.json', 'camera.json', 'PROVENANCE.json']
    if cfg['kind'] == 'gpsd':
        required.append('gpsd_model.py')
    missing = [p for p in required if not (out / p).is_file() or (out / p).stat().st_size == 0]
    if missing:
        return {'passed': False, 'reason': f'missing or empty artifact files: {missing}'}
    if tag in registry.REGISTRY or tag in ('A0', 'A0S'):
        rid = {'A0': 'moge2_vitb_normal', 'A0S': 'moge2_vits_normal'}.get(tag, tag)
        ld = bench.load_candidate(P, rid, device, **({'num_tokens': 1800} if tag in ('A0', 'A0S') else {}))
        if not ld.ok:
            return {'passed': False, 'reason': f'reference model failed to load: {ld.exclusion}'}
        reference_est = ld.estimator
    else:
        candidate = ctx['candidates'][tag]
        c = C.load_frozen(Path(candidate['config_path']))
        reference_est, _ = bench.load_student(P, c, Path(candidate['best_ckpt']), device)
    needs_k = tag in registry.REGISTRY and registry.get(tag).requires_intrinsics
    K = es.intrinsics() if needs_k else None
    if needs_k and K is None:
        return {'passed': False, 'reason': 'required camera intrinsics unavailable for export verification'}
    reference = reference_est.predict(img, K)
    ref_depth = reference.depth.detach().float().cpu().numpy()
    ref_valid = reference.valid.detach().cpu().numpy()
    del reference_est, reference
    if 'ld' in locals():
        del ld
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    np.save(out / '_verify_input.npy', img)
    cmd = [str(P.python) if P.python.exists() else sys.executable, '-I', str(out / 'inference.py'), str(out / '_verify_input.npy'), '--out', str(out / '_verify_depth.npy')]
    kind = json.loads((out / 'config.json').read_text()).get('kind')
    if needs_k and K:
        fx, fy, cx, cy = K
        cmd += ['--fx', str(fx), '--fy', str(fy), '--cx', str(cx), '--cy', str(cy)]
    env = {'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': str(Path.home()), 'HF_HOME': str(P.hf), 'HF_HUB_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': __import__('os').environ.get('CUDA_VISIBLE_DEVICES', '0')}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    res: Dict[str, Any] = {'returncode': p.returncode, 'stdout': p.stdout[-600:], 'stderr': p.stderr[-600:]}
    if p.returncode == 0:
        info = json.loads(p.stdout.strip().splitlines()[-1])
        depth = np.load(out / '_verify_depth.npy')
        shape_ok = list(depth.shape) == list(img.shape[:2]) == list(ref_depth.shape)
        finite = bool(np.isfinite(depth).all() and np.isfinite(ref_depth).all())
        mask_ok = bool(shape_ok and np.array_equal(depth > 0, ref_valid) and ref_valid.any())
        parity = bool(shape_ok and finite and mask_ok and np.allclose(depth, ref_depth, rtol=2e-3, atol=1e-3))
        res.update(shape_ok=shape_ok, finite=finite, valid_mask_matches=mask_ok, reference_parity=parity,
                   tolerance={'rtol': 2e-3, 'atol_m': 1e-3}, declared_unit='meters (physical scale requires independent validation)',
                   teacher_loaded=info['teacher_loaded'], clean_process=True, median_m=info['median_m'])
        # a pretrained winner may itself BE the teacher model (MoGe-3): the 'no teacher loaded' check only applies to distilled students
        res['passed'] = bool(parity and (kind == 'pretrained' or not info['teacher_loaded']))
    else:
        res['passed'] = False
    for f in ('_verify_input.npy', '_verify_depth.npy'):
        (out / f).unlink(missing_ok=True) if sys.version_info >= (3, 8) else None
    write_json(out / 'verification.json', res)
    return res
