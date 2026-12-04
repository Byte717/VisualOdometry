"""Pretrained candidate registry: exact checkpoints, licences, conventions, hashes. Pure Python (no torch).

Facts recorded here were read from the official sources on 2026-11-17 (Hugging Face API ``lfs.sha256`` / ``sha``,
repository READMEs and source). They are *claims to verify on the workstation*: ``verify`` hashes the local file and
the benchmark/preflight loads it and runs one forward pass. A candidate that cannot be loaded or verified is excluded
with an explicit reason (``Status``), never silently replaced.

The adapter conventions below are repository claims, not verified facts. Exact installed upstream source and
known-scale forward passes must be inspected on Lambda. DA3 is blocked until its actual depth convention is known.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .common import sha256_file

CAMERA = ('optional', 'required', 'estimated')   # optional: works without K and uses K if given; required: needs K
OUTPUTS = ('metric_depth', 'canonical_depth', 'inverse_depth', 'disparity', 'point_map')


@dataclass(frozen=True)
class CandidateSpec:
    id: str
    name: str
    family: str                       # moge | da3 | unidepth | metric3d
    role: str
    version: str
    source_url: str                   # official model page
    code_url: str
    code_commit: str                  # official repository HEAD seen on 2026-11-17 (pin for reproducibility)
    hf_repo: str
    hf_file: str
    hf_revision: str                  # HF commit of the model repository when the hash was read
    sha256: str
    size_bytes: int
    license: str
    code_license: str
    params_documented: str
    architecture: str
    camera: str                       # optional | required
    unknown_camera: str               # the officially supported unknown-camera procedure ('' when K is required)
    output: str                       # one of OUTPUTS: what the raw model output is
    unit: str                         # exact unit convention of the raw output
    native_resolution: str
    preprocessing: str
    output_resolution: str
    camera_normalization: str
    module: str                       # importable module that provides the model code
    pip_hint: str
    gt_free_inference: bool = True    # inference never reads ground-truth depth
    hf_extra: Tuple[str, ...] = ()    # small companion files the official loader needs (config.json)
    active: bool = True
    notes: str = ''

    def to_dict(self) -> Dict:
        return asdict(self)

    @property
    def requires_intrinsics(self) -> bool:
        return self.camera == 'required'


def _moge(id: str, name: str, repo: str, role: str, sha: str, size: int, rev: str, params: str, version: str,
          module: str = 'moge') -> CandidateSpec:
    v3 = version == 'MoGe-3'
    return CandidateSpec(
        id=id, name=name, family='moge', role=role, version=version,
        source_url=f'https://huggingface.co/{repo}', code_url='https://github.com/microsoft/MoGe',
        code_commit='74fbce054ebed49800de42d0ad0e83495065719a', hf_repo=repo, hf_file='model.pt', hf_revision=rev,
        sha256=sha, size_bytes=size, license='MIT (model card)', code_license='MIT (DINOv2 modules: Apache-2.0)',
        params_documented=params,
        architecture=('DINOv2 encoder + conv-stack neck + points/normal/mask heads + metric-scale MLP on the class token'
                      + ('; self-guided sparse volumetric refiner (FlexGEMM/Triton), 3 refinement steps' if v3 else '')),
        camera='optional', unknown_camera='focal and z-shift recovered from the predicted point map (official default)',
        output='metric_depth', unit='meters; planar z-depth in OpenCV camera coordinates; invalid = inf (mask)',
        native_resolution='any aspect 2:1..1:2; ViT base token grid chosen from num_tokens (resolution_level 9 default)',
        preprocessing='RGB float32 in [0, 1], (3, H, W); internal resize to the token grid; no mean/std in the caller',
        output_resolution='same as the input image',
        camera_normalization='none: affine points + shift; metric scale from the class token; optional fov_x in degrees',
        module=module,
        pip_hint='pip install "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" '
                 '(MoGe-3 also needs flex-gemm/Triton: Linux only)')


REGISTRY: Dict[str, CandidateSpec] = {c.id: c for c in [
    _moge('moge3_vitl', 'MoGe-3 ViT-L', 'Ruicheng/moge-3-vitl', 'teacher and accuracy baseline',
          '9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925', 1481333394,
          '184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be', '370M', 'MoGe-3'),
    _moge('moge2_vitb_normal', 'MoGe-2 ViT-B normal', 'Ruicheng/moge-2-vitb-normal', 'primary student initialisation',
          '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6', 419110160,
          'ca5f0e07ff01d3e5a364c1d954ed12ee1814b368', '104M', 'MoGe-2'),
    _moge('moge2_vits_normal', 'MoGe-2 ViT-S normal', 'Ruicheng/moge-2-vits-normal', 'efficiency student',
          '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc', 140550416,
          '26b477f41595707c5db6770294c0d1721e8ed4ed', '35M', 'MoGe-2'),
    CandidateSpec(
        id='da3_metric_large', name='Depth Anything 3 Metric Large', family='da3', role='independent metric-depth baseline',
        version='DA3METRIC-LARGE (2025-11)', source_url='https://huggingface.co/depth-anything/DA3METRIC-LARGE',
        code_url='https://github.com/ByteDance-Seed/depth-anything-3', code_commit='3d835ec1a5802d64a8b8b15f817a1ab54809bfe4',
        hf_repo='depth-anything/DA3METRIC-LARGE', hf_file='model.safetensors', hf_extra=('config.json',),
        hf_revision='4010e39f3634a45bc60553321fb49fb760bd594e',
        sha256='bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776', size_bytes=1336734448,
        license='Apache-2.0', code_license='Apache-2.0', params_documented='0.35B',
        architecture='plain DINOv2 ViT-L transformer + DPT head, depth-ray representation, monocular metric series',
        camera='required', unknown_camera='',
        output='canonical_depth', unit='UNVERIFIED: adapter disabled pending inspection of the pinned upstream implementation',
        native_resolution='UNVERIFIED: inspect the exact pinned implementation',
        preprocessing='UNVERIFIED: inspect the exact pinned implementation',
        output_resolution='UNVERIFIED: inspect the exact pinned implementation',
        camera_normalization='UNVERIFIED: do not apply a focal conversion until the upstream contract is established',
        module='depth_anything_3',
        pip_hint='pip install "git+https://github.com/ByteDance-Seed/depth-anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"',
        notes='BLOCKED: output fields, camera requirements and metric conversion require exact upstream verification.'),
    CandidateSpec(
        id='unidepth_v2_vitl14', name='UniDepthV2 ViT-L/14', family='unidepth', role='camera-aware metric-depth baseline',
        version='UniDepthV2 (2025-02)', source_url='https://huggingface.co/lpiccinelli/unidepth-v2-vitl14',
        code_url='https://github.com/lpiccinelli-eth/UniDepth', code_commit='8d8cfe4c7ee15297099983607febf0d4f32eb3d6',
        hf_repo='lpiccinelli/unidepth-v2-vitl14', hf_file='model.safetensors', hf_extra=('config.json',),
        hf_revision='52b349b514bd8b47642f67ac78cb7b5dc5c51dd9',
        sha256='ba73d3de735302ccc64a50f1e557122050c4b1893e6060b28dba05d6af3e67c6', size_bytes=1415383604,
        license='CC BY-NC 4.0 (non-commercial; research use only)', code_license='CC BY-NC 4.0',
        params_documented='~350M (ViT-L/14)',
        architecture='DINOv2 ViT-L/14 + camera module (dense camera rays) + depth module',
        camera='optional', unknown_camera='intrinsics predicted by the model (official default, model.infer(rgb))',
        output='metric_depth', unit='meters, planar depth (also returns 3D points and intrinsics)',
        native_resolution='pixel-count bounds from the config shape_constraints, aspect padded to ratio bounds',
        preprocessing='uint8-range RGB (3, H, W) tensor: infer() divides by 255 and applies the ImageNet normalisation',
        output_resolution='same as the input image',
        camera_normalization='optional 3x3 K (Pinhole) at the input resolution; infer() crops/rescales it itself',
        module='unidepth', pip_hint='pip install --no-deps "git+https://github.com/lpiccinelli-eth/UniDepth.git@8d8cfe4c7ee15297099983607febf0d4f32eb3d6"',
        notes='CC BY-NC: an exported UniDepth artifact carries the non-commercial restriction.'),
    CandidateSpec(
        id='metric3d_v2_vit_large', name='Metric3D v2 ViT-Large', family='metric3d', role='additional metric depth and geometry baseline',
        version='Metric3Dv2 (800k-image models)', source_url='https://huggingface.co/JUGGHM/Metric3D',
        code_url='https://github.com/YvanYin/Metric3D', code_commit='eb5b6fac0dc155e4e52f576e304fbf11655ff339',
        hf_repo='JUGGHM/Metric3D', hf_file='metric_depth_vit_large_800k.pth',
        hf_revision='80d2d1410afb4b23cd9d18c6be9144483d4b70b6',
        sha256='15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972', size_bytes=1647972663,
        license='BSD-2-Clause (code); weights as released by the authors', code_license='BSD-2-Clause',
        params_documented='~0.4B (DINOv2-reg ViT-L + RAFT-8iter decoder)',
        architecture='DINOv2 ViT-L with registers + RAFT-style decoder, canonical camera space',
        camera='required', unknown_camera='',
        output='canonical_depth', unit='canonical camera (focal 1000 px): metric_m = canonical * fx_scaled / 1000',
        native_resolution='616 x 1064 (ViT): keep-ratio resize to fit, mean-colour pad',
        preprocessing='BGR->RGB, resize to fit 616x1064, pad with (123.675, 116.28, 103.53), ImageNet mean/std (0-255 scale)',
        output_resolution='padded input size; un-pad then resize to the original image',
        camera_normalization='fx, fy, cx, cy scaled by the resize factor; de-canonicalise with fx_scaled / 1000',
        module='mono', pip_hint='git clone https://github.com/YvanYin/Metric3D into $MAX_HOME/third_party/Metric3D (commit '
                                'eb5b6fac), pip install mmengine (and mmcv per requirements_v2.txt)',
        notes='The official code needs mmengine/mmcv; a failed import excludes the candidate with that reason.'),
]}


def get(candidate_id: str) -> CandidateSpec:
    try:
        return REGISTRY[candidate_id]
    except KeyError:
        raise KeyError(f'unknown candidate {candidate_id!r}; known: {sorted(REGISTRY)}') from None


def require_enabled(candidate_id: str, enabled: Optional[Tuple[str, ...]] = None) -> None:
    from .config import INITIAL_ENABLED_MODELS
    allowed = INITIAL_ENABLED_MODELS if enabled is None else enabled
    if candidate_id not in allowed:
        raise ValueError(f'{candidate_id}: EXCLUDED by the initial campaign model scope')
    get(candidate_id)


def local_checkpoint(candidate_id: str, hf_home: Path) -> Optional[Path]:
    """Path of the checkpoint file in the HF cache (``hf_hub_download`` layout), or None if not downloaded."""
    spec = get(candidate_id)
    base = Path(hf_home) / 'hub' / ('models--' + spec.hf_repo.replace('/', '--'))
    snap = base / 'snapshots' / spec.hf_revision / spec.hf_file
    if snap.exists():
        return snap
    pinned = base / 'snapshots'
    if pinned.is_dir():
        for d in sorted(pinned.iterdir()):
            if (d / spec.hf_file).exists():
                return d / spec.hf_file          # another revision: verify() will compare the hash
    return None


@dataclass
class Status:
    id: str
    state: str                        # verified | missing | hash_mismatch | excluded
    reason: str = ''
    path: Optional[str] = None
    sha256: Optional[str] = None
    expected_sha256: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.state == 'verified'

    def to_dict(self) -> Dict:
        return asdict(self)


def verify(candidate_id: str, hf_home: Path, compute_hash: bool = True) -> Status:
    """Is the exact official checkpoint present? Hashes the file (a 1.5 GB read) unless ``compute_hash`` is False."""
    spec = get(candidate_id)
    from .config import INITIAL_ENABLED_MODELS
    if candidate_id not in INITIAL_ENABLED_MODELS:
        return Status(candidate_id, 'excluded', 'EXCLUDED by the initial campaign model scope', expected_sha256=spec.sha256)
    path = local_checkpoint(candidate_id, hf_home)
    if path is None:
        return Status(candidate_id, 'missing', f'{spec.hf_repo}/{spec.hf_file} is not in {hf_home} (run: prepare --models)',
                      expected_sha256=spec.sha256)
    size = path.stat().st_size
    if size != spec.size_bytes:
        return Status(candidate_id, 'hash_mismatch', f'size {size} != official {spec.size_bytes}', str(path),
                      expected_sha256=spec.sha256)
    if not compute_hash:
        return Status(candidate_id, 'verified', 'size matches (hash not computed)', str(path), None, spec.sha256)
    digest = sha256_file(path)
    if digest != spec.sha256:
        return Status(candidate_id, 'hash_mismatch', 'SHA-256 differs from the official file', str(path), digest, spec.sha256)
    return Status(candidate_id, 'verified', 'SHA-256 matches the official file', str(path), digest, spec.sha256)


def download(candidate_id: str, hf_home: Path, max_bytes: Optional[int] = None) -> Path:
    """Fetch the pinned checkpoint with ``huggingface_hub`` (resumable, cached). Refuses over ``max_bytes``."""
    require_enabled(candidate_id)
    spec = get(candidate_id)
    if max_bytes is not None and spec.size_bytes > max_bytes:
        raise RuntimeError(f'{candidate_id}: {spec.size_bytes / 2**30:.2f} GiB exceeds the remaining download budget')
    from huggingface_hub import hf_hub_download
    for extra in spec.hf_extra:
        hf_hub_download(repo_id=spec.hf_repo, filename=extra, revision=spec.hf_revision, cache_dir=str(Path(hf_home) / 'hub'))
    return Path(hf_hub_download(repo_id=spec.hf_repo, filename=spec.hf_file, revision=spec.hf_revision,
                                cache_dir=str(Path(hf_home) / 'hub')))


def table_rows() -> List[Dict]:
    return [c.to_dict() for c in REGISTRY.values()]
