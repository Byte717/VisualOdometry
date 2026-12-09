"""Official, pinned checkpoint resolution for V5 (independent of V4 campaign scope)."""
from __future__ import annotations

from ..v4 import registry
from ..v4.common import DataIntegrityError, sha256_file
from ..v4.storage import require_space
from .config import FRONTIER, GIANT, STUDENTS, TEACHER

LARGE = registry._moge(
    'moge2_vitl_normal', 'MoGe-2 ViT-L normal', 'Ruicheng/moge-2-vitl-normal', 'accuracy student',
    '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01', 1323815904,
    'b135031bae30b5ac2ae141a0e68717795ce38340', '331M', 'MoGe-2',
)
MOGE_GIANT = registry._moge(
    GIANT, 'MoGe-3 ViT-G', 'Ruicheng/moge-3-vitg', 'optional frontier accuracy baseline',
    'ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c', 0,
    '6ef26c5a4b4148dab5ccaacdb08b72dc66380475', '1.25B', 'MoGe-3',
)
SPECS = {key: registry.get(key) for key in (*STUDENTS.values(), *FRONTIER) if key not in (LARGE.id, GIANT)}
SPECS.update({LARGE.id: LARGE, GIANT: MOGE_GIANT})


def checkpoint_path(paths, name):
    spec = SPECS[name]
    base = paths.hf / 'hub' / ('models--' + spec.hf_repo.replace('/', '--')) / 'snapshots'
    pinned = base / spec.hf_revision / spec.hf_file
    if pinned.is_file() or spec.hf_extra or not spec.size_bytes or not base.is_dir():
        return pinned
    # An older V4 installation may have the same bytes linked under another revision.
    return next((d / spec.hf_file for d in sorted(base.iterdir())
                 if (d / spec.hf_file).is_file() and (d / spec.hf_file).stat().st_size == spec.size_bytes
                 and sha256_file(d / spec.hf_file) == spec.sha256), pinned)


def verified_checkpoint(paths, name):
    spec = SPECS[name]
    path = checkpoint_path(paths, name)
    if not path.is_file():
        raise FileNotFoundError(f'{name}: pinned checkpoint missing: {path}')
    if (spec.size_bytes and path.stat().st_size != spec.size_bytes) or sha256_file(path) != spec.sha256:
        raise DataIntegrityError(f'{name}: official checkpoint checksum mismatch: {path}')
    for extra in spec.hf_extra:
        if not (path.parent / extra).is_file():
            raise FileNotFoundError(f'{name}: missing companion file {extra} at pinned revision')
    return path


def prepare_checkpoint(paths, name, remaining_bytes):
    """Return a pinned identity and bytes newly requested from upstream."""
    spec = SPECS[name]
    path = checkpoint_path(paths, name)
    charged = 0
    if path.exists() and ((spec.size_bytes and path.stat().st_size != spec.size_bytes) or sha256_file(path) != spec.sha256):
        raise DataIntegrityError(f'{name}: existing checkpoint failed verification: {path}')
    files = ([spec.hf_file] if not path.is_file() else []) + [x for x in spec.hf_extra if not (path.parent / x).is_file()]
    if files:
        from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
        if spec.hf_file in files:
            charged = spec.size_bytes
            if not charged:
                # Confirm both the file size and the checksum from the publisher before a large optional download.
                metadata = get_hf_file_metadata(hf_hub_url(spec.hf_repo, spec.hf_file, revision=spec.hf_revision))
                if metadata.commit_hash != spec.hf_revision or metadata.etag != spec.sha256 or not metadata.size:
                    raise DataIntegrityError(f'{name}: official LFS identity differs from the pinned checkpoint')
                charged = metadata.size
        if charged > remaining_bytes:
            raise RuntimeError(f'{name}: download exceeds remaining allowance')
        require_space(paths.hf, charged)
        for file in files:
            hf_hub_download(spec.hf_repo, file, revision=spec.hf_revision, cache_dir=str(paths.hf / 'hub'))
    path = verified_checkpoint(paths, name)
    identity = {'path': str(path), 'sha256': spec.sha256, 'size': path.stat().st_size, 'repo': spec.hf_repo,
                'revision': spec.hf_revision, 'source': spec.code_url, 'code_commit': spec.code_commit,
                'companions': {x: sha256_file(path.parent / x) for x in spec.hf_extra}}
    return identity, charged


def load_base(paths, capacity, device):
    import torch
    from moge.model.v2 import MoGeModel

    name = STUDENTS[capacity]
    path = verified_checkpoint(paths, name)
    blob = torch.load(path, map_location='cpu', weights_only=True)
    kwargs = blob['model_config']
    model = MoGeModel(**kwargs)
    model.load_state_dict(blob['model'], strict=True)
    return model.to(device).eval(), kwargs


def teacher_estimator(paths, device):
    from ..v4.estimators import MoGeEstimator

    return MoGeEstimator(verified_checkpoint(paths, TEACHER), 'MoGe-3', device, name=TEACHER)
