"""Writes pilots/DEPENDENCY_MANIFEST.json: installed versions (read locally via importlib.metadata, nothing imported) merged with the external facts verified on
2026-12-17 (HF / GitHub / PyPI metadata APIs; no weights or packages were downloaded). Re-run to refresh the local part; the external part is frozen text below.
"""
from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

PILOTS = Path(__file__).resolve().parents[1]
SCRATCH_SUB = 'DepthModelMax_Research/.scratch/v6_development_20261216/metric_evidence_pilots'

LOCAL_PKGS = ['torch', 'torchvision', 'transformers', 'opencv-python', 'numpy', 'scipy', 'pandas', 'pillow', 'safetensors', 'huggingface_hub', 'pytest', 'matplotlib',
              'kornia', 'kornia_rs', 'timm', 'tokenizers', 'accelerate', 'einops']

EXTERNAL = {
    'GeoCalib': {
        'role': 'PA calibrator + gravity', 'code_license': 'Apache-2.0 (LICENSE)', 'weights_license': 'CC BY 4.0 (LICENSE-WEIGHTS; repo HEAD commit "Use verbatim CC BY 4.0 text in weights license")',
        'source': {'repo': 'https://github.com/cvg/GeoCalib', 'verified_commit': '1dedb29f94fc11b896c5f572005978aeebccd67f', 'commit_date': '2026-10-14T11:32:08Z',
                   'how': 'clone or archive into <scratch>/src/GeoCalib at that commit; NOT pip-installed (added to sys.path by the wrapper); ~tens of KB'},
        'weights': [{'name': 'geocalib-pinhole.tar', 'url': 'https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar', 'bytes': 116074121, 'sha256': None,
                     'sha256_note': 'GitHub does not expose a digest for this asset; pin the SHA-256 at the first authorised download and record it in the run config'}],
        'python': 'requires-python >=3.9 (pyproject); imports torch, torchvision, opencv, kornia (module-level import in geocalib/utils.py)',
        'loading': 'wrapper uses torch.load(weights_only=True) after a SHA-256 check and injects the state dict (the stock class would torch.load a pickle and download from GitHub)',
        'untested': ['weights-only loadability of the tar (it may contain non-tensor objects)', 'CPU and MPS execution', 'gravity sign convention', 'units/ordering of the covariance output'],
    },
    'kornia': {
        'role': 'GeoCalib import-time dependency', 'status_in_shared_env': 'MISSING',
        'plan': 'pip install --target <scratch>/pylibs --no-deps kornia==0.8.2 kornia_rs==0.2.0 (then PYTHONPATH=<scratch>/pylibs); requires authorisation; does NOT modify the shared env',
        'pins': {'kornia': {'version': '0.8.2', 'requires_python': '>=3.9', 'requires_dist': ['kornia_rs>=0.1.9', 'packaging', 'torch>=2.0.0'], 'wheel': 'kornia-0.8.2-py2.py3-none-any.whl',
                            'bytes': 1095012, 'sha256': '32dfe77c9c74a87a2de49395aa3c2c376a1b63c27611a298b394d02d13905819',
                            'note': 'newest kornia declaring python>=3.9; 0.8.3 and later require >=3.11'},
                 'kornia_rs': {'version': '0.2.0', 'wheel': 'kornia_rs-0.2.0-cp39-cp39-macosx_11_0_arm64.whl', 'note': 'cp39 macOS arm64 wheel exists (file list verified); size/hash not recorded; packaging and torch already installed'}},
        'fallback_deviation': 'stub module + resize_backend=torchvision (changes resize numerics; recorded; never for final numbers)',
    },
    'GroundingDINO-base': {
        'role': 'PB box proposals', 'license': 'apache-2.0 (HF card)', 'source': 'transformers GroundingDinoForObjectDetection (installed transformers 4.57.6; no extra package)',
        'hf_repo': 'IDEA-Research/grounding-dino-base', 'revision': '12bdfa3120f3e7ec7b434d90674b3396eccf88eb',
        'files': [{'name': 'model.safetensors', 'bytes': 933400872, 'sha256': '5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21'}, {'name': 'config.json', 'bytes': 1737},
                  {'name': 'preprocessor_config.json', 'bytes': 457}, {'name': 'special_tokens_map.json', 'bytes': 125}, {'name': 'tokenizer.json', 'bytes': 711396},
                  {'name': 'tokenizer_config.json', 'bytes': 1237}, {'name': 'vocab.txt', 'bytes': 231508}],
        'skip': ['pytorch_model.bin (duplicate pickle; never downloaded)'],
        'untested': ['execution on CPU/MPS (multi-scale deformable attention uses the pure-PyTorch path)', 'post_process_grounded_object_detection keyword names for transformers 4.57.6'],
    },
    'SAM-2.1-hiera-large': {
        'role': 'PB instance masks', 'license': 'apache-2.0 (HF card)', 'source': 'transformers Sam2Model / Sam2Processor',
        'hf_repo': 'facebook/sam2.1-hiera-large', 'revision': '665f8e2ad61cf5f53d65644ff27c8ee525124610',
        'files': [{'name': 'model.safetensors', 'bytes': 897897416, 'sha256': 'dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230'}, {'name': 'config.json', 'bytes': 5705},
                  {'name': 'preprocessor_config.json', 'bytes': 683}, {'name': 'processor_config.json', 'bytes': 95}],
        'skip': ['sam2.1_hiera_large.pt (pickle; duplicate)', 'sam2.1_hiera_l.yaml', 'video_preprocessor_config.json'],
        'untested': ['the Hub config declares architecture Sam2VideoModel / model_type sam2_video; loading it with Sam2Model (documented in the README) is untested here'],
    },
    'Depth Pro 2 (cached)': {'role': 'PC-0', 'status': 'NO download: analysis reads existing cache arrays; weights were deleted at session-1 closeout and are not requested'},
    'ViT-L / FoundationGeo (existing)': {'role': 'dense passes (PA recomposition, PB geometry)', 'status': 'existing local weights/source from the campaign; read-only use through depthModelMax.v6.foundations; not re-downloaded'},
    'not requested now': ['Qwen3-VL (deferred by instruction)', 'AnyCalib (deferred; second-opinion arm only after GeoCalib results)', 'Depth Anything V2 Metric (deferred)', 'Mask2Former floor mask (optional; point-map floor fit is the first gravity fallback)'],
}


def local_versions():
    out = {}
    for p in LOCAL_PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def main(argc, *argv):
    man = {'generated': '2026-12-17', 'python': sys.version.split()[0], 'platform': platform.platform(), 'shared_env_policy': 'use the existing env only; new packages go to <scratch>/pylibs via pip --target (authorised); no new venv',
           'scratch_subdir': SCRATCH_SUB, 'installed_locally': local_versions(), 'external': EXTERNAL,
           'planned_downloads_bytes': {'PA_geocalib': 116074121, 'PA_kornia_wheels': 1095012, 'PB_groundingdino_base': 933400872 + 711396 + 231508 + 1737 + 457 + 125 + 1237,
                                       'PB_sam2_1_large': 897897416 + 5705 + 683 + 95}}
    man['planned_downloads_bytes']['total_requested_now'] = sum(man['planned_downloads_bytes'].values())
    (PILOTS / 'DEPENDENCY_MANIFEST.json').write_text(json.dumps(man, indent=1))
    print('total planned download bytes', man['planned_downloads_bytes']['total_requested_now'], 'missing locally:', [k for k, v in man['installed_locally'].items() if v is None])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
