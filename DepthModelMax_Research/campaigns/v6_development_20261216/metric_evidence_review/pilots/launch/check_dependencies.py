"""Read-only readiness report against DEPENDENCY_MANIFEST.json: installed packages, local source/weights presence and SHA-256. Imports no heavy library, loads no model.
In mock mode sizes/hashes are not compared (the mock assets are synthetic); presence is."""
from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path

from ..common import records, runtime as RT

PILOTS = RT.PILOTS


def _expect():
    B = RT.pilot_base()
    return {
        'geocalib_weights': (B / 'weights' / 'geocalib-pinhole.tar', 116074121, None),
        'geocalib_source': (B / 'src' / 'GeoCalib' / 'geocalib' / '__init__.py', None, None),
        'groundingdino_weights': (B / 'weights' / 'grounding-dino-base' / 'model.safetensors', 933400872, '5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21'),
        'sam2_weights': (B / 'weights' / 'sam2.1-hiera-large' / 'model.safetensors', 897897416, 'dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230'),
    }


def installed(pkg, path=None):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        pass
    if path and any((Path(path) / d).exists() for d in (pkg, pkg.replace('-', '_'))):
        return 'present in --target dir'
    return None


def report(check_hashes=False):
    man = json.loads((PILOTS / 'DEPENDENCY_MANIFEST.json').read_text())
    pylibs = RT.pilot_base() / 'pylibs'
    pk = {p: installed(p, pylibs) for p in ('torch', 'torchvision', 'transformers', 'opencv-python', 'numpy', 'scipy', 'safetensors', 'kornia', 'kornia_rs')}
    rep = {'mock_mode': RT.is_mock(), 'python_packages': pk, 'assets': {}}
    for name, (path, nbytes, sha) in _expect().items():
        st = {'path': str(path), 'present': path.exists()}
        if path.exists() and not RT.is_mock():
            st['bytes_ok'] = None if nbytes is None else path.stat().st_size == nbytes
            if check_hashes and sha:
                st['sha256_ok'] = records.sha256_file(path) == sha
        rep['assets'][name] = st
    kornia_ok = pk['kornia'] is not None or RT.is_mock()
    rep['ready'] = {'PC-0 (cached Depth Pro 2 analysis)': True,
                    'PA (GeoCalib)': all(rep['assets'][k]['present'] for k in ('geocalib_weights', 'geocalib_source')) and kornia_ok,
                    'PB detect/segment': all(rep['assets'][k]['present'] for k in ('groundingdino_weights', 'sam2_weights'))}
    rep['planned_download_bytes'] = man['planned_downloads_bytes']
    return rep


def main(argc, *argv):
    print(json.dumps(report('--hashes' in argv), indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
