"""Create adapter-local package overlays on top of the read-only campaign interpreter."""
from __future__ import annotations

import importlib.metadata as md
import site
import subprocess
import sys
import venv

from .preflight import SOURCE_DEPS

ADAPTER_DEPS = {
    'da3_metric_large': ('trimesh',),
    'unidepth_v2_vitl14': ('wandb', 'trimesh'),
    'metric3d_v2_vit_large': ('mmcv==1.7.2',),
}


def adapter_python(paths, out, name):
    if name not in ADAPTER_DEPS:
        return paths.python
    root = out / 'envs' / name
    python = root / 'bin/python'
    if not python.is_file():
        venv.EnvBuilder(with_pip=True, symlinks=True).create(root)
    lib = root / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
    (lib / 'campaign.pth').write_text(''.join(f'import site; site.addsitedir({p!r})\n' for p in site.getsitepackages()))
    constraints = root / 'cuda-constraints.txt'
    constraints.write_text(''.join(f'{n}=={md.version(n)}\n' for n in ('torch', 'torchvision')))
    subprocess.run([str(python), '-m', 'pip', 'install', '--disable-pip-version-check', '-c', str(constraints),
                    *SOURCE_DEPS[name], *ADAPTER_DEPS[name]], check=True)
    with (root / 'installed.txt').open('w') as log:
        subprocess.run([str(python), '-m', 'pip', 'freeze', '--all'], stdout=log, check=True)
    return python
