"""Bounded realistic-synthetic format checks; these frames are for audit only."""

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from research_reset.prep.net import sha256_file
from .camera import panorama_view
from .probe import HERE, SCRATCH, save
from .stream import SelectiveStore

OMNI_BASE = 'https://huggingface.co/datasets/Insta360-Research/OmniRooms/resolve/ab49f80b9434e6f0ba465314de119c1302c66cc4/'
URBAN_BASE = 'https://huggingface.co/datasets/UrbanSyn/UrbanSyn/resolve/8599498aceee9072f1e067a4a4efed7f20b11809/'
WHEEL = 'h5py-3.12.1-cp39-cp39-macosx_11_0_arm64.whl'
WHEEL_URL = 'https://files.pythonhosted.org/packages/a5/3f/d273b41bc1b67d2f5a7d707d24d9e04c7e3809a83ca8d9e03d6abb673637/' + WHEEL
WHEEL_SHA = '4532c7e97fbef3d029735db8b6f5bf01222d9ece41e309b20d63cfaae2fb5c4d'
CAP = 30_000_000


def fetch(store, base, objects):
    return {Path(name).stem: store.get_file(base + name, store.root / 'raw' / name,
                                            expect_size=size, sha256=sha)
            for name, size, sha in objects}


def parse_image(path, flags):
    decoded = cv2.imread(str(path), flags)
    if decoded is None:
        raise ValueError(f'Could not decode {path}')
    return decoded


def quantify(z):
    good = np.isfinite(z) & (z > 0)
    return dict(valid_pixels=int(good.sum()), total_pixels=int(z.size),
                z_m_q05_50_95=np.quantile(z[good], [.05, .5, .95]).tolist())


def omni(store):
    import platform

    if sys.version_info[:2] != (3, 9) or platform.machine() != 'arm64' or sys.platform != 'darwin':
        raise RuntimeError('OmniRooms probe wheel is pinned for the local CPython 3.9 arm64 environment')
    files = fetch(store, OMNI_BASE, (
        ('AI_vol3_01/Original/Panoramagram0.jpg', 1212856,
         '666e9f524f32bebc7ec6d5f72b862153361f2c6ba12981469b74daaa7f295c6e'),
        ('AI_vol3_01/Depth/Depth0.h5', 4604798,
         'eb872149db3018c56f064aa46c3f28d2497c61586c83a55ec7c0f6a3458fd1c8'),
    ))
    target = store.root / 'dependencies'
    if not (target / 'h5py').is_dir():
        wheel = store.get_file(WHEEL_URL, store.root / 'wheels' / WHEEL, expect_size=2877611, sha256=WHEEL_SHA)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                        '--disable-pip-version-check', '--target', str(target), str(wheel)], check=True)
    sys.path.insert(0, str(target))
    import h5py

    rgb = cv2.cvtColor(parse_image(files['Panoramagram0'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    with h5py.File(files['Depth0'], 'r') as data:
        if any(data[k].shape != rgb.shape[:2] for k in ('depth', 'alpha')):
            raise ValueError('OmniRooms HDF5 raster mismatch')
        depth, alpha = data['depth'][:], data['alpha'][:]
        attrs = {k: str(v) for k, v in data.attrs.items()}
    # Test the radial-in-metres interpretation independently of model outputs.
    # The HF card documents the arrays, but not the depth/alpha conventions in detail.
    depth = np.where(alpha > 0, depth, np.nan)
    views = []
    for fov in (50., 80., 105.):
        color, z, k = panorama_view(rgb, depth, 1e4, (288, 384), fov)
        plot = store.root / f'omni_view_{int(fov)}.npz'
        np.savez_compressed(plot, rgb=color, z=z, intrinsics=k)
        views.append(dict(fov=fov, **quantify(z), sha256=sha256_file(plot)))
    return dict(role='audit', arrays=['depth', 'alpha'], attrs=attrs, h5py=h5py.__version__,
                alpha_min_max=[float(np.nanmin(alpha)), float(np.nanmax(alpha))], views=views)


def urban(store):
    files = fetch(store, URBAN_BASE, (
        ('rgb/rgb_0001.png', 2716341, '8d0cccaaf82ccefa230764796d6785a0531c4da3830ff2aa51107d12528498ef'),
        ('depth/depth_0001.exr', 8410180, '9a4dc1c5c6ac3fcf9bb37ac63a8f0209d35ee00f55e29ad64cf8d8c8e3d92e49'),
        ('ss/ss_0001.png', 58711, '449de38e109d18f866f6c86bd487d1e1cec73275a4801ad24671f08e7246d867'),
    ))
    rgb = parse_image(files['rgb_0001'], cv2.IMREAD_COLOR)
    ref = parse_image(files['depth_0001'], cv2.IMREAD_UNCHANGED)
    labels = parse_image(files['ss_0001'], cv2.IMREAD_UNCHANGED)
    if labels.ndim == 3 and labels.shape[2] == 3 and np.all(labels == labels[..., :1]):
        labels = labels[..., 0]
    if ref.shape != rgb.shape[:2] or labels.shape != ref.shape:
        raise ValueError(f'UrbanSyn RGB/depth/semantic shapes disagree: {rgb.shape}, {ref.shape}, {labels.shape}')
    sky = labels == 10
    depth = np.where(~sky, ref.astype(np.float64)*1e5, np.nan)
    finite = np.isfinite(depth) & (depth > 0)
    return dict(role='audit', **quantify(depth), sky_pixels=int(sky.sum()),
                raw_q05_50_95=np.quantile(ref[finite], [.05, .5, .95]).tolist(),
                axial_vs_range='requires validation')


def main(argc: int, *argv: str) -> int:
    cv2.setNumThreads(1)
    store = SelectiveStore(SCRATCH / 'synthetic_audit', CAP)
    sources = {}
    for name, prepare in (('UrbanSyn', urban), ('OmniRooms', omni)):
        try:
            sources[name] = prepare(store)
        except Exception as exc:
            sources[name] = dict(error=f'{type(exc).__name__}: {exc}')
    result = dict(sources=sources, charged_bytes=store.state['bytes'], cap_bytes=CAP)
    save(HERE / 'synthetic_audit.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return int(any('error' in row for row in sources.values()))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
