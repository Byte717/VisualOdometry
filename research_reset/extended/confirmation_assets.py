"""Verify and pack frozen confirmation inputs without importing a model."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended'
OUTDOOR_GROUPS = {
    'Albisrieden': None,
    'Freilagerstrasse': None,
    'Arianestrasse': 'Seebach-Opfikon',
    'Opfikon': 'Seebach-Opfikon',
    'Velopalast': 'Seebach-Opfikon',
    'Baumackerstrasse': 'Oerlikon',
    'Franklinstrasse': 'Oerlikon',
    'Gubelstrasse': 'Oerlikon',
    'MFOPark': 'Oerlikon',
    'Hönggerberg 1': 'Hönggerberg',
    'Hönggerberg 2': 'Hönggerberg',
}


def check_file(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'Confirmation input no longer matches its staged receipt: {path}')


def realx3d_views(receipt):
    items = receipt['rooms']
    assets = SCRATCH / 'E019' / 'members'
    destination = SCRATCH / 'E023'
    destination.mkdir(parents=True, exist_ok=True)
    for room, evidence in sorted(items.items()):
        if not evidence['eligible']:
            continue
        depth_file = assets / room / 'depth' / '0001.png'
        check_file(depth_file, evidence['retained']['depth/0001.png'])
        original = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        if original is None or original.dtype != np.uint16 or list(original.shape) != evidence['grid']:
            raise ValueError(f'Unexpected RealX3D label geometry: {depth_file}')
        for level in ('mild', 'strong'):
            root = assets / room / level
            for member in ('train/0001.JPG', 'transforms_train.json'):
                check_file(root / member, evidence['retained'][f'{level}/{member}'])
            color = cv2.cvtColor(cv2.imread(str(root / 'train/0001.JPG')), cv2.COLOR_BGR2RGB)
            height, width = color.shape[:2]
            camera = json.loads((root / 'transforms_train.json').read_text())
            if (width, height) != (int(camera['w']), int(camera['h'])):
                raise ValueError(f'JPEG and calibrated pinhole grid do not match: {root}')
            codes = cv2.resize(original, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
            valid = (codes > 0) & (codes < 65535)
            axial = np.where(valid, codes.astype(np.float32) / 1000., np.nan)
            k = np.array([[camera['fl_x']/width, 0., camera['cx']/width],
                          [0., camera['fl_y']/height, camera['cy']/height], [0., 0., 1.]], dtype=np.float32)
            out = destination / f'{room}_{level}_0001.npz'
            with out.with_suffix('.part').open('wb') as handle:
                np.savez_compressed(handle, rgb=color, z=axial, intrinsics=k)
            out.with_suffix('.part').replace(out)
            yield dict(family='RealX3D', group=room, sample=f'{room}/train/0001/{level}', condition=level,
                       valid_pixels=int(valid.sum()), pixels=valid.size, height=height, width=width,
                       sha256=sha256_file(out), path=str(out), boundary_labels='eligible')


def zuripano_views(receipt):
    for scan in receipt['scans']:
        group = OUTDOOR_GROUPS[scan['location']]
        if group is None or scan['role'] != 'confirmation' or scan['stage_status'] != 'eligible':
            continue
        for view in scan['views']:
            path = Path(view['path'])
            check_file(path, view['sha256'])
            with np.load(path, allow_pickle=False) as data:
                height, width = data['z'].shape
                if data['rgb'].shape != (height, width, 3) or int(np.isfinite(data['z']).sum()) != view['valid_pixels']:
                    raise ValueError(f'ZüriPano crop and label receipt differ: {path}')
            yield dict(family='ZuriPano', group=group, sample=f'{scan["id"]}/yaw{view["yaw"]:03}',
                       condition='90deg_pinhole', valid_pixels=view['valid_pixels'], pixels=view['pixels'],
                       height=height, width=width, sha256=view['sha256'], path=str(path),
                       boundary_labels='unavailable')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    out = HERE / 'experiments' / 'E023'
    if (out / 'inputs.json').exists():
        raise FileExistsError('Confirmation inputs are already frozen')
    indoor, outdoor = (HERE / 'experiments' / stage / 'done.json' for stage in ('E019', 'E022'))
    inputs = list(realx3d_views(json.loads(indoor.read_text())))
    inputs.extend(zuripano_views(json.loads(outdoor.read_text())))
    if len(inputs) != 50 or sum(entry['family'] == 'RealX3D' for entry in inputs) != 14:
        raise ValueError('Prepared inputs differ from the frozen 14 indoor and 36 outdoor views')
    save(out / 'inputs.json', dict(role='confirmation_only', score_status='unscored',
                                   protocol='common_pinhole_RGB_U_tokens1728_axial_m',
                                   source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                                   receipts={p.parent.name: sha256_file(p) for p in (indoor, outdoor)},
                                   inputs=inputs))
    print(f'Frozen {len(inputs)} confirmation inputs without inference', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
