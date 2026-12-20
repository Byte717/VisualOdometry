"""IRS (HKBU; code Apache-2.0, data terms not stated in the repository): OneDrive-only distribution with no scriptable anonymous access, so this module reads
an archive that the OWNER downloads manually and places under `<raw>/irs/` (any extracted layout `<Category>/<Scene>/{l,r,d,n}_NNNNN.{png,exr}`).

Convention (README + loader code): stereo pair 960x540, fx = fy = 480 px, baseline 0.1 m; `d_*.exr` = left-view DISPARITY in pixels (single channel);
depth z = f B / disparity (planar).  NOT validated on real files until the owner supplies a sample (`prepare_data.py validate irs`): until then the reader is
tested on a synthetic EXR only.  The principal point is assumed at the image centre (479.5, 269.5) and the disparity/normal EXR channel layout as in the
repository's loader; both are checked by the real-sample validation."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from research_reset.data import interface as DI
from research_reset.prep import net
from research_reset.prep.common import Dataset, Group, Item
from research_reset.training.adapters import disparity_to_depth

FX = 480.0
BASELINE_M = 0.1


def read_exr(path: Path) -> np.ndarray:
    import OpenEXR
    ch = OpenEXR.File(str(path)).channels()
    if 'RGB' in ch:
        return ch['RGB'].pixels
    names = list(ch.keys())
    if len(names) >= 3 and all(n in ch for n in 'RGB'):
        return np.stack([ch[n].pixels for n in 'RGB'], -1)
    return ch['G' if 'G' in ch else names[0]].pixels


class IRS(Dataset):
    name = 'IRS'
    manual = True
    licence = 'dataset terms not stated (code Apache-2.0); owner downloads manually'
    licence_ref = 'https://github.com/HKBU-HPML/IRS'

    def _scan(self):
        root = self.raw / 'irs'
        scenes = {}
        for d in sorted(root.glob('*/d_*.exr')) + sorted(root.glob('*/*/d_*.exr')) if root.exists() else []:
            sc = str(d.parent.relative_to(root))
            m = re.match(r'd_(\d+)\.exr$', d.name)
            if m and (d.parent / f'l_{m.group(1)}.png').exists():
                scenes.setdefault(sc, []).append(m.group(1))
        return scenes

    def plan(self, n_frames, mode, seed=0) -> List[Group]:
        scenes = self._scan()
        if not scenes:
            raise FileNotFoundError(f'no IRS frames found under {self.raw / "irs"} - place the manually downloaded archive there (extracted)')
        per_group = 3 if mode == 'sample' else 60
        n_groups = 2 if mode == 'sample' else max(1, -(-n_frames // per_group))
        out = []
        for sc in net.deterministic_pick(sorted(scenes), lambda s: s, min(n_groups, len(scenes)), f'irs{seed}'):
            fr = net.deterministic_pick(scenes[sc], lambda f: f'{sc}{f}', per_group, 'irs-frames')
            out.append(Group('IRS', sc, [Item('IRS', sc, f'{f}', {'f': f}) for f in sorted(fr)]))
        return out

    def fetch(self, group: Group) -> None:          # manual dataset: nothing to download
        return

    def load(self, item: Item):
        d = self.raw / 'irs' / item.scene
        f = item.info['f']
        rgb = np.array(Image.open(d / f'l_{f}.png').convert('RGB'))
        disp = read_exr(d / f'd_{f}.exr').astype(np.float32)
        if disp.ndim == 3:
            disp = disp[..., 0]
        assert disp.shape == rgb.shape[:2], (disp.shape, rgb.shape)
        h, w = disp.shape
        depth, valid = disparity_to_depth(disp, FX, BASELINE_M)
        K = DI.K_from_vector([FX, FX, (w - 1) / 2, (h - 1) / 2])
        s = DI.DepthSample(rgb=rgb, depth=depth, valid=valid, K=K, depth_type='planar', dataset='IRS', scene=item.scene, camera='left',
                           sample_id=f'IRS/{item.scene}/{f}', gt_source='synthetic', split='train', exposure='training', meta={'disp_max': float(disp.max()), 'disp_min': float(disp.min())})
        return s, {'disp': disp}

    def conventions(self):
        return {'raw_depth': 'left-view disparity (pixels) in d_*.exr', 'converted': 'z = f B / d with f = 480 px, B = 0.1 m (README); d <= 0 or non-finite -> unknown',
                'validation_status': 'synthetic EXR only until the owner supplies a real sample'}

    def est_bytes_per_frame(self):
        return 3.0e6
