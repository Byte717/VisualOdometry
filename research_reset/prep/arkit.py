"""ARKitScenes (Apple licence, accepted by the owner 2026-12-20): `upsampling` split = per-video zips (12-30 MB) with 1920x1440 wide RGB PNG and
`highres_depth` PNG (uint16 millimetres, 0 = invalid; laser-scan mesh rendered into the camera); intrinsics from the raw asset `wide_intrinsics.zip`
(`.pincam`: width height fx fy cx cy, one file per timestamp).  Only `wide/` and `highres_depth/` members are read (range requests).

Images are stored in sensor orientation; `sky_direction` (Up/Left/Down/Right) says where the sky is.  Frames are rotated upright (documented choice: the
published preprocessing is not known) with K and depth transformed consistently (planar depth is invariant to rotation about the optical axis)."""
from __future__ import annotations

import csv
import io
import re
from typing import List

import numpy as np
from PIL import Image

from research_reset.data import interface as DI
from research_reset.prep import net
from research_reset.prep.common import Dataset, Group, Item, v6_locked

BASE = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
META = BASE + '/upsampling/metadata.csv'
SIZE_CACHE = {}
ROT_K = {'Up': 0, 'Left': -1, 'Down': 2, 'Right': 1}      # np.rot90 k that makes the sky point up (-1 = 90 deg clockwise)


def rotate_upright(rgb, depth, valid, K, sky):
    """Rotate array triplet and K so the sky is up.  K in pixels, 0-based pixel-centre convention."""
    k = ROT_K[sky]
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if k == 0:
        return rgb, depth, valid, K
    if k == -1:      # 90 deg clockwise: (u', v') = (H-1-v, u)
        K2 = DI.K_from_vector([fy, fx, H - 1 - cy, cx])
    elif k == 1:     # 90 deg counter-clockwise: (u', v') = (v, W-1-u)
        K2 = DI.K_from_vector([fy, fx, cy, W - 1 - cx])
    else:            # 180 deg
        K2 = DI.K_from_vector([fx, fy, W - 1 - cx, H - 1 - cy])
    return np.rot90(rgb, k).copy(), np.rot90(depth, k).copy(), np.rot90(valid, k).copy(), K2


class ARKitScenes(Dataset):
    name = 'ARKitScenes'
    licence = 'Apple ARKitScenes licence (personal non-commercial research licence; accepted by the owner)'
    licence_ref = 'https://github.com/apple/ARKitScenes/blob/main/LICENSE'

    def _meta(self):
        p = self.raw / 'arkitscenes' / 'metadata.csv'
        if not p.exists():
            self.store.get_file(META, p, note='arkitscenes upsampling metadata')
        return list(csv.DictReader(open(p)))

    def plan(self, n_frames, mode, seed=0) -> List[Group]:
        rows = [r for r in self._meta() if not v6_locked('ARKitScenes', r['visit_id'], r['video_id'])]
        per_group = 3 if mode == 'sample' else 12
        n_groups = 2 if mode == 'sample' else max(1, -(-n_frames // per_group))
        # one video per visit first (scene diversity), then more
        by_visit = {}
        for r in rows:
            by_visit.setdefault(r['visit_id'], []).append(r)
        visits = net.deterministic_pick(sorted(by_visit), lambda v: v, len(by_visit), f'arkit{seed}')
        chosen = []
        for v in visits:
            vids = net.deterministic_pick(by_visit[v], lambda r: r['video_id'], 1, f'arkit-video{seed}')
            chosen += vids
            if len(chosen) >= n_groups:
                break
        if mode == 'sample':        # one video per sky direction so that every orientation branch is exercised
            chosen = [net.deterministic_pick([r for r in rows if r['sky_direction'] == sd], lambda r: r['video_id'], 1, 'arkit-sample')[0] for sd in ('Up', 'Left', 'Down')]
            n_groups = 3
        groups = []
        for r in chosen[:n_groups]:
            groups.append(Group('ARKitScenes', r['visit_id'], [], {'video': r['video_id'], 'fold': r['fold'], 'sky': r['sky_direction'], 'per_group': per_group}))
        return groups

    def _zip_url(self, g):
        return f"{BASE}/upsampling/{g.info['fold']}/{g.info['video']}.zip"

    def fetch(self, group: Group) -> None:
        v, fold = group.info['video'], group.info['fold']
        d = self.raw / 'arkitscenes' / str(v)
        z = net.RemoteZip(self.store, self._zip_url(group))
        stamps = sorted(re.match(r'.*/wide/\d+_([\d.]+)\.png$', n).group(1) for n in z.names() if re.match(r'.*/wide/\d+_[\d.]+\.png$', n))
        pick = net.deterministic_pick(stamps, lambda s: f'{v}{s}', group.info['per_group'], 'arkit-frames')
        intr_dir = d / 'wide_intrinsics'
        if not intr_dir.exists() or not any(intr_dir.iterdir()):
            zi = net.RemoteZip(self.store, f'{BASE}/raw/{fold}/{v}/wide_intrinsics.zip')
            for n in zi.names():
                if n.endswith('.pincam'):
                    (intr_dir / n.split('/')[-1]).parent.mkdir(parents=True, exist_ok=True)
                    (intr_dir / n.split('/')[-1]).write_bytes(zi.read(n))
        group.items = []
        for st in sorted(pick):
            for sub in ('wide', 'highres_depth'):
                dest = d / sub / f'{v}_{st}.png'
                if not dest.exists():
                    data = z.read(f'{v}/{sub}/{v}_{st}.png')
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_name(dest.name + '.part'); tmp.write_bytes(data); tmp.replace(dest)
            group.items.append(Item('ARKitScenes', group.scene, f'{v}_{st}', {'video': v, 'stamp': st, 'sky': group.info['sky'], 'fold': fold}))

    def _pincam(self, video, stamp):
        d = self.raw / 'arkitscenes' / str(video) / 'wide_intrinsics'
        files = {float(p.stem.split('_')[1]): p for p in d.glob('*.pincam')}
        t = float(stamp)
        best = min(files, key=lambda x: abs(x - t))
        w, h, fx, fy, cx, cy = [float(x) for x in files[best].read_text().split()]
        return int(w), int(h), fx, fy, cx, cy, abs(best - t)

    def load(self, item: Item):
        i = item.info
        d = self.raw / 'arkitscenes' / str(i['video'])
        rgb = np.array(Image.open(d / 'wide' / f"{i['video']}_{i['stamp']}.png").convert('RGB'))
        raw = np.array(Image.open(d / 'highres_depth' / f"{i['video']}_{i['stamp']}.png"))
        assert raw.dtype == np.uint16 and rgb.shape[:2] == raw.shape, (rgb.shape, raw.shape, raw.dtype)
        w, h, fx, fy, cx, cy, dt = self._pincam(i['video'], i['stamp'])
        assert (h, w) == raw.shape, ((h, w), raw.shape)
        valid = raw > 0
        depth = np.where(valid, raw.astype(np.float32) * 1e-3, 0).astype(np.float32)
        K = DI.K_from_vector([fx, fy, cx, cy])
        rgb, depth, valid, K = rotate_upright(rgb, depth, valid, K, i['sky'])
        s = DI.DepthSample(rgb=np.ascontiguousarray(rgb), depth=np.ascontiguousarray(depth), valid=np.ascontiguousarray(valid), K=K, depth_type='planar', dataset='ARKitScenes',
                           scene=item.scene, camera='wide', sample_id=f"ARKitScenes/{i['video']}/{i['stamp']}", gt_source='laser_scan', split='train', exposure='training',
                           meta={'sky_direction': i['sky'], 'intrinsics_time_offset_s': dt, 'raw_hw': [h, w]})
        return s, {'raw_depth_u16': raw}

    def cleanup(self, group):
        import shutil
        shutil.rmtree(self.raw / 'arkitscenes' / str(group.info['video']), ignore_errors=True)

    def conventions(self):
        return {'raw_depth': 'uint16 PNG, millimetres, 0 = invalid (laser-scan mesh rendered into the camera)', 'converted': 'planar z in metres',
                'orientation': 'rotated upright by sky_direction; K and depth transformed accordingly (documented choice)',
                'intrinsics': 'nearest-timestamp wide_intrinsics .pincam (same camera, per-frame), principal point used as given (0-based centres; +-0.5 px uncertain)',
                'label_source': 'raw highres_depth, NOT MoGe-2 refined depth_completed.png (availability unverified)', 'v6_exclusion': 'visit_id/video_id in V6 confirm/final buckets are never fetched'}

    def est_bytes_per_frame(self):
        return 2.9e6
