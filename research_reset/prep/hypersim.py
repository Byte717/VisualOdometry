"""Hypersim (Apple, CC BY-SA 3.0): per-scene zips (1-20 GB) on a public CDN; only the needed members are read with range requests.

Per frame: `scene_cam_XX_final_preview/frame.NNNN.tonemap.jpg` (RGB), `scene_cam_XX_geometry_hdf5/frame.NNNN.depth_meters.hdf5` (RANGE in metres,
float16, NaN = no hit).  Intrinsics: per-scene `M_cam_from_uv` of the official camera CSV (non-affine for tilt-shift scenes -> virtual pinhole frame, see
training/real_adapters.py).  Frame/trajectory exclusions follow the official metadata (`included_in_public_release`, `OUTSIDE VIEWING AREA`)."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import List

from research_reset.prep import net
from research_reset.prep.common import Dataset, Group, Item
from research_reset.training import real_adapters as RA

CDN = 'https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip'
GH = 'https://raw.githubusercontent.com/apple/ml-hypersim/master'
SPLIT_CSV = GH + '/evermotion_dataset/analysis/metadata_images_split_scene_v1.csv'
TRAJ_CSV = GH + '/evermotion_dataset/analysis/metadata_camera_trajectories.csv'
CAM_CSV = GH + '/contrib/mikeroberts3000/metadata_camera_parameters.csv'
GEOM = 'images/scene_{cam}_geometry_hdf5/frame.{f:04d}.depth_meters.hdf5'
PREV = 'images/scene_{cam}_final_preview/frame.{f:04d}.tonemap.jpg'
EXTRA = ['images/scene_{cam}_geometry_hdf5/frame.{f:04d}.normal_cam.hdf5', 'images/scene_{cam}_geometry_hdf5/frame.{f:04d}.render_entity_id.hdf5']


class Hypersim(Dataset):
    name = 'Hypersim'
    licence = 'CC BY-SA 3.0 (no click-through)'
    licence_ref = 'https://github.com/apple/ml-hypersim (LICENSE.txt)'
    validation_extras = False
    rectify_skew = False

    def _meta(self):
        d = self.raw / 'hypersim'
        out = {}
        for key, url in (('split', SPLIT_CSV), ('traj', TRAJ_CSV), ('cam', CAM_CSV)):
            p = d / ('metadata_camera_parameters.csv' if key == 'cam' else f'{key}.csv')
            if not p.exists():
                self.store.get_file(url, p, note=f'hypersim metadata {key}')
            out[key] = p
        return out

    def plan(self, n_frames, mode, seed=0) -> List[Group]:
        m = self._meta()
        bad = {r['Animation'] for r in csv.DictReader(open(m['traj'])) if r['Scene type'].startswith('OUTSIDE VIEWING AREA')}
        frames = {}
        for r in csv.DictReader(open(m['split'])):
            if r['included_in_public_release'] != 'True' or r['exclude_reason']:
                continue
            if f"{r['scene_name']}_{r['camera_name']}" in bad:
                continue
            frames.setdefault(r['scene_name'], {}).setdefault(r['camera_name'], []).append(int(r['frame_id']))
        per_group = 3 if mode == 'sample' else 8
        n_groups = 2 if mode == 'sample' else max(1, -(-n_frames // per_group))
        scenes = net.deterministic_pick(sorted(frames), lambda s: s, min(n_groups, len(frames)), f'hypersim{seed}')
        groups = []
        for sc in scenes:
            cams = sorted(frames[sc])
            allf = [(c, f) for c in cams for f in sorted(frames[sc][c])]
            pick = net.deterministic_pick(allf, lambda cf: f'{sc}{cf}', per_group, f'hypersim-frames{seed}')
            items = [Item('Hypersim', sc, f'{c}_{f:04d}', {'cam': c, 'frame': f}) for c, f in sorted(pick)]
            groups.append(Group('Hypersim', sc, items))
        return groups

    def fetch(self, group: Group) -> None:
        self._meta()
        todo = []
        for it in group.items:
            cam, f = it.info['cam'], it.info['frame']
            files = [GEOM, PREV] + (EXTRA if self.validation_extras else [])
            for pat in files:
                rel = f'{group.scene}/' + pat.format(cam=cam, f=f)
                if not (self.raw / 'hypersim' / rel).exists():
                    todo.append(rel)
        if not todo:
            return
        z = net.RemoteZip(self.store, CDN.format(scene=group.scene))
        for rel in todo:
            data = z.read(f'{group.scene}/{rel.split("/", 1)[1]}')
            dest = self.raw / 'hypersim' / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + '.part'); tmp.write_bytes(data); tmp.replace(dest)

    def load(self, item: Item):
        s, ex = RA.load_hypersim(self.raw / 'hypersim', item.scene, item.info['frame'], cam=item.info['cam'],
                                rectify_skew=self.rectify_skew)
        jpg = (self.raw / 'hypersim' / item.scene / PREV.format(cam=item.info['cam'], f=item.info['frame'])).read_bytes()
        ex['jpeg'] = jpg
        return s, ex

    def cleanup(self, group):
        import shutil
        shutil.rmtree(self.raw / 'hypersim' / group.scene, ignore_errors=True)

    def conventions(self):
        return {'raw_depth': 'RANGE (Euclidean distance to the optical centre), float16 metres, NaN = no hit', 'converted': 'planar z in the virtual pinhole frame, metres',
                'invalid': 'NaN -> unknown (config finite_depth_mask: only_known)', 'intrinsics': 'per-scene M_cam_from_uv (exact RQ factorisation incl. tilt-shift)',
                'rgb': 'tone-mapped preview JPEG (not HDR)', 'normals': 'computed from depth by the upstream loader (GT normals have unreliable orientation)'}

    def est_bytes_per_frame(self):
        return 0.32e6 + 0.5e6 / 8
