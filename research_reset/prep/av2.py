"""Argoverse 2 Sensor dataset (CC BY-NC-SA 4.0 + Argoverse Terms of Use, accepted by the owner): anonymous public S3 bucket `argoverse` read over HTTPS, one object at
a time (calibration feathers, one LiDAR sweep feather ~1 MB, ring-camera JPEGs ~0.3 MB).  No `s5cmd`/AWS account needed.

Label = a single LiDAR sweep (ego frame at the sweep time) transformed through the city frame into the camera at its own timestamp (ego-pose interpolation as in
the AV2 user guide) and z-buffered into a SPARSE planar depth map (`adapters.lidar_to_depth`).  NOT MoGe-2's completed/refined depth (unavailable): occlusion leakage and
moving objects (camera/lidar offset <= ~25 ms) are not filtered.  V6-locked logs (confirm/final buckets) are never listed for fetching."""
from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from typing import Dict, List

import numpy as np
from PIL import Image

from research_reset.data import interface as DI
from research_reset.prep import net
from research_reset.prep.common import Dataset, Group, Item, v6_locked
from research_reset.training.adapters import lidar_to_depth

BUCKET = 'https://argoverse.s3.amazonaws.com/'
ROOT = 'datasets/av2/sensor/'
NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
RING = ['ring_front_center', 'ring_front_left', 'ring_front_right', 'ring_rear_left', 'ring_rear_right', 'ring_side_left', 'ring_side_right']


def quat_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T_of(q, t):
    T = np.eye(4); T[:3, :3] = quat_to_R(q); T[:3, 3] = t
    return T


class Poses:
    """city_SE3_egovehicle(t) with linear translation / normalised-lerp quaternion interpolation between rows."""

    def __init__(self, df):
        df = df.sort_values('timestamp_ns').reset_index(drop=True)
        self.t = df.timestamp_ns.values
        self.p = df[['qw', 'qx', 'qy', 'qz', 'tx_m', 'ty_m', 'tz_m']].values

    def __call__(self, ts):
        i = int(np.searchsorted(self.t, ts))
        if i < len(self.t) and self.t[i] == ts:
            r = self.p[i]; return T_of(r[:4], r[4:])
        i = min(max(i, 1), len(self.t) - 1)
        a, b = self.p[i - 1], self.p[i]
        f = (ts - self.t[i - 1]) / max(self.t[i] - self.t[i - 1], 1)
        qa, qb = a[:4], b[:4]
        if qa @ qb < 0:
            qb = -qb
        q = (1 - f) * qa + f * qb
        return T_of(q / np.linalg.norm(q), (1 - f) * a[4:] + f * b[4:])


def project_sweep(points_ego, lidar_ts, cam_ts, poses, ego_T_cam, K, hw):
    """Sparse planar depth of a lidar sweep in the camera at cam_ts.  Returns (depth, valid)."""
    T_city_ego_l, T_city_ego_c = poses(lidar_ts), poses(cam_ts)
    T_cam_ego_l = np.linalg.inv(T_city_ego_c @ ego_T_cam) @ T_city_ego_l
    pc = points_ego @ T_cam_ego_l[:3, :3].T + T_cam_ego_l[:3, 3]
    return lidar_to_depth(pc, K, hw)


class Argoverse2(Dataset):
    name = 'Argoverse2'
    licence = 'CC BY-NC-SA 4.0 + Argoverse Terms of Use (accepted by the owner)'
    licence_ref = 'https://www.argoverse.org/about.html#terms-of-use'

    def _ls(self, prefix, delim='/'):
        out_p, out_k, tok = [], [], None
        while True:
            params = {'list-type': '2', 'prefix': prefix, 'delimiter': delim, 'max-keys': 1000}
            if tok:
                params['continuation-token'] = tok
            r = self.store.session.get(BUCKET, params=params, timeout=60); r.raise_for_status()
            t = ET.fromstring(r.text)
            out_p += [c.find('s:Prefix', NS).text for c in t.findall('s:CommonPrefixes', NS)]
            out_k += [(c.find('s:Key', NS).text, int(c.find('s:Size', NS).text)) for c in t.findall('s:Contents', NS)]
            tok = t.findtext('s:NextContinuationToken', namespaces=NS)
            if not tok:
                return out_p, out_k

    def _logs(self):
        p = self.raw / 'av2' / 'logs.json'
        if not p.exists():
            logs = []
            for split in ('train', 'val'):
                pre, _ = self._ls(f'{ROOT}{split}/')
                logs += [(split, x.rstrip('/').split('/')[-1]) for x in pre]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(logs))
        return json.loads(p.read_text())

    def plan(self, n_frames, mode, seed=0) -> List[Group]:
        per_sweep = 3 if mode == 'sample' else 7          # cameras per sweep
        sweeps = 1 if mode == 'sample' else 6
        per_group = per_sweep * sweeps
        n_groups = 2 if mode == 'sample' else max(1, -(-n_frames // per_group))
        logs = [(s, l) for s, l in self._logs() if not v6_locked('Argoverse2', l)]
        pick = net.deterministic_pick(logs, lambda x: x[1], n_groups, f'av2{seed}')
        return [Group('Argoverse2', l, [], {'split': s, 'sweeps': sweeps, 'cams': RING[:per_sweep] if mode == 'sample' else RING}) for s, l in pick]

    def _url(self, g, rel):
        return f"{BUCKET}{ROOT}{g.info['split']}/{g.scene}/{rel}"

    def fetch(self, group: Group) -> None:
        d = self.raw / 'av2' / group.scene
        done = d / 'frames.json'
        if done.exists():
            group.items = [Item('Argoverse2', group.scene, f, info) for f, info in json.loads(done.read_text())]
            return
        for f in ('calibration/intrinsics.feather', 'calibration/egovehicle_SE3_sensor.feather', 'city_SE3_egovehicle.feather'):
            self.store.get_file(self._url(group, f), d / f, note='av2 calibration/pose')
        pre = f"{ROOT}{group.info['split']}/{group.scene}/sensors/"
        _, lid = self._ls(pre + 'lidar/')
        lts = sorted(int(re.search(r'(\d+)\.feather$', k).group(1)) for k, _ in lid)
        pick = net.deterministic_pick(lts[3:-3], lambda t: f'{group.scene}{t}', group.info['sweeps'], 'av2-sweeps')
        cam_ts = {}
        for cam in group.info['cams']:
            _, ks = self._ls(pre + f'cameras/{cam}/')
            cam_ts[cam] = sorted(int(re.search(r'(\d+)\.jpg$', k).group(1)) for k, _ in ks)
        items = []
        for lt in sorted(pick):
            self.store.get_file(self._url(group, f'sensors/lidar/{lt}.feather'), d / 'lidar' / f'{lt}.feather', note='av2 lidar sweep')
            for cam in group.info['cams']:
                ts = cam_ts[cam]
                j = int(np.argmin([abs(t - lt) for t in ts]))
                if abs(ts[j] - lt) > 40_000_000:                    # camera frame must be within 40 ms of the sweep
                    continue
                self.store.get_file(self._url(group, f'sensors/cameras/{cam}/{ts[j]}.jpg'), d / 'cameras' / cam / f'{ts[j]}.jpg', note='av2 ring camera image')
                items.append((f'{cam}_{ts[j]}', {'cam': cam, 'cam_ts': ts[j], 'lidar_ts': lt}))
        done.write_text(json.dumps(items))
        group.items = [Item('Argoverse2', group.scene, f, info) for f, info in items]

    def _calib(self, scene):
        import pandas as pd
        d = self.raw / 'av2' / scene
        c = getattr(self, '_c', {})
        if scene not in c:
            intr = pd.read_feather(d / 'calibration' / 'intrinsics.feather').set_index('sensor_name')
            ext = pd.read_feather(d / 'calibration' / 'egovehicle_SE3_sensor.feather').set_index('sensor_name')
            poses = Poses(pd.read_feather(d / 'city_SE3_egovehicle.feather'))
            c[scene] = (intr, {n: T_of([r.qw, r.qx, r.qy, r.qz], [r.tx_m, r.ty_m, r.tz_m]) for n, r in ext.iterrows()}, poses)
            self._c = c
        return c[scene]

    def load(self, item: Item):
        import pandas as pd
        i = item.info
        d = self.raw / 'av2' / item.scene
        intr, ego_T, poses = self._calib(item.scene)
        r = intr.loc[i['cam']]
        jpg = (d / 'cameras' / i['cam'] / f"{i['cam_ts']}.jpg").read_bytes()
        rgb = np.array(Image.open(io.BytesIO(jpg)).convert('RGB'))
        h, w = int(r.height_px), int(r.width_px)
        assert rgb.shape[:2] == (h, w), (rgb.shape, (h, w))
        K = DI.K_from_vector([r.fx_px, r.fy_px, r.cx_px, r.cy_px])
        sweep = pd.read_feather(d / 'lidar' / f"{i['lidar_ts']}.feather")
        pts = sweep[['x', 'y', 'z']].values.astype(np.float64)
        depth, valid = project_sweep(pts, i['lidar_ts'], i['cam_ts'], poses, ego_T[i['cam']], K, (h, w))
        s = DI.DepthSample(rgb=rgb, depth=depth, valid=valid, K=K, depth_type='planar', dataset='Argoverse2', scene=item.scene, camera=i['cam'],
                           sample_id=f"Argoverse2/{item.scene}/{item.frame}", gt_source='lidar', split='train', exposure='training',
                           meta={'lidar_ts': i['lidar_ts'], 'cam_ts': i['cam_ts'], 'dt_ms': (i['cam_ts'] - i['lidar_ts']) / 1e6, 'n_points': int(len(pts)),
                                 'k1k2k3': [float(r.k1), float(r.k2), float(r.k3)]})
        return s, {'jpeg': jpg, 'points_ego': pts}

    def cleanup(self, group):
        import shutil
        for sub in ('lidar', 'cameras'):
            shutil.rmtree(self.raw / 'av2' / group.scene / sub, ignore_errors=True)

    def conventions(self):
        return {'raw_depth': 'none: single LiDAR sweep (ego frame, metres) projected into the ring camera at its timestamp via city-frame ego poses', 'converted': 'sparse planar z, metres; 0 = unknown',
                'intrinsics': 'intrinsics.feather pinhole (images are rectilinear; k1-k3 recorded, not applied: V6 session 1 verified the pinhole fit)',
                'label_source': 'raw single sweep, NOT MoGe-2 completed depth; occlusion leakage and motion not filtered', 'v6_exclusion': 'log ids in V6 confirm/final buckets are never fetched'}

    def est_bytes_per_frame(self):
        return 0.33e6 + 1.0e6 / 7
