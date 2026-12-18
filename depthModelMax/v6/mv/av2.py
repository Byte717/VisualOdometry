"""Argoverse 2 sensor-dataset multi-view geometry: metric ego poses (city frame, metres), sensor extrinsics, intrinsics (images are rectilinear: session 1 verified pinhole fits all
8 camera types), moving-object cuboids. Conventions follow the AV2 user guide: city_SE3_egovehicle(t), egovehicle_SE3_sensor; annotations are cuboids in the EGO frame at the
lidar timestamp. Pose between pose-rows is interpolated (linear translation, normalised-lerp quaternion) exactly as the cohort's depth projection did."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T_of(q, t):
    T = np.eye(4); T[:3, :3] = quat_to_R(np.asarray(q, float)); T[:3, 3] = t
    return T


class Log:
    def __init__(self, root, log_id):
        d = Path(root) / log_id
        self.id = log_id
        self.intr = pd.read_feather(d / 'intrinsics.feather').set_index('sensor_name')
        ext = pd.read_feather(d / 'egovehicle_SE3_sensor.feather').set_index('sensor_name')
        self.ego_T_sensor = {n: T_of([r.qw, r.qx, r.qy, r.qz], [r.tx_m, r.ty_m, r.tz_m]) for n, r in ext.iterrows()}
        self.poses = pd.read_feather(d / 'city_SE3_egovehicle.feather').sort_values('timestamp_ns').reset_index(drop=True)
        self._T = self.poses.timestamp_ns.values
        self._p = self.poses[['qw', 'qx', 'qy', 'qz', 'tx_m', 'ty_m', 'tz_m']].values
        ann = d / 'annotations.feather'
        self.ann = pd.read_feather(ann) if ann.exists() else None

    def city_T_ego(self, ts):
        i = int(np.searchsorted(self._T, ts))
        if i < len(self._T) and self._T[i] == ts:
            r = self._p[i]
            return T_of(r[:4], r[4:])
        i = min(max(i, 1), len(self._T) - 1)
        a, b = self._p[i - 1], self._p[i]
        f = (ts - self._T[i - 1]) / max(self._T[i] - self._T[i - 1], 1)
        qa, qb = a[:4], b[:4]
        if qa @ qb < 0:
            qb = -qb
        q = (1 - f) * qa + f * qb
        return T_of(q / np.linalg.norm(q), (1 - f) * a[4:] + f * b[4:])

    def T_wc(self, sensor, ts):
        """city <- camera at time ts (world = city frame, metres)."""
        return self.city_T_ego(ts) @ self.ego_T_sensor[sensor]

    def K_native(self, sensor):
        r = self.intr.loc[sensor]
        return (float(r.fx_px), float(r.fy_px), float(r.cx_px), float(r.cy_px)), (int(r.height_px), int(r.width_px))

    def ego_displacement(self, t0, t1):
        return float(np.linalg.norm(self.city_T_ego(t1)[:3, 3] - self.city_T_ego(t0)[:3, 3]))

    def moving_tracks(self, speed_thresh=0.5):
        """Track ids whose city-frame centre moves faster than speed_thresh m/s between any two consecutive annotated timestamps (ego motion removed via poses)."""
        if self.ann is None or len(self.ann) == 0:
            return set()
        a = self.ann.sort_values(['track_uuid', 'timestamp_ns'])
        moving = set()
        cache = {}
        for uid, g in a.groupby('track_uuid'):
            if len(g) < 2:
                continue
            ts = g.timestamp_ns.values
            c = []
            for t, (x, y, z) in zip(ts, g[['tx_m', 'ty_m', 'tz_m']].values):
                if t not in cache:
                    cache[t] = self.city_T_ego(t)
                c.append(cache[t][:3, :3] @ np.array([x, y, z]) + cache[t][:3, 3])
            c = np.array(c)
            dt = np.diff(ts) / 1e9
            v = np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(dt, 1e-3)
            if np.nanmax(v) > speed_thresh:
                moving.add(uid)
        return moving

    def moving_cuboid_mask(self, sensor, ts, K, hw, moving, ann_window_ns=60_000_000, inflate=1.15):
        """Boolean (H,W) mask of pixels inside the convex hull of the projected 8 corners of every MOVING-track cuboid annotated within +-ann_window of ts (annotations are at
        10 Hz lidar times). K pixel-centre intrinsics of the (possibly rescaled) image, hw its size."""
        import cv2
        h, w = hw
        mask = np.zeros((h, w), np.uint8)
        if self.ann is None:
            return mask.astype(bool)
        a = self.ann[(self.ann.timestamp_ns >= ts - ann_window_ns) & (self.ann.timestamp_ns <= ts + ann_window_ns) & self.ann.track_uuid.isin(moving)]
        if len(a) == 0:
            return mask.astype(bool)
        T_cam_ego = np.linalg.inv(self.ego_T_sensor[sensor])
        sign = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        fx, fy, cx, cy = K
        for r in a.itertuples():
            T_ego_box = T_of([r.qw, r.qx, r.qy, r.qz], [r.tx_m, r.ty_m, r.tz_m])
            corners = (sign * np.array([r.length_m, r.width_m, r.height_m]) / 2 * inflate)
            Pc = (T_cam_ego @ T_ego_box @ np.c_[corners, np.ones(8)].T)[:3].T
            if (Pc[:, 2] <= 0.1).all():
                continue
            Pc[:, 2] = np.maximum(Pc[:, 2], 0.1)
            uv = np.c_[fx * Pc[:, 0] / Pc[:, 2] + cx, fy * Pc[:, 1] / Pc[:, 2] + cy]
            hull = cv2.convexHull(np.round(uv).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
        return mask.astype(bool)
