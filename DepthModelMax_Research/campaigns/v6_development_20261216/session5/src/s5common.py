"""Shared session-5 data access: view records (AV2 anchors/partners, ETH3D views), pair lists, GT-grid prediction maps from the inference cache."""
import json
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, data as D
from depthModelMax.v6.mv import av2, geometry as G

S5 = C.CAMPAIGN / 'session5'
CACHE = C.SCRATCH / 'session5_cache'
TOKENS = {'A.vitb': 1800, 'A.vitl': 1800, 'foundationgeo': 1378}


def av2_records():
    recs = {json.loads(l)['id']: json.loads(l) for l in (C.CAMPAIGN / 'manifests' / 'av2_samples.jsonl').read_text().splitlines()}
    return {k: v for k, v in recs.items() if v['bucket'] in ('train', 'dev')}


def av2_pairs():
    return [json.loads(l) for l in (S5 / 'manifests' / 'av2_pairs.jsonl').read_text().splitlines() if json.loads(l)['partner']]


def usable_eth3d_scene(scene):
    """ETH3D scenes use the V6 partition rule sha256('v6split1:eth3d:<scene>') mod 100; confirm/final scenes are locked and refused everywhere."""
    b = D.bucket('eth3d', scene)
    if b not in ('train', 'dev'):
        raise PermissionError(f'ETH3D scene {scene!r} is in the locked {b!r} partition')
    return b


def eth3d_records():
    p = S5 / 'manifests' / 'eth3d_views.jsonl'
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            r = json.loads(l)
            r['bucket'] = usable_eth3d_scene(r['scene'])
            out[r['id']] = r
    return out


_F = np.diag([1.0, -1.0, -1.0, 1.0])
_SKY_DEG = {'Up': 0.0, 'Left': -90.0, 'Right': 90.0, 'Down': 180.0}


def _Rz_deg(deg):
    a = np.deg2rad(deg)
    T = np.eye(4); T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


def ark_pose(rec):
    """Upright-camera T_wc of an ARKit E0 view under the convention frozen in e0/pose_convention.json (chosen on GT geometry, see e0_pose_convention.py)."""
    conv = json.loads((S5 / 'e0' / 'pose_convention.json').read_text())
    T_raw = np.array(rec['T_raw'])
    T = {0: T_raw, 1: np.linalg.inv(T_raw), 2: T_raw @ _F, 3: np.linalg.inv(T_raw) @ _F}[conv['base']]
    deg = {0: 0.0, 1: _SKY_DEG[rec['sky']], 2: -_SKY_DEG[rec['sky']]}[conv['rot_mode']]
    return T @ _Rz_deg(deg)


def ark_records():
    p = S5 / 'e0' / 'ark_views.jsonl'
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            r = json.loads(l)
            assert D.bucket('arkitscenes', r['visit']) == 'train', 'E0 reads ARKit train bucket only'
            out[r['id']] = r
    return out


def load_view(vid, cache=None):
    """Returns dict(id, rgb uint8, depth float32 (0 invalid; None for AV2 partners), K (centre convention), hw, T_wc (4x4 float64), dataset, group, bucket)."""
    import cv2
    if vid.startswith('ark_'):
        r = ark_records()[vid]
        if r['cohort']:
            rgb, depth = D.load_sample(C.SCRATCH / 'data' / 'arkitscenes', vid)
        else:
            import cv2
            rgb, depth = cv2.imread(str(S5 / 'data' / 'ark_e0' / f'{vid}.jpg'))[:, :, ::-1].copy(), None
        return {'id': vid, 'rgb': rgb, 'depth': depth, 'K': tuple(r['K']), 'hw': tuple(rgb.shape[:2]), 'T_wc': ark_pose(r), 'dataset': 'arkitscenes', 'group': r['visit'], 'bucket': 'train', 'cohort': r['cohort']}
    if vid.startswith('eth3d_'):
        r = eth3d_records()[vid]
        rgb, depth = D.load_sample(S5 / 'data' / 'eth3d_views' / r['scene'], vid)
        return {'id': vid, 'rgb': rgb, 'depth': depth, 'K': tuple(r['K']), 'hw': tuple(r['hw']), 'T_wc': np.array(r['T_wc']), 'dataset': 'eth3d', 'group': r['scene'], 'bucket': r['bucket']}
    recs = av2_records()
    if vid in recs:
        r = recs[vid]
        rgb, depth = D.load_sample(D.sample_dir(r), vid)
        cam = r['camera_id'].split('/')[1]
        lg = _log(r['group'])
        return {'id': vid, 'rgb': rgb, 'depth': depth, 'K': tuple(r['K']), 'hw': depth.shape, 'T_wc': lg.T_wc(cam, r['cam_ts']), 'dataset': 'av2', 'group': r['group'], 'bucket': r['bucket'],
                'camera': cam, 'ts': r['cam_ts']}
    # partner
    pm = {p['partner']: p for p in av2_pairs()}
    p = pm[vid]
    ra = recs[p['anchor']]
    img = cv2.imread(str(S5 / 'data' / 'av2_pairs' / f'{vid}.jpg'))[:, :, ::-1].copy()
    lg = _log(p['log'])
    return {'id': vid, 'rgb': img, 'depth': None, 'K': tuple(ra['K']), 'hw': img.shape[:2], 'T_wc': lg.T_wc(p['camera'], p['partner_ts']), 'dataset': 'av2', 'group': p['log'], 'bucket': p['bucket'],
            'camera': p['camera'], 'ts': p['partner_ts']}


_LOGS = {}


def _log(lid):
    if lid not in _LOGS:
        _LOGS[lid] = av2.Log(S5 / 'data' / 'av2_meta', lid)
    return _LOGS[lid]


def log_of(lid):
    return _log(lid)


def eth3d_pairs(min_inliers=300, max_per_view=4, min_baseline=0.15, scenes=None):
    """ETH3D pair list built from GT-GT co-visibility (planar-z GT reprojection inliers) -- computed on demand from view records."""
    import torch
    recs = eth3d_records()
    by = {}
    for vid, r in recs.items():
        if scenes is None or r['scene'] in scenes:
            by.setdefault(r['scene'], []).append(vid)
    pairs = []
    for scene, ids in by.items():
        views = {v: load_view(v) for v in ids}
        for a in ids:
            cand = []
            for b in ids:
                if a == b:
                    continue
                Ta, Tb = torch.from_numpy(views[a]['T_wc']), torch.from_numpy(views[b]['T_wc'])
                base = float((Ta[:3, 3] - Tb[:3, 3]).norm())
                if base < min_baseline:
                    continue
                out = G.consistency(torch.from_numpy(views[a]['depth']).double(), torch.from_numpy(views[b]['depth']).double(), views[a]['K'], views[b]['K'], G.rel_pose(Ta, Tb),
                                    occ_tol=0.03, band=0.15)
                n = int((out['cls'] == 5).sum())
                if n >= min_inliers:
                    cand.append((n, b, base))
            cand.sort(reverse=True)
            pairs += [{'anchor': a, 'partner': b, 'baseline_m': base, 'n_gt_inliers': n, 'scene': scene} for n, b, base in cand[:max_per_view]]
    return pairs


def pred_path(foundation, vid):
    return CACHE / foundation / f'{vid}.npz'


def load_pred(foundation, vid):
    z = np.load(pred_path(foundation, vid))
    return {k: z[k] for k in z.files}
