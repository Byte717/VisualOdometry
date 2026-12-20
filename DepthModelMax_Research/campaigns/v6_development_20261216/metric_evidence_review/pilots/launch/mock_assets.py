"""Builds a complete MOCK world under a directory outside the real research tree: campaign manifests, synthetic RGB + GT depth samples, a session-style cache for the mock
foundations, a fake download ledger, a 'remote' directory served through file:// URLs, a tiny repo for the source-snapshot test, and an AUTHORIZATION.json granting every action.
Used only with PILOTS_MOCK_ROOT=<dir>. Nothing here touches the real campaign.

  python -B -m pilots.launch.mock_assets <dir> [--groups 21]
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from ..common import runtime as RT, sampling
from . import mock_models as MM

FAMILIES = [('av2_ring', 'av2', 'av2/ring_front_center', 0.95, 0.00, 21), ('sun_kv1', 'sunrgbd', 'sunrgbd/kv1/520.5', 1.10, 0.05, 21),
            ('sun_kv2', 'sunrgbd', 'sunrgbd/kv2/529.5', 1.25, -0.04, 21), ('arkit_ipad', 'arkitscenes', 'arkitscenes/ipad_wide', 1.05, 0.08, 21), ('tum_fr1', 'tum', 'tum/fr1/517.3', 1.00, 0.10, 3)]
GEOCALIB_SHA = '1dedb29f94fc11b896c5f572005978aeebccd67f'


def _png_bytes(arr):
    import cv2
    ok, buf = cv2.imencode('.png', arr)
    assert ok
    return buf.tobytes()


def _view(rng, f_true, ell_mean, h, w, present_prob=0.85, atypical=0.0):
    p = {'ell': float(np.clip(rng.normal(ell_mean, 0.07), -0.45, 0.45)), 'delta_solver': float(rng.normal(-0.06, 0.04)), 'f_true': f_true, 'wall_z': float(rng.uniform(4, 8)),
         'obj_z': float(rng.uniform(2.5, 4.0)), 'cam_h': float(rng.uniform(1.2, 1.6))}
    from ..common import resolve as R
    u, v = R.uv_grid(h, w)
    present = rng.random() < present_prob
    H, x0 = 1.68 * float(np.exp(rng.normal(0, 0.06))), float(rng.uniform(-0.4, 0.4))
    atyp = bool(rng.random() < atypical)
    if atyp:
        H = 2.6                                                   # an atypically large 'person' (giant statue / mis-scaled object): the prior is wrong by +0.44 log
    f, zo, ch = p['f_true'], p['obj_z'], p['cam_h']
    mask = (u >= f * (x0 - 0.25) / zo) & (u <= f * (x0 + 0.25) / zo) & (v >= f * (ch - H) / zo) & (v <= f * ch / zo) if present else np.zeros((h, w), bool)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[...] = (90 + (rng.random((h, w, 1)) * 40)).astype(np.uint8)            # noisy grey; never pure red
    rgb[..., 2] = np.minimum(rgb[..., 2], 150)
    rgb[mask] = (255, 0, 0)
    return p, mask, MM.embed(rgb, p), (H if present else None), (atyp and present)


def build(root, groups=21, per_group=1, seed=0, h=96, w=128, atypical_fraction=0.08):
    root = Path(root).resolve()
    prev = os.environ.get('PILOTS_MOCK_ROOT')
    os.environ['PILOTS_MOCK_ROOT'] = str(root)
    try:
        RT.mock_root()                                                       # validates: outside the real research tree
        return _build(root, groups, per_group, seed, h, w, atypical_fraction)
    finally:
        if prev is None:
            os.environ.pop('PILOTS_MOCK_ROOT', None)
        else:
            os.environ['PILOTS_MOCK_ROOT'] = prev


def _build(root, groups, per_group, seed, h, w, atypical_fraction):
    import cv2
    rng = np.random.default_rng(seed)
    camp, scr = root / 'campaign', root / 'scratch'
    (camp / 'manifests').mkdir(parents=True, exist_ok=True)
    recs = {}
    truth = {}
    for fam, ds, cam, f_true, ell_mean, n_groups in FAMILIES:
        n_groups = groups if n_groups == 21 else n_groups
        d = scr / 'data' / ds
        d.mkdir(parents=True, exist_ok=True)
        for g in range(n_groups):
            for i in range(per_group):
                vid = f'mock_{fam}_{g:02d}_{i}'
                p, mask, rgb, H, atyp = _view(rng, f_true, ell_mean, h, w, atypical=atypical_fraction)
                Z = MM.depth_layout(h, w, p, mask)
                (d / f'{vid}.jpg').write_bytes(_png_bytes(rgb[:, :, ::-1]))          # PNG bytes under a .jpg name: cv2.imread sniffs content; lossless so the watermark survives
                (d / f'{vid}.png').write_bytes(_png_bytes(np.clip(np.round(Z * 256), 1, 65535).astype(np.uint16)))
                fx = f_true * 0.5 * np.hypot(h, w)
                bucket = 'train' if g % 5 < 3 else 'dev'
                recs.setdefault(ds, []).append({'id': vid, 'dataset': ds, 'camera_id': cam, 'group': f'{fam}-g{g:02d}', 'bucket': bucket, 'K': [fx, fx, w / 2 - 0.5, h / 2 - 0.5], 'hw': [h, w]})
                truth[vid] = {'family': fam, 'ell': p['ell'], 'person_height': H, 'atypical': atyp, 'params': p}
    for ds, rows in recs.items():
        (camp / 'manifests' / f'{ds}_samples.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    # ---- session-style evaluation cache for the mock foundations (what V6 cache.extract would hold), produced by the SAME code path as a dense pass
    allrecs = [r for rows in recs.values() for r in rows]
    for fname in ('A.vitl', 'foundationgeo', 'depthpro2-l'):
        fm = MM.MockFoundation(fname)
        cdir = scr / 'cache' / fname
        cdir.mkdir(parents=True, exist_ok=True)
        man = []
        for r in allrecs:
            if fname == 'depthpro2-l' and r['bucket'] != 'dev':
                continue
            rgb = cv2.imread(str(scr / 'data' / r['dataset'] / f"{r['id']}.jpg"))[:, :, ::-1].copy()
            Z = cv2.imread(str(scr / 'data' / r['dataset'] / f"{r['id']}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
            img, Kf = MM.mock_feed(rgb, r['K'])
            raw = fm.raw(img, None)
            ru, rk = fm.metric(raw, None), fm.metric(raw, Kf)
            r2 = np.random.default_rng(int(hashlib.sha256(r['id'].encode()).hexdigest()[:8], 16))
            pick = np.sort(r2.choice(h * w, 300, replace=False))
            yx = np.stack([((pick // w) + .5) / h, ((pick % w) + .5) / w], 1).astype(np.float32)
            np.savez_compressed(cdir / f"{r['id']}.npz", gt=Z.ravel()[pick], yx=yx, logD_u=sampling.log_depth_at(ru['depth'], yx).astype(np.float32),
                                logD_k=sampling.log_depth_at(rk['depth'], yx).astype(np.float32), scalars=np.array(json.dumps({'focal_u': ru['focal'], 'focal_true': rk['focal'], 'hw_fed': [h, w]})))
            man.append({'view_id': r['id'], 'id': r['id'], 'view': 'orig', 'crop_frac': None, 'dataset': r['dataset'], 'camera_id': r['camera_id'], 'group': r['group'], 'bucket': r['bucket']})
        (camp / 'manifests' / f'cache_{fname}.jsonl').write_text('\n'.join(json.dumps(m) for m in man))
    # ---- ledger, authorisation, remote assets, tiny repo
    (camp / 'download_ledger.json').write_text(json.dumps({'campaign': 'mock', 'limit_bytes': 50_000_000, 'downloaded_bytes_total': 1_000_000, 'entries': []}))
    (root / 'AUTHORIZATION.json').write_text(json.dumps({'granted_by': 'mock owner', 'date': '2026-12-17', 'primary_session_idle_confirmed': True,
                                                         'actions': ['cpu_analysis', 'download_geocalib', 'download_groundingdino_sam2', 'download_kornia_target', 'inference_cpu', 'inference_mps',
                                                                     'foundation_dense_pass', 'foundation_weights_read']}))
    remote = root / 'remote'
    (remote / 'dino').mkdir(parents=True, exist_ok=True)
    (remote / 'sam').mkdir(exist_ok=True)
    rr = np.random.default_rng(99)
    blobs = {'geocalib-pinhole.tar': rr.bytes(4096), 'dino/model.safetensors': rr.bytes(3000), 'dino/config.json': b'{"mock": true}', 'sam/model.safetensors': rr.bytes(2500), 'sam/config.json': b'{"mock": true}'}
    for k, b in blobs.items():
        (remote / k).write_bytes(b)
    zp = remote / 'GeoCalib.zip'
    with zipfile.ZipFile(zp, 'w') as z:
        z.writestr(f'GeoCalib-{GEOCALIB_SHA}/geocalib/__init__.py', '# mock GeoCalib source\n')
    blobs['GeoCalib.zip'] = zp.read_bytes()
    A = lambda k, dest, action, lic: {'url': (remote / k).as_uri(), 'dest_rel': dest, 'bytes': len(blobs[k]), 'sha256': hashlib.sha256(blobs[k]).hexdigest(), 'action': action, 'license': lic}
    (remote / 'assets.json').write_text(json.dumps({
        'PA': [A('geocalib-pinhole.tar', 'weights/geocalib-pinhole.tar', 'download_geocalib', 'mock'), A('GeoCalib.zip', f'src/GeoCalib-{GEOCALIB_SHA}.zip', 'download_geocalib', 'mock')],
        'PB': [A('dino/model.safetensors', 'weights/grounding-dino-base/model.safetensors', 'download_groundingdino_sam2', 'mock'), A('dino/config.json', 'weights/grounding-dino-base/config.json', 'download_groundingdino_sam2', 'mock'),
               A('sam/model.safetensors', 'weights/sam2.1-hiera-large/model.safetensors', 'download_groundingdino_sam2', 'mock'), A('sam/config.json', 'weights/sam2.1-hiera-large/config.json', 'download_groundingdino_sam2', 'mock')]}))
    rp = root / 'repo' / 'depthModelMax' / 'v6'
    rp.mkdir(parents=True, exist_ok=True)
    (rp / 'mock_module.py').write_text('VALUE = 1\n')
    (root / 'truth.json').write_text(json.dumps(truth))                      # for TESTS only (not read by any pilot code)
    if (root / 'calls.jsonl').exists():
        (root / 'calls.jsonl').unlink()
    return {'root': str(root), 'views': len(allrecs)}


def main(argc, *argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--groups', type=int, default=21)
    a = ap.parse_args(argv[1:argc])
    print(build(a.root, a.groups))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
