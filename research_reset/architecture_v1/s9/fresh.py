"""Stage a small, route/scene-held external diagnostic without bulk downloads."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import cv2
import numpy as np
import requests
from scipy.spatial.transform import Rotation, Slerp

from research_reset.data.remote_zip import Budget, RemoteZip
from . import data


MB_SOURCE = 'https://vision.middlebury.edu/stereo/data/scenes2021/zip/all.zip'
BOREAS = 'https://boreas.s3.us-west-2.amazonaws.com'
ROUTES = {
    'suburbs': 'boreas-2024-12-03-12-54',
    'industrial': 'boreas-2024-12-05-14-12',
    'skyway': 'boreas-2024-12-04-11-45',
    'tunnel_east': 'boreas-2024-12-04-14-28',
    'farm': 'boreas-2025-07-18-14-55',
}
INDOOR_SCENES = ('artroom', 'bandsaw', 'chess', 'ladder', 'pendulum', 'skates', 'traproom')
FRESH = data.SCRATCH / 'fresh'
CAP = 125_000_000


def fetch(session, url, budget, maximum):
    with session.get(url, stream=True, timeout=(15, 35), headers={'Accept-Encoding':'identity'}) as response:
        response.raise_for_status()
        expected = int(response.headers.get('Content-Length', maximum))
        if expected > maximum:
            raise ValueError(f'Object size {expected} exceeds {maximum}: {url}')
        budget.charge(url, expected)
        out = bytearray()
        for block in response.iter_content(1 << 16):
            if len(out)+len(block) > expected:
                raise ValueError(f'Object exceeded declared size: {url}')
            out.extend(block)
    return bytes(out)


def image(encoded):
    rgb = cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError('Invalid RGB image')
    return cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)


def pfm_header(f):
    if f.readline().strip() != b'Pf':
        raise ValueError('Expected grayscale PFM')
    w,h = (int(v) for v in f.readline().split())
    scale = float(f.readline())
    return h,w,scale


def pfm(encoded):
    f = io.BytesIO(encoded)
    h,w,scale = pfm_header(f)
    d = np.frombuffer(f.read(),dtype='<f4' if scale < 0 else '>f4').reshape(h,w)
    # Middlebury stores the raw disparity payload in pixels. Its PFM scale
    # metadata is not a multiplier to apply before the documented Z formula.
    return np.flipud(d),scale


def save(sample_id, rgb, gt, camera, metadata):
    if gt.shape != rgb.shape[:2] or gt.ndim != 2 or gt.dtype != np.float32:
        raise ValueError(f'Bad shape/dtype: {sample_id}')
    valid = np.isfinite(gt)&(gt>0)
    if valid.sum() < 1024:
        raise ValueError(f'Insufficient labels: {sample_id}')
    meta = dict(metadata, id=sample_id, hw=list(gt.shape), pixels=int(valid.sum()), label_units='metres_planar',
                label_min=float(gt[valid].min()), label_max=float(gt[valid].max()),
                rgb_sha256=sha256(rgb.tobytes()).hexdigest(), z_sha256=sha256(gt.tobytes()).hexdigest())
    path = FRESH/sample_id
    with path.with_suffix('.part').open('wb') as stream:
        np.savez_compressed(stream,rgb=rgb,gt=gt,camera=np.asarray(camera))
    path.with_suffix('.part').replace(path.with_suffix('.npz'))
    data.save_json(path.with_suffix('.json'),meta)
    print(json.dumps(meta),flush=True)


def stage_indoor(budget):
    z = RemoteZip(MB_SOURCE,budget)
    for group in INDOOR_SCENES:
        sample_id = f'middlebury_{group}'
        if (FRESH/f'{sample_id}.json').exists() and (FRESH/f'{sample_id}.npz').exists():
            old = json.loads((FRESH/f'{sample_id}.json').read_text())
            if old.get('label_units') == 'metres_planar':
                continue
            # Repair the first acquisition without re-fetching an image or full
            # disparity member: the old decoder multiplied by abs(header_scale).
            with z.z.open(old['members'][1]) as member:
                _,_,scale = pfm_header(member)
            with np.load(FRESH/f'{sample_id}.npz',allow_pickle=False) as cached:
                if sha256(cached['gt'].tobytes()).hexdigest() != old['z_sha256']:
                    raise ValueError(f'Staged array digest mismatch: {sample_id}')
                gt = cached['gt']*abs(scale)
                if np.max(gt) > 120 or not np.any(gt>0):
                    raise ValueError(f'Unreasonable indoor depth after PFM repair: {sample_id}')
                save(sample_id,cached['rgb'],gt,cached['camera'],
                     dict(old,pfm_header_scale=scale,unit_fix='inverse of first-pass PFM multiplier'))
            continue
        members = sorted(n for n in z.names() if re.fullmatch(fr'(?:[^/]+/)*{group}\d+/im0\.png',n))
        if not members:
            raise ValueError(f'No RGB member: {group}')
        prefix = members[0].rsplit('/',1)[0]
        names = [f'{prefix}/{key}' for key in ('calib.txt','disp0.pfm','im0.png')]
        if any(z.info(n).file_size > 40_000_000 for n in names):
            raise ValueError('Oversized ZIP member')
        cal, disparity, rgb = [z.read(n) for n in names]
        cfg = dict(line.split('=',1) for line in cal.decode().splitlines() if '=' in line)
        k = np.fromstring(cfg['cam0'].replace('[','').replace(']','').replace(';',' '),sep=' ').reshape(3,3)
        d,scale = pfm(disparity)
        d = d + float(cfg['doffs'])
        gt = np.divide(float(cfg['baseline'])*k[0,0]/1000,d,where=np.isfinite(d)&(d>0),
                       out=np.zeros_like(d,dtype=np.float32))
        if np.max(gt) > 120:
            raise ValueError(f'Unreasonable indoor depth: {sample_id}')
        save(sample_id,image(rgb),gt,[k[0,0],k[1,1],k[0,2],k[1,2]],
             {'family':'middlebury2021','scene':group,'dataset':MB_SOURCE,'members':names,
              'pfm_header_scale':scale,
              'member_sha256':[sha256(x).hexdigest() for x in (cal,disparity,rgb)]})


def poses(encoded):
    p = np.loadtxt(io.BytesIO(encoded),delimiter=',',skiprows=1)
    if p.ndim != 2 or p.shape[1] < 10 or np.any(np.diff(p[:,0])<=0):
        raise ValueError('Invalid Boreas pose sequence')
    return p


def stage_outdoor(session,budget,rebuild=False):
    for group, sequence in ROUTES.items():
        sample_id = f'boreas_{group}'
        if (FRESH/f'{sample_id}.json').exists() and (FRESH/f'{sample_id}.npz').exists() and not rebuild:
            continue
        base = f'{BOREAS}/{sequence}'
        def get(relative, maximum):
            path = FRESH/'raw'/sequence/relative
            if not path.exists():
                contents = fetch(session,f'{base}/{relative}',budget,maximum)
                path.parent.mkdir(parents=True,exist_ok=True)
                pending = path.with_suffix('.part')
                pending.write_bytes(contents)
                pending.replace(path)
            if path.stat().st_size > maximum:
                raise ValueError(f'Oversized cached object: {path}')
            return path.read_bytes()
        lidar_pose_path = 'applanix/lidar_poses.csv'
        cam_pose_path = 'applanix/camera_poses.csv'
        tx_path = 'calib/T_camera_lidar.txt'
        p_path = 'calib/P_camera.txt'
        cam = poses(get(cam_pose_path,8_000_000))
        lidar = poses(get(lidar_pose_path,8_000_000))
        extrinsic = np.loadtxt(io.BytesIO(get(tx_path,4096))).reshape(4,4)
        pmat = np.loadtxt(io.BytesIO(get(p_path,4096)))
        if pmat.shape == (4,4) and np.allclose(pmat[3],[0,0,0,1]):
            pmat = pmat[:3]
        if pmat.shape != (3,4) or not np.allclose(pmat[2],[0,0,1,0]):
            raise ValueError(f'Unexpected rectified projection: {sequence}')
        # One deterministically selected midpoint image per physical route.
        ct = int(cam[len(cam)//2,0])
        lt = int(lidar[np.argmin(abs(lidar[:,0]-ct)),0])
        if abs(ct-lt) > 65_000:
            raise ValueError(f'Unmatched sensor timestamps {ct}, {lt}')
        rel_rgb, rel_cloud = f'camera/{ct}.png',f'lidar/{lt}.bin'
        rgb_data = get(rel_rgb,7_500_000)
        lidar_data = get(rel_cloud,9_000_000)
        rgb = image(rgb_data)
        cloud = np.frombuffer(lidar_data,dtype='<f4').reshape(-1,6)
        cloud = cloud[np.isfinite(cloud).all(1)]
        h,w = rgb.shape[:2]
        # Reuse the official yaw-pitch-roll convention. Round point times to 1 ms
        # so one Slerp rotation is evaluated for each distinct millisecond.
        knot = (lidar[:,0]-lt)/1e6
        nearby = abs(knot) < 1.
        knot = knot[nearby]
        ref = (ct-lt)/1e6
        rotation = Slerp(knot,Rotation.from_euler('XYZ',-lidar[nearby,7:10]))
        xyz = lidar[nearby,1:4]
        times, inv = np.unique(np.round(cloud[:,-1].astype(np.float64),3),return_inverse=True)
        all_times = np.append(times,ref)
        if all_times.max() > knot[-1] or all_times.min() < knot[0]:
            raise ValueError(f'LiDAR point times outside pose interval: {all_times[[0,-2,-1]]}')
        rot = rotation(all_times).as_matrix()
        trans = np.column_stack([np.interp(all_times,knot,xyz[:,i]) for i in range(3)])
        world = np.einsum('nij,nj->ni',rot[inv],cloud[:,:3]) + trans[inv]
        lidar_at_camera = np.einsum('ni,ij->nj',world-trans[-1],rot[-1])
        cam_xyz = np.einsum('ni,ji->nj',lidar_at_camera,extrinsic[:3,:3]) + extrinsic[:3,3]
        mask = (cam_xyz[:,2]>.5)&(cam_xyz[:,2]<160)
        cam_xyz = cam_xyz[mask]
        if not np.isfinite(cam_xyz).all():
            raise ValueError(f'Nonfinite projected cloud: {sample_id}')
        projected = np.einsum('ni,ji->nj',cam_xyz,pmat[:,:3]) + pmat[:,3]
        xy = np.rint(projected[:,:2]/projected[:,2:]).astype(np.int32)
        front = (xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)&(projected[:,2]>0)
        depth = np.full((h,w),np.inf,dtype=np.float32)
        np.minimum.at(depth,(xy[front,1],xy[front,0]),cam_xyz[front,2].astype(np.float32))
        depth[~np.isfinite(depth)] = 0
        save(sample_id,rgb,depth,[pmat[0,0],pmat[1,1],pmat[0,2],pmat[1,2]],
             {'family':'boreas_rt','scene':group,'dataset':base,
              'camera':ct,'lidar':lt,'camera_lidar_ms':abs(ct-lt)/1000,
              'sources':[rel_rgb,rel_cloud,cam_pose_path,lidar_pose_path,tx_path,p_path],
              'rgb_object_sha256':sha256(rgb_data).hexdigest(),'lidar_sha256':sha256(lidar_data).hexdigest()})


def validate(budget):
    """Independent stereo rewarp and pose/extrinsic cross-check before interpreting raw metrics."""
    left_meta = json.loads((FRESH/'middlebury_chess.json').read_text())
    right_path = FRESH/'chess_right.png'
    z = RemoteZip(MB_SOURCE,budget)
    right_name = left_meta['members'][-1].replace('im0.png','im1.png')
    if not right_path.exists():
        if z.info(right_name).compress_size > min(4_000_000,CAP-budget.state['bytes']-300_000):
            raise ValueError('Right view would exceed the validation transfer allowance')
        right_path.write_bytes(z.read(right_name))
    cfg = dict(line.split('=',1) for line in z.read(left_meta['members'][0]).decode().splitlines() if '=' in line)
    with np.load(FRESH/'middlebury_chess.npz',allow_pickle=False) as f:
        left,gt,focal = f['rgb'],f['gt'],f['camera'][0]
    right = image(right_path.read_bytes())
    d = np.divide(focal*float(cfg['baseline'])/1000,gt,out=np.zeros_like(gt),where=gt>0)-float(cfg['doffs'])
    y,x = np.mgrid[:gt.shape[0],:gt.shape[1]].astype(np.float32)
    mask = (gt>0)&(x-abs(d)>1)&(x+abs(d)<gt.shape[1]-2)
    l = cv2.cvtColor(left,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    r = cv2.cvtColor(right,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    residual = {}
    for name,b in (('no_warp',0.),('expected',-1.),('flipped',1.)):
        warped = cv2.remap(r,x+b*d,y,cv2.INTER_LINEAR)
        residual[name] = float(np.median(abs(warped[mask]-l[mask])))
    if residual['expected'] >= min(residual['no_warp'],residual['flipped']):
        raise ArithmeticError(f'Unexpected disparity reprojection error: {residual}')
    output = {'middlebury_chess':{'median_luma_error':residual,'n_pixels':int(mask.sum()),
                                 'right_sha256':sha256(right_path.read_bytes()).hexdigest()}}
    for group,sequence in ROUTES.items():
        row = json.loads((FRESH/f'boreas_{group}.json').read_text())
        raw = FRESH/'raw'/sequence
        c = poses((raw/'applanix/camera_poses.csv').read_bytes())
        l = poses((raw/'applanix/lidar_poses.csv').read_bytes())
        ct = row['camera']
        camera = c[c[:,0]==ct][0]
        near = abs(l[:,0]-ct) < 300_000
        xyz = l[near,1:4]
        t = (l[near,0]-ct)/1e6
        lidar = np.eye(4)
        lidar[:3,:3] = Slerp(t,Rotation.from_euler('XYZ',-l[near,7:10]))([0.]).as_matrix()[0]
        lidar[:3,3] = [np.interp(0.,t,xyz[:,i]) for i in range(3)]
        lidar_from_camera = np.linalg.inv(np.loadtxt(raw/'calib/T_camera_lidar.txt'))
        test = lidar @ lidar_from_camera
        c_rot = Rotation.from_euler('XYZ',-camera[7:10])
        output[group] = dict(camera_pose_translation_m=float(np.linalg.norm(test[:3,3]-camera[1:4])),
                             camera_pose_rotation_deg=float(np.degrees((Rotation.from_matrix(test[:3,:3])
                                                                         * c_rot.inv()).magnitude())))
    data.save_json(data.HERE/'results'/'external_label_checks.json',output)
    print(json.dumps(output),flush=True)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family',choices=('indoor','outdoor','validate'))
    parser.add_argument('--rebuild',action='store_true')
    args = parser.parse_args(argv[1:])
    FRESH.mkdir(parents=True,exist_ok=True)
    budget = Budget(FRESH/'transfer_budget.json',CAP)
    if args.family == 'indoor':
        stage_indoor(budget)
    elif args.family == 'validate':
        validate(budget)
    else:
        with requests.Session() as session:
            stage_outdoor(session,budget,args.rebuild)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
