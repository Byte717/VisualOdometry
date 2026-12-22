"""Reacquire a byte-capped subset of the frozen S7 train/dev manifests."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading

import cv2
import numpy as np
from PIL import Image
import requests
import torch

from research_reset.prep import net
from research_reset.prep.arkit import ARKitScenes, BASE, ROT_K
from research_reset.prep.av2 import Argoverse2, ROOT as AV2_ROOT, project_sweep
from research_reset.prep.common import Group, Item, v6_locked
from research_reset.architecture_v1.s6.cohort import split
from research_reset.architecture_v1.s6.cache import inputs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRATCH = ROOT/'DepthModelMax_Research'/'.scratch'/'research_reset_s10'
ASSETS = SCRATCH/'data'
RAW = SCRATCH/'raw'
LEDGER = SCRATCH/'downloads.jsonl'
PLAN = HERE/'cohort_plan.json'
CAP = 180_000_000
DATASETS = ('ARKitScenes','Argoverse2')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path,payload):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


def chosen():
    directory = HERE.parent/'s7'
    groups = {(g['dataset'],g['scene'],g['role']):g for g in json.loads((directory/'groups.json').read_text())}
    eligible = defaultdict(list)
    for line in (directory/'frames.jsonl').read_text().splitlines():
        r = json.loads(line)
        name,scene,role = (r[k] for k in ('dataset','scene','role'))
        if name not in DATASETS or role not in ('train','dev'):
            continue
        if v6_locked(name,scene,r['info'].get('video')) or split(name,scene)!=role:
            raise PermissionError(f'Ineligible group: {scene}')
        g = groups[name,scene,role]
        if name == 'Argoverse2' and r['info']['cam']!='ring_front_left':
            continue
        r['origin'] = g['info'].get('split',g['info'].get('fold'))
        eligible[name,role,scene].append(r)
    result = []
    for dataset in DATASETS:
        for role,n in [('train',16),('dev',4)]:
            available = {s:items for (n_, r,s),items in eligible.items() if n_==dataset and r==role}
            scenes = sorted(available,key=lambda s:sha(f's10:scene:{s}'.encode()))[:n]
            if len(scenes)!=n:
                raise ValueError(f'Insufficient eligible groups {dataset} {role}')
            for i,scene in enumerate(scenes):
                candidates = available[scene]
                r = min(candidates,key=lambda item:sha(f"s10:frame:{item['frame']}".encode()))
                result.append(dict(r, subset='core' if role=='train' and i<8 else 'expanded'))
    return result


class Meter(requests.Session):
    lock = threading.Lock()
    used = 0

    def get(self,url,**kwargs):
        stream = kwargs.pop('stream',False)
        r = super().get(url,stream=True,**kwargs)
        amount = int(r.headers.get('Content-Length',512_000))
        with self.lock:
            if amount>14_000_000 or self.used+amount>CAP:
                r.close()
                raise net.BudgetExceeded(f'{url}: {amount}, {self.used}/{CAP}')
            type(self).used += amount
            with LEDGER.open('a') as f:
                print(json.dumps({'url':url,'range':r.request.headers.get('Range'),
                                  'charged_bytes':amount,'status':r.status_code}),file=f,flush=True)
        if stream:
            chunks = r.iter_content

            def bounded(*args, **kwargs):
                read = 0
                try:
                    for chunk in chunks(*args, **kwargs):
                        read += len(chunk)
                        if read > amount:
                            raise IOError(f'Unexpected response length: {url}')
                        yield chunk
                finally:
                    r.close()

            r.iter_content = bounded
        else:
            r._content = r.raw.read(amount+1)
            r._content_consumed = True
            r.close()
            if len(r._content)>amount:
                raise IOError(f'Unexpected response length: {url}')
        return r


def store():
    inst = net.Store(RAW,CAP)
    inst.session = Meter()
    inst.session.headers.update(net.UA)
    inst.charge = lambda _:None            # Meter meters the actual streamed response
    return inst


def write_member(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix('.part')
    pending.write_bytes(raw)
    pending.replace(path)


def arkit(s,r):
    spec = r['info']
    video,stamp,fold = (spec[k] for k in ('video','stamp','fold'))
    label_root = RAW/'arkitscenes'/video
    group = Group(r['dataset'],r['scene'],[],spec)
    dataset = ARKitScenes(s,RAW)
    names = [f'{video}/{kind}/{video}_{stamp}.png' for kind in ('wide','highres_depth','lowres_depth')]
    z = net.RemoteZip(s,dataset._zip_url(group))
    available = set(z.names())
    secondary = None
    for n,kind in zip(names,('wide','highres_depth','lowres_depth')):
        if n not in available and kind=='lowres_depth':
            continue
        p = label_root/kind/f'{video}_{stamp}.png'
        if not p.exists():
            write_member(p, z.read(n))
        if kind=='lowres_depth':
            secondary = np.array(Image.open(p)).astype(np.float32)*.001
    intr = label_root/'wide_intrinsics'
    if not any(intr.glob('*.pincam')):
        zi = net.RemoteZip(s,f'{BASE}/raw/{fold}/{video}/wide_intrinsics.zip')
        near = min((n for n in zi.names() if n.endswith('.pincam')),
                   key=lambda n:abs(float(Path(n).stem.split('_')[-1])-float(stamp)))
        write_member(intr/Path(near).name, zi.read(near))
    depth_sample,_ = dataset.load(Item(r['dataset'],r['scene'],r['frame'],spec))
    if secondary is not None:
        secondary = np.rot90(secondary,ROT_K[spec['sky']]).copy()
        secondary = cv2.resize(secondary,depth_sample.hw[::-1],interpolation=cv2.INTER_NEAREST)
    return depth_sample,secondary,{'secondary':'mobile lidar' if secondary is not None else None}


def av2(s,r):
    import pandas as pd
    spec = r['info']
    camera,ts,lt = (spec[k] for k in ('cam','cam_ts','lidar_ts'))
    dataset = Argoverse2(s,RAW)
    group = Group(r['dataset'],r['scene'],[],{'split':r['origin']})
    directory = RAW/'av2'/r['scene']
    paths = {'calibration/intrinsics.feather':'calibration/intrinsics.feather',
             'calibration/egovehicle_SE3_sensor.feather':'calibration/egovehicle_SE3_sensor.feather',
             'city_SE3_egovehicle.feather':'city_SE3_egovehicle.feather',
             f'cameras/{camera}/{ts}.jpg':f'sensors/cameras/{camera}/{ts}.jpg',
             f'lidar/{lt}.feather':f'sensors/lidar/{lt}.feather'}
    for name,source in paths.items():
        p=directory/name
        if not p.exists():
            s.get_file(dataset._url(group,source),p)
    item = Item(r['dataset'],r['scene'],r['frame'],spec)
    depth_sample,_ = dataset.load(item)
    secondary = None
    other = None
    if r['role']=='train':
        prefix = f"{AV2_ROOT}{r['origin']}/{r['scene']}/sensors/lidar/"
        _, listing = dataset._ls(prefix)
        times = [int(Path(key).stem) for key,_ in listing]
        close = [t for t in times if 0<abs(t-lt)<=130_000_000]
        if close:
            other = min(close,key=lambda p:(abs(p-ts),p))
            path = directory/'lidar'/f'{other}.feather'
            s.get_file(dataset._url(group,f'sensors/lidar/{other}.feather'),path)
            cloud = pd.read_feather(path)[['x','y','z']].values.astype(np.float64)
            _,extrinsic,poses = dataset._calib(r['scene'])
            secondary,_ = project_sweep(cloud,other,ts,poses,extrinsic[camera],depth_sample.K,depth_sample.hw)
    return depth_sample,secondary,{'secondary':'second lidar sweep' if other else None,
                                   'secondary_sweep_ns':other}


def acquire(row):
    sid = row['id']
    done = ASSETS/f'{sid}.json'
    path = ASSETS/f'{sid}.npz'
    if done.exists() and path.exists():
        record = json.loads(done.read_text())
        if record['staged_sha256'] != net.sha256_file(path):
            raise ValueError(f'Digest mismatch for existing staged data: {sid}')
        return record
    dataset,group = row['dataset'],row['scene']
    if v6_locked(dataset,group,row['info'].get('video')) or split(dataset,group)!=row['role']:
        raise PermissionError(f'Attempt to access forbidden role: {group}')
    st = store()
    sample,secondary,metadata = (arkit if dataset=='ARKitScenes' else av2)(st,row)
    digest = sha(sample.rgb.tobytes())
    if digest!=row['rgb_sha256']:
        raise ValueError(f'{sid}: native RGB mismatch')
    rgb,d,k = inputs(sample)
    if secondary is not None:
        support = np.isfinite(secondary)&(secondary>0)
        _,d2,_ = inputs(replace(sample,depth=secondary,valid=support))
    else:
        d2 = torch.full_like(d,torch.inf)
    if d.isfinite().sum()<80 or tuple(d.shape)!=tuple(row['grid']):
        raise ValueError(f'{sid}: invalid matched GT')
    temporary = path.with_suffix('.part')
    with temporary.open('wb') as out:
        np.savez_compressed(out,rgb=rgb.numpy(),z=d.numpy(),z2=d2.numpy(),intrinsics=k.numpy())
    temporary.replace(path)
    record = dict(row,**metadata,staged_sha256=net.sha256_file(path),primary_pixels=int(d.isfinite().sum()),
                  secondary_pixels=int(d2.isfinite().sum()),
                  same_s7_depth=sha(d.numpy().tobytes())==row['z_sha256'])
    save_json(done,record)
    print(json.dumps(dict(id=sid,dataset=dataset,role=row['role'],**metadata,
                          primary=record['primary_pixels'],secondary_n=record['secondary_pixels'])),flush=True)
    return record


def main(argc:int,*argv:str)->int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','fetch'))
    args = parser.parse_args(argv[1:])
    expected = chosen()
    if args.stage=='plan':
        if PLAN.exists() and json.loads(PLAN.read_text())!=expected:
            raise ValueError('Frozen plan differs')
        save_json(PLAN,expected)
        return 0
    if json.loads(PLAN.read_text())!=expected:
        raise ValueError('Frozen plan mismatch')
    ASSETS.mkdir(parents=True,exist_ok=True)
    if LEDGER.exists():
        Meter.used = sum(json.loads(s)['charged_bytes'] for s in LEDGER.read_text().splitlines())
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(acquire,expected))
    if len({r['rgb_sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate RGB')
    save_json(HERE/'dataset_manifest.json',rows)
    print(f'complete frames={len(rows)} charged={Meter.used}',flush=True)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
