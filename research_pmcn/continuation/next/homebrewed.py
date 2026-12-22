"""Freeze a two-sensor close-range HomebrewedDB replay with bounded ZIP access."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import PurePosixPath
import zipfile

import cv2
import numpy as np
import requests

from research_reset.data.remote_zip import Budget
from ..run import RUNS, save
from .fresh import FreshFrame, SafeRange, decode
from .tless import member

OUT=RUNS/'fresh_homebrewed_v1'
ROOT='https://huggingface.co/datasets/bop-benchmark/hb/resolve/main/'
SENSORS={'kinect':'hb_val_kinect.zip','primesense':'hb_val_primesense.zip'}
GROUPS=3
FRACTIONS=(.50,)
CAP=40_000_000


def index(archive):
    cameras={}
    for name in archive.namelist():
        p=PurePosixPath(name)
        if p.name=='scene_camera.json' and p.parent.name.isdecimal():
            scene=int(p.parent.name)
            if scene in cameras:
                raise ValueError(f'Ambiguous HomebrewedDB camera folder {scene}')
            cameras[scene]=name
    return cameras


def frame_plan(archives, count=GROUPS, fractions=FRACTIONS, prefix='hb'):
    by_sensor={sensor:index(a) for sensor,a in archives.items()}
    shared=set.intersection(*(set(x) for x in by_sensor.values()))
    salt='H45-v1:' if prefix=='hb' else f'H45-v1:{prefix}:'
    groups=sorted(shared,key=lambda s:sha256(f'{salt}{s}'.encode()).digest())[:count]
    if len(groups)<count:
        raise ValueError('Too few source scenes in the frozen BOP split')
    output=[]
    for sensor,archive in archives.items():
        members=set(archive.namelist())
        for scene in groups:
            path=by_sensor[sensor][scene]
            base=path.rsplit('/',1)[0]
            rgb={PurePosixPath(p).stem:p for p in members if p.startswith(base+'/rgb/') and p.endswith(('.jpg','.png'))}
            depth={PurePosixPath(p).stem:p for p in members if p.startswith(base+'/depth/') and p.endswith('.png')}
            pool=sorted(rgb.keys()&depth.keys(),key=int)
            if len(pool)<len(fractions):
                raise ValueError(f'Incomplete BOP sensor scene {sensor}/{scene}')
            for frac in fractions:
                t=pool[round(frac*(len(pool)-1))]
                key=f'{prefix}_{sensor}_{scene:02d}_{int(t):06d}'
                output.append(dict(key=key,group=f'{prefix}_scene_{scene:02d}',sensor=sensor,idx=int(t),
                                   rgb=rgb[t],depth=depth[t],camera=path))
    return output


def stage(archives, plans, budget, directory=OUT, family='HomebrewedDB'):
    done=[]
    calibrations={}
    for p in plans:
        key=p['key']
        path=directory/f'{key}.npz'
        side=directory/f'{key}.json'
        if path.exists() and side.exists():
            done.append(json.loads(side.read_text()))
            continue
        sensor=p['sensor']
        archive=archives[sensor]
        c=sensor,p['camera']
        if c not in calibrations:
            blob=member(archive,p['camera'],1_000_000)
            calibrations[c]=(json.loads(blob),sha256(blob).hexdigest())
        metadata,camera_sha=calibrations[c]
        k=metadata[str(p['idx'])]
        K=np.asarray(k['cam_K'],dtype=np.float64).reshape(3,3)
        scale=float(k['depth_scale'])
        if not np.isfinite(K).all() or min(K[0,0],K[1,1],scale)<=0 or not np.allclose(K[2],(0.,0.,1.)):
            raise ValueError(f'Invalid native camera {key}')
        rgb_blob=member(archive,p['rgb'],8_000_000)
        dep_blob=member(archive,p['depth'],3_000_000)
        rgb=cv2.cvtColor(decode(rgb_blob,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        raw=decode(dep_blob,cv2.IMREAD_UNCHANGED)
        if raw.dtype!=np.uint16 or rgb.shape[:2]!=raw.shape:
            raise ValueError(f'Invalid registered depth {key}')
        z=raw.astype(np.float32)*float(scale*.001)
        n=int(((z>=.15)&(z<=8.)).sum())
        if n<5000:
            raise ValueError(f'Insufficient measured labels {key}')
        with path.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,rgb=rgb,gt=z,K=K)
        path.with_suffix('.part').replace(path)
        row=FreshFrame(key,family,p['group'],sensor,sha256(path.read_bytes()).hexdigest())
        evidence=dict(asdict(row),source=p,camera_sha256=camera_sha,
                      rgb_sha256=sha256(rgb_blob).hexdigest(),depth_sha256=sha256(dep_blob).hexdigest(),
                      labelled=n,scale_mm=scale)
        save(side,evidence)
        done.append(evidence)
        print(f'HB {key} labels={n} charged={budget.state["bytes"]}',flush=True)
    return done


def acquire():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').exists():
        return
    budget=Budget(OUT/'transfer.json',CAP)
    from contextlib import ExitStack
    with requests.Session() as session, ExitStack() as opened:
        archives={sensor:opened.enter_context(zipfile.ZipFile(SafeRange(ROOT+leaf,budget,session)))
                  for sensor,leaf in SENSORS.items()}
        plans=frame_plan(archives)
        path=OUT/'frozen_plan_single_anchor.json'
        if path.exists() and json.loads(path.read_text())!=plans:
            raise ValueError('Publisher HomebrewedDB members changed')
        if not path.exists():
            save(path,plans)
        remaining=CAP-budget.state['bytes']
        paths={(row['sensor'],row[name]) for row in plans for name in ('rgb','depth','camera')}
        worst_case=sum((2+archives[sensor].getinfo(name).compress_size//SafeRange.BLOCK)*SafeRange.BLOCK
                       for sensor,name in paths)
        if worst_case>remaining:
            raise ValueError(f'Frozen Homebrewed subset bounds {worst_case} bytes above remaining {remaining}')
        rows=stage(archives,plans,budget)
    save(OUT/'manifest.json',dict(rows=rows,archives={k:ROOT+v for k,v in SENSORS.items()},
                                  licence='CC0 1.0',charged_bytes=budget.state['bytes'],
                                  group_policy='Shared underlying recorded scenes across sensors. Individual viewpoints are not assumed synchronized.',
                                  units='BOP depth_scale gives millimetres; stored depth is axial metres.',
                                  exposure='Held out of project fitting. Foundation-model exposure unknown.'))


def read_homebrewed():
    data=json.loads((OUT/'manifest.json').read_text())
    frames=[FreshFrame(**{key:row[key] for key in FreshFrame.__dataclass_fields__}) for row in data['rows']]
    if len(frames)!=GROUPS*len(FRACTIONS)*len(SENSORS) or len({r.group for r in frames})!=GROUPS:
        raise ValueError('Incomplete HomebrewedDB sensor panel')

    def load(row):
        path=OUT/f'{row.sample_id}.npz'
        if sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError('HomebrewedDB replay checksum changed')
        with np.load(path,allow_pickle=False) as obj:
            return obj['rgb'],obj['gt'],obj['K']

    return frames,load


def main(argc:int,*argv:str)->int:
    if argc!=1:
        raise ValueError('HomebrewedDB uses its fixed sampling plan')
    acquire()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
