"""Bounded independent DrivingStereo test routes from verified mirrored archives."""

from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import requests

from research_reset.data.remote_zip import Budget
from ..run import RUNS, save
from .fresh import FreshFrame, SafeRange, decode, small
from .tless import member

OUT=RUNS/'fresh_drivingstereo_v1'
BASE='https://huggingface.co/datasets/kronecker0122/DrivingStereo/resolve/main/'
ROUTES=('2018-07-11-14-48-52','2018-08-01-11-13-14')
CAP=22_000_000
ANCHORS=(.17,.39,.61,.83)


def calibration(blob):
    parsed={}
    for line in blob.decode().splitlines():
        name,_,value=line.partition(':')
        if name in ('P_rect_101','P_rect_103','S_rect_101','T_101','T_103'):
            parsed[name]=np.asarray([float(t) for t in value.split()])
    left=parsed['P_rect_101'].reshape(3,4)
    right=parsed['P_rect_103'].reshape(3,4)
    shape=tuple(int(v) for v in parsed['S_rect_101'][::-1])
    if not np.allclose(left[:3,:3],right[:3,:3]) or not np.allclose(left[2],(0.,0.,1.,0.)):
        raise ValueError('Expected common rectified DrivingStereo intrinsics')
    baseline=float(np.linalg.norm(parsed['T_103']-parsed['T_101']))
    fb=float(left[0,0]*baseline)
    reported=float(abs(left[0,3]-right[0,3]))
    ratio=reported/fb
    # The half-size files retain the full-size translation column in P.
    # The raw physical translation and resized focal are independently
    # recorded; check them against the published depth and disparity PNGs.
    if not .48<baseline<.62 or len(shape)!=2 or min(abs(ratio-1.),abs(ratio-2.))>.045:
        raise ValueError('DrivingStereo projector units or dimensions unexpected')
    return left[:,:3],shape,fb,baseline,ratio


def entries(archive):
    files={}
    for name in archive.namelist():
        path=Path(name)
        if path.suffix.lower() not in ('.png','.jpg','.jpeg'):
            continue
        key=path.stem
        if key in files:
            raise ValueError(f'Ambiguous DrivingStereo timestamp {key}')
        files[key]=name
    return files


def acquire(directory=OUT, routes=ROUTES, sources=None, cap=CAP):
    directory.mkdir(exist_ok=True)
    if (directory/'manifest.json').exists():
        return
    sources = sources or {}
    budget=Budget(directory/'transfer.json',cap)
    records=[]
    with requests.Session() as session:
        for route in routes:
            plan_file=directory/f'{route}_plan.json'
            if plan_file.exists():
                old=json.loads(plan_file.read_text())
                completed=[directory/f'{p["key"]}.json' for p in old]
                if all(x.exists() for x in completed):
                    records.extend(json.loads(x.read_text()) for x in completed)
                    continue
            with ExitStack() as opened:
                archives={}
                for kind in ('left-image','depth-map','disparity-map'):
                    relative=f'test/half-size/{kind}/{route}.zip'
                    url=sources.get(relative,f'{BASE}{relative}')
                    archives[kind]=opened.enter_context(zipfile.ZipFile(SafeRange(url,budget,session)))
                paths={name:entries(z) for name,z in archives.items()}
                common=sorted(set.intersection(*(set(r) for r in paths.values())))
                if len(common)<400:
                    keys={name:list(r)[:4] for name,r in paths.items()}
                    raise ValueError(f'DrivingStereo files do not match timestamps: {keys}')
                cal_url=f'{BASE}calibration/test/half-image-calib/{route}.txt'
                raw_cal=small(session,cal_url,budget,12000)
                K,shape,fb,baseline,ratio=calibration(raw_cal)
                plans=[dict(timestamp=t,key='drivingstereo_'+sha256((route+t).encode()).hexdigest()[:14],
                            paths={kind:paths[kind][t] for kind in archives})
                       for t in (common[round(frac*(len(common)-1))] for frac in ANCHORS)]
                if plan_file.exists() and json.loads(plan_file.read_text())!=plans:
                    raise ValueError('Frozen DrivingStereo route changed')
                if not plan_file.exists():
                    save(plan_file,plans)
                for plan in plans:
                    key=plan['key']
                    path=directory/f'{key}.npz'
                    card=directory/f'{key}.json'
                    if card.exists() and path.exists():
                        records.append(json.loads(card.read_text()))
                        continue
                    fetched={kind:member(archive,plan['paths'][kind],2_000_000) for kind,archive in archives.items()}
                    rgb=cv2.cvtColor(decode(fetched['left-image'],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                    raw_z=decode(fetched['depth-map'],cv2.IMREAD_UNCHANGED)
                    raw_d=decode(fetched['disparity-map'],cv2.IMREAD_UNCHANGED)
                    if raw_z.dtype!=np.uint16 or raw_d.dtype!=np.uint16 or raw_z.shape!=shape or raw_d.shape!=shape or rgb.shape[:2]!=shape:
                        raise ValueError(f'DrivingStereo raw pixel grid, alignment or depth encoding mismatch {key}')
                    z=raw_z.astype(np.float32)/256.
                    d=raw_d.astype(np.float32)/256.
                    paired=(z>=.3)&(z<=120.)&(d>0)
                    if paired.sum()<3500:
                        raise ValueError(f'Cannot check axial depth and disparity relation for {key}')
                    error=np.abs(z[paired]*d[paired]/fb-1.)
                    median=float(np.median(error))
                    if median>.022:
                        raise ValueError(f'DrivingStereo calibration relation mismatch for {key}: {median}')
                    path_tmp=path.with_suffix('.part')
                    with path_tmp.open('wb') as f:
                        np.savez_compressed(f,rgb=rgb,gt=z,K=K)
                    path_tmp.replace(path)
                    row=FreshFrame(key,'DrivingStereo',route,'drivingstereo_rect_101',sha256(path.read_bytes()).hexdigest())
                    meta=dict(asdict(row),timestamp=plan['timestamp'],calibration_url=cal_url,
                              calibration_sha256=sha256(raw_cal).hexdigest(),verified=int(paired.sum()),
                              relative_depth_disparity_median=median,
                              physical_baseline_m=baseline,projection_translation_over_fxB=ratio,
                              members={kind:dict(path=plan['paths'][kind],sha256=sha256(value).hexdigest())
                                       for kind,value in fetched.items()})
                    save(card,meta)
                    records.append(meta)
                    print(f'DrivingStereo {key} fxB_rel_mae {median:.6f} charged {budget.state["bytes"]}',flush=True)
    save(directory/'manifest.json',dict(rows=records,base=BASE,archive_sources=sources,license='MIT',
                                  units='Published rectified axial metres: PNG depth / 256.',
                                  calibration='Half-size focal is correct; P_rect_103 retains the full-size translation column. Cross-check uses physical T_103 and half-size focal.',
                                  exposure='Held out of project fitting. DrivingStereo absent by name from MoGe-2 Table A.1. Upstream exposure unknown.',
                                  routes='Two half-size test sequences with all mirror modalities available. Treat frames within each sequence as correlated.',
                                  charged_bytes=budget.state['bytes']))


def read_drivingstereo(directory=OUT, routes=ROUTES):
    doc=json.loads((directory/'manifest.json').read_text())
    rows=[FreshFrame(**{key:r[key] for key in FreshFrame.__dataclass_fields__}) for r in doc['rows']]
    if len(rows)!=len(routes)*len(ANCHORS) or {r.group for r in rows}!=set(routes):
        raise ValueError('Incomplete DrivingStereo frozen routes')

    def load(row):
        path=directory/f'{row.sample_id}.npz'
        if sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError(f'DrivingStereo frame changed: {row.sample_id}')
        with np.load(path,allow_pickle=False) as f:
            return f['rgb'],f['gt'],f['K']
    return rows,load


def main(argc:int,*argv:str)->int:
    if argc!=1:
        raise ValueError('Use the fixed DrivingStereo defaults')
    acquire()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
