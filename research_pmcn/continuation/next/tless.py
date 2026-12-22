"""Stage a fixed T-LESS PrimeSense subset using bounded ZIP byte ranges."""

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
from .fresh import FreshFrame, SafeRange, decode

OUT = RUNS/'fresh_tless_v1'
URL = 'https://huggingface.co/datasets/bop-benchmark/tless/resolve/main/tless_test_primesense_bop19.zip'
GROUPS = tuple(range(1,21,2))
CAP = 24_000_000
FRACTIONS = (.29,.71)


def member(archive, path, limit):
    item = archive.getinfo(path)
    if not 0 < item.file_size <= limit or item.compress_size > limit:
        raise ValueError(f'Unexpected ZIP member size for {path}')
    return archive.read(item)


def plan(archive):
    content = set(archive.namelist())
    choices = []
    for scene in GROUPS:
        suffix = f'/{scene:06d}/scene_camera.json'
        matches = [p for p in content if ('/'+p).endswith(suffix)]
        if len(matches)!=1:
            raise ValueError(f'Expected exactly one calibration file for scene {scene}')
        camera = matches[0]
        folder = camera.rsplit('/',1)[0]
        rgb = {Path(p).stem:p for p in content if p.startswith(f'{folder}/rgb/') and Path(p).suffix in ('.png','.jpg')}
        dep = {Path(p).stem:p for p in content if p.startswith(f'{folder}/depth/') and Path(p).suffix=='.png'}
        matching = sorted(rgb.keys() & dep.keys(),key=int)
        if len(matching)<12:
            raise ValueError(f'Insufficient RGB/depth pairs in scene {scene}')
        for at in FRACTIONS:
            selected = matching[round(at*(len(matching)-1))]
            choices.append(dict(sample_id=f'tless_{scene:02d}_{int(selected):06d}', group=f'scene_{scene:02d}',
                                frame=int(selected),camera=camera,rgb=rgb[selected],depth=dep[selected]))
    return choices


def acquire():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').exists():
        return
    budget = Budget(OUT/'transfer.json',CAP)
    with requests.Session() as session, zipfile.ZipFile(SafeRange(URL,budget,session)) as archive:
        protocol = OUT/'frozen_plan.json'
        frozen = plan(archive)
        if protocol.exists() and json.loads(protocol.read_text())!=frozen:
            raise ValueError('T-LESS ZIP member identities changed since staging')
        if not protocol.exists():
            save(protocol,frozen)
        by_camera = {}
        rows = []
        for item in frozen:
            name=item['sample_id']
            path=OUT/f'{name}.npz'
            card=OUT/f'{name}.json'
            if card.exists() and path.exists():
                rows.append(json.loads(card.read_text()))
                continue
            if item['camera'] not in by_camera:
                raw=member(archive,item['camera'],1_000_000)
                by_camera[item['camera']] = (json.loads(raw),sha256(raw).hexdigest())
            camera_source,camera_sha=by_camera[item['camera']]
            camera=camera_source[str(item['frame'])]
            K=np.asarray(camera['cam_K'],dtype=np.float64).reshape(3,3)
            scale=float(camera['depth_scale'])
            if not np.isfinite(K).all() or min(K[0,0],K[1,1],scale)<=0 or not np.allclose(K[2],(0.,0.,1.)):
                raise ValueError(f'Invalid BOP intrinsics or scale for {name}')
            rgb_blob=member(archive,item['rgb'],3_000_000)
            dep_blob=member(archive,item['depth'],3_000_000)
            rgb=cv2.cvtColor(decode(rgb_blob,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            raw_z=decode(dep_blob,cv2.IMREAD_UNCHANGED)
            if raw_z.dtype!=np.uint16 or raw_z.shape!=rgb.shape[:2] or np.count_nonzero(raw_z)<5000:
                raise ValueError(f'Invalid measured depth for {name}')
            z=raw_z.astype(np.float32)*(scale/1000.)
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream,rgb=rgb,gt=z,K=K)
            path.with_suffix('.part').replace(path)
            core=FreshFrame(name,'T-LESS',item['group'],'PrimeSense_Carmine_1.09',sha256(path.read_bytes()).hexdigest())
            entry=dict(asdict(core),frame=item['frame'], shape=list(z.shape),depth_scale_mm=scale,
                       camera_sha256=camera_sha,rgb_sha256=sha256(rgb_blob).hexdigest(),
                       depth_sha256=sha256(dep_blob).hexdigest(),valid=int(np.count_nonzero(z)))
            save(card,entry)
            rows.append(entry)
            print(f'TLESS {name} valid={entry["valid"]} charged={budget.state["bytes"]}',flush=True)
    save(OUT/'manifest.json',dict(rows=rows,archive=URL,licence='CC BY 4.0',charged_bytes=budget.state['bytes'],
                                  units='Axial depth metres. BOP uint16 depth_scale converts to millimetres.',
                                  exposure='Project tuning withheld. Foundation-model exposure unknown.'))


def read_tless():
    manifest=json.loads((OUT/'manifest.json').read_text())
    assets=[FreshFrame(**{k:e[k] for k in FreshFrame.__dataclass_fields__}) for e in manifest['rows']]
    if len(assets)!=20 or len({r.group for r in assets})!=10:
        raise ValueError('T-LESS frozen groups incomplete')

    def load(row):
        path=OUT/f'{row.sample_id}.npz'
        if sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError(f'Changed T-LESS replay asset {row.sample_id}')
        with np.load(path,allow_pickle=False) as file:
            return file['rgb'],file['gt'],file['K']

    return assets,load


def main(argc: int, *argv: str) -> int:
    if argc!=1:
        raise ValueError('The T-LESS protocol has no selectable splits')
    acquire()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
