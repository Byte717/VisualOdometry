"""H52 frozen multi-family replay of the expanded-data metric objectives."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, save
from .decoder_adapt import guard
from .drivingstereo import read_drivingstereo
from .hope import read_hope
from .metric_objectives import ARMS, SEEDS
from .replay_decoder import image_tensor
from .replay_rays import frames
from .scale_confirmation import assess
from .scale_votes import Gauge, TOKENS
from .sunrgbd import read_sun
from .virtual_camera import model_cpu


def fixed_heads(dims):
    manifests=list(RUNS.glob('H51-*/done.json'))
    if len(manifests)!=1:
        raise ValueError('H52 needs completed H51 endpoints')
    root=manifests[0].parent
    protocol=json.loads((root/'protocol.json').read_text())
    if protocol['steps']!=1400 or tuple(protocol['arms'])!=ARMS or tuple(protocol['seeds'])!=SEEDS:
        raise ValueError('H51 changed its fixed replay protocol')
    models=[]
    for seed in SEEDS:
        for arm in ARMS:
            tag=f'{seed}-{arm}'
            status=json.loads((root/f'{tag}.json').read_text())
            cp=root/f'{tag}.pt'
            digest=ma.sha256_file(cp)
            if digest!=status['checkpoint_sha']:
                raise ValueError(f'H51 checkpoint changed {tag}')
            state=torch.load(cp,weights_only=True,map_location='cpu',mmap=True)
            model=Gauge(*dims)
            model.load_state_dict(state['weights'])
            models.append((tag,arm,model.eval(),digest))
    return models


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+3200
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H52-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    views,load=frames()
    for part,reader in (('SUN',read_sun),('HOPE',read_hope),('DrivingStereo',read_drivingstereo)):
        extra,load[part]=reader()
        views.extend((part,row) for row in extra)
    todo=[(part,r) for part,r in views if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        dev=torch.device('cpu')
        guard(dev,deadline,preflight=True)
        b,base_sha=model_cpu('b')
        part,row=todo[0]
        with torch.inference_mode():
            enc=ma.encode(b,image_tensor(load[part](row)[0]),TOKENS)
        heads=fixed_heads((enc['features'].shape[1],enc['cls'].shape[1]))
        save(out/'protocol.json',dict(source=source,v5_code=code_identity(),weight=base_sha,
                                      heads={tag:d for tag,_,_,d in heads},
                                      cases=[dict(split=part,**vars(r)) for part,r in views],
                                      policy='Fixed model endpoints, all camera systems. No fit or cohort-based decision.'))
        for part,row in todo[:7]:
            rgb,z,_=load[part](row)
            scores,distance=assess(b,heads,row,rgb,z,readout='global')
            group=dict(split=part,id=row.sample_id,group=row.group,
                       family=row.domain if part=='SUN' else row.family)
            save(cache/f'{row.sample_id}.json',dict(scores=[dict(group,**r) for r in scores],
                                                   distance=[dict(group,**r) for r in distance]))
            print(f'H52 {part} {row.sample_id} AbsRel {scores[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(dev,deadline)
            except MemoryError:
                return 75
        if len(todo)>7:
            return 75
    for name,key in (('per_frame.csv','scores'),('per_distance.csv','distance')):
        with (out/name).open('w',newline='') as stream:
            writer=None
            for file in sorted(cache.glob('*.json')):
                rows=json.loads(file.read_text())[key]
                if rows and writer is None:
                    writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
                    writer.writeheader()
                if rows:
                    writer.writerows(rows)
    done=dict(stage='H52',status='completed',source=source,wall_s=time.monotonic()-start,
              epoch_s=time.time(),frames=len(views),command=list(argv))
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
