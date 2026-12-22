"""H53 freeze the ray camera readout on new DrivingStereo test routes."""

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
from .large_receiver import assess
from .ray_learning import TOKENS
from .replay_decoder import image_tensor
from .replay_rays import load_heads, score
from .virtual_camera import model_cpu


def write_scene(cache,row,scale,observations):
    save(cache/f'{scale}-{row.sample_id}.json',[
        dict(split=scale,family=row.family,group=row.group,id=row.sample_id,**r)
        for r in observations])


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+2400
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H53-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    scenes,load=read_drivingstereo()
    device=torch.device('cpu')
    guard(device,deadline,preflight=True)
    small=[r for r in scenes if not (cache/f'ViTB-{r.sample_id}.json').is_file()]
    large=[r for r in scenes if not (cache/f'ViTL-{r.sample_id}.json').is_file()]
    if small:
        model,sha=model_cpu('b')
        with torch.inference_mode():
            enc=ma.encode(model,image_tensor(load(small[0])[0]),TOKENS)
        heads=load_heads((enc['features'].shape[1],enc['cls'].shape[1]))
        save(out/'protocol.json',dict(source=source,v5_code=code_identity(),vit_b=sha,
                                      heads={tag:hash_ for _,tag,_,hash_ in heads},
                                      rows=[vars(r) for r in scenes],
                                      primary='Native focal vs fixed dense-ray camera in both receivers. Score both seeds. No fitting.'))
        for row in small[:5]:
            rgb,z,K=load(row)
            write_scene(cache,row,'ViTB',score(model,heads,row,rgb,z,K))
            print(f'H53 B {row.sample_id}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        return 75
    if large:
        model,_=model_cpu('l')
        for row in large[:3]:
            record=json.loads((cache/f'ViTB-{row.sample_id}.json').read_text())
            forecast={v['tag']:v['focal'] for v in record if v['arm']=='ray_metric'}
            rgb,z,K=load(row)
            write_scene(cache,row,'ViTL',assess(model,row,rgb,z,K,forecast))
            print(f'H53 L {row.sample_id}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(large)>3:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        rows=[r for path in sorted(cache.glob('*.json')) for r in json.loads(path.read_text())]
        fields=list(dict.fromkeys(key for row in rows for key in row))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    record=dict(stage='H53',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(scenes),command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
