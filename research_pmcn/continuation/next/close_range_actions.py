"""H46 independently replay the fixed crop metric response on HOPE."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from depthModelMax.v5.config import code_identity
from ..activations import B_SHA
from ..confirm_camera import resources
from ..run import RUNS, append_event, save
from .compute_actions import FIXED, START, inspect
from .hope import read_hope
from .virtual_camera import model_cpu


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1600
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H46-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    scenes,load=read_hope()
    save(out/'protocol.json',dict(source=source,v5_code=code_identity(),weight=B_SHA,
                                  natural_images=[vars(r) for r in scenes],starter_tokens=START,
                                  nominal_budget=FIXED,
                                  primary='Frozen H37 crop_metric versus single-view equal_reference and high_pass. No tuning.'))
    todo=[r for r in scenes if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        resources(deadline,preflight=True)
        model,_=model_cpu('b')
        for row in todo[:4]:
            rgb,z,_=load(row)
            with torch.inference_mode():
                report=inspect(model,'HOPE',row,rgb,z)
            save(cache/f'{row.sample_id}.json',report)
            print(f'H46 {row.sample_id} metric crop paired replay',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>4:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,file in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(file.read_text())['actions']
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    event=dict(stage='H46',status='completed',source=source,wall_s=time.monotonic()-start,
               epoch_s=time.time(),frames=len(scenes),command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
