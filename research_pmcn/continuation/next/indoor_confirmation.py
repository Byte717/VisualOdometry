"""H41 test the frozen ray metric response in a new indoor dataset family."""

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
from .ray_learning import TOKENS
from .replay_decoder import image_tensor
from .replay_rays import load_heads, score
from .sunrgbd import read_sun
from .virtual_camera import model_cpu


def main(argc: int,*argv: str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1800
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H41-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    items,load=read_sun()
    todo=[r for r in items if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        device=torch.device('cpu')
        guard(device,deadline,preflight=True)
        base,base_sha=model_cpu('b')
        image=image_tensor(load(todo[0])[0])
        with torch.inference_mode():
            enc=ma.encode(base,image,TOKENS)
        heads=load_heads((enc['features'].shape[1],enc['cls'].shape[1]))
        save(out/'protocol.json',dict(source=source,v5_code=code_identity(),baseline=base_sha,
                                      checkpoints={tag:digest for _,tag,_,digest in heads},
                                      items=[vars(r) for r in items],
                                      primary='The H35 dense-ray metric-only endpoints averaged across their two seeds. Compare matched ordinary camera regression and frozen prediction. No fitting.'))
        for row in todo[:6]:
            rgb,z,K=load(row)
            records=score(base,heads,row,rgb,z,K)
            save(cache/f'{row.sample_id}.json',[dict(split='reserved',family=row.domain,id=row.sample_id,
                                                    group=row.group,**values) for values in records])
            print(f'H41 {row.sample_id} frozen={records[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>6:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(path.read_text())
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    result=dict(stage='H41',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(items),command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
