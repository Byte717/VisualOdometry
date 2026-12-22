"""H65: fixed replay of dense, shape-supervised, and failure-driven endpoints."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .affine_replay import load,load_heads
from .axial_capacity import LIMIT
from .cross_receiver import panel
from .decoder_adapt import guard
from .dense_curriculum import ARMS,SEEDS,STEPS,DenseResidual
from .material_confirmation import supports
from .replay_decoder import METRICS,image_tensor
from .scale_votes import TOKENS,predict
from .virtual_camera import model_cpu,recover,samples


def endpoints(dims):
    complete = list(RUNS.glob('H64-*/done.json'))
    if len(complete)!=1:
        raise ValueError('Expected a unique completed H64 experiment')
    root = complete[0].parent
    protocol = json.loads((root/'protocol.json').read_text())
    if protocol['steps']!=STEPS or tuple(protocol['arms'])!=ARMS or tuple(protocol['seeds'])!=SEEDS:
        raise ValueError('Unexpected H64 endpoint protocol')
    result = []
    for arm in ARMS:
        for seed in SEEDS:
            tag = f'{seed}-{arm}'
            record = json.loads((root/f'{tag}.json').read_text())
            path = root/f'{tag}.pt'
            digest = ma.sha256_file(path)
            if digest!=record['sha256']:
                raise ValueError(f'H64 endpoint changed: {tag}')
            state = torch.load(path,map_location='cpu',mmap=True,weights_only=True)
            model = DenseResidual(*dims)
            model.load_state_dict(state['weights'])
            result.append((tag,arm,model.eval(),digest))
    return result


@torch.inference_mode()
def score(model,item,clip,dense,controls):
    rgb,Z,_,material = clip
    rgb_in = image_tensor(rgb)
    enc,base = predict(model,rgb_in,torch.device('cpu'))
    larger,_,_ = recover(ma.decode(model,ma.encode(model,rgb_in,576)))
    maps = [('frozen','frozen',base[0].exp().numpy()),('frozen_576','frozen_576',larger)]
    for tag,_,head,_ in controls:
        scale = (LIMIT/1.35)*head(enc,base,'global')[0]
        maps.append(('H59_scale',tag,(base[0]+scale[0]).exp().numpy()))
    for tag,arm,head,_ in dense:
        full,scale,detail = head(enc,base,rgb_in)
        maps.append((arm,tag,full[0].exp().numpy()))
        if arm=='failure_driven':
            maps.extend((('failure_metric_only',tag,(base[0]+scale[0]).exp().numpy()),
                         ('failure_shape_only',tag,(base[0]+detail[0]).exp().numpy())))
    rng = np.random.default_rng(int(sha256(item['id'].encode()).hexdigest()[:8],16))
    if material is None:
        support = np.flatnonzero(np.isfinite(Z)&(Z>=.15)&(Z<=120.))
        groups = {item['split']:rng.choice(support,min(24000,len(support)),replace=False)}
    else:
        groups = {item['split'] if name=='full' else f'TransCG_{name}':idx
                  for name,idx in supports(Z,material,rng).items()}
    rows = []
    for region,index in groups.items():
        yy,xx = np.unravel_index(index,Z.shape)
        if not len(index):
            raise ValueError(f'Empty measured support in {item["id"]}')
        for arm,tag,depth in maps:
            d = samples(depth,xx,yy,Z.shape)
            if not np.isfinite(d).all():
                raise FloatingPointError(f'Nonfinite dense replay for {item["id"]}/{arm}')
            values = quality(Z[yy,xx],np.maximum(.01,d),0.)
            rows.append(dict(item,split=region,arm=arm,seed=tag,n=len(d),
                             nonpositive=float((d<=0).mean()),**dict(zip(METRICS,values))))
    return rows


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    begin = time.monotonic()
    deadline = begin+2600
    stage = 'H65'
    files = ('dense_replay.py','dense_curriculum.py','affine_replay.py','cross_receiver.py')
    digests = {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:16]
    out = RUNS/f'{stage}-{source}'
    cache = out/'frames'
    cache.mkdir(parents=True,exist_ok=True)
    cases,readers = panel()
    todo = [(r,i) for r,i in cases if not (cache/f'{r["id"]}.json').is_file()]
    if todo:
        device = torch.device('cpu')
        guard(device,deadline,preflight=True)
        model,weight = model_cpu('b')
        with torch.inference_mode():
            enc = ma.encode(model,torch.zeros(1,3,108,192),TOKENS)
        dims = (enc['features'].shape[1],enc['cls'].shape[1])
        dense = endpoints(dims)
        controls = [x for x in load_heads(dims) if x[1]=='scale']
        protocol = dict(source=source,files=digests,weight=weight,v5_code=code_identity(),tokens=TOKENS,
                        cases=[r for r,_ in cases],endpoint_sha256={tag:d for tag,_,_,d in dense+controls},
                        policy='Read all fixed endpoints. Separate learned metric and relative shape edits under the same RGB-only input.')
        path = out/'protocol.json'
        if path.is_file() and json.loads(path.read_text())!=protocol:
            raise ValueError('Frozen H65 replay protocol changed')
        if not path.is_file():
            save(path,protocol)
        for row,item in todo[:7]:
            outcome = score(model,row,load(row,item,readers),dense,controls)
            save(cache/f'{row["id"]}.json',outcome)
            print(f'{stage} {row["id"]} native raw={outcome[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>7:
            return 75
    rows = [v for r,_ in cases for v in json.loads((cache/f'{r["id"]}.json').read_text())]
    with (out/'per_frame.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    done = dict(stage=stage,status='completed',source=source,wall_s=time.monotonic()-begin,
                frames=len(cases),epoch_s=time.time(),command=list(argv))
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
