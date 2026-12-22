"""H31 fixed endpoint replay and depth-gauge decomposition for H29."""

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
from .decoder_adapt import MODULES, guard
from .replay_decoder import METRICS, image_tensor, protocol
from .rotation_adapt import ARMS, SEEDS, TRAIN_TOKENS
from .virtual_camera import model_cpu, samples

TOKENS = TRAIN_TOKENS
MIN_DEPTH = .01
SOURCE = Path(__file__)


def endpoints():
    completed = list(RUNS.glob('H29-*/done.json'))
    if len(completed) != 1:
        raise ValueError('A single completed H29 run is required')
    directory = completed[0].parent
    spec = json.loads((directory/'protocol.json').read_text())
    if spec['steps'] != 1500 or tuple(spec['seeds']) != SEEDS or tuple(spec['arms']) != ARMS:
        raise ValueError('H29 differs from the locked endpoint protocol')
    for seed in SEEDS:
        for arm in ARMS:
            name = f'{seed}-{arm}'
            ckpt = directory/f'{name}.pt'
            card = json.loads((directory/f'{name}.json').read_text())
            if ma.sha256_file(ckpt) != card['weights_sha']:
                raise ValueError(f'Cannot verify H29 checkpoint {name}')
            yield name, ckpt, card['weights_sha']


def split_depth(depth):
    """Return a log-depth gauge and spatial log residual on fixed image support."""
    if not np.isfinite(depth).all():
        raise FloatingPointError('Nonfinite native predictor output')
    h,w = depth.shape
    log = np.log(np.maximum(depth, MIN_DEPTH).astype(np.float64))
    # Use the same rectangle for every candidate. Neither model validity nor
    # label validity enters the gauge decomposition.
    gauge = float(log[h//8:h-h//8,w//8:w-w//8].mean())
    return gauge, log-gauge


def state_for(model):
    return {key:{name:t for name,t in getattr(model,key).state_dict().items()} for key in MODULES}


def apply(model,state):
    for key in MODULES:
        getattr(model,key).load_state_dict(state[key],assign=True,strict=True)


def recover(model,encoding):
    raw = ma.decode(model,encoding)
    prediction = ma.recover_depth(raw['points'],raw['mask'],raw['log_scale'])
    return prediction['depth'][0].numpy(), prediction['valid'][0].numpy()


def score(model, rgb, gt, key, base, candidate, tag):
    # All score branches share one frozen encoder and the same RGB tensor.
    with torch.inference_mode():
        image = image_tensor(rgb)
        enc = ma.encode(model,image,TOKENS)
        apply(model,base)
        d0, ok0 = recover(model,enc)
        g0,r0 = split_depth(d0)
        if candidate is None:
            dh,okh = recover(model,ma.encode(model,image,576))
            readouts = [('frozen',d0,ok0),('frozen_576',dh,okh)]
        else:
            apply(model,candidate)
            d1,ok1 = recover(model,enc)
            g1,r1 = split_depth(d1)
            arm = tag.split('-',1)[1]
            readouts = [(arm,d1,ok1),(arm+'_metric',np.exp(g1+r0),ok0),
                        (arm+'_shape',np.exp(g0+r1),ok1)]

    label = np.isfinite(gt) & (gt >= .25) & (gt <= 120.)
    y,x = np.where(label)
    if not len(x):
        raise ValueError(f'No eligible depth labels for {key}')
    if len(x)>24000:
        idx = np.random.default_rng(int(sha256(key.encode()).hexdigest()[:8],16)).choice(len(x),24000,False)
        y,x = y[idx],x[idx]
    results = []
    for arm,d,mask in readouts:
        p = samples(d.astype(np.float32),x,y,gt.shape)
        covered = samples(mask.astype(np.float32),x,y,gt.shape)>.999
        if not np.isfinite(p).all():
            raise FloatingPointError(f'Invalid sampled prediction for {key} {arm}')
        results.append(dict(arm=arm,tag=tag, n=len(x),label_count=int(label.sum()),
                            coverage=float(covered.mean()),nonpositive=float((p<=0).mean()),
                            **dict(zip(METRICS,quality(gt[y,x],np.maximum(MIN_DEPTH,p),0.)))))
    return results


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start+1800
    fingerprint = sha256(SOURCE.read_bytes()).hexdigest()[:16]
    out = RUNS/f'H31-{fingerprint}'
    out.mkdir(exist_ok=True)
    frames = out/'frames'
    frames.mkdir(exist_ok=True)
    items, loaders = protocol()
    variants = [('frozen',None,None),*endpoints()]
    save(out/'protocol.json',dict(source=fingerprint,v5_code_identity=code_identity(),
                                  model_hashes={key:digest for key,_,digest in variants},
                                  groups=[dict(dataset=title,**vars(row)) for title,row in items],
                                  tokens=TOKENS,higher_frozen_tokens=576,
                                  gauge='Mean log depth over fixed central 75% x 75%, positivity floor 0.01 m.',
                                  rule='All six H29 endpoints. Comparisons frozen before scoring. No fitting or selection.'))
    for tag,path,digest in variants:
        todo = [(title,row) for title,row in items if not (frames/f'{tag}-{row.sample_id}.json').exists()]
        if not todo:
            continue
        device = torch.device('cpu')
        guard(device,deadline,preflight=True)
        model, model_sha = model_cpu('b')
        base = state_for(model)
        candidate = None
        if path is not None:
            contents = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
            candidate = contents['weights']
        for title,row in todo:
            rgb,gt,_ = loaders[title](row)
            result = score(model,rgb,gt,row.sample_id,base,candidate,tag)
            save(frames/f'{tag}-{row.sample_id}.json',[
                dict(split=title,id=row.sample_id,family=row.family,group=row.group,sha=digest or model_sha,**v)
                for v in result])
            print(f'H31 {tag} {row.sample_id} AbsRel {result[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(frames.glob('*.json'))):
            rows=json.loads(path.read_text())
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    result=dict(stage='H31',status='completed',source=fingerprint,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(items),arms=len(variants),command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
