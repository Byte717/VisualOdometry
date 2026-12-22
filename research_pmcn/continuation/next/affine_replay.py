"""H60: compare every fixed affine-depth endpoint across frozen camera panels."""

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
from .affine_adapt import ARMS, SEEDS, STEPS, TOKENS, Gauge, corrected, features
from .decoder_adapt import guard
from .drivingstereo import read_drivingstereo
from .hope import read_hope
from .material_confirmation import supports
from .metric_replay import fixed_heads
from .replay_decoder import METRICS, image_tensor
from .replay_rays import frames
from .sunrgbd import read_sun
from .transcg import OUT as TRANSCG
from .virtual_camera import model_cpu, norm_focal, recover, samples


def load_heads(dims):
    items = list(RUNS.glob('H59-*/done.json'))
    if len(items) != 1:
        raise ValueError('Expected one completed H59 run')
    root = items[0].parent
    spec = json.loads((root/'protocol.json').read_text())
    if spec['steps'] != STEPS or tuple(spec['arms']) != ARMS or tuple(spec['seeds']) != SEEDS:
        raise ValueError('H59 endpoint protocol changed')
    heads = []
    for seed in SEEDS:
        for arm in ARMS:
            tag = f'{seed}-{arm}'
            path = root/f'{tag}.pt'
            digest = ma.sha256_file(path)
            if digest != json.loads((root/f'{tag}.json').read_text())['sha256']:
                raise ValueError(f'H59 checkpoint changed: {tag}')
            head = Gauge(*dims)
            state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            head.load_state_dict(state['weights'])
            heads.append((tag,arm,head.eval(),digest))
    return heads


def cases():
    rows, readers = frames()
    for cohort, reader in (('SUN',read_sun),('HOPE',read_hope),('DrivingStereo',read_drivingstereo)):
        extra, readers[cohort] = reader()
        rows.extend((cohort,row) for row in extra)
    cases = [(dict(split=cohort,id=row.sample_id,group=row.group,
                   family=row.domain if cohort=='SUN' else row.family),row) for cohort,row in rows]
    transcg = json.loads((TRANSCG/'manifest.json').read_text())
    cases.extend((dict(split='TransCG',id=row['id'],group=row['group'],family='TransCG'),row)
                 for row in transcg['rows'])
    return cases, readers


def load(identity, row, readers):
    if identity['split']!='TransCG':
        rgb,z,K = readers[identity['split']](row)
        return rgb,z,K,None
    path = TRANSCG/f'{row["id"]}.npz'
    if ma.sha256_file(path)!=row['sha256']:
        raise ValueError(f'TransCG replay frame changed: {row["id"]}')
    with np.load(path,allow_pickle=False) as source:
        return tuple(source[k] for k in ('rgb','gt','K','material'))


@torch.inference_mode()
def predict(model, photo, current, earlier):
    image = image_tensor(photo)
    enc, base, f0, radial = features(model,image,torch.device('cpu'))
    high,_,higher_f = recover(ma.decode(model,ma.encode(model,image,576)))
    depth = base[0].numpy()
    predicted = [('frozen','frozen',depth,float(f0[0]),0.,0.),
                 ('frozen_576','frozen_576',high,norm_focal(higher_f,*high.shape),0.,0.)]
    for tag,arm,head,_ in current:
        corrected_depth, scale, shift, offset, _ = corrected(head,enc,base,radial,arm)
        focal = float(f0[0]*shift[0].exp()) if arm.startswith('camera') else float(f0[0])
        predicted.append((arm,tag,corrected_depth[0].numpy(),focal,float(scale[0]),float(offset[0])))
    for tag,_,head,_ in earlier:
        log = base.log()
        adjustment = float(head(enc,log,'global')[0][0])
        predicted.append(('H51_raw_paired',tag,depth*np.float32(np.exp(adjustment)),
                          float(f0[0]),adjustment,0.))
    return predicted


def assess(model, identity, clip, current, earlier):
    rgb, Z, K, material = clip
    forecasts = predict(model,rgb,current,earlier)
    rng = np.random.default_rng(int(sha256(identity['id'].encode()).hexdigest()[:8],16))
    if material is not None:
        panels = {'TransCG' if key=='full' else f'TransCG_{key}':v
                  for key,v in supports(Z,material,rng).items()}
    else:
        target = np.flatnonzero(np.isfinite(Z)&(Z>=.15)&(Z<=120.))
        panels = {identity['split']:rng.choice(target,min(24000,len(target)),replace=False)}
    calibrated = float(K[0,0]/rgb.shape[1])
    rows = []
    for split,index in panels.items():
        yy,xx = np.unravel_index(index,Z.shape)
        for arm,tag,depth,focal,a,b in forecasts:
            v = samples(depth,xx,yy,Z.shape)
            if not len(v) or not np.isfinite(v).all():
                raise ValueError(f'Invalid optical replay for {identity["id"]}/{arm}')
            stats = quality(Z[yy,xx],np.maximum(.01,v),0.)
            rows.append(dict(identity,split=split,arm=arm,seed=tag,n=len(v),log_scale=a,
                             shift_m=b,focal_error=abs(float(np.log(focal/calibrated))),
                             **dict(zip(METRICS,stats))))
    return rows


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start+2600
    files = ('affine_replay.py','affine_adapt.py','metric_replay.py','material_confirmation.py')
    digests = {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:16]
    stage = 'H60'
    out = RUNS/f'{stage}-{source}'
    cache = out/'frames'
    cache.mkdir(parents=True,exist_ok=True)
    panel, readers = cases()
    todo = [(i,r) for i,r in panel if not (cache/f'{i["id"]}.json').is_file()]
    if todo:
        device = torch.device('cpu')
        guard(device,deadline,preflight=True)
        model, weight = model_cpu('b')
        with torch.inference_mode():
            enc = ma.encode(model,torch.zeros(1,3,108,192),TOKENS)
        dims = (enc['features'].shape[1],enc['cls'].shape[1])
        current = load_heads(dims)
        earlier = [r for r in fixed_heads(dims) if r[1]=='raw_paired']
        spec = dict(source=source,files=digests,weights=weight,v5_code=code_identity(),tokens=TOKENS,
                    checkpoints={tag:digest for tag,_,_,digest in current+earlier},
                    frames=[identity for identity,_ in panel],
                    policy='Evaluate all fixed H59 endpoints, H51 development-leading paired arm and both frozen token controls. Calibration enters scoring only.')
        path = out/'protocol.json'
        if path.is_file() and json.loads(path.read_text())!=spec:
            raise ValueError('Fixed H60 replay changed between frame batches')
        if not path.is_file():
            save(path,spec)
        for item,row in todo[:7]:
            outcome = assess(model,item,load(item,row,readers),current,earlier)
            save(cache/f'{item["id"]}.json',outcome)
            print(f'{stage} {item["split"]} {item["id"]} native raw={outcome[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>7:
            return 75
    rows = [v for item,_ in panel for v in json.loads((cache/f'{item["id"]}.json').read_text())]
    with (out/'per_frame.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    done = dict(stage=stage,status='completed',source=source,wall_s=time.monotonic()-start,
                frames=len(panel),epoch_s=time.time(),command=list(argv))
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
