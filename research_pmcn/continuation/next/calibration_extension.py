"""H61: replay the frozen calibrated gate on additional road routes and cameras."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import frozen_fit, load_model, resources
from ..geometry import positive
from ..run import RUNS, append_event, quality, save
from .drivingstereo_extra import OUT as EXTRA,read_extra
from .material_confirmation import supports
from .registered_mediation import tensor
from .replay_decoder import METRICS
from .transcg import OUT as TRANSCG
from .virtual_camera import fov, recover, samples

TOKENS = 1800
PERTURBATIONS = (('true',1.),('low',.90),('high',1.10))


def load_material(row):
    path = TRANSCG/f'{row["id"]}.npz'
    if ma.sha256_file(path)!=row['sha256']:
        raise ValueError(f'Changed TransCG assessment file {row["id"]}')
    with np.load(path,allow_pickle=False) as file:
        return tuple(file[k] for k in ('rgb','gt','K','material'))


def conditions():
    road,read_road = read_extra()
    table = [(dict(split='DrivingStereoNew',id=r.sample_id,group=r.group,family=r.family),r)
             for r in road]
    rows = json.loads((TRANSCG/'manifest.json').read_text())['rows']
    table.extend((dict(split='TransCG',id=r['id'],group=r['group'],family='TransCG'),r) for r in rows)
    return table,read_road


@torch.inference_mode()
def predictions(model, rgb, F, coefficients):
    factor = 384/min(rgb.shape[:2])
    image = cv2.resize(rgb,(round(rgb.shape[1]*factor),round(rgb.shape[0]*factor)),interpolation=cv2.INTER_AREA)
    raw = ma.decode(model,ma.encode(model,tensor(image),TOKENS))
    unknown, usable, _ = recover(raw)
    u = np.log(np.maximum(.01,unknown))
    for tag,multiplier in PERTURBATIONS:
        known, valid, _ = recover(raw,fov(F*multiplier))
        common = positive(unknown)&positive(known)&usable&valid
        shape = np.log(np.maximum(.01,known))-u
        if np.any(common):
            change = shape[common]
            delta = float(change.mean())
            descriptor = np.array([1.,delta,abs(delta),change.std(),u[common].mean(),u[common].std()])
            gate_scale,gate_shape = (1/(1+np.exp(-coefficients@descriptor))).tolist()
        else:
            delta,gate_scale,gate_shape = 0.,0.,0.
        estimates = [('baseline',unknown,0.,0.),('known_K',known,1.,1.),
                     ('only_metric_response',np.exp(u+delta),1.,0.),
                     ('half_blend',np.exp(u+.5*shape),.5,.5),
                     ('factorized_gate',np.exp(u+gate_scale*delta+gate_shape*(shape-delta)),gate_scale,gate_shape)]
        yield tag,common,estimates


def scores(model,identity,clip,coeff):
    rgb,z,K,material = clip
    forecasts = list(predictions(model,rgb,float(K[0,0]/rgb.shape[1]),coeff))
    rng = np.random.default_rng(int(sha256(identity['id'].encode()).hexdigest()[:8],16))
    if material is None:
        eligible = np.flatnonzero(np.isfinite(z)&(z>=.15)&(z<=120.))
        groups = {'full':rng.choice(eligible,min(len(eligible),24000),replace=False)}
    else:
        groups = supports(z,material,rng)
    rows = []
    for lens,common,maps in forecasts:
        for metric_region,indices in groups.items():
            yy,xx = np.unravel_index(indices,z.shape)
            support = samples(common.astype(np.float32),xx,yy,z.shape)>.999
            masks = {'label':np.ones(len(xx),dtype=bool),'common':support}
            for arm,d,alpha,beta in maps:
                value = samples(d,xx,yy,z.shape)
                if not np.isfinite(value).all():
                    raise FloatingPointError(f'Nonfinite calibrated prediction {identity["id"]}/{arm}')
                for name,mask in masks.items():
                    if not mask.any():
                        continue
                    m = quality(z[yy[mask],xx[mask]],np.maximum(.01,value[mask]),0.)
                    split = f'{identity["split"]}_{metric_region}_{lens}_{name}'
                    rows.append(dict(identity,split=split,arm=arm,n=int(mask.sum()),n_total=len(mask),
                                     common_coverage=float(support.mean()),nonpositive=float((value[mask]<=0).mean()),
                                     alpha=alpha,beta=beta,**dict(zip(METRICS,m))))
    return rows


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start = time.monotonic()
    deadline = start+2700
    files = ('calibration_extension.py','drivingstereo_extra.py','drivingstereo.py','material_confirmation.py')
    digests = {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:16]
    stage = 'H61'
    out = RUNS/f'{stage}-{source}'
    cache = out/'frames'
    cache.mkdir(parents=True,exist_ok=True)
    rows,read_road = conditions()
    coeff,fit = frozen_fit()
    cases = [i for i,_ in rows]
    todo = [(i,r) for i,r in rows if not (cache/f'{i["id"]}.json').is_file()]
    if todo:
        resources(deadline,preflight=True)
        model = load_model()
        protocol = dict(source=source,files=digests,code=code_identity(),weight=data.BASE_SHA,fit=fit,
                        cohorts={p.name:sha256((p/'manifest.json').read_bytes()).hexdigest() for p in (EXTRA,TRANSCG)},
                        frames=cases,tokens=TOKENS,perturbations=[list(x) for x in PERTURBATIONS],
                        decision='Primary uses supplied focal and fixed ground-truth support. Common model support and focal perturbations are separate diagnostics.')
        path = out/'protocol.json'
        if path.is_file() and json.loads(path.read_text())!=protocol:
            raise ValueError('Frozen H61 protocol changed between frame batches')
        if not path.is_file():
            save(path,protocol)
        for identity,row in todo[:3]:
            clip = load_material(row) if identity['split']=='TransCG' else (*read_road(row),None)
            observed = scores(model,identity,clip,coeff)
            save(cache/f'{identity["id"]}.json',observed)
            print(f'{stage} {identity["id"]} full labelled support={observed[0]["n"]:,}',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>3:
            return 75
    matched = [v for item in cases for v in json.loads((cache/f'{item["id"]}.json').read_text())]
    with (out/'per_frame.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=matched[0].keys())
        writer.writeheader()
        writer.writerows(matched)
    done = dict(stage=stage,status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(rows),command=list(argv))
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
