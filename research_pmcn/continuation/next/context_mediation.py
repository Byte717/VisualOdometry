"""H30: do scene-content cues mediate scale when physical geometry is held fixed?"""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import resources
from ..mediation import effects, extract, layers
from ..run import RUNS, append_event, save
from .paired_train import render
from .registered_mediation import patch_after_layer, tensor
from .virtual_camera import discovery_rows, model_cpu

TOKEN_BUDGET = 192
LAYERS = (2, 6, 11)
N_CASES = 12


def photometric_pair(rgb, seed):
    luma = cv2.cvtColor(cv2.resize(rgb,(96,64),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
    real = luma.astype(np.float64)
    real -= real.mean()
    amplitude = np.abs(np.fft.rfft2(real))
    noise = np.random.default_rng(seed).normal(size=real.shape)
    phase = np.angle(np.fft.rfft2(noise))
    shuffled = np.fft.irfft2(amplitude * np.exp(1j * phase), s=real.shape)
    factor = min(.007, .42 / max(np.max(abs(real)), np.max(abs(shuffled)), 1.))
    return .5 + factor * real, .5 + factor * shuffled


def billboard(seed, textures):
    rgb, log_z, camera = render(seed,'ordinary')
    base = rgb.transpose(1,2,0).astype(np.float32) / 255.
    z = np.exp(log_z)
    h,w = z.shape
    y,x = np.mgrid[:h,:w].astype(np.float32) + .5
    f,cx,cy = camera
    f = np.exp(f) * w
    ray = np.stack(((x-(.5+cx)*w)/f,(y-(.5+cy)*h)/f,np.ones_like(x)),-1)
    yaw = np.deg2rad(-17 + 8 * (seed % 5))
    horizontal = np.array([np.cos(yaw),0.,-np.sin(yaw)])
    normal = np.array([np.sin(yaw),0.,np.cos(yaw)])
    centre = np.array([0.,0.,1.7 + .13 * (seed % 5)])
    with np.errstate(divide='raise',invalid='raise'):
        along = (centre @ normal) / (ray @ normal)
    hit = ray * along[...,None] - centre
    u,v = (hit @ horizontal) / 1.9 + .5, hit[...,1] / 1.26 + .5
    board = (along > 0.) & (along < z) & (u >= 0.) & (u < 1.) & (v >= 0.) & (v < 1.)
    if board.mean() < .18:
        raise ArithmeticError('The controlled decal is not visible enough')
    views = {}
    for name, pattern in textures.items():
        q = cv2.remap(pattern,(u*pattern.shape[1]-.5).astype(np.float32),
                      (v*pattern.shape[0]-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        image = base.copy()
        image[board] = q[board,None]
        views[name] = (255*image).round().astype(np.uint8)
    metric_depth = np.where(board,along,z).astype(np.float32)
    return views, metric_depth, float(board.mean())


def exemplar_pairs():
    cohort = data.V5Cohort()
    rows = discovery_rows()
    selected = {}
    for domain in ('kitti','nyu'):
        samples = [r for r in rows if r.family == domain]
        chosen = sorted(samples,key=lambda r:sha256(('H30:'+r.sample_id).encode()).digest())[:4]
        selected[domain] = chosen
    if any(len(v)!=4 for v in selected.values()):
        raise ValueError('Need four preselected decal examples per source')
    assets = {}
    for group in selected.values():
        for frame in group:
            source = cohort.load(frame.domain,frame.index).rgb
            if sha256(source.tobytes()).hexdigest() != frame.rgb_sha:
                raise ValueError('Decal source differs from frozen exposure records')
            assets[frame.sample_id] = source
    return selected,assets


def intervene(model, views, frame_id, blocks, coverage):
    out = []
    with torch.inference_mode():
        reference = tensor(views['indoor'])
        base, _ = extract(model, reference[0].numpy(), TOKEN_BUDGET, blocks)
        base_hw=(base['base_h'],base['base_w'])
        pure = ma.decode(model,base)
        native = ma.recover_depth(pure['points'],pure['mask'],pure['log_scale'])
        for condition,image in views.items():
            if condition == 'indoor':
                continue
            rgb = tensor(image)
            donor, tokens = extract(model, rgb[0].numpy(), TOKEN_BUDGET, blocks)
            donor_hw = donor['base_h'], donor['base_w']
            out.append(dict(case=frame_id, donor=condition, site='full_input', board_coverage=coverage,
                            **effects(model, donor, native, pure)))
            for index,block in blocks.items():
                for mode in ('registered','channel_control','cls'):
                    mixed = patch_after_layer(model,reference,TOKEN_BUDGET,block,tokens[index],
                                              donor_hw,base_hw,(1.,1.),mode)
                    out.append(dict(case=frame_id,donor=condition,site=f'{index}_{mode}',board_coverage=coverage,
                                    **effects(model,mixed,native,pure)))
    return out


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start + 800
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS / f'H30-{source}'
    out.mkdir(exist_ok=True)
    chosen,assets = exemplar_pairs()
    plan = [(i,chosen['nyu'][i % 4].sample_id,chosen['kitti'][(i + i//4) % 4].sample_id) for i in range(N_CASES)]
    save(out/'protocol.json',dict(source=source,plan=plan,geometry='fixed textured panel and rendered occluders',
                                  controls='Equal-spectrum phase controls at decal generation, before projection and quantization. These are scene-content proxies.',
                                  tokens=TOKEN_BUDGET, layers=LAYERS))
    todo = [(i,a,b) for i,a,b in plan if not (out/f'case_{i}.json').exists()]
    if todo:
        resources(deadline,preflight=True)
        model, _ = model_cpu('b')
        modules = layers(model)
        blocks = {index:modules[index] for index in LAYERS}
        for i,a,b in todo[:4]:
            x,xx = photometric_pair(assets[a], 640+i)
            y,yy = photometric_pair(assets[b], 660+i)
            views,z,coverage = billboard(121020+i,dict(indoor=x,indoor_phase=xx,outdoor=y,outdoor_phase=yy))
            stats = intervene(model,views,i,blocks,coverage)
            save(out/f'case_{i}.json',dict(depth_sha=sha256(z.tobytes()).hexdigest(), rows=stats))
            print(f'H30 scene {i} {len(stats)} interventions',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>4:
            return 75
    with (out/'interventions.csv').open('w',newline='') as stream:
        for i,_,_ in plan:
            records=json.loads((out/f'case_{i}.json').read_text())['rows']
            writer=csv.DictWriter(stream,fieldnames=records[0].keys())
            if i==0:
                writer.writeheader()
            writer.writerows(records)
    result=dict(stage='H30',status='completed',source=source,epoch_s=time.time(),
                wall_s=time.monotonic()-start,cases=N_CASES,command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
