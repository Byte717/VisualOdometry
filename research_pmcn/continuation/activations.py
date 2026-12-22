"""H06: readout-verified activation interchange in pretrained MoGe-2."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from .adversarial import render
from .run import RUNS, append_event, check, save

AXES = ('native_scale', 'metric_depth', 'known_focal', 'recovered_focal', 'relative_spread', 'semantic_context')
B_SHA = '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'


def archived(rows):
    cls, spatial = {}, {}
    for domain in sorted({r.domain for r in rows}):
        name = data.CACHE / f'features_A.vitl_{domain}.npz'
        with np.load(name, allow_pickle=False) as f:
            cls.update(zip(f['keys'], f['cls']))
            spatial.update(zip(f['keys'], f['neck0']))
    metrics = {}
    for line in (data.CACHE/'records.jsonl').read_text().splitlines():
        row = json.loads(line)
        metrics[f'{row["domain"]}_{row["index"]:03d}'] = row['models']['A.vitl']
    cohort = data.V5Cohort()
    targets = []
    for row in rows:
        with np.load(data.CACHE/'samples'/f'{row.sample_id}.npz', allow_pickle=False) as s:
            mask = (s['gt'] > 0) & (s['A.vitl|unknown|final'] > 0)
            logz = np.log(s['gt'][mask])
        # Spatial spread is computed from full positive predictions, not the GT mask.
        with np.load(data.CACHE/'maps'/f'{row.sample_id}.npz', allow_pickle=False) as s:
            p = s['A.vitl'].astype(np.float32)
            spread = np.diff(np.quantile(np.log(p[p>0]), [.1,.9]))[0]
        a = metrics[row.sample_id]
        entry = next(e for e in cohort.manifest['domains'][row.domain]['entries'] if e['index'] == row.index)
        with np.load(cohort.root/row.domain/f'{row.index:03d}.npz', allow_pickle=False) as obj:
            K = obj['K']
        focal = float(np.log(K[0] / entry['hw'][1]))
        semantic = {'nyu':0.,'diode_indoor':0.,'kitti':1.,'diode_outdoor':1.}.get(row.domain,np.nan)
        targets.append([np.log(a['metric_scale']), float(logz.mean()), focal, np.log(a['unknown']['focal']),
                        spread, semantic])
    return (np.stack([cls[r.sample_id] for r in rows]).astype(np.float64),
            np.stack([spatial[r.sample_id] for r in rows]).astype(np.float64), np.asarray(targets))


def ridge(x, y):
    valid = np.isfinite(y)
    x, y = x[valid], y[valid]
    centre = x.mean(0)
    centred = x - centre
    gamma = 12. * np.trace(np.einsum('ni,mi->nm', centred, centred)) / centred.size
    gram = np.einsum('ni,mi->nm', centred, centred)
    d = np.linalg.solve(gram + np.eye(len(x)) * gamma, y - y.mean())
    coef = np.einsum('ni,n->i', centred, d)
    return centre, coef, float(y.mean())


def predict(x, model):
    mu, w, y0 = model
    return np.einsum('ni,i->n', x - mu, w) + y0


def native_head(path):
    if ma.sha256_file(path) != data.BASE_SHA:
        raise ValueError('MoGe-2 ViT-L checkpoint SHA mismatch')
    blob = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    dims = blob['model_config']['scale_head']['dims']
    layers = []
    for i, (a,b) in enumerate(zip(dims[:-1],dims[1:])):
        layers.append(nn.Linear(a,b))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    module = nn.Sequential(*layers)
    module.load_state_dict({k[len('scale_head.'):]:v for k,v in blob['model'].items()
                            if k.startswith('scale_head.')},strict=True)
    return module.eval()


def probe(rows, out, deadline):
    x, spatial, labels = archived(rows)
    head = native_head(ma.CHECKPOINTS['moge2_vitl'])

    def exact_readout(a):
        with torch.inference_mode():
            return head(torch.tensor(a,dtype=torch.float32))[:,0].numpy()

    base = exact_readout(x)
    np.testing.assert_allclose(base, labels[:,0], rtol=4e-4, atol=.0015)
    readouts = []
    for block,features in (('CLS',x),('neck_pool',spatial)):
        for family in sorted({r.family for r in rows}):
            check(deadline)
            test = np.array([i for i,r in enumerate(rows) if r.family == family])
            train = np.array([i for i,r in enumerate(rows) if r.family != family])
            fits = [ridge(features[train], labels[train,j]) for j in range(len(AXES))]
            vectors = np.stack([w/np.linalg.norm(w) for _,w,_ in fits])
            for j, name in enumerate(AXES):
                ok = np.isfinite(labels[test,j])
                pred = predict(features[test],fits[j])
                for i in np.flatnonzero(ok):
                    readouts.append(dict(family=family, block=block, axis=name, kind='probe', sample=rows[test[i]].sample_id,
                                         expected=float(labels[test[i],j]), observed=float(pred[i]),
                                         constant=float(fits[j][2])))
            if block != 'CLS':
                continue
            orth = vectors[0] - np.einsum('ij,j->i', np.linalg.qr(vectors[2:].T)[0],
                                           np.linalg.qr(vectors[2:].T)[0].T @ vectors[0])
            orth /= np.linalg.norm(orth)
            rng = np.random.default_rng(23)
            random = rng.normal(size=x.shape[1])
            random /= np.linalg.norm(random)
            directions = list(zip(AXES,vectors)) + [('scale_minus_nuisance',orth),('random',random)]
            native_mag = np.std(np.einsum('ni,i->n',x[train],vectors[0]))
            target_baseline = np.stack([predict(x[test], fit) for fit in fits],-1)
            for name,d in directions:
                changed = exact_readout(x[test] + native_mag*d)
                other = np.stack([predict(x[test] + native_mag*d, fit) for fit in fits],-1)
                # Same activation-vector distance for every direction.
                for j,t in enumerate(test):
                    r = dict(family=family, block=block, axis=name, kind='add_equal_norm', sample=rows[t].sample_id,
                             expected=0., observed=float(changed[j]-base[t]), constant=float(native_mag))
                    for c,h in enumerate(AXES):
                        r[f'probe_delta_{h}'] = float(other[j,c]-target_baseline[j,c])
                    readouts.append(r)
                coords = np.einsum('ni,i->n',x[test],d)
                # Rank-one swap from an actual held donor. Choose a different
                # image by receiver-focals/shape proximity, never depth error.
                n = np.array([labels[test,2],labels[test,3],labels[test,4]]).T
                n /= np.maximum(n.std(axis=0),.03)
                distances = np.linalg.norm(n[:,None]-n[None],axis=-1) + np.eye(len(n))*100
                donor = (distances + .3*(coords[:,None]-coords[None])**2 /
                         max(coords.std()**2,.001)).argmin(1)
                patched = x[test] + (coords[donor]-coords)[:,None]*d
                actual = exact_readout(patched)
                for j,t in enumerate(test):
                    readouts.append(dict(family=family, block=block, axis=name, kind='interchange',
                                         sample=rows[t].sample_id, expected=float(base[test[donor[j]]]-base[t]),
                                         observed=float(actual[j]-base[t]), constant=float(abs(coords[donor[j]]-coords[j]))))
    path = out/'cached_activations.csv'
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(readouts[0]) + [f'probe_delta_{axis}' for axis in AXES])
        writer.writeheader()
        writer.writerows(readouts)
    return float(np.max(np.abs(base-labels[:,0])))


def decoded_interchanges(out, deadline, tokens=160, seeds=(921, 1147, 1855)):
    # B is small enough for the guard. No MPS involvement.
    check(deadline)
    model, info = ma.load_moge2('moge2_vitb','cpu',verify=True)
    if info['sha256'] != B_SHA:
        raise ValueError('MoGe-2 ViT-B checkpoint identity mismatch')
    results = []
    with torch.inference_mode():
        for seed in seeds:
            check(deadline)
            names = ('ordinary','wide','deep','new_palette')
            renders = [render(seed,n) for n in names]
            enc = [ma.encode(model,torch.from_numpy(image[None]),tokens) for image,_ in renders]
            real = [ma.decode(model,item) for item in enc]
            baseline = ma.recover_depth(real[0]['points'],real[0]['mask'],real[0]['log_scale'])
            for i,name in enumerate(names[1:],1):
                donor = ma.recover_depth(real[i]['points'],real[i]['mask'],real[i]['log_scale'])
                c = ma.decode(model,enc[0],cls=enc[i]['cls'])
                p = ma.decode(model,enc[0],features=enc[i]['features'])
                for mode,d in (('cls_swap',c),('spatial_swap',p),('rendered_donor',real[i])):
                    rec = ma.recover_depth(d['points'],d['mask'],d['log_scale'])
                    same = baseline['valid'] & rec['valid']
                    error = rec['depth'][same].log() - baseline['depth'][same].log()
                    if len(error) == 0:
                        raise ValueError('No matched duplicate geometry support')
                    results.append(dict(seed=seed, intervention=name, mode=mode, n=int(same.sum()),
                                        delta_log_scale=float(d['log_scale'][0]-real[0]['log_scale'][0]),
                                        delta_log_focal=float((rec['focal']/baseline['focal']).log()[0]),
                                        median_shift=float(error.median()),
                                        median_aligned_shape_change=float((error-error.median()).abs().median()),
                                        point_max_delta=float((d['points']-real[0]['points']).abs().max()),
                                        donor_focal=float(donor['focal'][0])))
    save(out/'decoder_interchanges.json',results)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--head-only',action='store_true')
    parser.add_argument('--seconds',type=int,default=480)
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start = time.monotonic()
    deadline = start+args.seconds
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS/f'H06-{source}'
    out.mkdir(exist_ok=True)
    append_event(dict(stage='H06',status='started',source=source,epoch_s=time.time()))
    error = probe([r for r in data.index() if r.origin=='v5'],out,deadline)
    mode = 'cached and decoder'
    if args.head_only:
        mode = 'cached only'
    else:
        try:
            decoded_interchanges(out,deadline)
        except MemoryError as exc:
            mode = f'cached only. Resource stop: {exc}'
    event = dict(stage='H06',status='completed',source=source,wall_s=time.monotonic()-start,
                 max_abs_logscale_parity_error=error,mode=mode,baseline_sha=data.BASE_SHA,
                 donor_sha=B_SHA,epoch_s=time.time(),bytes_downloaded=0, command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    print(event,flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
