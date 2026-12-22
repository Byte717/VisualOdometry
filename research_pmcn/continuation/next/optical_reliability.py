"""Screen image-only reliability of a focal donor with grouped development folds."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..run import RUNS,append_event,quality,save
from .cross_receiver import BUDGET_B,BUDGET_L
from .decoder_adapt import guard
from .offaxis import grids
from .projective import centered_crop
from .replay_decoder import METRICS,image_tensor
from .resolution_mediation import cases,load
from .rotation_replay import split_depth
from .virtual_camera import decode,fov,model_cpu,norm_focal,recover,resize,samples

FEATURES = ('signed_focal_change','native_shift','crop_inconsistency','spatial_focal_dispersion',
            'projection_residual_change','relative_depth_range')


@torch.inference_mode()
def donor(model,rgb):
    cropped,ratio = centered_crop(rgb,.73)
    values = []
    for image in (rgb,cropped):
        raw = ma.decode(model,ma.encode(model,image_tensor(image),BUDGET_B))
        depth,_,f = recover(raw)
        values.append(norm_focal(f,*depth.shape))
    return dict(focal=values[0],crop_inconsistency=abs(float(np.log(values[1]*ratio[0]/values[0]))))


def local_cues(raw,native,transferred):
    extracted = grids(raw['points'][0].numpy(),raw['mask'][0].numpy()>.5)
    if extracted is None:
        return 0.,0.
    p,uv,_ = extracted
    h,w = raw['mask'].shape[-2:]
    image = (uv-.5)*np.array([1.,h/w])
    estimates = []
    for horizontal,vertical in ((0,0),(0,1),(1,0),(1,1)):
        sub = ((uv[:,0]>.5)==horizontal)&((uv[:,1]>.5)==vertical)
        if sub.sum()<30:
            continue
        design = np.stack((p[sub,:2],-image[sub]),axis=-1).reshape(-1,2)
        goal = (image[sub]*p[sub,2:]).reshape(-1)
        value,_,_,singular = np.linalg.lstsq(design,goal,rcond=None)
        if singular[-1]/max(1e-10,singular[0])>1e-3 and .12<value[0]<5.:
            estimates.append(np.log(value[0]/native))
    dispersion = float(np.std(estimates)) if len(estimates)>1 else 0.
    errors = []
    for f in (native,transferred):
        r = image/f
        origin = np.sum(r*(p[:,:2]-r*p[:,2:]))/np.maximum(1e-10,np.sum(r*r))
        miss = np.linalg.norm(p[:,:2]-r*(p[:,2:]+origin),axis=1)
        errors.append(max(1e-6,float(np.median(miss))))
    return dispersion,float(np.log(errors[1]/errors[0]))


@torch.inference_mode()
def frame(model,row,rgb,Z,B):
    raw = decode(model,resize(rgb),BUDGET_L)
    stock,_,f = recover(raw)
    native = norm_focal(f,*stock.shape)
    large = recover(raw,fov(B['focal']))[0]
    g,shape = split_depth(stock)
    delta = split_depth(large)[0]-g
    spread,residual = local_cues(raw,native,B['focal'])
    features = np.array([np.log(B['focal']/native),delta,B['crop_inconsistency'],spread,
                         residual,np.quantile(shape,.9)-np.quantile(shape,.1)],dtype=np.float64)
    yy,xx = np.where(np.isfinite(Z)&(Z>=.15)&(Z<=120.))
    if len(xx)>3000:
        rng = np.random.default_rng(int(sha256(row['id'].encode()).hexdigest()[:8],16))
        ids = rng.choice(len(xx),3000,replace=False)
        yy,xx = yy[ids],xx[ids]
    stock = samples(np.exp(g+shape).astype(np.float32),xx,yy,Z.shape)
    labels = Z[yy,xx]
    if not len(labels) or not np.isfinite(stock).all() or not np.isfinite(features).all():
        raise ValueError(f'Invalid optical-reliability sample: {row["id"]}')
    return dict(features=features,stock=stock,label=labels,multiplier=np.float64(np.exp(delta)))


def prepare(deadline):
    begin = time.monotonic()
    stage = 'H67'
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS/f'{stage}-{source}'
    b_dir,l_dir = out/'donors',out/'features'
    b_dir.mkdir(parents=True,exist_ok=True)
    l_dir.mkdir(exist_ok=True)
    rows = cases()
    b_todo = [row for row in rows if not (b_dir/f'{row["id"]}.json').is_file()]
    l_todo = [row for row in rows if not (l_dir/f'{row["id"]}.npz').is_file()]
    spec = dict(source=source,v5_code=code_identity(),cases=rows,features=list(FEATURES),
                camera='No supplied camera values in preparation, features or fitted gate.',
                rule='Development only. Candidate scores use fixed label support after RGB-only prediction.')
    path = out/'protocol.json'
    if path.is_file() and json.loads(path.read_text())!=spec:
        raise ValueError('H67 development data changed between batches')
    if not path.is_file():
        save(path,spec)
    dev = torch.device('cpu')
    cohort = data.V5Cohort()
    if b_todo:
        guard(dev,deadline,preflight=True)
        small,weight = model_cpu('b')
        for row in b_todo[:7]:
            rgb,_ = load(row,cohort)
            save(b_dir/f'{row["id"]}.json',dict(donor(small,rgb),weight=weight))
            print(f'{stage} donor {row["id"]}',flush=True)
            try:
                guard(dev,deadline)
            except MemoryError:
                return 75
        return 75
    if l_todo:
        guard(dev,deadline,preflight=True)
        model,_ = model_cpu('l')
        for row in l_todo[:4]:
            result = frame(model,row,*load(row,cohort),json.loads((b_dir/f'{row["id"]}.json').read_text()))
            path = l_dir/f'{row["id"]}.npz'
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream,**result)
            path.with_suffix('.part').replace(path)
            print(f'{stage} receiver {row["id"]}',flush=True)
            try:
                guard(dev,deadline)
            except MemoryError:
                return 75
        if len(l_todo)>4:
            return 75
    result = dict(stage=stage,status='completed',source=source,frames=len(rows),epoch_s=time.time(),
                  wall_s=time.monotonic()-begin)
    save(out/'done.json',result)
    append_event(result)
    return 0


def features_for(root):
    cases = json.loads((root/'protocol.json').read_text())['cases']
    records = []
    for row in cases:
        path = root/'features'/f'{row["id"]}.npz'
        with np.load(path,allow_pickle=False) as f:
            records.append(dict(row,x=f['features'],b=f['stock'].astype(np.float64),z=f['label'],
                                a=float(f['multiplier']),data_sha=ma.sha256_file(path)))
    return records


def fit(recs, covariates, risk_penalty):
    X = np.stack([r['x'] for r in recs])
    m,sd = X.mean(axis=0),X.std(axis=0).clip(min=.025)
    X = np.column_stack((np.ones(len(X)),np.clip((X-m)/sd,-5.,5.)))
    if not covariates:
        X = X[:,:1]
    family = {key:sum(row['family']==key for row in recs) for key in {r['family'] for r in recs}}
    w = np.array([1/(len(family)*family[r['family']]) for r in recs])
    ratios = [r['b']/r['z'] for r in recs]
    n = np.array([len(q) for q in ratios])
    starts = np.r_[0,np.cumsum(n)[:-1]]
    b = np.concatenate(ratios)
    shift = np.concatenate([value*(r['a']-1.) for r,value in zip(recs,ratios)])
    stock = np.add.reduceat(np.abs(b-1.),starts)/n

    def loss(theta):
        alpha = expit(X@theta.reshape(-1))
        error = b+np.repeat(alpha,n)*shift-1.
        norm = np.sqrt(error**2+1e-6)
        image = np.add.reduceat(norm,starts)/n-.001
        grad = np.add.reduceat(error*shift/norm,starts)/n
        positive = image>stock+.003
        loss_robust = image+risk_penalty*np.maximum(0.,image-stock-.003)
        slope = w*(1+risk_penalty*positive)*grad*alpha*(1.-alpha)
        regularization = .02*np.sum(theta[1:]**2)
        return float(w@loss_robust)+regularization,X.T@slope+np.r_[0.,.04*theta[1:]]

    answer = minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
                      bounds=[(-3.,3.)]+[(-3.,3.)]*(X.shape[1]-1))
    if not answer.success or not np.isfinite(answer.x).all():
        raise ArithmeticError(f'Optical gate optimization failed: {answer.message}')
    return m,sd,answer.x


def replay(records):
    families = sorted({r['family'] for r in records})
    folds = [('family_disjoint',f,[r for r in records if r['family']==f]) for f in families]
    hashed = {r['group']: int(sha256(r['group'].encode()).hexdigest()[:8],16)%3 for r in records}
    folds.extend(('group_disjoint',str(i),[r for r in records if hashed[r['group']]==i]) for i in range(3))
    scored,fits = [],[]
    for split,name,held in folds:
        withheld = {r['group'] for r in held}
        train = [r for r in records if r['group'] not in withheld]
        fitted = dict(constant=fit(train,False,0.),cue_gate=fit(train,True,0.),
                      conservative=fit(train,True,.65))
        fits.append(dict(split=split,fold=name,groups=sorted(withheld),fitted={
            arm:[v.tolist() for v in values] for arm,values in fitted.items()}))
        for row in held:
            scores = {'baseline':0.,'transfer':1.,'half':.5}
            for arm,(m,sd,w) in fitted.items():
                x = np.r_[1.,np.clip((row['x']-m)/sd,-5.,5.)]
                scores[arm] = float(expit(x[:len(w)]@w))
            for arm,gain in scores.items():
                value = row['b']*(1+gain*(row['a']-1.))
                measured = quality(row['z'],value,0.)
                scored.append(dict(split=split,fold=name,id=row['id'],group=row['group'],family=row['family'],
                                   arm=arm,donor_weight=gain,n=len(value),**dict(zip(METRICS,measured))))
    return scored,fits


def fit_gate():
    previous = list(RUNS.glob('H67-*/done.json'))
    if len(previous)!=1:
        raise ValueError('H68 requires one completed H67 input panel')
    begin = time.monotonic()
    root = previous[0].parent
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS/f'H68-{source}'
    out.mkdir(exist_ok=True)
    records = features_for(root)
    scores,fits = replay(records)
    save(out/'protocol.json',dict(source=source,v5_code=code_identity(),features=FEATURES,
                                  sample_digests={r['id']:r['data_sha'] for r in records},
                                  rule='Fit inside each outer family or group fold. No confirmation cohorts.'))
    save(out/'fits.json',fits)
    with (out/'per_frame.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    done = dict(stage='H68',status='completed',source=source,wall_s=time.monotonic()-begin,
                frames=len(records),epoch_s=time.time())
    save(out/'done.json',done)
    append_event(done)
    return 0


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('H67','H68'),default='H67')
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return prepare(time.monotonic()+3800) if args.stage=='H67' else fit_gate()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
