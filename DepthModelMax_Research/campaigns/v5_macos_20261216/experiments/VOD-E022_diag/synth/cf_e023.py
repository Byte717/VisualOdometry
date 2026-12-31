"""Same counterfactual as cf_check.py for the E023 tied rows (T0, TB0, TB0r) vs E023's in-run L. Descriptive."""
import csv, numpy as np
from pathlib import Path
EXP=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E023_eval')
DUMP=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval')
def load(lab):
    pi={}
    for r in csv.DictReader(open(EXP/lab/'per_image.csv')): pi.setdefault(r['id'],{})[r['mode']]=r
    d={}
    for i,m in pi.items():
        z=np.load(DUMP/f'VOD-E023_eval__{lab}'/f'{i}.npz')
        d[i]=dict(fam=m['U']['family'],eU=z['U'].astype(np.float64),eK=z['K'].astype(np.float64),l=float(m['U']['log_metric_scale']),fle=float(m['U']['focal_log_err']))
    return d
def ar(e): return float(np.mean(np.abs(np.expm1(e))))
L=load('L1200_dev'); ids=sorted(L); fams=sorted({L[i]['fam'] for i in ids})
def pooled(a,b): return 100*np.mean([np.log(np.mean([a[i] for i in ids if L[i]['fam']==f])/np.mean([b[i] for i in ids if L[i]['fam']==f])) for f in fams])
def pim(R,mode,sh):
    o={}
    for i in ids:
        x=R[i]; e=x['eU'] if mode=='U' else (x['eK'] if mode=='K' else x['eU']-x['fle']); o[i]=ar(e+sh(i))
    return o
base={m:pim(L,m,lambda i:0.0) for m in 'U K Kc'.split()}
for lab in ('vitl-F9r101w+ps+rma7b4c1693e_dev','vitl-F9r101w+ps+rma7b4c1693e+wb0_dev','vitl-F9r101w+ps+rmba4fd8da0e+wb0_dev'):
    S=load(lab); dl={i:S[i]['l']-L[i]['l'] for i in ids}; b=np.mean(list(dl.values()))
    s=[lab[:42]]
    for m in ('U','K','Kc'):
        s.append('%s act %+.2f tscale %+.2f var-only %+.2f half %+.2f'%(m,pooled(pim(S,m,lambda i:0.0),base[m]),pooled(pim(S,m,lambda i:-dl[i]),base[m]),pooled(pim(S,m,lambda i:-(dl[i]-b)),base[m]),pooled(pim(S,m,lambda i:-0.5*(dl[i]-b)),base[m])))
    print('\n  '.join(s))
