"""Independent re-check (descriptive, dev_select, GT used only to score) of the scale-head-output counterfactuals.
For each row S: replace S's per-image log metric scale l_S by the teacher's l_L (exact: D ~ e^l), or by l_L + pooled
mean(l_S - l_L) ('var only': keep S's bias, remove its per-image spread). Pooled = mean over families of
100*ln(M_S/M_L), M = frame-mean AbsRel. Bootstrap: family-stratified group resampling, 2000 draws (not the registered
estimator)."""
import csv, sys, numpy as np
from pathlib import Path
EXP=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
DUMP=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval/heal')
ROWS={'L':('VOD-E022_b1_heal_tied_heads','L1200_dev'),
      'Tu0':('VOD-E022_b1_heal_tied_heads','VOD-E022_b1_heal_tied_heads@u0000_dev'),
      'b1u250':('VOD-E022_b1_heal_tied_heads','VOD-E022_b1_heal_tied_heads@u0250_dev'),
      'Wu0':('VOD-E022_b2_heal_width_heads','VOD-E022_b2_heal_width_heads@u0000_dev'),
      'b2u250':('VOD-E022_b2_heal_width_heads','VOD-E022_b2_heal_width_heads@u0250_dev'),
      'a2u250':('VOD-E022_a2_heal_width_lr2e5','VOD-E022_a2_heal_width_lr2e5@u0250_dev')}
def load(name):
    run,lab=ROWS[name]
    pi={}
    for r in csv.DictReader(open(EXP/run/'harness_reads'/lab/'per_image.csv')):
        pi.setdefault(r['id'],{})[r['mode']]=r
    d={}
    for i,m in pi.items():
        z=np.load(DUMP/run/f'harness_reads__{lab}'/f'{i}.npz')
        u=z['U'].astype(np.float64); k=z['K'].astype(np.float64)
        d[i]=dict(fam=m['U']['family'],grp=m['U']['group'],eU=u,eK=k,l=float(m['U']['log_metric_scale']),
                  fle=float(m['U']['focal_log_err']),rawU=float(m['U']['raw_absrel']),rawK=float(m['K']['raw_absrel']),
                  rawKc=float(m['Kc']['raw_absrel']))
    return d
def absrel(e):
    e=e[np.isfinite(e)]; return float(np.mean(np.abs(np.expm1(e))))
R={n:load(n) for n in ROWS}
ids=sorted(R['L']); fams=sorted({R['L'][i]['fam'] for i in ids})
# sanity: recomputed raw absrel equals per_image
mx=0
for n in R:
    for i in ids:
        mx=max(mx,abs(absrel(R[n][i]['eU'])-R[n][i]['rawU'])/R[n][i]['rawU'], abs(absrel(R[n][i]['eK'])-R[n][i]['rawK'])/R[n][i]['rawK'])
print('max rel diff recomputed vs per_image raw (U,K): %.2e (float16 dumps)'%mx)
nanfrac=np.mean([np.mean(~np.isfinite(R['L'][i]['eU'])) for i in ids]); print('mean non-finite fraction in dumps %.3f'%nanfrac)
def per_image(n, mode, shift):
    out={}
    for i in ids:
        x=R[n][i]; s=shift(i)
        if mode=='U': e=x['eU']+s
        elif mode=='K': e=x['eK']+s
        else: e=x['eU']-x['fle']+s
        out[i]=absrel(e)
    return out
def pooled(a,b,sel=None):
    v=[]
    for f in fams:
        ii=[i for i in ids if R['L'][i]['fam']==f and (sel is None or i in sel)]
        v.append(np.log(np.mean([a[i] for i in ii])/np.mean([b[i] for i in ii])))
    return 100*np.mean(v)
grp={}
for i in ids: grp.setdefault((R['L'][i]['fam'],R['L'][i]['grp']),[]).append(i)
rng=np.random.default_rng(1)
fg={f:[g for g in grp if g[0]==f] for f in fams}
def boot(a,b,draws=2000):
    vals=[]
    for _ in range(draws):
        v=[]
        for f in fams:
            gs=fg[f]; pick=rng.integers(0,len(gs),len(gs)); ii=[i for p in pick for i in grp[gs[p]]]
            v.append(np.log(np.mean([a[i] for i in ii])/np.mean([b[i] for i in ii])))
        vals.append(100*np.mean(v))
    return np.percentile(vals,[5,95])
base={m:per_image('L',m,lambda i:0.0) for m in ('U','K','Kc')}
for n in ('Tu0','b1u250','Wu0','b2u250','a2u250'):
    dl={i:R[n][i]['l']-R['L'][i]['l'] for i in ids}
    bias=np.mean([dl[i] for i in ids])
    line=[n, 'mean dl %+.2f rms %.2f'%(100*bias,100*np.sqrt(np.mean([dl[i]**2 for i in ids])))]
    for m in ('U','K','Kc'):
        act=per_image(n,m,lambda i:0.0); ts=per_image(n,m,lambda i:-dl[i]); vo=per_image(n,m,lambda i:-(dl[i]-bias))
        half=per_image(n,m,lambda i:-0.5*(dl[i]-bias))
        lo,hi=boot(ts,act)
        line.append('%s act %+.2f | tscale %+.2f (tscale-act [%+.2f,%+.2f]) | var-only %+.2f | half-var %+.2f'%(m,pooled(act,base[m]),pooled(ts,base[m]),lo,hi,pooled(vo,base[m]),pooled(half,base[m])))
    print('\n  '.join(line))
