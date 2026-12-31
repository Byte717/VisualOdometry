"""Independent re-check of F1 / F3(+2 lp) / H28 interpolation / Q6 family split / C3 diag level, from the per-pixel
float16 log-ratio dumps (GT used only to score; descriptive). Streams one image at a time (low RSS).
Mask: pixels finite in BOTH the row and its in-run L (pairwise common). Pooled = family-equal mean of
100*ln(M_S/M_L), M = frame-mean AbsRel. Quick CI: same group-bootstrap mechanics as v_perimage.py (10k)."""
import csv, hashlib, numpy as np
from pathlib import Path
EXP=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
C=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/cache/teacher_eval')
def pi(p):
    d={}
    for r in csv.DictReader(open(p)): d.setdefault(r['id'],{})[r['mode']]=r
    return d
H=EXP/'VOD-E022_b1_heal_tied_heads/harness_reads'; H2=EXP/'VOD-E022_b2_heal_width_heads/harness_reads'
ROWS={ # name: (per_image.csv, dump dir, L name)
 'L22':(H/'L1200_dev/per_image.csv', C/'heal/VOD-E022_b1_heal_tied_heads/harness_reads__L1200_dev', None),
 'b1u0':(H/'VOD-E022_b1_heal_tied_heads@u0000_dev/per_image.csv', C/'heal/VOD-E022_b1_heal_tied_heads/harness_reads__VOD-E022_b1_heal_tied_heads@u0000_dev','L22'),
 'b1u250':(H/'VOD-E022_b1_heal_tied_heads@u0250_dev/per_image.csv', C/'heal/VOD-E022_b1_heal_tied_heads/harness_reads__VOD-E022_b1_heal_tied_heads@u0250_dev','L22'),
 'b2u0':(H2/'VOD-E022_b2_heal_width_heads@u0000_dev/per_image.csv', C/'heal/VOD-E022_b2_heal_width_heads/harness_reads__VOD-E022_b2_heal_width_heads@u0000_dev','L22'),
 'b2u250':(H2/'VOD-E022_b2_heal_width_heads@u0250_dev/per_image.csv', C/'heal/VOD-E022_b2_heal_width_heads/harness_reads__VOD-E022_b2_heal_width_heads@u0250_dev','L22'),
 'L23':(EXP/'VOD-E023_eval/L1200_dev/per_image.csv', C/'VOD-E023_eval__L1200_dev', None),
 'T0':(EXP/'VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e_dev/per_image.csv', C/'VOD-E023_eval__vitl-F9r101w+ps+rma7b4c1693e_dev','L23'),
 'TB0':(EXP/'VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev/per_image.csv', C/'VOD-E023_eval__vitl-F9r101w+ps+rma7b4c1693e+wb0_dev','L23'),
 'TB0r':(EXP/'VOD-E023_eval/vitl-F9r101w+ps+rmba4fd8da0e+wb0_dev/per_image.csv', C/'VOD-E023_eval__vitl-F9r101w+ps+rmba4fd8da0e+wb0_dev','L23'),
}
P={k:pi(v[0]) for k,v in ROWS.items()}
ids=sorted(P['L22']); fams=sorted({P['L22'][i]['U']['family'] for i in ids})
fam={i:P['L22'][i]['U']['family'] for i in ids}; grp={i:P['L22'][i]['U']['group'] for i in ids}
ell={k:{i:float(P[k][i]['U']['log_metric_scale']) for i in ids} for k in P}
fle={k:{i:float(P[k][i]['U']['focal_log_err']) for i in ids} for k in P}
q=np.sqrt(1-0.42)
SH={'act':lambda dl,b:0.0,'tl':lambda dl,b:-dl,'varonly':lambda dl,b:-(dl-b),'half':lambda dl,b:-0.5*(dl-b),
    'biasonly':lambda dl,b:-b,'v42':lambda dl,b:-(1-q)*(dl-b)}
res={}   # (row, shiftname, mode) -> {id: absrel}
base={}  # (Lname, mode, c) -> {id: absrel}  (teacher with constant offset c)
def ar(e): return float(np.mean(np.abs(np.expm1(e))))
maxdiff=0.0
for i in ids:
    cache={}
    def load(k):
        if k not in cache:
            z=np.load(ROWS[k][1]/f'{i}.npz'); cache[k]=(z['U'].astype(np.float32), z['K'].astype(np.float32))
        return cache[k]
    for Ln in ('L22','L23'):
        U,K=load(Ln)
        for c in (0.0,0.02):
            m=np.isfinite(U)&np.isfinite(K)
            base.setdefault((Ln,'U',c),{})[i]=ar(U[m]+c); base.setdefault((Ln,'K',c),{})[i]=ar(K[m]+c)
            base.setdefault((Ln,'Kc',c),{})[i]=ar(U[m]-fle[Ln][i]+c)
    for k,(p,dd,Ln) in ROWS.items():
        if Ln is None: continue
        U,K=load(k); LU,LK=load(Ln)
        m=np.isfinite(U)&np.isfinite(K)&np.isfinite(LU)&np.isfinite(LK)
        maxdiff=max(maxdiff, abs(ar(U[np.isfinite(U)])-float(P[k][i]['U']['raw_absrel']))/float(P[k][i]['U']['raw_absrel']))
        dl=ell[k][i]-ell[Ln][i]
        b=np.mean([ell[k][j]-ell[Ln][j] for j in ids])
        for sn,f in SH.items():
            s=f(dl,b)
            res.setdefault((k,sn,'U'),{})[i]=ar(U[m]+s); res.setdefault((k,sn,'K'),{})[i]=ar(K[m]+s)
            res.setdefault((k,sn,'Kc'),{})[i]=ar(U[m]-fle[k][i]+s)
        # L on the same pairwise mask (for the pooled ratio denominators)
        res.setdefault((k,'Lpair','U'),{})[i]=ar(LU[m]); res.setdefault((k,'Lpair','K'),{})[i]=ar(LK[m])
        res.setdefault((k,'Lpair','Kc'),{})[i]=ar(LU[m]-fle[Ln][i])
    del cache
print('max rel diff own-mask raw U vs per_image: %.2e (float16 dumps)'%maxdiff)
def famlr(a,b): return {f:100*np.log(np.mean([a[i] for i in ids if fam[i]==f])/np.mean([b[i] for i in ids if fam[i]==f])) for f in fams}
def pooled(a,b): return float(np.mean(list(famlr(a,b).values())))
def sseed(label): return np.random.default_rng(np.random.SeedSequence(20261224, spawn_key=(int(hashlib.sha256(label.encode()).hexdigest()[:8],16),)))
def gcounts(groups, draws, rng):
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True); g=len(uniq)
    pick=rng.integers(g,size=(draws,g))+(np.arange(draws)*g)[:,None]
    return np.bincount(pick.ravel(),minlength=draws*g).reshape(draws,g).astype(np.float64)[:,inv]
def boot(a,b,label,draws=10000):
    per=[]
    for f in fams:
        ii=[i for i in ids if fam[i]==f]; W=gcounts([grp[i] for i in ii],draws,sseed(label+f))
        xa=np.array([a[i] for i in ii]); xb=np.array([b[i] for i in ii])
        with np.errstate(all='ignore'): per.append(100*np.log((W@xa)/(W@xb)))
    bb=np.mean(per,axis=0); return np.percentile(bb,5),np.percentile(bb,95)
for k in ('T0','TB0','TB0r','b2u0','b2u250','b1u250','b1u0'):
    Lp={m:res[(k,'Lpair',m)] for m in ('U','K','Kc')}
    line=[k]
    for m in ('U','K','Kc'):
        v={sn:pooled(res[(k,sn,m)],Lp[m]) for sn in SH}
        line.append('%s act %+.2f tl %+.2f varonly %+.2f half %+.2f biasonly %+.2f v42 %+.2f'%(m,v['act'],v['tl'],v['varonly'],v['half'],v['biasonly'],v['v42']))
    lo,hi=boot(res[(k,'tl','U')],res[(k,'act','U')],'tl'+k)
    line.append('quick CI (teacher l - actual) U [%+.2f, %+.2f]'%(lo,hi))
    line.append('per-family U act %s | tl %s'%({f:round(v,2) for f,v in famlr(res[(k,'act','U')],Lp['U']).items()},{f:round(v,2) for f,v in famlr(res[(k,'tl','U')],Lp['U']).items()}))
    print('\n  '.join(line))
for Ln in ('L22','L23'):
    print(Ln,'teacher +2 lp constant: U %+.2f K %+.2f Kc %+.2f'%tuple(pooled(base[(Ln,m,0.02)],base[(Ln,m,0.0)]) for m in ('U','K','Kc')))
