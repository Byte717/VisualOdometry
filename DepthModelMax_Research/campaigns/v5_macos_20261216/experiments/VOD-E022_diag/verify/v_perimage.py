"""Independent per-image (CSV-only) re-checks of design-note F3/F4/F6/C2/brief claims. CPU, read-only. Descriptive.
Bootstrap: family-stratified group resampling, mechanics of teacher_eval.group_counts (frame weighting), seed 20261224,
10k draws, families pooled with aligned draws; RNG labels differ from the harness, so CIs are 'quick-registered-like'."""
import csv, hashlib, numpy as np
from pathlib import Path
EXP=Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
def rd(path):
    d={}
    for r in csv.DictReader(open(path)):
        if r['status']!='ok': continue
        d.setdefault(r['mode'],{})[r['id']]=r
    return d
R={}
b1=EXP/'VOD-E022_b1_heal_tied_heads/harness_reads'; b2=EXP/'VOD-E022_b2_heal_width_heads/harness_reads'
a=EXP/'VOD-E022_a_heal_tied_lr2e5/harness_reads'; a2=EXP/'VOD-E022_a2_heal_width_lr2e5/harness_reads'
R['L']=rd(b1/'L1200_dev/per_image.csv'); R['B']=rd(b1/'B1200_dev/per_image.csv')
for u in ('0000','0100','0250'):
    R['b1u'+u]=rd(b1/f'VOD-E022_b1_heal_tied_heads@u{u}_dev/per_image.csv')
    R['b2u'+u]=rd(b2/f'VOD-E022_b2_heal_width_heads@u{u}_dev/per_image.csv')
    R['au'+u]=rd(a/f'VOD-E022_a_heal_tied_lr2e5@u{u}_dev/per_image.csv')
    R['a2u'+u]=rd(a2/f'VOD-E022_a2_heal_width_lr2e5@u{u}_dev/per_image.csv')
E23=EXP/'VOD-E023_eval'
R['L23']=rd(E23/'L1200_dev/per_image.csv'); R['T0']=rd(E23/'vitl-F9r101w+ps+rma7b4c1693e_dev/per_image.csv')
R['TB0']=rd(E23/'vitl-F9r101w+ps+rma7b4c1693e+wb0_dev/per_image.csv'); R['TB0r']=rd(E23/'vitl-F9r101w+ps+rmba4fd8da0e+wb0_dev/per_image.csv')
ids=sorted(R['L']['U']); fams=sorted({R['L']['U'][i]['family'] for i in ids})
assert all(len(R[k]['U'])==104 for k in R), {k:len(R[k]['U']) for k in R}
fam={i:R['L']['U'][i]['family'] for i in ids}; grp={i:R['L']['U'][i]['group'] for i in ids}
# control identity across runs
for k in ('L23',):
    mx=max(abs(float(R[k]['U'][i]['log_metric_scale'])-float(R['L']['U'][i]['log_metric_scale'])) for i in ids)
    print('L (E022 b1 run) vs L (E023): max |dl| %.3g'%mx)
def col(k,c,mode='U'): return np.array([float(R[k][mode][i][c]) for i in ids])
famidx={f:np.array([fam[i]==f for i in ids]) for f in fams}
def fmean(x): return float(np.mean([x[famidx[f]].mean() for f in fams]))
# bootstrap
def sseed(label): return np.random.default_rng(np.random.SeedSequence(20261224, spawn_key=(int(hashlib.sha256(label.encode()).hexdigest()[:8],16),)))
def gcounts(groups, draws, rng):
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True); g=len(uniq)
    pick=rng.integers(g,size=(draws,g))+(np.arange(draws)*g)[:,None]
    return np.bincount(pick.ravel(),minlength=draws*g).reshape(draws,g).astype(np.float64)[:,inv]
def boot_diff(x, label, draws=10000):
    """x: per-image paired difference; pooled = family-equal mean; returns point, LB, UB (5/95)."""
    per=[]
    for f in fams:
        m=famidx[f]; W=gcounts([grp[i] for i,mm in zip(ids,m) if mm], draws, sseed(label+f))
        per.append(W@x[m]/W.sum(1))
    b=np.mean(per,axis=0); return fmean(x), np.percentile(b,5), np.percentile(b,95)
def pr(name,t): print('%-60s %+.2f [%+.2f, %+.2f]'%(name,100*t[0],100*t[1],100*t[2]))
# --- F3: teacher focal bias
fL=col('L','focal_log_err')
print('F3 teacher mean signed fle: frame mean %+.2f lp, family-equal %+.2f lp; per family %s'%(100*fL.mean(),100*fmean(fL),{f:round(100*fL[famidx[f]].mean(),2) for f in fams}))
print('C2 teacher mean |fle|: frame %.2f, fam-eq %.2f'%(100*np.abs(fL).mean(),100*fmean(np.abs(fL))))
for k in ('b1u0000','b2u0000','au0250','a2u0250','b1u0250','b2u0250','T0','TB0','TB0r'):
    f=col(k,'focal_log_err'); print('  %-8s mean |fle| fam-eq %.2f (frame %.2f); vs L'%(k,100*fmean(np.abs(f)),100*np.abs(f).mean()), end=' '); pr('', boot_diff(np.abs(f)-np.abs(fL),'fle'+k))
for arm in ('a','a2','b1','b2'):
    f0=col(arm+'u0000','focal_log_err'); f1=col(arm+'u0250','focal_log_err'); pr('F3 |fle| change u250-u0 '+arm, boot_diff(np.abs(f1)-np.abs(f0),'dfle'+arm))
# --- F4: |dl| and |dphi| vs teacher
lL=col('L','log_metric_scale')
for arm in ('b2','b1','a'):
    s=[]
    for u in ('0000','0100','0250'):
        dl=col(arm+'u'+u,'log_metric_scale')-lL; dp=col(arm+'u'+u,'focal_log_err')-fL
        s.append('u%s |dl| %.2f |dphi| %.2f'%(u,100*fmean(np.abs(dl)),100*fmean(np.abs(dp))))
    print('F4',arm,'; '.join(s))
    d0=np.abs(col(arm+'u0000','log_metric_scale')-lL); d1=np.abs(col(arm+'u0250','log_metric_scale')-lL)
    pr('F4 paired |dl| change u250-u0 '+arm, boot_diff(d1-d0,'dl'+arm))
    p0=np.abs(col(arm+'u0000','focal_log_err')-fL); p1=np.abs(col(arm+'u0250','focal_log_err')-fL)
    pr('F4 paired |dphi| change u250-u0 '+arm, boot_diff(p1-p0,'dp'+arm))
# --- F1 rms dl, bias; H-delta sd
lL23=col('L23','log_metric_scale')
for k,ref in (('T0',lL23),('TB0',lL23),('TB0r',lL23),('b2u0000',lL),('b2u0250',lL),('b1u0250',lL),('b1u0000',lL),('a2u0250',lL),('au0250',lL)):
    dl=col(k,'log_metric_scale')-ref
    print('F1 %-8s dev dl mean %+.2f lp  rms %.2f  sd %.2f  fam-eq mean %+.2f'%(k,100*dl.mean(),100*np.sqrt(np.mean(dl**2)),100*dl.std(),100*fmean(dl)))
# --- brief: mean |s_i| U
for k in ('L','b1u0000','b2u0000','b2u0250','a2u0250','b1u0250'):
    s=col(k,'s_i'); print('brief mean |s_U| %-8s frame %.4f fam-eq %.4f'%(k,np.abs(s).mean(),fmean(np.abs(s))))
# --- Kc factor identity: log kc = -fle ?
kc=np.array([float(R['b2u0250']['Kc'][i]['kc_factor']) for i in ids]); f=col('b2u0250','focal_log_err')
print('check log(kc_factor) + fle: max |.| = %.2e'%np.max(np.abs(np.log(kc)+f)))
