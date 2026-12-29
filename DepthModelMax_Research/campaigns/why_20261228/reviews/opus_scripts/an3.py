import pandas as pd,numpy as np
from an_model import *
f=lambda r:pd.read_csv(f'analysis/{r}__long.csv')
for r in ['detail_depth','moge_s']:
    x=f(r); B=fit(x.scaled.values); s=x.size_log.values; pred=s+np.log(x.true_median_m.values); ark=(x.split=='arkit_dev').values
    base=raw(B,s); groups=x.group.unique(); rng=np.random.default_rng(0)
    shifts=np.arange(-.5,.31,.02); RG=np.array([raw(B,s+g) for g in shifts])
    dev=lambda v:.5*v[ark].mean()+.5*v[~ark].mean()
    W=np.where(ark,1/ark.sum(),1/(~ark).sum())
    outA,outB=np.zeros(len(x)),np.zeros(len(x)); knots=np.log([.7,1.2,2,3.5,6])
    basis=np.stack([np.interp(pred,knots,np.eye(5)[i]) for i in range(5)],1)
    # leave-one-group-out: constant shift; and shift by predicted-size bin
    bins=np.digitize(pred,np.log([1.0,1.5,2.5,4.5]))
    for g in groups:
        te=(x.group==g).values; tr=~te
        k=(RG[:,tr]*W[tr]).sum(1).argmin(); outA[te]=RG[k,te]
        for b in np.unique(bins[te]):
            m=tr&(bins==b); kk=RG[:,m].mean(1).argmin() if m.sum()>=20 else k; outB[te&(bins==b)]=RG[kk,te&(bins==b)]
    print(r,'modelled dev',dev(base).round(3),'| constant shift, held-out scene',dev(outA).round(3),'| shift by predicted size, held-out scene',dev(outB).round(3),
      'arkit',base[ark].mean().round(3),outB[ark].mean().round(3),'hyp',base[~ark].mean().round(3),outB[~ark].mean().round(3))
    for b in range(5):
        m=bins==b
        if m.sum(): print('  pred bin',b,'n',m.sum(),'median size err',np.median(s[m]).round(3),'sd',s[m].std().round(3),'AbsRel-best shift',shifts[RG[:,m].mean(1).argmin()].round(2))
a,b=f('detail_depth'),f('moge_s')
for sp in ['arkit_dev','hypersim_dev']:
    i=(a.split==sp).values; A,Bm=fit(a.scaled[i].values),fit(b.scaled[i].values); s,t=a.size_log[i].values,b.size_log[i].values
    print(sp,'average the two sizes: ours',raw(A,(s+t)/2).mean().round(3),'MoGe shape',raw(Bm,(s+t)/2).mean().round(3))
    # oracle: remove only the scene-mean size error / only the within-scene
    g=a.group[i]; m=a.size_log[i].groupby(g).transform('mean').values
    print('   remove scene-mean size error',raw(A,s-m).mean().round(3),' remove within-scene',raw(A,m).mean().round(3))
    for k in range(4): print('   bin',k,'bias ours',a[f'bias_bin{k}'][i].mean().round(3),'moge',b[f'bias_bin{k}'][i].mean().round(3),'err',a[f'err_bin{k}'][i].mean().round(3),b[f'err_bin{k}'][i].mean().round(3))
    d=(a.raw-b.raw)[i]; top=d.nlargest(30).index; print('   top-30 gap photos: true median',a.true_median_m[top].median().round(2),'our size',a.size_log[top].mean().round(2),'moge size',b.size_log[top].mean().round(2),'scenes',a.group[top].nunique())
    dd=(a.raw-b.raw)[i].groupby(g).mean(); print('   se of scene-level raw gap',(dd.std()/len(dd)**.5).round(3))
# noise of the primary measure between near-identical designs, scene-paired
c=f('ray_range')
for n in ['ray_range','detail_shared_s1','tile_depth','moge_s']:
    c=f(n); v=0;mu=0
    for sp in ['arkit_dev','hypersim_dev']:
        i=(a.split==sp).values; d=(c.raw-a.raw)[i].groupby(a.group[i]).mean(); e=(c.scaled-a.scaled)[i].groupby(a.group[i]).mean()
        v+=np.array([d.var()/len(d),e.var()/len(e)])/4; mu+=np.array([d.mean(),e.mean()])/2
    print(n,'- base: dev raw diff %.3f se %.3f | shape diff %.3f se %.3f'%(mu[0],v[0]**.5,mu[1],v[1]**.5))
