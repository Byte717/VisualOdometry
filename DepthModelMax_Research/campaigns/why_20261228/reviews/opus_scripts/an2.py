import pandas as pd,numpy as np
from an_model import *
R=['detail_depth','moge_s','ray_range','tile_depth','depthpro_s','depthpro_s_nofov','depthpro_s_one','detail_shared_s1']
D={r:pd.read_csv(f'analysis/{r}__long.csv').set_index(['split','id']) for r in R}
for sp in ['arkit_dev','hypersim_dev']:
    X={r:D[r].loc[sp] for r in R}; a,b=X['detail_depth'],X['moge_s']
    print('\n##',sp)
    for r in R:
        x=X[r]; B=fit(x.scaled.values); m=raw(B,x.size_log.values)
        gl={g:raw(B,x.size_log.values+g).mean() for g in np.arange(-.4,.21,.05)}
        k=min(gl,key=gl.get)
        over=x.size_log>0
        print(f"{r:18s} true raw {x.raw.mean():.3f} modelled {m.mean():.3f} photo corr {np.corrcoef(m,x.raw)[0,1]:.3f} | best global log shift {k:+.2f} -> {gl[k]:.3f} (now {gl[min(gl,key=abs)]:.3f}) | raw when oversize {x.raw[over].mean():.3f} under {x.raw[~over].mean():.3f}")
    A,Bm=fit(a.scaled.values),fit(b.scaled.values)
    print('ours/ours',raw(A,a.size_log.values).mean().round(3),'MoGe shape+our size',raw(Bm,a.size_log.values).mean().round(3),'our shape+MoGe size',raw(A,b.size_log.values).mean().round(3),'moge/moge',raw(Bm,b.size_log.values).mean().round(3))
    for f in (.75,.5): print('our size err x',f,raw(A,a.size_log.values*f).mean().round(3))
    # shape-gradient share under L1 log loss: std of sign(e) over pixels, 2*sqrt(p(1-p))
    p=sharepos(A,a.size_log.values); print('L1 shape-gradient rms relative to aligned: mean',(2*np.sqrt(p*(1-p))).mean().round(2),'photos <0.5:',((2*np.sqrt(p*(1-p)))<.5).mean().round(2))
    # raw gap concentration
    d=(a.raw-b.raw).sort_values(ascending=False); print('raw gap: top 10% photos carry',(d.iloc[:30].sum()/d.sum()).round(2),'; share where ours worse',(d>0).mean().round(2))
    d=(a.scaled-b.scaled).sort_values(ascending=False); print('shape gap: top 10% photos carry',(d.iloc[:30].sum()/d.sum()).round(2))
    # by true distance
    q=pd.qcut(a.true_median_m,3); print(pd.DataFrame({'ours_raw':a.raw,'moge_raw':b.raw,'ours_sc':a.scaled,'moge_sc':b.scaled,'ours_size':a.size_log,'moge_size':b.size_log}).groupby(q,observed=True).mean().round(3).to_string())
    print('shape ratio ours/moge',(a.scaled.mean()/b.scaled.mean()).round(2),'affine ratio',(a.affine.mean()/b.affine.mean()).round(2),'shape corr photo',np.corrcoef(a.scaled,b.scaled)[0,1].round(2))
