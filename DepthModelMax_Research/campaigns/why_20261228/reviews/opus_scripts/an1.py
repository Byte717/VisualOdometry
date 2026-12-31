import pandas as pd,numpy as np
R=['detail_depth','moge_s','ray_range','tile_depth','depthpro_s','depthpro_s_nofov','depthpro_s_one','detail_shared_s1']
D={r:pd.read_csv(f'analysis/{r}__long.csv').set_index(['split','id']) for r in R}
for sp in ['arkit_dev','hypersim_dev']:
    X={r:D[r].loc[sp] for r in R}; idx=X['moge_s'].index
    print('\n##',sp,[X[r].index.equals(idx) for r in R])
    S=pd.DataFrame({r:X[r].size_log.reindex(idx) for r in R}); g=X['moge_s'].group; t=np.log(X['moge_s'].true_median_m)
    print('size corr\n',S.corr().round(2).to_string())
    for r in R:
        e=S[r]; p=e+t
        b=np.cov(t,p)
        between=e.groupby(g).mean(); within=e-e.groupby(g).transform('mean')
        f=X[r].focal_log
        print(f"{r:18s} mean {e.mean():+.3f} sd {e.std():.3f} mae {e.abs().mean():.3f} | err~true slope {np.polyfit(t,e,1)[0]:+.2f} | true~pred slope {np.polyfit(p,t,1)[0]:.2f} corr {np.corrcoef(p,t)[0,1]:.2f} | var between-scene share {between.var(ddof=0)/e.var(ddof=0):.2f} | focal corr {np.corrcoef(f,e)[0,1]:+.2f} sd {f.std():.3f} mean {f.mean():+.3f} | mae if focal removed {(e-f).abs().mean():.3f}")
    m=S[R[:7]].mean(1); print('mean of 7: sd',m.std().round(3),'mae',m.abs().mean().round(3))
    w,_=np.linalg.eigh(S.cov().values); print('PC1 share',(w[-1]/w.sum()).round(2))
    # gap
    a,b=X['detail_depth'],X['moge_s'].reindex(X['detail_depth'].index)
    rng=np.random.default_rng(0)
    for k in ['raw','scaled','affine','edge','flat']:
        d=(a[k]-b[k]); s=d.groupby(a.group).mean().values
        bs=np.array([rng.choice(s,len(s)).mean() for _ in range(10000)])
        print(k,'gap',d.mean().round(3),'scene CI',np.percentile(bs,[2.5,97.5]).round(3),'scenes better',(s>0).mean().round(2),'median photo gap',d.median().round(3))
    for r in R: print(r,X[r][['raw','scaled','affine','range_ratio']].mean().round(3).to_dict())
