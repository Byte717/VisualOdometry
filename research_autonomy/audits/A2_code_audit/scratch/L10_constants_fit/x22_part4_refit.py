"""Re-count after.py part 4 (constants fitted on the other six sets, whole photos, unknown camera, applied to MoGe-2 whole photos) with the constants fitted again in every draw (as B4/B5/e28_2 do). Read-only."""
import sys, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x22'); sys.path.insert(0, RA+'/code/x12')
import judge as J
D=J.D
P, ds, pl, *_ = D.read_public(); fn=np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R=J.load(RA+'/results/x22', ds, fn); keys=list(zip(ds.tolist(), fn.tolist()))
was={(m,c): P[m+J.KEY[c]] for m in ('moge2',) for c in 'UK'}
new={(m,c): np.array([was[m,c][j] if s=='DIODE' else R[m,s,i,'W',c]['e'] for j,(s,i) in enumerate(keys)], float) for (m,c) in was}
S=D.SEVEN
# weights per set, same draws as D.means
W={}; idx={}
for i,s in enumerate(S):
    k=ds==s; _,j,c=np.unique(pl[k], return_inverse=True, return_counts=True); n=len(c)
    W[s]=(np.vstack([np.ones(n), np.random.default_rng([D.SEED,i]).multinomial(n, np.full(n,1/n), D.DRAWS)])/n)[:, j]/c[j]
def wmed(v, w):  # rows of w: weights; v values; lowest weighted median
    o=np.argsort(v, kind='stable'); c=np.cumsum(w[:,o],1); return v[o][(c>=c[:,-1:]/2).argmax(1)]
for fitname, z in (('cut', was), ('whole', new)):
    ef=z['moge2','U']
    for c in 'UK':
        es=new['moge2',c]; num=np.zeros(D.DRAWS+1); den=np.zeros(D.DRAWS+1); fixed=np.zeros(D.DRAWS+1)
        for s in S:
            oth=[q for q in S if q!=s]; v=np.concatenate([-ef[ds==q] for q in oth]); w=np.hstack([W[q] for q in oth])
            k=wmed(v, w)  # per draw
            m=ds==s; num+= (W[s]*np.abs(es[m][None]+k[:,None])).sum(1)/7; den+=(W[s]*np.abs(es[m][None])).sum(1)/7; fixed+=(W[s]*np.abs(es[m][None]+k[0])).sum(1)/7
        for name,x in (('refit',num),('fixed',fixed)):
            g=100*(1-x/den); print(f'fitted on {fitname}, camera {c}, {name}: {g[0]:.1f} [{np.percentile(g[1:],2.5):.1f}, {np.percentile(g[1:],97.5):.1f}]')
