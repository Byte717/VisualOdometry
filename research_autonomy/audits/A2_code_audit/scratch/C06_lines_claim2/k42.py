import json, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
J = json.load(open(R+'/experiments/X4/K42/result.json'))
print({m: round(J['seven_sets'][m]['constant_hindsight'], 5) for m in ('moge2', 'metricanything_pointmap')}, J['seven_sets']['moge2']['plus_constant_vs_raw'])
Z = np.load(R+'/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = Z['E'], Z['runs'].tolist(), Z['ds'], Z['fn']
pl = Z['pl'].copy().astype(object)
for j in range(len(ds)):
    if ds[j] == 'NYUv2': pl[j] = str(int(fn[j])//8)
    if ds[j] == 'DDAD': pl[j] = str(int(fn[j].split('/')[1])//80)
w = np.zeros(len(ds))
for s in np.unique(ds):
    i = np.flatnonzero(ds == s); u, k, c = np.unique(pl[i].astype(str), return_inverse=True, return_counts=True); w[i] = 1/c[k]/len(u)
def wmed_k(e, w):
    ks = np.unique(-e); obj = [np.sum(w*np.abs(e+k)) for k in ks[::max(1, len(ks)//4000)]]
    # exact: weighted median of -e
    o = np.argsort(-e); cw = np.cumsum(w[o]); return -e[o][np.searchsorted(cw, cw[-1]/2)]
for m in ('moge2', 'metricanything_pointmap'):
    e = E[:, runs.index(m)]; k = wmed_k(e, w); print(m, 'hindsight k', round(k, 5), 'obj', np.sum(w*np.abs(e+k))/7, 'raw', np.sum(w*np.abs(e))/7)
