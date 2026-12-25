import gzip, json, numpy as np, os, sys
ROOT='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA=ROOT+'/research_autonomy'
Z=json.load(gzip.open(RA+'/experiments/X6_claim1/odds_exposed_errors.json.gz','rt'))
print(Z.keys())
print({k:(v if not isinstance(v,(dict,list)) else type(v).__name__) for k,v in Z.items()})
for s,v in Z['sets'].items():
    print(s, list(v.keys()), np.array(v['e']).shape, len(v['place']), len(set(v['place'])), v['place'][:3])
z=np.load(RA+'/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
print(z.files)
for f in z.files: print(f, z[f].shape, z[f].dtype, z[f][:3] if z[f].ndim==1 else '')
print([str(r) for r in z['runs']])
print(np.unique(z['ds'], return_counts=True))
