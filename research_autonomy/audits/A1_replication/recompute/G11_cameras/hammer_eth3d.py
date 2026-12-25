import gzip, json, collections, sys
import numpy as np
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
def load(p):
    return [json.loads(l) for l in gzip.open(R+p,'rt')]
H=load('experiments/X16_benchmark_cutouts/lens_hammer.jsonl.gz')
E=load('experiments/X16_benchmark_cutouts/lens_eth3d.jsonl.gz')
out={}
print('keys', collections.Counter(tuple(sorted(r.keys())) for r in H))
print('why HAMMER', collections.Counter(r.get('why') for r in H))
print('why ETH3D', collections.Counter(r.get('why') for r in E))
scH=lambda r: r['a'].split('_traj')[0]
scE=lambda r: r['a'].split('/')[0]
uH=[r for r in H if r['usable']]
uE=[r for r in E if r['usable']]
out['H_pairs']=len(H); out['H_usable']=len(uH)
out['H_scenes_all']=sorted(set(scH(r) for r in H)); out['H_scenes_usable']=sorted(set(scH(r) for r in uH))
out['E_pairs']=len(E); out['E_usable']=len(uE)
out['E_scenes_all']=sorted(set(scE(r) for r in E)); out['E_scenes_usable']=sorted(set(scE(r) for r in uE))
# locked scenes check
for r in E:
    assert scE(r) not in ('delivery_area','pipes','terrace')
lnH=np.array([r['ln'] for r in uH]); lnE=np.array([r['ln'] for r in uE])
out['H_within5_n']=int((np.abs(lnH)<=0.05+1e-9).sum()); out['H_within5_pct']=100*out['H_within5_n']/len(uH)
out['H_within5_s_n']=int((np.abs(np.exp(lnH)-1)<=0.05+1e-12).sum())
out['E_within5_n']=int((np.abs(lnE)<=0.05+1e-9).sum())
per={}
for sc in out['H_scenes_usable']:
    v=np.sort(np.array([r['ln'] for r in uH if scH(r)==sc])); n=len(v)
    per[sc]=dict(n=n, median=float(np.median(v)), lower=float(v[(n-1)//2]), upper=float(v[n//2]))
out['H_per_scene']=per
out['H_max_abs_median_ln_pct']=100*max(abs(p['median']) for p in per.values())
out['H_max_abs_median_s_pct']=100*max(abs(np.exp(p['median'])-1) for p in per.values())
out['H_max_abs_lowermid_ln_pct']=100*max(abs(p['lower']) for p in per.values())
out['H_max_abs_uppermid_ln_pct']=100*max(abs(p['upper']) for p in per.values())
out['H_max_abs_eithermid_ln_pct']=100*max(max(abs(p['lower']),abs(p['upper'])) for p in per.values())
# first 'no epipolar fit' (crash class) position in file order
idx=[i for i,r in enumerate(H) if r.get('why') and 'epipolar' in r.get('why')]
out['H_noepi_indices']=idx[:10]; out['H_noepi_count']=len(idx)
json.dump(out, open('hammer_eth3d_out.json','w'), indent=1)
for k,v in out.items(): print(k, v)
