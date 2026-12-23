import json, numpy as np
import core, run_lines as r
z=np.load('e.npz'); runs=z['runs'].tolist(); E=z['E']; sets=z['sets']; places=z['places']
c=lambda x: E[:, [runs.index(q) for q in x]].mean(1)
photo=lambda x: np.mean([np.abs(x[sets==s]).mean() for s in r.SETS])
m=json.load(open('part_main.json')); d=json.load(open('part_models.json')); v=json.load(open('part_variants.json'))
print('photo-equal, U: MetricAnything %.4f, first four models %.4f (report: .115, .101)'%(photo(c(r.MODELS[:1])),photo(c(r.MODELS[:4]))))
# loop check on the real data, K main, k=2 and 6, place part and not
import itertools
L=np.stack([c(x) for x in r.LINES['main']['K'].values()],1)
def slow(k,eq):
    o=[]
    for s in r.SETS:
        gs=[L[places==p] for p in np.unique(places[sets==s])]; mu=np.mean([g.mean(0) for g in gs],0)
        o.append(np.mean([np.mean([np.abs((g-mu+mu.mean() if eq else g)[:,list(q)].mean(1)).mean() for q in itertools.combinations(range(6),k)]) for g in gs]))
    return np.mean(o)
A=m['K']['line_average']
for k in (2,5):
    print(k, abs(slow(k,False)-A['1_with_set_averages']['all_sets']['curve'][k-1]['value']), abs(slow(k,True)-A['2_place_part_only']['all_sets']['curve'][k-1]['value']))
for cond in 'KU':
  for w in ('line_average','one_member_per_line'):
    a=m[cond][w]; s=a['3_shared_share']['all_sets']
    print(cond,w,'c',s['c'],'v',s['v'],'c0',s['c0'],'mean of set shares',s['mean_of_the_per_set_shares'],'inside sets',s['extra_share_inside_sets'])
    print('  fixed set avg gains',{k:[round(x[q],2) for q in ('value','lo','hi')] for k,x in a['2_place_part_only']['all_sets_with_set_averages_held_fixed_in_draws']['gain_pct'].items()})
    print('  total gain', a['1_with_set_averages']['all_sets']['total_gain_pct_last_vs_first'], 'expected gains unrelated', {k:round(x['value'],1) for k,x in a['4_expected']['rms_if_unrelated_beyond_set_averages']['gain_pct'].items()},'rms measured gains',{k:(round(x['value'],1),round(x['hi'],2)) for k,x in a['4_expected']['rms_measured']['gain_pct'].items()})
x=v['K_extra_without_depthvlm']['line_average']; print('no DepthVLM share', x['3_shared_share']['all_sets']['share_c_over_v'], 'unrelated', [round(q['value'],3) for q in x['4_expected']['mean_abs_if_unrelated_beyond_set_averages']['curve']])
# seed check of borderline flags
for seed in (1,2,3):
    W=core.Weights(sets,places,2000,seed,r.SETS); a=core.analyse(L,W,core.all_subsets(6)); g=a['1_with_set_averages']['all_sets']['gain_pct']
    print('seed',seed,{k:round(g[k]['hi'],3) for k in g})
print('seed 0',{k:round(q['hi'],3) for k,q in A['1_with_set_averages']['all_sets']['gain_pct'].items()})
one=m['K']['one_member_per_line']['1_with_set_averages']['all_sets']['gain_pct']; print('one member',{k:round(q['hi'],3) for k,q in one.items()})
