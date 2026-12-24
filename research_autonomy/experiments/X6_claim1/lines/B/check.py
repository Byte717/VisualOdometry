import json, numpy as np
from lines_lib import *
from run_lines import *
C=json.load(open('lines_B.json'))['conditions']
for c in ('K_main','U_main'):
  for a in ('line_average','one_member'):
    r=C[f'{c}:{a}']; print(c,a,'upper ends q1',[round(g['ci'][1],3) for g in r['q1_mean_abs']['gain_pct']],'q2',[round(g['ci'][1],3) for g in r['q2_common_set_average']['gain_pct']])
    for n in ('extra_q2_set_averages_not_refit','extra_set_average_zero'): print('   ',n,'flat from',r[n]['flat_for_all_k_from'],[round(x,4) for x in r[n]['point']],[round(g['ci'][1],2) for g in r[n]['gain_pct']])
    e=r['q3_q4_shared']['expected_curves']
    for n in e: print('   ',n,'gain',[f"{x:.1f} [{l:.1f},{h:.1f}]" for x,(l,h) in zip(e[n]['gain_pct'],e[n]['gain_ci'])],'scaled',[round(x,4) for x in e[n]['scaled_to_mean_abs_at_k1']])
    s=r['q3_q4_shared']['all_sets']; print('   ',{k:(round(v,4) if not isinstance(v,list) else np.round(v,2).tolist()) for k,v in s.items()}); print('   total',r['q1_mean_abs']['total_gain_1_to_K_pct'])
z=np.load('errors.npz'); runs=z['runs'].tolist(); E=z['E']; S=z['sets']
# against the source's own summary (all photos of a set; ETH3D differs because locked scenes are dropped)
w=0
for i,r in enumerate(runs):
    p=(f'/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/{r}/results.json')
    if not Path(p).exists(): print('no results.json:',r); continue
    j=json.load(open(p)); last=i
    for s in SETS:
        if s!='ETH3D' and 'scale' in j[s]: w=max(w,abs(np.abs(E[S==s,i]).mean()-j[s]['scale']['abs_err']))
print('largest gap to source abs_err',w, 'example bias',j['DDAD']['scale']['bias'],E[S=='DDAD',last].mean())
# other seeds for the borderline marks
R,L=T['K_main']; col=lambda m:E[:,runs.index(R[m])]
seeds={}
for how in ('avg','one'):
    X=np.column_stack([np.mean([col(m) for m in (ms if how=='avg' else [FIRST[n]])],0) for n,ms in L]); W,k=subsets(6)
    for sd in range(5):
        d=Design(SETS,S,z['places'],2000,sd); a=curve_abs(d,X,W,k); g=seeds.setdefault(how,[]); g.append([q['ci'][1] for q in a['gain_pct']]); print(how,sd,'upper ends',[round(g['ci'][1],2) for g in a['gain_pct']])
json.dump(dict(note='upper ends of the gain intervals, K main, k=2..6, five other seeds', **seeds), open('part_seeds.json','w'), indent=1)
