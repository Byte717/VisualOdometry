"""Extra, not in the spec: K main and U main curves with one set left out."""
import json, numpy as np
from lines_lib import *
from run_lines import *
z=np.load('errors.npz'); runs=z['runs'].tolist(); out={}
for c in ('K_main','U_main'):
    R,L=T[c]
    for how in ('line_average','one_member'):
        X=np.column_stack([np.mean([z['E'][:,runs.index(R[m])] for m in (ms if how=='line_average' else [FIRST[n]])],0) for n,ms in L]); W,k=subsets(len(L))
        for s in SETS:
            d=Design([q for q in SETS if q!=s],z['sets'],z['places'],2000,20261223); a=curve_abs(d,X,W,k); a.pop('per_set'); sh=shared_share(d,X)['all_sets']
            out[f'{c}:{how}:without {s}']=dict(curve=a,share=sh['share'],share_ci=sh['ci'])
            print(c,how,'without',s,'gain',[f"{g['point']:.1f} [{g['ci'][0]:.1f},{g['ci'][1]:.1f}]" for g in a['gain_pct']],'flat from',a['flat_for_all_k_from'],'share %.2f'%sh['share'])
json.dump(out,open('part_leave_out.json','w'),indent=1)
