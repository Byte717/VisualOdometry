import json,sys
d=json.load(open('lines_B.json')); C=d['conditions']; f=lambda x,c: f'{x:.4f} [{c[0]:.4f}, {c[1]:.4f}]'
g=lambda x,c: f'{x:.1f} [{c[0]:.1f}, {c[1]:.1f}]'
SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
o=[]
def curve(title,js):
    o.append(f'\n**{title}**\n\n| k | '+' | '.join(n for n,_,_ in js)+' |\n|---|'+'---|'*len(js))
    L=max(len(q['point']) for _,q,_ in js)
    for i in range(L): o.append(f'| {i+1} | '+' | '.join(f(q['point'][i],q['ci'][i]) if i<len(q['point']) else '-' for _,q,_ in js)+' |')
def gains(title,js):
    o.append(f'\n**{title}**\n\n| k-th | '+' | '.join(n for n,_,_ in js)+' |\n|---|'+'---|'*len(js))
    L=max(len(q['gain_pct']) for _,q,_ in js)
    for i in range(L): o.append(f'| {i+2} | '+' | '.join((g(q['gain_pct'][i]['point'],q['gain_pct'][i]['ci'])+(' flat' if q['gain_pct'][i]['flat'] else '')) if i<len(q['gain_pct']) else '-' for _,q,_ in js)+' |')
    o.append('| flat for all k from | '+' | '.join(str(q['flat_for_all_k_from']) for _,q,_ in js)+' |')
q=lambda c,a,n: C[f'{c}:{a}'][n]
for c in ('K','U'):
    js=[('Line average, with set averages',q(c+'_main','line_average','q1_mean_abs'),0),('One member, with set averages',q(c+'_main','one_member','q1_mean_abs'),0),('Line average, place part',q(c+'_main','line_average','q2_common_set_average'),0),('One member, place part',q(c+'_main','one_member','q2_common_set_average'),0)]
    curve(f'Curve over lines, {c}: mean abs error of the average',js); gains(f'Gain of the k-th line in %, {c}',js)
for c in ('K','U'):
    o.append(f'\n**Shared share c/v, {c}**\n\n| Set | Line average: c/v | from set averages alone c0/v | within set | One member: c/v | c0/v | within set |\n|---|---|---|---|---|---|---|')
    a,b=[q(c+'_main',x,'q3_q4_shared') for x in ('line_average','one_member')]
    for s in SETS:
        o.append(f'| {s} | '+' | '.join(f"{x['share']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] | {x['share_from_set_averages']:.2f} | {x['share_within_set']:.2f}" for x in (a['per_set'][s],b['per_set'][s]))+' |')
    o.append('| All sets | '+' | '.join(f"{x['share']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] | {x['share_from_set_averages']:.2f} | {x['share_within_set']:.2f}" for x in (a['all_sets'],b['all_sets']))+' |')
for c in ('K','U'):
    o.append(f'\n**Expected against measured, RMS units, {c}**\n\n| k | Line average: measured (= curve with measured c) | expected, set averages only | One member: measured | expected, set averages only |\n|---|---|---|---|---|')
    A=[C[f'{c}_main:{x}'] for x in ('line_average','one_member')]
    for i in range(len(A[0]['measured_rms']['rms'])):
        o.append(f'| {i+1} | '+' | '.join(f"{f(x['measured_rms']['rms'][i],x['measured_rms']['rms_ci'][i])} | {f(x['q3_q4_shared']['expected_curves']['set_averages_only']['rms'][i],x['q3_q4_shared']['expected_curves']['set_averages_only']['rms_ci'][i])}" for x in A)+' |')
    o.append('| limit | '+' | '.join(f"{x['q3_q4_shared']['expected_curves']['measured_c']['limit_many_lines']:.4f} | {x['q3_q4_shared']['expected_curves']['set_averages_only']['limit_many_lines']:.4f}" for x in A)+' |')
m=[(c+', '+n,C[c+':models'][k][r],0) for c in 'KU' for n,k,r in (('frozen order','frozen_order','q1_mean_abs'),('all subsets','all_subsets','q1_mean_abs'),('frozen order, place part','frozen_order','q2_common_set_average'))]
curve('Curve over models',m); gains('Gain of the k-th model in %',m)
v=[(n,q(n,a,'q1_mean_abs'),0) for n,a in (('K_names','line_average'),('K_srcA','line_average'),('K_srcB','line_average'),('K_srcA','one_member'))]
v=[('K no depthmap',v[0][1],0),('K FG own line',v[1][1],0),('K FG own, depthmap with MoGe',v[2][1],0),('K FG own line, one member',v[3][1],0)]
curve('Other line tables, K (with set averages)',v); gains('Gain, other line tables, K',v)
v=[('U by folder name (4 lines)',q('U_names','line_average','q1_mean_abs'),0),('U by folder name, one member',q('U_names','one_member','q1_mean_abs'),0),('U FG own line',q('U_srcA','line_average','q1_mean_abs'),0),('U FG own line, one member',q('U_srcA','one_member','q1_mean_abs'),0)]
curve('Other line tables, U (with set averages)',v); gains('Gain, other line tables, U',v)
open('tables.md','w').write('\n'.join(o)); print('\n'.join(o))
