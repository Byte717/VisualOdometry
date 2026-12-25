import json
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
M, V, D = (json.load(open(f'part_{p}.json')) for p in ('main', 'variants', 'models'))
f = lambda x, d=3: f"{x['value']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"
g = lambda x: f"{x['value']:.1f} [{x['lo']:.1f}, {x['hi']:.1f}]"+(' **flat**' if x['flat'] else '')
o = []; p = o.append
W, P = '1_with_set_averages', '2_place_part_only'
KN = {'K': 'K (true camera, 6 lines)', 'U': 'U (no camera, 3 lines)'}
p('Units: mean |ln(pred/truth)|, median-scale error per photo; raw, not aligned. 4,325 exposed photos, 7 sets with equal weight. [ ] = 95% from 2,000 draws of places.\n')
p('**Table 1. Curve over lines** (average over all subsets of k lines)\n')
for c in 'KU':
    A, B = M[c]['line_average'], M[c]['one_member_per_line']
    p(f'{KN[c]}\n'); p('| Lines | Line average | One member per line | Line average, place part only | One member, place part only |'); p('|---|---|---|---|---|')
    for k in range(A['n_answers']):
        p(f'| {k+1} | '+' | '.join(f(X[q]['all_sets']['curve'][k]) for q in (W, P) for X in (A, B))+' |')
    p('')
p('**Table 2. Gain of the k-th line over k - 1 lines, %** (flat = upper end below 3)\n')
for c in 'KU':
    A, B = M[c]['line_average'], M[c]['one_member_per_line']
    p(f'{KN[c]}\n'); p('| k | Line average | One member per line | Line average, place part only | One member, place part only |'); p('|---|---|---|---|---|')
    for k in range(2, A['n_answers']+1):
        p(f'| {k} | '+' | '.join(g(X[q]['all_sets']['gain_pct'][str(k)]) for q in (W, P) for X in (A, B))+' |')
    p('')
p('**Table 3. Shared share c/v** (two different lines)\n')
p('| Set | places | K, line average | K, one member | U, line average | U, one member | K line average: from set averages alone (c0/v) | U line average: c0/v |'); p('|---|---|---|---|---|---|---|---|')
R = [M[c][w]['3_shared_share'] for c in 'KU' for w in ('line_average', 'one_member_per_line')]
for s in SETS+['all sets']:
    r = [x['all_sets'] if s == 'all sets' else x['per_set'][s] for x in R]
    p(f"| {s} | {M['places_per_set'].get(s, sum(M['places_per_set'].values()))} | "+' | '.join(f(x['share_c_over_v'], 2) for x in r)+' | '+' | '.join(f(r[i]['share_from_set_averages_c0_over_v'], 2) for i in (0, 2))+' |')
p('')
p('**Table 4. Measured against expected curves** (line average, all sets; root mean square as in the formula, then scaled to mean |e| at one line)\n')
for c in 'KU':
    e, A = M[c]['line_average']['4_expected'], M[c]['line_average']
    p(f'{KN[c]}\n'); p('| Lines | RMS measured (= with measured c) | RMS if unrelated beyond set averages | mean abs e measured | same, if unrelated | same, with measured c |'); p('|---|---|---|---|---|---|')
    for k in range(A['n_answers']):
        p(f'| {k+1} | {f(e["rms_measured"]["curve"][k])} | {f(e["rms_if_unrelated_beyond_set_averages"]["curve"][k])} | {A[W]["all_sets"]["curve"][k]["value"]:.3f} | {f(e["mean_abs_if_unrelated_beyond_set_averages"]["curve"][k])} | {f(e["mean_abs_with_measured_c"]["curve"][k])} |')
    p(f"| no end | {f(e['limit_many_answers_rms_measured_c'])} | {f(e['limit_many_answers_rms_unrelated'])} | - | {f(e['limit_many_answers_mean_abs_unrelated'])} | {f(e['limit_many_answers_mean_abs_measured_c'])} |\n")
p('**Table 5. Curve over models, frozen order** (one path, not all subsets)\n')
for c in 'KU':
    A = D[c]['frozen_order']; X = D[c]['extra_all_subsets']
    p(f'{c}\n'); p('| k | Model added | mean abs e | Gain of the k-th model, % | Place part only | Gain, place part, % | Extra: all subsets, mean abs e | Extra: gain, % |'); p('|---|---|---|---|---|---|---|---|')
    for k in range(5):
        q = [A[W]['all_sets'], A[P]['all_sets'], X[W]['all_sets']]
        h = [g(y['gain_pct'][str(k+1)]) if k else '-' for y in q]
        p(f"| {k+1} | {D[c]['models_in_order'][k]} | {f(q[0]['curve'][k])} | {h[0]} | {f(q[1]['curve'][k])} | {h[1]} | {f(q[2]['curve'][k])} | {h[2]} |")
    x = X['3_shared_share']['all_sets']; p(f"\nShared share of the five models, all sets: {f(x['share_c_over_v'], 2)}\n")
p('**Table 6. Other ways to draw the lines** (line average, with set averages)\n')
p('| Version | Lines | mean abs e, 1 line | all lines | Shared share | Gains of line 2, 3, ... % |'); p('|---|---|---|---|---|---|')
for n, r in [('K main', M['K']), ('U main', M['U'])]+[(k, v) for k, v in V.items() if isinstance(v, dict) and 'lines' in v]:
    A = r['line_average']; q = A[W]['all_sets']
    p(f"| {n} | {A['n_answers']} | {f(q['curve'][0])} | {f(q['curve'][-1])} | {f(A['3_shared_share']['all_sets']['share_c_over_v'], 2)} | "+'; '.join(g(x) for x in q['gain_pct'].values())+' |')
p('\n**Table 7. Each line alone** (mean abs e; line average / one member)\n')
for c in 'KU':
    n = list(M[c]['lines']); a, b = M[c]['line_average']['each_answer_alone_mean_abs'], M[c]['one_member_per_line']['each_answer_alone_mean_abs']
    p('| '+c+' | '+' | '.join(n)+' |'); p('|---|'+'---|'*len(n))
    for s in SETS+['all sets']:
        u, w = (y['all_sets'] if s == 'all sets' else y['per_set'][s] for y in (a, b))
        p(f'| {s} | '+' | '.join(f"{x['value']:.3f} / {y['value']:.3f}" for x, y in zip(u, w))+' |')
    p('')
p('**Table 8. Gain of the k-th line inside each set, %** (line average, with set averages)\n')
for c in 'KU':
    A = M[c]['line_average'][W]['per_set']; K = M[c]['line_average']['n_answers']
    p('| '+c+' | '+' | '.join(f'k={k}' for k in range(2, K+1))+' |'); p('|---|'+'---|'*(K-1))
    for s in SETS:
        p(f'| {s} | '+' | '.join(g(A[s]['gain_pct'][str(k)]) for k in range(2, K+1))+' |')
    p('')
open('tables.md', 'w').write('\n'.join(o)); print('\n'.join(o))
