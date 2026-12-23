"""Markdown tables from final_*.json."""
import json, sys


def main(argc, *argv):
    J = {c: json.load(open(f'final_{c}.json')) for c in ('K_main', 'U_main', 'K_corr_maker', 'K_corr_own', 'U_corr', 'K_models', 'U_models')}
    f = lambda q, d: f"{q['value']:.{d}f} [{q['lo']:.{d}f}, {q['hi']:.{d}f}]"
    g = lambda q: f(q, 1)+(' flat' if q['flat'] else '')
    get = lambda c, how, q: J[c][how][q]['all_sets']
    A, B = '1_with_set_averages', '2_place_part_only'; o = []
    add = lambda head, rows: o.append('| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(map(str, r)) + ' |' for r in rows)+'\n')
    for c in ('K_main', 'U_main'):
        n = len(get(c, 'line_average', A)['curve']); o.append(f'{c}: curve')
        add(['Lines', 'Line average', 'One member', 'Line average, place part', 'One member, place part'], [[k+1]+[f(get(c, h, q)['curve'][k], 3) for q in (A, B) for h in ('line_average', 'one_member')] for k in range(n)])
        o.append(f'{c}: gain'); add(['Line', 'Line average', 'One member', 'Line average, place part', 'One member, place part'], [[k]+[g(get(c, h, q)['gain_pct'][str(k)]) for q in (A, B) for h in ('line_average', 'one_member')] for k in range(2, n+1)])
    o.append('corrected: gain'); C = ('K_corr_maker', 'K_corr_own', 'U_corr')
    add(['Line']+[x for c in C for x in (c, c+' place part')], [[k]+[g(get(c, 'line_average', q)['gain_pct'][str(k)]) if str(k) in get(c, 'line_average', q)['gain_pct'] else '-' for c in C for q in (A, B)] for k in range(2, 9)])
    o.append('corrected one member: gain'); add(['Line']+[x for c in C for x in (c, c+' place part')], [[k]+[g(get(c, 'one_member', q)['gain_pct'][str(k)]) if str(k) in get(c, 'one_member', q)['gain_pct'] else '-' for c in C for q in (A, B)] for k in range(2, 9)])
    o.append('corrected: curve'); add(['Lines']+list(C), [[k+1]+[f(get(c, 'line_average', A)['curve'][k], 3) if k < len(get(c, 'line_average', A)['curve']) else '-' for c in C] for k in range(8)])
    o.append('share per set'); V = ('K_main', 'U_main'); S = list(J['K_main']['line_average']['3_shared_share']['per_set'])
    add(['Set']+[f'{c} {h} {x}' for c in V for h, x in (('line_average', 'c/v'), ('line_average', 'c0/v'), ('one_member', 'c/v'))], [[s]+[f((J[c][h]['3_shared_share']['all_sets'] if s == 'All' else J[c][h]['3_shared_share']['per_set'][s])[x], 2) for c in V for h, x in (('line_average', 'share_c_over_v'), ('line_average', 'share_from_set_averages_c0_over_v'), ('one_member', 'share_c_over_v'))] for s in [*S, 'All']])
    o.append('share all sets, corrected and models'); add(['', 'c/v', 'c0/v', 'mean of seven'], [[c]+[f(J[c][h]['3_shared_share']['all_sets'][x], 2) for x in ('share_c_over_v', 'share_from_set_averages_c0_over_v', 'mean_of_the_per_set_shares')] for c, h in [(c, 'line_average') for c in (*V, *C)]+[('K_models', 'all_subsets'), ('U_models', 'all_subsets')]])
    for c in V:
        x = J[c]['line_average']['4_expected']; n = len(x['rms_measured']['curve']); o.append(f'{c}: expected (RMS)')
        add(['Lines', 'measured = with measured c', 'only set averages shared', 'gain measured', 'gain set averages only'], [[k+1, f(x['rms_measured']['curve'][k], 3), f(x['rms_if_unrelated_beyond_set_averages']['curve'][k], 3)]+([g(x[q]['gain_pct'][str(k+1)]) for q in ('rms_measured', 'rms_if_unrelated_beyond_set_averages')] if k else ['-', '-']) for k in range(n)]+[['endless', f(x['limit_many_answers_rms_measured_c'], 3), f(x['limit_many_answers_rms_unrelated'], 3), '-', '-']])
    o.append('models: gain'); add(['k', 'K frozen', 'K any order', 'K frozen place part', 'U frozen', 'U any order', 'U frozen place part'], [[k]+[g(get(c, h, q)['gain_pct'][str(k)]) for c in ('K_models', 'U_models') for h, q in (('frozen_order', A), ('all_subsets', A), ('frozen_order', B))] for k in range(2, 6)])
    o.append('models: curve'); add(['k', 'K frozen', 'K any order', 'U frozen', 'U any order'], [[k+1]+[f(get(c, h, A)['curve'][k], 3) for c in ('K_models', 'U_models') for h in ('frozen_order', 'all_subsets')] for k in range(5)])
    t = '\n'.join(o); open('tables.md', 'w').write(t); print(t)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
