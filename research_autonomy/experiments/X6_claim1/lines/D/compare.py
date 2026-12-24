"""usage: python compare.py <A-like json> <out.json>. Number by number: agent A's layout against agent B's JSON."""
import collections, json, sys
import numpy as np
B = '/private/tmp/claude-501/s/926784174036/scratchpad/lines_B/lines_B.json'
PAIRS = [(('lines_K_and_U', 'K', 'line_average'), 'K_main:line_average'), (('lines_K_and_U', 'K', 'one_member_per_line'), 'K_main:one_member'),
         (('lines_K_and_U', 'U', 'line_average'), 'U_main:line_average'), (('lines_K_and_U', 'U', 'one_member_per_line'), 'U_main:one_member')]
for a, b in (('K_foundationgeo_own_line', 'K_srcA'), ('K_both_changes', 'K_srcB'), ('K_only_folders_named_withK', 'K_names'), ('U_foundationgeo_own_line', 'U_srcA'), ('U_all_folders_without_withK_NOT_camera_free', 'U_names')):
    PAIRS += [(('variants', a, 'line_average'), b+':line_average'), (('variants', a, 'one_member_per_line'), b+':one_member')]
PAIRS += [(('models_K_and_U', c, x), f'{c}:models/{y}') for c in 'KU' for x, y in (('frozen_order', 'frozen_order'), ('extra_all_subsets', 'all_subsets'))]


def fields(a, b):
    """yields (family, label, A value, B value); intervals as separate families, flags as booleans"""
    def tri(f, l, x, p, c):
        yield f+' | value', l, x['value'], p
        if c is not None:
            yield f+' | interval end', l+' lo', x['lo'], c[0]; yield f+' | interval end', l+' hi', x['hi'], c[1]

    def curve(f, l, xs, ps, cs):
        assert len(xs) == len(ps)
        for k, x in enumerate(xs):
            yield from tri(f, f'{l} k={k+1}', x, ps[k], cs[k])

    def gains(f, l, xs, gs):
        for g in gs:
            x = xs[str(g['k'])]
            yield from tri(f+' gain %', f"{l} k={g['k']}", x, g['point'], g['ci'])
            yield f+' flat flag', f"{l} k={g['k']} (upper ends {x['hi']:.3f} and {g['ci'][1]:.3f})", x['flat'], g['flat']
    for f, x, y in (('1 curve', a['1_with_set_averages'], b['q1_mean_abs']), ('2 place part', a['2_place_part_only'], b['q2_common_set_average'])):
        yield from curve(f, 'all sets', x['all_sets']['curve'], y['point'], y['ci'])
        yield from gains('5 '+f, 'all sets', x['all_sets']['gain_pct'], y['gain_pct'])
        yield from tri(f+' total gain', 'all sets', x['all_sets']['total_gain_pct_last_vs_first'], y['total_gain_1_to_K_pct']['point'], y['total_gain_1_to_K_pct']['ci'])
        for s, z in y['per_set'].items():
            yield from curve(f+' per set', s, x['per_set'][s]['curve'], z['point'], z['ci'])
    x, y = a['2_place_part_only']['all_sets_with_set_averages_held_fixed_in_draws'], b['extra_q2_set_averages_not_refit']
    yield from curve('2 place part, averages held', 'all sets', x['curve'], y['point'], y['ci'])
    yield from gains('2 place part, averages held', 'all sets', x['gain_pct'], y['gain_pct'])
    x, y = a['4_expected'], b['measured_rms']
    yield from curve('4 measured RMS', 'all sets', x['rms_measured']['curve'], y['rms'], y['rms_ci'])
    if 'q3_q4_shared' not in b:
        return
    q = b['q3_q4_shared']; t = a['3_shared_share']
    for l, x, y in [('all sets', t['all_sets'], q['all_sets'])]+[(s, t['per_set'][s], q['per_set'][s]) for s in q['per_set']]:
        f = '3 '+('all sets' if l == 'all sets' else 'per set')
        yield from tri(f+' c/v', l, x['share_c_over_v'], y['share'], y['ci'])
        yield from tri(f+' c0/v', l, x['share_from_set_averages_c0_over_v'], y['share_from_set_averages'], y.get('share_from_set_averages_ci'))
        for n in ('c', 'v', 'c0', 'v0'):
            yield f+' c, v, c0, v0 | value', l+' '+n, x[n]['value'], y[n]
        if x['extra_share_inside_sets'] is not None:
            yield from tri(f+' share inside sets (extra)', l, x['extra_share_inside_sets'], y['share_within_set'], y['share_within_set_ci'])
    yield from tri('3 mean of the seven shares (extra)', 'all sets', t['all_sets']['mean_of_the_per_set_shares'], q['all_sets']['mean_of_set_ratios'], q['all_sets']['mean_of_set_ratios_ci'])
    for s, v in q['set_average_per_line'].items():
        for j, p in enumerate(v):
            yield 'set average of each answer | value', f'{s} {j}', a['each_answer_set_average'][s][j]['value'], p
    for n, m, z, w in (('rms_if_unrelated_beyond_set_averages', 'set_averages_only', 'limit_many_answers_rms_unrelated', 'mean_abs_if_unrelated_beyond_set_averages'), ('rms_with_measured_c', 'measured_c', 'limit_many_answers_rms_measured_c', 'mean_abs_with_measured_c')):
        x, y = a['4_expected'], q['expected_curves'][m]
        yield from curve('4 expected '+m, 'all sets', x[n]['curve'], y['rms'], y['rms_ci'])
        for k in range(len(y['gain_pct'])):
            yield from tri('4 expected '+m+' gain %', f'k={k+2}', x[n]['gain_pct'][str(k+2)], y['gain_pct'][k], y['gain_ci'][k])
        yield '4 expected limit | value', m, x[z]['value'], y['limit_many_lines']
        if 'scaled_to_mean_abs_at_k1' in y:
            for k, p in enumerate(y['scaled_to_mean_abs_at_k1']):
                yield '4 expected scaled | value', f'{m} k={k+1}', x[w]['curve'][k]['value'], p


def main(argc, *argv):
    A, C = json.load(open(argv[1])), json.load(open(B))['conditions']
    n, worst, where, flags, big, missing = collections.Counter(), collections.defaultdict(float), {}, [], [], []
    for path, name in PAIRS:
        a = A
        for p in path:
            a = a[p]
        b = C
        for p in name.split('/'):
            b = b[p]
        for f, l, x, y in fields(a, b):
            n[f] += 1
            if isinstance(x, bool):
                if x != y:
                    flags.append([name, f, l, 'A flat' if x else 'A not flat', 'B flat' if y else 'B not flat'])
                continue
            if y is None or x is None:
                missing.append([name, f, l]); continue
            d = abs(x-y)
            if d >= worst[f]:
                worst[f], where[f] = d, f'{name}, {l}: {x:.5g} / {y:.5g}'
            if d > 1e-9:
                big.append([name, f, l, x, y])
    print('numbers compared', sum(n.values()), '; above 1e-9:', len(big), '; of these point values:', sum('| value' in q[1] for q in big), '; missing', len(missing))
    for f in sorted(n):
        print('%-52s n %5d  largest gap %.2e  at %s' % (f, n[f], worst[f], where.get(f, '-')))
    print('flags that differ:', len(flags)); [print('  ', q) for q in flags]
    json.dump({'compared': sum(n.values()), 'largest_gap': dict(worst), 'where': where, 'flags': flags, 'above_1e-9': big}, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
