"""G05: counts of the S7 check (X14) from the raw reader answers and the key,
with the outcome rule as written in paper S7 (and SPEC section 5 for details the
paper leaves out). Writes readers_out.json."""
import csv
import json

X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G05_sec53_text/readers_out.json'

SETS = ['NYUv2', 'iBims-1', 'DIODE', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'HAMMER', 'ZEDD', 'FIORD']
# size 1 in pixels, as printed in Table S4 (method parameter)
SIZE1 = {'NYUv2': 9.6, 'iBims-1': 9.6, 'DIODE': 15.4, 'KITTI': 5.9, 'DDAD': 5.5, 'RELLIS-3D': 8.5,
         'ETH3D': 15.4, 'HAMMER': 15.3, 'ZEDD': 15.4, 'FIORD': 15.4}
ANG = {'right': 0, 'up-right': 45, 'up': 90, 'up-left': 135, 'left': 180, 'down-left': 225,
       'down': 270, 'down-right': 315}


def read_answers(prefix):
    ans = {}
    for i in range(1, 6):
        with open(X14 + 'answers/%s%d.csv' % (prefix, i), newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                num = row['number'].strip().zfill(3)
                ans[num] = {'verdict': row['verdict'].strip().lower(), 'side': (row['side'] or '').strip().lower(),
                            'size': row['size']}
    assert len(ans) == 130, len(ans)
    return ans


def angdiff(x, y):
    d = abs(x - y) % 360
    return min(d, 360 - d)


def found(answer, direction, conv):
    if answer['verdict'] != 'wrong':
        return False
    s = answer['side']
    if s not in ANG:
        return False
    d = direction if conv == 'math' else (360 - direction) % 360
    return angdiff(ANG[s], d) <= 45


def same_side(s1, s2):
    if s1 == s2 and s1 != '' and s1 != 'mixed':
        return True
    if s1 in ANG and s2 in ANG:
        return angdiff(ANG[s1], ANG[s2]) <= 45
    return False


def main(argc, *argv):
    key = json.load(open(X14 + 'result/key.json'))
    A = read_answers('a')
    Bn = read_answers('b')
    shift = json.load(open(X14 + 'result/shift.json'))['common']
    # convention of 'direction': choose the one under which more planted faults are found (all sets pooled)
    conv_counts = {}
    for conv in ('math', 'image'):
        n = 0
        for k in key:
            if k['role'] == 'plant' and k['fault'] is not None:
                n += found(A[k['r1']], k['fault']['direction'], conv) + found(Bn[k['r2']], k['fault']['direction'], conv)
        conv_counts[conv] = n
    conv = max(conv_counts, key=conv_counts.get)
    # made-up pictures: exact ones called wrong per reader; planted ones found
    mu = [k for k in key if k['set'] == 'made-up']
    exact_wrong = {'A': sum(A[k['r1']]['verdict'] == 'wrong' for k in mu if k['role'] == 'real'),
                   'B': sum(Bn[k['r2']]['verdict'] == 'wrong' for k in mu if k['role'] == 'real')}
    mu_right = {'A': sum((A[k['r1']]['verdict'] == 'right') if k['role'] == 'real'
                         else found(A[k['r1']], k['fault']['direction'], conv) for k in mu),
                'B': sum((Bn[k['r2']]['verdict'] == 'right') if k['role'] == 'real'
                         else found(Bn[k['r2']], k['fault']['direction'], conv) for k in mu)}
    out = {'direction_convention': conv, 'convention_match_counts': conv_counts,
           'madeup_exact_called_wrong': exact_wrong, 'madeup_judged_rightly_of_10': mu_right,
           'n_madeup': len(mu), 'sets': {}}
    agree = 0
    for k in key:
        if A[k['r1']]['verdict'] == Bn[k['r2']]['verdict']:
            agree += 1
    out['same_verdict_of_130'] = agree
    for s in SETS:
        real = [k for k in key if k['set'] == s and k['role'] == 'real']
        plant = [k for k in key if k['set'] == s and k['role'] == 'plant']
        cat = {'right_both': 0, 'cannot_both': 0, 'wrong_both': 0, 'wrong_one_cannot_other': 0,
               'right_one_cannot_other': 0, 'right_one_wrong_other': 0}
        wrong_both_sides = []
        for k in real:
            va, vb = A[k['r1']]['verdict'], Bn[k['r2']]['verdict']
            pair = sorted([va, vb])
            if pair == ['right', 'right']:
                cat['right_both'] += 1
            elif pair == ['cannot say', 'cannot say']:
                cat['cannot_both'] += 1
            elif pair == ['wrong', 'wrong']:
                cat['wrong_both'] += 1
                wrong_both_sides.append((A[k['r1']]['side'], Bn[k['r2']]['side']))
            elif pair == ['cannot say', 'wrong']:
                cat['wrong_one_cannot_other'] += 1
            elif pair == ['cannot say', 'right']:
                cat['right_one_cannot_other'] += 1
            elif pair == ['right', 'wrong']:
                cat['right_one_wrong_other'] += 1
        fnd = {'A': {1: 0, 2: 0}, 'B': {1: 0, 2: 0}}
        for k in plant:
            t = k['fault']['times']
            fnd['A'][t] += found(A[k['r1']], k['fault']['direction'], conv)
            fnd['B'][t] += found(Bn[k['r2']], k['fault']['direction'], conv)
        n_size = {t: sum(1 for k in plant if k['fault']['times'] == t) for t in (1, 2)}
        found_A = fnd['A'][1] + fnd['A'][2]
        found_B = fnd['B'][1] + fnd['B'][2]
        proof = (exact_wrong['A'] <= 2 and exact_wrong['B'] <= 2 and found_A >= 2 and found_B >= 2)
        ok_share = (cat['right_both'] + cat['right_one_cannot_other']) / len(real)
        size1_found = fnd['A'][1] + fnd['B'][1]
        all_found = found_A + found_B
        common = shift.get(s)
        shift_objects = (common is not None and abs(common) >= SIZE1[s] / 2)
        fits = (proof and cat['wrong_both'] == 0 and ok_share >= 0.6 and all_found >= 5
                and size1_found >= 3 and not shift_objects)
        same_side_wrong_both = sum(same_side(x, y) for x, y in wrong_both_sides)
        dnf = proof and same_side_wrong_both >= 2
        outcome = 'fits' if fits else ('does not fit' if dnf else 'cannot be judged')
        out['sets'][s] = dict(photos=len(real), categories=cat, wrong_both_sides=wrong_both_sides,
                              planted_by_size=n_size, found_A=fnd['A'], found_B=fnd['B'],
                              missed_size1_A=n_size[1] - fnd['A'][1], missed_size1_B=n_size[1] - fnd['B'][1],
                              found_total_A=found_A, found_total_B=found_B, proof=proof,
                              ok_share=ok_share, size1_found_of_4=size1_found, all_found_of_8=all_found,
                              common_shift_px=common, shift_objects=shift_objects,
                              same_side_wrong_both=same_side_wrong_both, outcome=outcome)
    out['n_cannot_be_judged'] = sum(v['outcome'] == 'cannot be judged' for v in out['sets'].values())
    out['n_fits'] = sum(v['outcome'] == 'fits' for v in out['sets'].values())
    out['n_does_not_fit'] = sum(v['outcome'] == 'does not fit' for v in out['sets'].values())
    json.dump(out, open(OUT, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
