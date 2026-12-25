"""S7 outcome per set from raw answers + key, by the rule of paper S7 'What the words mean' (line 548);
program rule ('can take fits away, never give it') from SPEC.md section 6: a common up-down move of
half of size 1 or more turns 'fits' into 'cannot be judged'. Common move here = median over the set's
unplanted S7 photos of the per-photo vertical move of result/shift.json 'photos' (my reading; the
stored per-set 'common' field is not used). Also: robustness of the outcomes to the two slip answers.
"""
import copy
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_counts as C  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))


def common_moves():
    r = json.load(open(os.path.join(C.ROOT, 'result', 'shift.json')))
    out = {}
    for s in C.SETS:
        ys = [p['all']['move'][1] for p in r['photos']
              if p['set'] == s and p['role'] == 'real' and p['all']['move'] is not None]
        xs = [p['all']['move'][0] for p in r['photos']
              if p['set'] == s and p['role'] == 'real' and p['all']['move'] is not None]
        out[s] = {'n_with_move': len(ys), 'median_dy': st.median(ys) if ys else None,
                  'median_dx': st.median(xs) if xs else None,
                  'mean_dy': (sum(ys) / len(ys)) if ys else None}
    return out


def same_side(a, b):
    if a in C.SIDE and b in C.SIDE:
        return C.angdiff(C.SIDE[a], C.SIDE[b]) <= 45
    return a == b and a != ''


def outcome(key, A, B, s, common):
    d = [(k, A[k['r1']], B[k['r2']]) for k in key if k['set'] == s]
    real = [x for x in d if x[0]['role'] == 'real']
    plant = [x for x in d if x[0]['role'] == 'plant']
    mu_exact = [(k, A[k['r1']], B[k['r2']]) for k in key if k['set'] == 'made-up' and k['role'] == 'real']
    fa = sum(C.found(a, k['fault']) for k, a, b in plant)
    fb = sum(C.found(b, k['fault']) for k, a, b in plant)
    fa_mu = sum(a['verdict'] == 'wrong' for k, a, b in mu_exact)
    fb_mu = sum(b['verdict'] == 'wrong' for k, a, b in mu_exact)
    proof = fa >= 2 and fb >= 2 and fa_mu <= 2 and fb_mu <= 2
    size1 = sum(C.found(a, k['fault']) + C.found(b, k['fault']) for k, a, b in plant if k['fault']['times'] == 1)
    total = fa + fb
    wrong_both = [(k, a, b) for k, a, b in real if a['verdict'] == 'wrong' and b['verdict'] == 'wrong']
    ok60 = sum(1 for k, a, b in real if (a['verdict'] == 'right' and b['verdict'] in ('right', 'cannot say'))
               or (b['verdict'] == 'right' and a['verdict'] in ('right', 'cannot say')))
    fits = (proof and size1 >= 3 and total >= 5 and len(wrong_both) == 0 and ok60 >= 0.6 * len(real))
    if fits and s != 'RELLIS-3D' and common.get(s) is not None and abs(common[s]) >= C.SIZE1[s] / 2:
        fits = False
    same_side_wb = [x for x in wrong_both if same_side(x[1]['side'], x[2]['side'])]
    notfit = proof and len(same_side_wb) >= 2
    if fits:
        return 'fits'
    if notfit:
        return 'does not fit'
    return 'cannot be judged'


def main():
    key = json.load(open(os.path.join(C.ROOT, 'result', 'key.json')))
    A, agA = C.load_answers('a')
    B, agB = C.load_answers('b')
    cm = common_moves()
    common = {s: cm[s]['median_dy'] for s in C.SETS}
    base = {s: outcome(key, A, B, s, common) for s in C.SETS}
    res = {'common_moves': cm, 'outcomes': base,
           'n_cannot_be_judged': sum(v == 'cannot be judged' for v in base.values())}

    # slips: the memory slip is on the RELLIS-3D photo with the ~19 px downward misfit (paper S7, line 566);
    # which of its two answers is not stored. The second slip is not identifiable in the stored answers:
    # try every other single answer (or none) as the second slip.
    slip_photo = [k for k in key if k['set'] == 'RELLIS-3D' and k['role'] == 'real'
                  and A[k['r1']]['verdict'] == 'wrong' and B[k['r2']]['verdict'] == 'wrong'
                  and A[k['r1']]['side'] == 'down' and B[k['r2']]['side'] == 'down']
    assert len(slip_photo) == 1
    sp = slip_photo[0]
    all_answers = [('a', n) for n in A] + [('b', n) for n in B]
    unchanged_counts = []
    rellis_wb = []
    for first in (('a', sp['r1']), ('b', sp['r2'])):
        for second in [None] + all_answers:
            A2, B2 = copy.deepcopy(A), copy.deepcopy(B)
            for sl in (first, second):
                if sl is None:
                    continue
                tgt = A2 if sl[0] == 'a' else B2
                tgt[sl[1]] = dict(tgt[sl[1]], verdict='cannot say', side='', size='')
            oc = {s: outcome(key, A2, B2, s, common) for s in C.SETS}
            unchanged_counts.append(sum(oc[s] == base[s] for s in C.SETS))
            rellis_wb.append(sum(1 for k in key if k['set'] == 'RELLIS-3D' and k['role'] == 'real'
                                 and A2[k['r1']]['verdict'] == 'wrong' and B2[k['r2']]['verdict'] == 'wrong'))
    res['slips'] = {'slip_photo': sp['id'], 'slip_answers': {'a': [sp['r1'], agA[sp['r1']]], 'b': [sp['r2'], agB[sp['r2']]]},
                    'n_combinations': len(unchanged_counts),
                    'sets_unchanged_min': min(unchanged_counts), 'sets_unchanged_max': max(unchanged_counts),
                    'rellis_wrong_both_with_first_slip_only': None,
                    'rellis_wrong_both_values_over_combinations': sorted(set(rellis_wb))}
    # with the first slip alone (second slip on a drawing that does not touch RELLIS wrong-by-both)
    A2 = copy.deepcopy(A)
    A2[sp['r1']] = dict(A2[sp['r1']], verdict='cannot say', side='', size='')
    res['slips']['rellis_wrong_both_with_first_slip_only'] = sum(
        1 for k in key if k['set'] == 'RELLIS-3D' and k['role'] == 'real'
        and A2[k['r1']]['verdict'] == 'wrong' and B[k['r2']]['verdict'] == 'wrong')

    # largest common up-down move on the sets the program can read other than NYUv2 (RELLIS-3D excluded, SPEC 6)
    others = [s for s in C.SETS if s not in ('NYUv2', 'RELLIS-3D')]
    res['largest_common_abs_dy_other_sets'] = max(abs(common[s]) for s in others)
    res['largest_common_abs_dy_other_sets_by_set'] = {s: common[s] for s in others}
    res['nyu_common_dy'] = common['NYUv2']
    json.dump(res, open(os.path.join(OUT, 's7_outcome.json'), 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    r = main()
    print(json.dumps(r, indent=1, default=str))
