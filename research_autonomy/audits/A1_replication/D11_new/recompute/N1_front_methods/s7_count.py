"""S7 / X14: apply the words of S7 (and SPEC.md section 5) to the stored reader answers.

Inputs (raw): experiments/X14_old_truth/answers/{a,b}*.csv (one line per drawing and reader),
experiments/X14_old_truth/result/key.json (per drawing: set, role real/plant, fault, numbers r1/r2).
The program check of SPEC section 6 ("can take the word 'fits' away, never give it") is NOT applied
(its output is not raw data); so 'fits' here is an upper bound and the count of undecided sets a
lower bound. Direction convention of the key (90 / 270) is reported both ways.
"""
import csv
import glob
import json
import sys

X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
WORD = {'right': 0, 'up-right': 45, 'up': 90, 'up-left': 135, 'left': 180, 'down-left': 225,
        'down': 270, 'down-right': 315}
SETS = ['NYUv2', 'iBims-1', 'DIODE', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'HAMMER', 'ZEDD', 'FIORD']


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def same_side(s1, s2):
    if s1 == s2 and s1:
        return True
    if s1 in WORD and s2 in WORD:
        return angdiff(WORD[s1], WORD[s2]) <= 45
    return False


def load(prefix):
    out = {}
    for f in sorted(glob.glob(X14 + 'answers/%s*.csv' % prefix)):
        for r in csv.DictReader(open(f)):
            out[r['number'].strip()] = {k: (v or '').strip() for k, v in r.items()}
    return out


def main(argc, *argv):
    K = json.load(open(X14 + 'result/key.json'))
    A = load('a')
    Bb = load('b')
    res = {'n_answers_a': len(A), 'n_answers_b': len(Bb)}
    for conv_name, up_angle in [('90=up', 90), ('90=down', 270)]:
        def fault_word(f):
            ang = f['direction'] if up_angle == 90 else (360 - f['direction']) % 360
            for w, a in WORD.items():
                if a == ang:
                    return w
            return None

        def found(ans, f):
            return ans['verdict'] == 'wrong' and same_side(ans['side'], fault_word(f))

        rows = [(k, A[k['r1']], Bb[k['r2']]) for k in K]
        made = [(k, a, b) for k, a, b in rows if k['set'] == 'made-up' and k['role'] == 'real']
        made_wrong = (sum(a['verdict'] == 'wrong' for _, a, b in made), sum(b['verdict'] == 'wrong' for _, a, b in made))
        out = {'made_up_exact_called_wrong': made_wrong, 'sets': {}}
        n_undecided = 0
        for s in SETS:
            real = [(a, b) for k, a, b in rows if k['set'] == s and k['role'] == 'real']
            plant = [(k['fault'], a, b) for k, a, b in rows if k['set'] == s and k['role'] == 'plant']
            fa = sum(found(a, f) for f, a, b in plant)
            fb = sum(found(b, f) for f, a, b in plant)
            proof = made_wrong[0] <= 2 and made_wrong[1] <= 2 and fa >= 2 and fb >= 2
            both_wrong_same = sum(1 for a, b in real if a['verdict'] == 'wrong' and b['verdict'] == 'wrong'
                                  and same_side(a['side'], b['side']))
            both_wrong = sum(1 for a, b in real if a['verdict'] == 'wrong' and b['verdict'] == 'wrong')
            ok = sum(1 for a, b in real if (a['verdict'], b['verdict']) in
                     [('right', 'right'), ('right', 'cannot say'), ('cannot say', 'right')])
            size1 = sum(found(a, f) + found(b, f) for f, a, b in plant if f['times'] == 1)
            total_found = fa + fb
            if proof and both_wrong_same >= 2:
                word = 'does not fit'
            elif proof and both_wrong == 0 and ok >= 0.6 * len(real) and total_found >= 5 and size1 >= 3:
                word = 'fits (before the program check of SPEC 6)'
            else:
                word = 'cannot be judged'
            if word == 'cannot be judged':
                n_undecided += 1
            out['sets'][s] = {'n_real': len(real), 'found_a': fa, 'found_b': fb, 'size1_found': size1,
                              'both_wrong': both_wrong, 'ok': ok, 'word': word}
        out['n_cannot_be_judged'] = n_undecided
        res[conv_name] = out
    print(json.dumps(res, indent=1))
    json.dump(res, open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods/s7_count.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
