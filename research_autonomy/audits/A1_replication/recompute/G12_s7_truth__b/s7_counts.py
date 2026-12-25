"""Blind recount of S7 (X14) from raw answers and the raw key.

Inputs (raw, per drawing / per answer):
  experiments/X14_old_truth/answers/{a,b}{1..5}.csv   readers' answers
  experiments/X14_old_truth/result/key.json           planted faults, drawing numbers r1 (reader a), r2 (reader b)
  experiments/X14_old_truth/result/shift.json         per-photo moves of the edge program ('photos' only)
  experiments/X14_old_truth/pilot.json                trial readings before the rules
Method constants: photo widths and planted size-1 px (paper Table S4 caption / column 'Size 1, pixels').
"""
import csv
import json
import os
import statistics as st
from collections import Counter, defaultdict

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
OUT = os.path.dirname(os.path.abspath(__file__))

# Paper Table S4, column 'Size 1, pixels' (uniform 'turn' faults), and photo widths
SIZE1 = {'NYUv2': 9.6, 'iBims-1': 9.6, 'DIODE': 15.4, 'KITTI': 5.9, 'DDAD': 5.5,
         'RELLIS-3D': 8.5, 'ETH3D': 15.4, 'HAMMER': 15.3, 'ZEDD': 15.4, 'FIORD': 15.4}
# widths of the photos as used (paper: 640 NYUv2/iBims-1, 750 KITTI, 1,022 to 1,024 others);
# exact per set from units.json field 'width' (a method constant)
WIDTH = {'NYUv2': 640, 'iBims-1': 640, 'KITTI': 750, 'DDAD': 1022, 'RELLIS-3D': 1024,
         'ETH3D': 1024, 'HAMMER': 1022, 'ZEDD': 1024, 'FIORD': 1024, 'DIODE': 1024}
SETS = ['NYUv2', 'iBims-1', 'DIODE', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'HAMMER', 'ZEDD', 'FIORD']

# side words -> angle in image coordinates (x right, y down), so 90 = down, 270 = up
SIDE = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135, 'left': 180,
        'up-left': 225, 'up': 270, 'up-right': 315}


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def load_answers(reader):
    out = {}
    agent_of = {}
    for i in range(1, 6):
        fn = os.path.join(ROOT, 'answers', f'{reader}{i}.csv')
        with open(fn, newline='') as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            n = r['number'].strip()
            assert n not in out
            out[n] = {k: (v.strip() if v is not None else '') for k, v in r.items()}
            agent_of[n] = f'{reader}{i}'
    return out, agent_of


def found(ans, fault):
    """Found = called wrong and named side within 45 degrees of the planted direction."""
    if ans['verdict'] != 'wrong':
        return False
    s = ans['side']
    if s not in SIDE:
        return False
    return angdiff(SIDE[s], fault['direction']) <= 45


def main():
    key = json.load(open(os.path.join(ROOT, 'result', 'key.json')))
    A, agA = load_answers('a')
    B, agB = load_answers('b')
    res = {}
    res['n_answers'] = {'a': len(A), 'b': len(B)}
    res['answers_per_agent'] = dict(Counter(list(agA.values()) + list(agB.values())))
    res['n_key'] = len(key)
    res['roles'] = {f'{s}|{r}': c for (s, r), c in Counter((k['set'], k['role']) for k in key).items()}

    # convention check: planted faults, reader side vs direction under both conventions
    conv = {'y_down(90=down)': 0, 'y_up(90=up)': 0}
    for k in key:
        if k['role'] != 'plant':
            continue
        for ans in (A[k['r1']], B[k['r2']]):
            if ans['verdict'] == 'wrong' and ans['side'] in SIDE:
                if angdiff(SIDE[ans['side']], k['fault']['direction']) <= 45:
                    conv['y_down(90=down)'] += 1
                if angdiff(SIDE[ans['side']], (360 - k['fault']['direction']) % 360) <= 45:
                    conv['y_up(90=up)'] += 1
    res['convention_check'] = conv

    per_set = {}
    drawings = []
    for k in key:
        a, b = A[k['r1']], B[k['r2']]
        drawings.append((k, a, b))
    for s in SETS + ['made-up']:
        d = [x for x in drawings if x[0]['set'] == s]
        real = [x for x in d if x[0]['role'] == 'real']
        plant = [x for x in d if x[0]['role'] == 'plant']
        combos = Counter()
        for k, a, b in real:
            combos[tuple(sorted([a['verdict'], b['verdict']]))] += 1
        rb = combos[('right', 'right')]
        cb = combos[('cannot say', 'cannot say')]
        wb = combos[('wrong', 'wrong')]
        wc = combos[('cannot say', 'wrong')]
        found_size = {1: 0, 2: 0}
        found_reader = {'a': 0, 'b': 0}
        for k, a, b in plant:
            fa, fb = found(a, k['fault']), found(b, k['fault'])
            found_size[k['fault']['times']] += fa + fb
            found_reader['a'] += fa
            found_reader['b'] += fb
        places_real = sorted(set(x[0]['place'] for x in real))
        places_plant = sorted(set(x[0]['place'] for x in plant))
        per_set[s] = {
            'photos_real': len(real), 'photos_plant': len(plant),
            'right_both': rb, 'cannot_both': cb, 'wrong_both': wb, 'wrong_one_cannot_other': wc,
            'other_combos': {'|'.join(c): n for c, n in combos.items()
                             if c not in [('right', 'right'), ('cannot say', 'cannot say'), ('wrong', 'wrong'), ('cannot say', 'wrong')]},
            'found_size1': found_size[1], 'found_double': found_size[2],
            'found_by_reader': found_reader,
            'n_places_real': len(places_real),
            'plant_places_in_real': sorted(set(places_plant) & set(places_real)),
            'plant_kinds': Counter((x[0]['fault']['kind'], x[0]['fault']['times']) for x in plant),
        }
        per_set[s]['plant_kinds'] = {f'{a}|{t}': n for (a, t), n in per_set[s]['plant_kinds'].items()}
    res['per_set'] = per_set

    # made-up pictures judged rightly by each reader
    mu = [x for x in drawings if x[0]['set'] == 'made-up']
    right_mu = {'a': 0, 'b': 0}
    for k, a, b in mu:
        for nm, ans in (('a', a), ('b', b)):
            if k['role'] == 'real':
                ok = ans['verdict'] == 'right'
            else:
                ok = found(ans, k['fault'])
            right_mu[nm] += ok
    res['madeup'] = {'n': len(mu), 'with_fault': sum(1 for x in mu if x[0]['role'] == 'plant'),
                     'exact': sum(1 for x in mu if x[0]['role'] == 'real'), 'judged_rightly': right_mu,
                     'exact_called_wrong': {nm: sum(1 for k, a, b in mu if k['role'] == 'real' and (a if nm == 'a' else b)['verdict'] == 'wrong') for nm in 'ab'}}

    # agreement over 130 drawings
    same_cat = sum(1 for k, a, b in drawings if a['verdict'] == b['verdict'])

    def same_full(a, b):
        if a['verdict'] != b['verdict']:
            return False
        if a['verdict'] != 'wrong':
            return True
        if a['side'] in SIDE and b['side'] in SIDE:
            return angdiff(SIDE[a['side']], SIDE[b['side']]) <= 45
        return a['side'] == b['side']
    same_side = sum(1 for k, a, b in drawings if same_full(a, b))
    disagree = [(k['set'], k['id'], k['role'], a['verdict'], a['side'], b['verdict'], b['side']) for k, a, b in drawings if a['verdict'] != b['verdict']]
    res['agreement'] = {'n_drawings': len(drawings), 'same_verdict_category': same_cat,
                        'same_verdict_and_side45': same_side, 'disagreements': disagree}

    # planted faults of the ten sets: misses
    pl = [x for x in drawings if x[0]['role'] == 'plant' and x[0]['set'] != 'made-up']
    both_missed = sum(1 for k, a, b in pl if not found(a, k['fault']) and not found(b, k['fault']))
    one_missed = sum(1 for k, a, b in pl if found(a, k['fault']) != found(b, k['fault']))
    turn = [x for x in pl if x[0]['fault']['kind'] == 'turn']
    found_turn = {'a': sum(found(a, k['fault']) for k, a, b in turn), 'b': sum(found(b, k['fault']) for k, a, b in turn)}

    # ratio noted / planted size for found uniform (turn) faults; box = width/9 photo px (1% of box = width/900 px)
    ratios = {'a': [], 'b': []}
    ratios_limit = {'a': [], 'b': []}
    LIMIT = {'RELLIS-3D': 3.4, 'KITTI': 2.5, 'DDAD': 3.4, 'NYUv2': 2.1, 'ETH3D': 3.4, 'iBims-1': 2.1,
             'DIODE': 3.4, 'HAMMER': 3.4, 'ZEDD': 3.4, 'FIORD': 3.4}  # units.json limit.px = 3% of box, photo px
    detail = []
    for k, a, b in turn:
        s = k['set']
        planted_px = SIZE1[s] * k['fault']['times']
        for nm, ans in (('a', a), ('b', b)):
            if found(ans, k['fault']) and ans['size']:
                noted_px = float(ans['size']) * WIDTH[s] / 900.0
                ratios[nm].append(noted_px / planted_px)
                ratios_limit[nm].append(float(ans['size']) * (LIMIT[s] / 3.0) / planted_px)
                detail.append((s, k['id'], k['fault']['times'], nm, ans['size'], round(noted_px, 2), planted_px, round(noted_px / planted_px, 3)))
    res['planted_ten_sets'] = {
        'n': len(pl), 'both_missed': both_missed, 'missed_by_one_alone': one_missed,
        'n_turn': len(turn), 'n_shift': len(pl) - len(turn), 'found_turn': found_turn,
        'median_ratio_box_w9': {nm: st.median(v) for nm, v in ratios.items()},
        'median_ratio_box_limit': {nm: st.median(v) for nm, v in ratios_limit.items()},
        'n_ratio': {nm: len(v) for nm, v in ratios.items()},
        'ratio_detail': detail,
    }

    # wrong-by-both photos (unplanted) with notes in photo px (mean of the two notes)
    wb = []
    for k, a, b in drawings:
        if k['role'] == 'real' and k['set'] != 'made-up' and a['verdict'] == 'wrong' and b['verdict'] == 'wrong':
            s = k['set']
            pa = float(a['size']) * WIDTH[s] / 900.0
            pb = float(b['size']) * WIDTH[s] / 900.0
            wb.append({'set': s, 'id': k['id'], 'place': k['place'], 'r1': k['r1'], 'r2': k['r2'],
                       'agent_a': agA[k['r1']], 'agent_b': agB[k['r2']],
                       'side_a': a['side'], 'size_a_pct': a['size'], 'side_b': b['side'], 'size_b_pct': b['size'],
                       'px_a': round(pa, 2), 'px_b': round(pb, 2), 'px_mean': round((pa + pb) / 2, 2),
                       'where_a': a['where'], 'where_b': b['where']})
    res['wrong_by_both'] = wb
    # planted photos where both readers named a side not within 45 degrees (unplanted offset)
    odd = []
    for k, a, b in drawings:
        if k['role'] == 'plant' and a['verdict'] == 'wrong' and b['verdict'] == 'wrong' and not found(a, k['fault']) and not found(b, k['fault']):
            s = k['set']
            pa = float(a['size']) * WIDTH.get(s, 1024) / 900.0
            pb = float(b['size']) * WIDTH.get(s, 1024) / 900.0
            odd.append({'set': s, 'id': k['id'], 'fault': k['fault'], 'side_a': a['side'], 'side_b': b['side'],
                        'size_a_pct': a['size'], 'size_b_pct': b['size'], 'px_mean': round((pa + pb) / 2, 2)})
    res['plant_both_wrong_other_side'] = odd

    json.dump(res, open(os.path.join(OUT, 's7_counts.json'), 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k not in ('agreement',)}, indent=1, default=str)[:12000])
    print('agreement', {k: v for k, v in r['agreement'].items() if k != 'disagreements'})
    for d in r['agreement']['disagreements']:
        print('  ', d)
