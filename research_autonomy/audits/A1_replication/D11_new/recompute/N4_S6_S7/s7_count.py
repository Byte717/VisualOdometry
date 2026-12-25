"""N4_S6_S7 replicator: S7 rows from the stored answers, key and units (rule written from the paper's S7
text and SPEC.md sections 5-6; count.py NOT read). Writes s7_out.json next to this file."""
import csv
import json
import os

X = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
ANG = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135, 'left': 180, 'up-left': 225, 'up': 270, 'up-right': 315}
# planted 'direction' read in image coordinates (y down): 90 = down, 270 = up (see NOTES.md)


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def same_side(s1, s2):
    if s1 == s2:
        return True
    if s1 in ANG and s2 in ANG:
        return angdiff(ANG[s1], ANG[s2]) <= 45
    return False


def load_answers(prefix):
    a = {}
    for i in range(1, 6):
        for r in csv.DictReader(open(f'{X}/answers/{prefix}{i}.csv')):
            a[r['number']] = dict(verdict=r['verdict'].strip(), side=r['side'].strip(), size=r['size'].strip(),
                                  agent=f'{prefix}{i}')
    return a


def outcomes(key, A1, A2, units, common, override=None):
    """override: dict {(reader, number): 'cannot say'} applied before counting."""
    def ans(reader, num):
        A = A1 if reader == 1 else A2
        x = dict(A[num])
        if override and (reader, num) in override:
            x = dict(verdict='cannot say', side='', size='', agent=x['agent'])
        return x
    made = [k for k in key if k['set'] == 'made-up' and k['role'] == 'real']
    madeup_wrong = {r: sum(ans(r, k['r%d' % r])['verdict'] == 'wrong' for k in made) for r in (1, 2)}
    sets = [s for s in dict.fromkeys(k['set'] for k in key) if s != 'made-up']
    res = {}
    for s in sets:
        ks = [k for k in key if k['set'] == s]
        real = [k for k in ks if k['role'] == 'real']
        plant = [k for k in ks if k['role'] == 'plant']
        found = {1: 0, 2: 0}
        size1_found = 0
        size2_found = 0
        for k in plant:
            pdir = k['fault']['direction']
            for r in (1, 2):
                x = ans(r, k['r%d' % r])
                f = x['verdict'] == 'wrong' and x['side'] in ANG and angdiff(ANG[x['side']], pdir) <= 45
                found[r] += f
                if k['fault']['times'] == 1:
                    size1_found += f
                else:
                    size2_found += f
        proof = all(madeup_wrong[r] <= 2 and found[r] >= 2 for r in (1, 2))
        rr = cc = ww = wc = 0
        both_wrong = []
        ok_share = 0
        for k in real:
            x1, x2 = ans(1, k['r1']), ans(2, k['r2'])
            v = (x1['verdict'], x2['verdict'])
            if v == ('right', 'right'):
                rr += 1
            elif v == ('cannot say', 'cannot say'):
                cc += 1
            elif v == ('wrong', 'wrong'):
                ww += 1
                both_wrong.append(dict(id=k['id'], s1=x1['side'], s2=x2['side'], z1=x1['size'], z2=x2['size'],
                                       r1=k['r1'], r2=k['r2'], a1=x1['agent'], a2=x2['agent']))
            elif 'wrong' in v and 'cannot say' in v:
                wc += 1
            if v in (('right', 'right'), ('right', 'cannot say'), ('cannot say', 'right')):
                ok_share += 1
        same_side_ww = [b for b in both_wrong if same_side(b['s1'], b['s2'])]
        size1 = units[s]['unit']['turn']
        prog_obj = (s != 'RELLIS-3D') and (s in common) and abs(common[s]) >= 0.5 * size1
        fits = (proof and size1_found >= 3 and (size1_found + size2_found) >= 5 and ww == 0
                and ok_share >= 0.6 * len(real) and not prog_obj)
        notfit = proof and len(same_side_ww) >= 2
        out = 'fits' if fits else ('does not fit' if notfit else 'cannot be judged')
        res[s] = dict(photos=len(real), rr=rr, cc=cc, ww=ww, wc=wc, size1_found=size1_found,
                      size2_found=size2_found, found_r1=found[1], found_r2=found[2], proof=proof,
                      prog_common=common.get(s), prog_objects=prog_obj, outcome=out, both_wrong=both_wrong)
    return res, madeup_wrong


def main(argc: int, *argv: str) -> int:
    key = json.load(open(f'{X}/result/key.json'))
    A1, A2 = load_answers('a'), load_answers('b')
    units = {u['set']: u for u in json.load(open(f'{X}/units.json'))}
    common = json.load(open(f'{X}/result/shift.json'))['common']
    base, mw = outcomes(key, A1, A2, units, common)
    out = dict(madeup_wrong=mw, sets=base)
    out['n_sets'] = len(base)
    out['cannot_be_judged'] = sum(v['outcome'] == 'cannot be judged' for v in base.values())
    out['outcomes'] = {s: v['outcome'] for s, v in base.items()}
    # photo pixels per 1% of the enlarged box: units 'limit.px' is 3% of a box (READER.txt rule), so /3
    for s in ('RELLIS-3D', 'FIORD'):
        lim = units[s]['limit']['px'] / 3.0
        for b in base[s]['both_wrong']:
            b['px_mean'] = (float(b['z1']) + float(b['z2'])) / 2 * lim
    # widths and shift units
    out['widths'] = {s: u['width'] for s, u in units.items()}
    out['unit_shift'] = {s: u['unit']['shift'] for s, u in units.items()}
    out['unit_turn'] = {s: u['unit']['turn'] for s, u in units.items()}
    # planted fault kinds
    out['fault_kinds'] = sorted(set((k['fault']['kind'], k['fault']['direction']) for k in key if k['fault']))
    # pilot: RELLIS-3D faults found by the maker
    pil = json.load(open(f'{X}/pilot.json'))['answers']
    rel = [p for p in pil if p['set'] == 'RELLIS-3D']
    out['pilot_rellis'] = dict(planted=sum(p['planted'] is not None for p in rel),
                               found=sum(p['planted'] is not None and p['result'] == 'found' for p in rel),
                               unplanted=sum(p['planted'] is None for p in rel),
                               unplanted_wrong=sum(p['planted'] is None and p['answer'].startswith('wrong') for p in rel))
    # slips: recode the RELLIS-3D 19-px photo (either reader) and any second single answer as 'cannot say'
    rel19 = max(base['RELLIS-3D']['both_wrong'], key=lambda b: b['px_mean'])
    nums1 = sorted(A1); nums2 = sorted(A2)
    worst = 10; changed_cases = []
    for slip1 in ((1, rel19['r1']), (2, rel19['r2'])):
        for rd, nums in ((1, nums1), (2, nums2)):
            for n in nums:
                ov = {slip1: 1, (rd, n): 1}
                res, _ = outcomes(key, A1, A2, units, common, override=ov)
                same = sum(res[s]['outcome'] == base[s]['outcome'] for s in base)
                if same < worst:
                    worst = same
                if same < 10:
                    changed_cases.append([slip1, [rd, n], {s: res[s]['outcome'] for s in base if res[s]['outcome'] != base[s]['outcome']}])
    # only the RELLIS slip recoded
    only = []
    for slip1 in ((1, rel19['r1']), (2, rel19['r2'])):
        res, _ = outcomes(key, A1, A2, units, common, override={slip1: 1})
        only.append(dict(slip=slip1, unchanged=sum(res[s]['outcome'] == base[s]['outcome'] for s in base),
                         rellis_ww=res['RELLIS-3D']['ww']))
    out['slip_test'] = dict(rellis19=rel19, min_unchanged_over_second_slip=worst,
                            n_changing_second_slips=len(changed_cases), changing=changed_cases[:20], only_rellis=only)
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(here, 's7_out.json'), 'w'), indent=1, default=str)
    for s, v in base.items():
        print(s, v['photos'], f"{v['rr']}/{v['cc']}/{v['ww']}/{v['wc']}", v['size1_found'], v['size2_found'],
              v['proof'], v['prog_common'], v['outcome'])
    print('madeup wrong', mw)
    print({k: out[k] for k in ('n_sets', 'cannot_be_judged', 'fault_kinds', 'pilot_rellis')})
    print('RELLIS both wrong', base['RELLIS-3D']['both_wrong'])
    print('FIORD both wrong', base['FIORD']['both_wrong'])
    print('slip', json.dumps(out['slip_test'], default=str)[:1500])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
