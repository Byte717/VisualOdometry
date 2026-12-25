"""X19: compare the committed blind recount (recount_per_run_sd.csv, recount_controls.csv, commit 2af39ea) with TB1's out.txt, per_run_sd.csv and controls.csv.
Reads TB1's files only; never writes them. Marks from RECOUNT_PLAN.md: every point SD and eligible count identical at TB1's printed precision, each U within +-.002, marks and KILL identical, plant counts within +-3.
usage (from research_autonomy/): ~/.venvs/orin/bin/python -I experiments/X19_truth_bound_closeout/compare.py | tee experiments/X19_truth_bound_closeout/compare.out.txt"""
import csv
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TB1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'reasonedIdeas/other_directions_checks/truth_bound')
GROUP = {'camera unknown': 'camera unknown', 'true camera': 'true camera', 'verified five, camera unknown': 'verified five, camera unknown'}


def main(argc: int, *argv: str) -> int:
    for f in ('out.txt', 'per_run_sd.csv', 'controls.csv', 'truth_bound.py'): print(f'TB1 {f} sha256 {hashlib.sha256(open(f"{TB1}/{f}", "rb").read()).hexdigest()}')
    mine = list(csv.DictReader(open(f'{HERE}/recount_per_run_sd.csv'))); bad = []
    # 1. every point SD, camera group and eligibility, per predictor
    M = {(r['set'], r['predictor']): r for r in mine if r['group'] in ('camera unknown', 'true camera')}
    V5 = {(r['set'], r['predictor']) for r in mine if r['group'] == 'verified five, pooled'}
    tb = list(csv.DictReader(open(f'{TB1}/per_run_sd.csv'))); n_sd = n_el = n_cam = n_v5 = 0
    if len(tb) != len(M): bad.append(f'predictor rows: TB1 {len(tb)}, mine {len(M)}')
    for r in tb:
        k = (r['set'], r['predictor']); m = M.get(k)
        if m is None: bad.append(f'{k}: not in my recount'); continue
        prec = len(r['sd_place'].split('.')[1]); mine_s = f'{float(m["SD_r"]):.{prec}f}'
        if mine_s != r['sd_place']: bad.append(f'{k}: SD TB1 {r["sd_place"]}, mine {mine_s} ({m["SD_r"]})')
        else: n_sd += 1
        if (m['eligible'] == 'yes') != (r['eligible'] == 'True'): bad.append(f'{k}: eligible TB1 {r["eligible"]}, mine {m["eligible"]}')
        else: n_el += 1
        if m['camera'] != r['camera']: bad.append(f'{k}: camera TB1 {r["camera"]}, mine {m["camera"]}')
        else: n_cam += 1
        if (k in V5) != (r['verified_five'] == 'True'): bad.append(f'{k}: verified five TB1 {r["verified_five"]}, mine {k in V5}')
        else: n_v5 += 1
    print(f'\n1. Per predictor ({len(tb)} TB1 rows): SD identical at {prec} decimals in {n_sd}; eligibility identical in {n_el}; camera group identical in {n_cam}; "verified five" flag identical in {n_v5}')
    # 2. per set and group: R, B, second, U, marks
    out = open(f'{TB1}/out.txt').read(); rows = []
    for blk in re.split(r'\n== ', out)[1:]:
        s = blk.split(':')[0]
        for g, R, B, Br, sr, sv, U, Ur, mk in re.findall(r'  (camera unknown|true camera|verified five, camera unknown): (\d+) eligible; smallest SD ([\d.]+) \(([^)]+)\); second (.+?) ([\d.]+); upper 95% end U ([\d.]+) \(from ([^)]+)\); .*?U < S\? (.+)', blk):
            rows.append((s, g, int(R), B, Br, sr, sv, U, Ur, mk.strip()))
    MYMARK = {(a, b): c.split(':')[0].strip() for a, b, c in re.findall(r'\n(\S+) \(\d+\) \| ([^|]+?) \| \d+ \|.*\| ([^|]+)$', open(f'{HERE}/recount.out.txt').read(), re.M)}
    print(f'\n2. Per set and group ({len(rows)} TB1 lines; mine from recount_per_run_sd.csv)')
    print('set | group | R TB1/mine | B TB1/mine (run) | second TB1/mine (run) | U TB1/mine (run) | |dU| | mark TB1/mine')
    for s, g, R, B, Br, sr, sv, U, Ur, mk in rows:
        el = [r for r in mine if r['set'] == s and r['group'] == GROUP[g] and r['eligible'] == 'yes']
        sd = sorted((float(r['SD_r']), r['predictor']) for r in el); uq = min((float(r['upper_quantile']), r['predictor']) for r in el)
        my_mk = MYMARK[s, g]; my_B, my_2, my_U = f'{sd[0][0]:.3f}', f'{sd[1][0]:.3f}', f'{uq[0]:.3f}'; dU = abs(float(U) - float(my_U))
        flags = []
        if len(el) != R: flags.append('R'); bad.append(f'{s} {g}: R TB1 {R}, mine {len(el)}')
        if my_B != B or sd[0][1] != Br: flags.append('B'); bad.append(f'{s} {g}: B TB1 {B} ({Br}), mine {my_B} ({sd[0][1]})')
        if my_2 != sv or sd[1][1] != sr: flags.append('second'); bad.append(f'{s} {g}: second TB1 {sv} ({sr}), mine {my_2} ({sd[1][1]})')
        if dU > .002 + 1e-9: flags.append('U'); bad.append(f'{s} {g}: U TB1 {U}, mine {my_U}')
        if Ur != uq[1]: flags.append('U from another run (not a mark)')
        if mk.replace(' to read', '') != my_mk.replace(' to read', ''): flags.append('mark'); bad.append(f'{s} {g}: mark TB1 {mk}, mine {my_mk}')
        print(f'{s} | {g} | {R}/{len(el)} | {B}/{my_B} ({Br}/{sd[0][1]}) | {sv}/{my_2} ({sr}/{sd[1][1]}) | {U}/{my_U} ({Ur}/{uq[1]}) | {dU:.3f} | {mk}/{my_mk}' + (f'  <- {", ".join(flags)}' if flags else ''))
    # 3. headline marks and KILL as printed by both
    tbm = dict(re.findall(r'\n  (\S+): (PASS|no pass|too few places to read)', out.split('== Marks')[1])); my_out = open(f'{HERE}/recount.out.txt').read()
    mym = dict(re.findall(r'\n  (\S+) \(headline set\): (PASS|no pass|too few places to read)', my_out))
    print(f'\n3. Headline marks: TB1 {tbm}\n   mine {mym}\n   {"identical" if tbm == mym else "DIFFERENT"}'); bad += [] if tbm == mym else ['headline marks differ']
    tk, mk_ = 'KILL (U >= S on both DDAD and NYUv2, camera unknown): YES' in out, 'YES, the KILL holds' in my_out
    print(f'   KILL line: TB1 {"YES" if tk else "no"}, mine {"YES" if mk_ else "no"}: {"identical" if tk == mk_ else "DIFFERENT"}'); bad += [] if tk == mk_ else ['KILL line differs']
    # 4. plant controls
    tc, mc = {}, {}
    for r in csv.DictReader(open(f'{TB1}/controls.csv')): tc[r['set']] = tc.get(r['set'], 0) + int(r['covered'])
    for r in csv.DictReader(open(f'{HERE}/recount_controls.csv')): mc[r['set']] = mc.get(r['set'], 0) + int(r['pass'])
    print('\n4. Plants passed of 200, TB1 / mine / difference (allowed +-3):')
    for s in tc:
        d = mc[s] - tc[s]; print(f'   {s}: {tc[s]} / {mc[s]} / {d:+d}' + ('' if abs(d) <= 3 else '  <- outside +-3')); bad += [] if abs(d) <= 3 else [f'{s}: plants TB1 {tc[s]}, mine {mc[s]}']
    print(f'\nVERDICT: {"PASS, TB1 confirmed" if not bad else "FAIL"}; mismatches against the marks: {len(bad)}')
    for b in bad: print('  ' + b)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
