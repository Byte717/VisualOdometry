"""Checks reports/NUMBERS.md against the files it names, then lists numbers in FINAL_REPORT.md that NUMBERS.md does not contain.
usage: python reports/check_numbers.py
A key in NUMBERS.md is one of:  a > b > c   (path in a JSON file; several joined with ;)   |   line 56 > macro > ci   (JSONL)   |   cut a > b / c > d   (100 * (1 - first / second), two paths in one JSON file)   |   text "..."   (the words must be in the file)   |   lines   (line count)
A leading minus sign before a path flips the sign. Numbers are compared at the precision shown.
c1() then checks section 6.8 line by line: every table row is built again from the JSON files in results/r4_C1 and must stand in the report; the data of the figure are worked out again; the sums in the csv files must agree."""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM = re.compile(r'(?<![\w.])[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?![\w])')


def nums(s):
    return [x.replace(',', '').rstrip('.') for x in NUM.findall(s.replace('**', '').replace('%', ' '))]


def flat(x):
    return [z for y in x for z in flat(y)] if isinstance(x, list) else [x]


def read(path, key):
    f = f'{ROOT}/{path}'; out = []
    if key == 'lines':
        return [sum(1 for _ in open(f))]
    for k in key.split(' ; '):
        if k.startswith('cut '):
            a, b = (read(path, x)[0] for x in k[4:].split(' / ')); out.append(100*(1-a/b)); continue
        sign = -1 if k.startswith('-') else 1; q = k.lstrip('-').split(' > ')
        if q[0].startswith('line '):
            d = json.loads(open(f).read().splitlines()[int(q[0][5:])-1]); q = q[1:]
        else:
            d = json.load(open(f))
        for p in q:
            d = d[int(p)] if isinstance(d, list) else d[p]
        out += [sign*float(v) for v in flat(d)]
    return out


def same(shown, v):
    d = len(shown.split('.')[1]) if '.' in shown else 0
    return abs(float(shown)-v) <= .5*10**-d + 1e-9


def c1(text):
    """What is wrong with the C1 parts of the report, as a list of strings."""
    import csv
    import sys
    sys.path.insert(0, f'{ROOT}/reports'); import c1_sets
    js = lambda p: json.load(open(f'{ROOT}/{p}')); v, a, d = js('results/r4_C1/verdict.json'), js('results/r4_C1/audit.json'), js('reports/figures/c1_sets.json'); table = lambda p: list(csv.DictReader(open(f'{ROOT}/reports/{p}')))
    t = lambda x, n=3: re.sub(r'^(-?)0\.', r'\1.', f'{x:.{n}f}'); g = lambda q: f'{q[0]:.1f} [{q[1]:.1f}, {q[2]:.1f}]'; name = {'Argoverse2': 'Argoverse 2', 'TartanAirV2': 'TartanAir V2', 'CARLA': 'CARLA, not counted'}; P = v['practical']; M, K = d['averages']['All seven'], d['averages']['Without KITTI']
    want = [f"| {s} | {q['sites']} | {t(q['old'])} | {t(q['new'])} | {g(q['gain'])} | {d['sets'][s]['constant_alone'][0]:.1f} |" for s, q in v['bench'].items()]
    n = sum(q['sites'] for q in v['bench'].values()); want += [f"| **All seven, equal** | {n} | **{t(v['macro']['old'])}** | **{t(v['macro']['new'])}** | **{g(v['macro']['gain'])}** | **{v['shift_alone']['gain'][0]:.1f}** |", f"| Without KITTI | {n-v['bench']['KITTI']['sites']} | {t(K['old'])} | {t(K['new'])} | {g(v['macro_without']['KITTI'])} | {K['constant_alone'][0]:.1f} |"]
    want += [f"| {name.get(f, f)} | {q['sites']} | {t(q['old'])} | {t(q['new'])} | {g(q['gain']) if q['sites'] > 1 else '%.1f, no interval' % q['gain'][0]} | {g(v['gate_clean'][f]['gain']) if f in v['gate_clean'] else '-'} |" for f, q in v['gate'].items()]
    want += [f"| C1 against MoGe-2 on {s} | {g(q['gain'])} |" for s, q in v['fresh'].items()]+[f"| The ensemble plus C1, against the ensemble | {g(P['plus_c1']['gain'])} |", f"| The ensemble plus untouched MoGe-2, against the ensemble | {g(P['plus_moge2']['gain'])} |", f"| The ensemble plus C1, against the ensemble plus MoGe-2 | {g(P['plus_c1_over_plus_moge2']['gain'])} |"]
    b, h = a['bench'], a['gate']; want += [f"| Slope between the averages of the sets or families | {t(b['family_average']['slope'], 2)} | {t(h['family_average']['slope'], 2)} |", f"| Slope inside a set or family | {t(b['within_family']['slope'], 2)} | {t(h['within_family']['slope'], 2)} |"]
    want += [f"| \\|e\\| {w} | {t(b['error'][k])} | {t(h['error'][k])} |" for k, w in (('moge2', 'of MoGe-2'), ('full', "with C1's full correction"), ('family_average_only', 'with only the average correction of each set or family'), ('within_family_only', 'with only the rest, photo by photo'))]
    c = v['conditions']; yes = lambda x: 'Yes |' if x else '**No** |'; want += [f"| {v['families_better'][:6]}. Hypersim is worse | {yes(c['families'])}", f"| {g(v['macro']['gain'])[:4]}% {g(v['macro']['gain'])[5:]}, from {t(v['macro']['old'])} to {t(v['macro']['new'])} | {yes(c['bench'])}", '| '+' and '.join(f"{v[k]['gain'][0]:.1f}% [{v[k]['gain'][1]:.1f}, {v[k]['gain'][2]:.1f}]" for k in ('over_shift', 'over_shift_refitted'))+f" | {yes(c['over_shift'])}"]
    bad = [f'not in the report: {w}' for w in want if w not in text]+([] if not v['PASS'] and '**C1 failed its test.**' in text else ['the verdict in the report and in verdict.json differ'])+(['PENDING is still in the report'] if 'PENDING' in text else [])
    new = c1_sets.data(); x, y = (flat([[q[k] for k in sorted(q) if k != 'sites'] for part in ('sets', 'averages', 'other_readings') for q in z[part].values()]) for z in (new, d)); bad += [] if len(x) == len(y) and all(abs(i-j) < 1e-9 for i, j in zip(x, y)) else ['reports/figures/c1_sets.json differs from the per-photo records']
    J = table('compute_jobs.csv'); T = {r['block']: r for r in J if r['block'].startswith('Total')}; R = [r for r in J if r['block'] not in T]; total = lambda k: sum(float(r[k]) for r in R); w = T['Total with C1']; bad += [f'compute_jobs.csv: {k} does not add up' for k in ('jobs', 'failed_or_cancelled', 'gpu_hours', 'cpu_only_job_hours') if abs(total(k)-float(w[k])) > .021]
    F = table('c1_training_data.csv'); bad += [f'c1_training_data.csv: {k} does not add up' for k in F[0] if k != 'family' and sum(int(r[k]) for r in F[:-1]) != int(F[-1][k])]+[f"c1_training_data.csv: {r['family']}" for r, q in ((r, next(q for f, q in v['gate'].items() if r['family'].replace(' ', '').startswith(f))) for r in F[:-1]) if int(r['sites_gate_scored']) != q['sites']]
    print(f'C1: {len(want)} lines of section 6.8 built again from the JSON files, {sum(w in text for w in want)} found; {len(bad)} wrong'); return bad


def main(argc: int, *argv: str) -> int:
    rows = [[c.strip().replace('\\|', '|') for c in re.split(r'(?<!\\)\|', l.strip().strip('|'))] for l in open(f'{ROOT}/reports/NUMBERS.md') if re.match(r'\| [A-Z]+\d+ \|', l)]
    bad, known, kinds, ids = [], set(), {'data': 0, 'text': 0, 'by hand': 0}, [r[0] for r in rows]
    for i, what, shown, path, key in rows:
        n = nums(shown); known |= {x.lstrip('+-').lstrip('0') or '0' for x in n}; path = path.strip('`'); key = key.strip('`')
        if key.startswith('text "'):
            kinds['text'] += 1; norm = lambda s: re.sub(r'[\s*]+', ' ', s); q = norm(key[6:-1]); t = [abs(float(x)) for x in re.findall(r'\d*\.?\d+', q.replace(',', ' ') if path.endswith('.csv') else re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', q))]
            ok = q in norm(open(f'{ROOT}/{path}').read()) and all(abs(float(x)) in t for x in n); what += '' if ok else f'  shown {n}'
        elif key == 'by hand':
            kinds['by hand'] += 1; ok = True
        else:
            kinds['data'] += 1
            try:
                v = read(path, key); ok = len(v) == len(n) and all(same(a, b) for a, b in zip(n, v))
            except (KeyError, IndexError, ValueError, OSError) as e:
                v, ok = repr(e), False
            if not ok: what += f'  shown {n}  file {v}'
        if not ok: bad.append((i, what, path, key))
    text = open(f'{ROOT}/reports/FINAL_REPORT.md').read(); wrong = c1(text); text = re.sub(r'```.*?```|`[^`]*`|\]\([^)]*\)|\d{4}-\d\d-\d\d|\b2\d{3}\.\d{5}\b|^#+ [\d.]+|[Ss]ections? [\d.]+(?:, [\d.]+)*(?: and [\d.]+)?|\([67]\.\d\)|NeurIPS \d+|Edit-2511|SHA-256', ' ', text, flags=re.S | re.M)
    miss = sorted({x for x in nums(text) if ('.' in x or len(x.lstrip('+-')) > 2) and (x.lstrip('+-').lstrip('0') or '0') not in known})
    print(f'{len(rows)} rows: {kinds}; {len(bad)} wrong; duplicate ids: {len(ids)-len(set(ids))}'); [print('WRONG', *b, sep=' | ') for b in bad]; print('in the report but not in NUMBERS.md:', miss or 'none'); [print('WRONG', b) for b in wrong]
    return int(bool(bad or wrong))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
