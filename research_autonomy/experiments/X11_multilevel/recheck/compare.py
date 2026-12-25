"""Both calculations of Stage 2 of X11 on made-up worlds: A = code/x11/stage2.py with marks.py, B = rebuild.py. Prints every kind of difference with its count and examples; writes nothing but temporary files.
X11_EXACT=1 before the command: A without the noise of binary fractions. X11_READINGS="due breakdown": B with the other reading of these open rules (names in rebuild.py).
usage: python -B compare.py worlds FIRST LAST [B]     development worlds, each with three sets of final runs if it gets that far. B: another file in place of rebuild.py
       python -B compare.py one N [B]                 one world, every difference written out
       python -B compare.py known COUNT [B]           worlds whose answers can be written down: A and B against them, so that a mistake both make would show
       python -B compare.py race COUNT [B]            made-up races"""
import importlib.util
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import worlds
from worlds import Pretended, World, marks, stage2

HERE = Path(__file__).resolve().parent
same = lambda a, b, tol=1e-7: a == b or a is not None and b is not None and (math.isnan(a) and math.isnan(b) or abs(a-b) <= tol*max(1, abs(a), abs(b)))


def second(path: str):
    spec = importlib.util.spec_from_file_location('second', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.DEFAULT.update({k: 1 for k in os.environ.get('X11_READINGS', '').split()}); return m


def b_side(rb, parts: dict, notes: dict) -> tuple[dict, dict, list]:
    wrong = []; say = lambda kind, text, ok=None: wrong.append(text) if kind == 'check' and not ok else None; res, fin = rb.everything(parts, notes, rb.DEFAULT, say); return res, fin, wrong


def as_plan(rb, z: dict) -> tuple:
    return z['version'], z['H'], rb.near(z['rate']), z['batch'], bool(z['outer']), rb.near(z['factor']), z['average']


def as_b(b) -> tuple:
    s = b.setting; return s.version, s.H, s.rate, s.batch, s.outer, s.factor, b.average


def tied(rb, parts: dict, notes: dict, res: dict, mine: tuple, theirs: tuple, arm: str) -> bool:
    """Do both settings have the same mean log work and the same accuracy? Then the rules do not say which one counts."""
    rows = [r for p in ('ordinary', 'target', 'tune', 'edges', 'more') for r in parts.get(p, [])]; found = {}
    for b in rb.Ranker(rows, res['TA_in_force'], res['W'], rb.DEFAULT).all:
        found[b.setting] = b
    arm = 'R1' if arm == 'R1b' else arm; get = lambda z: found.get(rb.Setting(arm, *z[:6])); x, y = get(mine), get(theirs); return bool(x and y) and same(x.log_work, y.log_work, 1e-12) and same(x.accuracy, y.accuracy, 1e-9)


def plans(rb, stage: str, parts: dict, notes: dict, plan: dict, res: dict, note) -> None:
    """The decisions of A (plan) and B (res) from the same rows."""
    note(f'{stage}: target in force', not (same(plan['target']['devA'], res['TA_in_force']) and same(plan['target']['devB'], res['TB_in_force'])), (plan['target'], res['TA_in_force'])); note(f'{stage}: step 9.6 or not', (plan['no_race'] is None) != (res['no_race'] is None), (plan['no_race'], res['no_race']))
    note(f'{stage}: is there a lower target', bool(plan['no_race'] and not plan['target']['lower_by']) != res['impossible'], (plan['target'], res['impossible']))
    if plan['no_race'] and res['no_race'] is not None:
        p = plan['no_race']; note(f'{stage}: 9.6, speed word', (p['halves_agreed'] and not p['left_out'] and p['proven']) != res['no_race'], (p, res['no_race']))
    if res['impossible'] or plan['no_race'] and not plan['target']['lower_by']:
        return
    note(f'{stage}: version', plan['version'] != res['version'], (plan['version'], res['version']))
    if plan['version'] != res['version']:
        return
    note(f'{stage}: arms', set(plan['settings']) != set(res['settings']), (sorted(plan['settings']), sorted(res['settings'])))
    for a in set(plan['settings']) & set(res['settings']):
        x, y = as_plan(rb, plan['settings'][a]), as_b(res['settings'][a])
        if x != y:
            tie = tied(rb, parts, notes, res, x, y, a); note(f'{stage}: setting, a tie the rules do not break' if tie else f'{stage}: setting', True, (a, x, y))
    note(f'{stage}: number of final seeds', stage == 'freeze' and plan['seeds'] != res['n'], (plan['seeds'], res['n']))
    for v, d in plan['development'].items():
        note(f'{stage}: development ratio', not same(d['random_over_coupling'], res['development'][v]), (v, d['random_over_coupling'], res['development'][v]))


def finals(rb, w: World, g, plan: dict, parts: dict, notes: dict, res: dict, note, seen: Counter) -> None:
    scale = stage2.Scale(); line = w.kind in ('line', 'ties')
    base = {a: w.true(stage2.Setting('R1' if a == 'R1b' else a, 101, z['rate'], plan['budget'], H=z['H'] or 1, batch=z['batch'], outer=z['outer'], version=z['version'] or 'V2', factor=z['factor']))[0][z['average']] for a, z in plan['settings'].items()}
    level = float(g.choice([1.02, 1.1, 1.12, 1.25, 1.5])); spread = 0. if line and g.random() < .5 else float(g.choice([.01, .05, .15, .3])); start = min(base['CP'], .55*plan['budget'])*g.uniform(.5, 1.); w.final = {}; w.breaks = float(g.choice([0, 0, 0, .1, .4])); misses = {a: g.uniform(0, .02) if g.random() < .2 else 0. for a in base}
    for a in base:
        if a != 'R1b':
            r = 1. if a == 'CP' else level*(1. if g.random() < .4 else math.exp(g.normal()*.08)); w.final[a] = (r*start/base[a], spread, misses[a])
    w.final['RI'] = (w.final['CP'][0]*float(g.choice([1., 1.2])), spread, 0.); w.truth['RI', plan['version']] = w.truth['CP', plan['version']]; w.half, w.half_noise = g.uniform(.65, 1.1), g.uniform(0, .3)
    todo = stage2.final_runs(plan, scale); part = SimpleNamespace(name='final', folder=None, do=lambda key, act: {'key': key, **act()}); lab = stage2.Lab(part, None, scale, tuple({s for _, s in todo}), plan['measuring']); rows = []
    for a, s in todo:
        z = plan['settings'][a]; rows.append(lab.run(stage2.choice(z), s, plan['budget'], average=z['average']))
    won = marks.work_part(rows, plan); more = [lab.run(stage2.choice(plan['settings']['CP'])._replace(arm='RI'), s, plan['budget']) for s in range(101, 121)] if won else []
    gap = {a: float(g.choice([0, 0, 0, .0015, .003, -.004, .006])) for a in plan['settings']}; noise = float(g.choice([0, .001, .003])); test = {f'{a} seed {s}': round(.88+(gap[a] if a != 'CP' else 0)+noise*g.normal(), 4) for a, s in todo}
    tuning, final = marks.from_stage2(plan, rows+more, test)
    try:
        said = marks.verdict(tuning, final)
    except Exception as why:
        note('final: A crashes', True, repr(why)); return
    try:
        wrong = []; fin = rb.finish(parts | {'final': rows, 'more_final': more}, notes | {'score': {'test': test}}, res, rb.DEFAULT, lambda kind, text, ok=None: wrong.append(text) if kind == 'check' and not ok else None)
    except Exception as why:
        note('final: B crashes', True, repr(why)); return
    for x in wrong:
        note(f'B says of the final rows: {x}', True, '')
    if fin is None or 'word' not in fin:
        note('final: B has no answer', True, fin and fin['lacking']); return
    seen[f'grouping {said["grouping"]}'] += 1; seen['final sets'] += 1; seen['with R1b'] += 'R1b' in plan['settings']; seen['at a lower target'] += plan['target']['lower_by'] > 0; seen['with a CP run that broke down'] += any(r['broken'] for r in final['CP'])
    note('final: work part of WORKS', won != fin['work_part'], (won, fin['work_part'])); n = said['numbers']
    for a, x in n['grouping'].items():
        y = fin['table'][a]; note('final: ratio and limits', not all(same(x[k], y[k]) for k in ('ratio', 'lower', 'upper')), (a, x, y)); note('final: misses', x['missed'] != y['missed'], (a, x['missed'], y['missed'])); note('final: accuracy gap', not all(same(x[k], 100*v) for k, v in zip(('gap', 'gap_lower', 'gap_upper'), y['gap'])), (a, x, y['gap']))
    h = n['halves']; note('final: halves agreed', h['agree'] != fin['halves'], (h, fin['halves'])); note('final: something left out', bool(h['left_out']) != fin['left_out'], (h, fin['left_out']))
    note(f'final: GROUPING WORD, A {said["grouping"]}, B {fin["grouping"][0]}', said['grouping'] != fin['grouping'][0], (said['grouping'], fin['grouping'], {a: (x['ratio'], x['lower'], x['upper'], x['missed'], x['own_missed']) for a, x in n['grouping'].items()}, h, fin['halves'], fin['left_out']))
    speed = said['speed'] or 'open'; note('final: SPEED WORD', speed != fin['speed'][0], (speed, fin['speed'])); note('final: ONE WORD', (said['one'] or 'open') != fin['word'], (said['one'], fin['word'])); note('final: the sentence "By work alone this version lost"', any(marks.LOST in x for x in said['lines']) != (fin['grouping'][1] == marks.LOST), (said['lines'][:3], fin['grouping']))
    if hasattr(rb, 'compare_words'):
        log = []; rb.compare_words(res, fin, '\n'.join(said['lines']), lambda kind, text, ok=None: log.append((text, ok))); seen['lines of the lead\'s command'] += len(log)
        for text, ok in log:
            note(f'the command says DIFFERS: {text}', not ok, '')
    pairs = [(f'{a} / CP', x) for a, x in n['others'].items()]+[('CP0 / CP', n['CP0 / CP']), ('R0 / R1', n['R0 / R1'])]+([('RI / CP', n['partners'])] if n['partners'] else [])+[(f'{a} / CP without the cost of measuring and grouping', x) for a, x in n['without_measuring'].items()]+[(f'{a} / CP without the start phase', x) for a, x in n['without_start'].items()]
    for k, x in pairs:
        y = fin['other'].get(k); note(f'report only: {k.split(" / CP ")[-1] if "without" in k else "other ratios"}', not (y and all(same(x[q], v) for q, v in zip(('ratio', 'lower', 'upper'), y))) and not (y is None and math.isnan(x['ratio'])), (k, x, y))


def world(args: tuple) -> tuple[int, str, dict, Counter]:
    n, path = args; rb = second(path); w = World(n); Pretended.world = w; found = defaultdict(list); seen = Counter({'worlds': 1, f'kind {w.kind}': 1}); note = lambda name, bad, what: found[name].append(str(what)) if bad else None; folder = Path(tempfile.mkdtemp(prefix='x11_'))
    try:
        f = worlds.begin(folder, w); done = []
        for part in ('ordinary', 'target', 'tune', 'edges', 'more', 'freeze'):
            code, text = worlds.go(f, part); done.append(part)
            if code:
                if part != 'edges' or code != 1:
                    note(f'A stops in {part}', True, text[-300:]); return n, w.kind, dict(found), seen
                break
        parts, notes = rb.load(str(f)); t = notes['target']; res, _, wrong = b_side(rb, parts, notes)
        for x in wrong:
            note(f'B says: {x}', True, '')
        note('T on dev-A', not same(t['aim']['devA'], res['TA']), (t['aim'], res['TA'])); note('T on dev-B', not same(t['aim']['devB'], res['TB']), (t['aim'], res['TB'], t['most_accurate'], res['most_accurate'])); note('W', not same(t['budget'], res['W']), (t['budget'], res['W']))
        if not same(t['budget'], res['W']) or not same(t['aim']['devA'], res['TA']):
            return n, w.kind, dict(found), seen
        e = stage2.records.last_summary(f, 'edges'); before = b_side(rb, {k: v for k, v in parts.items() if k != 'more'}, notes)[0]; plans(rb, 'edges', parts, notes, e['plan'], before, note)
        seen['step 9.6'] += e['plan']['no_race'] is not None; seen['ends in edges'] += done[-1] == 'edges'; seen['next values of ordinary training'] += bool(parts['target']); given = Counter((r['arm'], r['version']) for r in parts['edges'] if r['seed'] == 1)
        for v in ('V1', 'V2', 'V3'):
            seen['versions with next values for CP or R1'] += (('CP', v) in given or ('R1', v) in given)
        if hasattr(rb, 'compare_plan'):                         # what the lead's command would print for these files
            log = []; rb.compare(parts, res, None, notes, rb.DEFAULT, lambda kind, text, ok=None: log.append((text, ok))); seen['lines of the lead\'s command'] += len(log)
            for text, ok in log:
                note(f'the command says DIFFERS: {text.split(" (the two")[0]}', not ok, 'a tie the rules do not break' if '(the two' in text else '')
        if done[-1] == 'edges':
            said = marks.verdict(marks.from_stage2(e['plan'], [])[0])
            if hasattr(rb, 'no_final'):
                end = rb.no_final(res); note('no lower target: words', (said['grouping'], said['speed'], said['one']) != (end['grouping'][0], end['speed'][0], end['word']) or end['speed'][1] not in said['lines'][2], (said['lines'][:3], end)); seen[f'no lower target, speed {said["speed"]}'] += 1
        if done[-1] == 'freeze':
            plan = stage2.records.last_summary(f, 'freeze')['plan']; plans(rb, 'freeze', parts, notes, plan, res, note)
            if as_plan(rb, plan['settings']['CP']) == as_b(res['settings']['CP']) and all(as_plan(rb, plan['settings'][a]) == as_b(b) for a, b in res['settings'].items() if a in plan['settings']) and plan['seeds'] == res['n']:
                for k in range(3):
                    Pretended.world = World(n); finals(rb, Pretended.world, np.random.default_rng([5, n, k]), plan, parts, notes, res, note, seen)
        return n, w.kind, dict(found), seen
    finally:
        shutil.rmtree(folder)


def known(args: tuple) -> tuple[int, dict, Counter]:
    """Choices, ratios, limits and words from the straight lines themselves, without any curve, against both programs."""
    from scipy.stats import t as student
    n, path = args; rb = second(path); w = worlds.Known(n); Pretended.world = w; found, seen = defaultdict(list), Counter(worlds=1); note = lambda name, bad, what='': found[name].append(str(what)) if bad else None; folder = Path(tempfile.mkdtemp(prefix='x11_'))
    try:
        f = worlds.begin(folder, w)
        for part in ('ordinary', 'target', 'tune', 'edges', 'more', 'freeze'):
            code, text = worlds.go(f, part)
            if code:
                note(f'A stops in {part}', part != 'edges', text[-200:]); break
        parts, notes = rb.load(str(f)); res, _, wrong = b_side(rb, parts, notes); note('B says something differs', bool(wrong), wrong); t = notes['target']; T, W = t['aim']['devA'], t['budget']; plan = notes['freeze' if 'freeze' in notes else 'edges']['plan']
        note('T is not 0.897', not same(T, .897), T); have = defaultdict(set)
        for p in ('tune', 'edges', 'more'):
            for r in parts.get(p, ()):
                have[r['arm'], r['version'], r['H'], r['rate'], r['batch'], r['outer'], r['factor']].add(r['seed'])
        score = lambda c, seeds, T=T: min((sum(math.log(w.answer((*c, s), T, W)[a][0]) for s in seeds)/len(seeds), a) for a in range(3)); best = lambda a, v=None, T=T: min((score(c, (1, 2, 3, 4), T), c) for c in have if c[0] == a and v in (None, c[1]) and len(have[c]) == 4); by = 0; close = False
        if w.below['CP'] > 0:                                   # step 9.6 by hand. `close`: within a tenth of the 70% limit the straight line alone does not decide, because long rounds see the crossing late
            by = None
            for x in (.005, .01):
                v = min(('V1', 'V2', 'V3'), key=lambda v: best('CP', v, T-x)[0]); z = [w.answer((*c, s), T-x, W)[k] for a in ('CP', 'R1') for (_, k), c in [best(a, v, T-x)] for s in (1, 2, 3, 4)]; most = max(u for u, _ in z); lost = any(m for _, m in z); close |= not lost and abs(most/(.7*W)-1) < .1
                if by is None and not lost and most <= .7*W:
                    by = x
        seen['too close to the 70% limit for this check' if close else f'lower target {by}'] += 1
        if not close:
            note('step 9.6, A', (plan['no_race'] is not None) != (w.below['CP'] > 0) or plan['target']['lower_by'] != (by or 0), (w.below, by, plan['target'])); note('step 9.6, B', (res['no_race'] is not None) != (w.below['CP'] > 0) or res['lower'] != (by or 0) or res['impossible'] != (by is None), (w.below, by, res['lower'], res['impossible']))
        if by != 0 or w.below['R1'] > 0:                        # an arm that never reaches T ties everywhere: nothing more to compare
            seen['R1 never reaches T'] += by == 0; return n, dict(found), seen
        for a, v in {(c[0], c[1]) for c in have if c[0] in ('CP', 'R1', 'LY')}:
            grid = sorted((score(c, (1,)), str(c)) for c in have if c[:2] == (a, v) and c[2] in (8, 32, 128) and c[3] in (3e-4, 1e-3, 3e-3)); note('which two go on to four seeds', {x[1] for x in grid[:2]} != {str(c) for c in have if c[:2] == (a, v) and c[2] in (8, 32, 128) and c[3] in (3e-4, 1e-3, 3e-3) and len(have[c]) == 4}, (a, v))
        versions = {v: best('CP', v)[0][0] for v in ('V1', 'V2', 'V3')}; mine = min(versions, key=versions.get); note('version, A', plan['version'] != mine); note('version, B', res['version'] != mine); true = {}
        for a in plan['settings']:
            if a != 'OR':
                (x, place), c = best('R1' if a == 'R1b' else a, None if a in ('LS', 'R1b') else mine); true[a] = (c, place); z = plan['settings'][a]; y = as_b(res['settings'][a]); note('setting, A', (z['version'], z['H'], z['rate'], z['batch'], z['outer'], z['factor'], z['average']) != (*c[1:], place), (a, c, z)); note('setting, B', y != (c[1], c[2], rb.near(c[3]), *c[4:], place), (a, c, y))
        if any(k.startswith('setting') for k in found):
            return n, dict(found), seen
        note('is there an R1b', ('R1b' in plan['settings']) != (best('R1')[1][1] != mine)); scale = stage2.Scale(); g = np.random.default_rng([17, n])
        w.pair, spread = .05, float(g.choice([0., .05, .15])); level = float(g.choice([.9, 1., 1.05, 1.1, 1.15, 1.3])); base = {a: sum(w.answer((*c, 1), T, W)[k][0] for _ in (0,))/w.lucks[(*c, 1)] for a, (c, k) in true.items()}; w.final = {a: (base['CP']/base[a]*(1 if a == 'CP' else level), spread, 0.) for a in base if a != 'R1b'}
        todo = stage2.final_runs(plan, scale); lab = stage2.Lab(SimpleNamespace(name='final', folder=None, do=lambda key, act: {'key': key, **act()}), None, scale, tuple({s for _, s in todo}), plan['measuring']); rows = [lab.run(stage2.choice(plan['settings'][a]), s, W, average=plan['settings'][a]['average']) for a, s in todo]
        up = float(g.choice([0., .001, .006])); test = {f'{a} seed {s}': .88+up*(a == 'R1')+.0005*g.normal() for a, s in todo}; said = marks.verdict(*marks.from_stage2(plan, rows, test)); fin = b_side(rb, parts | {'final': rows}, notes | {'score': {'test': test}})[1]; N = plan['seeds']; T_B = .897-.0013*0; shift = lambda a: .0013*(true[a][1]+1); works, fails = True, False
        own = lambda a, s: w.answer((*true[a][0], s), t['aim']['devB']-shift(a), W)[true[a][1]][0]; edge = lambda x: (lambda m, h: (m, m-h, m+h))(sum(x)/N, float(student.ppf(.95, N-1))*float(np.std(x, ddof=1))/N**.5)
        for a in [a for a in ('R1', 'R1b', 'R2') if a in true]:
            r = [math.exp(x) for x in edge([math.log(own(a, s)/own('CP', s)) for s in range(101, 101+N)])]; d = edge([100*(test[f'{a} seed {s}']-test[f'CP seed {s}']) for s in range(101, 101+N)]); x, y = said['numbers']['grouping'][a], fin['table'][a]
            note('ratio and limits, A', not all(same(x[k], v, 1e-6) for k, v in zip(('ratio', 'lower', 'upper'), r)), (a, x, r)); note('ratio and limits, B', not all(same(y[k], v, 1e-6) for k, v in zip(('ratio', 'lower', 'upper'), r)), (a, y, r)); works &= round(r[0], 7) >= 1.1 and round(r[1], 7) > 1 and d[2] < .3; fails |= round(r[2], 7) < 1.1
        word = 'WORKS' if works else 'FAILS' if fails else 'UNCLEAR'; seen[f'grouping {word}'] += 1; note('grouping word, A', said['grouping'] != word, (said['grouping'], word)); note('grouping word, B', fin['grouping'][0] != word, (fin['grouping'], word)); return n, dict(found), seen
    finally:
        shutil.rmtree(folder)


def races(count: int, path: str) -> dict:
    """The speed question: seconds of CP, OR, DP and LS on 20 seeds, with ties at the limits, misses, a version that is not proven, and a stopped race."""
    rb = second(path); found, words = defaultdict(list), Counter()
    for n in range(count):
        g = np.random.default_rng([3, n]); exact = n % 5 == 0; spread = 0. if exact else float(g.choice([.02, .1, .3])); level = {a: float(g.choice([1., 1.05, 1.1, 1.15, 1.4])) for a in ('OR', 'DP', 'LS')} | {'CP': 1.}; few = {a: float(g.choice([0, 0, .1, .15])) for a in level}; gap = float(g.choice([0, .002, .003, .006, -.003]))
        arms = {a: [{'seed': s, 'work': 60. if (m := g.random() < few[a]) else 20.*level[a]*math.exp(spread*g.normal()), 'missed': bool(m), 'broken': False, 'test': .88+(gap if a == 'OR' else 0)+(0. if exact else .001*g.normal()), 'free': 1., 'after_start': 1., 'measured': [], 'floor': None} for s in range(101, 121)] for a in level}
        r = marks.rule(arms, race=True); proven, stopped, trouble = g.random() < .8, g.random() < .05, g.random() < .05; a = marks.speed_word(False, True, False, proven, 'WORKS', stopped, trouble, r['works'], r['fails'])
        get = lambda key: {x: {q['seed']: q[key] for q in rows} for x, rows in arms.items()}; more = {'proven': proven} if 'proven' in rb.speed_word.__code__.co_varnames else {}
        b = rb.speed_word('WORKS', None, get('work'), get('missed'), get('test'), finished=not stopped, broken_rule='x' if trouble else None, **more)[0]; words[a] += 1
        if a != b:
            found[f'race: A {a}, B {b}'+(', version not proven' if not proven else '')].append((n, level, gap))
        for x, y in ((x, y) for x in ('WORKS', 'FAILS', 'UNCLEAR', marks.STOPPED) for y in ('WORKS', 'FAILS', 'UNCLEAR', marks.STOPPED, 'not tested')):
            if marks.one_word(x, y) != rb.one_word(x, y):
                found[f'one word of {x} and {y}'].append(n)
    print(f'{count} races, words of A: {dict(words)}'); return found


def found_example(act, where: dict, path: str) -> str:
    n = min(min(v) for v in where.values()); return f'world {n}: '+' | '.join(f'{k}: {v[0][:500]}' for k, v in act((n, path))[-2].items())


def main(argc: int, *argv: str) -> int:
    if argc < 3 or argv[1] not in ('worlds', 'one', 'race', 'known'):
        print(__doc__); return 2
    path = lambda k: argv[k] if argc > k else str(HERE/'rebuild.py')
    if argv[1] == 'race':
        found = races(int(argv[2]), path(3))
        for k, v in found.items():
            print(f'  {len(v):4d}  {k}   for example {v[0]}')
        return int(bool(found))
    if argv[1] == 'one' and argv[2].startswith('k'):
        print(*(f'{k}: {v[:3]}' for k, v in known((int(argv[2][1:]), path(3)))[1].items()), sep='\n'); return 0
    if argv[1] == 'one':
        n, kind, found, seen = world((int(argv[2]), path(3))); print(n, kind, dict(seen))
        for k, v in found.items():
            print(f'\n{k} ({len(v)})', *map(str, v[:4]), sep='\n   ')
        return 0
    count, where, seen = Counter(), defaultdict(list), Counter(); easy = argv[1] == 'known'
    with multiprocessing.Pool(max(1, os.cpu_count()-2)) as pool:
        for n, *_, found, s in pool.imap_unordered(known if easy else world, [(n, path(3 if easy else 4)) for n in range(*((int(argv[2]),) if easy else (int(argv[2]), int(argv[3]))))]):
            seen += s
            for k, v in found.items():
                count[k] += len(v); where[k].append(n)
    print(', '.join(f'{k} {v}' for k, v in sorted(seen.items())), '\n\ndifferences: kind | worlds | cases | first worlds')
    for k, c in count.most_common():
        print(f'  {k} | {len(where[k])} | {c} | {sorted(where[k])[:6]}')
    if easy and count:
        print(found_example(known, where, path(3)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
