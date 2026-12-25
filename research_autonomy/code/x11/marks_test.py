"""Self test of marks.py on made-up numbers; nothing is trained and no image is read.
usage: python marks_test.py all | text words cases race hand seen edges lines rows
       python marks_test.py faults        puts known faults into copies of marks.py, two at a time, and asks whether these checks (all but "seen") notice them (about 3 minutes)
  text   every fixed sentence stands word for word in SPEC.md or AMENDMENT_1.md
  words  truth tables: every combination of the conditions against tables written from the text of section 12
  cases  grouping, end to end: runs made for every mixture of outcomes; words and the exact set of fixed sentences against a second reading of the text
  race   the same for speed and the one word
  hand   limits, ratios, guard and number of seeds against numbers worked out by hand
  seen   simulation: the table "What can be seen" of section 11
  edges  exactly 1.10, exactly 10% misses, runs that broke down, all runs missed, nan, missing runs
  lines  every printed number stands under its own name
  rows   the row format of stage2.py"""
import itertools
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import marks
from checks import tell
from marks import STOPPED, against, rule, verdict
from stage1 import NOT_SHOWN, not_tested

SPEC = Path(__file__).resolve().parents[2]/'experiments/X11_multilevel'
FIXED = {'both work': marks.BOTH_WORK, 'layers better': marks.LAYERS_BETTER, 'grouping fails': marks.GROUPING_FAILS, 'too even': marks.TOO_EVEN, 'less disturbed': marks.LESS_DISTURBED, 'used up': marks.USED_UP, 'other version': marks.NOT_ON_NEW_SEEDS, 'planted': marks.PLANTED,
         'not measured': marks.NOT_MEASURED, 'not faster': marks.NOT_FASTER, 'undecided': marks.UNDECIDED, 'hint': marks.HINT, 'no reach': marks.NO_REACH+'"', 'no reach, no measure': marks.NO_REACH_NO_MEASURE, 'partners matter': marks.PARTNERS[1], 'partners not shown': NOT_SHOWN, 'lost': marks.LOST,
         'cut step': marks.CUT_STEP, 'leaders repaired': 'the leaders repaired the random groups', 'clock': 'The clock shows', 'worse accuracy': 'shown to be worse', 'dropped': 'was not tested, because'}


def grid(text: str) -> list:
    """A table written as text: columns | word. y yes, n no, . either."""
    return [(row.rsplit('|', 1)[0].replace('|', ' ').split(), row.rsplit('|', 1)[1].strip()) for row in text.strip().splitlines()]


def look_up(table: list, case: tuple) -> str:
    """The word of the one row that fits. The rows are written so that they exclude each other; none or two is a fault of the table."""
    fit = [word for cells, word in table if all(c in ('.', x) for c, x in zip(cells, case, strict=True))]
    if len(fit) != 1:
        raise ValueError(f'{len(fit)} rows fit {case}')
    return fit[0]


# ---- the text

def check_text() -> None:
    if not SPEC.exists():
        print('check text: NOT DONE, SPEC.md is not here'); return
    plain = lambda t: re.sub(r'\s+', ' ', t.replace('*', '')); spec, amendment = (plain((SPEC/f).read_text()) for f in ('SPEC.md', 'AMENDMENT_1.md')); wrong = []
    for source, sentences in ((spec, [marks.BOTH_WORK, marks.LAYERS_BETTER, marks.GROUPING_FAILS, marks.TOO_EVEN, marks.LESS_DISTURBED, marks.USED_UP, marks.NOT_ON_NEW_SEEDS, marks.NOT_MEASURED, marks.NOT_FASTER, marks.UNDECIDED+'..."', marks.HINT, marks.NO_REACH, marks.NO_REACH_NO_MEASURE, marks.ONLY_THESE, STOPPED,
                                      not_tested('...'), marks.GROUPING_TROUBLE['checks'], marks.GROUPING_TROUBLE['coupling']]), (amendment, [NOT_SHOWN, marks.LOST, '...'.join(marks.PARTNERS), marks.CUT_STEP, 'ran away in coupling and random groups alike and was replaced before any real image was used'])):
        wrong += [s for s in sentences if plain(s) not in source]
    if wrong:
        print('  ', wrong)
    tell('text', [('fixed sentences that are not in the text', len(wrong), 0, 'below'), ('history of the first formula told in its words', int('ran away in coupling and random groups alike and was replaced before any real image was used' in marks.FIRST_FORMULA), 1, 'above')])


# ---- (1) truth tables, written from section 12 (with A5), not from the code

GROUPING = grid('''
y . . . . | . . | . . . | stopped, not finished
n y . . . | . . | . . . | UNCLEAR
n n y . . | . . | . . . | UNCLEAR
n n n y . | . . | . . . | UNCLEAR
n n n n y | . . | . . . | UNCLEAR
n n n n n | y . | . . . | WORKS
n n n n n | n n | . . . | UNCLEAR
n n n n n | n y | n . . | UNCLEAR
n n n n n | n y | y y . | UNCLEAR
n n n n n | n y | y n y | UNCLEAR
n n n n n | n y | y n n | FAILS''')         # stopped, a check failed, four GPUs disagree, nothing measurable, no lower target | WORKS rule, FAILS rule | halves agreed, a measurement left out, went on under A5
SPEED = grid('''
y | y n n | . | . . . . | . . | FAILS
y | n . . | . | . . . . | . . | UNCLEAR
y | y y . | . | . . . . | . . | UNCLEAR
y | y n y | . | . . . . | . . | UNCLEAR
n | . . . | n | . . . . | . . | not tested
n | . . . | y | y . . . | . . | stopped, not finished
n | . . . | y | n y . . | . . | UNCLEAR
n | . . . | y | n n y . | . . | UNCLEAR
n | . . . | y | n n n y | . . | UNCLEAR
n | . . . | y | n n n n | y . | WORKS
n | . . n | y | n n n n | n y | FAILS
n | . . y | y | n n n n | n y | UNCLEAR
n | . . . | y | n n n n | n n | UNCLEAR''')   # CP misses T in every version | halves agreed, left out, went on under A5 (development runs) | grouping WORKS | stopped, no node, disagreement, drift twice | WORKS rule, FAILS rule
ONE = {'WORKS': dict(WORKS='WORKS', FAILS='FAILS', UNCLEAR='UNCLEAR', stopped=STOPPED, untested='WORKS'), 'FAILS': dict(WORKS='FAILS', FAILS='FAILS', UNCLEAR='FAILS', stopped=STOPPED, untested='FAILS'),
       'UNCLEAR': dict(WORKS='UNCLEAR', FAILS='FAILS', UNCLEAR='UNCLEAR', stopped=STOPPED, untested='UNCLEAR'), STOPPED: dict(WORKS=STOPPED, FAILS=STOPPED, UNCLEAR=STOPPED, stopped=STOPPED, untested=STOPPED)}
SHORT = {'stopped': STOPPED, 'untested': 'not tested'}


def check_words() -> None:
    wrong = [0, 0, 0]; yes = lambda c: 'ny'[c]
    for c in itertools.product((False, True), repeat=10):
        stopped, *trouble, works, fails, agreed, left, a5 = c; wrong[0] += marks.grouping_word(stopped, any(trouble), works, fails, agreed, left, not a5) != look_up(GROUPING, tuple(map(yes, c)))
    for word in ('WORKS', 'FAILS', 'UNCLEAR', STOPPED):
        for c in itertools.product((False, True), repeat=10):
            gone, agreed, left, a5, stopped, *trouble, works, fails = c; case = (*map(yes, c[:4]), yes(word == 'WORKS'), *map(yes, c[4:]))
            wrong[1] += marks.speed_word(gone, agreed, left, not a5, word, stopped, any(trouble), works, fails) != look_up(SPEED, case)
    wrong[2] = sum(marks.one_word(g, SHORT.get(s, s)) != want for g, row in ONE.items() for s, want in row.items())
    tell('words, 1,024 + 4,096 + 20 combinations', [(f'wrong {k}', v, 0, 'below') for k, v in zip(('grouping', 'speed', 'one word'), wrong)])


# ---- made-up runs

def arm(ratio: float = 1., spread: float = 0., gap: float = 0., gap_spread: float = 0., misses: int = 0, broken: int = 0, n: int = 20, free: float = None, measured: list = (), late: float = None) -> list:
    """Runs with exactly this ratio to a run of 1,000 u, half of the seeds above and half below it. gap: test accuracy above .89, in points."""
    side = [(-1)**i for i in range(n)]
    return [{'seed': 101+i, 'work': 1000*ratio*math.exp(spread*s), 'missed': i < misses, 'broken': i < broken, 'test': .89+(gap+gap_spread*s)/100, 'free': 1000*(free or ratio)*math.exp(spread*s), 'after_start': 1000*(late or ratio)-100, 'measured': list(measured), 'floor': None} for i, s in enumerate(side)]


def halves(agree: bool = True, left_out: bool = False) -> list:
    return [{'point': 1, 'own': .5, 'other': .45, 'left_out': False}, {'point': 2, 'own': .5, 'other': .45 if agree else .3, 'left_out': False}]+[{'point': 3, 'left_out': True}]*left_out


def in_tuning(agree: bool = True, left_out: int = 0, proven: bool = True, broken: int = 0) -> dict:
    """The development runs of coupling groups in step 9.6."""
    return {'agree': agree, 'left_out': left_out, 'proven': proven, 'broken': broken, 'runs': 12}


def tuning(**other) -> dict:
    return {'version': 'V2', 'R1b': False, 'seeds': 20, 'lower': 0, 'missed_everywhere': False, 'proven': True, 'versions': {'V1': {'ratio': 1.02, 'missed_CP': 0, 'missed_R1': 1}, 'V2': {'ratio': 1.2, 'missed_CP': 0, 'missed_R1': 0}, 'V3': {'ratio': .97, 'missed_CP': 1, 'missed_R1': 0}}, 'halves': None, 'untried': [], **other}


def stage4(R1: dict, R2: dict, R1b: dict = None, CP: dict = {}, **other) -> dict:
    return {'CP': arm(**{'measured': halves(), **CP}), 'R1': arm(**R1), 'R2': arm(**R2), **({'R1b': arm(**R1b)} if R1b else {}), 'LY': arm(2.), 'OR': arm(.8), 'LS': arm(.9), 'CP0': arm(1.5), 'R0': arm(1.5), **other}


def found(v: dict) -> set:
    return {k for k, s in FIXED.items() if any(s in line for line in v['lines'])}


# ---- (1) again, end to end: numbers -> rules -> words -> sentences

RANDOM = {                  # what the numbers of one random arm say, in the words of the rules: at least 10% with lower limit above 1? | accuracy not worse? | a 10% advantage ruled out? | does that arm miss in at most 10%?
    'beaten': (dict(ratio=1.2, spread=.1), True, True, False, True), 'beaten, accuracy worse': (dict(ratio=1.2, spread=.1, gap=.25, gap_spread=.2), True, False, False, True), 'small gain': (dict(ratio=1.07, spread=.1), False, True, False, True),
    'scattered': (dict(ratio=1.15, spread=.5), False, True, False, True), 'even': (dict(ratio=1., spread=.1), False, True, True, True), 'even, misses often': (dict(ratio=1., spread=.1, misses=3), False, True, True, False)}


def expected(gain: bool, small: bool, *seen) -> tuple[bool, bool, bool]:
    """(work part, WORKS rule, FAILS rule) of question 1 from the labels above. small: CP misses in at most 10% of the seeds."""
    return gain and small, gain and small and all(s[1] for s in seen), any(s[2] and s[3] for s in seen)


def check_cases() -> None:
    wrong, cases, words = [], 0, {}
    for a, b, c in itertools.product(RANDOM, RANDOM, (None, 'beaten', 'even', 'beaten, accuracy worse')):
        seen = [RANDOM[k][1:] for k in (a, b, c) if k]; gain = all(s[0] for s in seen)
        for i, (misses, agreed, left, proven) in enumerate(itertools.product((2, 3), (True, False), (False, True), (True, False))):
            pick = random.Random(f'{a}{b}{c}{i}').random; on_work, works, fails = expected(gain, misses < 3, *seen); gone, low = ((False, 0), (True, .5), (True, 1.))[int(3*pick())]; version = ('V1', 'V2', 'V3')[int(3*pick())]; partners = ('matter', 'do not show', 'not run')[int(3*pick())]; other = pick() < .5; repaired = pick() < .5; dear = pick() < .5; dev = pick() < .5
            final = stage4(RANDOM[a][0], RANDOM[b][0], RANDOM[c][0] if c else None, CP=dict(misses=misses, measured=halves(agreed, left), free=.7 if dear else None), R0=arm(1.8 if repaired else 1.5), OR=arm(.8, gap=-.4 if other else .1, gap_spread=.1), **({'RI': arm(1.15 if partners == 'matter' else 1.01, spread=.1)} if partners != 'not run' else {}))
            ratios = {'V1': 1.02, 'V2': 1.02, 'V3': 1.02, version: 1.3} | ({'V1' if version == 'V3' else 'V3': 1.10} if other else {}); v = verdict(tuning(version=version, R1b=c is not None, missed_everywhere=gone, lower=low, proven=proven, versions={k: {'ratio': x, 'missed_CP': 0, 'missed_R1': 0} for k, x in ratios.items()}, halves=in_tuning(dev, proven=proven) if gone else None), final)
            yes = lambda x: 'ny'[bool(x)]; g = look_up(GROUPING, (*'nnnnn', yes(works), yes(fails), yes(agreed), yes(left), yes(not proven))); s = look_up(SPEED, (yes(gone), yes(dev), 'n', yes(not proven), yes(g == 'WORKS'), *'nnnn', 'n', 'n')) if gone or g != 'WORKS' else None; words[g] = words.get(g, 0)+1
            want = {k for k, rule in {
                'partners matter': on_work and partners == 'matter', 'partners not shown': on_work and partners != 'matter',                   # A4
                'lost': fails and (not agreed or left or not proven),                                                                       # A5
                'undecided': g == 'UNCLEAR', 'grouping fails': g == 'FAILS', 'planted': g == 'FAILS', 'other version': g == 'FAILS' and other,       # section 12
                'used up': g == 'FAILS' and dear and misses < 3 and all(s[1] for s in seen),       # dear: CP needs 700 u without measuring, so every arm is beaten, the scattered one too (lower limit 1.35)
                'not measured': not agreed, 'cut step': on_work and version != 'V1',                                                          # section 12; A3
                'leaders repaired': repaired and not RANDOM[a][1], 'hint': other,
                'no reach': gone and s == 'FAILS', 'no reach, no measure': gone and s == 'UNCLEAR', 'not faster': g == 'WORKS' and s == 'FAILS'}.items() if rule}
            cases += 1; one = s and ONE[g][{'not tested': 'untested'}.get(s, s)]
            if (v['grouping'], v['speed'], v['one'], v['on_work']) != (g, s, one, on_work) or found(v) != want or not v['lines'][0].startswith(f'THE ONE WORD: {one or "not yet"} | grouping: {g}') or (low and f'{low:g} points below T' not in v['lines'][0]):
                wrong.append((a, b, c, misses, agreed, left, proven, gone, v['grouping'], v['speed'], v['one'], (g, s, one), found(v) ^ want))
    print('  ', cases, 'cases, words of grouping:', words); report(wrong)
    tell('cases', [('wrong', len(wrong), 0, 'below'), ('fewest cases of one word', min(words.get(k, 0) for k in ('WORKS', 'FAILS', 'UNCLEAR')), 10, 'above')]); check_mechanism()


def report(wrong: list) -> None:
    for w in wrong[:5]:
        print('  ', w)


def check_mechanism() -> None:
    """The sentences that hang on Stage 1b. As delivered (not resolved, clumpiness 2.12 and 2.24) none can come; with other facts put in by hand they come exactly where section 12 says."""
    lost = stage4(dict(ratio=1.), dict(ratio=1.)); wrong = []; kept = marks.MECHANISM, marks.CLUMPINESS
    try:
        for mechanism, clumps, agreed in itertools.product(('not resolved', 'PRESENT', 'ABSENT', None), (2.12, 1.1, 1.05), (True, False)):
            if mechanism:
                marks.MECHANISM, marks.CLUMPINESS = mechanism, {'block': clumps, 'move': 2.24}
            else:
                marks.MECHANISM, marks.CLUMPINESS = kept
            v = verdict(tuning(), {**lost, 'CP': arm(measured=halves(agreed))}); want = {k for k, rule in {'too even': mechanism == 'ABSENT' or clumps < 1.1, 'less disturbed': mechanism == 'PRESENT'}.items() if rule and agreed and mechanism}      # None: as delivered
            wrong += [(mechanism, clumps, agreed, found(v))] if found(v) & {'too even', 'less disturbed'} != want else []
    finally:
        marks.MECHANISM, marks.CLUMPINESS = kept
    report(wrong); tell('mechanism', [('wrong', len(wrong), 0, 'below'), ('delivered as "not resolved"', int(marks.MECHANISM == 'not resolved'), 1, 'above')])


# ---- (1) again for the race

RIVAL = {'beaten': (dict(ratio=1.2, spread=.1), True, False, True), 'small gain': (dict(ratio=1.07, spread=.1), False, False, True), 'even': (dict(ratio=1., spread=.1), False, True, True), 'even, misses often': (dict(ratio=1., spread=.1, misses=3), False, True, False)}       # at least 10% and lower limit above 1 | ruled out | misses at most 2
ACCURACY = {'as good': (dict(gap=0., gap_spread=.1), True, False), 'open': (dict(gap=.3, gap_spread=.2), False, False), 'shown worse': (dict(gap=.5, gap_spread=.1), False, True)}     # test accuracy of OR against CP: not worse? | shown to be worse by more than 0.3?


def check_race() -> None:
    wrong, cases, words = [], 0, {}; won = lambda **k: stage4(dict(ratio=1.2), dict(ratio=1.2), CP=dict(measured=halves()), RI=arm(1.15), **k)
    for a, b, c, acc in itertools.product(RIVAL, RIVAL, RIVAL, ACCURACY):
        for misses, layers, end in itertools.product((0, 2, 3), (True, False), (None, 'stopped', 'node', 'drift')):
            pick = random.Random(f'{a}{b}{c}{acc}{misses}{layers}{end}').random; stopped, trouble, dear, proven = end == 'stopped', (end,) if end in ('node', 'drift') else (), pick() < .5, pick() < .7
            race = {'CP': arm(misses=misses, free=.8 if dear else None), 'OR': arm(**RIVAL[a][0], **ACCURACY[acc][0]), 'DP': arm(**RIVAL[b][0], gap=2.), 'LS': arm(**RIVAL[c][0], gap=2.)}; v = verdict(tuning(proven=proven), won(LY=arm(.95 if layers else 1.3)), race, race_stopped=stopped, race_trouble=trouble); cases += 1
            seen = [RIVAL[k][1:] for k in (a, b, c)]; small = misses <= 2; good, worse = ACCURACY[acc][1:]; works = small and good and all(s[0] for s in seen); fails = any(s[1] and s[2] for s in seen) or worse; yes = lambda x: 'ny'[bool(x)]
            s = look_up(SPEED, (*'nnn', yes(not proven), 'y', yes(stopped), yes('node' in trouble), 'n', yes('drift' in trouble), yes(works), yes(fails))); one = ONE['WORKS'][{STOPPED: 'stopped'}.get(s, s)]; words[s] = words.get(s, 0)+1; ran = not stopped and not trouble
            want = {'partners matter', 'cut step', *(k for k, rule in {'both work': one == 'WORKS', 'layers better': one == 'WORKS' and layers, 'undecided': s == 'UNCLEAR', 'not faster': s == 'FAILS', 'worse accuracy': s == 'FAILS' and worse, 'clock': s == 'FAILS' and dear and small and good}.items() if rule)}      # 1/.8 = 25% more for every rival: with that much every one is beaten
            if (v['grouping'], v['speed'], v['one']) != ('WORKS', s, one) or found(v) != want or ran != (v['numbers']['speed'] is not None) or (marks.NOT_PROVEN in v['lines'][2]) != (ran and fails and not works and not proven) or 'because .' in v['lines'][2]:
                wrong.append((a, b, c, acc, misses, stopped, trouble, v['speed'], v['one'], (s, one), found(v) ^ want))
    due = verdict(tuning(), won()); ended = verdict(tuning(), stopped=True); lost = verdict(tuning(), stage4({}, dict(ratio=1.2))); apart = verdict(tuning(), won(), race_trouble=('parallel',)); none = verdict(tuning(missed_everywhere=True, halves=in_tuning())); check = verdict(tuning(), trouble=('checks',)); both = verdict(tuning(missed_everywhere=True, halves=in_tuning()), stopped=True)
    single = {'race due': (due['grouping'], due['speed'], due['one']) == ('WORKS', None, None), 'stopped': (ended['grouping'], ended['speed'], ended['one']) == (STOPPED, 'not tested', STOPPED), 'not tested': (lost['grouping'], lost['speed'], lost['one']) == ('FAILS', 'not tested', 'FAILS'),
              'four GPUs disagree': (apart['grouping'], apart['speed'], apart['one']) == ('UNCLEAR', 'not tested', 'UNCLEAR'), 'no lower target': (none['grouping'], none['speed'], none['one']) == ('UNCLEAR', 'FAILS', 'FAILS') and marks.GROUPING_TROUBLE['lower'] in none['lines'][1],
              'check failed': (check['grouping'], check['speed'], check['one']) == ('UNCLEAR', 'not tested', 'UNCLEAR') and 'our implementation did not pass its own checks' in check['lines'][1], 'stopped after 9.6': (both['grouping'], both['speed'], both['one']) == (STOPPED, 'FAILS', STOPPED)}
    print('  ', cases, 'cases, words of speed:', words, *(k for k, ok in single.items() if not ok)); report(wrong)
    tell('race', [('wrong', len(wrong), 0, 'below'), ('fewest cases of one word', min(words.get(k, 0) for k in ('WORKS', 'FAILS', 'UNCLEAR', STOPPED)), 4, 'above'), ('single cases wrong', sum(not ok for ok in single.values()), 0, 'below')])


# ---- (2) by hand

def check_hand() -> None:
    """20 seeds, half at m + a and half at m - a: spread = a sqrt(20/19), so the limits are m -+ 1.7291 a/sqrt(19) = m -+ .39669 a (t(.95, 19) = 1.7291 from a printed table).
    Work: ln ratio .2 -+ .1: ratio e^.2 = 1.22140, limits e^.160331 = 1.17390 and e^.239669 = 1.27083. Accuracy: gap .2 -+ .2 points: upper limit .27934, allowed; .23 -+ .2: .30934, not allowed; .4 -+ .2: lower limit .32066, shown to be worse.
    5 seeds (t = 2.1318), ln ratios 0, .1, .2, .3, .4: spread .158114, limits .2 -+ .150743: 1.05049 and 1.42012."""
    x = against(arm(math.exp(.2), .1, gap=.2, gap_spread=.2), arm()); five = lambda f: [{'seed': i, 'work': f(i), 'missed': False, 'broken': False, 'test': .9} for i in range(5)]; y = against(five(lambda i: 500*math.exp(.1*i)), five(lambda i: 500.))
    limit = lambda gap: against(arm(gap=gap, gap_spread=.2), arm()); off = lambda pairs: max(abs(a-b) for a, b in pairs)
    guard = [rule({'CP': arm(), 'R1': arm(1.2, gap=g, gap_spread=.2), 'R2': arm(1.2)})['works'] for g in (.2, .23)]; worse = [rule({'CP': arm(), 'OR': arm(1.2, gap=g, gap_spread=.2), 'DP': arm(1.2), 'LS': arm(1.2)}, race=True)['fails'] for g in (.37, .4)]
    # section 11: n = (1.73 sqrt(2) spread / .06)^2. Four seeds at -+a have the spread a sqrt(4/3): a = .1299038 gives .15 -> 37.41 -> 38; a = .0866025 gives .10 -> 16.6 -> 20; a = .1732051 gives .2 -> 66.5 -> 40; .10 and .15 pooled: .127475 -> 27.02 -> 28
    four = lambda a, m=0: [{'work': 900*math.exp(a*(-1)**i), 'missed': i < m} for i in range(4)]; n = [marks.seeds_needed(s) for s in ([four(.1299038)], [four(.0866025)], [four(.1732051)], [four(.1299038), four(.0866025)], [four(.0866025), four(.3, 1)], [four(.0866025, 1)], [])]
    print('   guard', guard, 'worse', worse, 'seeds', n)
    tell('hand', [('work, 20 seeds', off([(x['ratio'], 1.22140), (x['lower'], 1.17390), (x['upper'], 1.27083)]), 1e-5, 'below'), ('5 seeds', off([(y['ratio'], 1.22140), (y['lower'], 1.05049), (y['upper'], 1.42012)]), 1e-5, 'below'),
                  ('accuracy, points', off([(x['gap'], .2), (x['gap_upper'], .27934), (limit(.23)['gap_upper'], .30934), (limit(.4)['gap_lower'], .32066)]), 1e-5, 'below'),
                  ('wrong rules', (guard != [True, False])+(worse != [False, True])+(n != [38, 20, 40, 28, 20, 40, 40]), 0, 'below')])


# ---- (3) the table of section 11

SEEN = {(1.00, .15): (0, 95), (1.10, .15): (34, 9), (1.20, .15): (99, 0), (1.30, .15): (100, 0), (1.00, .25): (1, 67), (1.10, .25): (30, 9), (1.20, .25): (86, 0), (1.30, .25): (100, 0)}      # gap, spread: WORKS, FAILS in %
SEEN_WITH_R1b = {(1.20, .15): 98, (1.20, .25): 82}


def check_seen(draws: int = 4000) -> None:
    """The model behind the table is not written there. Taken: ln(rival / CP) has the given spread, half of its variance comes from CP, which all random arms share. The table has 4,000 draws too and is rounded to 1%: allowed are 4 standard errors of a difference of two such shares, plus half a percent."""
    g = np.random.default_rng(11); worst = 0.; line = []
    for (gap, spread), want in [*SEEN.items(), *((k, (v,)) for k, v in SEEN_WITH_R1b.items())]:
        arms = 2 if len(want) == 2 else 3; hits = np.zeros(2)
        for _ in range(draws):
            y = g.normal(0, spread/2**.5, (arms+1, 20)); runs = [[{'seed': i, 'work': float(w), 'missed': False, 'broken': False, 'test': .9} for i, w in enumerate(np.exp(row))] for row in y+np.array([0]+[math.log(gap)]*arms)[:, None]]
            r = rule(dict(zip(('CP', 'R1', 'R2', 'R1b'), runs))); hits += r['works'], r['fails']
        share = hits/draws; line.append(f'{gap:.2f}/{spread}{" with R1b" if arms == 3 else ""}: {100*share[0]:.1f} {100*share[1]:.1f} (table {" ".join(map(str, want))})')
        for s, w in zip(share, want):
            p = min(max(w/100, .005), .995); worst = max(worst, (abs(s-w/100)-.005)/(p*(1-p)*2/draws)**.5)
    print('   WORKS and FAILS in %:', '; '.join(line)); tell('seen', [('largest gap beyond rounding, in standard errors', worst, 4, 'below')])


# ---- (4) edges

def check_edges() -> None:
    nan, wrong = math.nan, []; one = lambda R1, R2=None, CP={}, n=20: rule({'CP': arm(n=n, **CP), 'R1': arm(n=n, **R1), 'R2': arm(n=n, **(R2 or R1))}); is_ = lambda what, r, works, fails: wrong.append((what, r['works'], r['fails'])) if (r['works'], r['fails']) != (works, fails) else None
    is_('ratio exactly 1.10', one(dict(ratio=1.10)), True, False); is_('a hair below 1.10', one(dict(ratio=1.0999)), False, True); is_('lower limit exactly 1.00', one(dict(ratio=1.)), False, True)
    is_('ratio 1.10, scattered', one(dict(ratio=1.10, spread=.05)), True, False); is_('lower limit 0.999', one(dict(ratio=1.2, spread=.4621)), False, False); is_('lower limit 1.001', one(dict(ratio=1.2, spread=.4571)), True, False)       # ln 1.2 = .182322; .39669 x .4621 = .183311, .39669 x .4571 = .181327
    for k in range(30):                                          # exactly 1.10 on every seed, but the work differs from seed to seed: rounding of the computer may not decide
        own = [r | {'work': 900+(k*37+i*i*13) % 700} for i, r in enumerate(arm())]; is_('1.10 at any work', rule({'CP': own, 'R1': [r | {'work': 1.1*r['work']} for r in own], 'R2': [r | {'work': r['work']*11/10} for r in own]}), True, False)
    is_('one arm at 1.0999', one(dict(ratio=1.3), dict(ratio=1.0999)), False, True)
    for n, most in ((20, 2), (21, 2), (29, 2), (30, 3), (39, 3), (40, 4)):       # 10%, rounded down
        is_(f'CP misses {most} of {n}', one(dict(ratio=1.2), CP=dict(misses=most), n=n), True, False); is_(f'CP misses {most+1} of {n}', one(dict(ratio=1.2), CP=dict(misses=most+1), n=n), False, False)
        is_(f'rivals miss {most} of {n}', one(dict(ratio=1., misses=most), n=n), False, True); is_(f'rivals miss {most+1} of {n}', one(dict(ratio=1., misses=most+1), n=n), False, False)
    is_('all runs of all arms missed', one(dict(ratio=1., misses=20), CP=dict(misses=20)), False, False); is_('CP missed all, rivals none', one(dict(ratio=.3), CP=dict(misses=20)), False, True); is_('rivals missed all', one(dict(ratio=4., misses=20)), True, False)
    is_('accuracy gap exactly 0.3', one(dict(ratio=1.2, gap=.3)), False, False); is_('accuracy unknown', one(dict(ratio=1.2, gap=nan)), False, False)
    broken = arm(1.2); broken[3]['work'] = nan; is_('nan in the work of one run', rule({'CP': arm(), 'R1': broken, 'R2': arm(1.2)}), False, False); is_('nan in one arm, the other even', rule({'CP': arm(), 'R1': broken, 'R2': arm(1.)}), False, True)
    # halves: one seed without a number bars FAILS, a run that broke down while measuring does not (it has no entry)
    even = stage4({}, {}); hole = [dict(r) for r in even['CP']]; hole[0]['measured'] = [{'point': 1, 'own': nan, 'other': nan, 'left_out': False}, halves()[1]]; gone = [dict(r) for r in even['CP']]; gone[0] |= {'measured': halves()[:1], 'broken': True, 'missed': True, 'work': 4000}
    flat = [{'point': 1, 'own': .09, 'other': -.02, 'left_out': False}]; limit = [{'point': 1, 'own': .5, 'other': .4, 'left_out': False}]; below = [{'point': 1, 'own': .5, 'other': .399, 'left_out': False}]
    for what, cp, want in (('nan in one half', hole, 'UNCLEAR'), ('one run broke down', gone, 'FAILS'), ('nothing measured', arm(), 'UNCLEAR'), ('measured and flat', arm(measured=flat), 'FAILS'), ('exactly 0.8', arm(measured=limit), 'FAILS'), ('just below 0.8', arm(measured=below), 'UNCLEAR')):
        v = verdict(tuning(), {**even, 'CP': cp}); wrong += [(what, v['grouping'])] if v['grouping'] != want or (want == 'UNCLEAR') != (marks.LOST in v['lines'][1]) or (what == 'one run broke down') != ('Runs that broke down: CP 1' in v['lines'][1]) else []
    # runs that broke down in coupling groups: where nobody has a number, nothing was shown (UNCLEAR); if one run got further, it decides
    lost = {'missed': True, 'work': 4000}; full = halves()+[{'point': p, 'own': .5, 'other': .45, 'left_out': False} for p in (3, 4)]; end, on = lost | {'broken': True, 'measured': halves()[:1]}, lost | {'measured': full}; long = lost | {'measured': [full[0], *full[2:]]}
    for what, rows, want in (('all broke down at the second measurement', [end]*20, 'UNCLEAR'), ('19 of 20 broke down there', [end]*19+[on], 'FAILS'), ('all missed, all measured', [on]*20, 'FAILS'), ('two points in one long round', [long]*20, 'FAILS'), ('all broke down before the first', [end | {'measured': []}]*20, 'UNCLEAR')):
        v = verdict(tuning(), {**even, 'CP': [a | b for a, b in zip(arm(), rows)]}); wrong += [(what, v['grouping'])] if v['grouping'] != want or (want == 'UNCLEAR') != (marks.LOST in v['lines'][1]) else []
    all_nan = verdict(tuning(), {k: arm(nan, gap=nan) for k in marks.FINAL}); wrong += [('everything nan', all_nan['one'])] if (all_nan['grouping'], all_nan['speed'], all_nan['one']) != ('UNCLEAR', 'not tested', 'UNCLEAR') else []
    # refusals: a mark is never made from less than all runs
    twice = [*arm(1.2)[:19], arm(1.2)[0]]; good = stage4(dict(ratio=1.2), dict(ratio=1.2)); without = {k: x for k, x in good.items() if k != 'R2'}; race = {'CP': arm(), 'OR': arm(1.2), 'DP': arm(1.2), 'LS': arm(1.2)}
    for what, act in {'no R2': lambda: verdict(tuning(), without), 'R1b missing': lambda: verdict(tuning(R1b=True), good), 'R1b not expected': lambda: verdict(tuning(), {**good, 'R1b': arm()}), '19 seeds': lambda: verdict(tuning(), {**good, 'R1': arm(1.2, n=19)}), 'a seed twice': lambda: verdict(tuning(), {**good, 'R1': twice}),
                      'fewer than n seeds': lambda: verdict(tuning(seeds=24), good), 'no final runs': lambda: verdict(tuning()), 'race with 19 seeds': lambda: verdict(tuning(), good, {**race, 'LS': arm(1.2, n=19)}), 'race with 10 seeds': lambda: verdict(tuning(), good, {k: arm(1.2, n=10) for k in race}), 'lower target without 9.6': lambda: verdict(tuning(lower=.5), good)}.items():
        try:
            act(); wrong.append((what, 'was not refused'))
        except (ValueError, KeyError):
            pass
    more = {k: arm(1.2 if k != 'CP' else 1., n=24 if k in marks.MORE_SEEDS else 20, measured=halves() if k == 'CP' else ()) for k in marks.FINAL}; v = verdict(tuning(seeds=24), more); wrong += [('24 seeds', v['grouping'])] if v['grouping'] != 'WORKS' or v['numbers']['grouping']['R1']['n'] != 24 or v['numbers']['others']['LY']['n'] != 20 else []
    part = verdict(tuning(), {**good, 'RI': arm(1.3)[:7]}); wrong += [('RI not finished', part['lines'][1])] if NOT_SHOWN not in part['lines'][1] else []
    report(wrong); tell('edges', [('wrong', len(wrong), 0, 'below')])


# ---- the printed numbers

def check_lines() -> None:
    """All arms differ in everything, so a number under the wrong name is seen."""
    said = lambda v: '\n'.join(v['lines']); race = {'CP': arm(), 'OR': arm(1.2), 'DP': arm(1.3), 'LS': arm(1.4)}
    final = stage4(dict(ratio=1.3, misses=1, broken=2), dict(ratio=1.25, misses=0, broken=3), CP=dict(misses=2, broken=1, free=.9), CP0=arm(1.4), R0=arm(1.7), LY=arm(.95, spread=.3), OR=arm(.8, gap=-.1, gap_spread=.5), LS=arm(.9)); final['CP'] = [r | {'floor': .04} for r in final['CP']]; final['R1'][:10] = [r | {'floor': .02} for r in final['R1'][:10]]
    v = said(verdict(tuning(untried=['CP V2 H 128 rate 0.01: H 512']), final, race)); other = said(verdict(tuning(), {**final, 'LY': arm(1.05, spread=.3), 'OR': arm(.8, gap=-.4, gap_spread=.5)}, race)); lost = said(verdict(tuning(missed_everywhere=True, lower=.5, halves=in_tuning(broken=5)), final))
    checks = {'misses and breakdowns': all(f'missed the target: CP 2, {a} {m} | broke down: CP 1, {a} {b}' in v for a, m, b in (('R1', 1, 2), ('R2', 0, 3))), 'leaders': all(f'{k}: {x}' in v for k, x in (('CP0 / CP', '1.400'), ('R0 / R1', '1.308'), ('R0 / CP0', '1.214'))), 'without measuring': 'R1 / CP without the cost of measuring and grouping (no mark): 1.444' in v and 'R2 / CP without the cost of measuring and grouping (no mark): 1.389' in v,
              'layers better by the mean, not by the limit': marks.LAYERS_BETTER in v and marks.LAYERS_BETTER not in other, 'hint only above the limit': marks.HINT not in v and f'Test accuracy 0.40 points above ordinary training: {marks.HINT}' in other, 'development misses': '(V1) on the development seeds: 1.02 (runs that missed the target: CP 0, R1 1)' in v, 'floor': '(not recorded for CP0 and R0): CP 4.0%, R1 2.0%' in v,
              'nobody tried': 'never tried' in v and 'CP V2 H 128 rate 0.01: H 512.' in v and 'never tried' not in other, 'broken runs in tuning': 'Of these 12 development runs of coupling groups 5 broke down.' in lost, 'seconds of the race': all(f'{a} / CP, seconds: {x}' in v for a, x in (('OR', '1.200'), ('DP', '1.300'), ('LS', '1.400')))}
    wrong = [k for k, ok in checks.items() if not ok]; report(wrong); tell('lines', [('wrong', len(wrong), 0, 'below')])


# ---- the rows of stage2.py

def made_row(name: str, seed: int, reach: float, budget: float = 4000., average: int = 1, **other) -> dict:
    """A run whose accuracy on dev-B, at its own averaging time and no other, rises in a straight line by .01 per 100 u and passes .80 at "reach"; scored every 20 u."""
    curve = [{'u': u, 'updates': u, 'devA': [.1]*3, 'devB': [.80+(u-reach)*1e-4 if k == average else .1 for k in range(3)]} for u in range(20, int(budget)+1, 20)]; at = [80, 400, 1000, 2000]; pays = name in ('CP', 'CP0', 'RI')
    return {'arm': name, 'seed': seed, 'budget': budget, 'curve': curve, 'halves': [{'u': u, 'point': k+1, 'own': .5, 'other': .45} for k, u in enumerate(at)] if pays else [], 'left_out': [], 'regrouped_at': at if name not in ('OR', 'LS', 'LY') else [], 'u_by_part': {'steps': budget-240, **({'coupling': 200, 'grouping': 40} if pays else {})}, 'broken_down': None, 'at_floor': .03 if name == 'CP' else None, **({'average': average} if name != 'RI' else {}), **other}


def check_rows() -> None:
    plan = {'target': {'devA': .8, 'devB': .80, 'lower_by': 0, 'full_devA': .8, 'full_devB': .80}, 'budget': 4000., 'seeds': 20, 'version': 'V2', 'settings': {a: {'average': 1} for a in marks.FINAL}, 'proven': True, 'no_race': None, 'untried': ['CP V2 H 8 rate 0.001: H 2'], 'development': {v: {'random_over_coupling': 1.2, 'at_couplings_setting': 1.1, 'missed_CP': 0, 'missed_R1': 0} for v in ('V1', 'V2', 'V3')}}
    run = lambda **k: marks.to_run(made_row('CP', 101, 1010., **k), 1, .80, 4000.); near = lambda a, b: abs(a-b) < 1e-6; r = run(); late = run(left_out=[{'u': 1009, 'point': 3}], halves=made_row('CP', 1, 1)['halves'][:2]); after = run(left_out=[{'u': 1011, 'point': 3}]); short_curve = made_row('CP', 101, 1010.)['curve']
    # crossing at 1,010 u; measured at 80, 400 and 1,000 u before it, the fourth after it; each measurement cost (200 + 40)/4 = 60 u
    checks = {'work': near(r['work'], 1010) and not r['missed'], 'free': near(r['free'], 1010-3*60), 'start': near(r['after_start'], 930), 'measured': [m['point'] for m in r['measured']] == [1, 2, 3] and not any(m['left_out'] for m in r['measured']), 'left out before': [m['left_out'] for m in late['measured']] == [False, False, True], 'left out after': not any(m['left_out'] for m in after['measured'])}
    end = run(curve=short_curve[:45], broken_down='gone'); held = run(curve=short_curve[:60], broken_down='gone'); once = run(curve=short_curve[:51], broken_down='gone'); checks |= {'broke down before the target': end['missed'] and end['broken'] and end['work'] == end['free'] == 4000 and len(end['measured']) == 4, 'broke down after it': not held['missed'] and held['broken'] and near(held['work'], 1010), 'one scoring is not enough': once['missed']}
    rows = [made_row(a, s, {'CP': 1000., 'R1': 1200., 'R2': 1110., 'OR': 700.}.get(a, 1500.)+(s % 5)) for a in marks.FINAL for s in range(101, 121)]; test = {f'{a} seed {s}': .9 for a in marks.FINAL for s in range(101, 121)}
    changed = lambda **k: {**plan, **k}; v = verdict(*marks.from_stage2(plan, rows+[made_row('RI', s, 1300.) for s in range(101, 121)], test)); lower = verdict(*marks.from_stage2(changed(target={**plan['target'], 'lower_by': .005, 'full_devA': .805, 'full_devB': .805}, no_race={'halves_agreed': True, 'left_out': 0, 'proven': True, 'broken': 1, 'runs': ['x']*12}), rows, test))
    slow = [r if r['arm'] != 'R2' else made_row('R2', r['seed'], 1090.) for r in rows]; checks |= {'work part met': marks.work_part(rows, plan), 'work part not met': not marks.work_part(slow, plan), 'words': (v['grouping'], v['speed'], v['one']) == ('WORKS', None, None) and 'partners matter' in found(v), 'no test scores yet': verdict(*marks.from_stage2(plan, rows))['grouping'] == 'UNCLEAR',
              'lower target': (lower['grouping'], lower['speed'], lower['one']) == ('WORKS', 'FAILS', 'FAILS') and '(at a lower target, 0.5 points below T' in lower['lines'][0] and near(lower['numbers']['without_start']['R1']['ratio'], round(math.exp(sum(math.log((1120+k)/(920+k)) for k in range(5))/5), 9))}
    none = verdict(marks.from_stage2(changed(no_race={'halves_agreed': False, 'left_out': False, 'proven': True, 'broken': 0, 'runs': []}), [])[0]); checks['no lower target'] = (none['grouping'], none['speed'], none['one']) == ('UNCLEAR',)*3 and found(none) == {'undecided', 'no reach, no measure'}
    skipped = marks.measured_well([marks.to_run(made_row('CP', s, 3000., halves=[{'u': 80, 'point': 1, 'own': .5, 'other': .45}, {'u': 1650, 'point': 3, 'own': .5, 'other': .45}]), 1, .80, 4000.) for s in range(101, 121)]); checks['two measuring points passed in one long round are one measurement'] = skipped['agree'] and list(skipped['points']) == [1, 3]
    fast = {'CP': 0, 'R1': 2, 'R2': 1, 'CP0': 2, 'R0': 0}; mixed = [made_row(a, s, {'CP': 1000., 'R1': 1200., 'R2': 1100., 'OR': 700.}.get(a, 1500.), average=fast.get(a, 1)) for a in marks.FINAL for s in range(101, 121)]; own = verdict(*marks.from_stage2(changed(settings={a: {'average': fast.get(a, 1)} for a in marks.FINAL}), mixed+[made_row('RI', s, 1300., average=0) for s in range(101, 121)], test))
    checks |= {'every arm at its own averaging time': all(near(own['numbers']['grouping'][a]['ratio'], x) for a, x in (('R1', 1.2), ('R2', 1.1))) and near(own['numbers']['partners']['ratio'], 1.3), 'development ratio of the best settings': 'V2 1.20' in '\n'.join(own['lines']), 'values nobody tried': 'CP V2 H 8 rate 0.001: H 2.' in own['lines'][3], 'floor': 'CP 3.0%' in '\n'.join(own['lines']), 'broken runs in tuning': 'Of these 12 development runs of coupling groups 1 broke down.' in lower['lines'][2]}
    even = [made_row(a, s, 1000.+(s % 5)) for a in marks.FINAL for s in range(101, 121)]; checks['a version that is not proven never fails'] = [verdict(*marks.from_stage2(changed(proven=p), even, test))['grouping'] for p in (True, False)] == ['FAILS', 'UNCLEAR']
    for what, act in {'other budget': lambda: marks.work_part([made_row('CP', 101, 900., 5000.), *rows[1:]], plan), 'a run missing': lambda: marks.work_part(rows[1:], plan), 'R1b missing': lambda: marks.work_part(rows, changed(settings={**plan['settings'], 'R1b': {'average': 1}}))}.items():
        try:
            act(); checks[what] = False
        except ValueError:
            pass
    print('  ', *v['lines'][:3], sep='\n   '); wrong = [k for k, ok in checks.items() if not ok]; report(wrong); tell('rows', [('wrong', len(wrong), 0, 'below')])


# ---- do the checks notice faults?

FAULTS = [      # what, right text, wrong text
    ("every arm read at coupling's averaging time", "r['average'] if r['arm'] != 'RI' else plan['settings']['CP']['average']", "plan['settings']['CP']['average']"),
    ('misses exchanged in print', 'CP {x["own_missed"]}, {name} {x["missed"]}', 'CP {x["missed"]}, {name} {x["own_missed"]}'),
    ('breakdowns exchanged in print', 'CP {x["own_broken"]}, {name} {x["broken"]}', 'CP {x["broken"]}, {name} {x["own_broken"]}'),
    ('misses of the rival replaced by those of coupling groups', "'missed': count(a, 'missed'), 'own_missed'", "'missed': count(b, 'missed'), 'own_missed'"),
    ('leaders: R0 in place of CP0', "'CP0 / CP': against(final['CP0'], cp)", "'CP0 / CP': against(final['R0'], cp)"),
    ('ratio without measuring still holds the cost', "'without_measuring': same('free')", "'without_measuring': same('work')"),
    ('layers better only if the limit shows it', "numbers['others']['LY']['ratio'] < 1)", "numbers['others']['LY']['upper'] < 1)"),
    ('hint of better accuracy from the mean', "if lead['gap_upper'] < 0 else []", "if lead['gap'] < 0 else []"),
    ("development ratio at coupling's setting", "{'ratio': x['random_over_coupling']", "{'ratio': x['at_couplings_setting']"),
    ('A5 lost between plan and marks', "'proven': plan['proven'],", "'proven': True,"),
    ('A5 forgotten in the race', "'FAILS' if fails and proven else", "'FAILS' if fails else"),
    ('A5 in the race without its reason', "*bool(r and r['fails'] and not proven)", '*0'),
    ('the full target in step 9.6', "plan['target']['devB'], plan['budget']", "plan['target']['full_devB'], plan['budget']"),
    ('accuracy guard against R1 only', "guard = ('OR',) if race else rivals", "guard = ('OR',) if race else rivals[:1]"),
    ('misses of coupling groups do not count', 'on_work = missed(own) <= few and all(map(ahead', 'on_work = all(map(ahead'),
    ('one kind of random groups beaten is enough', 'on_work = missed(own) <= few and all(map(ahead', 'on_work = missed(own) <= few and any(map(ahead'),
    ('a run that broke down counts with the work it did', 'work = budget if u is None else u;', "work = row['curve'][-1]['u'] if u is None else u;"),
    ('halves judged after the target too', "for m in row['halves'] if m['u'] < before]", "for m in row['halves']]"),
    ('left out after the target counts', "for m in row['left_out'] if m['u'] < before]", "for m in row['left_out']]"),
    ('coupling groups that all broke down: the points before that are enough', 'bool(out) and not ended and all(', 'bool(out) and all('),
    ('coupling groups that broke down in some runs bar FAILS', "all(r['missed'] for r in rows) and max", "any(r['missed'] for r in rows) and max"),
    ('a point passed in a long round does not agree', 'max(points, default=0) < len(COUPLING_AT)', 'len(points) < len(COUPLING_AT)'),
    ('a race that was stopped is judged all the same', 'known = race_stopped or bool(race_trouble)', 'known = False'),
    ('no ratio without the start at a lower target', "'without_start': same('after_start') if low else {}", "'without_start': {}"),
    ('a missed run gets its measuring back', "'free': work if u is None else without_measuring(row, work)", "'free': without_measuring(row, work)"),
    ('a missing R1b is accepted', "bad = sorted((set(final)-{'RI'}) ^ wanted)", "bad = sorted((set(final)-{'RI', 'R1b'}) ^ wanted-{'R1b'})"),
    ('"not measured" under UNCLEAR only', "[NOT_MEASURED]*(not m['agree'])", "[NOT_MEASURED]*(not m['agree'] and word == 'UNCLEAR')"),
    ('values nobody tried not named', "*bool(tuning['untried'])", '*0'),
    ('broken runs of tuning not named', '{tuned["broken"]} broke down', '0 broke down'),
    ('floor of the first run in place of the mean', "{a: mean(x) for a, rows", "{a: x[0]/2 for a, rows"),
]


def check_faults() -> None:
    here = Path(__file__).parent; text = (here/'marks.py').read_text(); off = [what for what, right, _ in FAULTS if text.count(right) != 1]; assert not off, f'the text to replace is not there once: {off}'

    def noticed(fault: tuple) -> bool:
        what, right, wrong = fault
        with tempfile.TemporaryDirectory() as f:
            f = Path(f)/'code'; shutil.copytree(here, f, ignore=shutil.ignore_patterns('__pycache__')); (f/'marks.py').write_text(text.replace(right, wrong)); out = subprocess.run([sys.executable, 'marks_test.py', 'words', 'lines', 'rows', 'edges', 'hand', 'race', 'cases'], cwd=f, capture_output=True, text=True)
        print(f'   {"noticed" if out.returncode else "NOT NOTICED"}: {what} | {(out.stderr.strip().splitlines() or [""])[-1][:150]}', flush=True); return out.returncode != 0
    with ThreadPoolExecutor(2) as pool:
        seen = list(pool.map(noticed, FAULTS))
    tell('planted faults', [('not noticed', seen.count(False), 0, 'below'), ('faults', len(FAULTS), 1, 'above')])


def main(argc: int, *argv: str) -> int:
    every = {'text': check_text, 'words': check_words, 'cases': check_cases, 'race': check_race, 'hand': check_hand, 'seen': check_seen, 'edges': check_edges, 'lines': check_lines, 'rows': check_rows}
    if argc < 2:
        print(__doc__); return 2
    for k in (every if argv[1] == 'all' else argv[1:]):
        t = time.perf_counter(); (every|{'faults': check_faults})[k](); print(f'   {time.perf_counter()-t:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
