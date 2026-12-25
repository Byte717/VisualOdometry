"""The marks of X11: from finished runs to one word per question, the one word and every fixed sentence (SPEC sections 11 and 12, step 9.6; AMENDMENT_1, A1, A3, A4, A5). Pure functions: nothing is trained, timed, read or written here.

A run is a small dict: seed | work (u to the target, in the race seconds; a missed run has the number that counts in its place: W, or its full time) | missed | broken (broke down) | test (test accuracy, a share)
  | free (work without measuring the coupling and making groups; in the race seconds without them) | after_start (work without the start phase) | measured (CP: its measurements due before the target, each {point, own, other, left_out}) | floor (share of images stopped by the floor of the cut step, None if there is none).
An arm is a list of runs, "final" and "race" are dicts of arms. "tuning" is what Stages 1 and 2 have fixed: version (the chosen one) | R1b (does R1 have another best version?) | seeds (n) | lower (0: full target T; .5 or 1.: points below T) | missed_everywhere (step 9.6: CP misses T in every version)
  | proven (Stage 1c: the version's measure passed its rule; False: it went on under A5) | versions {version: {ratio, missed_CP, missed_R1}}, random / coupling on the development seeds | halves (step 9.6 only: {agree, left_out, proven, broken, runs} of CP's development runs in all versions; broken of these runs broke down)
  | untried (best settings at the edge of a grid whose next value was never run, as text).
from_stage2 is the only function that knows the files of stage2.py; it makes both, so all words after the scoring are: verdict(*from_stage2(plan, rows, test))["lines"].
Limits are rounded to 9 digits before they are compared, so that a ratio of exactly 1.10 is 1.10."""
import math
import statistics

from scipy.stats import wilcoxon

from engine import COUPLING_AT, work_to_target
from stage1 import NOT_SHOWN, VERSIONS, halves_agree, limits, mean, not_tested, without_measuring

RANDOM, RIVALS = ('R1', 'R1b', 'R2'), ('OR', 'DP', 'LS')
FINAL = ('CP', 'R1', 'R2', 'LY', 'OR', 'LS', 'CP0', 'R0')
MORE_SEEDS = ('CP', 'R1', 'R1b', 'R2', 'OR')        # they get the seeds above 20 (section 11)
GAIN, GUARD, FIRST_SEED, SEEDS = 1.10, .3, 101, 20
STOPPED = 'stopped, not finished'

# What Stage 1 found on the real images (results/x11/stage1: mechanism.1.json, measure.1.json, gain.1.json; code 487ba6d78afb20ad). Fixed facts, not inputs: no final run can change them.
MECHANISM = 'not resolved'                          # in all three versions: ordinary training showed no progress to divide by (STAGE1_REPORT.md). So no sentence that needs PRESENT or ABSENT can come
CLUMPINESS = {'block': 2.12, 'move': 2.24}          # far above 1.1, so "too even" cannot come through its other door either
DROPPED = ()                                        # Stage 1c dropped no version: at 4 times the draws both measures passed at 200, 1,000 and 2,500 steps
PLANTED = ('In the made-up network with four hidden parts (four seeds, target 1.0 point below ordinary training; no group run held the first target) the groups found saved against random ones, with one-sided 95% limits: V2, H 128: 18.2% (3.5 to 30.6; random groups never reached that target and count with the full budget); '
           'V1, H 32: 16.1% (2.8 to 27.7; random groups missed it in 2 of 4 seeds); V1, H 128: -3.7% (-30.8 to 17.8); at the other three settings nobody reached it. Measuring was charged there at the plain size, not at the 4 times larger one that Stage 1c asked for.')

# Fixed sentences, word for word (marks_test.py looks every one up in SPEC.md or AMENDMENT_1.md)
BOTH_WORK = 'On this small network, groups by coupling trained faster than random groups and faster than the best ordinary way on the same 4 GPUs, at equal accuracy.'
LAYERS_BETTER = 'Groups by layer did better still, so coupling was not the best choice of groups here.'
GROUPING_FAILS = 'This version of coupling groups did not beat random groups by a useful amount with this network on Fashion-MNIST. It does not show that the idea is wrong elsewhere.'
TOO_EVEN = 'The coupling found here was too even for any grouping to matter.'
LESS_DISTURBED = 'The groups did disturb each other less, but this did not save compute.'
USED_UP = 'Coupling groups did save training work, but measuring the coupling used it up.'
NOT_ON_NEW_SEEDS = 'not tested on new seeds'
NOT_MEASURED = 'We could not measure the coupling well enough.'
NOT_FASTER = 'Coupling groups were better than random groups, but not a faster way to train than ordinary parallel training.'
UNDECIDED = 'The test could not decide, because '
HINT = 'a hint that needs its own test'
NO_REACH, NO_REACH_NO_MEASURE = 'did not reach the target within the budget', 'did not reach the target, and the coupling was not measured well enough'
PARTNERS = ('Random partners needed ', '% more work, with the silent units placed the same way. So the choice of partners matters by itself.')
LOST = 'By work alone this version lost: a 10% advantage over at least one kind of random groups is ruled out.'
CUT_STEP = ('Measured on made-up images after the choice was made, and it did not change it: one round from the same start, 12 seeds, in % of the progress of random groups with exact steps, 95% limits. Floor less exact steps at H 32: at the real width +13.9 (+9.0 to +18.8) on one kind of images and -7.9 (-16.8 to +1.0) on another; '
            'at width 256 +0.1, +3.4 and +4.2 on three kinds. At H 8, width 256: +3.1 (-1.8 to +8.0); against the formula as written +2.0 (+0.9 to +3.1). At H 128, width 256, CP is 0.3 to 6.6 points behind R1.')
FIRST_FORMULA = 'The first formula of the cut step ran away in coupling and random groups alike and was replaced before any real image was used.'
ROUND_COST = 'The floor of the cut step makes a whole round 4 to 5% longer (measured on one A4500); in the race this costs the group arms only.'
ONLY_THESE = 'All statements speak for these 10,000 test images only.'

GROUPING_TROUBLE = {'checks': 'our implementation did not pass its own checks', 'parallel': 'the run on four GPUs did not agree with the groups in turn, also after two repairs', 'coupling': 'we could not measure the coupling well enough', 'lower': 'coupling and random groups reached no lower target on all four development seeds within 70% of the budget'}
NOT_PROVEN = 'no measure of the coupling passed its rule in Stage 1c'
SPEED_TROUBLE = {'node': 'no node had 4 free GPUs within 14 days of the end of tuning', 'parallel': GROUPING_TROUBLE['parallel'], 'drift': 'ordinary training drifted by more than 5% between start and end of a job, twice'}


# ---- from the files of stage2.py to runs

def measurements(row: dict, before: float = math.inf) -> list:
    """The measurements of the coupling that a run of stage2.py began, or left out under Stage 1c, before so many u."""
    return [{'point': m['point'], 'own': m['own'], 'other': m['other'], 'left_out': False} for m in row['halves'] if m['u'] < before]+[{'point': m['point'], 'left_out': True} for m in row['left_out'] if m['u'] < before]


def to_run(row: dict, average: int, target: float, budget: float, test: float = math.nan) -> dict:
    """One row of stage2.py. A run that broke down after it held the target has reached it (A3). A measurement counts as due before the target if it began there; a run that broke down while measuring has no numbers for it, and the other seeds decide."""
    u = work_to_target(row['curve'], 'devB', average, target, budget); work = budget if u is None else u; start = row['regrouped_at'][0] if row['regrouped_at'] else math.nan
    return {'seed': row['seed'], 'work': work, 'missed': u is None, 'broken': row['broken_down'] is not None, 'test': test, 'free': work if u is None else without_measuring(row, work), 'after_start': work-start if work > start else math.nan,
            'measured': measurements(row, work), 'floor': row['at_floor']}


def from_stage2(plan: dict, rows: list, test: dict = {}) -> tuple[dict, dict]:
    """The plan of the first freeze, the rows of the final runs and the scores of the test images {'ARM seed S': accuracy} as (tuning, final)."""
    arms, low, gone = {}, 100*plan['target']['lower_by'], plan['no_race']
    for r in rows:
        if r['budget'] != plan['budget']:
            raise ValueError(f'{r["arm"]} seed {r["seed"]} ran with another budget')
        arms.setdefault(r['arm'], []).append(to_run(r, r['average'] if r['arm'] != 'RI' else plan['settings']['CP']['average'], plan['target']['devB'], plan['budget'], test.get(f'{r["arm"]} seed {r["seed"]}', math.nan)))
    return {'version': plan['version'], 'R1b': 'R1b' in plan['settings'], 'seeds': plan['seeds'], 'lower': round(low, 6), 'missed_everywhere': gone is not None, 'proven': plan['proven'],
            'versions': {v: {'ratio': x['random_over_coupling'], 'missed_CP': x['missed_CP'], 'missed_R1': x['missed_R1']} for v, x in plan['development'].items()}, 'halves': gone and {'agree': gone['halves_agreed'], 'left_out': gone['left_out'], 'proven': gone['proven'], 'broken': gone['broken'], 'runs': len(gone['runs'])}, 'untried': plan['untried']}, arms


def work_part(rows: list, plan: dict) -> bool:
    """For stage2.py, before the test images are scored: does CP meet the WORKS rule without its accuracy part, at the target in force?"""
    tuning, final = from_stage2(plan, rows); complete(tuning, final); return rule(final)['on_work']


def complete(tuning: dict, final: dict) -> None:
    """Refuses the marks if an arm or a seed of Stage 4 is missing, twice or too much: without R1b, for example, WORKS would be too easy."""
    n = tuning['seeds']; least = SEEDS if n >= SEEDS else len(final.get('LY', ())); seeds = lambda a: list(range(FIRST_SEED, FIRST_SEED+(n if a in MORE_SEEDS else least))); wanted = {*FINAL, *(('R1b',) if tuning['R1b'] else ())}       # fewer than 20 only in the self test on the tiny net
    bad = sorted((set(final)-{'RI'}) ^ wanted) or [a for a in wanted if sorted(r['seed'] for r in final[a]) != seeds(a)]
    if bad:
        raise ValueError(f'the final runs are not complete: {", ".join(sorted(bad))}')


def missed(rows: list) -> int:
    return sum(r['missed'] for r in rows)


# ---- section 11, statistics

def against(rival: list, own: list, key: str = 'work') -> dict:
    """Rival / own of the seeds that both have: ratio of the work with one-sided 95% limits, gap in test accuracy (rival - own, in points) with the same limits, misses. The two p values are Wilcoxon signed-rank tests, two-sided, for the report only."""
    a, b = ({r['seed']: r for r in x} for x in (rival, own)); seeds = sorted(a.keys() & b.keys())
    y, d = [math.log(a[s][key]/b[s][key]) for s in seeds], [100*(a[s]['test']-b[s]['test']) for s in seeds]; signed = lambda x: float(wilcoxon(x).pvalue) if any(x) and not any(map(math.isnan, x)) else math.nan; count = lambda x, key: sum(x[s][key] for s in seeds)
    return {'n': len(seeds), **{k: round(math.exp(v), 9) for k, v in zip(('ratio', 'lower', 'upper'), limits(y))}, **{k: round(v, 9) for k, v in zip(('gap', 'gap_lower', 'gap_upper'), limits(d))},
            'missed': count(a, 'missed'), 'own_missed': count(b, 'missed'), 'broken': count(a, 'broken'), 'own_broken': count(b, 'broken'), 'p_work': signed(y), 'p_test': signed(d)}


def ahead(x: dict) -> bool:
    """The part of the WORKS rules that asks for work or seconds, against one rival. nan is never ahead."""
    return x['ratio'] >= GAIN and x['lower'] > 1


def seeds_needed(settings: list) -> int:
    """Number of final seeds (section 11). settings: for every setting with four development seeds its four rows. Settings with a missed run are left out; if none is left: 40."""
    spread = [statistics.variance(math.log(r['work']) for r in rows) for rows in settings if not missed(rows)]
    return min(40, max(20, math.ceil(round((1.73*math.sqrt(2*mean(spread))/.06)**2, 9)))) if spread else 40


def measured_well(rows: list) -> dict:
    """The rule of Stage 1c on the means over the seeds, at every measurement due before the target. left_out: how many of these were left out under Stage 1c. For stage2.py too (step 9.6).
    Two points passed in one long round are one measurement, so a point without a number is not asked for if a later one was measured. The last points are: if every run missed the target, all four were due, and if none got that far (all broke down), nothing was shown there and the halves do not agree.
    If only some runs broke down, the others decide. If nothing was measured at all, the halves do not agree."""
    points = sorted({m['point'] for r in rows for m in r['measured']}); out = {}; ended = all(r['missed'] for r in rows) and max(points, default=0) < len(COUPLING_AT)
    for p in points:
        got = [m for r in rows for m in r['measured'] if m['point'] == p and not m['left_out']]
        if got:
            own, other = (mean(m[k] for m in got) for k in ('own', 'other')); out[p] = {'own': own, 'other': other, 'clumpiness': 1+other, 'seeds': len(got), 'agree': halves_agree(own, other)}
    return {'points': out, 'agree': bool(out) and not ended and all(x['agree'] for x in out.values()), 'left_out': sum(m['left_out'] for r in rows for m in r['measured'])}


# ---- section 12, the rules and the words

def rule(arms: dict, race: bool = False, key: str = 'work') -> dict:
    """WORKS rule and FAILS rule of one question. Grouping: work against all random arms, each with its accuracy guard. Speed: seconds against OR, DP and LS, guard against OR only.
    The fastest rival is the one with the smallest ratio, so at least 1.10 against the fastest is at least 1.10 against each. on_work: the WORKS rule without the test accuracy (section 11, step 3; A4)."""
    own, rivals = arms['CP'], RIVALS if race else [a for a in RANDOM if a in arms]; n = len(own); few = n//10
    if any({r['seed'] for r in arms[a]} != {r['seed'] for r in own} or len(arms[a]) != n for a in rivals) or race and n != SEEDS:
        raise ValueError('runs are missing: every arm of a rule needs all seeds, once')
    seen = {a: against(arms[a], own, key) for a in rivals}; guard = ('OR',) if race else rivals; on_work = missed(own) <= few and all(map(ahead, seen.values()))
    return {'on_work': on_work, 'works': on_work and all(seen[a]['gap_upper'] < GUARD for a in guard), 'fails': any(x['upper'] < GAIN and x['missed'] <= few for x in seen.values()) or race and seen['OR']['gap_lower'] > GUARD, 'against': seen}


def grouping_word(stopped: bool, trouble: bool, works: bool, fails: bool, halves: bool, left_out: bool, proven: bool) -> str:
    """Section 12, grouping: the first line that fits. trouble: any reason of line 2. A version that went on under A5 (not proven) counts as left out."""
    return STOPPED if stopped else 'UNCLEAR' if trouble else 'WORKS' if works else 'FAILS' if fails and halves and not left_out and proven else 'UNCLEAR'


def speed_word(missed_everywhere: bool, halves: bool, left_out: bool, proven: bool, grouping: str, stopped: bool, trouble: bool, works: bool, fails: bool) -> str:
    """Section 12, speed: the first line that fits. halves and left_out: of the development runs of step 9.6; the other lines do not ask for them. A version that went on under A5 (not proven) never gets FAILS here either."""
    if missed_everywhere:
        return 'FAILS' if halves and not left_out and proven else 'UNCLEAR'
    return 'not tested' if grouping != 'WORKS' else STOPPED if stopped else 'UNCLEAR' if trouble else 'WORKS' if works else 'FAILS' if fails and proven else 'UNCLEAR'


def one_word(grouping: str, speed: str) -> str:
    return next((w for w in (STOPPED, 'FAILS', 'UNCLEAR') if w in (grouping, speed)), 'WORKS')


# ---- words, sentences and numbers

def open_points(r: dict, race: bool = False) -> list:
    """What stands between the numbers and a word, for "The test could not decide, because ..."."""
    seen = r['against']; first = next(iter(seen.values())); n, own = first['n'], first['own_missed']; out = [f'coupling groups missed the target in {own} of {n} runs'] if own > n//10 else []
    for a, x in seen.items():
        if not ahead(x):
            out.append(f'{a} missed the target in {x["missed"]} of {n} runs, too many for a FAILS' if x['upper'] < GAIN and x['missed'] > n//10 else f'a 10% advantage over {a} is neither shown nor ruled out (ratio {short(x)})')
        if not x['gap_upper'] < GUARD and (a == 'OR' or not race):
            out.append(f'it is not shown that the test accuracy is no worse than that of {a} (gap {x["gap"]:+.2f} points, upper limit {x["gap_upper"]:+.2f}; allowed: below 0.3)')
    return out


def short(x: dict) -> str:
    return f'{x["ratio"]:.3f}, limits {x["lower"]:.3f} to {x["upper"]:.3f}'


def told(name: str, x: dict, what: str = 'work') -> str:
    return (f'{name} / CP, {what}: {short(x)}, {x["n"]} seeds | test accuracy {name} - CP: {x["gap"]:+.2f} points ({x["gap_lower"]:+.2f} to {x["gap_upper"]:+.2f}) | missed the target: CP {x["own_missed"]}, {name} {x["missed"]} | broke down: CP {x["own_broken"]}, {name} {x["broken"]}'
            f' | Wilcoxon p (no mark): {what} {x["p_work"]:.3g}, accuracy {x["p_test"]:.3g}')


def verdict(tuning: dict, final: dict = None, race: dict = None, stopped: bool = False, trouble: tuple = (), race_stopped: bool = False, race_trouble: tuple = ()) -> dict:
    """All words, their sentences and the numbers. stopped, race_stopped: that question ended by the cap, the owner or lost access. trouble, race_trouble: keys of GROUPING_TROUBLE and SPEED_TROUBLE. race: rows in seconds, with the test accuracy of the models in their race settings.
    If grouping WORKS at the full target and nothing is said of the race yet, speed and the one word are None: the race is due."""
    gone, low, proven = tuning['missed_everywhere'], tuning['lower'], tuning['proven']
    if low and not gone:
        raise ValueError('a lower target exists only in step 9.6')
    trouble = [*trouble, *(['lower'] if gone and not low else []), *(['parallel'] if 'parallel' in race_trouble and 'parallel' not in trouble else [])]
    if stopped or trouble and final is None:
        final = None; g = {'on_work': False, 'works': False, 'fails': False, 'against': {}}; m = {'points': {}, 'agree': True, 'left_out': 0}
    else:
        if final is None:
            raise ValueError('the final runs are missing')
        complete(tuning, final); g, m = rule(final), measured_well(final['CP'])
    grouping = grouping_word(stopped, bool(trouble), g['works'], g['fails'], m['agree'], bool(m['left_out']), proven); full = grouping == 'WORKS' and not gone; h = tuning['halves'] if gone else m | {'proven': proven}; known = race_stopped or bool(race_trouble)
    r = rule(race, race=True) if full and race and not known else None; speed = None if full and not r and not known else speed_word(gone, h['agree'], bool(h['left_out']), h['proven'], grouping, race_stopped, bool(race_trouble), bool(r and r['works']), bool(r and r['fails'])); one = speed and one_word(grouping, speed)
    where = f' (at a lower target, {low:g} points below T, because coupling groups missed T in tuning)' if low else ''; numbers = {'grouping': g['against'], 'halves': m, 'speed': r and r['against'], **(others(final, g, bool(low)) if final else {})}
    lines = [f'ONLY A SELF TEST, NO RESULT: {tuning["seeds"]} seeds, the rules ask for at least {SEEDS}.']*(final is not None and tuning['seeds'] < SEEDS)+[f'THE ONE WORD: {one or "not yet"} | grouping: {grouping}{where} | speed: {speed or "no word yet"}', ' '.join([f'Grouping: {grouping}{where}.', *grouping_sentences(grouping, tuning, final, g, m, [GROUPING_TROUBLE[k] for k in trouble], numbers)]),
             ' '.join(['Speed: no word yet, the race on 4 GPUs is due.'] if speed is None else speed_sentences(grouping, speed, one, gone, race, r, [SPEED_TROUBLE[k] for k in race_trouble]+[f'the numbers meet the FAILS rule, but {NOT_PROVEN}']*bool(r and r['fails'] and not proven), numbers, tuning['halves']))]
    lines += [f'Best settings at the edge of their grid whose next value was never tried (the reserve was used up, or the arm got its next values in another version only, or this setting is best at the lower target only): {"; ".join(tuning["untried"])}.']*bool(tuning['untried'])
    return {'one': one, 'grouping': grouping, 'speed': speed, 'on_work': g['on_work'], 'lines': lines+(number_lines(tuning, numbers) if final else []), 'numbers': numbers}


def others(final: dict, g: dict, low: bool) -> dict:
    """The numbers without a mark. partners: arm RI, only if all of its seeds are there (as many as LY has). floor: per arm, for the arms that have it (A3)."""
    cp, ri = final['CP'], final.get('RI', []); same = lambda key: {a: against(final[a], cp, key) for a in g['against']}
    return {'others': {a: against(final[a], cp) for a in ('LY', 'OR', 'LS')}, 'without_measuring': same('free'), 'without_start': same('after_start') if low else {}, 'leaders off, R0 / CP0': against(final['R0'], final['CP0']), 'CP0 / CP': against(final['CP0'], cp), 'R0 / R1': against(final['R0'], final['R1']),
            'partners': against(ri, cp) if len(ri) == len(final['LY']) else None, 'floor': {a: mean(x) for a, rows in final.items() if (x := [r['floor'] for r in rows if r['floor'] is not None])}}


def grouping_sentences(word: str, tuning: dict, final: dict, g: dict, m: dict, why: list, numbers: dict) -> list:
    step, kind, _ = VERSIONS[tuning['version']]; out, versions = [], tuning['versions']; sure = m['agree'] and not m['left_out'] and tuning['proven']
    if g['on_work']:                                            # A4: one of two sentences right after the word, whichever the word is
        ri = numbers['partners']; out.append(f'{PARTNERS[0]}{100*(ri["ratio"]-1):.1f}{PARTNERS[1]}' if ri and ri['lower'] > 1 else NOT_SHOWN)
    if g['fails'] and not sure:                                 # A5: no loss hides behind UNCLEAR
        out.append(LOST); why = why+[text for bad, text in ((not m['agree'], 'the two halves of the coupling did not agree'), (m['left_out'], 'a measurement of the coupling was left out'), (not tuning['proven'], NOT_PROVEN)) if bad]
    if word == 'UNCLEAR':
        out.append(f'{UNDECIDED}{"; ".join(why or open_points(g))}.')
    if word == 'FAILS':
        out += [GROUPING_FAILS]+[TOO_EVEN]*(m['agree'] and (MECHANISM == 'ABSENT' or CLUMPINESS[kind] < 1.1))+[LESS_DISTURBED]*(MECHANISM == 'PRESENT')+[USED_UP]*rule(final, key='free')['works']
        out += [f'Version {v} had a ratio random / coupling of {x["ratio"]:.2f} on the development seeds, {NOT_ON_NEW_SEEDS}.' for v, x in versions.items() if v != tuning['version'] and round(x['ratio'], 9) >= GAIN]
        out += [PLANTED, 'Runs that broke down: '+', '.join(f'{a} {sum(r["broken"] for r in final[a])}' for a in ('CP', *g['against']))+'.']
    out += [NOT_MEASURED]*(not m['agree'])+[not_tested(v) for v in DROPPED]
    if g['on_work'] and step == 'cut':                          # A3: these numbers stand beside a win of a cut version
        x = versions['V1']; out.append(f'The cut step itself moves the gap between coupling and random groups, in both directions. {CUT_STEP} Ratio random / coupling with exact steps (V1) on the development seeds: {x["ratio"]:.2f} (runs that missed the target: CP {x["missed_CP"]}, R1 {x["missed_R1"]}).')
    if final and ahead(numbers['leaders off, R0 / CP0']) and not ahead(g['against']['R1']):
        out.append('Coupling groups beat random groups only with the leaders off: the leaders repaired the random groups.')
    return out


def speed_sentences(grouping: str, word: str, one: str, gone: bool, race: dict, r: dict, why: list, numbers: dict, tuned: dict) -> list:
    if gone:
        return [f'Speed: {word}, "{NO_REACH if word == "FAILS" else NO_REACH_NO_MEASURE}". There is no race. Of these {tuned["runs"]} development runs of coupling groups {tuned["broken"]} broke down.']+[NOT_FASTER]*(grouping == 'WORKS' and word == 'FAILS')
    out = [f'Speed: {word}.']+([f'{UNDECIDED}{"; ".join(why or open_points(r, race=True))}.'] if word == 'UNCLEAR' else [])
    if word == 'FAILS':
        out += [NOT_FASTER]+['The test accuracy is shown to be worse than that of ordinary training by more than 0.3 points.']*(r['against']['OR']['gap_lower'] > GUARD)
        out += ['The clock shows that the code for coupling and grouping alone made the difference: without its seconds the numbers meet the WORKS rule.']*rule(race, race=True, key='free')['works']
    return out+[BOTH_WORK]*(one == 'WORKS')+[LAYERS_BETTER]*(one == 'WORKS' and numbers['others']['LY']['ratio'] < 1)


def number_lines(tuning: dict, n: dict) -> list:
    """Every number beside the words. Only the first ones of grouping and speed carry a mark."""
    out = [told(a, x) for a, x in (n['grouping'] | n['others']).items()]+[f'{a} / CP without the cost of measuring and grouping (no mark): {short(x)}' for a, x in n['without_measuring'].items()]
    out += [f'{a} / CP without the start phase (no mark; the shared start pushes every ratio at a lower target towards 1): {short(x)}' for a, x in n['without_start'].items()]+[f'Leaders (no mark), {k}: {short(n[k])}' for k in ('CP0 / CP', 'R0 / R1', 'leaders off, R0 / CP0')]
    out += [f'RI / CP, random partners with the silent units placed the same way (no mark): {short(n["partners"])}'] if n['partners'] else []
    out += [f'Halves of the coupling, measurement {p}: own {x["own"]:.2f}, other {x["other"]:.2f}, {"agree" if x["agree"] else "do NOT agree"} ({x["seeds"]} seeds); clumpiness {x["clumpiness"]:.2f}' for p, x in n['halves']['points'].items()]+[f'Measurements due before the target and left out under Stage 1c: {n["halves"]["left_out"]}']
    out += ['Random / coupling on the development seeds (no mark): '+', '.join(f'{v} {x["ratio"]:.2f}' for v, x in tuning['versions'].items()), f'Mechanism in Stage 1b: {MECHANISM}, because the yardstick of the plan failed. Clumpiness there: '+', '.join(f'{k} {c:.2f}' for k, c in CLUMPINESS.items())]
    lead = n['others']['OR']; out += [f'Test accuracy {-lead["gap"]:.2f} points above ordinary training: {HINT}.'] if lead['gap_upper'] < 0 else []
    out += [f'{told(a, x, "seconds")}' for a, x in (n['speed'] or {}).items()]+([ROUND_COST] if n['speed'] and VERSIONS[tuning['version']][0] == 'cut' else [])
    out += ['Share of images stopped by the floor of the cut step, mean over the runs (not recorded for CP0 and R0): '+', '.join(f'{a} {100*x:.1f}%' for a, x in n['floor'].items())] if n['floor'] else []
    return out+[FIRST_FORMULA, ONLY_THESE]
