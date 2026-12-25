"""Self test of Stage 1 on made-up numbers and made-up images: every verdict, every refusal, single rounds against autograd, and the whole chain of commands with interruptions. No real image is read.
usage: python stage1_test.py all | words records rounds idle planted chain"""
import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

import coupling
import data
import grouping
import leaders
import planted
import records
import rounds
import stage1
from checks import DOUBLE, apart, reference, tell
from engine import BATCH, GPUS, Setting, Trainer
from net import BrokenDown, Shape, Weights
from stage1 import TINY


def quiet(act):
    """The result of act and all that it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = act()
    return result, out.getvalue()


# ---- verdicts

def made_rounds(e: dict, scatter: float = 0., whole: float = 1.) -> tuple[dict, dict]:
    """Rows of Stage 1b in which every arm keeps e[arm][H] of the progress; the seeds differ by +-scatter."""
    rows, notes = {}, {}
    for s in stage1.DEVELOPMENT:
        notes[s] = [{'point': p, 'kind': k, 'H': H, 'left_out': False, 'own': .3, 'other': .28, 'old_groups': .2, 'beyond_strength': .4, 'other_beyond_strength': .2, 'inside_layers': .1, 'idle_per_group': [0, 9, 0, 2], 'between': {a: [6., 5., 4., 3., 2., 1.] for a in ('R1.0', f'CP.{k}')}} for p in TINY.points for k in ('block', 'move') for H in (TINY.H if k == 'move' else TINY.H[:1])]
        for i, p in enumerate(TINY.points):
            for h, H in enumerate(TINY.H):
                size = whole*10.**-i                                    # the first point carries most of the progress
                arm = lambda a, x: {'one': x*size, 'two': x*size, 'alpha_one': [0., 1.25, .5, .5], 'alpha_two': [0., .1, .2, .3, .4, .5, .6, .7], 'added': .5*size, 'alone': [.25*size]*4, 'cross': [6., 5., 4., 3., 2., 1.], 'at_floor': .1 if a == 'CP' else .2}
                arms = {**{f'R1.{k}': arm('R1', e['R1'][h]) for k in range(5)}, 'LY': arm('LY', .1), **{f'{a}.{k}': arm(a, e[a][h]+(scatter*(-1)**s if a == 'CP' else 0)) for a in ('CP', 'AN') for k in ('block', 'move')}, **{f'RI.{k}.{i}': arm('RI', e.get('RI', e['R1'])[h]+.01*i) for k in ('block', 'move') for i in range(rounds.MATCHED_DRAWS)}}
                rows[s, p, H] = {'ordinary': [size]*4, 'exact': {a: {k: v for k, v in x.items() if k != 'at_floor'} for a, x in arms.items()}, 'cut': copy.deepcopy(arms)}
    return rows, notes


def words_of_1b() -> int:
    yes, no = {'proven': True}, {'proven': False}; both = {'block': yes, 'move': yes}; flat = {'AN': [.3, .3, .3], 'R1': [.5, .6, .4]}; wrong = 0
    verdict = lambda rows, notes, final=both: stage1.mechanism_verdict(rows, notes, final, TINY)
    for want, e, scatter in (('PRESENT', {**flat, 'CP': [.5, .7, .4]}, .01), ('ABSENT', {**flat, 'CP': [.9, .62, .9]}, .01), ('not resolved', {**flat, 'CP': [.5, .7, .4]}, .2), ('not resolved', {'AN': [.3, .65, .3], 'R1': [.5, .6, .4], 'CP': [.5, .7, .4]}, .01), ('ABSENT', {**flat, 'CP': [.5, .5, .4]}, .01)):
        words, out = verdict(*made_rounds(e, scatter)); wrong += [v['word'] for v in out['versions'].values()] != [want]*3 or any(v['H'] != TINY.H[1] for v in out['versions'].values()) or sum(f'mechanism {want}' in w for w in words) != 3
    rows, notes = made_rounds({**flat, 'CP': [.5, .7, .4]}, .01, whole=-1.); words, out = verdict(rows, notes); wrong += any(v['word'] != 'not resolved' for v in out['versions'].values()) or 'nothing can be divided' not in words[0]       # ordinary training got worse
    rows, notes = made_rounds({**flat, 'CP': [.5, .7, .4]}, .01); words, out = verdict(rows, notes, {'block': yes}); wrong += set(out['versions']) != {'V1', 'V2'} or 'Version V3 was not tested, because its coupling could not be measured.' != words[2]
    wrong += abs(out['versions']['V1']['togetherness']['CP'][str(TINY.H[0])][0]-.5) > 1e-12 or abs(out['clumps']['block']['clumpiness']-1.28) > 1e-12 or abs(out['clumps']['block']['agreement_with_cross_terms']['cut']-1) > 1e-12
    for ri, idle, beyond in ((.6, 0., .1), (.7, .1, 0.), (.9, .3, -.2)):       # the matched random arm: right numbers beside the word, no say in it
        words, out = verdict(*made_rounds({**flat, 'CP': [.5, .7, .4], 'RI': [0., ri, 0.]}, .01)); v = out['versions']; wrong += any(x['word'] != 'PRESENT' or abs(x['idle_units_alone']['gap']-idle-.005) > 1e-9 or abs(x['partners_beyond_idle_units']['gap']-beyond+.005+.002) > 1e-9 for x in v.values())
        wrong += [x['clipped']['CP'] for x in v.values()] != [.5, .5, .125] or not all(f'keep {idle+.005:+.3f}' in w and 'is not coupling' in w and 'limit: CP' in w for w in words[:3]) or 'give (collected idle units) 1.20, idle units per group [0, 0, 2, 9]' not in words[3]
        shown = beyond > 0; wrong += any(x['partners_shown'] != shown for x in v.values()) or any((f'mechanism PRESENT. {stage1.NOT_SHOWN} |' in w) == shown or (stage1.NOT_SHOWN in w) == shown for w in words[:3]) or ['by the floor of the cut step: CP 10.0%, R1 20.0%' in w for w in words[:3]] != [False, True, True]
    words, out = verdict(*made_rounds({**flat, 'CP': [.5, .7, .4], 'RI': [0., .68, 0.]}, .02)); v = out['versions']['V1']; wrong += v['partners_beyond_idle_units']['gap'] < .01 or v['partners_beyond_idle_units']['lower'] > 0 or any(f'PRESENT. {stage1.NOT_SHOWN}' not in w for w in words[:3])        # a gap above 0 is not enough, its lower limit counts
    words, out = verdict(*made_rounds({**flat, 'CP': [.9, .62, .9], 'RI': [0., .7, 0.]}, .01)); wrong += any(stage1.NOT_SHOWN in w for w in words) or any(v['word'] != 'ABSENT' for v in out['versions'].values())        # only PRESENT needs the sentence
    weak = 'mechanism ABSENT. We could not measure the coupling well enough. |'; words, out = verdict(*made_rounds({**flat, 'CP': [.9, .62, .9]}, .01), {'block': no, 'move': yes}); wrong += [weak in w for w in words[:3]] != [True, True, False] or [v['proven'] for v in out['versions'].values()] != [False, False, True] or 'mechanism ABSENT |' not in words[2]      # a measure that did not pass may not end in a bare ABSENT
    words, out = verdict(*made_rounds({**flat, 'CP': [.5, .7, .4]}, .01), {'block': no, 'move': no}); wrong += any('well enough' in w for w in words) or any(v['word'] != 'PRESENT' for v in out['versions'].values())
    a, m, _ = TINY.H; e = {**flat, 'CP': [.6, .7, .4]}                    # a round that broke down: no number for that arm and H; an H without a number for random groups cannot decide, wherever it stands in the list
    for arm, lost, want, H in (('CP.block', m, 'not resolved', m), ('R1.3', m, 'PRESENT', a), ('R1.3', a, 'PRESENT', m), ('CP.block', a, 'PRESENT', m)):
        gone, notes = made_rounds(e, .01); gone[2, TINY.points[1], lost]['exact'][arm]['one'] = math.nan
        words, out = verdict(gone, notes); v = out['versions']; wrong += (v['V1']['word'], v['V1']['H']) != (want, H) or (v['V2']['word'], v['V2']['H']) != ('PRESENT', m) or ('a round broke down' in words[0]) != (want == 'not resolved')
    late = copy.deepcopy(rows)                                          # drops are added first and divided afterwards: a wild late point with little progress must hardly count
    for s in stage1.DEVELOPMENT:
        for H in TINY.H:
            for way in ('exact', 'cut'):
                late[s, TINY.points[-1], H][way]['CP.block']['one'] *= -5
    wrong += verdict(late, notes)[1]['versions']['V1']['word'] != 'PRESENT'; return wrong


def words_of_1c() -> int:
    good = {'own': .3, 'other': .28, 'q64': .3, 'exact64': .27, 'q64_as_written': .3, 'exact64_as_written': .27, 'units': 64}; flat = {**good, 'own': .06, 'other': 0., 'q64': .05, 'exact64': .02}; apart_ = {**good, 'other': .1}; noise = {**good, 'other': .09}; off = {**good, 'exact64': .1}; none = {**good, 'own': math.nan}
    wrong = sum(stage1.point_verdict([r]*3)['good'] != want for r, want in ((good, True), (flat, True), (apart_, False), (off, False), (none, False), ({**flat, 'exact64': .3}, True), ({**good, 'q64': math.nan}, False)))
    wrong += stage1.point_verdict([good, good, {**good, 'other': .15}])['good'] or not stage1.point_verdict([good, good, {**good, 'other': .2}])['good']         # the rule is for the means over the seeds
    p = TINY.points
    def climb(bad: dict, empty: dict = {}) -> tuple[dict, list, bool, list]:
        """bad: {(kind, times): points that fail}; empty: points at which the groups do not even show up again on the other half"""
        asked = []; judge = lambda times, kinds: asked.append((times, kinds)) or {(k, q): [noise if q in empty.get((k, times), ()) else apart_ if q in bad.get((k, times), ()) else good]*3 for k in kinds for q in p}
        final = stage1.ladder(judge, p); return final, *stage1.measure_verdict(final), asked
    f, words, left, asked = climb({}); wrong += not left or asked != [(1, ('block', 'move'))] or any(x['times'] != 1 or x['until'] or x['dropped'] or not x['proven'] for x in f.values()) or any('ASK' in w or 'did NOT pass its rule' in w for w in words)
    f, words, left, asked = climb({('block', 1): p[3:]}); wrong += asked != [(1, ('block', 'move')), (4, ('block',))] or f['block']['times'] != 4 or f['block']['until'] is not None or f['block']['dropped'] or f['move']['times'] != 1
    f, words, left, asked = climb({('move', 1): p[:1], ('move', 4): p[2:3]}); wrong += f['move'] | {'points': 0} != {'times': 4, 'until': p[2], 'dropped': False, 'proven': True, 'points': 0} or not any(f'at or after {p[2]} u is left out' in w for w in words)
    f, words, left, asked = climb({('move', 1): p[1:2], ('move', 4): p[1:2]}); wrong += not f['move']['dropped'] or f['move']['until'] is not None or not left or 'Version V3 was not tested, because its coupling could not be measured.' not in words
    wrong += 'ASK' in words[-1]                                         # one measure passed: the other one stays dropped, although its groups show up again
    both, goes_on = {(k, t): p[:1] for k in ('block', 'move') for t in (1, 4)}, {'times': 1, 'until': None, 'dropped': False, 'proven': False, 'points': 0}
    f, words, left, asked = climb(both); wrong += not left or any(x | {'points': 0} != goes_on for x in f.values()) or 'ASK THE OWNER BEFORE STAGE 2' not in words[-1] or 'but not with FAILS' not in words[-1] or sum('did NOT pass its rule' in w for w in words) != 2 or any('was not tested' in w for w in words)
    f, words, left, asked = climb(both, {('move', 1): p[2:3]}); wrong += f['block'] | {'points': 0} != goes_on or f['move'] | {'points': 0} != goes_on | {'times': 4}
    f, words, left, asked = climb(both, {('move', 1): p[2:3], ('move', 4): p[3:]}); wrong += not left or f['block'] | {'points': 0} != goes_on or not f['move']['dropped'] or 'Version V3 was not tested, because its coupling could not be measured.' not in words
    wrong += [stage1.shows_again({'own': a, 'other': b}) for a, b in ((.5, .1), (.5, .09), (.09, -.1), (math.nan, .5), (.5, math.nan))] != [True, False, True, False, False]
    f, words, left, asked = climb({}, both); wrong += left or words[-1] != 'STOP. Grouping is UNCLEAR: "we could not measure the coupling well enough".' or any(f'Version {v} was not tested, because its coupling could not be measured.' not in words for v in ('V1', 'V2', 'V3')); return wrong


def climbing(work: float, top: float = .9, budget: float = 3000.) -> dict:
    """A run whose accuracy goes up in a straight line and reaches .87 after `work`."""
    return {'budget': budget, 'curve': [{'u': float(u), 'updates': u, 'devA': [min(top, .87*u/work)]*3} for u in range(0, int(budget)+100, 50)], 'u_by_part': {'coupling': 30., 'grouping': 10., 'steps': 2000.}, 'regrouped_at': [60., 300., 750., 1500.], 'measured': [{'right': .99}], 'clipped': work/10000, 'at_floor': work/20000, 'broken_down': None}


def words_of_1a() -> int:
    plan = {'target': .87, 'low_target': .86}; wrong = 0
    def told(cp: dict, r1: dict):
        return stage1.gain_verdict({(v, H, a): {'rate': 1e-3, 'average': 1, 'runs': [z[H]]*4} for v in ('V1', 'V2') for H in TINY.H for a, z in (('CP', cp), ('R1', r1))}, plan, TINY.H)
    same = {H: climbing(1000) for H in TINY.H}; words, out = told(same, same); wrong += 'ASK THE OWNER' not in words[-1] or abs(out[0]['saved']) > 1e-12
    words, out = told({**same, 4: climbing(800)}, same); wrong += 'ASK' in words[-1] or abs(max(r['saved'] for r in out)-.2) > .01 or abs(out[1]['full']['saved_without_measuring']-.23) > .01            # 3 of 4 measurements before 800 u, 10 u each
    words, out = told({**same, 4: climbing(920)}, same); wrong += 'ASK THE OWNER' not in words[-1]
    wrong += 'the groups found save' not in words[0] or 'leader factors on a limit: CP 10%, R1 10%' not in words[0] or any('broke down' in w for w in words) or ['by the floor of the cut step: CP 4.6%, R1 5.0%' in w for w in words[:-1]].count(True) != 1 or 'floor' in words[0]
    ended = climbing(1000); ended = ended | {'curve': [q for q in ended['curve'] if q['u'] <= 700], 'broken_down': 'why'}; late = climbing(1000); late = late | {'curve': [q for q in late['curve'] if q['u'] <= 1200], 'broken_down': 'why'}
    words, out = told({**same, 4: ended}, {**same, 4: late}); wrong += 'broke down: CP 4, R1 4' not in words[1] or out[1]['full']['work_CP'] != [3000.]*4 or out[1]['full']['missed_R1'] or abs(out[1]['full']['work_R1'][0]-1000) > 1 or 'broke down' in words[0]        # ended before the target: missed; after it: the work to the target stands
    low = climbing(1000, .863); words, out = told({H: climbing(700, .865) for H in TINY.H}, {H: low for H in TINY.H}); wrong += 'low' not in out[0] or out[0]['full']['missed_R1'] != 4 or out[0]['full']['saved'] != 0 or not .29 < out[0]['saved'] < .31 or '1.0 point below' not in words[0]
    runs = {3e-4: climbing(1500), 1e-3: climbing(900), 3e-3: climbing(5000, .88)}; wrong += stage1.fast_rate(runs, .87)[0] != 1e-3; wrong += stage1.fast_rate({3e-4: climbing(9000), 1e-3: climbing(8000), 3e-3: climbing(9000)}, .87)[0] != 1e-3          # all miss: the higher accuracy
    asked = []; make = lambda rate, seed: asked.append((rate, seed)) or climbing(700, .9, 2500.); q = stage1.ordinary_target({3e-4: climbing(700, .89), 1e-3: climbing(700, .9), 3e-3: climbing(700, .8)}, make, stage1.Scale())
    wrong += asked != [(1e-3, s) for s in (202, 203, 204, 205)] or abs(q['target']-.897) > 1e-9 or abs(q['low_target']-.89) > 1e-9 or abs(q['budget']-5*745) > 1; quick = stage1.ordinary_target(runs, lambda *_: climbing(100, .9, 2500.), stage1.Scale()); wrong += quick['budget'] != 2500
    wrong += stage1.ordinary_target(runs, lambda *_: climbing(1900, .9, 2500.), stage1.Scale())['budget'] != 5000
    def of_units(*right: float, **more) -> tuple[str, bool]:
        names = ('block, at 2%', 'block, at the end', 'move, at 2%', 'move, at the end'); return stage1.planted_verdict({f'{n}, x{t}': {'right': x, 'live': 1000} for t, z in ((1, right), (4, more['x4'])) for n, x in zip(names, z)}, more['decide'])
    fine, bad = (.97,)*4, (.949, .97, .97, .97); wrong += [of_units(*z, x4=y, decide=d)[1] for z, y, d in ((fine, fine, False), (fine, bad, False), (bad, fine, False), (bad, bad, False), (fine, bad, True), (bad, fine, True), (bad, bad, True), (bad, (.96, .9, .97, .97), True))] != [True, True, False, False, False, True, False, False]
    wrong += stage1.MORE_DRAWS_DECIDE is not True or any(('noise of the measure' in of_units(*z, x4=y, decide=True)[0]) != want for z, y, want in ((bad, fine, True), (fine, fine, False), (bad, bad, False), (fine, bad, False))) or any(stage1.planted_verdict({}, k)[1] for k in (True, False))
    part = [['u of steps', 1.]]; c, r = ({'rounds': [part], 'start': {'u of steps': 3.}, 'group_sizes': [8], 'shares': [{'spreads_away': x} for x in (1., -2.)]} for _ in 'cr'); rows = lambda **new: {(v, a): ({**c, **new} if a == 'CP' else {**r, 'shares': []}) for v in ('V2', 'V3') for a in ('CP', 'R1')}
    wrong += [stage1.shuffled_verdict(rows(**new), 8)[1] for new in ({}, {'shares': [{'spreads_away': 6.}]}, {'rounds': [[['u of steps', 1.01]]]}, {'group_sizes': [7, 8]}, {'shares': []}, {'rounds': [part, part]}, {'start': {}})] != [True]+[False]*6; return wrong


def check_words() -> None:
    tell('verdicts on made-up numbers', [('1a wrong', words_of_1a(), 0, 'below'), ('1c wrong', words_of_1c(), 0, 'below'), ('1b wrong', words_of_1b(), 0, 'below')])


# ---- records

def refused(act, *text) -> bool:
    try:
        act(); return False
    except records.Refused as stop:
        return all(t in str(stop) for t in text)
    except Exception:                                                   # it went on and fell over later
        return False


def two_jobs(f: Path) -> int:
    """Two jobs of one part at once: the later one writes nothing. The machine stands in every row. Two parts go on with numbers of an earlier one and must refuse if it was made with other code."""
    made = []; act = lambda: made.append(1) or {'x': 5}; p, q = records.Part(f, 'd', code='1', machine='A'), records.Part(f, 'd', code='1', machine='B'); p.do('k', act); before = p.file.read_bytes()
    wrong = not refused(lambda: q.do('k', act), 'another job') or not refused(lambda: quiet(lambda: q.finish(['x'], True, True)), 'another job') or len(made) != 1 or q.summary.exists() or p.file.read_bytes() != before; p.do('m', act)
    q = records.Part(f, 'd', code='1', machine='B'); sly = lambda: p.do('n', act); wrong += not refused(lambda: q.do('o', sly), 'another job') or set(records.Part(f, 'd', code='1').rows) != {'k', 'm', 'n'}        # the other job writes while this one computes
    q = records.Part(f, 'd', code='1', machine='B'); q.do('o', act); wrong += [r['machine'] for r in q.rows.values()] != ['A']*3+['B']; said = quiet(lambda: q.finish(['good'], True, True))[1]; wrong += 'different machines (A, B)' not in said or records.needed(f, 'd')['machines'] != ['A', 'B']
    old, new = records.Part(f, 'e', code='1'), records.Part(f, 'e', code='2'); wrong += old.needs('d', same_code=True)['words'][0] != 'good' or not refused(lambda: new.needs('d', same_code=True), 'other code', 'aside') or new.needs('d')['passed'] is not True or new.earlier != {'d': '1'}
    for part, before in ((stage1.gain, 'planted'), (stage1.mechanism, 'measure')):
        quiet(lambda: records.Part(f, before, code='1').finish(['good'], True, True, plan={}, final={})); wrong += not refused(lambda: part(records.Part(f, part.__name__, code='2'), None, TINY), before, 'other code')
    return int(wrong)


def check_records() -> None:
    wrong = 0
    with tempfile.TemporaryDirectory() as f:
        f = Path(f); p = records.Part(f, 'a', code='1'); made = []; act = lambda: made.append(1) or {'x': 5}; p.do('k', act); p.do('k', act); wrong += made != [1]
        q = records.Part(f, 'a', code='1'); wrong += q.do('k', act)['x'] != 5 or made != [1]; wrong += not refused(lambda: records.Part(f, 'a', code='2'), 'begun with other code')
        whole = q.file.read_text(); q.file.write_text(whole+'{"key": "torn"'); q = records.Part(f, 'a', code='1'); wrong += set(q.rows) != {'k'} or q.file.read_text() != whole
        q.file.write_text(whole+whole); wrong += not refused(lambda: records.Part(f, 'a', code='1'), 'twice'); q.file.write_text('{"key"\n'+whole); wrong += not refused(lambda: records.Part(f, 'a', code='1'), 'broken'); q.file.write_text(whole)
        try:
            records.Part(f, 'a', minutes=0, code='1').do('new', act); wrong += 1
        except records.Unfinished:
            pass
        wrong += not refused(lambda: records.needed(f, 'a'), 'finished first'); quiet(lambda: q.finish(['good'], True, True)); wrong += not refused(lambda: records.Part(f, 'a', code='9'), 'is not run again', 'good') or records.needed(f, 'a')['words'] != ['good'] or not refused(lambda: q.finish(['x'], True, True), 'there already')
        for k, code in enumerate(('1', '2', '3'), 1):
            p = records.Part(f, 'b', code=code); said = quiet(lambda: p.finish(['bad'], False, True))[1]; wrong += p.attempt != k or (records.STOP in said) != (k == 3) or not refused(lambda: records.needed(f, 'b'), 'did not pass')
            wrong += not refused(lambda: records.Part(f, 'b', code=code), 'after two repairs' if k == 3 else 'this very code')
        wrong += not refused(lambda: records.Part(f, 'b', code='4'), 'UNCLEAR', 'our implementation did not pass its own checks')
        p = records.Part(f, 'c', code='1'); quiet(lambda: p.finish(['not measured'], False, False)); wrong += not refused(lambda: records.Part(f, 'c', code='2'), 'is not run again') or not refused(lambda: records.needed(f, 'c'), 'not measured')
        try:
            wrong += two_jobs(f)
        except Exception as stop:                                       # stopped where it should have gone on
            wrong += 1; print('  ', repr(stop)[:200])
    tell('records and refusals', [('wrong', wrong, 0, 'below')])


# ---- rounds against autograd

SMALL = TINY._replace(width=16, H=(2, 4, 8), points=(20, 40, 60, 80), test=400, other=200)


def small_source() -> data.Data:
    """In 64 bits; the first input of every image carries its number, so that the images used can be told."""
    d = data.features(data.made_up((4000, 50, 50), pixels=30, dtype=DOUBLE), 3, 16); d.x[:, 0] = torch.arange(len(d.x))*1e-6; return d


def small_bench() -> rounds.Bench:
    return rounds.Bench(small_source(), 3, SMALL)


def by_autograd(b: rounds.Bench, state: dict, images: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Adam on the weights where keep is 1, one row of images per step, from a save point; returns the new weights."""
    flat = state['w'].clone().requires_grad_(); adam = torch.optim.Adam([flat], lr=rounds.RATE); adam.state[flat] = {'step': torch.tensor(float(state['done'])), 'exp_avg': state['m'].clone(), 'exp_avg_sq': state['v'].clone()}
    for h, i in enumerate(images):
        adam.param_groups[0]['lr'] = rounds.RATE*min(1, (state['done']+h+1)/100); adam.zero_grad(); cross_entropy(reference(flat, b.shape, b.data.x[i]), b.data.t[i]).backward(); old = flat.detach().clone(); adam.step(); flat.data.copy_(torch.where(keep > 0, flat.data, old))
    return flat.detach()


def check_rounds() -> None:
    double = lambda x: torch.tensor(x, dtype=DOUBLE); b = small_bench(); S, p, H = b.shape, 40, 4; state = b.states[p]; free = b.free; x, y = b.data.x[free:], b.data.t[free:]; loss = lambda flat: float(cross_entropy(reference(flat, S, x), y)); rows = b.images(p, H); labels = grouping.random_labels(4, 16, GPUS, data.rng(1, 'test')); numbers = []
    weights = Weights(S, torch.ones(S.size, dtype=DOUBLE)); weights.c.zero_(); ordinary = [loss(state['w'])-loss(by_autograd(b, state, own.view(H, BATCH), weights.flat)) for own in rows[0]]; numbers.append(('ordinary steps', apart(double(b.ordinary(p, H, rows[0])), double(ordinary)), 1e-8, 'below'))
    out = b.one_round(p, H, labels, True, rows); moves, alone = [], []
    for g in range(GPUS):
        own = Weights(S, torch.zeros(S.size, dtype=DOUBLE)); own.W[labels == g] = 1; own.b[labels == g] = 1; own.U[labels[-1] == g] = 1; new = by_autograd(b, state, rows[0][g].view(H, BATCH), own.flat); moves.append(new-state['w']); alone.append(loss(state['w'])-loss(new))
    numbers += [('groups alone', apart(double(out['alone']), double(alone)), 1e-8, 'below'), ('all changes added', abs(out['added']/(loss(state['w'])-loss(state['w']+sum(moves)))-1), 1e-8, 'below')]
    J = torch.stack([torch.func.jvp(lambda f: reference(f, S, x), (state['w'],), (m,))[1] for m in moves]); q = reference(state['w'], S, x).softmax(1); C = torch.diag_embed(q)-q[:, :, None]*q[:, None]; A = torch.einsum('vxc,xcd,wxd->vw', J, C, J); i, j = torch.triu_indices(4, 4, 1)
    numbers.append(('cross terms D_g H D_g', apart(double(out['cross']), A[i, j]**2/(A.diagonal()[i]*A.diagonal()[j])), 1e-8, 'below'))
    lead = rows[1].flatten(); o = lambda f: reference(f, S, b.data.x[lead]); o0 = o(state['w']); push = torch.stack([o(state['w']+m)-o0 for m in moves]); q = o0.softmax(1); C = torch.diag_embed(q)-q[:, :, None]*q[:, None]; A = torch.einsum('vxc,xcd,wxd->vw', push, C, push)/len(lead); r = torch.einsum('vxc,xc->v', push, b.data.t[lead]-q)/len(lead); rho = .05*A.diagonal().mean()
    solved = torch.linalg.solve(A+rho*torch.eye(4, dtype=DOUBLE), r+rho/4); alpha = solved.clamp(0, 1.25); usual, leaders.CLIP = leaders.CLIP, 1e9       # on this tiny net all factors sit on the upper limit; once without it, so that the solution itself is seen
    try:
        wide = b.one_round(p, H, labels, True, rows)
    finally:
        leaders.CLIP = usual
    numbers += [('leader step without the upper limit', abs(wide['one']/(loss(state['w'])-loss(state['w']+sum(a*m for a, m in zip(solved.clamp_min(0), moves))))-1), 1e-8, 'below'), ('its free factors', int((solved > 0).sum()), 2, 'above')]
    numbers.append(('after the leader step', abs(out['one']/(loss(state['w'])-loss(state['w']+sum(a*m for a, m in zip(alpha, moves))))-1), 1e-8, 'below'))

    engine = Trainer(Setting('R1', 3, rounds.RATE, 80, H=H, version='V3'), b.data, S); engine.load({**state, 'move': state['moves'][H]}); engine.set_groups(labels); engine.stream = rounds.Given(rows[0]); engine.draws['passes'] = data.rng(3, f'passes {p} {H}'); engine.local_phase(); engine.stream = rounds.Given(rows[1]); engine.merge(engine.lead())
    cut = b.one_round(p, H, labels, False, rows); numbers += [('cut round with two directions against the engine itself', abs(cut['two']/(loss(state['w'])-b.loss(engine.w))-1), 1e-8, 'below'), ('its share of images on the floor, and one for exact steps', abs(cut['at_floor']-engine.floor_share()['at_floor'])+('at_floor' in out), 0, 'below')]; layer = b.one_round(p, H, None, True, rows); own = Weights(S, torch.zeros(S.size, dtype=DOUBLE)); own.W[1] = 1; own.b[1] = 1
    numbers.append(('layer group alone', abs(layer['alone'][1]/(loss(state['w'])-loss(by_autograd(b, state, rows[0][1].view(H, BATCH), own.flat)))-1), 1e-8, 'below')); again = b.one_round(p, H, labels, True, rows); numbers.append(('a round leaves the save point as it was', abs(again['one']-out['one'])+abs(again['added']-out['added']), 0, 'below'))

    solve = leaders.Pool.solve
    def broken(self):
        raise BrokenDown('made up')
    leaders.Pool.solve = broken
    try:
        lost = b.one_round(p, H, labels, False, rows)
    finally:
        leaders.Pool.solve = solve
    numbers.append(('a round without a leader solution: numbers in place of nan, or others changed', sum(not math.isnan(x) for x in (lost['one'], lost['two'], *lost['alpha_one'], *lost['alpha_two']))+(lost['added'] != cut['added'])+(lost['cross'] != cut['cross'])+(len(lost['alpha_two']) != 2*GPUS), 0, 'below'))
    seen = []; true = coupling.forward; coupling.forward = lambda w, x, first=0: seen.append(x[:, 0].clone()) or true(w, x, first)
    try:
        for kind in ('block', 'move'):
            seen.clear(); others = b.measure(p, kind, H, 1, 'test')[1]; used = torch.cat(seen); held = b.data.x[free:, 0]; outside = b.data.x[others, 0]
            numbers.append((f'{kind}: pool images among the images of the loss or of the exact values', int(torch.isin(used, torch.cat([held, outside])).sum())+int(torch.isin(outside, held).sum()), 0, 'below')); numbers.append(('pool images seen', len(used), SMALL.sizes[kind].images, 'above'))
    finally:
        coupling.forward = true
    numbers.append(('images of the loss used in a round', int((torch.cat([r.flatten() for r in rows]) >= free).sum()), 0, 'below')); last = b.states[p]; step = b.states[p]['moves'][H]
    run = Trainer(Setting('OR', 3, rounds.RATE, 80), small_source(), S); [run.ordinary() for _ in range(p-H)]; old = run.w.flat.clone(); [run.ordinary() for _ in range(H)]; numbers += [('save point against a run of its own', apart(last['w'], run.w.flat), 1e-12, 'below'), ('its last move', apart(step, run.w.flat-old), 1e-9, 'below')]
    q = torch.rand(400, 400, dtype=DOUBLE, generator=data.rng(1, 'pairs')); q = (q+q.T).fill_diagonal_(0); label = torch.arange(400) % 4; numbers.append(('extra share of pairs against that of all units', abs(rounds.extra_of_pairs(q, label)[1]-grouping.extra_share(q, label.view(4, 100), GPUS)), 1e-9, 'below'))
    usual = np.mean([rounds.extra_of_pairs(q[:64, :64], label[torch.randperm(64, generator=data.rng(k, 'z'))])[0] for k in range(300)]); numbers.append(('random groups of 64 units, extra share', abs(usual), .005, 'below')); tell('single rounds and measurements', numbers)
    out = [b.judged(p, kind, H, t) for kind in ('block', 'move') for t in (1, 2)]; tell('coupling judged, tiny net', [('numbers that are not there', sum(math.isnan(v) for r in out for k, v in r.items() if isinstance(v, float)), 0, 'below'), ('units', min(r['units'] for r in out), 8, 'above')])


def check_idle() -> None:
    """The matched random arm of Stage 1b: as many idle units in every group as the coupling groups have, otherwise random partners; the other arms stay as they are without it."""
    width, still = 64, torch.zeros(1, 64, dtype=torch.bool); label = torch.arange(64)[None] % 4; still[0, :32:4] = True; still[0, 1:9:4] = True; g = data.rng(1, 'idle'); n = 4000; seen = torch.zeros(64, 4, dtype=DOUBLE); wrong = 0
    for _ in range(n):
        z = grouping.same_idle(label, still, g); seen += torch.nn.functional.one_hot(z[0], 4); wrong += not torch.equal(z[still], label[still]) or not torch.equal(z.sort().values, label.sort().values)
    live = ~still[0]; chance = torch.bincount(label[0][live], minlength=4)/live.sum(); numbers = [('draws with an idle unit moved or a group of another size', wrong, 0, 'below'), ('chance of every live unit to be in every group, largest gap in spreads', float(((seen[live]/n-chance)/(chance*(1-chance)/n).sqrt()).abs().max()), 5, 'below')]
    on = torch.ones(256, dtype=DOUBLE); on.view(4, 64)[:, ::4] = 0; q = (.1*on[:, None]*on).fill_diagonal_(0); even = grouping.agreement(coupling.Coupling(q, [q, q], [q, q]), 4, GPUS, data.rng(3, 'even'))
    numbers += [('even coupling, a quarter of the units idle: extra share of the groups found', even['other'], .3, 'above'), ('the same without what unequal strength gives', abs(even['other_beyond_strength']), .03, 'below')]
    final = {'block': {'times': 1, 'until': None}, 'move': {'times': 1, 'until': SMALL.points[2]}}

    def groups(draws: int) -> tuple[dict, list]:
        b = small_bench(); g = data.rng(2, 'silent'); old, rounds.MATCHED_DRAWS = rounds.MATCHED_DRAWS, draws
        for state in b.states.values():                                 # a quarter of the units is silenced by hand
            w = Weights(b.shape, state['w'])
            for l in range(4):
                w.b[l, torch.randperm(16, generator=g)[:4]] = -1e4
        try:
            made, note = b.groups(final); return made, note['measurements']
        finally:
            rounds.MATCHED_DRAWS = old
    (made, notes), (plain, _) = groups(2), groups(0); wrong = other = 0; moved = []
    for m in notes:
        arms = made[m['point']][m['H']]
        if not m['left_out']:
            c, count = arms[f'CP.{m["kind"]}'], sum(m['idle_per_group']); wrong += not 16 <= count < 40 or 'RI' in ''.join(m['between'])
            for k in range(2):
                r = arms[f'RI.{m["kind"]}.{k}']; moved.append(float((r != c).double().sum()/(64-count))); wrong += any(int((r == g).sum()) != 16 or [int((r[l] == g).sum()) for l in range(4)] != [4]*4 for g in range(4))
    for p, by_H in plain.items():
        for H, arms in by_H.items():
            wrong += {a for a in made[p][H] if a.startswith('RI')} != {f'RI.{k}.{i}' for k in ('block', 'move') for i in range(2)}; other += any(not (z is None and made[p][H][a] is None) and not torch.equal(z, made[p][H][a]) for a, z in arms.items())
    held = made[SMALL.points[3]][2]['RI.move.0']; wrong += not torch.equal(held, made[SMALL.points[1]][2]['RI.move.0']) or sum(m['left_out'] for m in notes) != 6
    tell('matched random arm', numbers+[('wrong groups on a tiny net with silent units', wrong, 0, 'below'), ('other arms changed by it', other, 0, 'below'), ('live units with another group than in CP, least share', min(moved), .4, 'above')])


# ---- planted net

def check_planted() -> None:
    """The planted net is four nets: ordinary training gives the same as four small nets trained alone."""
    images = data.made_up((3000, 200, 200), pixels=30, dtype=DOUBLE); net = planted.planted_net(images, 5, 32); t = Trainer(Setting('OR', 5, 3e-3, 400), net.data, net.shape, mask=net.mask); small = Shape(width=8); worst, alone = 0., []; k = 8
    def cut(w: Weights, h: int) -> torch.Tensor:
        own = [torch.arange(h*k, h*k+k)]+[torch.nonzero(row == h).flatten() for row in net.home]; out = Weights(small, torch.zeros(small.size, dtype=DOUBLE))
        for l in range(4):
            out.W[l] = w.W[l][own[l+1]][:, own[l]]; out.b[l] = w.b[l][own[l+1]]
        out.U.copy_(w.U[own[4]][:, h*10:h*10+10]); out.c.copy_(w.c[h*10:h*10+10]); return out.flat
    for h in range(GPUS):
        d = data.Data(net.data.x[:, h*k:h*k+k], net.data.t[:, h*10:h*10+10], net.data.sizes); s = Trainer(Setting('OR', 5, 3e-3, 400), d, small); s.w.flat.copy_(cut(t.w, h)); alone.append(s)
    for _ in range(30):
        t.ordinary(); [s.ordinary() for s in alone]
    worst = max(apart(cut(t.w, h), s.w.flat) for h, s in enumerate(alone)); score = abs(t.accuracy(t.w, 3000, 3200)-np.mean([s.accuracy(s.w, 3000, 3200) for s in alone])); rows = torch.cat([net.data.x[:, h*k:h*k+k] for h in range(GPUS)])
    numbers = [('against four small nets trained alone, 30 steps', worst, 1e-10, 'below'), ('accuracy against the mean of the four', score, 1e-12, 'below'), ('units of a net per layer, largest gap from a quarter', int((torch.stack([(net.home == h).sum(1) for h in range(4)])-8).abs().max()), 0, 'below'), ('nets with the same image order', 4-len({tuple(net.data.t[:50, h*10:h*10+10].argmax(1).tolist()) for h in range(4)}), 0, 'below')]
    lots = data.rng(1, 'x'); home = net.home; wrong = grouping.random_labels(4, 32, 4, lots); live = torch.ones(4, 32, dtype=torch.bool); numbers += [('right groups under other names', planted.right((home+1) % 4, home, live)[0], 1, 'above'), ('random groups', planted.right(wrong, home, live)[0], .45, 'below')]
    tell('planted net', numbers)


# ---- the whole chain

class Interrupted(records.Part):
    """Ends after a few new items, like a job that is stopped."""
    items = 10**9

    def do(self, key, act):
        if key not in self.rows:
            if Interrupted.items <= 0:
                raise records.Unfinished('stopped by the test')
            Interrupted.items -= 1
        return super().do(key, act)


def bare(folder: Path, name: str) -> dict:
    drop = lambda x: {k: drop(v) for k, v in x.items() if k not in ('when', 'took', 'seconds', 'code', 'code_of_earlier_parts', 'gpu_hours_of_items')} if isinstance(x, dict) else [drop(v) for v in x] if isinstance(x, list) else x
    return json.loads(json.dumps(drop([json.loads(r) for r in (folder/f'{name}.1.jsonl').read_text().splitlines()]+[json.loads((folder/f'{name}.1.json').read_text())])).replace('NaN', 'null'))


def check_chain() -> None:
    names = list(stage1.PARTS); wrong = []; stage1.Part = Interrupted
    stage1.TINY = small = TINY._replace(H=(2, 4), least=200, most=400, sizes={'block': coupling.Size(1024, 1024, 4096), 'move': coupling.Size(1024, 1024)})        # 4 times more must fit into the training images
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        a, b = Path(a), Path(b); go = lambda name, folder: quiet(lambda: stage1.run(name, 'tiny', folder))
        for name in names[1:]:
            code, said = go(name, a); wrong += [f'{name} ran before its turn'] if code != 4 or 'finished first' not in said else []
        for i, name in enumerate(names):
            t = time.perf_counter(); code, said = go(name, a); print(f'   {name}: exit {code}, {time.perf_counter()-t:.0f} s', *said.splitlines()[1:-1], sep='\n      ', flush=True)
            failed = code == 1 and name in ('planted', 'measure')       # a tiny net with few draws may fail honestly; then the next part must refuse, and the test goes on with a summary set to passed by hand
            wrong += [f'{name} exit {code}'] if code and not failed else []; files = {f: f.read_bytes() for f in a.iterdir()}; again, said = go(name, a)
            wrong += [f'{name} ran twice'] if again != 4 or ('this very code' if failed and name == 'planted' else 'is not run again') not in said or files != {f: f.read_bytes() for f in a.iterdir()} else []
            for items in (1, 3, 5, 10**9):                              # the same with interruptions
                Interrupted.items = items; code, said = go(name, b)
                if code == (1 if failed else 0):
                    break
                wrong += [f'{name}: exit {code} instead of 3'] if code != 3 or 'NOT FINISHED' not in said else []
            Interrupted.items = 10**9; wrong += [f'{name}: other numbers after interruptions'] if bare(a, name) != bare(b, name) else []
            if failed:
                code, said = go(names[i+1], a); wrong += [f'{names[i+1]} ran although {name} failed'] if code != 4 or 'did not pass' not in said else []
            if failed or name == 'measure':                             # 1b then always gets both measures, one of them with late measurements left out
                new = json.loads((a/f'{name}.1.json').read_text()) | {'passed': True}
                if name == 'measure':
                    new['final'] = {'block': {'times': 1, 'until': None, 'dropped': False, 'proven': True}, 'move': {'times': 4, 'until': small.points[2], 'dropped': False, 'proven': False}}
                for f in (a, b):
                    (f/f'{name}.1.json').write_text(json.dumps(new))
        end, first = json.loads((a/'mechanism.1.json').read_text()), json.loads((a/'mechanism.1.jsonl').read_text().splitlines()[0]); late = [m['left_out'] for m in first['measurements'] if m['kind'] == 'move']
        wrong += ['1b: a version or a left-out measurement is missing'] if set(end['versions']) != {'V1', 'V2', 'V3'} or late != [False]*4+[True]*4 or any(m['left_out'] for m in first['measurements'] if m['kind'] == 'block') else []
        wrong += ['1b does not know which measure passed its rule'] if [end['versions'][v]['proven'] for v in ('V1', 'V2', 'V3')] != [True, True, False] else []
        shares = [s for v in json.loads((a/'shuffled.1.json').read_text())['shares'].values() for s in v]; wrong += ['the shuffled coupling found no groups of its own'] if not all(s['shuffled_coupling_inside'] > s['true_coupling_inside'] for s in shares) else []
    if wrong:
        print('  ', wrong)
    tell('whole chain on made-up images, with interruptions', [('wrong', len(wrong), 0, 'below')]); check_files()


def check_files() -> None:
    """The real images: only the two training files are asked for, and full-size parts do not start without a GPU."""
    asked = []; g = np.random.default_rng(0); fake = {'train-images-idx3-ubyte.gz': g.integers(0, 256, (60000, 28, 28), dtype=np.uint8), 'train-labels-idx1-ubyte.gz': np.repeat(np.arange(10), 6000).astype(np.uint8)}; read, home, there = data.read, data.campaign, torch.cuda.is_available
    try:
        with tempfile.TemporaryDirectory() as f:
            data.read = lambda name: asked.append(name) or fake[name]; data.campaign = lambda: Path(f); images = stage1.load_images('real', 'cpu'); torch.cuda.is_available = lambda: False; code, said = quiet(lambda: stage1.run('shuffled', 'random', Path(f)))
    finally:
        data.read, data.campaign, torch.cuda.is_available = read, home, there
    tell('files', [('files other than the two training files', len(set(asked)-set(fake)), 0, 'below'), ('images', len(images.pixels), 60000, 'above'), ('started without a GPU', int(code != 4 or 'needs a GPU' not in said), 0, 'below')])


def main(argc: int, *argv: str) -> int:
    every = {'words': check_words, 'records': check_records, 'rounds': check_rounds, 'idle': check_idle, 'planted': check_planted, 'chain': check_chain}
    if argc < 2:
        print(__doc__); return 2
    for k in (every if argv[1] == 'all' else argv[1:]):
        t = time.perf_counter(); every[k](); print(f'   {time.perf_counter()-t:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
