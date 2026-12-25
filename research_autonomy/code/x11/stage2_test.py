"""Self test of stage2.py on made-up numbers and made-up images. No real image is read, and every call for a t10k file fails.
usage: python stage2_test.py all | rules whole refusals files chain      (all: about 5 minutes on two CPU threads)
       python stage2_test.py faults        puts known faults into copies of stage2.py, two at a time, and asks whether the four fast checks notice them (about 6 minutes)
rules: ranking, target, step 9.6, on curves written by hand. whole: all parts at the real grid with a trainer that only pretends, so that every choice and every number of runs is known. chain: all parts with real training of a tiny net, interrupted, and once with other dev-B images."""
import contextlib
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import coupling
import data
import marks
import records
import stage2
from checks import tell
from engine import COUPLING_AT, GROUP_ARMS, Trainer
from net import Shape, Weights, forward, start_weights
from stage2 import AVERAGES, DEVELOPMENT, Choice, Scale

HERE = Path(__file__).parent
marks.REFUSED_BARS_WORKS = True         # with a reserve of 40 "freeze" stops if a rival had to go without a value; the tests of that size go on here, and one test looks at the stop


def quiet(act):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = act()
    return result, out.getvalue()


def no_test_images(name, *_, **__):
    raise AssertionError(f'the self test asked for {name}')


data.read = no_test_images


# ---- runs written by hand

def curve(need: float, top: float, budget: float, every: float = None, end: float = math.inf, fast: int = 1) -> list:
    """Accuracy in a straight line from top - 0.1 to top at `need` u, for the averaging time in place `fast`; the others are slower. dev-B lies a little higher, by another amount for each averaging time. The last scoring lies after the end of the budget."""
    every = every or .005*budget; us = [k*every for k in range(1, int(budget/every)+2)]; slower = ((1., 1.1, 1.2), (1.1, 1., 1.2), (1.2, 1.1, 1.))[fast]
    return [{'u': u, 'updates': int(u), 'devA': [top-.1*max(0., 1-u/(need*f)) for f in slower], 'devB': [more+top-.1*max(0., 1-u/(need*f)) for f, more in zip(slower, MORE)]} for u in us if u <= end]


MORE = (.001, .003, .005)                               # dev-B above dev-A, for each averaging time


def hand(need: float, top: float = .9, budget: float = 5000., **more) -> dict:
    return {'budget': budget, 'curve': curve(need, top, budget), 'halves': [{'u': f*budget, 'point': p, 'own': 1., 'other': .9} for p, f in enumerate(COUPLING_AT, 1)], 'left_out': [], 'broken_down': None, **more}


def own_curves(*parts) -> dict:
    """A run by hand with another (need, top) for each averaging time."""
    r = hand(1); r['curve'] = [{**p, 'devA': [top-.1*max(0., 1-p['u']/need) for need, top in parts]} for p in r['curve']]; return r


def check_rules() -> None:
    """target .897 is reached at 0.97 of `need` by a run that climbs to .9"""
    wrong, W, T = [], 5000., .897; say = lambda name, good: wrong.append(name) if not good else None; a, b, c = (Choice('CP', 'V2', H, 1e-3) for H in (8, 32, 128)); near = lambda x, y: abs(x-y) < 1e-6*max(1, abs(y))
    fill = lambda **k: {(z, s): v for z, rows in ((a, k['a']), (b, k['b'])) for s, v in zip(DEVELOPMENT, rows)}; at = lambda runs, z, t=T: stage2.place(runs, z, DEVELOPMENT, t, W)
    runs = fill(a=[hand(1000)]*4, b=[hand(500)]*2+[hand(1500)]*2); p = at(runs, a); say('work and averaging time', near(math.exp(p.log_work), 970) and p.average == 1); say('mean log work, not mean work', stage2.ranked(runs, [a, b], DEVELOPMENT, T, W)[0] == b and near(math.exp(at(runs, b).log_work), .97*math.sqrt(500*1500)))
    runs = fill(a=[hand(1000)]*3+[hand(1000, .89)], b=[hand(1400)]*4); say('a miss counts with W', near(math.exp(at(runs, a).log_work), (970**3*5000)**.25) and stage2.ranked(runs, [a, b], DEVELOPMENT, T, W)[0] == b); say('lowest work, not accuracy', stage2.ranked(fill(a=[hand(1000, .95)]*4, b=[hand(200)]*4), [a, b], DEVELOPMENT, T, W)[0] == b)
    say('ordinary runs of 3,900 u: a miss counts with W', stage2.work(hand(1000, .89, 3900.), 1, T, W) == (5000., False)); say('tie: accuracy', stage2.ranked(fill(a=[hand(1000, .88)]*4, b=[hand(1000, .885)]*4), [a, b], DEVELOPMENT, T, W)[0] == b)
    slow = hand(1000); slow['curve'] = [{**q, 'devA': [q['devA'][2], q['devA'][0], q['devA'][1]]} for q in slow['curve']]; say('averaging time chosen by work', at(fill(a=[slow]*4, b=[slow]*4), a).average == 2)
    ended = lambda end: {**hand(1000), 'curve': curve(1000, .9, W, end=end), 'broken_down': 'why'}; say('broken down after the target counts, before it is a miss', stage2.work(ended(1100), 1, T, W)[1] and stage2.work(ended(900), 1, T, W) == (W, False))
    pool = [Choice('OR', batch=k, rate=r) for k in (128, 512, 2048) for r in (1e-3, 2e-3, 4e-3)]; runs = {(z, 1): hand(100*(i+1)) for i, z in enumerate(pool)}
    say('the best 6, one of every batch size', set(stage2.go_on(runs, pool, T, W, *stage2.rule('OR'))) == set(pool[:4])|{pool[6]}|{pool[4]} and stage2.go_on(runs, pool, T, W, 2) == pool[:2] and len(stage2.go_on(runs, pool, T, W, 4, lambda z: z.batch)) == 4)
    best, i, t = stage2.aims({(z, s): hand(100, top) for z, top in ((pool[0], .9), (pool[1], .91)) for s in DEVELOPMENT}, W); say('target: 0.3 points below the most accurate', best == pool[1] and near(t, .907))

    # step 9.6: two versions; need and top for CP and R1 in each
    def settled(cp1, cp2, r1=(900, .9), r2=(900, .9), change=lambda rows: None, **more):
        rows = {(Choice(arm, v, 8, 1e-3), s): {**hand(need, top[s-1] if isinstance(top, tuple) else top), **(more if arm == 'CP' else {})} for arm, v, (need, top) in (('CP', 'V1', cp1), ('CP', 'V2', cp2), ('R1', 'V1', r1), ('R1', 'V2', r2)) for s in DEVELOPMENT}
        change(rows); return stage2.settle(rows|{(z, s): hand(800) for z in (pool[0], Choice('LS', H=8)) for s in DEVELOPMENT}, {'aim': {'devA': T, 'devB': T+.001}, 'budget': W, 'measuring': {v: {'times': 4, 'until': None, 'proven': v == 'V1'} for v in ('V1', 'V2')}}, Scale())
    x = settled((1000, .9), (800, .9)); say('version, no lower target', (x['version'], x['target']['lower_by'], x['no_race'], x['target']['devA'], x['settings']['R1b']['version']) == ('V2', 0, None, T, 'V1')); say('no R1b if the best version of random groups is the chosen one', 'R1b' not in settled((1000, .9), (800, .9), r1=(1000, .9))['settings'])
    x = settled((1000, .9), (800, .9), (700, .9), (900, .9)); say('R1b', x['settings']['R1b']['version'] == 'V1' and x['settings']['R1b']['arm'] == 'R1b' and x['settings']['R1']['version'] == 'V2' and x['settings']['CP']['average'] == 1 and x['proven'] is False and x['seeds'] == 20)
    x = settled((800, .9), (900, .9), (810, .9), (1400, .9)); say('the version is the one with the least work of coupling groups, not with the best ratio', x['version'] == 'V1' and x['development']['V2']['random_over_coupling'] > x['development']['V1']['random_over_coupling'])
    miss = (.9, .9, .894, .894); one = (.9, .9, .9, .894)
    say('one miss in one version: the target stays', settled((1000, miss), (800, one))['no_race'] is None); x = settled((1000, miss), (800, miss)); say('two misses in every version: 0.5 points lower', x['target']['lower_by'] == .005 and near(x['target']['devA'], .892) and near(x['target']['devB'], .893) and x['no_race'] is not None)
    x = settled((1000, .89), (800, .89)); say('1.0 point lower', x['target']['lower_by'] == .01 and near(x['target']['devB'], .888)); say('none', all(q['target']['lower_by'] == 0 and q['no_race'] is not None for q in (settled((1000, .88), (800, .88)), settled((800, miss), (800, miss), r2=(800, .88), r1=(800, .88)))))
    x = settled((3600, .893), (3600, .893)); say('within 70% of W, not W', x['target']['lower_by'] == .01 and settled((3900, .888), (3900, .888))['target']['lower_by'] == 0); x = settled((700, .893), (800, (.9, .9, .891, .891))); say('the version is chosen again at the lower target', x['version'] == 'V1' and x['target']['lower_by'] == .005)
    say('halves in 9.6', settled((800, .89), (800, .89))['no_race']['halves_agreed'] and not settled((800, .89), (800, .89), halves=[{'u': 100., 'point': p, 'own': 1., 'other': .7} for p in (1, 2, 3, 4)])['no_race']['halves_agreed'] and settled((800, .89), (800, .89), left_out=[{'u': 2500., 'point': 4}])['no_race']['left_out'])
    two = Choice('CP', 'V2', 8, 1e-3); x = settled((800, .89), (800, .89), change=lambda rows: rows[two, 3].update(left_out=[{'u': 2500., 'point': 4}], broken_down='why')); say('9.6: one measurement left out in one run counts, a version that is not proven counts, runs that broke down are counted', x['no_race']['left_out'] is True and x['no_race']['proven'] is False and x['no_race']['broken'] == 1 and settled((800, .89), (800, .89))['no_race']['left_out'] is False)
    points = lambda *z, **k: hand(800, halves=[h for h in hand(800)['halves'] if h['point'] in z], **k); say('two points in one long round are one measurement', stage2.agreed([points(1, 3, 4)]*4) and stage2.agreed([points(4)]*4)); say('nothing measured at all', not stage2.agreed([points(left_out=[{'u': 100., 'point': p} for p in (1, 2, 3, 4)])]*4))
    say('all broke down: nothing was shown at the later points; one of four: the others decide', not stage2.agreed([points(1, 2, broken_down='why')]*4) and stage2.agreed([points(1, 2, broken_down='why')]+[points(1, 2, 3, 4)]*3))
    say('a point nobody measured', not stage2.agreed([hand(800, halves=hand(800)['halves'][:3])]*4) and stage2.agreed([hand(800, halves=hand(800)['halves'][:3], left_out=[{'u': 2500., 'point': 4}])]*4)); mixed = [hand(800, halves=[{**h, 'other': o} for h in hand(800)['halves']]) for o in (.6, 1.1, .6, 1.1)]; say('means over the seeds', stage2.agreed(mixed) and not stage2.agreed(mixed[:1]))
    # at a lower target everything is chosen again there: averaging time, number of seeds, ratios. At T all of these runs miss, and the third averaging time is the most accurate
    slow = lambda need: own_curves((9000, .88), (need, .893), (3300, .8935)); seeds = lambda need, a: [slow(need*math.exp(a*(-1)**s)) for s in DEVELOPMENT]
    x = settled((1, .89), (1, .89), change=lambda rows: rows.update({(Choice(arm, v, 8, 1e-3), s): r for arm, v, need, a in (('CP', 'V1', 1000, 0), ('CP', 'V2', 800, .28), ('R1', 'V1', 1200, 0), ('R1', 'V2', 1000, 0)) for s, r in zip(DEVELOPMENT, seeds(need, a))}))
    say('9.6: averaging time, seeds and ratios at the lower target', x['target']['lower_by'] == .005 and x['version'] == 'V2' and x['settings']['CP']['average'] == x['settings']['R1']['average'] == 1 and near(x['development']['V2']['random_over_coupling'], 1.25) and near(x['development']['V1']['random_over_coupling'], 1.2) and x['seeds'] == math.ceil((1.73/.06)**2*2*(4*.28**2/3)/6) == 29)      # six settings, one of them with a spread
    # random / coupling on the development seeds: R1 has 900 at its own best setting and 1,000 at the one of coupling; coupling misses once
    c, own, r = Choice('CP', 'V2', 8, 1e-3), Choice('R1', 'V2', 8, 1e-3), Choice('R1', 'V2', 32, 1e-3); runs = {(z, s): hand(need, .9 if (z, s) != (c, 4) else .89) for z, need in ((c, 800), (own, 1000), (r, 900)) for s in DEVELOPMENT if (z, s) != (own, 4)}; d = stage2.compared(runs, T, W, ['V2'])['V2']
    say('development ratios and misses', near(d['random_over_coupling'], .97*900/((.97*800)**3*W)**.25) and near(d['at_couplings_setting'], 1.25) and d['seeds_at_couplings_setting'] == 3 and (d['missed_CP'], d['missed_R1']) == (1, 0))
    # step 5: the best setting is the one of four seeds, not of seed 1; the next value of ordinary training goes on if it is the most accurate one
    def lab(rows: dict, new) -> SimpleNamespace:
        x = SimpleNamespace(runs=dict(rows), scale=Scale(), made=[]); x.run = lambda z, s, *_, **__: (x.made.append(s), x.runs.update({(z, s): new(z)})); return x
    edge, inside = Choice('CP', 'V2', 32, 3e-3), Choice('CP', 'V2', 32, 1e-3); flat = {(inside, s): hand(1000) for s in DEVELOPMENT}; early, late = ({(edge, s): hand(a if s == 1 else b) for s in DEVELOPMENT} for a, b in ((500, 2000), (2000, 500)))
    x, y = lab(flat|early, lambda z: hand(100)), lab(flat|late, lambda z: hand(100)); say('the edge is judged on four seeds', stage2.widen(x, 'CP', 'V2', 'rate', T, W, [], 28) == [] and not x.made and len(stage2.widen(y, 'CP', 'V2', 'rate', T, W, [], 28)) == 1 and y.made == [1, 2, 3, 4] and (edge._replace(rate=1e-2), 4) in y.runs)
    grid = {(Choice('OR', batch=k, rate=q), s): hand(1000*(1+i)) for i, (k, q) in enumerate((k, q) for k in (128, 512, 2048, 8192) for q in (1.25e-4, 2.5e-4)) for s in DEVELOPMENT}; made = []
    for best, need in ((.905, 4900), (.9, 4900)):
        x = lab(grid, lambda z: hand(need, best)); stage2.widen(x, 'OR', None, 'rate', T, W, [], 28); made.append(x.made)
    say('ordinary training: a slow next value goes on only if it is the most accurate', made == [[1, 2, 3, 4], [1]])
    runs = {(z, s): hand(100) for z in (Choice('CP', 'V2', 128, 1e-3), Choice('R1', 'V2', 128, 1e-3), Choice('R1', 'V2', 512, 1e-3), Choice('CP', 'V1', 512, 1e-3)) for s in (1,)}; settings = {'CP': Choice('CP', 'V2', 128, 1e-3), 'R1': Choice('R1', 'V2', 128, 1e-3), 'R1b': Choice('R1b', 'V1', 8, 3e-3), 'OR': Choice('OR', batch=128, rate=1e-3)}
    say('values nobody tried', stage2.untried(runs, settings, Scale()) == ['CP V2 H 128 rate 0.001: H 512', 'R1b V1 H 8 rate 0.003: rate 0.01', 'R1b V1 H 8 rate 0.003: H 2', 'OR batch 128 rate 0.001: batch 32'])
    with tempfile.TemporaryDirectory() as f:
        (Path(f)/'a.1.jsonl').write_text('{"took": 1800.0, "x": 1}\n{"took": 900, "x": 1}\n'); (Path(f)/'a.1.json').write_text('{}'); (Path(f)/'b.1.jsonl').write_text('{"took": 900.0, "x": 1}\n{"to'); say('hours of unfinished parts too', near(stage2.hours(Path(f)), 1))
    if wrong:
        print('  ', *wrong, sep='\n   ')
    tell('rules on made-up curves', [('wrong', len(wrong), 0, 'below')])


# ---- all parts at the real grid, with a trainer that only pretends

class Pretender:
    """Has a known need of work for every setting, a known fastest averaging time for every arm and a net of its own, without training, for every run and averaging time."""
    need, top, made = None, None, []

    def __init__(self, s, d, shape, sizes):
        Pretender.made.append(s); self.s = s; n, a, _ = d.sizes; self.best = {tau: (accuracy(w, d, n, n+a), w) for tau in s.averages for w in [net(shape, s, tau)]} if s.seed > 100 else {}

    def run(self) -> dict:
        s, W = self.s, self.s.budget; events = []; groups = s.arm in GROUP_ARMS and s.arm != 'LY'
        for f in COUPLING_AT if groups else ():
            note = {'u': f*W+1, 'updates': 1, 'units_that_changed_gpu': 0}; own = {'halves': {'own': 1., 'other': .9, 'agree': True, 'other_beyond_strength': .1, 'mean_raw': [1., 1.]}, 'extra_share': [1., 1.], 'dead_units_per_group': [0, 0, 0, 0]} if s.arm in ('CP', 'CP0', 'RI') else {}
            events.append({**note, **own} if f*W+1 < s.coupling_until or s.arm == 'R2' else {'u': f*W+1, 'left_out': True})
        events += [{'u': .6*W, 'alpha': [.5]*4, 'clipped': 0., **({'at_floor': .04 if s.arm == 'CP' else .02} if s.version != 'V1' else {})}] if groups and s.factor is None else []
        return {'curve': curve(Pretender.need(s), Pretender.top(s), W, s.score_every, fast=FAST[s.arm]), 'events': events, 'u': W, 'updates': 1, 'seconds': 1., 'u_by_part': {'steps': W-300, **({'coupling': 200., 'grouping': 100.} if s.arm in ('CP', 'CP0', 'RI') else {})}, 'megabytes_per_gpu': {}}


FAST = {'OR': 1, 'LS': 2, 'CP': 0, 'R1': 2, 'R2': 1, 'LY': 1, 'CP0': 2, 'R0': 0, 'RI': 0}      # place of the fastest averaging time


def net(shape: Shape, s, tau: int) -> Weights:
    return start_weights(shape, int(hashlib.sha256(f'{s.arm} {s.version if s.arm in GROUP_ARMS else ""} {s.seed} {tau}'.encode()).hexdigest()[:8], 16))


def accuracy(w: Weights, d: data.Data, a: int, b: int) -> float:
    return float((forward(w, d.x[a:b])[1].argmax(1) == d.t[a:b].argmax(1)).double().mean())


STEP = lambda x, best, base: abs(math.log(x/best)/math.log(base))


def usual(s) -> float:
    """Work to the top accuracy. OR: best at batch 512 and rate 1e-3. LS: 128 images with outer momentum. Groups: V2 for coupling, V1 for random; the best rate 1e-2 and H 512 lie beyond the grid for all of them. Seeds differ by a few percent, one of ordinary training by more, so that its mean is not its median."""
    noise = 1+.02*(s.seed % 5)
    if s.arm == 'OR':
        return 1000*(noise if s.seed % 5 < 4 else 1.3)*(1+.2*STEP(s.rate, 1e-3, 2)+.1*STEP(s.batch, 512, 4))
    if s.arm == 'LS':
        return 1100*noise*(1+.3*STEP(s.rate, 1e-3, 3.16)+.1*STEP(s.H, 32, 4)+.2*(not s.outer)+.1*(s.batch == 512))
    base = {'CP': 1000, 'R1': 1300, 'LY': 1600, 'R2': 1350, 'CP0': 1200, 'R0': 1500, 'RI': 1200}[s.arm]*({'V1': 1.3, 'V2': 1., 'V3': 1.15} if s.arm != 'R1' else {'V1': .9, 'V2': 1., 'V3': 1.1})[s.version]
    return base*noise*(1+.2*STEP(s.rate, 1e-2, 3.16)+.05*STEP(s.H, 512, 4)+.1*abs((s.factor or .5)-.5))


@contextlib.contextmanager
def pretending(need=usual, top=lambda s: .9, scale: Scale = None, measure: dict = None, reserve: int = 40):
    """A folder in which stage2.run works with the pretending trainer, the real grid and a net of width 16."""
    old = stage2.Trainer, stage2.TINY, stage2.load_images; Pretender.need, Pretender.top, Pretender.made = staticmethod(need), staticmethod(top), []; images = data.made_up((400, 200, 200))
    stage2.Trainer, stage2.TINY, stage2.load_images = Pretender, scale or Scale(width=16), lambda *_: images
    try:
        with tempfile.TemporaryDirectory() as f:
            yield start(Path(f), measure, reserve)
    finally:
        stage2.Trainer, stage2.TINY, stage2.load_images = old


def start(f: Path, measure: dict = None, reserve: int = 40) -> Path:
    """The folder of Stage 2 with an answer on the size of the reserve, and a result of "measure" of Stage 1 beside it."""
    (f/'stage2').mkdir(parents=True, exist_ok=True); (f/'stage2'/'reserve.json').write_text(json.dumps({'runs': reserve, 'answer': 'self test', 'when': 'now'}))
    (f/'stage1').mkdir(parents=True, exist_ok=True); each = {'times': 4, 'until': 2000, 'dropped': False, 'proven': True}
    (f/'stage1'/'measure.1.json').write_text(json.dumps({'passed': True, 'code': records.code_digest(), 'words': ['x'], 'final': {'block': each, 'move': each}, **(measure or {})})); return f/'stage2'


def go(name: str, f: Path, minutes: float = math.inf) -> tuple[int, str]:
    return quiet(lambda: stage2.run(name, 'tiny', f, minutes))


def summary(f: Path, name: str) -> dict:
    return json.loads((f/f'{name}.1.json').read_text())


def rows(f: Path, name: str) -> list:
    return [json.loads(r) for r in (f/f'{name}.1.jsonl').read_text().splitlines()]


ORDER = list(stage2.PARTS)


def through(f: Path, last: str, first: str = 'ordinary') -> list:
    """Runs the parts from first to last; returns the names of those that did not finish."""
    return [f'{n}: exit {code}: {said[-200:]}' for n in ORDER[ORDER.index(first):ORDER.index(last)+1] for code, said in [go(n, f)] if code]


def retime(f: Path) -> dict:
    """Gives every development run known seconds: 1 s for the first arm of ARMS, 2 s for the next. Returns them."""
    second = {a: float(i) for i, a in enumerate(stage2.ARMS, 1)}
    for name in stage2.TUNING:
        z = [{**r, 'took': second[r['arm']]} for r in rows(f, name)]; old = stage2.sha(f/f'{name}.1.jsonl'); (f/f'{name}.1.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in z)); s = f/f'{name}.1.json'; s.write_text(s.read_text().replace(old, stage2.sha(f/f'{name}.1.jsonl')))
    return second


def check_whole() -> None:
    wrong = []; say = lambda name, good: wrong.append(name) if not good else None; count = lambda z, **k: sum(all(r[n] == v for n, v in k.items()) for r in z); near = lambda x, y: abs(x-y) < 1e-6*max(1, abs(y))
    with pretending() as f:
        wrong += through(f, 'more'); second = retime(f); wrong += through(f, 'more_final', 'freeze'); own, tuned, edge, more, plan = rows(f, 'ordinary'), rows(f, 'tune'), rows(f, 'edges'), rows(f, 'more'), summary(f, 'freeze')['plan']; S = plan['settings']; aim = summary(f, 'target'); W = plan['budget']
        say('step 1: 28 settings on seed 1, 6 or 7 on the others', count(own, seed=1) == 28 and count(own, seed=2) == count(own, seed=4) in (6, 7) and len({r['batch'] for r in own if r['seed'] == 3}) == 4 and {r['budget'] for r in own} == {3900} and abs(own[0]['curve'][1]['u']-own[0]['curve'][0]['u']-25) < 1e-9)
        say('target and budget (5 x the median, not the mean)', abs(aim['aim']['devA']-.897) < 1e-9 and abs(aim['aim']['devB']-.898) < 1e-9 and abs(aim['budget']-5*.97*1000*1.05) < 5 and not rows(f, 'target') and set(aim['fastest_per_batch']) == {'128', '512', '2048', '8192'})
        say('45 runs for each arm, 15 in every version', all(count(tuned, arm=a) == 45 for a in ('CP', 'R1', 'LY', 'LS')) and all(count(tuned, arm=a, version=v) == 15 for a in ('CP', 'R1', 'LY') for v in ('V1', 'V2', 'V3')) and len({(r['batch'], r['outer']) for r in tuned if r['arm'] == 'LS' and r['seed'] == 2}) == 3 and {r['budget'] for r in tuned} == {aim['budget']})
        say('step 4: 15 runs for each arm, H of the arm with leaders', all(sum(r['arm'] == a for r in more)-sum(k.startswith(a+' ') for k in summary(f, 'more')['spent']) == 15 for a in ('R2', 'CP0', 'R0')) and {r['H'] for r in more if r['arm'] == 'CP0'} == {S['CP']['H']} and {r['H'] for r in more if r['arm'] == 'R0'} == {S['R1']['H']} and {r['version'] for r in more} == {'V2'})
        spent, refused = summary(f, 'more')['spent'], summary(f, 'more')['not_added']; say('the reserve is counted and kept', len(spent) == len(set(spent)) == len(rows(f, 'target'))+len(edge)+len(more)-45 <= 28)
        say('version and settings', plan['version'] == 'V2' and [S[a]['rate'] for a in ('CP', 'R1', 'R1b', 'R2')] == [1e-2]*4 and S['R1b']['version'] == 'V1' and (S['OR']['rate'], S['OR']['batch']) == (1e-3, 512) and (S['LS']['outer'], S['LS']['batch'], S['LS']['H'], S['LS']['rate']) == (True, 128, 32, 1e-3) and S['CP0']['factor'] == S['R0']['factor'] == .5)
        say('no room for the next H of all: none of them gets it, and it is said', [S[a]['H'] for a in ('CP', 'R1', 'R1b', 'R2', 'LY')] == [128]*5 and all(any(w.startswith('NOT ADDED') and f': {k} H 512' in w for w in refused) for k in ('CP V2', 'R1 V2', 'R1 V1', 'LY V2', 'R2 V2')) and all(f'{z} rate 0.01: H 512' in plan['untried'] for z in ('CP V2 H 128', 'R1 V2 H 128', 'R1b V1 H 128', 'R2 V2 H 128')))
        s = Pretender.made; tuning = [k for k in s if k.seed < 100]; say('Stage 1c is followed by every group arm', all(k.coupling_until == 2000 and k.coupling_times == 4 for k in s if k.arm in GROUP_ARMS) and all(k.coupling_until == math.inf for k in s if k.arm in ('OR', 'LS')) and all([h['point'] for h in r['left_out']] == [4] and [h['point'] for h in r['halves']] == [1, 2, 3] for r in tuned if r['arm'] == 'CP') and all(len(r['left_out']) == 1 and len(r['regrouped_at']) == 3 and not r['halves'] for r in tuned if r['arm'] == 'R1'))
        say('only seeds 1 to 4 in tuning', {k.seed for k in tuning} == {1, 2, 3, 4}); say('no dev-B number in a tuning row', all(p['devB'] is None for n in stage2.TUNING for r in rows(f, n) for p in r['curve']) and all(('best_devB' in r) == (r['arm'] == 'OR') for n in stage2.TUNING for r in rows(f, n)))
        end = rows(f, 'final'); n = plan['seeds']; say('final: new seeds, all arms, more seeds only for five', {r['seed'] for r in end} == set(range(101, 101+n)) and all(count(end, arm=a) == (n if a in stage2.EXTRA else 20) for a in S) and set(S) == set(stage2.ARMS) and {r['budget'] for r in end} == {plan['budget']} and all(p['devB'] for r in end for p in r['curve']) and n == 20)
        say('R1b is trained as R1 in its own version', {(k.version, k.arm) for k in s if k.seed > 100 and k.arm == 'R1'} == {('V1', 'R1'), ('V2', 'R1')}); ri = [k for k in s if k.arm == 'RI']; say('RI after a win, in the setting of CP', summary(f, 'more_final')['won'] and len(ri) == 20 and {k.seed for k in ri} == set(range(101, 121)) and {(k.version, k.H, k.rate) for k in ri} == {(S['CP']['version'], S['CP']['H'], S['CP']['rate'])} and all('model' not in r for r in rows(f, 'more_final')))
        say('development ratios', near(plan['development']['V2']['random_over_coupling'], 1.3) and plan['development']['V2']['missed_CP'] == 0)
        # what a row has to hold, whatever the arm
        say('all arms are scored at the same steps', {k.score_every for k in s if k.arm != 'OR' or k.seed > 100} == {None} and {k.score_every for k in s if k.arm == 'OR' and k.seed < 100} == {25}); say('the scoring after the end of the budget is kept', all(r['curve'][-1]['u'] > r['budget'] for n in ('ordinary', 'tune', 'final') for r in rows(f, n)))
        say('the two halves as the trainer gave them', {(h['own'], h['other']) for z in (tuned, end) for r in z for h in r['halves']} == {(1., .9)}); say('images stopped by the floor', {(r['arm'], r['version'], r['at_floor']) for r in end if r['arm'] in ('CP', 'R1', 'R1b', 'CP0', 'OR')} == {('CP', 'V2', .04), ('R1', 'V2', .02), ('R1b', 'V1', None), ('CP0', 'V2', None), ('OR', None, None)} and any('CP 4.0%, R1 2.0%' in w for w in summary(f, 'tune')['words']))
        shape, width = Shape(width=16), 16; fast = {**FAST, 'R1b': FAST['R1']}; kept = lambda r: np.load(f/r['model']['file']); say('every arm has its own averaging time', all(z['average'] == fast[a] for a, z in S.items()))
        say('the kept model is the one of the averaging time of its arm', all(r['average'] == fast[r['arm']] and np.array_equal(kept(r), net(shape, SimpleNamespace(**{**r, 'arm': 'R1' if r['arm'] == 'R1b' else r['arm']}), AVERAGES[fast[r['arm']]]).flat.numpy()) for r in end))
        want = sum(20*second[a]*(W/3900 if a == 'OR' else 1) for a in ('CP', 'R1', 'R2', 'LY', 'OR', 'LS', 'CP0', 'R0'))+20*second['R1']; say('projected hours', near(summary(f, 'freeze')['projected_gpu_hours'], want/3600))
        code, said = go('models', f); say('the race stops the chain', code == 4 and 'Here the race comes' in said and not (f/'models.1.json').exists() and not (f/'models.1.jsonl').exists())
        race = lambda name: (f/'race_settings.1.json').write_text(json.dumps({'passed': True, 'models': {name(k): {'seed': k, **r['model']} for r in end if r['arm'] == 'LY' for k in [r['seed']]}}))        # the race setting of CP, played by the models of LY
        for name in (lambda k: f'CP seed {k}', lambda k: f'CP race seed {k+1}', lambda k: f'CP {k}'):
            race(name); code, said = go('models', f); say(f'race models named {name(101)}', code == 4 and 'cannot take the place of a final model' in said and not (f/'models.1.json').exists())
        race(lambda k: f'CP race seed {k}'); wrong += through(f, 'score', 'models'); got = summary(f, 'score')['test']; say('all models scored, RI not', set(got) == {f'{a} seed {k}' for a in [*S, 'CP race'] for k in range(101, 121)})
        # test accuracies once more: every kept net on all test images (here dev-B), through the first map of its own seed
        images = stage2.load_images(); again = {}
        for k in range(101, 121):
            d = data.features(images._replace(pixels=images.pixels[-200:], labels=images.labels[-200:], sizes=(0, 0, 200)), k, width); again |= {f'{r["arm"]} seed {k}': accuracy(Weights(shape, torch.from_numpy(kept(r))), d, 0, 200) for r in end if r['seed'] == k}
        say('test accuracies', all(got[k] == x for k, x in again.items()) and all(got[f'CP race seed {k}'] == again[f'LY seed {k}'] for k in range(101, 121)) and len(set(again.values())) > 20)
        # the marks read every arm at its own averaging time: dev-B passes .898 at need x (1 - (.002 + MORE)/.1); the settings of the final differ by their distance from the best H, here the same for all groups
        code, said = go('words', f); numbers = marks.verdict(*marks.from_stage2(plan, end+rows(f, 'more_final'), got))['numbers']; at = lambda a: (1-(.002+MORE[fast[a]])/.1)*{'CP': 1000, 'R1': 1300, 'R1b': 1170, 'R2': 1350}[a]
        say('ratios of the final runs', all(near(numbers['grouping'][a]['ratio'], round(at(a)/at('CP'), 9)) for a in ('R1', 'R1b', 'R2')))
        say('words', code == 0 and 'THE ONE WORD' in said and 'never tried' in said and 'CP V2 H 128 rate 0.01: H 512' in said and 'CP 4.0%, R1 2.0%' in said)
        shutil.copy(marks.__file__, f/'marks.py'); (f/'marks.py').write_text((f/'marks.py').read_text().replace('GAIN, GUARD, FIRST_SEED, SEEDS = 1.10', 'GAIN, GUARD, FIRST_SEED, SEEDS = 1.00')); old, marks.__file__ = marks.__file__, str(f/'marks.py'); code, said = go('words', f); marks.__file__ = old; say('words with other marks', code == 4 and 'marks.py was changed after the freeze' in said)
        text = (f/'freeze.1.json').read_text(); (f/'freeze.1.json').write_text(text.replace('"devB": 0.898', '"devB": 0.838')); code, said = go('words', f); say('words with another freeze file', code == 4 and 'freeze file was changed' in said and '0.838' in (f/'freeze.1.json').read_text())
    with pretending(reserve=84) as f:
        wrong += through(f, 'freeze'); plan = summary(f, 'freeze')['plan']; S = plan['settings']; say('a reserve for all: every arm gets its next values', all((S[a]['H'], S[a]['rate']) == (512, 1e-2) for a in ('CP', 'R1', 'R1b', 'R2', 'LY')) and S['CP0']['H'] == S['R0']['H'] == 512 and not plan['untried'] and not summary(f, 'more')['not_added'] and near(plan['development']['V2']['random_over_coupling'], 1.3))
        say('84: coupling groups get the next values in the best version of random groups too', plan['refused'] == [] and all({(r['H'], r['rate']) for r in rows(f, 'edges') if (r['arm'], r['version']) == (a, v)} == {(128, 1e-2), (512, 1e-2)} for a in ('CP', 'R1') for v in ('V1', 'V2')))

    # every arm lies at every edge there is: 84 is enough to the last run
    corner = lambda s: 1000*(1+.02*(s.seed % 5))*(1+.2*STEP(s.rate, 1.25e-4/2, 2)+.1*STEP(s.batch, 32, 4)) if s.arm == 'OR' else 1100*(1+.3*STEP(s.rate, 1e-2, 3.16)+.1*STEP(s.H, 512, 4)+.2*(not s.outer)+.1*(s.batch == 512)) if s.arm == 'LS' else usual(s)
    with pretending(corner, reserve=84) as f:
        wrong += through(f, 'freeze'); plan, z = summary(f, 'freeze')['plan'], summary(f, 'more'); say('84: all next values of all arms fit, and no run is left over', len(z['spent']) == 72 == len(rows(f, 'target'))+len(rows(f, 'edges'))+len(rows(f, 'more'))-45 and not z['not_added'] and not plan['untried'] and not plan['refused'])

    # all arms are equal at their best settings, but random groups and local SGD want H 512 and coupling groups H 32: without their H the rivals would look 20% worse
    equal = lambda s: (1000 if s.arm != 'OR' else 900)*(1+.02*(s.seed % 5))*((1+.2*STEP(s.rate, 1.25e-4/2, 2)+.1*STEP(s.batch, 32, 4)) if s.arm == 'OR' else (1+.2*STEP(s.rate, 1e-2, 3.16)+.2*STEP(s.H, 32 if s.arm in ('CP', 'CP0') else 512, 4)))
    with pretending(equal, reserve=84) as f:
        wrong += through(f, 'freeze'); plan = summary(f, 'freeze')['plan']; S = plan['settings']; say('84: equal arms are equal, whatever H they want', (S['CP']['H'], S['R1']['H'], S['R2']['H'], S['LS']['H']) == (32, 512, 512, 512) and near(plan['development'][plan['version']]['random_over_coupling'], 1) and not plan['refused'])
    with pretending(equal) as f:
        wrong += through(f, 'more'); marks.REFUSED_BARS_WORKS = False; code, said = go('freeze', f); marks.REFUSED_BARS_WORKS = True; say('40: a rival that had to go without its H stops the freeze', code == 4 and 'bars WORKS' in said and 'R1 V1 H 512' in said and 'LS H 512' in said and not (f/'freeze.1.json').exists()); wrong += through(f, 'freeze', 'freeze'); say('40: the plan names it', len(summary(f, 'freeze')['plan']['refused']) >= 3)

    # nobody reaches the full target; there V1 is best for coupling groups and V2 for random ones, but at the lower target V3, which got no next values: then R2 gets none there either. True gain 20%
    third = lambda s: usual(s) if s.arm not in GROUP_ARMS else (1000 if s.arm in ('CP', 'CP0', 'RI') else 1200)*(1+.02*(s.seed % 5))*(1 if s.version == 'V3' else 2)*(1+.3*STEP(s.rate, 1e-2, 3.16)+.05*STEP(s.H, 32, 4)); kept_fast = dict(FAST); FAST.update({a: 1 for a in FAST})
    with pretending(third, lambda s: (.9 if s.arm not in GROUP_ARMS else .8965 if s.version == ('V1' if s.arm in ('CP', 'CP0', 'RI') else 'V2') else .8935)-(.0004*STEP(s.rate, 1e-2, 3.16)+.0001*STEP(s.H, 32, 4) if s.arm in GROUP_ARMS else 0), reserve=84) as f:
        wrong += through(f, 'freeze'); plan, e = summary(f, 'freeze')['plan'], summary(f, 'edges'); S = plan['settings']; T, W = plan['target']['devA'], plan['budget']; mean_work = lambda a: math.exp(sum(math.log(stage2.work_to_target(next(r for n in ('tune', 'more') for r in rows(f, n) if (r['arm'], r['version'], r['H'], r['rate'], r['seed']) == (a, 'V3', S[a]['H'], S[a]['rate'], k))['curve'], 'devA', 1, T, W)) for k in DEVELOPMENT)/4)
        say('a third version at the lower target: nobody gets a next value there, and the true gain stays', (plan['version'], plan['target']['lower_by']) == ('V3', .005) and e['offered'] == {'rate': ['V1', 'V2'], 'H': ['V1', 'V2']} and {S[a]['rate'] for a in ('CP', 'R1', 'R2')} == {3e-3} and not any(r['rate'] == 1e-2 for r in rows(f, 'more')) and abs(mean_work('R1')/mean_work('CP')-1.2) < .005 and near(mean_work('R2'), mean_work('R1')) and any(z.startswith('R2 V3') for z in plan['untried']))
    FAST.update(kept_fast)
    with pretending() as f:
        wrong += through(f, 'tune')
        for text in (None, '{"runs": 76, "answer": "x"}', '{"runs": 84, "answer": ""}'):
            (f/'reserve.json').unlink(missing_ok=True); text and (f/'reserve.json').write_text(text); code, said = go('edges', f); say(f'edges waits for the answer of the owner ({text})', code == 4 and "owner's answer" in said and not (f/'edges.1.jsonl').exists())

    # three arms that are the same by construction, all miss T; accuracy rises with H, speed falls with H (step 9.6: nobody may be tuned for the lower target)
    def same(s) -> float:
        noise = 1+.02*(s.seed % 5); return usual(s) if s.arm not in GROUP_ARMS else noise*{'V1': 1500, 'V2': 1600, 'V3': 1700}[s.version]*(1+.15*math.log(s.H/8, 4))*(1 if s.rate >= 1e-3 else 1.2)
    kept_fast = dict(FAST); FAST.update({a: 1 for a in FAST})
    with pretending(same, lambda s: .8935+.0004*math.log(s.H/8, 4)+.0002*(s.rate == 1e-3) if s.arm in GROUP_ARMS else .9) as f:
        wrong += through(f, 'more_final'); plan = summary(f, 'freeze')['plan']; S = plan['settings']; tuning, end = marks.from_stage2(plan, rows(f, 'final')); against = marks.rule(end)['against']
        say('9.6: equal arms end with equal settings', plan['target']['lower_by'] == .005 and (S['CP']['H'], S['CP']['rate']) == (S['R1']['H'], S['R1']['rate']) == (S['R2']['H'], S['R2']['rate']) and against['R1']['ratio'] == against['R2']['ratio'] == 1)
    FAST.update(kept_fast)

    # the best rate and batch of ordinary training lie at the edge, and its next rate is the most accurate one, but slow; local SGD is at the edge too, so every rate that may be asked for is asked for
    low = lambda s: s.arm == 'OR' and s.rate == 6.25e-5; world = lambda s: 3850. if low(s) else 1000*(1+.02*(s.seed % 5))*(1+.2*STEP(s.rate, 1.25e-4, 2)+.1*STEP(s.batch, 128, 4)) if s.arm == 'OR' else 1100*(1+.3*STEP(s.rate, 1e-2, 3.16)+.1*STEP(s.H, 32, 4)) if s.arm == 'LS' else usual(s)*(1+.4*STEP(s.H, 32, 4)*(s.arm == 'R1'))      # random groups want H 32
    with pretending(world, lambda s: .9 if s.arm == 'OR' and not low(s) else .905) as f:
        wrong += through(f, 'freeze'); aim, plan = summary(f, 'target'), summary(f, 'freeze')['plan']; say('edge of ordinary training: the most accurate value makes the target', near(aim['aim']['devA'], .902) and near(aim['aim']['devB'], .902+MORE[aim['most_accurate'][-1]]) and aim['most_accurate'][3] == 6.25e-5)
        spent = summary(f, 'more')['spent']; say('its runs are taken from the reserve', len(rows(f, 'target')) == len(aim['spent']) == 8 and spent[:8] == aim['spent'] and len(spent) == 8+len(rows(f, 'edges'))+len(rows(f, 'more'))-45 == 28)
        z = plan['settings']; say('R0 has the H of random groups, CP0 that of coupling groups', (z['R1']['H'], z['CP']['H']) == (32, 128) and {(r['arm'], r['H']) for r in rows(f, 'more') if r['arm'] != 'R2'} == {('R0', 32), ('CP0', 128)})
        say('the next rate always fits for every arm that counts in a mark', all(plan['settings'][a]['rate'] == 1e-2 for a in ('CP', 'R1', 'R1b', 'R2', 'LS')) and not any(z.split(' ')[0] in ('CP', 'R1', 'R1b', 'R2', 'LS') and 'rate' in z.split(': ')[1] for z in plan['untried']))

    lose = lambda s: usual(s)*(1.4 if s.arm in ('CP', 'CP0') else 1)       # coupling groups lose: no RI, no race
    with pretending(lose) as f:
        wrong += through(f, 'score'); say('no win: no RI, no race, models are scored', not summary(f, 'more_final')['won'] and not rows(f, 'more_final') and len(summary(f, 'score')['test']) >= 160)
    late = lambda s: s.arm == 'OR' and (s.rate, s.batch) == (2.5e-4, 2048)
    with pretending(lambda s: 3800. if late(s) else usual(s), lambda s: .902 if late(s) else .9) as f:
        wrong += through(f, 'target'); own, aim = rows(f, 'ordinary'), summary(f, 'target'); say('the most accurate setting goes on although it is slow, and makes the target', len(own) == 49 and abs(aim['aim']['devA']-.899) < 1e-9 and aim['budget'] < 6000)
    quick = lambda s: 100. if s.arm == 'OR' else usual(s)
    with pretending(quick) as f:
        wrong += through(f, 'target'); say('smallest budget', summary(f, 'target')['budget'] == 4000)
    with pretending(lambda s: 3*usual(s) if s.arm == 'OR' else usual(s)) as f:
        wrong += through(f, 'target'); say('largest budget', summary(f, 'target')['budget'] == 10000)
    groups = lambda s: s.arm in GROUP_ARMS
    with pretending(top=lambda s: .893+.4/usual(s) if groups(s) else .9) as f:       # all miss T, so seed 1 is judged by accuracy; the faster settings are a little more accurate
        wrong += through(f, 'more_final'); plan = summary(f, 'freeze')['plan']; say('9.6: lower target, no race, RI all the same', plan['target']['lower_by'] == .005 and abs(plan['target']['devB']-.893) < 1e-9 and plan['no_race'] is not None and plan['no_race']['left_out'] is True and plan['no_race']['proven'] is True and summary(f, 'more_final')['won'] and not summary(f, 'more_final')['race'] and len(rows(f, 'more_final')) == 20); wrong += through(f, 'score', 'models')
        code, said = go('words', f); say('words of 9.6', code == 0 and 'did not reach the target' in said and 'Of these 12 development runs of coupling groups 0 broke down.' in said)
    with pretending(top=lambda s: .88 if groups(s) else .9) as f:
        wrong += through(f, 'tune'); code, said = go('edges', f); after, told = go('more', f); say('no lower target: the test ends', code == 1 and 'no lower target' in said and after == 4 and 'did not pass' in told); code, said = go('words', f); say('its words', code == 0 and 'grouping: UNCLEAR | speed: UNCLEAR' in said); (f/'marks.py').write_text(Path(marks.__file__).read_text()+'\n'); old, marks.__file__ = marks.__file__, str(f/'marks.py'); code, said = go('words', f); marks.__file__ = old; say('its words with other marks', code == 4 and 'marks.py was changed after the edges' in said)
    noisy = lambda s: usual(s)*math.exp(.3*(-1)**s.seed)
    with pretending(noisy) as f:
        wrong += through(f, 'freeze'); plan = summary(f, 'freeze')['plan']; todo = stage2.final_runs(plan, Scale()); say('40 seeds at most, for five arms only', plan['seeds'] == 40 and len(todo) == 9*20+5*20 and max(s for a, s in todo if a == 'LY') == 120 and max(s for a, s in todo if a == 'R1b') == 140)
    with pretending(measure={'final': {'block': {'times': 1, 'until': None, 'dropped': False, 'proven': False}, 'move': {'times': 4, 'until': None, 'dropped': True, 'proven': False}}}) as f:
        wrong += through(f, 'freeze'); plan = summary(f, 'freeze')['plan']; say('a dropped version is not trained; plain size, nothing left out, not proven', plan['versions'] == ['V1', 'V2'] and all(k.version != 'V3' and k.coupling_times == 1 and k.coupling_until == math.inf for k in Pretender.made if k.arm in GROUP_ARMS) and plan['proven'] is False)
    if wrong:
        print('  ', *wrong, sep='\n   ')
    tell('all parts at the real grid, pretended training', [('wrong', len(wrong), 0, 'below')])


# ---- refusals

def two_jobs(f: Path) -> list:
    """Two jobs train the same final run at the same time, and their nets differ in the last digits. The first one to finish keeps its row and its model; the other one stops, and the part goes on."""
    whole, twin = Pretender.__init__, []

    def init(self, *z, **k) -> None:
        whole(self, *z, **k)
        if not twin:                                            # the other job, while this one trains: it finishes three runs first
            twin.append(0); stage2.Part = three(); twin[0] = go('final', f)[0]; stage2.Part = records.Part
            for _, w in self.best.values():
                w.flat.mul_(1+1e-6)
    Pretender.__init__ = init; code, said = go('final', f); Pretender.__init__ = whole; on = through(f, 'models', 'final'); z = rows(f, 'final')
    return ([] if twin == [3] and code == 4 and 'changed by another job' in said else [f'two jobs: exits {twin} and {code}: {said[-200:]}'])+on+[f'two jobs: {r["key"]} lost its model' for r in z if stage2.sha(f/r['model']['file']) != r['model']['sha256']]


def three() -> type:
    """A Part that stops after three items."""
    class Few(records.Part):
        went = 0

        def do(self, key, act):
            Few.went += 1
            if Few.went > 3:
                raise records.Unfinished('stopped by the test')
            return super().do(key, act)
    return Few


def check_refusals() -> None:
    wrong, opened = [], []; old_marks, old_work = marks.__file__, marks.work_part; real_code = stage2.code

    def refuses(name: str, f: Path, *text) -> None:
        files = lambda: {k: k.read_bytes() for k in sorted(f.rglob('*')) if k.is_file() and k.stat().st_size}; before = files(); code, said = go(name, f); after = files()
        if code != 4 or not all(t in said for t in text) or before != after:
            wrong.append(f'{name}: exit {code}, expected a refusal with {text}, files {"changed" if before != after else "unchanged"}; it said: {said[-300:]}')

    def spoil(f: Path, name: str, a: str, b: str) -> None:
        text = (f/name).read_text(); assert a in text, (name, a); (f/name).write_text(text.replace(a, b, 1))
    lose = lambda s: usual(s)*(1.4 if s.arm in ('CP', 'CP0') else 1)
    with pretending(lose) as f, tempfile.TemporaryDirectory() as other:
        other = Path(other); copies = iter(range(99)); real = stage2.data.features; stage2.data.features = lambda images, seed, width: opened.append(images.sizes) or real(images, seed, width)

        def copy() -> Path:
            return Path(shutil.copytree(f.parent, other/str(next(copies))))/'stage2'

        def model(g: Path, name: str) -> Path:
            return next((g/'models').glob(f'{name}_*.npy'))
        for i, name in enumerate(ORDER):
            for later in ORDER[i+1:]:
                refuses(later, f)
            if name == 'target':
                g = copy(); (g.parent/'stage1'/'measure.1.json').unlink(); refuses('target', g, '"measure" has to be finished first'); g = copy(); spoil(g.parent/'stage1', 'measure.1.json', records.code_digest(), 'f'*16); refuses('target', g, '"measure" of Stage 1 was made with other code')
                g = copy(); spoil(g.parent/'stage1', 'measure.1.json', '"passed": true', '"passed": false'); refuses('target', g, 'did not pass')
            if name == 'final':                                         # the freeze file, the marks
                g = copy(); spoil(g, 'freeze.1.json', '"seeds": 2', '"seeds": 3'); refuses('final', g, 'does not follow from the stored development runs'); g = copy(); spoil(g, 'tune.1.jsonl', '"seed": 1', '"seed": 2'); refuses('final', g, 'was changed after "tune" was finished')
                changed = other/'marks.py'; changed.write_text(Path(old_marks).read_text()+'\n'); marks.__file__ = str(changed); refuses('final', f, 'marks.py was changed after the freeze'); marks.__file__ = old_marks
                g = copy(); stage2.Part = three(); code, said = go('final', g); stage2.Part = records.Part; wrong += [f'final: exit {code} after 3 runs'] if code != 3 or len(rows(g, 'final')) != 3 else []; spoil(g, 'freeze.1.json', '\n', '\n '); refuses('final', g, 'freeze file was changed after the first final run'); wrong += two_jobs(copy())
            if name == 'freeze':
                for a, b in (('"devB": null', '"devB": [0.9, 0.9, 0.9]'), ('"seed": 4', '"seed": 5')):      # rows that somebody changed together with their hash
                    g = copy(); spoil(g, 'tune.1.jsonl', a, b); spoil(g, 'tune.1.json', stage2.sha(f/'tune.1.jsonl'), stage2.sha(g/'tune.1.jsonl')); refuses('freeze', g, 'other seeds than 1 to 4, or dev-B numbers')
                g = copy(); now = summary(g, 'edges')['plan']['version']; spoil(g, 'edges.1.json', f'"version": "{now}"', '"version": "V0"'); refuses('freeze', g, 'differ from those that "more" was run with')
            if name == 'models':
                old = stage2.accuracy; stage2.accuracy = lambda *z: old(*z)+.002; refuses('models', copy(), 'on dev-A, its run said'); stage2.accuracy = old
                g = copy(); m = model(g, 'CP_seed101'); w = np.load(m); w[0] += 1; np.save(m, w); refuses('models', g, f'{m.name} is not the one its run wrote'); g = copy(); m = model(g, 'OR_seed101'); m.write_bytes(model(g, 'OR_seed102').read_bytes()); refuses('models', g, f'{m.name} is not the one')
            if name == 'score':
                g = copy(); m = model(g, 'R1_seed103'); w = np.load(m); w[5] *= 1.01; np.save(m, w); refuses('score', g, 'changed or replaced', m.name); g = copy(); spoil(g, 'final.1.jsonl', '"seconds": 1.0', '"seconds": 1.5'); (g/'models.1.json').unlink(); (g/'models.1.jsonl').unlink(); refuses('models', g, 'was changed after "final" was finished')
                g = copy(); spoil(g, 'freeze.1.json', '\n', '\n '); refuses('score', g, 'freeze file was changed after the first final run'); changed.write_text(Path(old_marks).read_text()+'\n'); marks.__file__ = str(changed); refuses('score', f, 'marks.py was changed'); marks.__file__ = old_marks
                g = copy(); (g/'test_images_opened.txt').write_text('2026 code x\n'); refuses('score', g, 'opened before', 'Only the lead'); g = copy(); old = stage2.accuracy; before = len(opened); wrong += ['the test images were opened before the score'] if (0, 0, 200) in opened else []
                stage2.accuracy = lambda *_: 1/0
                try:
                    go('score', g)
                except ZeroDivisionError:                               # cut off after the images were opened
                    pass
                stage2.accuracy = old; refuses('score', g, 'opened before'); g = copy()
                try:
                    stage2.score(records.Part(g, 'score', code=stage2.code()), stage2.load_images(), stage2.TINY, lambda: 1/0)
                except ZeroDivisionError:                               # cut off while the images were read
                    pass
                refuses('score', g, 'opened before'); g = copy(); (g/'test_images_opened.txt').write_text('2026 code x\n'); exists = Path.exists; Path.exists = lambda p, *z, **k: p.name != 'test_images_opened.txt' and exists(p, *z, **k)      # another job opened them right after this one had looked
                refuses('score', g, 'opened before'); Path.exists = exists; opened.clear()
            code, said = go(name, f); wrong += [f'{name}: exit {code}: {said[-300:]}'] if code else []; refuses(name, f, 'is not run again')
            if name != 'score':                                         # the next part with other code
                stage2.code = lambda: 'other'; refuses(ORDER[i+1], f, 'other code'); stage2.code = real_code
        test = [k for k in opened if k == (0, 0, 200)]; wrong += [f'the test images were used for {len(test)} seeds, expected 20 (once)'] if len(test) != 20 or not (f/'test_images_opened.txt').exists() else []; stage2.data.features = real
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = stage2.run('ordinary', 'random', other/'gpu') if not torch.cuda.is_available() else 4
        wrong += [f'without a GPU: exit {code}'] if code != 4 or (other/'gpu').exists() else []; part = records.Part(other/'x', 'p', code='1')
        for seeds, seed in ((DEVELOPMENT, 101), (DEVELOPMENT, 5), (tuple(range(101, 121)), 1)):
            try:
                stage2.Lab(part, None, Scale(), seeds).run(Choice('OR'), seed, 1.); wrong.append(f'seed {seed} was trained')
            except records.Refused as stop:
                wrong += [] if 'may not use seed' in str(stop) else [str(stop)]
    marks.work_part = old_work
    if wrong:
        print('  ', *wrong, sep='\n   ')
    tell('refusals', [('wrong', len(wrong), 0, 'below')])


# ---- the test files

def check_files() -> None:
    """test_images on made-up files of the same form; and nothing but score() can reach a t10k file."""
    g = np.random.default_rng(0); pixels = lambda n: g.integers(0, 256, (n, 28, 28), dtype=np.uint8); fake = {'train-images-idx3-ubyte.gz': pixels(60000), 'train-labels-idx1-ubyte.gz': np.repeat(np.arange(10), 6000).astype(np.uint8), 't10k-images-idx3-ubyte.gz': pixels(10000), 't10k-labels-idx1-ubyte.gz': g.integers(0, 10, 10000).astype(np.uint8)}; asked = []; home = data.campaign
    def read(name, final_scoring=False):
        asked.append((name, final_scoring)); return fake[name]
    try:
        with tempfile.TemporaryDirectory() as f:
            data.read = read; data.campaign = lambda: Path(f); images = data.fashion(); early = [n for n, _ in asked if n.startswith('t10k')]; test = stage2.test_images(images); asked.clear()
            lists = data.split(fake['train-labels-idx1-ubyte.gz'])[0]; x = fake['train-images-idx3-ubyte.gz'][lists]/255; y = (fake['t10k-images-idx3-ubyte.gz'].reshape(10000, -1)/255-x.mean())/x.std(); gap = float(np.abs(test.pixels.numpy()-y).max()); other = images._replace(pixels=images.pixels*1.01)
            try:
                stage2.test_images(other); caught = 0
            except RuntimeError:
                caught = int(not any(n.startswith('t10k') for n, _ in asked))
    finally:
        data.read, data.campaign = no_test_images, home
    text = {k.name: k.read_text() for k in HERE.glob('*.py') if k.name not in ('stage2_test.py', 'data.py')}; doors = [n for n, t in text.items() for _ in re.findall(r'final_scoring\s*=\s*True', t)]; calls = [(n, m) for n, t in text.items() for m in re.findall(r'.*(?<!def )\btest_images\(.*', t)]
    tell('test files', [('code digest without the engine or without stage2.py', int(stage2.code() != f'{records.code_digest()}+{stage2.sha(HERE/"stage2.py")[:16]}'), 0, 'below'), ('largest gap from the scaling of the training images', gap, 1e-5, 'below'), ('labels wrong', int((test.labels[:, 0].numpy() != fake['t10k-labels-idx1-ubyte.gz']).sum()), 0, 'below'), ('t10k asked for by the training loader', len(early), 0, 'below'), ('other scaling noticed before a test file is read', caught, 1, 'above'),
                        ('doors to the test files besides stage2.test_images', abs(len(doors)-1)+(doors != ['stage2.py']), 0, 'below'), ('calls of it besides the one for score', abs(len(calls)-1)+sum("if name == 'score'" not in m or "images == 'real'" not in m for _, m in calls), 0, 'below')])


# ---- the whole chain with real training

def bare(f: Path, name: str, *drop) -> str:
    """Everything a part has stored but times, seconds and hashes of files that hold them."""
    gone = {'when', 'took', 'seconds', 'gpu_hours_of_items', 'rows_sha256', 'freeze', 'freeze_sha256', 'projected_gpu_hours', 'words', *drop}; clean = lambda x: {k: clean(v) for k, v in x.items() if k not in gone} if isinstance(x, dict) else [clean(v) for v in x] if isinstance(x, list) else x
    return json.dumps(clean([rows(f, name), summary(f, name)]))


class Interrupted(records.Part):
    items = 10**9

    def do(self, key, act):
        if key not in self.rows:
            if Interrupted.items <= 0:
                raise records.Unfinished('stopped by the test')
            Interrupted.items -= 1
        return super().do(key, act)


def broken_run(images: data.Images) -> list:
    """A net that is destroyed after the start phase: the run ends when the coupling is measured (A3), its row has no measurement, no regrouping and no reached target."""
    class Bad(Trainer):
        def start(self) -> None:
            super().start(); self.w.flat.fill_(math.nan)
    old = stage2.Trainer; stage2.Trainer = Bad
    try:
        with tempfile.TemporaryDirectory() as f:
            part = records.Part(Path(f), 'p', code='1'); r = stage2.Lab(part, images, stage2.TINY, DEVELOPMENT).run(Choice('CP', 'V2', 4, 3e-3), 1, 400.)
    finally:
        stage2.Trainer = old
    return [] if r['broken_down'] and 'CP 1' in stage2.broken(part) and r['u'] < 20 and r['curve'] and not (r['halves'] or r['regrouped_at'] or r['left_out'] or r['alpha']) and stage2.work(r, 1, .9, 400.) == (400., False) else [f'a broken run gives the row {({k: v for k, v in r.items() if k != "curve"})}']


def check_chain() -> None:
    """Tiny net, made-up images. b: every part interrupted; c: dev-B replaced by noise, as far as the freeze: every choice must stay the same."""
    old = stage2.BELOW, stage2.load_images, marks.work_part, stage2.Part; wrong = []; stage2.BELOW, stage2.Part = .05, Interrupted; images = data.made_up((6000, 300, 300)); n = sum(images.sizes[:2]); noise = images.pixels.clone(); noise[n:] = torch.randn(noise[n:].shape, generator=data.rng(5, 'noise'))
    stage2.load_images = lambda *_: images; until = {'final': {k: {'times': 4, 'until': 150, 'dropped': False, 'proven': True} for k in ('block', 'move')}}
    try:
        with tempfile.TemporaryDirectory() as f:
            a, b, c = (start(Path(f)/k, until) for k in 'abc')
            for name in ORDER:
                if name == 'more_final':
                    marks.work_part = lambda rows, plan: old[2](rows, plan) or True        # a win, whatever the tiny nets do: then RI runs and the race stops the chain
                if name == 'models':
                    code, said = go(name, a); wrong += ['the race did not stop the chain'] if code != 4 and not summary(a, 'freeze')['plan']['no_race'] else []
                    for k in (a, b):
                        (k/'race_settings.1.json').write_text(json.dumps({'passed': True, 'models': {}}))
                t = time.perf_counter(); code, said = go(name, a); print(f'   {name}: exit {code}, {time.perf_counter()-t:.0f} s', *said.splitlines()[1:-1], sep='\n      ', flush=True); wrong += [f'{name}: exit {code}'] if code else []
                for items in (1, 4, 11, 10**9):
                    Interrupted.items = items; code, said = go(name, b)
                    if not code:
                        break
                    if code != 3 or 'NOT FINISHED' not in said:         # for example: somebody saved marks.py after the freeze, while this check ran
                        raise RuntimeError(f'{name}: exit {code} instead of 3 in the interrupted copy: {said.strip().splitlines()[-1]}')
                Interrupted.items = 10**9; wrong += [f'{name}: other numbers after interruptions'] if bare(a, name) != bare(b, name) else []
                if ORDER.index(name) <= ORDER.index('freeze'):
                    stage2.load_images = lambda *_: images._replace(pixels=noise); go(name, c); stage2.load_images = lambda *_: images
                    seen = 'best_devB', 'devB', 'full_devB'; wrong += [f'{name}: dev-B changed a choice or a number of tuning'] if bare(a, name, *seen) != bare(c, name, *seen) else []
            wrong += broken_run(images); x, y = (summary(k, 'freeze')['plan']['target'] for k in (a, c)); wrong += ['the noise in dev-B did not reach the target on dev-B'] if x['devB'] == y['devB'] or x['devA'] != y['devA'] else []
            code, said = go('words', a); wrong += [f'words: exit {code}'] if code else []; print('   words', *said.splitlines()[:3], sep='\n      ')
            row = next(r for r in rows(a, 'final') if r['arm'] == 'CP'); w = np.load(a/row['model']['file']); d = data.features(images, row['seed'], 32); average = row['average']; best = max(p['devA'][average] for p in row['curve'] if p['u'] <= row['budget'])
            wrong += ['the kept model is not the one with the best dev-A accuracy'] if row['model']['devA'] != best or stage2.accuracy(a/row['model']['file'], d, 6000, 6300) != best or w.dtype != np.float32 else []
            wrong += ['measuring points'] if [h['point'] for h in row['halves']] != [1, 2, 3] or [h['point'] for h in row['left_out']] != [4] or not all(h['u'] >= f*row['budget'] for h, f in zip(row['halves'], COUPLING_AT)) or row['regrouped_at'] != [h['u'] for h in row['halves']] or len(row['alpha']) < 10 else []
    finally:
        stage2.BELOW, stage2.load_images, marks.work_part, stage2.Part = old
    if wrong:
        print('  ', *wrong, sep='\n   ')
    tell('whole chain on made-up images: interruptions and dev-B change nothing', [('wrong', len(wrong), 0, 'below')])


# ---- do the tests notice faults?

FAULTS = [      # what, right text, wrong text
    ('mean work in place of mean log work', 'mean(math.log(work(runs[c, s], a, target, W)[0]) for s in seeds)', 'math.log(mean(work(runs[c, s], a, target, W)[0] for s in seeds))'),
    ('a miss counts with the budget of the run', 'return (W, False) if u is None', "return (row['budget'], False) if u is None"),
    ('ties to the lower accuracy', '-mean(best_accuracy(runs[c, s], a) for s in seeds), a)', 'mean(best_accuracy(runs[c, s], a) for s in seeds), a)'),
    ('averaging time not chosen', 'for s in seeds), a) for a in range(len(AVERAGES)))', 'for s in seeds), a) for a in (0,))'),
    ('ranked on dev-B', "work_to_target(row['curve'], 'devA', average", "work_to_target(row['curve'], 'devB', average"),
    ('dev-B kept in tuning rows', "'devB': p['devB'] if final else None", "'devB': p['devB']"),
    ('three settings go on', '.get(arm, (2, None))', '.get(arm, (3, None))'),
    ('a batch size may drop out', "'OR': (6, lambda c: c.batch, True)", "'OR': (6, None, True)"),
    ('the most accurate setting is forgotten', 'return out+[best]*(accurate and best not in out)', 'return out'),
    ('target on dev-B with another averaging time', "r['best_devB'][a]", "r['best_devB'][1]"),
    ('target on dev-B forgets the runs of the edge', 'for r in rows+list(part.rows.values()) if of(r)[0] == c)', 'for r in rows if of(r)[0] == c)'),
    ('budget 4 times the work', '5*least', '4*least'),
    ('budget from the mean, not the median', 'statistics.median(needs)', 'mean(needs)'),
    ('no edges', '    if c is None:', '    if True:'),
    ('edge: the wrong side', 'grid.values[0]: grid.beyond[0], grid.values[-1]: grid.beyond[1]', 'grid.values[0]: grid.beyond[1], grid.values[-1]: grid.beyond[0]'),
    ('edge: the best setting of seed 1', 'DEVELOPMENT, target, W)[0]; new = beyond', 'DEVELOPMENT[:1], target, W)[0]; new = beyond'),
    ('the reserve has no end', '+spare > room:', '+spare > 10**9:'),
    ('coupling groups get no next value in the version of R1b', "[:2 if answer['runs'] > 40 else 1]", '[:1]'),
    ('R2 gets next values in a version in which coupling groups were asked for none', " if v in e['offered'][name] else ", " if True else "),
    ('any size of the reserve, without an answer', "    if said.get('runs') not in RESERVES or not said.get('answer'):", "    said = {'runs': 84, 'answer': 'x', **said}\n    if False:"),
    ('nobody notices a rival that had to go without', "    if plan['refused'] and not getattr", '    if False and not getattr'),
    ('"more" goes on with the small reserve', "e['reserve']['runs']-FOR_RACE", '40-FOR_RACE'),
    ('edge runs of ordinary training not counted', "list(t['measuring']), list(t['spent'])", "list(t['measuring']), []"),
    ('the next H for whoever comes first', "widen(lab, arm, v, 'H', T, W, spent, room, allowed=not refused)", "widen(lab, arm, v, 'H', T, W, spent, room)"),
    ('R2 gets an H that coupling groups had to go without', "allowed=not (e['H_refused'] and name == 'H')", 'allowed=True'),
    ('layer groups take what R2 may need', 'four*(2-refused)', '0'),
    ('no next value for R1b', "dict.fromkeys((chosen(), best('R1').version))", '(chosen(),)'),
    ('values nobody tried are not named', "'untried': untried(runs, out['settings'], scale)", "'untried': []"),
    ('no R1b', 'if every.version != version else {}', 'if False else {}'),
    ('version chosen by the ratio, not by the work of coupling groups', "version = min(versions, key=lambda v: place(runs, best('CP', v, t), DEVELOPMENT, t, W)[:2])", "version = min(versions, key=lambda v: place(runs, best('CP', v, t), DEVELOPMENT, t, W).log_work-place(runs, best('R1', v, t), DEVELOPMENT, t, W).log_work)"),
    ('step 9.6 if one version misses', 'if all(sum(not ok', 'if any(sum(not ok'),
    ('step 9.6 after one miss', 'works(runs, c, T, W)) >= 2', 'works(runs, c, T, W)) >= 1'),
    ('the lowest target first', '(.005, .01), .7', '(.01, .005), .7'),
    ('lower target within all of W', '(.005, .01), .7', '(.005, .01), 1.'),
    ('lower target: only coupling groups have to reach it', "for a in ('CP', 'R1') for u, ok in works", "for a in ('CP',) for u, ok in works"),
    ('dev-B target not lowered', "'devB': aim['devB']-by,", "'devB': aim['devB'],"),
    ('lower target: averaging time of the full one', 'DEVELOPMENT, low, W).average', 'DEVELOPMENT, T, W).average'),
    ('lower target: number of seeds from the full one', 'steady(runs, low, W)', 'steady(runs, T, W)'),
    ('lower target: development ratios at the full one', 'compared(runs, low, W, versions)', 'compared(runs, T, W, versions)'),
    ('R2 is tuned for the lower target', "T, v = t['aim']['devA'], plan['version']", "T, v = plan['target']['devA'], plan['version']"),
    ('step 9.6 forgets a version that is not proven', "'proven': all(proven.values()), 'broken'", "'proven': True, 'broken'"),
    ('step 9.6: a measurement left out in one run does not count', "'left_out': any(r['left_out'] for z in rows for r in z)", "'left_out': all(r['left_out'] for z in rows for r in z)"),
    ('step 9.6: broken runs not counted', "sum(r['broken_down'] is not None for z in rows for r in z)", '0'),
    ("development ratio at coupling's setting upside down", "'at_couplings_setting': ratio(same, c, both)", "'at_couplings_setting': ratio(c, same, both)"),
    ('development misses exchanged', "'missed_CP': missed(c), 'missed_R1': missed(r)", "'missed_CP': missed(r), 'missed_R1': missed(c)"),
    ('size of Stage 1c ignored', "coupling_times=how.get('times', 1)", 'coupling_times=1'),
    ('late measurements made', "coupling_until=how.get('until') or math.inf", 'coupling_until=math.inf'),
    ('coupling groups are scored more often', 'score_every=every)', "score_every=every or (5. if c.arm == 'CP' else None))"),
    ('the scoring after the end of the budget is dropped', "'budget': W, 'curve': curve", "'budget': W, 'curve': [p for p in curve if p['u'] <= W]"),
    ('own and other half exchanged', "**{k: e['halves'][k] for k in ('own', 'other', 'agree', 'other_beyond_strength')}", "**{k: e['halves'][k] for k in ('agree', 'other_beyond_strength')}, 'own': e['halves']['other'], 'other': e['halves']['own']"),
    ('images stopped by the floor not stored', "'at_floor': some('at_floor')", "'at_floor': None"),
    ('R0 with the H of coupling groups', "('R0', 'R1')", "('R0', 'CP')"),
    ('any seed may be trained', 'if seed not in self.seeds:', 'if False:'),
    ('extra seeds for every arm', '(a in EXTRA or s < FIRST_FINAL+scale.seeds[0])', 'True'),
    ('projected hours of one seed', 'hours = sum(seconds[a] for a, _ in todo)/3600', 'hours = sum(seconds.values())/3600'),
    ('hours of unfinished parts forgotten', "for f in folder.glob('*.jsonl') for x", "for f in folder.glob('*.jsonl') if f.with_suffix('.json').exists() for x"),
    ("every model kept at coupling's averaging time", "plan['budget'], average=z['average'])", "plan['budget'], average=plan['settings']['CP']['average'])"),
    ('two jobs write one model file', '_{digest[:12]}.npy', '_x.npy'),
    ('RI without a win', 'for s in seeds if won else ():', 'for s in seeds:'),
    ('"measure" of other code accepted', "if old['code'] != records.code_digest():", 'if False:'),
    ('changed rows accepted', "if sha(file) != old['rows_sha256']:", 'if False:'),
    ('changed freeze file accepted', 'if known-{now}:', 'if False:'),
    ('a freeze file that does not follow from the runs', 'if json.dumps(make_plan(part, scale)[0]) != json.dumps(plan):', 'if False:'),
    ('dev-B numbers or other seeds in the tuning rows accepted', "    if {r['seed'] for r in rows} != set(DEVELOPMENT) or", '    if False and'),
    ('a target other than that of "more" accepted', "    if (plan['target'], plan['version']) != (now['target'], now['version']):", '    if False:'),
    ('a model with another accuracy accepted', "if abs(out[k]-m['devA']) > .001:", 'if False:'),
    ('changed marks.py accepted', "if sha(Path(marks.__file__)) != old['marks_sha256']:", 'if False:'),
    ('words with any freeze file and any marks', 'marks.from_stage2(frozen(part)[0],', "marks.from_stage2(part.needs('freeze', same_code=True)['plan'],"),
    ('words without final runs with any marks', 'same_marks(ended); said', 'said'),
    ('no stop where the race comes', "if part.needs('more_final', same_code=True)['race'] else", 'if False else'),
    ('race models take the place of final models', "    if wrong := [k for k, m in race['models'].items() if k.split(' ')[1:] != ['race', 'seed', str(m['seed'])]]:", '    if wrong := []:'),
    ('a changed model is listed', "if sha(part.folder/m['file']) != m['sha256']:", 'if False:'),
    ('a changed model is scored', '    if changed:', '    if False:'),
    ('test images opened a second time', "open(mark, 'x')", "open(mark, 'w')"),
    ('two jobs open the test images in one instant', "            with open(mark, 'x') as f:", "            if mark.exists():\n                raise FileExistsError\n            with open(mark, 'w') as f:"),
    ('test images read before that is written down', "        try:\n            with open(mark, 'x')", "        test, out = tests(), {}\n        try:\n            with open(mark, 'x')"),
    ('test images through the first map of seed 101', 'd = data.features(test, seed, scale.width); out |=', 'd = data.features(test, 101, scale.width); out |='),
    ("every arm gets the test accuracy of coupling's model", "out |= {k: accuracy(part.folder/m['file'], d, 0", "out |= {k: accuracy(part.folder/listed[f'CP seed {seed}']['file'], d, 0"),
    ('half of the test images', 'd, 0, len(d.x)) for k, m', 'd, 0, len(d.x)//2) for k, m'),
    ('test images scaled otherwise', '.float()/255-mean)/spread, labels', '.float()/255-mean), labels'),
    ('three settings of CP0 and R0 share one key', "([f'factor {self.factor:g}'] if self.factor else [])", '[]'),
    ('two forms of LS share one key', "(['outer'] if self.outer else [])", '[]'),
    ('all seeds go through the first map of the first one', 'if self.held[0] != seed:', 'if self.held[0] is None:'),
    ('random groups start the final runs from other weights', "else c.arm, seed, c.rate, budget", "else c.arm, seed+1000*(c.arm == 'R1' and seed > 100), c.rate, budget"),
    ('one final run too few', "    for a, s in todo:\n        z = plan['settings'][a]", "    for a, s in todo[:-1]:\n        z = plan['settings'][a]"),
    ('digest without this file', "+{sha(Path(__file__))[:16]}'", "'"),
]


def check_faults() -> None:
    text = (HERE/'stage2.py').read_text(); off = [what for what, right, _ in FAULTS if text.count(right) != 1]; assert not off, f'the text to replace is not there once: {off}'

    def noticed(fault: tuple) -> bool:
        what, right, wrong = fault
        with tempfile.TemporaryDirectory() as f:
            f = Path(f)/'code'; shutil.copytree(HERE, f, ignore=shutil.ignore_patterns('__pycache__')); (f/'stage2.py').write_text(text.replace(right, wrong)); out = subprocess.run([sys.executable, 'stage2_test.py', 'rules', 'whole', 'refusals', 'files'], cwd=f, capture_output=True, text=True)
        said = [x.strip() for x in out.stdout.splitlines() if x.startswith('   ') and not re.fullmatch(r' +\d+ s', x)]+out.stderr.strip().splitlines()[-1:]; print(f'   {"noticed" if out.returncode else "NOT NOTICED"}: {what} | {(said or [""])[0][:150]}', flush=True); return out.returncode != 0
    with ThreadPoolExecutor(2) as pool:
        seen = list(pool.map(noticed, FAULTS))
    tell('planted faults', [('not noticed', seen.count(False), 0, 'below'), ('faults', len(FAULTS), 1, 'above')])


def main(argc: int, *argv: str) -> int:
    every = {'rules': check_rules, 'whole': check_whole, 'refusals': check_refusals, 'files': check_files, 'chain': check_chain}; torch.set_num_threads(2)
    if argc < 2:
        print(__doc__); return 2
    for k in (every if argv[1] == 'all' else argv[1:]):
        t = time.perf_counter(); (every|{'faults': check_faults})[k](); print(f'   {time.perf_counter()-t:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
