"""Stage 2 of X11 (SPEC section 9, steps 1 to 7) and the runs and the one scoring of Stage 4 (section 11, Amendment 1 A4). One command per part, in this order; each one refuses if an earlier part is missing, did not pass, was changed or was made with other code.
usage: python stage2.py PART IMAGES [minutes]
  ordinary    step 1    ordinary training: 4 batch sizes x 7 rates on seed 1, the best 6 (and the most accurate) on seeds 2, 3, 4
  target      step 2    the edge of that grid (step 5), then the target T on dev-A and dev-B and the budget W
  tune        step 3    CP, R1, LY and LS, 45 runs each
  edges       step 5    needs reserve.json with the owner's answer (AMENDMENT_2.md). The next value where a best rate or H lies at the edge of its grid, from the reserve; then step 6: is T missed in every version, and at which target does the test go on?
  more        step 4    R2, CP0 and R0 in the chosen version, and their edges
  freeze      step 7    everything the final runs need, from development seeds alone, in one file: freeze.1.json (no GPU)
  final       section 11 (1): all arms on seeds 101 up
  more_final  A4        random partners (RI), only if CP meets the work part of the WORKS rule
  models      section 11 (4): the list of all kept models with their hashes. If grouping meets the work part at the full target, the RACE comes before this part; it is not built here, and this part stops with a message
  score       section 11 (4): the test images, once, all models together
  words                 the words and sentences of marks.py from the stored files; writes nothing
IMAGES: real (Fashion-MNIST) | random (made-up, full size) | tiny (made-up, small net, for the self test). Results: results/x11/stage2/ (stage2_random, stage2_tiny); "measure" of Stage 1 is read from stage1/ beside it.
minutes: stop before this time and keep what is done (default 52); the same command goes on. Exit codes: 0 finished, 1 finished but the test ends here (or, with a traceback, a crash: the rows are safe), 3 time is up, 4 refused.

ROW FORMAT. One JSON line per run, in PART.1.jsonl (records.py adds key, code, when, machine, took):
  arm         'CP' 'R1' 'R1b' 'R2' 'LY' 'OR' 'LS' 'CP0' 'R0' 'RI'       (R1b is R1 in its own best version; DP is OR, only the clock differs)
  version     'V1' 'V2' 'V3', null for OR and LS
  H           local steps per round, null for OR
  rate, batch, outer (LS with outer momentum), factor (CP0, R0: the fixed factor, else null), seed (1 to 4 development, 101 up final), budget (W in u)
  curve       [{u, updates, devA: [3 numbers], devB: [3 numbers]}, ...]  one entry per scoring; the three numbers belong to the averaging times 30, 100, 300 u. engine.work_to_target(curve, 'devB', average, target, budget) reads it.
              In DEVELOPMENT rows devB is null: these numbers are not kept, so no tuning can lean on them. The one thing step 2 needs from dev-B stands in OR's development rows alone: best_devB = [3 numbers]
  halves      [{u, point, own, other, agree, other_beyond_strength, extra_share: [half A, half B], dead_units_per_group: [4], units_that_changed_gpu}, ...]  one entry per measurement of the coupling that was made (CP, CP0, RI); point = 1, 2, 3, 4 for the measurement due at 2, 10, 25, 50% of W; u = work when it began
  left_out    [{u, point}, ...]  measurements due but left out under Stage 1c (also in R1 and R0, which then keep their groups too)
  regrouped_at [u, ...]  every time groups were made; the first one is the end of the shared start phase (empty for OR, LS, LY)
  u, updates, seconds, u_by_part {steps, pool, leaders, coupling, grouping}, megabytes_per_gpu {...}
  alpha       [[u, factors ...], ...]  leader factors over time, about 50 rounds of the run; clipped = mean share of factors on a limit; at_floor = mean share of images stopped by the floor of the cut step (null where there is none)
  broken_down null, or why the run ended early (A3: a target reached before counts, one not reached by then is missed, with work W)
  average, model {file, sha256, devA}     final rows of all arms but RI: place (0, 1, 2) of the arm's averaging time and the model that was kept (best dev-A accuracy within W); the file has the first digits of its hash in its name, so no job can overwrite the model of another

PLAN. freeze.1.json holds under "plan":
  target      {devA, devB, lower_by, full_devA, full_devB}: devA and devB are the ones in force; lower_by = 0, or 0.005 or 0.010 in the case of step 9.6 (0 with no_race set: no lower target exists, the test ends in "edges")
  budget (W), seeds (n), version, versions, settings {arm: {arm, version, H, rate, batch, outer, factor, average}}; R1b only if it exists; average = place in the three numbers
  proven      true if the chosen version's measure of the coupling passed Stage 1c; false if it went on under Amendment 1, A5
  no_race     null, or in the case of step 9.6 {halves_agreed, left_out, proven, broken (how many of these runs broke down), runs: [keys]} of CP's best setting in every version, four seeds each
  refused     [text, ...]: next values that a rival of coupling groups (R1, R2, LS) asked for and did not get; empty with a reserve of 84. If it is not empty, marks.py must bar WORKS (AMENDMENT_2.md)
  untried     [text, ...]: best settings that lie at the edge of a grid whose next value was never run (reserve too small, or a version that got none). The words name them beside the result
  development {version: {random_over_coupling, at_couplings_setting (null if never run), seeds_at_couplings_setting, missed_CP, missed_R1}}: ratios of the development seeds, no mark
  measuring   {version: {times, until, proven}}: what Stage 1c decided (size of a measurement, u from which on none is made)

SCORES. score.1.json holds under "test": {key of the final row: test accuracy}; the key is 'ARM seed S'.

CALLED FROM HERE: marks.work_part(rows, plan) -> bool: does CP meet the work part of the grouping WORKS rule (section 12: everything of that rule but the test accuracy), at the target in force, on dev-B, against R1, R2 and R1b if present? rows = the list of all rows of the part 'final'."""
import hashlib
import io
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

import coupling
import data
import marks
import records
from engine import BATCH, COUPLING_AT, Setting, Trainer, work_to_target
from net import Shape, Weights, forward
from records import Part, Refused, Unfinished
from stage1 import AVERAGES, DEVELOPMENT, RATES, VERSIONS, best_accuracy, load_images, mean

DEVELOPMENT = DEVELOPMENT[:4]                           # seeds of tuning; the final seeds are 101, 102, ...
FIRST_FINAL = 101
FORMS = ((128, False), (128, True), (512, False))       # LS: images per GPU and step, outer momentum
FACTORS = (.25, .5, 1.)                                 # CP0, R0: the fixed factor in place of the leaders
BELOW, LOWER, IN_TIME = .003, (.005, .01), .7           # the target below the best accuracy; the two lower targets of step 9.6 and the share of W within which both arms must reach them
RESERVES, FOR_RACE = (40, 84), 12                       # runs for next values and the race settings; 12 of them stay back for the race (step 8). 40 is the number of SPEC 9.5, 84 always fits (AMENDMENT_2.md: OR 8, rate and H of R1, R1b, LS, CP, CP in the version of R1b, R2 and LY 56, R0 and CP0 8, race 12) and needs the owner's yes (SPEC 13, e)
EXTRA = ('CP', 'R1', 'R1b', 'R2', 'OR')                 # the arms that get more than 20 seeds
ARMS = ('CP', 'R1', 'R1b', 'R2', 'LY', 'OR', 'LS', 'CP0', 'R0')


class Grid(NamedTuple):
    values: tuple
    beyond: tuple                                       # the next value below and above, tried once if the best value lies at the edge


class Scale(NamedTuple):
    width: int = 1568
    rate: Grid = Grid(RATES, (1e-4, 1e-2))
    H: Grid = Grid((8, 32, 128), (2, 512))
    own_rate: Grid = Grid(tuple(1.25e-4*2**k for k in range(7)), (6.25e-5, 1.6e-2))     # ordinary training
    batch: Grid = Grid((128, 512, 2048, 8192), (32, 32768))
    first: float = 3900                                 # budget of ordinary training before W is known, and u between its scorings
    every: float = 25
    least: float = 4000                                 # limits of W
    most: float = 10000
    seeds: tuple = (20, 40)                             # final seeds: at least, at most
    sizes: dict = coupling.SIZES


TINY = Scale(32, Grid((1e-3, 3e-3), (3e-4, 1e-2)), Grid((2, 4), (1, 8)), Grid((1e-3, 3e-3, 9e-3), (3e-4, 2.7e-2)), Grid((128, 512), (32, 2048)), 300, 10, 400, 500, (3, 5), {'block': coupling.Size(512, 256, 1024), 'move': coupling.Size(512, 512)})


class Choice(NamedTuple):
    """One setting of one arm, without the seed."""
    arm: str
    version: str | None = None
    H: int | None = None
    rate: float = 1e-3
    batch: int = BATCH
    outer: bool = False
    factor: float | None = None

    def __str__(self) -> str:
        return ' '.join([self.arm]+([self.version] if self.version else [])+([f'H {self.H}'] if self.H else [])+([f'batch {self.batch}'] if self.arm in ('OR', 'LS') else [])+(['outer'] if self.outer else [])+([f'factor {self.factor:g}'] if self.factor else [])+[f'rate {self.rate:g}'])


def choice(stored: dict) -> Choice:
    return Choice(*(stored[k] for k in Choice._fields))


def sha(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def code() -> str:
    """The digest of the engine and of Stage 1 (records.CODE), then that of this file. A part refuses rows and earlier parts made with any other."""
    return f'{records.code_digest()}+{sha(Path(__file__))[:16]}'


# ---- runs

def record(t: Trainer, c: Choice, final: bool) -> dict:
    out = t.run(); W, events = t.s.budget, out['events']; point = lambda e: {'u': e['u'], 'point': sum(e['u'] >= f*W for f in COUPLING_AT)}; some = lambda k: mean(e[k] for e in events if k in e) if any(k in e for e in events) else None
    seen = {int(50*e['u']/W): [e['u'], *e['alpha']] for e in reversed(events) if 'alpha' in e}; curve = [{**{k: p[k] for k in ('u', 'updates', 'devA')}, 'devB': p['devB'] if final else None} for p in out['curve']]
    return {**c._asdict(), 'seed': t.s.seed, 'budget': W, 'curve': curve, **({'best_devB': [max(p['devB'][a] for p in out['curve'] if p['u'] <= W) for a in range(len(AVERAGES))]} if c.arm == 'OR' and not final else {}),
            'halves': [{**point(e), **{k: e['halves'][k] for k in ('own', 'other', 'agree', 'other_beyond_strength')}, **{k: e.get(k) for k in ('extra_share', 'dead_units_per_group', 'units_that_changed_gpu')}} for e in events if 'halves' in e], 'left_out': [point(e) for e in events if 'left_out' in e],
            'regrouped_at': [e['u'] for e in events if 'units_that_changed_gpu' in e], **{k: out[k] for k in ('u', 'updates', 'seconds', 'u_by_part', 'megabytes_per_gpu')}, 'alpha': [seen[k] for k in sorted(seen)], 'clipped': some('clipped'), 'at_floor': some('at_floor'), 'broken_down': next((e['broken_down'] for e in events if 'broken_down' in e), None)}


def blind(row: dict) -> dict:
    """What tuning may see of a run: nothing from dev-B. (Its curve holds no dev-B numbers in development either; best_devB is for target() alone.)"""
    return {k: v for k, v in row.items() if k != 'best_devB'}


class Lab:
    """Trains the runs of one part and holds the runs of the earlier ones, blind. Only the seeds given here can be trained."""

    def __init__(self, part: Part, images: data.Images, scale: Scale, seeds: tuple, measuring: dict = {}, earlier: list = (), stamp: dict = {}):
        self.part, self.images, self.scale, self.seeds, self.measuring, self.stamp = part, images, scale, seeds, measuring, stamp; self.runs = {of(r): blind(r) for r in earlier}; self.held = (None, None)

    def run(self, c: Choice, seed: int, budget: float, every: float = None, average: int = None) -> dict:
        """average: place of the averaging time whose best model is kept (final runs only)."""
        if seed not in self.seeds:
            raise Refused(f'"{self.part.name}" may not use seed {seed}')

        def act():
            if self.held[0] != seed:
                self.held = (None, None); self.held = (seed, data.features(self.images, seed, self.scale.width))
            how = self.measuring.get(c.version, {}); s = Setting('R1' if c.arm == 'R1b' else c.arm, seed, c.rate, budget, H=c.H or 1, batch=c.batch, outer=c.outer, version=c.version or 'V2', factor=c.factor, averages=AVERAGES,
                                                                       coupling_times=how.get('times', 1), coupling_until=how.get('until') or math.inf, score_every=every)
            t = Trainer(s, self.held[1], Shape(width=self.scale.width), sizes=self.scale.sizes); row = record(t, c, seed not in DEVELOPMENT); return {**row, **self.stamp, **(keep(t, self.part.folder, c.arm, average) if average is not None else {})}
        row = blind(self.part.do(f'{c} seed {seed}', act)); self.runs[c, seed] = row; return row


def of(row: dict) -> tuple[Choice, int]:
    return choice(row), row['seed']


def keep(t: Trainer, folder: Path, arm: str, average: int) -> dict:
    """Section 11: the averaged weights with the best dev-A accuracy within W. The name of the file holds its hash: if two jobs train the same run, the one that is stopped cannot replace the model of the other."""
    accuracy, w = t.best[AVERAGES[average]]; raw = io.BytesIO(); np.save(raw, w.flat.cpu().numpy()); digest = hashlib.sha256(raw.getvalue()).hexdigest()
    file = folder/'models'/f'{arm}_seed{t.s.seed}_{digest[:12]}.npy'; file.parent.mkdir(exist_ok=True); part = file.with_suffix('.part'); part.write_bytes(raw.getvalue()); part.rename(file)
    return {'average': average, 'model': {'file': f'models/{file.name}', 'sha256': digest, 'devA': accuracy}}


def rows_of(part: Part, *names: str) -> list:
    """The rows of finished earlier parts, as they were when those parts ended."""
    rows = []
    for name in names:
        old = part.needs(name, same_code=True); file = part.folder/f'{name}.{old["attempt"]}.jsonl'
        if sha(file) != old['rows_sha256']:
            raise Refused(f'{file.name} was changed after "{name}" was finished')
        rows += map(json.loads, file.read_text().splitlines())
    return rows


def close(part: Part, words: list, passed: bool = True, **numbers) -> dict:
    part.add(''); return part.finish(words, passed, False, rows_sha256=sha(part.file), **numbers)


def broken(part: Part) -> str:
    """Two numbers that Amendment 1, A3 wants per arm. The engine does not record the second one for CP0 and R0."""
    rows = [r['arm'] for r in part.rows.values() if r.get('broken_down')]; share = {a: mean(x) for a in dict.fromkeys(r['arm'] for r in part.rows.values()) if (x := [r['at_floor'] for r in part.rows.values() if r['arm'] == a and r['at_floor'] is not None])}
    return 'runs that broke down: '+(', '.join(f'{a} {rows.count(a)}' for a in dict.fromkeys(rows)) or 'none')+(' | share of images stopped by the floor of the cut step: '+', '.join(f'{a} {100*x:.1f}%' for a, x in share.items()) if share else '')


def hours(folder: Path) -> float:
    """GPU hours of all items stored so far, those of unfinished parts included."""
    return sum(float(x) for f in folder.glob('*.jsonl') for x in re.findall(r'"took": ([0-9.]+)', f.read_text()))/3600


# ---- the one rule for every arm (step 9): lowest mean log work, a miss counts with W, ties to the higher dev-A accuracy; the averaging time by the same rule

def work(row: dict, average: int, target: float, W: float) -> tuple[float, bool]:
    u = work_to_target(row['curve'], 'devA', average, target, row['budget']); return (W, False) if u is None else (u, True)


class Place(NamedTuple):
    """Where a setting stands; the smaller the better. average: the place of its best averaging time."""
    log_work: float
    minus_accuracy: float
    average: int


def place(runs: dict, c: Choice, seeds: tuple, target: float, W: float) -> Place:
    return min(Place(mean(math.log(work(runs[c, s], a, target, W)[0]) for s in seeds), -mean(best_accuracy(runs[c, s], a) for s in seeds), a) for a in range(len(AVERAGES)))


def works(runs: dict, c: Choice, target: float, W: float) -> list:
    """(work, reached?) on the four development seeds, with the setting's own averaging time."""
    a = place(runs, c, DEVELOPMENT, target, W).average; return [work(runs[c, s], a, target, W) for s in DEVELOPMENT]


def ranked(runs: dict, pool: list, seeds: tuple, target: float, W: float) -> list:
    return sorted(pool, key=lambda c: place(runs, c, seeds, target, W)[:2])


def top(runs: dict, c: Choice) -> float:
    """Best accuracy on seed 1, over the averaging times."""
    return max(best_accuracy(runs[c, DEVELOPMENT[0]], a) for a in range(len(AVERAGES)))


def go_on(runs: dict, pool: list, target: float, W: float, count: int, each=None, accurate: bool = False) -> list:
    """The best settings on seed 1; each: at least one for every value of it; accurate: the most accurate one too, because the target needs it (step 1)."""
    order, first = ranked(runs, pool, DEVELOPMENT[:1], target, W), {}
    for c in order if each else ():
        first.setdefault(each(c), c)
    first = list(first.values()); out = first+[c for c in order if c not in first][:max(0, count-len(first))]; best = max(pool, key=lambda c: top(runs, c)); return out+[best]*(accurate and best not in out)


def pool_of(runs: dict, arm: str, version: str = None, seeds: tuple = DEVELOPMENT) -> list:
    """All settings of an arm that were run on all these seeds, in the order of the runs."""
    return [c for c, s in runs if s == seeds[0] and c.arm == arm and version in (None, c.version) and all((c, k) in runs for k in seeds)]


def rule(arm: str) -> tuple:
    """How many settings go on from seed 1, what has to be among them at least once, and does the most accurate one go on in any case?"""
    return {'OR': (6, lambda c: c.batch, True), 'LS': (6, lambda c: (c.batch, c.outer))}.get(arm, (2, None))


def grids(arm: str, scale: Scale) -> dict:
    return {'rate': scale.own_rate, 'batch': scale.batch} if arm == 'OR' else {'rate': scale.rate} if arm in ('CP0', 'R0') else {'rate': scale.rate, 'H': scale.H}


def beyond(grid: Grid, value):
    """The next value of a grid, if this one lies at its edge, else None."""
    return {grid.values[0]: grid.beyond[0], grid.values[-1]: grid.beyond[1]}.get(value)


def at_edge(lab: Lab, arm: str, version: str, name: str, target: float, W: float) -> tuple[Choice, Choice | None]:
    """The best setting of an arm, and the same with the next value of its rate, H or batch size (name) if the best one lies at the edge of its grid."""
    best = ranked(lab.runs, pool_of(lab.runs, arm, version), DEVELOPMENT, target, W)[0]; new = beyond(grids(arm, lab.scale)[name], getattr(best, name)); return best, None if new is None else best._replace(**{name: new})


def reserve(folder: Path) -> dict:
    """The owner's answer on the size of the reserve, written down by the lead: reserve.json with {"runs": 40 or 84, "answer": the owner's words, "when": ...}. Asked for by "edges", the first part that can need more than 40, and kept in its summary."""
    file = folder/'reserve.json'; said = json.loads(file.read_text()) if file.exists() else {}
    if said.get('runs') not in RESERVES or not said.get('answer'):
        raise Refused(f'{file.name} with the owner\'s answer on the size of the reserve is needed first: {{"runs": 40 or 84, "answer": "...", "when": "..."}} (AMENDMENT_2.md)')
    return said


def widen(lab: Lab, arm: str, version: str, name: str, target: float, W: float, spent: list, room: int, spare: int = 0, allowed: bool = True, **more) -> list:
    """Step 5: if the best rate, H or batch size (name) of an arm lies at the edge of its grid, the next value is added once, with the rest of the best setting. It runs on seed 1 and goes on to the other seeds by the rule of its arm.
    spent: names of the runs taken from the reserve so far, added to here. room: how many it has for next values. spare: runs that have to be left for others. allowed: False if the arms that must be treated alike do not all fit. Returns what is to be said."""
    best, c = at_edge(lab, arm, version, name, target, W); before = len(spent)
    if c is None:
        return []
    if not allowed or before+len(DEVELOPMENT)+spare > room:
        return [f'NOT ADDED, the reserve is too small{"" if allowed else " for all arms alike"}: {c} (best so far: {best})']
    for s in DEVELOPMENT:
        if s == DEVELOPMENT[0] or c in go_on(lab.runs, pool_of(lab.runs, arm, c.version, DEVELOPMENT[:1]), target, W, *rule(arm)):
            lab.run(c, s, W, **more); spent.append(f'{c} seed {s}')
    return [f'edge of the grid: {best} is best, so {c} was added on {len(spent)-before} seed{"s" if len(spent)-before > 1 else ""}']


def untried(runs: dict, settings: dict, scale: Scale) -> list:
    """Best settings at the edge of a grid whose next value this arm never ran in this version. They stand beside the final word."""
    out = []
    for a, c in settings.items():
        arm = 'R1' if a == 'R1b' else a
        for name, grid in grids(arm, scale).items():
            new = beyond(grid, getattr(c, name)); out += [f'{c}: {name} {new:g}'] if new is not None and not any((k.arm, k.version, getattr(k, name)) == (arm, c.version, new) for k, _ in runs) else []
    return out


def two_steps(lab: Lab, pools: list, target: float, W: float) -> None:
    """Every setting on seed 1, then the best of every pool on the other development seeds; seed after seed, because the first map belongs to the seed."""
    for c in [c for pool in pools for c in pool]:
        lab.run(c, DEVELOPMENT[0], W)
    best = [c for pool in pools for c in go_on(lab.runs, pool, target, W, *rule(pool[0].arm))]
    for s in DEVELOPMENT[1:]:
        for c in best:
            lab.run(c, s, W)


# ---- steps 1 and 2: ordinary training, target, budget

def ordinary(part: Part, images: data.Images, scale: Scale) -> dict:
    lab = Lab(part, images, scale, DEVELOPMENT); one, W = DEVELOPMENT[0], scale.first; grid = [Choice('OR', batch=b, rate=r) for b in scale.batch.values for r in scale.own_rate.values]
    for c in grid:
        lab.run(c, one, W, scale.every)
    target = max(top(lab.runs, c) for c in grid)-BELOW; best = go_on(lab.runs, grid, target, W, *rule('OR'))
    for s in DEVELOPMENT[1:]:
        for c in best:
            lab.run(c, s, W, scale.every)
    return close(part, [f'step 1: ordinary training, {len(part.rows)} runs of {W:g} u; provisional target {target:.4f} on dev-A, seed 1; {len(best)} settings have four seeds: {", ".join(map(str, best))}', 'Next: target'], provisional_target=target)


def aims(runs: dict, W: float) -> tuple[Choice, int, float]:
    """The most accurate setting of ordinary training with four seeds, its averaging time, and T_A."""
    c, a = max(((c, a) for c in pool_of(runs, 'OR') for a in range(len(AVERAGES))), key=lambda k: mean(best_accuracy(runs[k[0], s], k[1]) for s in DEVELOPMENT)); return c, a, mean(best_accuracy(runs[c, s], a) for s in DEVELOPMENT)-BELOW


def target(part: Part, images: data.Images, scale: Scale) -> dict:
    """Step 2. The edge of ordinary training's own grid (step 5) comes first: the target and the budget rest on its best settings and cannot move any more once the other arms have run."""
    measuring = measured(part.folder); rows = rows_of(part, 'ordinary'); lab = Lab(part, images, scale, DEVELOPMENT, earlier=rows); W, spent = scale.first, []; T = aims(lab.runs, W)[2]
    words = [w for name in ('rate', 'batch') for w in widen(lab, 'OR', None, name, T, W, spent, 2*len(DEVELOPMENT), every=scale.every)]
    c, a, T = aims(lab.runs, W); T_B = mean(r['best_devB'][a] for r in rows+list(part.rows.values()) if of(r)[0] == c)-BELOW; fast = ranked(lab.runs, pool_of(lab.runs, 'OR'), DEVELOPMENT, T, W); p = place(lab.runs, fast[0], DEVELOPMENT, T, W)
    needs = [u for u, _ in works(lab.runs, fast[0], T, W)]; least = statistics.median(needs); budget = min(scale.most, max(scale.least, 5*least)); per_batch = {}
    for k in fast:
        per_batch.setdefault(k.batch, k)
    return close(part, words+[f'step 2: most accurate is {c} with averages over {AVERAGES[a]} u: target {T:.4f} on dev-A, {T_B:.4f} on dev-B', f'step 2: fastest is {fast[0]} with averages over {AVERAGES[p.average]} u: median work {least:.0f} u, so the budget W is {budget:.0f} u', f'kept for the race, fastest of each batch size: {", ".join(map(str, per_batch.values()))}',
                              *(f'{v}: coupling measured at {m["times"]} times the size'+(f', measurements at or after {m["until"]:g} u left out' if m['until'] else '') for v, m in measuring.items()), 'Next: tune'],
                 aim={'devA': T, 'devB': T_B}, budget=budget, ordinary_work=needs, most_accurate=[*c, a], fastest_per_batch=per_batch, measuring=measuring, spent=spent)


def measured(folder: Path) -> dict:
    """What Stage 1c decided: for every version that is left, the size of a measurement and the u from which on measurements are left out."""
    before = folder.with_name(folder.name.replace('stage2', 'stage1')); old = records.needed(before, 'measure')
    if old['code'] != records.code_digest():
        raise Refused(f'"measure" of Stage 1 was made with other code ({old["code"]}, now {records.code_digest()})')
    return {v: {k: old['final'][kind][k] for k in ('times', 'until', 'proven')} for v, (_, kind, _) in VERSIONS.items() if not old['final'][kind]['dropped']}


# ---- steps 3 to 5

def tune(part: Part, images: data.Images, scale: Scale) -> dict:
    t = part.needs('target', same_code=True); lab = Lab(part, images, scale, DEVELOPMENT, t['measuring']); T, W = t['aim']['devA'], t['budget']
    pools = [[Choice(arm, v, H, r) for r in scale.rate.values for H in scale.H.values] for arm in ('CP', 'R1', 'LY') for v in t['measuring']]+[[Choice('LS', H=H, rate=r, batch=b, outer=o) for b, o in FORMS for r in scale.rate.values for H in scale.H.values]]
    two_steps(lab, pools, T, W); count = {a: sum(r['arm'] == a for r in part.rows.values()) for a in ('CP', 'R1', 'LY', 'LS')}
    return close(part, [f'step 3: runs {count}, budget {W:.0f} u, target {T:.4f} on dev-A', broken(part), 'Next: edges'])


def settle(runs: dict, t: dict, scale: Scale) -> dict:
    """The plan, from development runs alone (t: the summary of "target"): target in force, version, best settings, number of final seeds. Step 9.6: if coupling groups miss T on two or more seeds in every version, everything is ranked again
    at the highest lower target that CP and R1 both reach on all seeds within 70% of W. no_race set and lower_by 0: there is no such target."""
    aim, W, versions, proven = t['aim'], t['budget'], list(t['measuring']), {v: m['proven'] for v, m in t['measuring'].items()}; T = aim['devA']; best = lambda arm, v, t: ranked(runs, pool_of(runs, arm, v), DEVELOPMENT, t, W)[0]

    def choose(t: float) -> dict:
        version = min(versions, key=lambda v: place(runs, best('CP', v, t), DEVELOPMENT, t, W)[:2]); every = best('R1', None, t); z = {a: best(a, version, t) for a in ('CP', 'R1', 'LY', 'R2', 'CP0', 'R0') if pool_of(runs, a, version)}|{a: best(a, None, t) for a in ('OR', 'LS')}
        return {'version': version, 'settings': z|({'R1b': every._replace(arm='R1b')} if every.version != version else {})}
    lost = {v: best('CP', v, T) for v in versions}; by, no_race = 0., None
    if all(sum(not ok for _, ok in works(runs, c, T, W)) >= 2 for c in lost.values()):
        rows = [[runs[c, s] for s in DEVELOPMENT] for c in lost.values()]; no_race = {'halves_agreed': all(map(agreed, rows)), 'left_out': any(r['left_out'] for z in rows for r in z), 'proven': all(proven.values()), 'broken': sum(r['broken_down'] is not None for z in rows for r in z), 'runs': [f'{c} seed {s}' for c in lost.values() for s in DEVELOPMENT]}
        in_time = lambda t: all(u <= IN_TIME*W and ok for a in ('CP', 'R1') for u, ok in works(runs, choose(t)['settings'][a], t, W)); by = next((x for x in LOWER if in_time(T-x)), 0.)
    low = T-by; out = choose(low); average = lambda c: place(runs, c._replace(arm='R1') if c.arm == 'R1b' else c, DEVELOPMENT, low, W).average
    return {'target': {'devA': low, 'devB': aim['devB']-by, 'lower_by': by, 'full_devA': T, 'full_devB': aim['devB']}, 'version': out['version'], 'settings': {a: {**out['settings'][a]._asdict(), 'average': average(out['settings'][a])} for a in ARMS if a in out['settings']},
            'budget': W, 'seeds': min(scale.seeds[1], max(scale.seeds[0], marks.seeds_needed(steady(runs, low, W)))), 'versions': versions, 'proven': proven[out['version']], 'no_race': no_race, 'measuring': t['measuring'], 'development': compared(runs, low, W, versions), 'untried': untried(runs, out['settings'], scale)}


def agreed(rows: list) -> bool:
    """Did the halves of the coupling agree at every measurement due in these runs? The same rule as for the final runs (marks.measured_well). None of them reached the target, so all of their measurements count."""
    return marks.measured_well([{'missed': True, 'measured': marks.measurements(r)} for r in rows])['agree']


def edges(part: Part, images: data.Images, scale: Scale) -> dict:
    """Step 5 for the arms of step 3, before step 4, because step 4 needs the version and H that come out of it. First the next rate of every arm that counts in a mark; that always fits: at most 8 runs for OR and 4 each for R1, R1b, LS, CP and R2
    are the 28 there are in a reserve of 40. Then the next H, for all of these arms that ask for it or for none (SPEC 9.5, "same effort"): no arm may go without a value that another one gets. R2 asks later, in "more"; its rate and H are kept free. LY counts in no mark and comes last.
    offered: the versions in which CP was asked for a next rate or H; no arm gets one in any other version (see "more"). With a reserve of 84 everything fits, and CP gets its next values in R1's best version too, because the test may go on there at a lower target (AMENDMENT_2.md)."""
    answer = reserve(part.folder); room = answer['runs']-FOR_RACE; t = part.needs('target', same_code=True); lab = Lab(part, images, scale, DEVELOPMENT, t['measuring'], rows_of(part, 'ordinary', 'target', 'tune')); T, W, versions, spent = t['aim']['devA'], t['budget'], list(t['measuring']), list(t['spent'])
    best = lambda arm, v=None: ranked(lab.runs, pool_of(lab.runs, arm, v), DEVELOPMENT, T, W)[0]; chosen = lambda: min(versions, key=lambda v: place(lab.runs, best('CP', v), DEVELOPMENT, T, W)[:2]); words = []; four = len(DEVELOPMENT)
    both = lambda: list(dict.fromkeys((chosen(), best('R1').version))); marked = lambda: [('R1', v) for v in both()]+[('LS', None)]+[('CP', v) for v in both()[:2 if answer['runs'] > 40 else 1]]
    offered = {'rate': [v for arm, v in marked() if arm == 'CP']}
    for arm, v in marked():
        words += widen(lab, arm, v, 'rate', T, W, spent, room)
    offered['H'] = [v for arm, v in marked() if arm == 'CP']; ask = [(arm, v) for arm, v in marked() if at_edge(lab, arm, v, 'H', T, W)[1]]; refused = bool(ask) and len(spent)+four*(len(ask)+2) > room
    for arm, v in ask:
        words += widen(lab, arm, v, 'H', T, W, spent, room, allowed=not refused)
    for name in ('rate', 'H'):
        words += widen(lab, 'LY', chosen(), name, T, W, spent, room, four*(2-refused), not (refused and name == 'H'))
    plan = settle(lab.runs, t, scale); by = plan['target']['lower_by']; ends = bool(plan['no_race']) and not by
    words += [f'step 5: {len(spent)} of {room} runs of the reserve used ({FOR_RACE} more stay back for the race settings); the owner on its size: {answer["answer"]}']
    words += [broken(part), *ratios(plan)]
    if plan['no_race']:
        words += ['step 6: coupling groups MISS the target on two or more of four seeds in every version. There is no race. '+(f'The grouping question is asked at the target {100*by:.1f} points lower ({plan["target"]["devA"]:.4f} on dev-A).' if by else 'STOP. There is no lower target that both coupling and random groups reach on all four seeds within 70% of W: no final runs, no test images. Next: words')]
    return close(part, words+([f'version {plan["version"]}', 'Next: more'] if not ends else []), not ends, plan=plan, spent=spent, reserve=answer, offered=offered, H_refused=refused, not_added=[w for w in words if w.startswith('NOT ADDED')], marks_sha256=sha(Path(marks.__file__)))


def more(part: Part, images: data.Images, scale: Scale) -> dict:
    """Step 4: R2, CP0 and R0 in the chosen version, then their own edges. What goes on is chosen at the full target T, as for CP and R1 in "tune", also if the test goes on at a lower one: "freeze" ranks the runs of all arms again there (step 9.6), and none may have been tuned for it.
    At a lower target the test may go on in a version in which "edges" offered no next values to CP and R1. Then nobody gets any there, or R2 alone would have them (REVIEW_amendment_2.md, 2)."""
    t, e = part.needs('target', same_code=True), part.needs('edges', same_code=True); lab = Lab(part, images, scale, DEVELOPMENT, t['measuring'], rows_of(part, 'tune', 'edges')); W, plan, spent, room = t['budget'], e['plan'], list(e['spent']), e['reserve']['runs']-FOR_RACE; T, v = t['aim']['devA'], plan['version']
    pools = [[Choice('R2', v, H, r) for r in scale.rate.values for H in scale.H.values]]+[[Choice(a, v, plan['settings'][b]['H'], r, factor=w) for w in FACTORS for r in scale.rate.values] for a, b in (('R0', 'R1'), ('CP0', 'CP'))]
    two_steps(lab, pools, T, W); words = [f'step 4: {len(part.rows)} runs of R2, CP0 and R0 in version {v} at the target {T:.4f} on dev-A']
    for a, name in (('R2', 'rate'), ('R2', 'H'), ('R0', 'rate'), ('CP0', 'rate')):
        words += widen(lab, a, v, name, T, W, spent, room, allowed=not (e['H_refused'] and name == 'H')) if v in e['offered'][name] else [f'no next {name} for {a}: coupling groups were not asked for one in version {v}']
    return close(part, words+[f'step 5: {len(spent)} of {room} runs of the reserve used', broken(part), 'Next: freeze (no GPU needed)'], spent=spent, not_added=e['not_added']+[w for w in words if w.startswith('NOT ADDED')])


# ---- steps 6 and 7: the first freeze

TUNING = ('ordinary', 'target', 'tune', 'edges', 'more')


def make_plan(part: Part, scale: Scale) -> tuple[dict, dict]:
    """Everything the final runs need, from the stored development runs alone; the same rows always give the same plan. Also these runs."""
    rows = rows_of(part, *TUNING)
    if {r['seed'] for r in rows} != set(DEVELOPMENT) or any(p['devB'] is not None for r in rows for p in r['curve']):
        raise Refused('the tuning rows hold other seeds than 1 to 4, or dev-B numbers')
    runs = {of(r): blind(r) for r in rows}; plan, now = settle(runs, part.needs('target'), scale), part.needs('edges')['plan']
    if (plan['target'], plan['version']) != (now['target'], now['version']):
        raise Refused('target or version differ from those that "more" was run with')
    return {**plan, 'refused': [w for w in part.needs('more')['not_added'] if w.split(': ')[1].split(' ')[0] in ('R1', 'R2', 'LS')]}, runs


def steady(runs: dict, T: float, W: float) -> list:
    """Work and misses of every setting with four development seeds, each with its own averaging time: what the number of final seeds is made from (marks.seeds_needed, section 11)."""
    every = [c for c in dict.fromkeys(c for c, _ in runs) if all((c, s) in runs for s in DEVELOPMENT)]; return [[{'work': u, 'missed': not ok} for u, ok in works(runs, c, T, W)] for c in every]


def compared(runs: dict, T: float, W: float, versions: list) -> dict:
    """Random / coupling on the development seeds, for the report: each at its own best setting, and random at coupling's rate and H on the seeds where both were run."""
    out = {}
    for v in versions:
        c, r = (ranked(runs, pool_of(runs, a, v), DEVELOPMENT, T, W)[0] for a in ('CP', 'R1')); same = c._replace(arm='R1'); both = tuple(s for s in DEVELOPMENT if (same, s) in runs)
        ratio = lambda x, y, seeds: math.exp(place(runs, x, seeds, T, W).log_work-place(runs, y, seeds, T, W).log_work); missed = lambda x: sum(not ok for _, ok in works(runs, x, T, W))
        out[v] = {'random_over_coupling': ratio(r, c, DEVELOPMENT), 'at_couplings_setting': ratio(same, c, both) if both else None, 'seeds_at_couplings_setting': len(both), 'missed_CP': missed(c), 'missed_R1': missed(r)}
    return out


def ratios(plan: dict) -> list:
    return [f'development seeds, no mark: random / coupling in {v} {d["random_over_coupling"]:.3f} (missed: CP {d["missed_CP"]}, R1 {d["missed_R1"]} of {len(DEVELOPMENT)})'+(f', at the rate and H of coupling {d["at_couplings_setting"]:.3f} ({d["seeds_at_couplings_setting"]} seeds)' if d['at_couplings_setting'] else '') for v, d in plan['development'].items()]


def final_runs(plan: dict, scale: Scale) -> list:
    return [(a, s) for s in range(FIRST_FINAL, FIRST_FINAL+plan['seeds']) for a in ARMS if a in plan['settings'] and (a in EXTRA or s < FIRST_FINAL+scale.seeds[0])]


def freeze(part: Part, images: data.Images, scale: Scale) -> dict:
    plan, runs = make_plan(part, scale); todo = final_runs(plan, scale); T, W = plan['target'], plan['budget']
    if plan['refused'] and not getattr(marks, 'REFUSED_BARS_WORKS', False):         # only with a reserve of 40
        raise Refused(f'rivals of coupling groups had to go without a next value they asked for, so WORKS would be too easy. AMENDMENT_2.md: marks.py first needs the rule that bars WORKS then. {" | ".join(plan["refused"])}')
    like = lambda c: c._replace(arm='R1') if c.arm == 'R1b' else c
    seconds = {a: mean(runs[like(choice(z)), k]['took']*W/runs[like(choice(z)), k]['budget'] for k in DEVELOPMENT) for a, z in plan['settings'].items()}; hours = sum(seconds[a] for a, _ in todo)/3600
    return close(part, [f'FREEZE: version {plan["version"]}, target {T["devA"]:.4f} on dev-A and {T["devB"]:.4f} on dev-B{f" ({100*T["lower_by"]:.1f} points below the full one, step 9.6: no race)" if T["lower_by"] else ""}, budget {W:.0f} u, {plan["seeds"]} final seeds from {FIRST_FINAL} on',
                        *(f'{a}: {like(choice(z))}, averages over {AVERAGES[z["average"]]} u' for a, z in plan['settings'].items()), *ratios(plan),
                        *part.needs('more')['not_added'], f'final runs: {len(todo)}, about {hours:.1f} GPU hours by the seconds of the development runs, {len(todo)*4*Shape(width=scale.width).size/1e9:.1f} GB of models', *(f'at the edge of its grid, next value never run: {x}' for x in plan['untried']),
                        f'BEFORE final (SPEC 13, c and d; no program checks this): the sum in GPU_HOURS.md + {hours:.1f} must stay below 40, else stop and ask the owner', f'Next: COMMIT {part.summary.name} (it is the freeze file), then final'], plan=plan, marks_sha256=sha(Path(marks.__file__)), projected_gpu_hours=hours)


def same_marks(old: dict) -> None:
    if sha(Path(marks.__file__)) != old['marks_sha256']:
        raise Refused(f'marks.py was changed after the {old["part"]}; go back to that version')


def frozen(part: Part) -> tuple[dict, str]:
    """The plan, if the freeze file is the one the first final run was made with, and the program of the marks the one that was there at the freeze."""
    old = part.needs('freeze', same_code=True); now = sha(part.folder/f'freeze.{old["attempt"]}.json'); known = {r['freeze'] for r in part.rows.values() if 'freeze' in r}|({part.needs('final', same_code=True)['freeze_sha256']} if part.name != 'final' else set())
    if known-{now}:
        raise Refused('the freeze file was changed after the first final run')
    same_marks(old); return old['plan'], now


# ---- Stage 4

def final(part: Part, images: data.Images, scale: Scale) -> dict:
    """Section 11 (1): every arm on new seeds, full budget. No result is printed."""
    plan, now = frozen(part)
    if json.dumps(make_plan(part, scale)[0]) != json.dumps(plan):
        raise Refused('the freeze file does not follow from the stored development runs')
    print(f'freeze file: sha256 {now}', flush=True); todo = final_runs(plan, scale); lab = Lab(part, images, scale, tuple({s for _, s in todo}), plan['measuring'], stamp={'freeze': now})
    for a, s in todo:
        z = plan['settings'][a]; lab.run(choice(z), s, plan['budget'], average=z['average'])
    return close(part, [f'final runs: {len(todo)} done, {plan["seeds"]} seeds', broken(part), 'Next: more_final'], freeze_sha256=now)


def more_final(part: Part, images: data.Images, scale: Scale) -> dict:
    """Amendment 1, A4: RI only if coupling groups meet the work part of the WORKS rule on dev-B, in the setting and with the averaging time of CP. For the report only: no model is kept, no test score."""
    plan, now = frozen(part); won = bool(marks.work_part(rows_of(part, 'final'), plan)); seeds = tuple(range(FIRST_FINAL, FIRST_FINAL+scale.seeds[0])); lab = Lab(part, images, scale, seeds, plan['measuring'], stamp={'freeze': now})
    for s in seeds if won else ():
        lab.run(choice(plan['settings']['CP'])._replace(arm='RI'), s, plan['budget'])
    race = won and not plan['no_race']; return close(part, [f'work part of the grouping WORKS rule: {"MET" if won else "not met"}', f'RI: {len(seeds)} runs in the setting of CP' if won else 'RI is not needed', 'Next: the race settings (Stage 3 and section 11, step 3), then models' if race else 'Next: models'], won=won, race=race)


RACE = """STOP. Here the race comes, which this program does not have: the clock check on 4 GPUs (Stage 3), the second freeze with the race settings (step 8) and their training on seeds 101 to 120 (section 11, step 3).
The test images are scored once for ALL models, so nothing is scored before the part "race_settings" is there: race_settings.1.json with "models": {"ARM race seed S": {seed, file, sha256, devA}}, empty if no 4 GPUs came free within 14 days."""


def accuracy(file: Path, d: data.Data, a: int, b: int) -> float:
    """Share of the images a to b that a kept model puts right."""
    w = Weights(Shape(width=d.x.shape[1]), torch.from_numpy(np.load(file)).to(d.x)); o = torch.cat([forward(w, x)[1] for x in d.x[a:b].split(5000)]); return float((o.argmax(1) == d.t[a:b].argmax(1)).double().mean())


def models(part: Part, images: data.Images, scale: Scale) -> dict:
    """Section 11 (4), first half: the list of all models with their hashes. Every file must be the one its run wrote and give its dev-A accuracy again."""
    frozen(part); race = records.last_summary(part.folder, 'race_settings') if part.needs('more_final', same_code=True)['race'] else {'models': {}}
    if race is None:
        raise Refused(RACE)
    if wrong := [k for k, m in race['models'].items() if k.split(' ')[1:] != ['race', 'seed', str(m['seed'])]]:
        raise Refused(f'a model of the race settings needs the name "ARM race seed S" with its own seed, so that it cannot take the place of a final model: {", ".join(wrong)}')
    listed = {f'{r["arm"]} seed {r["seed"]}': {'seed': r['seed'], **r['model']} for r in rows_of(part, 'final')}|race['models']; a, b = images.sizes[0], sum(images.sizes[:2])

    def look(seed: int) -> dict:
        d, out = data.features(images, seed, scale.width), {}
        for k, m in listed.items():
            if m['seed'] == seed:
                if sha(part.folder/m['file']) != m['sha256']:
                    raise Refused(f'the model {m["file"]} is not the one its run wrote')
                out[k] = accuracy(part.folder/m['file'], d, a, b)
                if abs(out[k]-m['devA']) > .001:
                    raise Refused(f'the model {m["file"]} gives {out[k]:.4f} on dev-A, its run said {m["devA"]:.4f}')
        return {'devA': out}
    for seed in sorted({m['seed'] for m in listed.values()}):
        part.do(f'seed {seed}', lambda: look(seed))
    return close(part, [f'{len(listed)} models are listed with their hashes; each gives the dev-A accuracy of its run', f'Next: COMMIT {part.summary.name}, then score (opens the test images, once)'], models=listed)


def test_images(images: data.Images) -> data.Images:
    """The 10,000 test images, scaled by mean and spread of the training images. Only score() asks for them. The scaling is checked before a test file is read."""
    raw, device = data.read('train-images-idx3-ubyte.gz'), images.pixels.device; own = data.saved_split(data.read('train-labels-idx1-ubyte.gz'), data.campaign()/'results/x11/split_seed0.npz')[0]
    train = torch.from_numpy(raw.reshape(len(raw), -1)[own]).to(device).float()/255; mean, spread = train.mean(), train.std()
    if float(((train-mean)/spread-images.pixels[:len(train)]).abs().max()) > 1e-4:
        raise RuntimeError('mean and spread are not those the models were trained with. No test file was read, so the lead may remove test_images_opened.txt after the repair')
    pixels, labels = (torch.from_numpy(data.read(f't10k-{k}-ubyte.gz', final_scoring=True).astype(np.int64)).to(device) for k in ('images-idx3', 'labels-idx1'))
    return data.Images((pixels.flatten(1).float()/255-mean)/spread, labels[:, None], (0, 0, len(labels)))


def score(part: Part, images: data.Images, scale: Scale, tests) -> dict:
    """Section 11 (4), second half: the test images once, all models together. tests() opens them. A second time is refused, also if the first one was cut off after the images had been opened."""
    frozen(part); listed = part.needs('models', same_code=True)['models']; changed = [m['file'] for m in listed.values() if sha(part.folder/m['file']) != m['sha256']]; mark = part.folder/'test_images_opened.txt'
    if changed:
        raise Refused(f'models were changed or replaced after they had been listed: {", ".join(changed)}')

    def once() -> dict:
        try:
            with open(mark, 'x') as f:                          # fails if the file is there, also if two jobs ask in the same instant
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S %z")} code {part.code}\n')
        except FileExistsError:
            raise Refused(f'the test images were opened before ({mark.name}: {mark.read_text().strip()}) and no score was stored. Only the lead can decide what now')
        test, out = tests(), {}
        for seed in sorted({m['seed'] for m in listed.values()}):
            d = data.features(test, seed, scale.width); out |= {k: accuracy(part.folder/m['file'], d, 0, len(d.x)) for k, m in listed.items() if m['seed'] == seed}
        return {'test': {k: out[k] for k in listed}}
    got = part.do('all models', once)['test']; arms = {}
    for k, x in got.items():
        arms.setdefault(k.rsplit(' seed ', 1)[0], []).append(x)
    return close(part, [f'{len(got)} models scored once, all together']+[f'{a}: test accuracy {mean(x):.4f}, spread {statistics.stdev(x):.4f}, {len(x)} seeds' for a, x in arms.items()]+['Next: words'], test=got)


def words(folder: Path) -> int:
    """The words and sentences of marks.py from the stored files, with the plan and the marks of the freeze. Writes nothing and may be repeated."""
    part, ended = Part(folder, 'words', code=code()), records.last_summary(folder, 'edges')
    if ended and not ended['passed']:                           # step 9.6 without a lower target: no final runs
        same_marks(ended); said = marks.verdict(marks.from_stage2(ended['plan'], [])[0])
    else:
        said = marks.verdict(*marks.from_stage2(frozen(part)[0], rows_of(part, 'final', 'more_final'), part.needs('score', same_code=True)['test']))
    print('\n'.join(said['lines']), flush=True); return 0


PARTS = {'ordinary': ordinary, 'target': target, 'tune': tune, 'edges': edges, 'more': more, 'freeze': freeze, 'final': final, 'more_final': more_final, 'models': models, 'score': score}


def run(name: str, images: str, folder: Path, minutes: float = math.inf) -> int:
    device = 'cpu' if images == 'tiny' or name in ('freeze', 'words') else 'cuda'; begin = time.perf_counter()
    try:
        if name == 'words':
            return words(folder)
        if device == 'cuda' and not torch.cuda.is_available():
            raise Refused('this part needs a GPU (Slurm, one GPU)')
        machine = torch.cuda.get_device_name() if device == 'cuda' else 'CPU'; part = Part(folder, name, minutes, code(), machine); print(f'{name} | images: {images} | {machine} | code {part.code} | {len(part.rows)} items there already', flush=True)
        given = None if name == 'freeze' else load_images(images, device); last = (lambda: test_images(given) if images == 'real' else data.Images(given.pixels[-given.sizes[2]:], given.labels[-given.sizes[2]:], (0, 0, given.sizes[2])),) if name == 'score' else ()     # made-up images: their dev-B plays the test images
        out = PARTS[name](part, given, TINY if images == 'tiny' else Scale(), *last)
        print(f'{time.perf_counter()-begin:.0f} s now, {out["gpu_hours_of_items"]:.3f} hours for all items of this part, {hours(folder):.3f} for all parts', flush=True); return 0 if out['passed'] else 1
    except Unfinished as stop:
        print(f'NOT FINISHED. {stop} {hours(folder):.3f} GPU hours so far for the items of all parts.', flush=True); return 3
    except Refused as stop:
        print(f'REFUSED. {stop}', flush=True); return 4


def main(argc: int, *argv: str) -> int:
    if argc < 3 or argv[1] not in (*PARTS, 'words') or argv[2] not in ('real', 'random', 'tiny'):
        print(__doc__); return 2
    return run(argv[1], argv[2], data.campaign()/'results/x11'/('stage2' if argv[2] == 'real' else f'stage2_{argv[2]}'), float(argv[3]) if argc > 3 else 52.)


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
