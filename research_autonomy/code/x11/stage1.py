"""Stage 1 of X11 (SPEC section 8): bad implementation or bad idea? One command per part, in this order; each one refuses if an earlier part is missing or failed.
usage: python stage1.py PART IMAGES [minutes]
  quadratic   1a  planted quadratic loss and even coupling; pure arithmetic, no images (IMAGES may be left out)
  shuffled    1a  the real net with shuffled coupling: nothing may be gained, no work ratio is computed
  planted     1a  four nets hidden in one: ordinary training, target, budget, and the code check of both coupling measures
  gain        1a  the same net, 84 runs: how much work the groups found there save against random ones (evidence, not a check)
  measure     1c  is the coupling measured well enough? With the ladder
  mechanism   1b  retained progress, togetherness, clumpiness: PRESENT, ABSENT or not resolved
IMAGES: real (Fashion-MNIST, training files only) | random (made-up, full size) | tiny (made-up, small net, for the self test)
minutes: stop before this time and keep what is done (default 52); the same command goes on. Exit codes: 0 finished, 1 a code check failed or no coupling can be measured (or, with a traceback, a crash: the rows are safe), 3 time is up, 4 refused."""
import math
import statistics
import sys
import time
from pathlib import Path
from typing import NamedTuple

import torch
from scipy.stats import spearmanr, t as student

import coupling
import data
import grouping
import leaders
import planted
import rounds
from engine import GPUS, Setting, Trainer, work_to_target
from net import Shape
from records import Part, Refused, Unfinished

DEVELOPMENT, PLANTED = (1, 2, 3, 4, 5), (201, 202, 203, 204, 205)
JUDGED = DEVELOPMENT[:3]
RATES = (3e-4, 1e-3, 3e-3)
VERSIONS = {'V1': ('exact', 'block', 'one'), 'V2': ('cut', 'block', 'one'), 'V3': ('cut', 'move', 'two')}       # local step, coupling, leader directions per group
AVERAGES = (30, 100, 300)
MORE_DRAWS_DECIDE = True        # Amendment 1, A2: 4 times more draws decide the planted code check, and they alone; the plain size is printed beside it. The method itself keeps the plain size
NOT_SHOWN = 'With these seeds it is not shown that it matters which units belong together; the gain may come from where the silent units sit.'      # Amendment 1, A1 and A4: stands directly after PRESENT, and after a final WORKS
MIDDLE = 1                      # place of the middle H: used where one H has to stand for all (move in Stage 1c, planted code check, shuffled coupling)


class Scale(NamedTuple):
    width: int = 1568
    H: tuple = (8, 32, 128)
    points: tuple = (200, 1000, 2500, 5000)         # save points, in ordinary steps = u
    test: int = 8192                                # images for the loss in 1b
    other: int = 4096                               # images for the exact values in 1c
    least: float = 2500                             # planted net: work of OR's runs, smallest budget
    most: float = 5000
    shuffled: float = 4000                          # budget of the runs with shuffled coupling: the smallest that Stage 2 allows
    sizes: dict = coupling.SIZES


TINY = Scale(32, (2, 4, 8), (30, 60, 90, 120), 1000, 600, 300, 600, 400, {'block': coupling.Size(512, 256, 1024), 'move': coupling.Size(512, 512)})


def load_images(name: str, device: str) -> data.Images:
    if name == 'real':
        return data.fashion(device)
    return data.made_up(noise=5., device=device) if name == 'random' else data.made_up((6000, 300, 300), device=device)


def mean(x) -> float:
    x = list(x); return sum(x)/len(x) if x else math.nan


def limits(x: list) -> tuple[float, float, float]:
    """Mean and its one-sided 95% limits (as in section 11). nan if any value is missing."""
    if not all(map(math.isfinite, x)):
        return math.nan, math.nan, math.nan
    m = mean(x); half = float(student.ppf(.95, len(x)-1))*statistics.stdev(x)/len(x)**.5; return m, m-half, m+half


def not_tested(version: str) -> str:
    return f'Version {version} was not tested, because its coupling could not be measured.'


def say(name: str, good: bool, text: str) -> str:
    return f'{name}: {"PASS" if good else "FAIL"} | {text}'


# ---- 1a, exact checks

def quadratic(part: Part, *_) -> dict:
    """4 hidden clusters of 16 weights. Right groups must need 4 cycles and evenly split clusters 86; our grouping must find the clusters; with even coupling no grouping may differ from another."""
    home = torch.randperm(64, generator=data.rng(201, 'hidden clusters')) % GPUS; H = planted.clustered(home, .6, .1); split = torch.empty_like(home); chance = lambda k: grouping.random_labels(1, 64, GPUS, data.rng(k, 'random split'))[0]
    for k in range(GPUS):
        split[home == k] = torch.arange(16) % GPUS
    find = lambda H, make: make((H*H).fill_diagonal_(0).float(), 1, GPUS, data.rng(201, 'find'))[0][0]

    def must_win():
        (a, na), (b, nb), found, usual = planted.cycles(H, home), planted.cycles(H, split), find(H, grouping.coupled_labels), [planted.cycles(H, chance(k))[1] for k in range(25)]
        return {'right': {'condition': float(a[-1]/a[0]), 'cycles': na}, 'evenly_split': {'condition': float(b[-1]/b[0]), 'cycles': nb}, 'found_right': planted.right(found, home, torch.ones(64, dtype=torch.bool))[0], 'cycles_with_found': planted.cycles(H, found)[1], 'cycles_of_25_random': [min(usual), max(usual)]}

    def must_not_win():
        E = planted.clustered(home, .3, .3); every = [home, split, find(E, grouping.coupled_labels), find(E, grouping.split_labels)]+[chance(k) for k in range(25)]; seen = torch.stack([planted.cycles(E, z)[0] for z in every])
        return {'largest_difference_of_spectra': float((seen-seen[0]).abs().max()), 'groupings': len(every), 'condition': float(seen[0, -1]/seen[0, 0]), 'cycles': sorted({planted.cycles(E, z)[1] for z in every})}

    w, n = part.do('must win', must_win), part.do('must not win', must_not_win)
    good = abs(w['right']['condition']/1.76-1) < .01 and w['right']['cycles'] == 4 and abs(w['evenly_split']['condition']/37-1) < .01 and w['evenly_split']['cycles'] == 86 and w['found_right'] == 1 and w['cycles_with_found'] == 4
    even = n['largest_difference_of_spectra'] < 1e-9 and len(n['cycles']) == 1
    return part.finish([say('1a planted quadratic', good, f'right groups: condition {w["right"]["condition"]:.3f} (1.76), {w["right"]["cycles"]} cycles (4); split evenly: condition {w["evenly_split"]["condition"]:.2f} (37), {w["evenly_split"]["cycles"]} cycles (86); '
                            f'25 random splits: {w["cycles_of_25_random"][0]} to {w["cycles_of_25_random"][1]} cycles; our grouping puts {w["found_right"]:.0%} of the weights right and needs {w["cycles_with_found"]} cycles'),
                        say('1a even coupling', even, f'{n["groupings"]} groupings, largest difference of their spectra {n["largest_difference_of_spectra"]:.1e} (limit 1e-9), cycles {n["cycles"]}')], good and even, True)


def shuffled(part: Part, images: data.Images, scale: Scale) -> dict:
    part.needs('quadratic'); seed = DEVELOPMENT[0]; d = data.features(images, seed, scale.width); shape = Shape(width=scale.width); rows = {}
    for version in ('V2', 'V3'):
        for arm, kind in (('CP', planted.Shuffled), ('R1', planted.Accounts)):
            def act():
                t = kind(Setting(arm, seed, rounds.RATE, scale.shuffled, H=scale.H[MIDDLE], version=version), d, shape, sizes=scale.sizes); t.run()
                return {'rounds': [list(map(list, r)) for r in sorted(t.rounds)], 'start': t.first, 'group_sizes': sorted(t.group_sizes), 'shares': getattr(t, 'shares', [])}
            rows[version, arm] = part.do(f'{arm} {version}', act)
    return part.finish(*shuffled_verdict(rows, scale.width//GPUS), True, shares={f'{v} {a}': r['shares'] for (v, a), r in rows.items() if r['shares']})


def shuffled_verdict(rows: dict, size: int) -> tuple[list, bool]:
    words, every = [], True
    for version in ('V2', 'V3'):
        c, r = rows[version, 'CP'], rows[version, 'R1']; away = [s['spreads_away'] for s in c['shares']]
        same = len(c['rounds']) == 1 and c['rounds'] == r['rounds'] and c['start'] == r['start'] and c['group_sizes'] == r['group_sizes'] == [size]; good = same and bool(away) and all(abs(x) <= 5 for x in away); every = every and good
        words.append(say(f'1a shuffled coupling, {version}', good, f'group sizes, work and bytes of a round {"the same as" if same else "NOT the same as"} with random groups; true coupling inside the groups, in spreads of 200 random splits: {[round(x, 1) for x in away]} (limit 5)'))
    return words, every


# ---- 1a, planted net

def best_accuracy(run: dict, average: int) -> float:
    return max(p['devA'][average] for p in run['curve'] if p['u'] <= run['budget'])


def reach(run: dict, average: int, target: float) -> tuple[float, bool]:
    """Work to the target; a run that misses it counts with its whole budget."""
    u = work_to_target(run['curve'], 'devA', average, target, run['budget']); return (run['budget'], False) if u is None else (u, True)


def record(t: Trainer) -> dict:
    out = t.run(); return {'budget': t.s.budget, 'curve': [{k: p[k] for k in ('u', 'updates', 'devA')} for p in out['curve']], 'u': out['u'], 'updates': out['updates'], 'seconds': out['seconds'], 'u_by_part': out['u_by_part'],
                           'measured': [e for e in out['events'] if 'right' in e], 'regrouped_at': [e['u'] for e in out['events'] if 'updates' in e], 'last_alpha': next((e['alpha'] for e in reversed(out['events']) if 'alpha' in e), None), 'clipped': mean(e['clipped'] for e in out['events'] if 'clipped' in e),
                           'at_floor': mean(e['at_floor'] for e in out['events'] if 'at_floor' in e), 'broken_down': next((e['broken_down'] for e in out['events'] if 'broken_down' in e), None)}


class Nets(dict):
    """The planted nets by seed, made when needed."""

    def __init__(self, images: data.Images, width: int):
        super().__init__(); self.images, self.width = images, width

    def __missing__(self, seed: int) -> planted.Net:
        self[seed] = planted.planted_net(self.images, seed, self.width); return self[seed]


def fast_rate(runs: dict, target: float) -> tuple[float, int]:
    """Rate and averaging time with the least work to the target on the first seed; ties: the higher accuracy."""
    return min(((rate, a) for rate in RATES for a in range(len(AVERAGES))), key=lambda k: (reach(runs[k[0]], k[1], target)[0], -best_accuracy(runs[k[0]], k[1])))


def ordinary_target(first: dict, make, scale: Scale) -> dict:
    """OR: the most accurate rate and averaging time on seed 201; target and budget from seeds 202 to 205. make(rate, seed) gives a run."""
    rate, a = max(((rate, a) for rate in RATES for a in range(len(AVERAGES))), key=lambda k: best_accuracy(first[k[0]], k[1])); runs = [make(rate, s) for s in PLANTED[1:]]
    top = mean(best_accuracy(r, a) for r in runs); work = [reach(r, a, top-.003) for r in runs]; middle = statistics.median(w for w, _ in work)
    return {'rate': rate, 'average': AVERAGES[a], 'best_accuracy': top, 'target': top-.003, 'low_target': top-.01, 'work': [w for w, _ in work], 'missed': sum(not ok for _, ok in work), 'budget': min(scale.most, max(scale.least, 5*middle))}


def planted_part(part: Part, images: data.Images, scale: Scale) -> dict:
    part.needs('shuffled'); nets = Nets(images, scale.width); run = lambda rate, seed: part.do(f'OR rate {rate:g} seed {seed}', lambda: record(Trainer(Setting('OR', seed, rate, scale.least), nets[seed].data, nets[seed].shape, mask=nets[seed].mask)))
    plan = ordinary_target({rate: run(rate, PLANTED[0]) for rate in RATES}, run, scale)

    def check():
        t = planted.PlantedRun(Setting('CP', PLANTED[0], rounds.RATE, plan['budget'], H=scale.H[MIDDLE]), nets[PLANTED[0]], scale.sizes, both=True); t.run(); return {'found': t.found}
    found = part.do(f'check of both measures, budget {plan["budget"]:.6g}', check)['found']; line, good = planted_verdict(found, MORE_DRAWS_DECIDE)
    return part.finish([f'1a planted net: ordinary training at rate {plan["rate"]:g} reaches {plan["best_accuracy"]:.4f}; target {plan["target"]:.4f}, median work {statistics.median(plan["work"]):.0f} u, budget {plan["budget"]:.0f} u', line], good, True, plan=plan, found=found, more_draws_decide=MORE_DRAWS_DECIDE)


def planted_verdict(found: dict, more_draws_decide: bool) -> tuple[str, bool]:
    """Both measures must put at least 95% of the live units right, at 2% and at the end. found: {'block, at 2%, x1': {right, live}, ... x4}. One size alone decides, so nobody gets the better of two tries."""
    plain, more = ({k[:-4]: f for k, f in found.items() if k.endswith(x)} for x in ('x1', 'x4')); right = lambda f: f['right'] >= .95; told = lambda z: ', '.join(f'{k} {f["right"]:.2%} of {f["live"]}' for k, f in z.items())
    strict, large = (bool(f) and all(map(right, f.values())) for f in (plain, more)); good = large if more_draws_decide else strict
    note = '' if strict or not large else '. The plain size missed, 4 times more draws did not: noise of the measure, not a fault of the code'
    return say('1a planted net, coupling measures', good, f'live units in the group of their own net, with 4 times more draws{"" if more_draws_decide else " (for information)"}: {told(more)}; at the plain size{" (for information)" if more_draws_decide else ""}: {told(plain)}; at least 95% wanted{note}'), good


def gain(part: Part, images: data.Images, scale: Scale) -> dict:
    plan = part.needs('planted', same_code=True)['plan']; nets = Nets(images, scale.width); table = {}
    for version in ('V1', 'V2'):
        for H in scale.H:
            for arm in ('CP', 'R1'):
                run = lambda rate, seed: part.do(f'{arm} {version} H {H} rate {rate:g} seed {seed}', lambda: record(planted.PlantedRun(Setting(arm, seed, rate, plan['budget'], H=H, version=version), nets[seed], scale.sizes)))
                rate, a = fast_rate({rate: run(rate, PLANTED[0]) for rate in RATES}, plan['target']); table[version, H, arm] = {'rate': rate, 'average': a, 'runs': [run(rate, s) for s in PLANTED[1:]]}
    words, results = gain_verdict(table, plan, scale.H); return part.finish(words, True, False, plan=plan, results=results)


def without_measuring(run: dict, work: float) -> float:
    """The work to the target without the part that measured the coupling and made groups before it."""
    cost = sum(run['u_by_part'].get(k, 0.) for k in ('coupling', 'grouping')); times = len(run['regrouped_at']); return work-(cost*sum(u < work for u in run['regrouped_at'])/times if cost else 0.)


def compared(c: dict, r: dict, target: float) -> dict:
    a, b = ([reach(x, k['average'], target) for x in k['runs']] for k in (c, r)); free = [without_measuring(x, w) if ok else w for x, (w, ok) in zip(c['runs'], a)]; ratio = lambda up, down: math.exp(mean(math.log(x/y) for x, y in zip(up, down)))
    one, all_free = ratio([w for w, _ in b], [w for w, _ in a]), ratio([w for w, _ in b], free)
    return {'target': target, 'work_CP': [w for w, _ in a], 'work_R1': [w for w, _ in b], 'missed_CP': sum(not ok for _, ok in a), 'missed_R1': sum(not ok for _, ok in b), 'random_over_coupling': one, 'saved': 1-1/one, 'saved_without_measuring': 1-1/all_free}


def floors(version: str, coupling: float, random: float) -> str:
    """How often the floor of the cut step stopped an image. Exact steps have no such floor."""
    return f'; images stopped by the floor of the cut step: CP {coupling:.1%}, R1 {random:.1%}' if VERSIONS[version][0] == 'cut' else ''


def gain_verdict(table: dict, plan: dict, Hs: tuple) -> tuple[list, list]:
    words, results = [], []
    for version in ('V1', 'V2'):
        for H in Hs:
            c, r = table[version, H, 'CP'], table[version, H, 'R1']; at = {'full': compared(c, r, plan['target'])}; missed = max(at['full']['missed_CP'], at['full']['missed_R1'])
            if missed > len(c['runs'])/2:
                at['low'] = compared(c, r, plan['low_target'])
            use = at.get('low', at['full']); right = [m['right'] for x in c['runs'] for m in x['measured']]; results.append({'version': version, 'H': H, 'rates': [c['rate'], r['rate']], 'averages': [AVERAGES[c['average']], AVERAGES[r['average']]], 'saved': use['saved'], 'units_put_right': mean(right), 'clipped': [mean(x['clipped'] for x in k['runs']) for k in (c, r)], 'at_floor': [mean(x['at_floor'] for x in k['runs']) for k in (c, r)], 'broken_down': [sum(x['broken_down'] is not None for x in k['runs']) for k in (c, r)], **at})
            words.append(f'1a planted net, {version} H {H}: the groups found save {use["saved"]:.1%} of the work of random ones ({use["saved_without_measuring"]:.1%} without the cost of measuring), '
                         f'{"at the target 1.0 point below OR's best, " if "low" in at else ""}{"NOBODY reached it, " if use["missed_CP"]+use["missed_R1"] == 2*len(c["runs"]) else ""}missed the first target: CP {at["full"]["missed_CP"]}, R1 {at["full"]["missed_R1"]} of {len(c["runs"])}; live units put right {mean(right):.1%}; leader factors on a limit: CP {results[-1]["clipped"][0]:.0%}, R1 {results[-1]["clipped"][1]:.0%}{floors(version, *results[-1]["at_floor"])}'
                         f'{"; runs that broke down: CP {}, R1 {}".format(*results[-1]["broken_down"]) if any(results[-1]["broken_down"]) else ""}')
    top = max(r['saved'] for r in results); ask = not top >= .1
    words.append(f'ASK THE OWNER BEFORE STAGE 2: even here, where the right groups exist and most units are put right, the groups found need less than 10% less work than random ones at every H (most: {top:.1%}).' if ask else f'Where right groups exist, the groups found can save at least 10% (most: {top:.1%}). This is evidence, not a check.')
    return words, results


# ---- 1c

def halves_agree(own: float, other: float) -> bool:
    """Two limits of the SPEC: the same clumps twice, or measured and flat. nan never agrees."""
    return own < .1 or other >= .8*own


def point_verdict(rows: list) -> dict:
    """The rule of Stage 1c for the means over the seeds at one save point. nan never passes."""
    m = {k: mean(r[k] for r in rows) for k in ('own', 'other', 'q64', 'exact64', 'q64_as_written', 'exact64_as_written')}; blocks = lambda q, e: e >= .8*q or (q < .1 and e < .1)
    halves = halves_agree(m['own'], m['other']); exact = blocks(m['q64'], m['exact64'])
    return {**m, 'halves': halves, 'flat': m['own'] < .1, 'exact': exact, 'exact_as_written': blocks(m['q64_as_written'], m['exact64_as_written']), 'good': halves and exact, 'fewest_units': min(r['units'] for r in rows)}


def ladder(judge, points: tuple, kinds: tuple = ('block', 'move')) -> dict:
    """judge(times, kinds) gives {(kind, point): rows of all seeds}. Plain size; a measure that fails at any point is judged again with 4 times more; then a late failure ends its measurements there, an early one drops it.
    Amendment 1, A5: if that would drop every measure, a measure goes on all the same, 'proven': False, if its groups show up again on images they were not made from, at the smaller size at which they do."""
    out = {kind: {'points': {}} for kind in kinds}
    for times in (1, 4):
        rows = judge(times, kinds) if kinds else {}; again = []
        for kind in kinds:
            seen = {p: point_verdict(rows[kind, p]) for p in points}; bad = next((p for p in points if not seen[p]['good']), None); early = bad in points[:2]
            out[kind] |= {'times': times, 'until': None if early else bad, 'dropped': early}; out[kind]['points'][str(times)] = {str(p): v for p, v in seen.items()}; again += [kind] if bad else []
        kinds = tuple(again)
    nothing_left = all(f['dropped'] for f in out.values())
    for f in out.values():
        size = next((t for t in (1, 4) if all(map(shows_again, f['points'][str(t)].values()))), None) if nothing_left else None; f['proven'] = not f['dropped']
        if size:
            f |= {'times': size, 'dropped': False}
    return out


def shows_again(v: dict) -> bool:
    """Groups made from one half of the images hold an extra share of at least 0.1 on the other half too, or there is nothing to find (the SPEC's own limit 0.1). nan: no."""
    return v['own'] < .1 or (v['own'] >= .1 and v['other'] >= .1)


def measure(part: Part, images: data.Images, scale: Scale) -> dict:
    for name in ('quadratic', 'shuffled', 'planted', 'gain'):
        part.needs(name)
    benches = Benches(images, scale); H = scale.H[MIDDLE]

    def judge(times, kinds):
        rows = {(s, kind, p): part.do(f'{kind} x{times} seed {s} point {p}', lambda: benches[s].judged(p, kind, H, times)) for s in JUDGED for kind in kinds for p in scale.points}
        return {(kind, p): [rows[s, kind, p] for s in JUDGED] for kind in kinds for p in scale.points}
    final = ladder(judge, scale.points); return part.finish(*measure_verdict(final), False, final=final)


def measure_verdict(final: dict) -> tuple[list, bool]:
    words = []
    for kind, f in final.items():
        for times, points in f['points'].items():
            words += [f'1c {kind}, {"plain size" if times == "1" else "4 times more"}, {p} steps: {"measured well enough" if v["good"] else "NOT measured well enough"}{" (and flat)" if v["good"] and v["flat"] else ""} | halves: own {v["own"]:.2f}, other {v["other"]:.2f} | '
                      f'64 units: drawn {v["q64"]:.2f}, exact {v["exact64"]:.2f}{"" if v["exact"] == v["exact_as_written"] else " (the formula exactly as written would say otherwise)"}{"" if v["fewest_units"] == GPUS*rounds.UNITS else f" | only {v["fewest_units"]} live units found"}' for p, v in points.items()]
        names = [v for v, (_, k, _) in VERSIONS.items() if k == kind]
        words += [not_tested(v) for v in names] if f['dropped'] else [
                     f'{" and ".join(names)}: coupling is measured at {"the plain size" if f["times"] == 1 else "4 times the size (about 70 u each time)"}'+(f'; every measurement at or after {f["until"]} u is left out' if f['until'] else '')+('' if f['proven'] else '. It did NOT pass its rule, but its groups show up again on other images')]
    left = any(not f['dropped'] for f in final.values())
    if not left:
        words.append('STOP. Grouping is UNCLEAR: "we could not measure the coupling well enough".')
    elif not any(f['proven'] for f in final.values()):
        words.append('ASK THE OWNER BEFORE STAGE 2, after Stage 1b: no measure of the coupling passed its rule. From here the test can end with WORKS or UNCLEAR, but not with FAILS.')
    return words, left


class Benches(dict):
    """One seed's save points at a time; training to them again is cheaper than keeping them all."""

    def __init__(self, images: data.Images, scale: Scale):
        super().__init__(); self.images, self.scale = images, scale

    def __missing__(self, seed: int) -> rounds.Bench:
        self.clear(); self[seed] = rounds.Bench(data.features(self.images, seed, self.scale.width), seed, self.scale); return self[seed]


# ---- 1b

def mechanism(part: Part, images: data.Images, scale: Scale) -> dict:
    final = {k: {k: f[k] for k in ('times', 'until', 'proven')} for k, f in part.needs('measure', same_code=True)['final'].items() if not f['dropped']}; benches, rows, notes = Benches(images, scale), {}, {}
    for seed in DEVELOPMENT:
        made = {}

        def groups():
            labels, note = benches[seed].groups(final); made.update(labels); return note

        def one(point, H):
            if not made:
                groups()                                                # after an interruption: the same groups again
            b = benches[seed]; given = b.images(point, H); return {'ordinary': b.ordinary(point, H, given[0]), **{way: {arm: b.one_round(point, H, z, way == 'exact', given) for arm, z in made[point][H].items()} for way in ('exact', 'cut')}}
        notes[seed] = part.do(f'coupling seed {seed}', groups)['measurements']
        for point in scale.points:
            for H in scale.H:
                rows[seed, point, H] = part.do(f'seed {seed} point {point} H {H}', lambda: one(point, H))
    words, numbers = mechanism_verdict(rows, notes, final, scale); return part.finish(words, True, False, **numbers)


def retained(rows: dict, seed: int, H: int, points: tuple, way: str, arms: list, form: str) -> float:
    """Loss drops added over the save points, then divided by that of ordinary training; several arms (draws): their mean. nan if ordinary training itself gains nothing."""
    whole = sum(mean(rows[seed, p, H]['ordinary']) for p in points); return sum(mean(rows[seed, p, H][way][a][form] for a in arms) for p in points)/whole if whole > 0 else math.nan


def together(rows: dict, seed: int, H: int, points: tuple, way: str, arms: list) -> float:
    alone = sum(mean(sum(rows[seed, p, H][way][a]['alone']) for a in arms) for p in points); return sum(mean(rows[seed, p, H][way][a]['added'] for a in arms) for p in points)/alone if alone > 0 else math.nan


def word(gap: list, low: float, middle: float, high: float) -> tuple[str, dict]:
    """PRESENT, ABSENT or not resolved from the gaps e(CP) - e(R1) of the seeds and the mean e of AN, R1 and CP."""
    if any(math.isnan(x) for x in (*gap, low, middle, high)):
        return 'not resolved', {'gap': math.nan, 'why': 'a round broke down and gave no number, or ordinary training gained nothing, so nothing can be divided by it'}
    m, below, above = limits(gap); order = low < middle < high
    return ('PRESENT' if m >= .05 and below > 0 and order else 'ABSENT' if above < .05 else 'not resolved'), {'gap': m, 'lower': below, 'upper': above, 'AN<R1<CP': order}


def mechanism_verdict(rows: dict, notes: dict, final: dict, scale: Scale) -> tuple[list, dict]:
    words, out, seeds = [], {}, sorted(notes); random = [f'R1.{k}' for k in range(rounds.RANDOM_DRAWS)]
    for version, (way, kind, form) in VERSIONS.items():
        if kind not in final:
            words.append(not_tested(version)); continue
        arms = {'CP': [f'CP.{kind}'], 'R1': random, 'LY': [rounds.LAYERED], 'AN': [f'AN.{kind}'], 'RI': [f'RI.{kind}.{k}' for k in range(rounds.MATCHED_DRAWS)]}
        e = {a: {H: [retained(rows, s, H, scale.points, way, z, form) for s in seeds] for H in scale.H} for a, z in arms.items()}; o = {a: {H: [together(rows, s, H, scale.points, way, z) for s in seeds] for H in scale.H} for a, z in arms.items()}
        known = [H for H in scale.H if not math.isnan(mean(e['R1'][H]))]; best = max(known or scale.H[:1], key=lambda H: mean(e['R1'][H])); verdict, numbers = word([c-r for c, r in zip(e['CP'][best], e['R1'][best])], *(mean(e[a][best]) for a in ('AN', 'R1', 'CP')))
        apart = lambda a, b: dict(zip(('gap', 'lower', 'upper'), limits([x-y for x, y in zip(e[a][best], e[b][best])]))); idle, partners = apart('RI', 'R1'), apart('CP', 'RI')        # report only: what the place of the idle units gives, and what the partners give beyond it
        clip = {a: mean(leaders.clipped(rows[s, p, best][way][z][f'alpha_{form}']) for s in seeds for p in scale.points for z in arms[a]) for a in arms}; floor = {a: mean(rows[s, p, best][way][z].get('at_floor', math.nan) for s in seeds for p in scale.points for z in arms[a]) for a in ('CP', 'R1', 'RI')}
        shown, proven = partners['lower'] > 0, final[kind]['proven']      # proven: the measure passed its rule in Stage 1c (Amendment 1, A5); without that no ABSENT may stand alone
        out[version] = {'word': verdict, 'H': best, **numbers, 'partners_shown': shown, 'proven': proven, 'at_floor': floor, 'idle_units_alone': idle, 'partners_beyond_idle_units': partners, 'clipped': clip, 'retained': {a: {str(H): v for H, v in z.items()} for a, z in e.items()}, 'togetherness': {a: {str(H): v for H, v in z.items()} for a, z in o.items()}}
        words.append(f'1b {version}: mechanism {verdict}'+(f'. {NOT_SHOWN}' if verdict == 'PRESENT' and not shown else '. We could not measure the coupling well enough.' if verdict == 'ABSENT' and not proven else '')+(f' ({numbers["why"]})' if 'why' in numbers else f' | at H {best} coupling groups keep {numbers["gap"]:+.3f} more of the progress than random ones, limits {numbers["lower"]:+.3f} to {numbers["upper"]:+.3f}; layer groups {mean(e["LY"][best])-mean(e["R1"][best]):+.3f}'
                     f' | no mark: random partners with the idle units placed as in the coupling groups keep {idle["gap"]:+.3f} (limits {idle["lower"]:+.3f} to {idle["upper"]:+.3f}) more than random ones, and this part is not coupling; coupling groups keep {partners["gap"]:+.3f} (limits {partners["lower"]:+.3f} to {partners["upper"]:+.3f}) more than these')
                     +' | retained AN / R1 / CP '+' / '.join(f'{mean(e[a][best]):.3f}' for a in ('AN', 'R1', 'CP'))+' | togetherness '+' / '.join(f'{mean(o[a][best]):.2f}' for a in ('AN', 'R1', 'CP'))+f' | leader factors on a limit: CP {clip["CP"]:.0%}, R1 {clip["R1"]:.0%}{floors(version, floor["CP"], floor["R1"])}')
    clumps = {}
    for kind in final:
        n = [m for s in seeds for m in notes[s] if m['kind'] == kind and not m['left_out'] and (kind == 'block' or m['H'] == scale.H[MIDDLE])]; agree = all(halves_agree(*(mean(m[k] for m in n if m['point'] == p) for k in ('own', 'other'))) for p in {m['point'] for m in n})
        c = clumps[kind] = {'clumpiness': 1+mean(m['other'] for m in n), 'left_at_next_point': 1+mean(m['old_groups'] for m in n if m['old_groups'] is not None), 'beyond_strength': 1+mean(m['other_beyond_strength'] for m in n), 'inside_layers': 1+mean(m['inside_layers'] for m in n), 'idle_per_group': [round(mean(sorted(m['idle_per_group'])[k] for m in n)) for k in range(GPUS)], 'halves_agreed': agree, 'agreement_with_cross_terms': crossing(rows, notes, kind, scale)}
        words.append(f'1b {kind} coupling: clumpiness {c["clumpiness"]:.2f} (random 1), without what groups of unequal strength give (collected idle units) {c["beyond_strength"]:.2f}, idle units per group {c["idle_per_group"]}, old groups at the next save point {c["left_at_next_point"]:.2f}, inside layers {c["inside_layers"]:.2f}, halves {"agreed" if agree else "did NOT agree"}; rank correlation with the cross terms D_g H D_g\' '
                     +', '.join(f'{w} {v:.2f}' for w, v in c['agreement_with_cross_terms'].items()))
    return words, {'versions': out, 'clumps': clumps}


def crossing(rows: dict, notes: dict, kind: str, scale: Scale) -> dict:
    """Do two groups with more coupling between them disturb each other more? Rank correlation over the pairs of groups of CP, AN and all random draws, inside one round's conditions, then the mean."""
    out = {}
    for way in ('exact', 'cut'):
        seen = []
        for (seed, p, H), row in rows.items():
            m = next((m for m in notes[seed] if m['kind'] == kind and m['point'] == p and not m['left_out'] and (kind == 'block' or m['H'] == H)), None)
            if m:
                seen.append(float(spearmanr([x for a in m['between'] for x in m['between'][a]], [x for a in m['between'] for x in row[way][a]['cross']])[0]))
        out[way] = mean(seen)
    return out


PARTS = {'quadratic': quadratic, 'shuffled': shuffled, 'planted': planted_part, 'gain': gain, 'measure': measure, 'mechanism': mechanism}


def run(name: str, images: str, folder: Path, minutes: float = math.inf) -> int:
    device = 'cpu' if images == 'tiny' or name == 'quadratic' else 'cuda'; begin = time.perf_counter()
    try:
        if device == 'cuda' and not torch.cuda.is_available():
            raise Refused('this part needs a GPU (Slurm, one GPU)')
        machine = torch.cuda.get_device_name() if device == 'cuda' else 'CPU'; part = Part(folder, name, minutes, machine=machine); print(f'{name} | images: {images} | {machine} | code {part.code} | try {part.attempt}, {len(part.rows)} items there already', flush=True)
        out = PARTS[name](part, None if name == 'quadratic' else load_images(images, device), TINY if images == 'tiny' else Scale())
        print(f'{time.perf_counter()-begin:.0f} s now, {out["gpu_hours_of_items"]:.3f} hours for all items', flush=True); return 0 if out['passed'] else 1
    except Unfinished as stop:
        print(f'NOT FINISHED. {stop}', flush=True); return 3
    except Refused as stop:
        print(f'REFUSED. {stop}', flush=True); return 4


def main(argc: int, *argv: str) -> int:
    if argc < 2 or argv[1] not in PARTS or (argc < 3 and argv[1] != 'quadratic') or (argc > 2 and argv[2] not in ('real', 'random', 'tiny')):
        print(__doc__); return 2
    images = argv[2] if argc > 2 else 'real'; return run(argv[1], images, data.campaign()/'results/x11'/('stage1' if images == 'real' else f'stage1_{images}'), float(argv[3]) if argc > 3 else 52.)


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
