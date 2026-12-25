"""Second calculation of Stage 2 and the marks of X11, written from SPEC.md, AMENDMENT_1.md and AMENDMENT_2.md alone.
Its first author did not read stage2.py below its docstring (the row format), marks.py, their tests, the build notes and the code reviews.
Repaired later by the one who compared both programs (COMPARE.md lists what was changed and why; he had read both).

usage: python -B rebuild.py FOLDER [checks] [open] [readings]
  FOLDER     holds ordinary.1.jsonl, target.1.jsonl, tune.1.jsonl, edges.1.jsonl, more.1.jsonl, final.1.jsonl, more_final.1.jsonl, score.1.json (whatever exists).
             Compared, if there: target.1.json, edges.1.json, freeze.1.json, more_final.1.json, and words.txt = the printed output of "stage2.py words", saved by hand
  checks     print only which stored numbers and choices agree: no setting, no version, nothing on step 9.6
  open       also print work, accuracy and development ratios. Without it none of these is printed, so that a reader stays blind
  readings   repeat everything with the other reading of each open rule and say which decisions change
Exit code 0: everything that has a stored counterpart agrees; 1: something differs; 2: wrong call or damaged rows.
"""
import json
import math
import os
import re
from collections import defaultdict, namedtuple

import numpy as np

EPS = 1e-9            # accuracies are multiples of 1/5000; this only removes the noise of binary fractions
TAUS = (30, 100, 300)
DEV = (1, 2, 3, 4)
GROUP_RATES, GROUP_H = (3e-4, 1e-3, 3e-3), (8, 32, 128)
OR_RATES, OR_BATCH = tuple(1.25e-4 * 2 ** i for i in range(7)), (128, 512, 2048, 8192)
NEXT_RATE = {3e-4: 1e-4, 3e-3: 1e-2}
NEXT_H = {8: 2, 128: 512}
NEXT_OR_RATE = {OR_RATES[0]: OR_RATES[0] / 2, OR_RATES[-1]: OR_RATES[-1] * 2}
NEXT_OR_BATCH = {128: 32, 8192: 32768}
RESERVE = 84
SHARES = (0.02, 0.10, 0.25, 0.50)                 # of W: when the coupling is measured (5.2)
FULL_N_ARMS = ('CP', 'R1', 'R1b', 'R2', 'OR')     # these get the seeds above 20 (section 11)

Setting = namedtuple('Setting', 'arm version H rate batch outer factor')
Best = namedtuple('Best', 'setting average log_work accuracy works missed')

# The reading taken where the rules leave two; the second value is the other one (option "readings").
READINGS = {
    'crossing': ('first of the two scorings', 'second of the two scorings'),
    'after_W': ('a crossing after W is a miss', 'it counts with its own work'),
    'miss_OR': ('W', 'its own 3,900 u'),
    'target_average': ('the averaging time with the highest accuracy', 'the averaging time with the least work'),
    'edges_order': ('one after the other: first the next rate, then the next H or batch size of the setting that is best by then', 'all from the setting that was best before any next value was run'),
    'OR_edge_target': ('next values of ordinary training ranked at the target its four-seed runs give so far', 'at the provisional target of seed 1'),
    'LY_edges': ('chosen version, after the next values of the other arms', "LY's own best version"),
    'third_version': ('R2, CP0, R0 get next values in a version in which CP was asked for its own', 'only in the best version of CP or R1 at the full target after the edges'),
    'case96': ("CP's best setting of each version", 'any setting of CP with four seeds'),
    'lower_R1': ('R1 in the chosen version', 'R1 in its own best version'),
    'lower_which': ('their best settings at that target', 'any of their settings with four seeds in any version, any averaging time'),
    'tie_accuracy': ('best dev-A accuracy of the run', 'dev-A accuracy at the last scoring'),
    'after_W_accuracy': ('scorings after W do not count for the best accuracy', 'they count'),
    'least_work': ('W_OR: setting with the lowest mean log work', 'setting with the lowest median work'),
    'more_target': ('R2, CP0, R0: picks and next values at the full target', 'at the target in force'),
    'more_H': ('H of CP0 and R0 from the ranking at the target in force', 'at the full target'),
    'spread': ('settings of all arms', 'settings of the random and coupling arms only'),
    'halves96': ('mean over the four seeds', 'every single run'),
    'due': ('a measurement counts as due before the target if it began before it', 'if its share of W came before it, whenever it was made'),
    'halves12': ('mean over the runs that had not reached the target yet', 'mean over all runs with this measurement'),
    'breakdown': ('a run that broke down has no numbers for its later measurements, the other runs decide', 'its later measurements were due and not made, so the halves did not agree'),
}
DEFAULT = {k: 0 for k in READINGS}


class Damaged(Exception):
    pass


# ---------- reading ----------
def near(x):
    return None if x is None else float(f'{x:.6g}')


def setting_of(r):
    return Setting(r['arm'], r['version'], r['H'], near(r['rate']), r['batch'], bool(r['outer']), near(r['factor']))


def name(s):
    bits = [s.arm, s.version, f'H {s.H}' if s.H else None, f'batch {s.batch}' if s.arm in ('OR', 'LS') else None,
            'outer momentum' if s.outer else None, f'w {s.factor:g}' if s.factor is not None else None, f'rate {s.rate:g}']
    return ' '.join(b for b in bits if b)


def load(folder):
    parts = {}
    for p in ('ordinary', 'target', 'tune', 'edges', 'more', 'final', 'more_final'):
        path = os.path.join(folder, p + '.1.jsonl')
        if not os.path.exists(path):
            continue
        rows, seen = [], set()
        with open(path) as f:
            lines = [x for x in f if x.strip()]
            for i, line in enumerate(lines):
                try:
                    r = json.loads(line)
                except ValueError:
                    if i + 1 < len(lines):
                        raise Damaged(f'{p}: line {i + 1} cannot be read')
                    print(f'part "{p}": the last line is not complete and is left out')
                    continue
                if r:
                    k = (setting_of(r), r['seed'])
                    if k in seen:
                        raise Damaged(f'{p}: two rows for {name(k[0])} seed {k[1]}')
                    seen.add(k)
                    rows.append(r)
        parts[p] = rows
    notes = {}
    for p in ('target', 'edges', 'freeze', 'more_final', 'score'):
        path = os.path.join(folder, p + '.1.json')
        if os.path.exists(path):
            with open(path) as f:
                notes[p] = json.load(f)
    path = os.path.join(folder, 'words.txt')
    if os.path.exists(path):
        with open(path) as f:
            notes['words'] = f.read()
    return parts, notes


# ---------- section 3: work to target ----------
def work(curve, split, a, target, W, opt=DEFAULT, end=None):
    """(work, missed): first scoring at or above the target whose next scoring is too; straight line from the scoring before it.
    end: budget of the run, if it is shorter than W (ordinary training, 3,900 u): what lies after it is a miss (Amendment 2, B4)."""
    u = [p['u'] for p in curve]
    y = [p[split][a] for p in curve]
    for k in range(len(y) - 1):
        if y[k] >= target - EPS and y[k + 1] >= target - EPS:
            if opt['crossing']:
                w = u[k + 1]
            elif k == 0:
                w = u[0]
            else:
                w = u[k - 1] + max(0.0, target - y[k - 1]) / (y[k] - y[k - 1]) * (u[k] - u[k - 1])
            if w > min(W, end or W) and not opt['after_W']:
                return W, True
            return w, False
    return W, True


def best_accuracy(r, a, opt):
    ys = [p['devA'][a] for p in r['curve'] if p['u'] <= r['budget'] + EPS or opt['after_W_accuracy']]
    return max(ys) if ys else 0.0


def tie_accuracy(r, a, opt):
    return r['curve'][-1]['devA'][a] if opt['tie_accuracy'] else best_accuracy(r, a, opt)


# ---------- section 9: ranking ----------
def by_setting(rows):
    d = defaultdict(dict)
    for r in rows:
        s = setting_of(r)
        if r['seed'] in d[s] and d[s][r['seed']]['curve'] != r['curve']:
            raise Damaged(f'two different runs of {name(s)} seed {r["seed"]}')
        d[s][r['seed']] = r
    return d


def judge(s, runs, seeds, target, W, opt):
    """Best averaging time of one setting: lowest mean log work, ties to the higher dev-A accuracy."""
    out = []
    for a in range(3):
        ws = [work(runs[q]['curve'], 'devA', a, target, W(runs[q]) if callable(W) else W, opt, runs[q]['budget']) for q in seeds]
        acc = float(np.mean([tie_accuracy(runs[q], a, opt) for q in seeds]))
        out.append(Best(s, a, float(np.mean([math.log(w) for w, _ in ws])), acc, [w for w, _ in ws], [m for _, m in ws]))
    return min(out, key=order)


def order(b):
    """What the rules say, then the shorter averaging time. Settings that still tie stay in the order of the rows; the rules say nothing about them."""
    return round(b.log_work, 9), -round(b.accuracy, 9), b.average


def ranking(rows, seeds, target, W, opt, want=lambda s: True):
    d = by_setting(rows)
    return sorted((judge(s, runs, seeds, target, W, opt) for s, runs in d.items() if want(s) and all(q in runs for q in seeds)), key=lambda b: order(b)[:2])


def go_on(ranked, count, kind=None):
    """The settings that get seeds 2, 3, 4: the best `count`, at least one per kind."""
    chosen = []
    if kind:
        for b in ranked:
            if kind(b.setting) not in [kind(c.setting) for c in chosen]:
                chosen.append(b)
    for b in ranked:
        if len(chosen) < count and b not in chosen:
            chosen.append(b)
    return {b.setting for b in chosen}


def next_values(s):
    """Section 9.5: the next value of each of rate, H, batch that lies at the edge of its grid, one change at a time."""
    if s.arm == 'OR':
        out = [s._replace(rate=near(v)) for k, v in NEXT_OR_RATE.items() if near(k) == s.rate]
        return out + [s._replace(batch=NEXT_OR_BATCH[s.batch])] if s.batch in NEXT_OR_BATCH else out
    out = [s._replace(rate=NEXT_RATE[s.rate])] if s.rate in NEXT_RATE else []
    if s.arm not in ('CP0', 'R0') and s.H in NEXT_H:      # CP0 and R0 take their H from the arm with leaders (9.4)
        out.append(s._replace(H=NEXT_H[s.H]))
    return out


def changed(s, b):
    return next(f for f in ('rate', 'H', 'batch') if getattr(s, f) != getattr(b, f))


def keys(rows):
    return {(setting_of(r), r['seed']) for r in rows}


def first_version(best):
    """The version of the best setting; if versions tie, V1 before V2 before V3 (the rules say nothing)"""
    found = [b for b in map(best, ('V1', 'V2', 'V3')) if b]
    return min(found, key=lambda b: order(b)[:2]).setting.version if found else None


class NextValues:
    """Section 9.5, carried out on the rows that exist. A next value runs on seed 1 and goes on to seeds 2, 3, 4 by the rule of its arm, like every other setting.
    asks: what was asked for, by label. due: the runs (setting, seed) that follow from it. rows: all rows, with those runs of `extra` that were due."""

    def __init__(self, rows, extra, target, W, opt):
        self.base, self.rows, self.opt, self.at = list(rows), list(rows), opt, (target, W)
        self.extra, self.asks, self.due = {(setting_of(r), r['seed']): r for r in extra}, defaultdict(list), set()

    def best(self, arm, version=None):
        rows = self.base if self.opt['edges_order'] else self.rows
        found = ranking([r for r in rows if r['arm'] == arm and version in (None, r['version'])], DEV, *self.at, self.opt)
        return found[0] if found else None

    def version(self, arm):
        return first_version(lambda v: self.best(arm, v))

    def ask(self, label, arm, version, field):
        b = self.best(arm, version)
        self.asks[label] += []
        for s in [s for s in next_values(b.setting) if changed(s, b.setting) == field] if b else []:
            self.asks[label].append(s)
            self.take(s, 1)
            mine = [r for r in self.rows if r['arm'] == arm and r['seed'] == 1 and r['version'] == s.version]
            if (s, 1) in self.extra and s in picks(mine, *self.at, self.opt):
                for q in DEV[1:]:
                    self.take(s, q)

    def count(self):
        """Runs from the reserve; a next value that has not run yet counts four"""
        return len(self.due) + 3 * sum((s, 1) not in self.extra for s, q in self.due if q == 1)

    def take(self, s, seed):
        self.due.add((s, seed))
        if (s, seed) in self.extra and (s, seed) not in keys(self.rows):
            self.rows.append(self.extra[s, seed])


def picks(seed1, target, W, opt):
    """The settings of one arm (and version) that go on to seeds 2, 3, 4: two; LS six, one per form; ordinary training six, one per batch size, and the most accurate one."""
    arm = seed1[0]['arm']
    ranked = ranking(seed1, (1,), target, W, opt)
    if arm == 'LS':
        return go_on(ranked, 6, lambda s: (s.batch, s.outer))
    if arm != 'OR':
        return go_on(ranked, 2)
    top = [(round(max(best_accuracy(r, a, opt) for a in range(3)), 9), setting_of(r)) for r in seed1]
    return go_on(ranked, 6, lambda s: s.batch) | {next(s for x, s in top if x == max(y for y, _ in top))}


# ---------- section 11: limits ----------
def t_quantile(p, df):
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def cdf(t, n=4000):
        x = np.linspace(0, t, n + 1)
        y = c * (1 + x * x / df) ** (-(df + 1) / 2)
        return 0.5 + float(t / n / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def limits(y):
    """mean, lower and upper one-sided 95% limit"""
    y = np.asarray(y, float)
    m = float(y.mean())
    if len(y) < 2:                    # one seed says nothing about the spread
        return m, -math.inf, math.inf
    h = t_quantile(0.95, len(y) - 1) * float(y.std(ddof=1)) / math.sqrt(len(y))
    return tuple(round(v, 12) for v in (m, m - h, m + h))      # so that a gap of exactly 0.003 or a ratio of exactly 1 is not moved by the noise of binary fractions


def final_seeds(ranked):
    """n = (1.73 s / 0.06)^2 rounded up, 20 to 40; s = sqrt(2) x pooled spread of ln(work) over settings without a missed run"""
    good = [np.log(b.works) for b in ranked if not any(b.missed)]
    if not good:
        return 40, None, 0
    ss = sum(float(((x - x.mean()) ** 2).sum()) for x in good)
    s = math.sqrt(2) * math.sqrt(ss / sum(len(x) - 1 for x in good))
    return min(40, max(20, math.ceil((1.73 * s / 0.06) ** 2 - 1e-9))), s, len(good)


def halves_agree(own, other):
    return own < 0.1 or other >= 0.8 * own


# ---------- section 12: the rules ----------
def grouping_rules(works, missed, accuracy, rivals, allowed):
    """works[arm] = {seed: work}; accuracy[arm] = {seed: test accuracy} or None. Returns the numbers and the two rules (None = needs the test scores)."""
    table, works_ok, fails = {}, [], []
    cp_ok = sum(missed['CP'].values()) <= allowed
    acc_ok = []
    for r in rivals:
        seeds = sorted(set(works[r]) & set(works['CP']))
        m, lo, hi = (math.exp(v) for v in limits([math.log(works[r][q] / works['CP'][q]) for q in seeds]))
        gap = limits([accuracy[r][q] - accuracy['CP'][q] for q in seeds]) if accuracy else None
        table[r] = dict(ratio=m, lower=lo, upper=hi, seeds=len(seeds), missed=sum(missed[r].values()), gap=gap)
        works_ok.append(m >= 1.10 - EPS and lo > 1.0 + EPS)
        acc_ok.append(gap[2] < 0.003 if gap else None)
        fails.append(hi < 1.10 - EPS and sum(missed[r].values()) <= allowed)
    work_part = cp_ok and all(works_ok)
    full = False if not work_part or False in acc_ok else (None if None in acc_ok else True)
    return table, work_part, full, any(fails)


def grouping_word(works_rule, fails_rule, halves_ok, left_out, proven, impossible=False, finished=True):
    if not finished:
        return 'stopped, not finished', ''
    if impossible:
        return 'UNCLEAR', 'no lower target exists'
    if works_rule is None:
        return 'open', 'the test images are not scored yet'
    if works_rule:
        return 'WORKS', ''
    if fails_rule and halves_ok and not left_out and proven:
        return 'FAILS', ''
    if fails_rule:
        return 'UNCLEAR', 'By work alone this version lost: a 10% advantage over at least one kind of random groups is ruled out.'
    return 'UNCLEAR', ''


def speed_word(grouping, no_race=None, seconds=None, missed=None, accuracy=None, finished=True, broken_rule=None, proven=True):
    """no_race: None, or True/False = halves agreed, nothing left out, version proven in the case of 9.6. seconds[arm] = {seed: seconds}.
    proven: False if the version went on under Amendment 1, A5; then the word is never FAILS."""
    if no_race is not None:
        return ('FAILS', 'did not reach the target within the budget') if no_race else \
            ('UNCLEAR', 'did not reach the target, and the coupling was not measured well enough')
    if grouping == 'open':
        return 'open', 'the grouping word comes first'
    if grouping != 'WORKS':
        return 'not tested', ''
    if not finished:
        return 'stopped, not finished', ''
    if broken_rule:
        return 'UNCLEAR', broken_rule
    if seconds is None:
        return 'open', 'the race has not been run'
    rivals = ('OR', 'DP', 'LS')
    lim, mean_log = {}, {}
    for r in rivals:
        seeds = sorted(set(seconds[r]) & set(seconds['CP']))
        lim[r] = [math.exp(v) for v in limits([math.log(seconds[r][q] / seconds['CP'][q]) for q in seeds])]
        mean_log[r] = np.mean([math.log(seconds[r][q]) for q in seeds])
    fastest = min(rivals, key=lambda r: mean_log[r])
    seeds = sorted(set(accuracy['OR']) & set(accuracy['CP']))
    gap = limits([accuracy['OR'][q] - accuracy['CP'][q] for q in seeds])
    if lim[fastest][0] >= 1.10 - EPS and all(lim[r][1] > 1.0 + EPS for r in rivals) and gap[2] < 0.003 and sum(missed['CP'].values()) <= 2:
        return 'WORKS', ''
    if any(lim[r][2] < 1.10 - EPS and sum(missed[r].values()) <= 2 for r in rivals) or gap[1] > 0.003:
        return ('FAILS', '') if proven else ('UNCLEAR', 'the version went on under Amendment 1, A5')
    return 'UNCLEAR', ''


def one_word(grouping, speed):
    both = [w for w in (grouping, speed) if w != 'not tested']
    for w in ('open', 'stopped, not finished', 'FAILS', 'UNCLEAR'):
        if w in both:
            return w
    return 'WORKS'


# ---------- the steps in order ----------
def target_and_budget(parts, opt, say):
    """Section 9, steps 1, 2 and 5 for ordinary training"""
    first = parts['ordinary']
    own = lambda r: r['budget']
    seed1 = [r for r in first if r['seed'] == 1]
    prov = max(best_accuracy(r, a, opt) for r in seed1 for a in range(3)) - 0.003
    grid = {(b, near(r)) for b in OR_BATCH for r in OR_RATES}
    say('check', 'ordinary: every setting of the grid ran on seed 1', {(s.batch, s.rate) for s, _ in keys(seed1)} == grid and len(seed1) == len(grid))
    pick = picks(seed1, prov, own, opt)
    say('check', 'ordinary: the settings that went on to four seeds are the ones the rule picks', keys(first) - keys(seed1) == {(s, q) for s in pick for q in DEV[1:]})
    so_far = most_accurate(first, opt)[0] - 0.003
    nv = NextValues(first, parts.get('target', []), prov if opt['OR_edge_target'] else so_far, own, opt)
    for field in ('rate', 'batch'):
        nv.ask('OR', 'OR', None, field)
    ask = nv.asks['OR']
    out = dict(provisional=prov, or_asks=ask, or_due=nv.count())
    if 'target' not in parts and ask:
        say('note', 'part "target" is missing; the next values of ordinary training are not in yet, T and W are provisional')
    if 'target' in parts:
        say('check', 'ordinary: the next values that were run are the ones the rule asks for, on the right seeds', nv.due == keys(parts['target']))
    rows = first + parts.get('target', [])
    four = {s: runs for s, runs in by_setting(rows).items() if all(q in runs for q in DEV)}
    acc, s, a = most_accurate(rows, opt)
    if opt['target_average']:
        a = judge(s, four[s], DEV, prov, own, opt).average
        acc = float(np.mean([best_accuracy(four[s][q], a, opt) for q in DEV]))
    TA = acc - 0.003
    TB = float(np.mean([four[s][q]['best_devB'][a] for q in DEV])) - 0.003
    ranked = ranking(rows, DEV, TA, own, opt)
    least = min(ranked, key=lambda b: float(np.median(b.works))) if opt['least_work'] else ranked[0]
    W = min(10000.0, max(4000.0, 5 * float(np.median(least.works))))
    out.update(TA=TA, TB=TB, W=W, most_accurate=(s, a), fastest=least, or_work=least.works, or_rows=rows,
               per_batch={x: next(b for b in ranked if b.setting.batch == x).setting for x in sorted({b.setting.batch for b in ranked})})
    return out


def most_accurate(rows, opt):
    """(mean best dev-A accuracy, setting, averaging time) of the most accurate setting with four seeds; if several tie, the first in the order of the rows"""
    four = {s: runs for s, runs in by_setting(rows).items() if all(q in runs for q in DEV)}
    cand = [(float(np.mean([best_accuracy(runs[q], a, opt) for q in DEV])), s, a) for s, runs in four.items() for a in range(3)]
    return max(cand, key=lambda c: round(c[0], 9))


class Ranker:
    """Best settings from all development rows at one target"""

    def __init__(self, rows, target, W, opt):
        miss = (lambda r: r['budget']) if opt['miss_OR'] else (lambda r: W)
        self.all = ranking(rows, DEV, target, miss, opt)

    def best(self, arm, version=None):
        return next((b for b in self.all if b.setting.arm == arm and version in (None, b.setting.version)), None)

    def tie(self, arm, version=None):
        """Do the two best settings tie, so that the rules do not say which one counts?"""
        x = [order(b)[:2] for b in self.all if b.setting.arm == arm and version in (None, b.setting.version)][:2]
        return len(x) == 2 and x[0] == x[1]

    def version(self, arm='CP'):
        return first_version(lambda v: self.best(arm, v))


def case_96(rows, rk, T, W, opt):
    """Section 9.6: does CP miss T on two or more of the four seeds in every version?"""
    versions = sorted({b.setting.version for b in rk.all if b.setting.arm == 'CP'})
    bad = []
    for v in versions:
        mine = [b for b in rk.all if b.setting.arm == 'CP' and b.setting.version == v]
        if not opt['case96']:
            mine = mine[:1]
        bad.append(all(sum(b.missed) >= 2 for b in mine))
    return bool(versions) and all(bad)


def halves(runs, opt, single=False):
    """(did the halves agree at every measurement due before the target, was one of these left out under Stage 1c). runs: [(row of CP, work to the target, or infinity if the run missed it)].
    The Stage 1c rule looks at the mean over the runs that have the measurement. One long round can pass two points; that is one measurement, stored under the later point.
    If all runs missed the target, all four points were due; if then no run got as far as the last one (all broke down), it was not shown that the halves agree."""
    ok, points, left = True, set(), False
    early = lambda m, end: (SHARES[m['point'] - 1] * runs[0][0]['budget'] if opt['due'] else m['u']) < end
    for point in (1, 2, 3, 4):
        made = [h for r, end in runs for h in r['halves'] if h['point'] == point and early(h, end)]
        out = [x for r, end in runs for x in r['left_out'] if x['point'] == point and early(x, end)]
        if made and opt['halves12']:
            made = [h for r, _ in runs for h in r['halves'] if h['point'] == point]
        left |= bool(out)
        points |= {point} if made or out else set()
        if made:
            own, other = ([h[k] for h in made] for k in ('own', 'other'))
            ok &= all(map(halves_agree, own, other)) if single else halves_agree(np.mean(own), np.mean(other))
        for r, end in runs if opt['breakdown'] else ():
            if r['broken_down'] and SHARES[point - 1] * r['budget'] < end and not any(x['point'] >= point for x in r['halves'] + r['left_out']):
                ok = False
    measured = any(r['halves'] and any(early(h, end) for h in r['halves']) for r, end in runs)
    if all(end == math.inf for _, end in runs) and 4 not in points:
        ok = False
    return bool(ok and measured), left


def halves_in_case_96(rows, rk, proven, opt):
    """Were the halves in agreement at every measurement due in the runs of CP's best settings, and none left out?"""
    d, ok = by_setting(rows), True
    for v in sorted({b.setting.version for b in rk.all if b.setting.arm == 'CP'}):
        agree, left = halves([(d[rk.best('CP', v).setting][q], math.inf) for q in DEV], opt, opt['halves96'])
        ok &= proven.get(v, True) and agree and not left
    return bool(ok)


def develop(parts, notes, opt, say):
    """Steps 1 to 7: a dict with everything that can be said from the parts that exist"""
    res = target_and_budget(parts, opt, say)
    TA, W, or_rows = res['TA'], res['W'], res['or_rows']
    res.update(lower=0.0, no_race=None, impossible=False, asks={}, settings={}, untried=[])
    proven = {v: m['proven'] for v, m in notes.get('target', {}).get('measuring', {}).items()}
    res['proven'] = proven
    if 'tune' not in parts:
        say('note', 'part "tune" is missing: no settings of the group arms yet')
        return res
    if not proven:
        say('note', 'target.1.json is missing: every version is taken as having passed Stage 1c')
    tune = parts['tune']
    wrong = [r for r in tune if abs(r['budget'] - W) > 1e-6 * W]
    say('check', 'tune: all runs had the budget W of this calculation', not wrong)
    # step 3: 9 settings of every arm and version (LS: form) on seed 1, and what went on to four seeds
    seed1, due = [r for r in tune if r['seed'] == 1], set()
    pools = [[r for r in seed1 if (r['arm'], r['version']) == (arm, v)] for arm in ('CP', 'R1', 'LY') for v in ('V1', 'V2', 'V3')]
    pools = [p for p in pools if p] + [[r for r in seed1 if r['arm'] == 'LS']]
    say('check', 'tune: every setting of the grid ran on seed 1', all({(near(r['rate']), r['H']) for r in p} == {(x, H) for x in GROUP_RATES for H in GROUP_H} and len(p) == (27 if p[0]['arm'] == 'LS' else 9) for p in pools if p))
    for p in pools:
        due |= {(s, q) for s in (picks(p, TA, W, opt) if p else ()) for q in DEV[1:]}
    say('check', 'tune: the settings that went on to four seeds are the ones the rule picks', keys(tune) - keys(seed1) == due)
    # step 5 (before step 4, Amendment 2, B4): the rates of R1, LS and CP, then their H, then LY
    nv = NextValues(or_rows + tune, parts.get('edges', []), TA, W, opt)
    if nv.version('CP') is None or nv.version('R1') is None or nv.best('LS') is None:
        say('note', 'part "tune" is not complete: CP, R1 or LS has no setting with four seeds yet')
        return res
    offered = {}
    for field in ('rate', 'H'):
        v0, r0 = nv.version('CP'), nv.version('R1')
        offered[field] = {v0, r0}
        who = [('R1', 'R1', v0), ('LS', 'LS', None), ('CP', 'CP', v0)] + ([('R1b', 'R1', r0), ("CP in R1b's version", 'CP', r0)] if r0 != v0 else [])
        for label, arm, v in who:
            nv.ask(label, arm, v, field)
    for field in ('rate', 'H'):
        nv.ask('LY', 'LY', nv.version('LY') if opt['LY_edges'] else nv.version('CP'), field)
    res['asks'].update(nv.asks)
    res['edges_due'] = nv.count()
    dev = or_rows + tune
    res['before_edges'] = 'edges' not in parts
    if 'edges' in parts:
        dev = dev + parts['edges']
        say('check', 'edges: the next values that were run are the ones the rule asks for, on the right seeds', nv.due == keys(parts['edges']))
    elif any(res['asks'].values()):
        say('note', 'part "edges" is missing: version, step 9.6 and settings below are provisional, the next values can change them')
    # step 6
    rk = Ranker(dev, TA, W, opt)
    full_versions = (rk.version('CP'), rk.version('R1'))
    if case_96(dev, rk, TA, W, opt):
        res['no_race'] = halves_in_case_96(dev, rk, proven, opt)
        for lower in (0.005, 0.010):
            low = Ranker(dev, TA - lower, W, opt)
            v = low.version('CP')
            reach = lambda b: b is not None and not any(b.missed) and max(b.works) <= 0.7 * W
            pair = [reach(low.best('CP', v)), reach(low.best('R1', None if opt['lower_R1'] else v))]
            if opt['lower_which']:
                d = by_setting(dev)
                pair = [any(all((lambda w, m: not m and w <= 0.7 * W)(*work(runs[q]['curve'], 'devA', a, TA - lower, W, opt)) for q in DEV)
                            for s, runs in d.items() if s.arm == arm and all(q in runs for q in DEV) for a in range(3)) for arm in ('CP', 'R1')]
            if all(pair):
                res['lower'], rk = lower, low
                break
        else:
            res['impossible'] = True
    res['TA_in_force'], res['TB_in_force'] = TA - res['lower'], res['TB'] - res['lower']
    version = rk.version('CP')
    res.update(version=version, r1_version=rk.version('R1'))
    res['development'], res['dev_missed'] = development(rk)
    if res['impossible']:
        open_asks = res['before_edges'] and any(res['asks'].values())
        say('note', 'no lower target exists with the rows so far' + ('; the next values are still to come and can change this' if open_asks else ': the test ends here'))
    # step 4
    if res['impossible']:
        pass                            # nothing more runs; the settings below are the best ones at the full target and only serve the comparison
    elif 'more' in parts:
        more = parts['more']
        H_from, T_more = (Ranker(dev, TA, W, opt) if opt['more_H'] else rk), (res['TA_in_force'] if opt['more_target'] else TA)
        say('check', 'more: all runs are in the chosen version', {r['version'] for r in more} == {version})
        say('check', 'more: H of CP0 and R0 is the H of CP and R1', all(r['H'] == H_from.best({'CP0': 'CP', 'R0': 'R1'}[r['arm']], version).setting.H for r in more if r['arm'] != 'R2'))
        grid = lambda s: s.rate in GROUP_RATES and (s.arm != 'R2' or s.H in GROUP_H)
        first = [r for r in more if grid(setting_of(r))]
        nm = NextValues(first, [r for r in more if not grid(setting_of(r))], T_more, W, opt)
        due = set(nm.due)
        for arm in ('R2', 'CP0', 'R0'):                          # B4: chosen at the full target
            p = [r for r in first if r['arm'] == arm and r['seed'] == 1]
            say('check', f'more: {arm} has 9 settings on seed 1', len(p) == 9)
            due |= {(s, 1) for s, _ in keys(p)} | {(s, q) for s in (picks(p, T_more, W, opt) if p else ()) for q in DEV[1:]}
            for field in ('rate', 'H') if arm == 'R2' else ('rate',):
                if version in (full_versions if opt['third_version'] else offered[field]):       # B1: nobody in a third version
                    nm.ask(arm, arm, version, field)
        res['asks'].update(nm.asks)
        res['more_due'] = nm.count()
        say('check', 'more: the runs are the picks of the rule and the next values it asks for, on the right seeds', keys(more) == due | nm.due)
        dev = dev + more
        rk = Ranker(dev, res['TA_in_force'], W, opt)
    else:
        say('note', 'part "more" is missing: no settings of R2, CP0, R0 yet; the number of final seeds is provisional')
    # step 7
    for arm in ('CP', 'R1', 'R2', 'LY', 'CP0', 'R0'):
        res['settings'][arm] = rk.best(arm, version)
    if rk.version('R1') != version:
        res['settings']['R1b'] = rk.best('R1', rk.version('R1'))
    res['settings']['OR'], res['settings']['LS'] = rk.best('OR'), rk.best('LS')
    res['settings'] = {k: b for k, b in res['settings'].items() if b}
    # a next value counts as run if the arm had it in this version at all, with whatever the other values were ("once")
    ran = {(s.arm, s.version, f, getattr(s, f)) for s in by_setting(dev) for f in ('rate', 'H', 'batch')}
    res['untried'] = [f'{arm}: {name(s)}' for arm, b in res['settings'].items() for s in next_values(b.setting)
                      if (s.arm, s.version, changed(s, b.setting), getattr(s, changed(s, b.setting))) not in ran]
    counted = [b for b in rk.all if not opt['spread'] or b.setting.arm in ('CP', 'R1', 'R2')]
    res['n'], res['s'], res['n_settings'] = final_seeds(counted)
    res['ties'] = [arm for arm, b in res['settings'].items() if rk.tie('R1' if arm == 'R1b' else arm, b.setting.version if arm != 'R1b' else None)]
    return res


def development(rk):
    """Random / coupling at their own best settings of every version, and how many of the four seeds missed; for the report"""
    both = {v: (rk.best('CP', v), rk.best('R1', v)) for v in ('V1', 'V2', 'V3') if rk.best('CP', v) and rk.best('R1', v)}
    return {v: math.exp(r.log_work - c.log_work) for v, (c, r) in both.items()}, {v: (sum(c.missed), sum(r.missed)) for v, (c, r) in both.items()}


def reserve_count(res):
    """Runs taken from the reserve: ordinary training, edges, more. A next value that has not run yet counts four."""
    return res['or_due'], res.get('edges_due', 0), res.get('more_due', 0)


def finish(parts, notes, res, opt, say):
    """Sections 11 and 12 from the final rows"""
    W, n, TB = res['W'], res['n'], res['TB_in_force']
    rows = parts['final'] + parts.get('more_final', [])
    works, missed, runs = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    same, avg_same = True, True
    for r in rows:
        arm = r['arm']
        b = res['settings'].get('CP' if arm == 'RI' else arm)
        if b is None:
            same = False
            continue
        s = setting_of(r)
        same &= s._replace(arm=b.setting.arm) == b.setting
        avg_same &= r.get('average', b.average) in (None, b.average)
        works[arm][r['seed']], missed[arm][r['seed']] = work(r['curve'], 'devB', b.average, TB, W, opt)
        runs[arm][r['seed']] = r
    say('check', 'final: all runs have the frozen settings of this calculation', same)
    say('check', 'final: all runs have the frozen averaging time of this calculation', avg_same)
    due = {arm: range(101, 101 + (n if arm in FULL_N_ARMS else 20)) for arm in res['settings']}
    lacking = {arm: [q for q in seeds if q not in works[arm]] for arm, seeds in due.items()}
    lacking = {arm: v for arm, v in lacking.items() if v}
    out = dict(works=works, missed=missed, lacking=lacking)
    if lacking:
        say('note', 'final rows are missing, no answer yet: ' + ', '.join(f'{a} {len(v)}' for a, v in lacking.items()))
        return out
    rivals = [a for a in ('R1', 'R2', 'R1b') if a in res['settings']]
    test = notes.get('score', {}).get('test')
    accuracy = None
    if test:
        accuracy = {arm: {q: test[f'{arm} seed {q}'] for q in works[arm]} for arm in ['CP', 'OR'] + rivals}
    table, work_part, works_rule, fails_rule = grouping_rules(works, missed, accuracy, rivals, n // 10)
    ok, left = halves([(r, math.inf if missed['CP'][q] else works['CP'][q]) for q, r in runs['CP'].items()], opt)
    proven = res['proven'].get(res['version'], True)
    g, why = grouping_word(works_rule, fails_rule, ok, left, proven)
    sp, why_s = speed_word(g, res['no_race'], proven=proven)

    def report(a, b, f=lambda arm, q: works[arm][q]):
        q = sorted(set(works[a]) & set(works[b]))
        pairs = [(f(a, x), f(b, x)) for x in q]
        return [math.exp(v) for v in limits([math.log(x / y) for x, y in pairs])] if q and min(min(p) for p in pairs) > 0 else None

    def unmeasured(arm, q):
        r, w = runs[arm][q], works[arm][q]
        cost = r['u_by_part'].get('coupling', 0) + r['u_by_part'].get('grouping', 0)
        k = len(r['halves'])
        return w if missed[arm][q] or not k else w - cost / k * sum(h['u'] < w for h in r['halves'])      # a miss counts W
    other = {f'{a} / CP': report(a, 'CP') for a in ('LY', 'OR', 'LS', 'RI', 'CP0') if works.get(a)}
    if works.get('R0'):
        other['R0 / R1'] = report('R0', 'R1')
    for a in rivals:
        other[f'{a} / CP without the cost of measuring and grouping'] = report(a, 'CP', unmeasured)
        if res['lower']:
            other[f'{a} / CP without the start phase'] = report(a, 'CP', lambda arm, q: works[arm][q] - min(runs[arm][q]['regrouped_at'], default=math.inf))      # not defined if a run broke down in the start phase
    out['partners'] = bool(other.get('RI / CP') and other['RI / CP'][1] > 1 + EPS)
    out.update(table=table, work_part=work_part, halves=ok, left_out=left, grouping=(g, why), speed=(sp, why_s), word=one_word(g, sp), other=other)
    return out


def no_final(res):
    """The words if the test ends in step 9.6, because there is no lower target"""
    g, sp = grouping_word(False, False, False, False, True, impossible=True), speed_word('UNCLEAR', res['no_race'])
    return dict(grouping=g, speed=sp, word=one_word(g[0], sp[0]))


# ---------- comparison with what is stored, and printing ----------
def close(a, b):
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))


def compare_plan(res, plan, where, say):
    """The plan that stage2.py stored in edges.1.json or freeze.1.json, item by item"""
    ck = lambda text, ok: say('check', f'stored {where}: {text}', bool(ok))
    ck('budget W', close(res['W'], plan['budget']))
    ck('step 9.6 applies or not', (res['no_race'] is None) == (plan['no_race'] is None))
    none = bool(plan['no_race']) and not plan['target']['lower_by']
    ck('whether a target is left to go on with', res['impossible'] == none)
    ck('target in force', none and res['impossible'] or close(res['TA_in_force'], plan['target']['devA']) and close(res['TB_in_force'], plan['target']['devB']) and close(res['lower'], plan['target']['lower_by']))
    z = plan['no_race']
    ck('step 9.6: what the halves say about the speed word, if the step applies', res['no_race'] == (z and (z['halves_agreed'] and not z['left_out'] and z['proven'])))
    ck('chosen version', res['version'] == plan['version'])
    if 'development' in plan:
        ck('ratios and misses of the development seeds', set(res['development']) == set(plan['development']) and all(close(res['development'][v], d['random_over_coupling']) and res['dev_missed'][v] == (d['missed_CP'], d['missed_R1']) for v, d in plan['development'].items()))
    ck('number of final seeds', res.get('n') == plan['seeds'])
    ck('the same arms', set(res['settings']) == set(plan['settings']))
    for arm, p in plan['settings'].items():
        b = res['settings'].get(arm)
        mine = b and (b.setting.version, b.setting.H, b.setting.rate, b.setting.batch, b.setting.outer, b.setting.factor, b.average)
        ck(f'setting of {arm}' + (' (the two best ones tie, the rules do not say which one counts)' if arm in res.get('ties', ()) else ''), mine == (p['version'], p['H'], near(p['rate']), p['batch'], bool(p['outer']), near(p['factor']), p['average']))
    if 'untried' in plan:
        ck('best settings at an edge whose next value was never run', len(res['untried']) == len(plan['untried']))


def compare_words(res, fin, text, say):
    """The printed output of "stage2.py words" """
    ck = lambda what, ok: say('check', f'words.txt: {what}', bool(ok))
    end = no_final(res) if res['impossible'] else fin
    line = re.search(r'THE ONE WORD: (.*?) \| grouping: (.*?)(?: \(at a lower target.*?\))? \| speed: (.*)', text)
    if not line or not end or 'word' not in end:
        say('note', 'words.txt: ' + ('no line "THE ONE WORD" in it' if not line else 'this calculation has no words yet'))
        return
    say_it = {'not yet': 'open', 'no word yet': 'open'}
    one, grouping, speed = (say_it.get(x.strip(), x.strip()) for x in line.groups())
    ck('the one word', one == end['word'])
    ck('grouping', grouping == end['grouping'][0])
    ck('speed', speed == end['speed'][0])
    if res['no_race'] is not None:
        ck('the reason beside the speed word', f'"{end["speed"][1]}"' in text)
    if res['impossible']:
        return
    ck('the sentence "By work alone this version lost"', ('By work alone this version lost' in text) == end['grouping'][1].startswith('By work alone'))
    ck('the sentence on random partners', ('Random partners needed' in text) == (end['work_part'] and end['partners']))
    number = r'(-?[\d.]+|nan|inf|-inf)'
    for arm, t in end['table'].items():
        m = re.search(rf'^{arm} / CP, work: {number}, limits {number} to {number}, (\d+) seeds \| test accuracy {arm} - CP: \+?{number} points \(\+?{number} to \+?{number}\) \| missed the target: CP (\d+), {arm} (\d+)', text, re.M)
        ck(f'{arm} / CP: ratio and limits', m and all(abs(float(m[i]) - t[k]) < 6e-4 for i, k in ((1, 'ratio'), (2, 'lower'), (3, 'upper'))))
        ck(f'{arm} / CP: seeds and misses', m and (int(m[4]), int(m[8]), int(m[9])) == (t['seeds'], sum(end['missed']['CP'].values()), t['missed']))
        ck(f'{arm} - CP: test accuracy', m and t['gap'] and all(abs(float(m[i]) - 100 * v) < 6e-3 for i, v in zip((5, 6, 7), t['gap'])))
    for k, v in end['other'].items():
        if v and 'without' not in k:
            m = re.search(rf'{re.escape(k)}[^\n]*?: {number}, limits {number} to {number}', text)
            ck(f'{k} (no mark)', m and all(abs(float(m[i + 1]) - x) < 6e-4 for i, x in enumerate(v)))


def compare(parts, res, fin, notes, opt, say):
    t = notes.get('target')
    if t:
        say('check', 'stored target.1.json: T on dev-A', close(res['TA'], t['aim']['devA']))
        say('check', 'stored target.1.json: T on dev-B', close(res['TB'], t['aim']['devB']))
        say('check', 'stored target.1.json: budget W', close(res['W'], t['budget']))
        say('check', 'stored target.1.json: work of the fastest ordinary setting on each seed', all(close(a, b) for a, b in zip(res['or_work'], t['ordinary_work'])))
        say('check', 'stored target.1.json: most accurate setting and its averaging time', (*res['most_accurate'][0], res['most_accurate'][1]) == tuple(t['most_accurate']))
        say('check', 'stored target.1.json: fastest setting of each batch size', {str(k): tuple(v) for k, v in res['per_batch'].items()} == {k: tuple(v) for k, v in t['fastest_per_batch'].items()})
    if 'version' not in res:
        return
    if notes.get('edges', {}).get('plan') and 'edges' in parts:         # it was made before R2, CP0 and R0 ran
        compare_plan(develop({k: v for k, v in parts.items() if k in ('ordinary', 'target', 'tune', 'edges')}, notes, opt, lambda *_: None) if 'more' in parts else res, notes['edges']['plan'], 'edges.1.json', say)
    if notes.get('freeze', {}).get('plan'):
        compare_plan(res, notes['freeze']['plan'], 'freeze.1.json', say)
    if fin and 'work_part' in fin and 'won' in notes.get('more_final', {}):
        say('check', 'stored more_final.1.json: does CP meet the work part of WORKS', fin['work_part'] == notes['more_final']['won'])
    if notes.get('words'):
        compare_words(res, fin, notes['words'], say)


def decisions(res, fin):
    """Everything that is decided, for the comparison of readings"""
    d = {'T on dev-A': round(res['TA'], 9), 'T on dev-B': round(res['TB'], 9), 'W': round(res['W'], 3),
         'words at the end of step 9.6': str(no_final(res)) if res['impossible'] else None,
         'next values asked for': str(sorted((k, sorted(map(str, v))) for k, v in [*res['asks'].items(), ('OR', res['or_asks'])] if v)),
         'chosen version': res.get('version'), 'step 9.6': (res['no_race'] is not None, res['lower'], res['impossible']),
         'number of final seeds': res.get('n')}
    for arm, b in res['settings'].items():
        d['setting of ' + arm] = (b.setting, b.average)
    if fin and 'word' in fin:
        d['grouping word'], d['speed word'] = fin['grouping'], fin['speed']
    return d


def everything(parts, notes, opt, say):
    res = develop(parts, notes, opt, say)
    fin = finish(parts, notes, res, opt, say) if 'final' in parts and res['settings'] and not res['impossible'] else None
    return res, fin


def show(res, fin, is_open):
    pr = print
    pr(f'\n(1) T on dev-A {res["TA"]:.5f}, on dev-B {res["TB"]:.5f}; budget W {res["W"]:.2f} u')
    if 'version' not in res:
        return
    pr('(2) best setting per arm and version' + (' (before the next values)' if res['before_edges'] else ''))
    for line in res['best_lines']:
        pr('    ' + line)
    pr('(3) next values asked for:')
    for label, asks in [('OR', res['or_asks'])] + list(res['asks'].items()):
        pr(f'    {label}: ' + ('; '.join(name(s) for s in asks) or 'none'))
    a, b, c = reserve_count(res)
    pr(f'    runs from the reserve of {RESERVE}: ordinary {a}, edges {b}, R2/CP0/R0 {c}, kept back for the race 12, together {a + b + c + 12}: ' + ('fits' if a + b + c + 12 <= RESERVE else 'DOES NOT FIT'))
    pr('(4) ' + ('BEFORE THE NEXT VALUES, can still change: ' if res['before_edges'] and any(res['asks'].values()) else '') + f'chosen version {res["version"]}, best version of R1 {res["r1_version"]}; step 9.6 ' + ('applies' if res['no_race'] is not None else 'does not apply') +
       ('; no lower target exists' if res['impossible'] else f'; target in force: dev-A {res["TA_in_force"]:.5f}, dev-B {res["TB_in_force"]:.5f}'))
    if not res['impossible']:
        pr('(5) settings')
        for arm, x in res['settings'].items():
            pr(f'    {arm}: {name(x.setting)}, averages over {TAUS[x.average]} u')
        pr(f'    final seeds: {res["n"]} (from {res["n_settings"]} settings without a miss)')
        for u in res['untried']:
            pr(f'    at the edge, next value not run: {u}')
        if is_open:
            pr(f'    s = {res["s"]}; random / coupling on the development seeds: {res["development"]}')
    if fin and 'word' in fin:
        pr('(6) work of the rival / work of CP, one-sided 95% limits')
        for arm, t in fin['table'].items():
            gap = '' if t['gap'] is None else f'; test accuracy rival - CP {100 * t["gap"][0]:+.2f} points, upper limit {100 * t["gap"][2]:+.2f}'
            pr(f'    {arm}: {t["ratio"]:.3f} ({t["lower"]:.3f} to {t["upper"]:.3f}), {t["seeds"]} seeds, missed {t["missed"]}{gap}')
        for k, v in fin['other'].items():
            pr(f'    no mark, {k}: ' + ('not defined' if v is None else f'{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})'))
        pr(f'    CP missed {sum(fin["missed"]["CP"].values())}; work part of WORKS met: {fin["work_part"]}; halves agreed: {fin["halves"]}; a measurement left out: {fin["left_out"]}')
        pr(f'    GROUPING: {fin["grouping"][0]} {fin["grouping"][1]}\n    SPEED: {fin["speed"][0]} {fin["speed"][1]}\n    ONE WORD: {fin["word"]}')
    elif res['impossible'] and not (res['before_edges'] and any(res['asks'].values())):
        end = no_final(res)
        pr(f'(6) the test ends here\n    GROUPING: {end["grouping"][0]}, {end["grouping"][1]}\n    SPEED: {end["speed"][0]}, {end["speed"][1]}\n    ONE WORD: {end["word"]}')
    elif not fin:
        pr('(6) no final rows yet')


def best_lines(parts, res, opt, is_open):
    rows = [r for p in ('ordinary', 'target', 'tune', 'edges', 'more') for r in parts.get(p, [])]
    rk = Ranker(rows, res.get('TA_in_force', res['TA']), res['W'], opt)
    out = []
    for arm in ('CP', 'R1', 'R2', 'LY', 'CP0', 'R0', 'OR', 'LS'):
        for v in ('V1', 'V2', 'V3') if arm not in ('OR', 'LS') else (None,):
            b = rk.best(arm, v)
            if b:
                out.append(f'{name(b.setting)}, averages over {TAUS[b.average]} u' + (f' | mean log work {b.log_work:.4f}, missed {sum(b.missed)}, dev-A {b.accuracy:.4f}' if is_open else ''))
    return out


def main(argc: int, *argv: str) -> int:
    if argc < 2 or not os.path.isdir(argv[1]) or set(argv[2:]) - {'checks', 'open', 'readings'}:
        print(__doc__)
        return 2
    is_open = 'open' in argv[2:]
    log = []
    say = lambda kind, text, ok=None: log.append((kind, text, ok))
    try:
        parts, notes = load(argv[1])
        print('parts found: ' + (', '.join(f'{p} {len(r)} rows' for p, r in parts.items()) or 'none'))
        if 'ordinary' not in parts:
            print('part "ordinary" is missing: nothing can be worked out')
            return 0
        res, fin = everything(parts, notes, DEFAULT, say)
        if 'tune' in parts:
            res['best_lines'] = best_lines(parts, res, DEFAULT, is_open)
        compare(parts, res, fin, notes, DEFAULT, say)
        only_checks = 'checks' in argv[2:]
        if not only_checks:
            show(res, fin, is_open)
        print('\nchecks')
        for kind, text, ok in log:
            if kind == 'check' or not only_checks:
                print(f'  {"note" if kind == "note" else ("agrees" if ok else "DIFFERS")}: {text}')
        if 'readings' in argv[2:]:
            print('\nthe other reading of each open rule')
            base = decisions(res, fin)
            for k, (mine, other) in READINGS.items():
                quiet = lambda *a: None
                alt = decisions(*everything(parts, notes, {**DEFAULT, k: 1}, quiet))
                changed = [x for x in sorted(set(base) | set(alt)) if base.get(x) != alt.get(x)]
                print(f'  {k}: "{mine}" or "{other}": ' + ('changes ' + ', '.join(changed) if changed else 'changes nothing'))
    except Damaged as e:
        print('DAMAGED ROWS: ' + str(e))
        return 2
    return 1 if any(kind == 'check' and not ok for kind, _, ok in log) else 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
