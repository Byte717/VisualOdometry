"""X30 blind recount, written from X30 RULES.md (all sections, section 9 overriding)
and X27 RULES.md (for what carries over) only. Readings of ambiguities: NOTES.md.

Reads only the row files (.jsonl) of X30. Writes recount.out.txt and
recount_values.json beside this file.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X30 = os.path.dirname(HERE)

T_HIT = 0.89825                      # T_A - 1 point
G = 32
C = 166                              # ladder, section 2
BIG_IN_CYCLES = 4 * C                # 664
COMMON = 200
BASE_N = COMMON + BIG_IN_CYCLES      # 864
NARROW = 32 * C                      # 5312
POS = {'real': BASE_N + .26 * NARROW, 'planted': BASE_N + .22 * NARROW}
MOVES = [1.5625e-05, 6.25e-05, 2.5e-04, 1e-03]
GROUPINGS = ['coupling', 'random', 'similar']
SEEDS = {'real': [1, 2, 3, 4, 5, 6], 'planted': [201, 202, 203, 204]}
POINTS = [0.2, 0.5]
COL = {'dev': 1, 'probe': 3}
YS_NAME = {'dev': 'dev-A loss', 'probe': 'probe loss'}
TRAIN_IMAGES = 50000
BATCH = 128

OUT = []


def say(*a):
    OUT.append(' '.join(str(x) for x in a))


def load(name):
    path = os.path.join(X30, name)
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pkey(p):
    return round(float(p), 6)


def mkey(m):
    m = float(m)
    if m == 0.0:
        return 0.0
    for mv in MOVES:
        if abs(m - mv) <= 1e-12 * max(abs(mv), 1.0) or abs(m - mv) / mv < 1e-9:
            return mv
    return m


def fmt(x, nd=4):
    if x is None:
        return 'NA'
    v, ex = x
    if v is None:
        return 'unreadable'
    return ('' if ex else '>=') + f'{v:.{nd}f}'


# ----------------------------------------------------------------- void gate
def gate_runs(names):
    runs = []
    for name in names:
        for r in load(name):
            if r.get('kind') != 'gate':
                continue
            arr = np.array(r['curve'], dtype=float)
            u = arr[:, 0]
            acc = arr[:, 1:5]
            ok = acc >= T_HIT
            col_hit = [bool(np.any(ok[:-1, j] & ok[1:, j])) for j in range(4)]
            rowany = ok.any(axis=1)
            any_hit = bool(np.any(rowany[:-1] & rowany[1:]))
            best = float(np.nanmax(acc))
            idx = np.where((acc == best).any(axis=1))[0]
            thr_u = 0.8 * u[-1]
            last_any = bool(np.any(u[idx] >= thr_u))
            last_first = bool(u[idx[0]] >= thr_u)
            epochs = r.get('epochs', 150)
            exp_steps = int(epochs * TRAIN_IMAGES // BATCH)
            finished = (r.get('steps') == exp_steps and len(arr) == 201
                        and bool(np.all(np.isfinite(arr))))
            runs.append(dict(file=name, seed=r['seed'], move=float(r['move']),
                             epochs=epochs, steps=r.get('steps'), exp_steps=exp_steps,
                             n=len(arr), finished=finished, col_hit=col_hit,
                             any_hit=any_hit, best=best,
                             best_rows=[int(i) for i in idx],
                             best_u_first=float(u[idx[0]]), u_last=float(u[-1]),
                             last_any=last_any, last_first=last_first,
                             colmax=[float(np.nanmax(acc[:, j])) for j in range(4)],
                             g=r.get('g')))
    return runs


def void_gate():
    say('=' * 78)
    say('VOID GATE, G = 32 (49-wide net alone); hit = two scorings in a row >= .89825')
    say('=' * 78)
    starts = {}
    for name in ['gate32.jsonl', 'gate32_ext.jsonl', 'gate32_4e3.jsonl', 'gate32_4e3ext.jsonl']:
        rows = load(name)
        st = [r for r in rows if r.get('kind') == 'start']
        en = [r for r in rows if r.get('kind') == 'end']
        starts[name] = (len(st), len(en))
        say(f'{name}: start rows {len(st)} ({", ".join(s["when"] + " " + s["host"].split(".")[0] for s in st)}),'
            f' end rows {len(en)} ({", ".join(e["when"] for e in en)}),'
            f' g {sorted(set(s.get("g") for s in st))}, C {sorted(set(s.get("C") for s in st))},'
            f' dry {sorted(set(s.get("dry") for s in st))}')
    runs = gate_runs(['gate32.jsonl', 'gate32_ext.jsonl', 'gate32_4e3.jsonl', 'gate32_4e3ext.jsonl'])
    keys = [(r['seed'], r['move'], r['epochs']) for r in runs]
    dups = sorted(set(k for k in keys if keys.count(k) > 1))
    say(f'gate rows {len(runs)}; duplicated (seed, rate, epochs): {dups if dups else "none"}')
    say('')
    say('seed  rate     ep  finished  best    (t30    t100   t300   raw)   best-at-u/u_last  last20%(any/first)  hit(col: t30 t100 t300 raw | anycol)')
    for r in sorted(runs, key=lambda r: (r['move'], r['epochs'], r['seed'])):
        say(f'{r["seed"]:>4}  {r["move"]:<7g} {r["epochs"]:>3}  {str(r["finished"]):<8}  {r["best"]:.4f}  '
            f'({" ".join(f"{c:.4f}" for c in r["colmax"])})  {r["best_u_first"]:7.2f}/{r["u_last"]:6.2f}  '
            f'{str(r["last_any"]):>5}/{str(r["last_first"]):<5}            '
            f'{" ".join("Y" if h else "n" for h in r["col_hit"])} | {"Y" if r["any_hit"] else "n"}')
    by = {(r['seed'], r['move'], r['epochs']): r for r in runs}
    base_rates = [5e-4, 1e-3, 2e-3]
    required = []
    missing = []
    for s in (1, 2, 3):
        for m in base_rates:
            required.append((s, m, 150))
    # G2 on base runs
    mean_best = {}
    for m in base_rates:
        vals = [by[(s, m, 150)]['best'] for s in (1, 2, 3) if (s, m, 150) in by]
        mean_best[m] = (float(np.mean(vals)) if len(vals) == 3 else None)
    say('')
    say('G2: mean over seeds 1-3 of best accuracy (any tau or raw), 150-epoch runs: '
        + ', '.join(f'{m:g}: {v:.5f}' if v is not None else f'{m:g}: missing' for m, v in mean_best.items()))
    avail = {m: v for m, v in mean_best.items() if v is not None}
    top = max(avail, key=lambda m: (avail[m], -m)) if avail else None
    g2 = (top == 2e-3)
    say(f'   highest mean best: rate {top:g} -> G2 {"requires 4e-3 on seeds 1-3" if g2 else "does not require 4e-3"}')
    # sensitivity: with extensions
    mb_ext = {}
    for m in base_rates + [4e-3]:
        vals = []
        for s in (1, 2, 3):
            cand = [by[k]['best'] for k in [(s, m, 150), (s, m, 300)] if k in by]
            if cand:
                vals.append(max(cand))
        mb_ext[m] = float(np.mean(vals)) if len(vals) == 3 else None
    say('   (info) mean best incl. extensions and 4e-3: '
        + ', '.join(f'{m:g}: {v:.5f}' if v is not None else f'{m:g}: n/a' for m, v in mb_ext.items()))
    base_4e3 = {m: float(np.mean([by[(s, m, 150)]['best'] for s in (1, 2, 3)]))
                for m in base_rates + [4e-3] if all((s, m, 150) in by for s in (1, 2, 3))}
    if 4e-3 in base_4e3:
        top2 = max(base_4e3, key=lambda m: (base_4e3[m], -m))
        say(f'   (info) highest mean best among 150-epoch runs incl. 4e-3: rate {top2:g}'
            + ('  -> TOP-EDGE FLAG (4e-3 highest; rules add no further rate)' if top2 == 4e-3 else ''))
    if g2:
        for s in (1, 2, 3):
            required.append((s, 4e-3, 150))
    # G1
    g1_req = []
    g1_req_first = []
    for (s, m, ep) in list(required):
        if (s, m, ep) in by:
            if by[(s, m, ep)]['last_any']:
                g1_req.append((s, m, 300))
            if by[(s, m, ep)]['last_first']:
                g1_req_first.append((s, m, 300))
    say(f'G1: runs whose best lies in the last 20% of scorings (any occurrence) -> 300-epoch run required: '
        f'{[(s, m) for (s, m, _) in g1_req]}')
    say(f'    (first-occurrence reading would require: {[(s, m) for (s, m, _) in g1_req_first]})')
    required += g1_req
    for k in required:
        if k not in by:
            missing.append(('absent', k))
        elif not by[k]['finished']:
            missing.append(('unfinished', k))
    extra = [k for k in by if k not in required]
    say(f'required runs: {len(required)}; missing or unfinished: {missing if missing else "none"}')
    say(f'given but not required (counted for hits): {sorted(extra)}')
    hits_all_col = [k for k, r in by.items() if any(r['col_hit'])]
    hits_all_any = [k for k, r in by.items() if r['any_hit']]
    hits_req_col = [k for k in required if k in by and any(by[k]['col_hit'])]
    say(f'hits, per column, all given runs: {sorted(hits_all_col) if hits_all_col else "none"}')
    say(f'hits, any column per row, all given runs: {sorted(hits_all_any) if hits_all_any else "none"}')
    say(f'hits, per column, required runs only: {sorted(hits_req_col) if hits_req_col else "none"}')
    gmax = max(r['best'] for r in runs)
    wmax = max(runs, key=lambda r: r['best'])
    say(f'highest accuracy of any gate scoring: {gmax:.4f} (seed {wmax["seed"]}, rate {wmax["move"]:g}, '
        f'{wmax["epochs"]} epochs); margin to .89825: {T_HIT - gmax:+.5f}')
    fair = (not missing) and (not hits_all_any) and (not hits_all_col)
    verdict = 'FAIR (passes)' if fair else 'NOT FAIR (fails or incomplete)'
    say(f'VOID GATE G = 32: {verdict}')
    # context: G = 16
    try:
        r16 = gate_runs(['gate16.jsonl'])
        h16 = [(r['seed'], r['move'], r['epochs']) for r in r16 if r['any_hit'] or any(r['col_hit'])]
        say(f'(context, ladder) gate16.jsonl: {len(r16)} runs, hitting runs {sorted(h16)}; '
            f'max accuracy {max(r["best"] for r in r16):.4f} -> G = 16 {"failed" if h16 else "did NOT fail"} its gate')
    except Exception as exc:   # context only
        say(f'(context) gate16.jsonl not read: {exc!r}')
    say('')
    return dict(fair=fair, missing=missing, hits_col=sorted(hits_all_col), hits_any=sorted(hits_all_any),
                max_acc=gmax, g2=g2, top=top, mean_best=mean_best, g1_req=g1_req, extra=sorted(extra),
                verdict=verdict, runs=len(runs))


# ------------------------------------------------------------------ main rows
def window(raw):
    w = np.empty_like(raw)
    for k in range(len(raw)):
        w[k] = np.mean(raw[max(0, k - 7):k + 1])
    return w


def pava_nonincreasing(y):
    vals, wts, lens = [], [], []
    for v in y:
        vals.append(float(v)); wts.append(1.0); lens.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            v2, w2, l2 = vals.pop(), wts.pop(), lens.pop()
            v1, w1, l1 = vals.pop(), wts.pop(), lens.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); lens.append(l1 + l2)
    out = []
    for v, l in zip(vals, lens):
        out += [v] * l
    return np.array(out)


class Ref:
    def __init__(self, curve):
        arr = np.array(curve, dtype=float)
        self.n = arr[:, 0]
        self.raw = arr
        self.ys = {}
        for ys, col in COL.items():
            w = window(arr[:, col])
            cut = int(np.argmin(w))
            fit = pava_nonincreasing(w[:cut + 1])
            # diagnostic only: X27 centred-5 running mean on the windowed curve
            c5 = np.array([np.mean(w[max(0, k - 2):k + 3]) for k in range(len(w))])
            self.ys[ys] = dict(w=w, cut=cut, n_cut=float(self.n[cut]), fit=fit,
                               n_cut_c5=float(self.n[int(np.argmin(c5))]))

    def nstar(self, ys, L):
        d = self.ys[ys]
        fit, n = d['fit'], self.n
        if not math.isfinite(L):
            return 0.0, True, 'nonfinite'
        if L >= fit[0]:
            return 0.0, True, 'above-start'
        if L < fit[-1]:
            return d['n_cut'], False, 'censored'
        k = int(np.argmax(fit <= L))
        ns = n[k - 1] + (n[k] - n[k - 1]) * (fit[k - 1] - L) / (fit[k - 1] - fit[k])
        return float(ns), True, 'crossing'


def e_of(nstar):
    return (nstar - BASE_N) / NARROW


def median_b(items):
    """items: list of (value, exact). Returns (value, exact) or (None, False) if any unreadable."""
    if any(v is None for v, _ in items) or not items:
        return (None, False)
    s = sorted(items, key=lambda t: (t[0], 0 if t[1] else 1))
    n = len(s)
    if n % 2:
        mid = n // 2
        val = s[mid][0]
        exact = all(ex for _, ex in s[:mid + 1])
    else:
        a, b = n // 2 - 1, n // 2
        val = 0.5 * (s[a][0] + s[b][0])
        exact = all(ex for _, ex in s[:b + 1])
    return (float(val), exact)


def ge(x, t):
    v, ex = x
    if v is None:
        return None
    if v >= t:
        return True
    if ex:
        return False
    return None


def any_ge(xs, t):
    r = [ge(x, t) for x in xs]
    if any(z is True for z in r):
        return True
    if all(z is False for z in r):
        return False
    return None


def coup_ge(c, r):
    cv, cex = c
    rv, rex = r
    if cv is None or rv is None:
        return None, None
    thr = 1.1 * max(rv, 0.0)
    if cv >= thr and rex:
        return True, thr
    if cex and cv < thr:
        return False, thr
    return None, thr


def tri(x):
    return {True: 'true', False: 'false', None: 'cannot tell'}[x]


def main_rows(gate):
    say('=' * 78)
    say('MAIN ROWS: completeness')
    say('=' * 78)
    allrows = []
    per_file = {}
    for name in ['rows_a.jsonl', 'rows_b.jsonl']:
        rows = load(name)
        per_file[name] = rows
        allrows += [(name, r) for r in rows]
        st = [r for r in rows if r.get('kind') == 'start']
        en = [r for r in rows if r.get('kind') == 'end']
        ck = [r for r in rows if r.get('kind') == 'check']
        say(f'{name}: start {len(st)} ({"; ".join(s["when"] + " " + s["host"].split(".")[0] + " g " + str(s.get("g")) + " C " + str(s.get("C")) + " dry " + str(s.get("dry")) for s in st)}), '
            f'check {len(ck)} (passed {[c.get("passed") for c in ck]}, failed {[c.get("failed") for c in ck]}), end {len(en)}')
    kinds = {}
    for _, r in allrows:
        kinds.setdefault(r['kind'], []).append(r)
    counts = {k: len(v) for k, v in kinds.items()}
    say(f'counts over both files: {counts}')
    problems = []
    want = dict(save=20, reference=20, duplicate=12, groups=60, arm=260)
    for k, v in want.items():
        if counts.get(k, 0) != v:
            problems.append(f'{k}: {counts.get(k, 0)} != {v}')
    for name, rows in per_file.items():
        if sum(1 for r in rows if r['kind'] == 'end') != 1:
            problems.append(f'{name}: end rows != 1')
        for s in [r for r in rows if r['kind'] == 'start']:
            if s.get('g') != G or s.get('C') != C or s.get('dry'):
                problems.append(f'{name}: start row g/C/dry {s.get("g")}/{s.get("C")}/{s.get("dry")}')
    for c in kinds.get('check', []):
        if not c.get('passed') or c.get('failed'):
            problems.append(f'self-check failed: {c.get("failed")}')
    # item uniqueness and grid
    def uniq(kind, keyf, expected):
        got = [keyf(r) for r in kinds.get(kind, [])]
        d = sorted(set(k for k in got if got.count(k) > 1))
        if d:
            problems.append(f'{kind}: duplicated items {d[:5]}')
        miss = sorted(set(expected) - set(got))
        if miss:
            problems.append(f'{kind}: missing items {miss[:5]}')
        extra = sorted(set(got) - set(expected))
        if extra:
            problems.append(f'{kind}: unexpected items {extra[:5]}')
    bp = [(b, s, p) for b in SEEDS for s in SEEDS[b] for p in POINTS]
    uniq('save', lambda r: (r['bed'], r['seed'], pkey(r['point'])), [(b, s, pkey(p)) for b, s, p in bp])
    uniq('reference', lambda r: (r['bed'], r['seed'], pkey(r['point'])), [(b, s, pkey(p)) for b, s, p in bp])
    uniq('duplicate', lambda r: (r['bed'], r['seed'], pkey(r['point'])),
         [('real', s, pkey(p)) for s in SEEDS['real'] for p in POINTS])
    uniq('groups', lambda r: (r['bed'], r['seed'], pkey(r['point']), r['grouping']),
         [(b, s, pkey(p), g) for b, s, p in bp for g in GROUPINGS])
    arm_exp = [(b, s, pkey(p), g, m) for b, s, p in bp for g in GROUPINGS for m in MOVES] + \
              [(b, s, pkey(p), 'random', 0.0) for b, s, p in bp]
    uniq('arm', lambda r: (r['bed'], r['seed'], pkey(r['point']), r['grouping'], mkey(r['move'])), arm_exp)
    rpos = [88, 104, 120, 136, 152, 168, 184, 200]
    for r in kinds.get('arm', []) + kinds.get('duplicate', []):
        if [int(x[0]) for x in r['readings']] != rpos:
            problems.append(f'readings positions {r["kind"]} {r["bed"]} {r["seed"]} {r["point"]}')
        if r.get('C') != C or r.get('common') != COMMON or r.get('big_steps') != BASE_N:
            problems.append(f'C/common/big {r["kind"]} {r["bed"]} {r["seed"]} {r["point"]}')
        if r['kind'] == 'arm' and r.get('narrow_steps') != NARROW:
            problems.append(f'narrow steps {r["bed"]} {r["seed"]} {r["point"]} {r["grouping"]} {r["move"]}')
    for r in kinds.get('reference', []):
        n = [x[0] for x in r['curve']]
        if len(n) != 376 or n[0] != 0 or any(b - a != 16 for a, b in zip(n, n[1:])) or n[-1] != 6000:
            problems.append(f'reference grid {r["bed"]} {r["seed"]} {r["point"]}')
    complete = not problems
    say(f'COMPLETE: {complete}' + ('' if complete else f'; problems: {problems}'))
    say('')

    refs = {(r['bed'], r['seed'], pkey(r['point'])): Ref(r['curve']) for r in kinds['reference']}
    arms = {(r['bed'], r['seed'], pkey(r['point']), r['grouping'], mkey(r['move'])): r for r in kinds['arm']}
    dupl = {(r['bed'], r['seed'], pkey(r['point'])): r for r in kinds['duplicate']}
    groups = {(r['bed'], r['seed'], pkey(r['point']), r['grouping']): r for r in kinds['groups']}

    # ------------------------------------------------------------ yardsticks
    say('=' * 78)
    say('YARDSTICKS: cut of the windowed reference (step), position: real >= %.2f, planted >= %.2f'
        % (POS['real'], POS['planted']))
    say('=' * 78)
    yard = {}
    for b in SEEDS:
        for p in POINTS:
            pk = pkey(p)
            line = []
            choice = None
            for ys in ['dev', 'probe']:
                cuts = [refs[(b, s, pk)].ys[ys]['n_cut'] for s in SEEDS[b]]
                c5 = [refs[(b, s, pk)].ys[ys]['n_cut_c5'] for s in SEEDS[b]]
                ok = all(c >= POS[b] for c in cuts)
                ok5 = all(c >= POS[b] for c in c5)
                line.append(f'{YS_NAME[ys]} cuts {[int(c) for c in cuts]} readable {ok}'
                            f' (diag. X27 centred-5 cuts {[int(c) for c in c5]} -> {ok5})')
                if ok and choice is None:
                    choice = ys
            yard[(b, pk)] = choice
            say(f'{b:7s} point {p}: ' + ' | '.join(line))
            say(f'        -> yardstick: {YS_NAME[choice] if choice else "UNREADABLE"}')
    say('')

    # ------------------------------------------------------------ e per arm
    def arm_loss(r, ys):
        vals = [x[COL[ys]] for x in r['readings']]
        return float(np.mean(vals))

    E = {}      # (ys, bed, seed, pk, grouping, move) -> (e, exact, how)
    EDUP = {}
    nonfinite = []
    for ys in ['dev', 'probe']:
        for k, r in arms.items():
            b, s, pk, g, m = k
            L = arm_loss(r, ys)
            ns, ex, how = refs[(b, s, pk)].nstar(ys, L)
            if how == 'nonfinite':
                nonfinite.append((ys,) + k)
            E[(ys,) + k] = (e_of(ns), ex, how)
        for k, r in dupl.items():
            b, s, pk = k
            L = arm_loss(r, ys)
            ns, ex, how = refs[(b, s, pk)].nstar(ys, L)
            EDUP[(ys,) + k] = (e_of(ns), ex, how)

    def paired(ys, b, s, pk, g, m):
        e, ex, _ = E[(ys, b, s, pk, g, m)]
        z, zex, _ = E[(ys, b, s, pk, 'random', 0.0)]
        if not zex:
            return (None, False)
        return (e - z, ex)

    def paired_dup(ys, s, pk):
        e, ex, _ = EDUP[(ys, 'real', s, pk)]
        z, zex, _ = E[(ys, 'real', s, pk, 'random', 0.0)]
        if not zex:
            return (None, False)
        return (e - z, ex)

    say('=' * 78)
    say('RATE-0 CHECK (move-0 arms vs reference scorings at total step 664 + common step; rel. diff <= 1e-9)')
    say('=' * 78)
    r0_ok = True
    worst = 0.0
    r0_fail = []
    for b in SEEDS:
        for s in SEEDS[b]:
            for p in POINTS:
                pk = pkey(p)
                r = arms[(b, s, pk, 'random', 0.0)]
                ref = refs[(b, s, pk)]
                bad = []
                if r.get('alpha_ones') != 0:
                    bad.append(f'alpha_ones {r.get("alpha_ones")}')
                for x in r['readings']:
                    tot = BIG_IN_CYCLES + int(x[0])
                    idx = np.where(ref.n == tot)[0]
                    if len(idx) != 1:
                        bad.append(f'no reference scoring at {tot}')
                        continue
                    row = ref.raw[idx[0]]
                    for c in (1, 2, 3):
                        a, bb = float(x[c]), float(row[c])
                        den = max(abs(a), abs(bb))
                        rd = abs(a - bb) / den if den > 0 else 0.0
                        if not (math.isfinite(a) and math.isfinite(bb)):
                            rd = float('inf')
                        worst = max(worst, rd)
                        if rd > 1e-9:
                            bad.append(f'step {tot} col {c} rel {rd:.2e}')
                if bad:
                    r0_ok = False
                    r0_fail.append((b, s, p, bad[:3]))
    say(f'move-0 arms checked: 20; largest relative difference {worst:.3e}; failures: {r0_fail if r0_fail else "none"}')
    say(f'RATE-0 CHECK: {"PASS" if r0_ok else "FAIL"}')
    say('zero points (unpaired e of the move-0 arms, on the marked yardstick of each bed/point):')
    zero_txt = []
    for b in SEEDS:
        for p in POINTS:
            pk = pkey(p)
            ys = yard[(b, pk)]
            if ys is None:
                say(f'  {b} {p}: point unreadable')
                continue
            vals = [E[(ys, b, s, pk, 'random', 0.0)] for s in SEEDS[b]]
            t = ', '.join(f'{s}: {fmt((v[0], v[1]))}' for s, v in zip(SEEDS[b], vals))
            say(f'  {b} {p} ({YS_NAME[ys]}): {t}')
            zero_txt.append(f'{b} {p}: ' + t)
    say('')

    # ------------------------------------------------------------ duplicates
    say('=' * 78)
    say('NOISE GATE AND BIAS (paired duplicate e, real bed, per readable point; sd ddof 1)')
    say('=' * 78)
    sd_pt = {}
    med_pt = {}
    pooled = []
    dup_bounds = False
    for p in POINTS:
        pk = pkey(p)
        ys = yard[('real', pk)]
        if ys is None:
            say(f'point {p}: unreadable')
            continue
        vals = [paired_dup(ys, s, pk) for s in SEEDS['real']]
        if any(v[0] is None or not v[1] for v in vals):
            dup_bounds = True
        xs = np.array([v[0] if v[0] is not None else np.nan for v in vals])
        sd = float(np.std(xs, ddof=1))
        md = median_b(vals)
        sd_pt[pk] = sd
        med_pt[pk] = md
        pooled += list(xs)
        unp = [EDUP[(ys, 'real', s, pk)] for s in SEEDS['real']]
        say(f'point {p} ({YS_NAME[ys]}): paired dup e = {[fmt(v) for v in vals]}')
        say(f'   unpaired dup e = {[fmt((u[0], u[1])) for u in unp]}')
        say(f'   sd = {sd:.4f} (WORKS gate <= .075: {sd <= .075}; FAILS gate <= .11: {sd <= .11}); '
            f'median = {fmt(md)} (bias |median| <= .05: {abs(md[0]) <= .05 if md[0] is not None else None})')
    if dup_bounds:
        say('   NOTE: a paired duplicate value is a bound or unreadable; sd/median computed on the numbers shown.')
    if len(pooled) > 1:
        say(f'(info, section 4.4 superseded) pooled sd of {len(pooled)} paired duplicates: {float(np.std(pooled, ddof=1)):.4f}')
    readable_real = [pkey(p) for p in POINTS if yard[('real', pkey(p))] is not None]
    noise_works = bool(readable_real) and all(sd_pt[pk] <= .075 for pk in readable_real)
    noise_fails = bool(readable_real) and all(sd_pt[pk] <= .11 for pk in readable_real)
    bias_ok = bool(readable_real) and all(med_pt[pk][0] is not None and abs(med_pt[pk][0]) <= .05
                                          for pk in readable_real)
    say(f'NOISE GATE for a WORKS (sd <= .075 at every readable point): {"PASS" if noise_works else "FAIL"}')
    say(f'NOISE GATE for a FAILS (sd <= .11 at every readable point): {"PASS" if noise_fails else "FAIL"}')
    say(f'BIAS TEST (|median| <= .05 at every readable point): {"PASS" if bias_ok else "FAIL"}')
    say('')

    # ------------------------------------------------------------ cells
    say('=' * 78)
    say('CELLS: median over seeds of paired e, per bed, point, grouping, move (marked yardstick)')
    say('=' * 78)
    estar = {}
    best_lines = []
    cell_med = {}
    for b in SEEDS:
        for p in POINTS:
            pk = pkey(p)
            ys = yard[(b, pk)]
            if ys is None:
                say(f'{b} {p}: UNREADABLE point')
                for g in GROUPINGS:
                    estar[(b, pk, g)] = dict(val=(None, False), move=None)
                continue
            say(f'{b} point {p} ({YS_NAME[ys]}):')
            for g in GROUPINGS:
                meds = []
                for m in MOVES:
                    per = [paired(ys, b, s, pk, g, m) for s in SEEDS[b]]
                    md = median_b(per)
                    unp = median_b([(E[(ys, b, s, pk, g, m)][0], E[(ys, b, s, pk, g, m)][1]) for s in SEEDS[b]])
                    cell_med[(b, pk, g, m)] = (md, per)
                    meds.append((m, md, per))
                    al = [arms[(b, s, pk, g, m)]['alpha_ones'] for s in SEEDS[b]]
                    say(f'   {g:8s} move {m:<9g} median paired e {fmt(md):>9s} (unpaired median {fmt(unp)})  '
                        f'per seed {[fmt(v) for v in per]}  alpha=1 cycles {al}')
                readable = [(m, md, per) for (m, md, per) in meds if md[0] is not None]
                if not readable:
                    estar[(b, pk, g)] = dict(val=(None, False), move=None)
                    continue
                bestv = max(md[0] for _, md, _ in readable)
                cand = [x for x in readable if x[1][0] == bestv]
                m, md, per = min(cand, key=lambda x: x[0])
                edge = 'bottom edge' if m == MOVES[0] else ('top edge' if m == MOVES[-1] else '')
                estar[(b, pk, g)] = dict(val=md, move=m, per=per, edge=edge)
                txt = (f'{b} {p} {g}: best move {m:g}{" (" + edge + ")" if edge else ""}, '
                       f'e* = {fmt(md)} ({"exact" if md[1] else "lower bound"}), per seed '
                       f'{", ".join(f"{s}: {fmt(v)}" for s, v in zip(SEEDS[b], per))} [{YS_NAME[ys]}]')
                best_lines.append(txt)
    say('')
    say('BEST MOVE PER GROUPING (e* = best median paired e):')
    for t in best_lines:
        say('  ' + t)
    say('')

    # unmarked yardstick, info
    say('(info) e* on the other yardstick (best median paired e; NOT marked; readability per the test above):')
    for b in SEEDS:
        for p in POINTS:
            pk = pkey(p)
            for ys in ['dev', 'probe']:
                if ys == yard[(b, pk)]:
                    continue
                parts = []
                for g in GROUPINGS:
                    best = None
                    for m in MOVES:
                        md = median_b([paired(ys, b, s, pk, g, m) for s in SEEDS[b]])
                        if md[0] is not None and (best is None or md[0] > best[1][0]):
                            best = (m, md)
                    parts.append(f'{g} {fmt(best[1]) if best else "NA"} @ {best[0]:g}' if best else f'{g} NA')
                say(f'  {b} {p} {YS_NAME[ys]}: ' + '; '.join(parts))
    say('')

    # ------------------------------------------------------------ controls
    say('=' * 78)
    say('CONTROLS AND MARKS')
    say('=' * 78)
    pc1_pts = {}
    kappa = {}
    for p in POINTS:
        pk = pkey(p)
        if yard[('planted', pk)] is None:
            pc1_pts[pk] = False
            kappa[pk] = (None, False)
            continue
        c = estar[('planted', pk, 'coupling')]['val']
        s = estar[('planted', pk, 'similar')]['val']
        pc1_pts[pk] = any_ge([c, s], .22)
        vals = [v for v in (c, s) if v[0] is not None]
        mx = max(vals, key=lambda v: v[0]) if vals else (None, False)
        kappa[pk] = (mx[0], all(v[1] for v in (c, s)))
    pc1 = all(pc1_pts[pkey(p)] is True for p in POINTS)
    pc1_txt = '; '.join(f'point {p}: max(coupling {fmt(estar[("planted", pkey(p), "coupling")]["val"])}, '
                        f'similar {fmt(estar[("planted", pkey(p), "similar")]["val"])}) >= .22 {tri(pc1_pts[pkey(p)])}'
                        for p in POINTS)
    say(f'PC1: {pc1_txt} -> {"PASS" if pc1 else "NOT PASSED"}')
    pc2_pts = {}
    for p in POINTS:
        pk = pkey(p)
        if yard[('planted', pk)] is None:
            pc2_pts[pk] = (False, None)
            continue
        pc2_pts[pk] = coup_ge(estar[('planted', pk, 'coupling')]['val'], estar[('planted', pk, 'random')]['val'])
    pc2 = all(pc2_pts[pkey(p)][0] is True for p in POINTS)
    pc2_txt = '; '.join(f'point {p}: coupling {fmt(estar[("planted", pkey(p), "coupling")]["val"])} vs 1.1 max(random '
                        f'{fmt(estar[("planted", pkey(p), "random")]["val"])}, 0) = '
                        f'{pc2_pts[pkey(p)][1]:.4f} -> {tri(pc2_pts[pkey(p)][0])}' if pc2_pts[pkey(p)][1] is not None
                        else f'point {p}: unreadable' for p in POINTS)
    say(f'PC2: {pc2_txt} -> {"PASS" if pc2 else "NOT PASSED"}')
    kappa_txt = '; '.join(f'point {p}: {fmt(kappa[pkey(p)])}' for p in POINTS)
    kmin = min((kappa[pkey(p)][0] for p in POINTS if kappa[pkey(p)][0] is not None), default=None)
    say(f'kappa (planted best e*, max of coupling and similar): {kappa_txt}; smaller: '
        f'{kmin if kmin is None else round(kmin, 4)}; < .5: {None if kmin is None else kmin < .5}')
    say('planted e* all groupings: ' + '; '.join(
        f'{p}: ' + ', '.join(f'{g} {fmt(estar[("planted", pkey(p), g)]["val"])}' for g in GROUPINGS) for p in POINTS))
    rec = {}
    for (b, s, pk, g), r in groups.items():
        if b == 'planted' and g in ('coupling', 'similar'):
            rec.setdefault((pk, g), []).append(r.get('recovered'))
    say('planted share of found groups equal to true groups: ' +
        '; '.join(f'{pk} {g}: {v}' for (pk, g), v in sorted(rec.items())))
    say('')

    # Mark 1
    best_pt = {}
    for p in POINTS:
        pk = pkey(p)
        if yard[('real', pk)] is None:
            best_pt[pk] = None
            continue
        vals = [estar[('real', pk, g)]['val'] for g in GROUPINGS]
        best_pt[pk] = any_ge(vals, .11)
        if all(v[0] is None for v in vals):
            say(f'real point {p}: all e* unreadable (zero point not exact)')
            continue
        bv = max(v[0] for v in vals if v[0] is not None)
        bg = [g for g in GROUPINGS if estar[('real', pk, g)]['val'][0] == bv][0]
        say(f'real point {p}: best e* = {bv:.4f} ({bg}, move {estar[("real", pk, bg)]["move"]:g}, '
            f'{"all three exact" if all(v[1] for v in vals) else "some bound"}); best e* >= .11: {tri(best_pt[pk])}')
    any_readable = any(best_pt[pkey(p)] is not None for p in POINTS)
    works_pt = any(best_pt[pkey(p)] is True for p in POINTS)
    fails_pt = all(best_pt[pkey(p)] is False for p in POINTS)
    reasons = []
    if not gate['fair']:
        mark1 = 'UNCLEAR (void gate not passed or not given)'
    else:
        if not r0_ok:
            reasons.append('rate-0 check failed')
        if not pc1:
            reasons.append('PC1 not passed')
        if not bias_ok:
            reasons.append('bias test failed')
        if not any_readable:
            reasons.append('no point readable')
        if works_pt:
            if not noise_works:
                reasons.append('noise gate for a WORKS failed')
            mark1 = 'WORKS' if not reasons else 'UNCLEAR'
        elif fails_pt:
            if not noise_fails:
                reasons.append('noise gate for a FAILS failed')
            mark1 = 'FAILS' if not reasons else 'UNCLEAR'
        else:
            reasons.append('neither WORKS nor FAILS by the comparisons (unreadable point or cannot tell)')
            mark1 = 'UNCLEAR'
    say(f'MARK 1: {mark1}' + (f' (reasons: {"; ".join(reasons)})' if reasons else ''))

    # Mark 2
    m2_pts = {}
    for p in POINTS:
        pk = pkey(p)
        if yard[('real', pk)] is None:
            m2_pts[pk] = ('unreadable', None)
            continue
        c = estar[('real', pk, 'coupling')]['val']
        r = estar[('real', pk, 'random')]['val']
        res, thr = coup_ge(c, r)
        if thr is None:
            m2_pts[pk] = (None, None)
            say(f'real point {p}: coupling or random e* unreadable -> cannot be told')
            continue
        diff = abs(c[0] - thr)
        need = 2 * .723 * sd_pt[pk]
        told = diff >= need
        res_r = res if told else None
        c11 = ge(c, .11)
        m2_pts[pk] = (res_r, c11)
        say(f'real point {p}: coupling {fmt(c)} vs 1.1 max(random {fmt(r)}, 0) = {thr:.4f}: {tri(res)}; '
            f'|diff| {diff:.4f} vs 2 x .723 x sd {need:.4f} -> {"told" if told else "cannot be told"}; '
            f'coupling >= .11: {tri(c11)}')
    if not gate['fair']:
        mark2 = 'UNCLEAR (void gate not passed or not given)'
    elif mark1 == 'FAILS':
        mark2 = 'FAILS (follows from Mark 1 FAILS)'
    elif mark1 != 'WORKS':
        mark2 = 'UNCLEAR (Mark 1 not WORKS)'
    elif not pc2:
        mark2 = 'UNCLEAR (PC2 not passed)'
    else:
        rd = [m2_pts[pkey(p)] for p in POINTS if m2_pts[pkey(p)][0] != 'unreadable']
        if len(rd) == 2 and all(x[0] is False for x in rd):
            mark2 = 'FAILS'
        elif any(x[0] is True and x[1] is True for x in rd):
            mark2 = 'WORKS'
        else:
            mark2 = 'UNCLEAR'
    say(f'MARK 2: {mark2}')
    say(f'break-even in work (from start-row costs): e = {(load("rows_a.jsonl")[0]["costs"]["cycle"] - 4 * .25) / (32 * .25):.4f}')
    say('')

    # verdict words
    name = 'Design A with groups of 32 (a 49-wide copy) on Fashion-MNIST'
    kap = '' if kmin is None else (f'; kills this build (planted credit kappa = {kmin:.3f})' if kmin < .5 else
                                   f'; planted credit kappa = {kmin:.3f}')
    if mark1.startswith('FAILS'):
        words = (f'FAILS (dead): {name}; it excludes e of about .15 or more (registered figure, not recomputed){kap}. '
                 f'Not a kill of the owner\'s groups-of-4 Design A, which is untested.')
    elif mark1 == 'WORKS':
        bp_ = max((estar[('real', pkey(p), g)]['val'][0], p, g) for p in POINTS for g in GROUPINGS
                  if estar[('real', pkey(p), g)]['val'][0] is not None)
        per = estar[('real', pkey(bp_[1]), bp_[2])]['per']
        noise = any(v[0] is not None and v[0] < .11 for v in per) or (bp_[0] - .11) < sd_pt[pkey(bp_[1])]
        words = (f'WORKS (a screen, not killed): {name}; best cell {bp_[2]} at point {bp_[1]} e* {bp_[0]:.4f}'
                 + (' - at the noise level' if noise else ''))
    else:
        words = f'UNCLEAR: {name}' + (f' ({"; ".join(reasons)})' if reasons else '')
    say(f'VERDICT WORDS: {words}')
    say(f'Mark 2 words: {mark2}, for {name}')
    if nonfinite:
        say(f'non-finite arm losses (n* = 0): {nonfinite}')
    return dict(complete=complete, problems=problems, yard={f'{b} {k}': (YS_NAME[v] if v else None) for (b, k), v in yard.items()},
                best_lines=best_lines, pc1=pc1, pc1_txt=pc1_txt, pc2=pc2, pc2_txt=pc2_txt, r0=r0_ok,
                r0_worst=worst, zero_txt=zero_txt, sd=sd_pt, med=med_pt, noise_works=noise_works,
                noise_fails=noise_fails, bias=bias_ok, kappa=kappa_txt, kmin=kmin, mark1=mark1,
                mark1_reasons=reasons, mark2=mark2, words=words,
                m2_pts={str(k): v for k, v in m2_pts.items()},
                best_pt={str(k): v for k, v in best_pt.items()})


def main(argc: int, *argv: str) -> int:
    say('X30 blind recount (own program from RULES.md of X30 and X27; readings in NOTES.md)')
    say(f'constants: G {G}, C {C}, 4C+200 {BASE_N}, 32C {NARROW}, positions real {POS["real"]:.2f} planted {POS["planted"]:.2f}')
    say('')
    gate = void_gate()
    res = main_rows(gate)
    text = '\n'.join(OUT) + '\n'
    tmp = os.path.join(HERE, 'recount.out.txt.tmp')
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, os.path.join(HERE, 'recount.out.txt'))

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    with open(os.path.join(HERE, 'recount_values.json'), 'w') as f:
        json.dump(clean(dict(gate=gate, main=res)), f, indent=1, default=str)
    print(text)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
