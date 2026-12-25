"""X29d: "not shown" or "within 5%"? Equivalence tests (TOST) for the ledger's verdicts (idea X29-I3). Rules: experiments/X29d_equivalence/RULES.md.
Post hoc; exposed sets only. No model is run. X29's rows, readers, draws and counting are imported read-only (code/x29_ledger.py).
usage (OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B):
  code/x29d_equiv.py selftest
  code/x29d_equiv.py dryrun <x22 folder> <out folder outside X29d>     made-up numbers, 2 seeds; no real value
  code/x29d_equiv.py run <x22 folder>                                   the one run"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); XD = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(XD)); REPO = os.path.dirname(RA)
sys.path.insert(0, f'{RA}/experiments/X29_verdict_ledger/code')
import x29_ledger as L29          # noqa: E402  (frozen at 31ab891; recounted)

SEVEN, SIX, SEED, SEEDS, MARGIN = L29.SEVEN, L29.SIX, L29.SEED, list(range(1000, 1020)), 5.0
M2, UK, FG, MA, UD, DPH, DP = L29.M2, L29.UK, L29.FG, L29.MA, L29.UD, L29.DPH, L29.DP; A, C, RF = L29.A, L29.C, L29.RF
OUTER, INNER = 200, 2000
RULES = f'{XD}/RULES.md'; X29CSV = f'{RA}/experiments/X29_verdict_ledger/ledger.csv'; PLANTS, PC_SEED = 200, 20261226
CPU_LIMIT = 6*60; T0 = time.process_time(); OUT = None
# verdicts that the four parts state as "not shown", "none" or "no change is shown" (R§5)
without = lambda *x: tuple(s for s in SEVEN if s not in x)
# named cells: printed in the abstract or the 5.5 bullets as not shown (R§2): (id, num, den, feeding, sets, X29 ledger.csv row and axis value)
NAMED = [('L07 without HAMMER', C('K'), A(M2, 'K'), 'whole', without('HAMMER'), 'L07/L07', 'without HAMMER'), ('L16 without DDAD', A(MA, 'U'), C('U'), 'whole', without('DDAD'), 'L16/L16', 'without DDAD'),
         ('L16 without KITTI', A(MA, 'U'), C('U'), 'whole', without('KITTI'), 'L16/L16', 'without KITTI'), ('L21 without DIODE', A(UD, 'U'), A(M2, 'U'), 'whole', without('DIODE'), 'L21/L21', 'DIODE out'),
         ('L14 without HAMMER', A(DPH, 'K'), A(M2, 'K'), 'cut', without('HAMMER'), 'L14/L14', 'without HAMMER'), ('L23 without KITTI', C('K'), A(M2, 'K'), 'change', without('KITTI'), 'L23/L23', 'without KITTI'),
         ('L05 without DIODE', RF(M2, 'U'), A(M2, 'U'), 'cut', without('DIODE'), 'L05/L05', 'without DIODE')]
NAMED += [(f'L01/{m} without KITTI', A(m, 'U'), A(M2, 'U'), 'cut', without('KITTI'), f'L01/{m}', 'without KITTI') for m in (UK, FG, DP)]
# verdicts that the abstract or the 5.5 bullets state as not shown, "none", "no change is shown", or not counted ahead (R§5)
STATED = {'L14', 'L17', 'L19', 'L20'} | {c[0] for c in NAMED} | {f'L03/{m}' for m in L29.OTHER} | {f'L11/{m}' for m in L29.FOUR} | {f'L22/{UK}', f'L22/{FG}'} \
    | {f'L01/{m}' for m in L29.OTHER if m not in (DPH, MA, UK, FG, DP)} | {f'L02/{m}' for m in L29.OTHER if m not in (DPH, MA)}
TAG = {'cut': '[E, P_cut]', 'whole': '[E, P_whole]', 'change': '[E, P_whole - P_cut]'}
q3, cls = L29.q3, L29.cls


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    if OUT is None: L29.PRE.append(s)
    else: OUT.write(s+'\n'); OUT.flush()


def cpu_check(where):
    if time.process_time()-T0 > CPU_LIMIT: say(f'STOPPED: the CPU limit of X29d at {where}; a program error (R§9)'); raise SystemExit(3)


def t(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'
def q90(v): return (float(v[0]), float(np.percentile(v[1:], 5)), float(np.percentile(v[1:], 95)))
def within(q): return q[1] > -MARGIN and q[2] < MARGIN


def cells():
    """(id, num, den, feeding, sets, refit?) for every comparison of X29's rows, each once; plus L07 without HAMMER (R§2)."""
    out = []; same = set(L29.SAME_AS)
    for r in L29.ROWS:
        if r['kind'] == 'gain': out.append((r['id'], r['num'], r['den'], r['fd'], tuple(SEVEN), r['num'][0] == 'refit'))
        else:
            for m, (n, d) in r['members'].items():
                if (r['id'], m) not in same: out.append((f'{r["id"]}/{m}', n, d, r['fd'], tuple(SEVEN), n[0] == 'refit'))
    out += [(c[0], c[1], c[2], c[3], c[4], c[1][0] == 'refit') for c in NAMED]
    assert len({c[0] for c in out}) == len(out); return out


def classify(q95, v90):
    c = cls(q95)
    if c == 'not shown': return 'within 5%' if within(v90) else 'unsettled'
    return c+(', under 5%' if within(v90) else '')


def nested_control(ctx, e):
    """R§4 v2 (gate): double bootstrap at L20 (UniK3D-L's change). Outer: 200 redraws of places, default_rng([20261226, 1000 + o]); inner: 2,000 redraws
    from each outer sample. With the truth at the margin, 'within' would be called when the inner 90% interval lies wholly on the far side of the data
    value: upper < g (truth at +5) or lower > g (truth at -5). Returns those counts (each must be at most 17 of 200) and g."""
    cols = np.stack([np.abs(e[fd, m, 'U']) for fd in ('cut', 'whole') for m in (UK, M2)], 1); P = {}; S = {}
    for s in SEVEN:
        k = ctx.idx[s]; j = ctx.j[s]; n = ctx.n[s].astype(float); Ssum = np.zeros((ctx.P[s], 4)); np.add.at(Ssum, j, cols[k]); S[s] = Ssum/n[:, None]; P[s] = ctx.P[s]
    def change(means):                       # means: {s: (draws, 4)}: cut UK, cut M2, whole UK, whole M2 -> change in points
        m = np.mean([means[s] for s in SEVEN], 0); return 100*(1-m[:, 2]/m[:, 3])-100*(1-m[:, 0]/m[:, 1])
    g = float(change({s: S[s].mean(0)[None] for s in SEVEN})[0]); up = lo = 0
    for o in range(OUTER):
        r = np.random.default_rng([PC_SEED, 1000+o]); means = {}
        for s in SEVEN:
            c = r.multinomial(P[s], np.full(P[s], 1/P[s])); W = r.multinomial(P[s], c/P[s], INNER); means[s] = W@S[s]/P[s]
        d = change(means); up += np.percentile(d, 95) < g; lo += np.percentile(d, 5) > g
        if o % 50 == 0: cpu_check(f'nested control {o}')
    return up, lo, g


def control(v):
    """R§4 (description, the brief's version): pseudo-observations at L20's noise drawn from the same draws (a logic check only)."""
    d = v[1:]-v[0]; lo, hi = np.percentile(d, 5), np.percentile(d, 95); res = {}
    for delta in (6.0, 0.0):
        n = 0
        for k in range(PLANTS):
            g = delta+d[np.random.default_rng([PC_SEED, k]).integers(len(d))]; n += (g+lo > -MARGIN) and (g+hi < MARGIN)
        res[delta] = n
    return res


def selftest():
    print('SELFTEST: made-up numbers only')
    g = np.random.default_rng(2); v = np.r_[0., g.normal(0, 1.3, 10000)]; r = control(v); assert r[6.0] <= 10 and r[0.0] >= 160, r
    assert classify((1, -1, 3), (1, -.5, 2.5)) == 'within 5%' and classify((1, -6, 8), (1, -5, 7)) == 'unsettled' and classify((3, 1, 5), (3, 1.5, 4.5)) == 'ahead, under 5%'
    assert len(cells()) == len({c[0] for c in cells()}) and sum(c[0] in {x[0] for x in NAMED} for c in cells()) == len(NAMED) == 10
    print(f' control at a noise of 1.3: +6 called within {r[6.0]} of 200, 0 called within {r[0.0]} of 200; classes; cells: holds')
    print('SELFTEST PASSES'); return 0


def main(argc: int, *argv: str) -> int:
    global OUT, SEEDS, XD
    if argc > 1 and argv[1] == 'selftest': return selftest()
    if argc < 3 or argv[1] not in ('run', 'dryrun') or (argv[1] == 'dryrun' and argc < 4): print(__doc__); return 2
    deps = (RULES, os.path.abspath(__file__), f'{RA}/experiments/X29_verdict_ledger/code/x29_ledger.py', f'{RA}/code/x12/e28_without_diode.py', f'{RA}/code/x12/e28_without_diode_2.py', X29CSV)
    dry = argv[1] == 'dryrun'
    if dry: assert os.path.commonpath([os.path.realpath(argv[3]), os.path.realpath(XD)]) != os.path.realpath(XD); XD = argv[3]; SEEDS = SEEDS[:2]
    else:
        bad = [p for p in deps if not L29.committed(p)]
        if bad: print(f'STOP: not committed or changed since the commit: {bad}'); return 1
    assert not any(os.path.exists(f'{XD}/{n}') for n in ('equiv.out.txt', 'equiv.csv')), 'outputs exist: one run only'
    e, ds, blk, fn = L29.read_cut(); e |= L29.read_whole(argv[2], ds, fn, e); ctx = L29.Ctx(ds, blk)
    if dry: e = L29.made_up(e, ds, blk); say('DRY RUN: made-up numbers')
    OUT = open(f'{XD}/equiv.out.txt', 'x'); OUT.write('\n'.join(L29.PRE)+'\n')
    say(f'X29d, {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; git HEAD {L29.git("rev-parse", "HEAD")}; post hoc')
    for p in deps: say(f'input {os.path.relpath(p, REPO)} sha256 {L29.sha(p)}')
    cn = L29.Counter(ctx, e); CL = cells(); V = {}
    for cid, n, d, fd, sets, rf in CL: V[cid] = cn.gain(n, d, fd, list(sets)); cpu_check(cid)
    ref = {}; want = {(c[5], c[6]): c[0] for c in NAMED}
    for r in csv.DictReader(open(X29CSV)):
        if not (r['point'] and '/' in r['row']): continue
        if r['axis'] == 'base': k = r['row'].split('/')[0] if r['row'].split('/')[0] == r['row'].split('/')[-1] else r['row']; ref[k] = tuple(float(r[x]) for x in ('point', 'low', 'high'))
        elif (r['row'], r['value']) in want: ref[want[r['row'], r['value']]] = tuple(float(r[x]) for x in ('point', 'low', 'high'))
    assert all(c[0] in ref for c in CL), [c[0] for c in CL if c[0] not in ref]
    worst = max(max(abs(a-b) for a, b in zip(q3(V[c[0]]), ref[c[0]])) for c in CL); ok = worst <= 1e-4
    say(f'CHECK (R§6): 95% intervals of {len(CL)} cells against X29 ledger.csv, largest difference {worst:.1e}: {"HOLDS" if ok else "FAILS"}')
    if not ok and not dry: say('CHECK FAILS: stop'); return 1
    res = {c[0]: (q3(V[c[0]]), q90(V[c[0]]), classify(q3(V[c[0]]), q90(V[c[0]]))) for c in CL}
    say('\nSEEDS (EDGE) for the cells classed within 5% (refitted cells: base seed only)')
    wi = [c for c in CL if res[c[0]][2] == 'within 5%']; k_ok = {c[0]: 0 for c in wi if not c[5]}; edge = {c[0]: None for c in wi if c[5]}
    for k in SEEDS:
        for cid, n, d, fd, sets, rf in wi:
            if not rf: vk = cn.gain(n, d, fd, list(sets), k); k_ok[cid] += classify(q3(vk), q90(vk)) == 'within 5%'
        cn.drop_seed(k); ctx.W.pop(k, None); cpu_check(f'seed {k}')
    for cid, n_ in k_ok.items(): edge[cid] = n_ < len(SEEDS)-1; say(f'  {cid}: within 5% in {n_} of {len(SEEDS)} seeds -> {"EDGE" if edge[cid] else "not EDGE"}')
    up, lo, g20 = nested_control(ctx, e); pc_ok = up <= 17 and lo <= 17
    say(f'\nCONTROL (R§4 v2, gate): double bootstrap at L20 ({OUTER} outer x {INNER} inner redraws of places; data value {g20:.2f} points): with the truth at +5, "within" called {up} of {OUTER}; at -5, {lo} of {OUTER} (each at most 17): {"holds" if pc_ok else "FAILS"}')
    pc = control(cn.gain(A(UK, 'U'), A(M2, 'U'), 'change', SEVEN))
    say(f'  description (the brief\'s version, a logic check: the pseudo-truth comes from the same draws): +6 called within {pc[6.0]} of 200, 0 called within {pc[0.0]} of 200')
    with open(f'{XD}/equiv.csv', 'x') as f:
        f.write('# X29d, post hoc: equivalence classes (margin 5) added to X29\'s ledger; exposed sets only\ncell,feeding,tag,stated_not_shown,point,low95,high95,low90,high90,class,edge\n')
        for cid, n, d, fd, sets, rf in CL:
            a, b, c = res[cid]; f.write(f'"{cid}",{fd},{TAG[fd]},{int(cid in STATED)},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f},{b[1]:.4f},{b[2]:.4f},{c},{"" if cid not in edge else ("base only" if edge[cid] is None else int(edge[cid]))}\n')
    say('\nCELLS (95% interval | 90% interval | class); "*" = stated "not shown" in the four parts')
    for cid, *_ in CL:
        a, b, c = res[cid]
        fd = next(x[3] for x in CL if x[0] == cid)
        if c != 'behind' or cid in STATED: say(f'  {"*" if cid in STATED else " "} {cid} {TAG[fd]}: {t(a)} | [{b[1]:.1f}, {b[2]:.1f}] | {c}')
    ns = [c[0] for c in CL if cls(res[c[0]][0]) == 'not shown']; w = [c for c in ns if res[c][2] == 'within 5%']
    say(f'\n"not shown" cells: {len(ns)}; within 5%: {len(w)} {w}; unsettled: {len(ns)-len(w)}')
    for row in ('L03', 'L11'): mem = [c[0] for c in CL if c[0].startswith(row+'/') and ' ' not in c[0]]+(['L14'] if row == 'L03' else []); say(f'  {row} ("none" with the true camera): members within 5%: {[m for m in mem if res[m][2].startswith("within")] or "none"}; unsettled: {sum(res[m][2] == "unsettled" for m in mem)} of {len(mem)}')
    changed = [c for c in w if c in STATED and edge.get(c) is False]
    word = 'unclear (the control failed)' if not pc_ok else 'words change' if changed else 'no equivalence' if not w else f'no stated word changes (within 5% but not stated or EDGE: {w})'
    say(f'\nREADING (R§5, post hoc): {word}'+(': '+'; '.join(f'{c} -> "{"under 5 points" if next(x[3] for x in CL if x[0] == c) == "change" else "within ±5%"}"' for c in changed) if changed else ''))
    say(f'\nCPU {(time.process_time()-T0)/60:.1f} min; done'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
