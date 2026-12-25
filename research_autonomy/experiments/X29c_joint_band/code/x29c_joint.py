"""X29c: one joint band over the 18 comparisons of each count (idea X29-I1). Rules: experiments/X29c_joint_band/RULES.md ("R§n"). Exposed sets only.
No model is run; stored per-photo size errors only. Readers, places and draws are X29's (code/x29_ledger.py, imported read-only).
usage (OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B):
  code/x29c_joint.py selftest                       made-up numbers only
  code/x29c_joint.py run <x22 records folder>       the one run; the folder holds a byte-identical copy of results/x22/records.jsonl.gz alone
  code/x29c_joint.py dryrun <x22 folder> <out folder outside X29c>   real structure, made-up numbers, 20 null families, 2 seeds; no real value"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); XC = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(XC)); REPO = os.path.dirname(RA)
sys.path.insert(0, f'{RA}/experiments/X29_verdict_ledger/code')
import x29_ledger as L29          # noqa: E402  (frozen at 31ab891; recounted)

SEVEN, SEED, CONST, SEEDS = L29.SEVEN, L29.SEED, L29.CONST, list(range(1000, 1020))
M2, MA, UK, FG, UD = L29.M2, L29.MA, L29.UK, L29.FG, L29.UD; OTHER, FOUR = L29.OTHER, L29.FOUR
RULES = f'{XC}/RULES.md'; X29CSV = f'{RA}/experiments/X29_verdict_ledger/ledger.csv'
NULLS, PLANTS, NULL_SEED, PLANT_F, PLANT_M, NULLS_K = 400, 100, 20261225, .80, .91, 100; CPU_LIMIT = 12*60; T0 = time.process_time(); OUT = None
PRINTED = {'F1': 5, 'F2': 2, 'F3': 0, 'F4': 2}; ROW = {'F1': 'L01', 'F2': 'L02', 'F3': 'L03', 'F4': 'L13'}
q3, cls = L29.q3, L29.cls


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    if OUT is None: L29.PRE.append(s)
    else: OUT.write(s+'\n'); OUT.flush()


def cpu_check(where):
    if time.process_time()-T0 > CPU_LIMIT: say(f'STOPPED: the CPU limit of X29c, {CPU_LIMIT/60:.0f} min, at {where}; a program error (R§9)'); raise SystemExit(3)


def t(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'


def band(G):
    """G: comparisons x (draws + 1) gains, row 0 = the data. Usual percentile, single studentized and joint (max-T) intervals."""
    g0, D = G[:, 0], G[:, 1:]; se = D.std(1, ddof=1); T = np.abs(D-g0[:, None])/se[:, None]
    c = float(np.percentile(T.max(0), 95)); cs = np.percentile(T, 95, axis=1)
    usual = [q3(x) for x in G]; single = [(g0[i], g0[i]-cs[i]*se[i], g0[i]+cs[i]*se[i]) for i in range(len(g0))]; joint = [(g0[i], g0[i]-c*se[i], g0[i]+c*se[i]) for i in range(len(g0))]
    return dict(usual=usual, single=single, joint=joint, c=c, cs=cs)


def gains(ctx, cols, pairs, seed):
    """cols: name -> per-photo |x|; pairs: [(num, den)]; seven-set gain per draw, comparisons x (draws + 1)."""
    names = list(cols); M = ctx.setmeans(np.stack([cols[n] for n in names], 1), seed, False); S = {n: np.mean([M[s][:, i] for s in SEVEN], 0) for i, n in enumerate(names)}
    return np.array([100*(1-S[a]/S[b]) for a, b in pairs])


def families(e, ctx, seed, with_own=True):
    cols = {(m, c): np.abs(e['cut', m, c]) for m in [M2]+OTHER for c in 'UK'} | {('+c', 'U'): np.abs(e['cut', M2, 'U']+CONST)}
    F = {'F1': gains(ctx, cols, [((m, 'U'), (M2, 'U')) for m in OTHER], seed), 'F2': gains(ctx, cols, [((m, 'U'), ('+c', 'U')) for m in OTHER], seed),
         'F3': gains(ctx, cols, [((m, 'K'), (M2, 'K')) for m in OTHER], seed)}
    if with_own:
        R = {m: ctx.refit(e['cut', m, 'U'], SEVEN, seed, False)[0] for m in [M2]+OTHER}; F['F4'] = np.array([100*(1-R[m]/R[M2]) for m in OTHER]); cpu_check('F4')
    return F


def count(iv): return [OTHER[i] for i, q in enumerate(iv) if cls(q) == 'ahead']


def reading(u, s_, j, printed, edge, ctrl):
    """R§5 v2: multiplicity is read as joint against single (same interval shape); single must equal the usual count (else the shape differs)."""
    if not ctrl: w = 'unclear (a control failed)'
    elif s_ != u: w = 'shape differs (single and usual counts differ; no reading)'
    elif edge: w = 'unclear (EDGE)'
    elif j < s_: w = 'count drops'
    else: w = 'count holds'
    sent = f'"{j} of 18 jointly ({u} singly)"' if j != u else f'"{u} of 18; holds for 18 comparisons"'
    return w, sent + ('' if u == printed else f' (printed {printed})')


def swap_mask(i, blk, ds):
    """One coin flip per place (probability 1/2), shared by all 18 runs of the family."""
    g = np.random.default_rng([NULL_SEED, i]); flip = np.zeros(len(ds), bool)
    for s in SEVEN: j = np.unique(blk[ds == s], return_inverse=True)[1]; f = g.random(j.max()+1) < .5; flip[ds == s] = f[j]
    return flip


def null_controls(e, ctx, blk, ds, cam='U', n_fam=None, plants=True):
    """R§4: swap families (one mask per family for all 18 runs); with plants, MetricAnything at x .80 (gate) and x .91 (description) in the first 100.
    Returns families with any decided comparison, with a false lead (ahead), planted found at .80 and at .91."""
    n_fam = n_fam or NULLS; any_dec = lead = found = found_m = 0; ia = OTHER.index(MA)
    for i in range(n_fam):
        flip = swap_mask(i, blk, ds); cols = {}
        for m in OTHER:
            a, b = e['cut', m, cam], e['cut', M2, cam]; cols[m, 'A'] = np.abs(np.where(flip, b, a)); cols[m, 'B'] = np.abs(np.where(flip, a, b))
        pairs = [((m, 'A'), (m, 'B')) for m in OTHER]; J = band(gains(ctx, cols, pairs, SEED))['joint']
        any_dec += any(cls(q) != 'not shown' for q in J); lead += any(cls(q) == 'ahead' for q in J)
        if plants and i < PLANTS:
            base = cols[MA, 'A']
            cols[MA, 'A'] = base*PLANT_F; found += cls(band(gains(ctx, cols, pairs, SEED))['joint'][ia]) == 'ahead'
            cols[MA, 'A'] = base*PLANT_M; found_m += cls(band(gains(ctx, cols, pairs, SEED))['joint'][ia]) == 'ahead'
        if i % 50 == 0: cpu_check(f'null family {i} ({cam})')
    return any_dec, lead, found, found_m


def gate_j(B):
    ref = {}
    for r in csv.DictReader(open(X29CSV)):
        if r['axis'] == 'base' and r['point'] and '/' in r['row']: ref[r['row']] = tuple(float(r[k]) for k in ('point', 'low', 'high'))
    ok = True; worst = 0
    for f, row in ROW.items():
        for i, m in enumerate(OTHER):
            want = ref[f'{row}/{m}']; got = B[f]['usual'][i]; d = max(abs(a-b) for a, b in zip(got, want)); worst = max(worst, d); ok &= d <= 1e-4
    say(f'GATE J (R§6): usual intervals of the 72 comparisons against X29 ledger.csv, largest difference {worst:.1e}: {"HOLDS" if ok else "FAILS"}'); return ok


def selftest():
    print('SELFTEST: made-up numbers only')
    g = np.random.default_rng(1); G = np.vstack([np.r_[0., g.normal(0, 1, 20000)] for _ in range(18)]); b = band(G)
    assert 2.7 < b['c'] < 3.1 and all(1.85 < x < 2.07 for x in b['cs']), (b['c'], b['cs'][:3])
    G1 = np.vstack([np.r_[0., g.normal(0, 1, 20000)]]*18); b1 = band(G1); assert abs(b1['c']-b1['cs'][0]) < 1e-9          # perfectly dependent: joint = single
    G[0] += 4; b = band(G); assert cls(b['joint'][0]) == 'ahead' and cls(b['single'][0]) == 'ahead'
    G[1] += 2.4; b = band(G); assert cls(b['single'][1]) == 'ahead' and cls(b['joint'][1]) == 'not shown'
    print(' band: independent 18 give c near 2.9 and single near 1.96; dependent give joint = single; a +4 SE lead is kept, a +2.4 SE lead only singly: holds')
    assert reading(5, 5, 2, 5, False, True)[0] == 'count drops' and reading(5, 5, 5, 5, False, True)[0] == 'count holds' and reading(2, 3, 2, 2, False, True)[0].startswith('shape differs')
    assert reading(5, 5, 2, 5, True, True)[0] == 'unclear (EDGE)' and reading(5, 5, 2, 5, False, False)[0].startswith('unclear (a control') and '2 of 18 jointly (5 singly)' in reading(5, 5, 2, 5, False, True)[1]
    ds = np.repeat(SEVEN, 20); blk = np.tile(np.repeat([f'p{i}' for i in range(10)], 2), 7); f0 = swap_mask(0, blk, ds); assert all(len(set(f0[(ds == s) & (blk == p)])) == 1 for s in SEVEN for p in set(blk))
    print(' reading words; one swap flip per place: holds')
    print('SELFTEST PASSES'); return 0


def main(argc: int, *argv: str) -> int:
    global OUT, NULLS, PLANTS, SEEDS, XC
    if argc > 1 and argv[1] == 'selftest': return selftest()
    if argc < 3 or argv[1] not in ('run', 'dryrun') or (argv[1] == 'dryrun' and argc < 4): print(__doc__); return 2
    deps = (RULES, os.path.abspath(__file__), f'{RA}/experiments/X29_verdict_ledger/code/x29_ledger.py', f'{RA}/code/x12/e28_without_diode.py', f'{RA}/code/x12/e28_without_diode_2.py', X29CSV)
    dry = argv[1] == 'dryrun'
    if dry:
        assert os.path.commonpath([os.path.realpath(argv[3]), os.path.realpath(XC)]) != os.path.realpath(XC), 'the dry run must write outside X29c'; XC = argv[3]; NULLS, PLANTS, SEEDS = 20, 5, SEEDS[:2]
    else:
        bad = [p for p in deps if not L29.committed(p)]
        if bad: print(f'STOP: not committed or changed since the commit: {bad}'); return 1
    assert not any(os.path.exists(f'{XC}/{n}') for n in ('joint.out.txt', 'joint.csv')), 'outputs exist: one run only'
    e, ds, blk, fn = L29.read_cut(); e |= L29.read_whole(argv[2], ds, fn, e); ctx = L29.Ctx(ds, blk)
    if dry: e = L29.made_up(e, ds, blk); say('DRY RUN: made-up numbers')
    OUT = open(f'{XC}/joint.out.txt', 'x'); OUT.write('\n'.join(L29.PRE)+'\n')
    say(f'X29c, {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; git HEAD {L29.git("rev-parse", "HEAD")}')
    for p in deps: say(f'input {os.path.relpath(p, REPO)} sha256 {L29.sha(p)}')
    F = families(e, ctx, SEED); B = {f: band(G) for f, G in F.items()}
    if not gate_j(B) and not dry: say('GATE J FAILS: stop'); return 1
    rows = ['family,row,run,usual,u_low,u_high,usual_class,single_low,single_high,single_class,joint_low,joint_high,joint_class,c_joint,c_single']
    say('\nFAMILIES (R§3), cut [E, P_cut]: gain over the reference in %; usual | single (studentized) | joint (max-T over 18)')
    res = {}
    for f, b in B.items():
        say(f'\n{f} ({ROW[f]}; printed count {PRINTED[f]}): family value c = {b["c"]:.3f}')
        for i, m in enumerate(OTHER):
            u, s_, j = b['usual'][i], b['single'][i], b['joint'][i]
            rows.append(f'{f},{ROW[f]},{m},{u[0]:.4f},{u[1]:.4f},{u[2]:.4f},{cls(u)},{s_[1]:.4f},{s_[2]:.4f},{cls(s_)},{j[1]:.4f},{j[2]:.4f},{cls(j)},{b["c"]:.4f},{b["cs"][i]:.4f}')
            if cls(u) != 'not shown' or cls(j) != 'not shown': say(f'  {m}: usual {t(u)} {cls(u)} | single {t(s_)} {cls(s_)} | joint {t(j)} {cls(j)}')
        res[f] = (count(b['usual']), count(b['single']), count(b['joint']))
        say(f'  ahead: usual {len(res[f][0])} {res[f][0]}; single {len(res[f][1])}; joint {len(res[f][2])} {res[f][2]}')
    say('\nSEEDS (R§3, EDGE): joint counts of F1 to F3 under 20 other seeds')
    seedc = {f: [] for f in ('F1', 'F2', 'F3')}
    for k in SEEDS:
        Fk = families(e, ctx, k, with_own=False)
        for f in seedc:
            jb = band(Fk[f]); js, ss = count(jb['joint']), count(jb['single']); seedc[f].append((frozenset(js), len(ss)))
            rows.append(f'{f},{ROW[f]},seed {k},,,,,,,{len(ss)},,,{"|".join(sorted(js))},{jb["c"]:.4f},')
        ctx.W.pop(k, None); cpu_check(f'seed {k}')
    edge = {}
    for f, v in seedc.items():
        bset = frozenset(res[f][2]); n = sum(x[0] == bset for x in v); ns = sum(x[1] == len(res[f][1]) for x in v); edge[f] = n < len(SEEDS)-1
        say(f'  {f}: base joint set {sorted(bset)}; the same set in {n} of {len(SEEDS)} seeds; the single count the same in {ns} -> {"EDGE" if edge[f] else "not EDGE"}')
    say('\nCONTROLS (R§4): 400 swap families from F1 (one mask per family for all 18 runs); MetricAnything planted at x .80 in the first 100')
    nd, lead, found, found_m = null_controls(e, ctx, blk, ds); fw = nd/NULLS; ok_n = .02 <= fw <= .08; ok_p = found >= .95*PLANTS
    say(f'  families with at least one decided comparison (two-sided): {nd} of {NULLS} = {100*fw:.1f}% (must lie in 2-8%): {"holds" if ok_n else "FAILS"}; with a false lead (ahead only): {100*lead/NULLS:.1f}%')
    say(f'  planted MetricAnything (x .80, about 20%) found ahead: {found} of {PLANTS} (at least 95%): {"holds" if ok_p else "FAILS"} (a guard against gross errors)')
    say(f'  description: planted at x .91 (near the marginal leads): found ahead in {found_m} of {PLANTS}')
    nk, leadk, _, _ = null_controls(e, ctx, blk, ds, cam='K', n_fam=NULLS_K, plants=False)
    say(f'  description: {NULLS_K} swap families of F3 (K): any decided {nk} ({100*nk/NULLS_K:.0f}%), false lead {leadk}; F2 inherits F1\'s check; F4 (refitted) is not checked')
    say('\nDESCRIPTION (R§5)')
    allG = np.vstack([F[f] for f in ('F1', 'F2', 'F3', 'F4')]); ab = band(allG); lab = [(f, m) for f in ('F1', 'F2', 'F3', 'F4') for m in OTHER]
    say(f'  one band over all 72 (c = {ab["c"]:.3f}): ahead '+', '.join(f'{f}/{m}' for (f, m), q in zip(lab, ab['joint']) if cls(q) == 'ahead')+'; behind '+', '.join(f'{f}/{m}' for (f, m), q in zip(lab, ab['joint']) if cls(q) == 'behind'))
    colw = {(m, c): np.abs(e['whole', m, c]) for m in [M2]+FOUR for c in 'UK'}
    for name, pairs, runs in (('L08, three re-run U leads, whole', [((m, 'U'), (M2, 'U')) for m in (MA, UK, FG)], (MA, UK, FG)), ('L11, four re-run models with K, whole', [((m, 'K'), (M2, 'K')) for m in FOUR], FOUR)):
        wb = band(gains(ctx, colw, pairs, SEED)); say(f'  {name} (c = {wb["c"]:.3f}): '+'; '.join(f'{m} usual {cls(wb["usual"][i])}, joint {t(wb["joint"][i])} {cls(wb["joint"][i])}' for i, m in enumerate(runs)))
    with open(f'{XC}/joint.csv', 'x') as fcsv: fcsv.write('\n'.join(rows)+'\n')
    say('\nREADING (R§5)')
    ctrl = ok_n and ok_p
    for f in ('F1', 'F2', 'F3', 'F4'):
        u, s_, j = len(res[f][0]), len(res[f][1]), len(res[f][2]); e_ = edge.get(f); w, sent = reading(u, s_, j, PRINTED[f], bool(e_), ctrl)
        say(f'  {f} ({ROW[f]}): printed {PRINTED[f]}; usual {u}; single {s_}; joint {j}'+(' (base seed only; F4 control not checked)' if e_ is None else '')+f' -> {w}; sentence {sent}')
    say(f'  description: joint leads over plain MoGe-2 that are not joint leads over MoGe-2 + .0407 (what the constant removes): {sorted(set(res["F1"][2])-set(res["F2"][2])) or "none"}')
    say(f'\nCPU {(time.process_time()-T0)/60:.1f} min; done'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
