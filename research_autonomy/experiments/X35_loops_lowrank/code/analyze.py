"""X35 marks (RULES.md section 5) from records.jsonl alone. CPU only. The drive-clustered interval is X32's rule (10,000 redraws of the
held-out drives, seed 20261225, percentile 95 %).
usage: python analyze.py <records.jsonl> [<out json>] [--plan <plan.json>]"""
import json

import numpy as np

B_REDRAWS, SEED, N_HELD, N_CTRL = 10_000, 20261225, 200, 63
PROTO = ('protocol: KITTI held-out 200 photos / 21 drives of 2011-09-26; MoGe benchmark cut 750x375 (native, MoGe loader); 3600 tokens; '
         'fp32 evaluation; raw metric depth, no alignment; K = true intrinsics given, U = intrinsics unknown')
PRIMARY = 'K_absrel'
VERDICT_ARMS = ('L-F', 'S-F', 'L-U', 'L-R0', 'L-R1', 'L-R2')
LR = ('L-R0', 'L-R1', 'L-R2')
WRECK_RATIO, WRECK_BAD = 3.0, 0.01
CTRL_KEEP = 0.5                         # control: d_after <= 0.5 * d_before and the interval of d_before - d_after lies above 0, AND
CTRL_REC, CTRL_RATIO = 0.5, 0.10        # recovery of M' error >= 0.5 with interval above 0, or the interval of AbsRel_K(after)/AbsRel_K(M') inside [0.90, 1.10]
MAX_SKIP = 0.02                         # NOT DECIDED if a verdict arm skipped more than 2 % of its steps (plan.json)
REL_BAR = 0.10
LITTLE_LOSS = 1.10


def load(path):
    R, bad = {}, 0
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1; continue
        R.setdefault((r['arm'], r['stage']), {})[r['id']] = r
    return R, bad


class Boot:
    """Drive-clustered bootstrap: redraw the drives with replacement; each statistic is a ratio of drive sums."""
    def __init__(self, places):
        u = sorted(set(places)); self.cid = np.array([u.index(p) for p in places])
        rng = np.random.default_rng(SEED)
        self.W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B_REDRAWS)]).astype(np.float64)
        self.n = np.bincount(self.cid, minlength=len(u)).astype(np.float64)

    def means(self, x):
        s = np.bincount(self.cid, weights=x, minlength=len(self.n))
        return self.W@s/(self.W@self.n)


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bad_frac(rows, ids, cam='K'):
    return float(sum(rows[i][f'{cam}_bad'] for i in ids)/max(1, sum(rows[i][f'{cam}_n'] for i in ids)))


def control(R):
    """Positive control on its 63 photos: distance to the planted teacher before and after distillation, and recovery of its error."""
    t, b, a = R.get(('CTRL', 'teacher')), R.get(('CTRL', 'before')), R.get(('CTRL', 'after'))
    if not (t and b and a) or not (len(t) == len(b) == len(a) == N_CTRL) or sorted(t) != sorted(b) or sorted(b) != sorted(a):
        return None
    ids = sorted(t); bt = Boot([t[i]['place'] for i in ids])
    db = np.array([b[i]['d_ref'] for i in ids]); da = np.array([a[i]['d_ref'] for i in ids])
    gain_ci = ci(bt.means(db)-bt.means(da)); ratio = float(da.mean()/db.mean())
    x = {k: np.array([v[i][PRIMARY] for i in ids]) for k, v in (('teacher', t), ('before', b), ('after', a))}
    gap = x['before'].mean()-x['teacher'].mean()
    rec = float((x['before'].mean()-x['after'].mean())/gap) if gap != 0 else float('nan')
    with np.errstate(divide='ignore', invalid='ignore'):
        rec_ci = ci((bt.means(x['before'])-bt.means(x['after']))/(bt.means(x['before'])-bt.means(x['teacher'])))
    ratio_ci = ci(bt.means(x['after'])/bt.means(x['teacher']))
    dist_ok = bool(ratio <= CTRL_KEEP and gain_ci[0] > 0)
    err_ok = bool((rec >= CTRL_REC and rec_ci[0] > 0) or (1-CTRL_RATIO <= ratio_ci[0] and ratio_ci[1] <= 1+CTRL_RATIO))
    return dict(d_before=float(db.mean()), d_after=float(da.mean()), after_over_before=ratio, gain_ci=gain_ci, distance_halved=dist_ok,
                absrel_K=dict(teacher=float(x['teacher'].mean()), before=float(x['before'].mean()), after=float(x['after'].mean())),
                recovery_of_teacher_gap=rec, recovery_ci=rec_ci, after_over_teacher_ci=ratio_ci, error_recovered=err_ok,
                bad_K_teacher=bad_frac(t, ids), passes=bool(dist_ok and err_ok))


def marks(R, ids, places, metric=PRIMARY, ctrl=None):
    bt = Boot(places)
    x = {k: np.array([v[i][metric] for i in ids]) for k, v in R.items() if k[0] != 'CTRL'}
    mean = {k: float(v.mean()) for k, v in x.items()}
    full = x[('full', 'ref')]; mf = mean[('full', 'ref')]
    aft = lambda a: x[(a, 'after')]
    wreck = {a: bool(mean[(a, 'after')] >= WRECK_RATIO*mf or bad_frac(R[(a, 'after')], ids, metric[0]) > WRECK_BAD) for a in VERDICT_ARMS}
    lr_bar = np.mean([aft(a) for a in LR], axis=0)
    ls = mean[('L-F', 'after')]-mean[('S-F', 'after')]; ls_ci = ci(bt.means(aft('L-F'))-bt.means(aft('S-F')))
    lrr = mean[('L-F', 'after')]-float(lr_bar.mean()); lrr_ci = ci(bt.means(aft('L-F'))-bt.means(lr_bar))
    rel = 1-mean[('L-F', 'after')]/mean[('L-U', 'after')]; rel_ci = ci(1-bt.means(aft('L-F'))/bt.means(aft('L-U')))
    K1 = ls_ci[1] >= 0                  # L-F within noise of S-F, or worse: the loop does no work beyond skipping
    K2 = lrr_ci[1] >= 0                 # L-F within noise of the random choices, or worse
    P1 = rel >= REL_BAR and rel_ci[0] > 0
    if ctrl is None or not ctrl['passes']:
        v = 'CONTROL FAILED'
    elif wreck['L-F'] and wreck['S-F']:
        v = 'UNINFORMATIVE'
    elif K1 or K2:
        v = 'KILL'
    elif P1:
        v = 'PASS'
    else:
        v = 'NEITHER'
    desc = {}
    for k in x:
        if k == ('full', 'ref'):
            continue
        a, st = k
        r = mean[k]/mf; r_ci = ci(bt.means(x[k])/bt.means(full))
        d = dict(mean=mean[k], over_full=r, over_full_ci=r_ci, little_loss=bool(r_ci[1] <= LITTLE_LOSS))
        if st == 'after' and (a, 'before') in x:
            b = x[(a, 'before')]
            d['recovery'] = float((b.mean()-x[k].mean())/(b.mean()-mf)) if b.mean() != mf else None
            d['recovery_ci'] = ci((bt.means(b)-bt.means(x[k]))/(bt.means(b)-bt.means(full)))
        desc[f'{a}|{st}'] = d
    extra = {}
    if ('S-U', 'after') in x and ('L-U', 'after') in x:
        extra['L-U_minus_S-U'] = [mean[('L-U', 'after')]-mean[('S-U', 'after')], ci(bt.means(aft('L-U'))-bt.means(aft('S-U')))]
    for o in ('L-C',):
        if (o, 'after') in x:
            extra[f'{o}_minus_L-F'] = [mean[(o, 'after')]-mean[('L-F', 'after')], ci(bt.means(aft(o))-bt.means(aft('L-F')))]
    extra['L-F_below_every_L-R_seed'] = bool(all(mean[('L-F', 'after')] < mean[(a, 'after')] for a in LR))
    for st in ('before',):
        if all((a, st) in x for a in ('L-F', 'S-F')):
            extra['L-F_minus_S-F_before'] = [mean[('L-F', st)]-mean[('S-F', st)], ci(bt.means(x[('L-F', st)])-bt.means(x[('S-F', st)]))]
    return dict(metric=metric, verdict=v, full=mf, wrecked_after=wreck,
                LF_minus_SF=ls, LF_minus_SF_ci=ls_ci, K1_loop_no_better_than_skip=bool(K1),
                LF_minus_meanLR=lrr, LF_minus_meanLR_ci=lrr_ci, LR_seeds={a: mean[(a, 'after')] for a in LR}, K2_within_noise_of_random=bool(K2),
                rel_LF_vs_LU=rel, rel_LF_vs_LU_ci=rel_ci, P1_beats_uniform_by_10pct=bool(P1), description=desc, extra=extra)


def main(argc: int, *argv: str) -> int:
    R0, skipped = load(argv[1])
    full = R0.get(('full', 'ref'), {})
    ids = sorted(full) if len(full) == N_HELD else None
    need = [('full', 'ref')] + [(a, s) for a in VERDICT_ARMS for s in ('before', 'after')]
    R = {k: v for k, v in R0.items() if k[0] == 'CTRL' or (ids is not None and sorted(v) == ids)}
    dropped = sorted(f'{a}|{s}' for (a, s) in set(R0)-set(R))
    if skipped or dropped:
        print(f'lines skipped (did not parse): {skipped}; arm stages dropped (incomplete): {dropped}')
    missing = [f'{a}|{s}' for (a, s) in need if (a, s) not in R]
    ctrl = control(R)
    if missing:
        print('NOT DECIDED: verdict-bearing arm stages missing or incomplete:', missing); return 2
    if '--plan' in argv:
        pl = json.load(open(argv[argv.index('--plan')+1])); tr = pl['arms']
        notdone = [a for a in VERDICT_ARMS+('CTRL',) if a not in pl.get('arms_done', []) or a not in tr]
        if notdone:
            print('NOT DECIDED: arms not finished in plan.json:', notdone); return 2
        over = {a: tr[a]['train'] for a in VERDICT_ARMS+('CTRL',) if tr[a]['train']['skipped']+tr[a]['train']['nonfinite'] > MAX_SKIP*tr[a]['train']['steps']}
        if over:
            print(f'NOT DECIDED: arms skipped more than {MAX_SKIP:.0%} of their steps: {over}'); return 2
    places = [full[i]['place'] for i in ids]
    res = {m: marks(R, ids, places, m, ctrl) for m in (PRIMARY, 'U_absrel')}
    res.update(control=ctrl, skipped_lines=skipped, dropped=dropped)
    print(PROTO)
    print(f"{'arm|stage':12s} {'AbsRel K':>9s} {'AbsRel U':>9s} {'|e| K':>7s} {'|e| U':>7s} {'bad K':>7s} {'d to full':>9s}")
    for (a, s), rows in R.items():
        if a == 'CTRL':
            continue
        n = lambda f: float(np.mean([rows[i][f] for i in ids]))
        ae = lambda c: float(np.mean([abs(rows[i][f'{c}_e']) for i in ids]))
        dr = float(np.mean([rows[i]['d_ref'] for i in ids])) if 'd_ref' in rows[ids[0]] else float('nan')
        print(f"{a+'|'+s:12s} {n('K_absrel'):9.4f} {n('U_absrel'):9.4f} {ae('K'):7.4f} {ae('U'):7.4f} {bad_frac(rows, ids):7.4f} {dr:9.4f}")
    if ctrl:
        print(f"\ncontrol (63 photos, planted teacher): distance to teacher before {ctrl['d_before']:.4f} after {ctrl['d_after']:.4f} "
              f"(after/before {ctrl['after_over_before']:.3f}, gain interval {np.round(ctrl['gain_ci'], 4).tolist()}); recovery of M' error "
              f"{ctrl['recovery_of_teacher_gap']:.3f} {np.round(ctrl['recovery_ci'], 3).tolist()}, after/M' interval {np.round(ctrl['after_over_teacher_ci'], 3).tolist()}; "
              f"M' bad K {ctrl['bad_K_teacher']:.4f}; passes={ctrl['passes']}; "
              f"AbsRel K teacher/before/after {ctrl['absrel_K']}")
    else:
        print('\ncontrol: missing or incomplete')
    r4 = lambda v: np.round(v, 4).tolist()
    for m in (PRIMARY, 'U_absrel'):
        v = res[m]
        print(f"\n[{m}] ({'PRIMARY, marks' if m == PRIMARY else 'secondary, description only'}; {PROTO})")
        print(f"  L-F - S-F {v['LF_minus_SF']:+.4f} {r4(v['LF_minus_SF_ci'])} K1={v['K1_loop_no_better_than_skip']}; "
              f"L-F - mean(L-R) {v['LF_minus_meanLR']:+.4f} {r4(v['LF_minus_meanLR_ci'])} seeds {r4(list(v['LR_seeds'].values()))} K2={v['K2_within_noise_of_random']}; "
              f"1 - L-F/L-U {v['rel_LF_vs_LU']:+.3f} {r4(v['rel_LF_vs_LU_ci'])} P1={v['P1_beats_uniform_by_10pct']}; wrecked after {v['wrecked_after']}")
        print(f"  mark on {m}: {v['verdict']}; extra {json.dumps(v['extra'])}")
    print(f"\nMARK (primary, {PRIMARY}): {res[PRIMARY]['verdict']}")
    if argc > 2 and not argv[2].startswith('--'):
        json.dump(res, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
