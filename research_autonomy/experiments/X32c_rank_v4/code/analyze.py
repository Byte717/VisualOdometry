"""X32c marks (RULES.md section 5) from records.jsonl and plan.json. CPU only. The drive-clustered interval is X32's rule (10,000 redraws of
the held-out drives, seed 20261225, percentile 95 %).
usage: python analyze.py <records.jsonl> <plan.json> [<out json>]"""
import json

import numpy as np

B_REDRAWS, SEED, N_HELD = 10_000, 20261225, 200
PROTO = ('protocol: KITTI held-out 200 photos / 21 drives of 2011-09-26; MoGe benchmark cut 750x375 (native, MoGe loader); 3600 tokens; '
         'fp32 evaluation; raw metric depth, no alignment; K = true intrinsics given, U = intrinsics unknown')
PRIMARY = 'K_absrel'
ARMS = ('C', 'A', 'D', 'E0', 'E1', 'E2')
E = ('E0', 'E1', 'E2')
WRECK_RATIO, WRECK_BAD = 3.0, 0.01
REL_BAR, LITTLE_LOSS, MAX_SKIP = 0.10, 1.10, 0.02
# reference rows (description only), same 200 photos and protocol, from X34's RESULT.md (commit a427779): no training
REFERENCE = {'X34 W-F (width pruning, Fisher allocation, no training; -24.8 % of the backbone)': 0.0881,
             'MoGe-2 ViT-B as released (104.7 M parameters)': 0.1425}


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


def decide(R, ids, places, metric=PRIMARY):
    """X32's three conditions and floor for the rank family, on the arms after distillation."""
    bt = Boot(places)
    x = {k: np.array([v[i][metric] for i in ids]) for k, v in R.items()}
    mean = {k: float(v.mean()) for k, v in x.items()}
    full, mf = x[('full', 'ref')], mean[('full', 'ref')]
    a = lambda n: x[(n, 'after')]
    ma = lambda n: mean[(n, 'after')]
    e_bar = np.mean([a(n) for n in E], axis=0)
    wreck = {n: bool(ma(n) >= WRECK_RATIO*mf or bad_frac(R[(n, 'after')], ids, metric[0]) > WRECK_BAD) for n in ARMS}
    uninformative = wreck['C'] or all(ma(n) >= WRECK_RATIO*mf for n in ('A',)+E)
    rel = 1-ma('A')/ma('C'); rel_ci = ci(1-bt.means(a('A'))/bt.means(a('C')))
    dc = ma('D')-ma('C'); dc_ci = ci(bt.means(a('D'))-bt.means(a('C')))
    ae = ma('A')-float(e_bar.mean()); ae_ci = ci(bt.means(a('A'))-bt.means(e_bar))
    de = ma('D')-float(e_bar.mean()); de_ci = ci(bt.means(a('D'))-bt.means(e_bar))
    c1 = bool(rel >= REL_BAR and rel_ci[0] > 0)
    c2 = bool(dc_ci[0] > 0)
    c3 = bool(all(ma('A') < ma(n) for n in E) and ae_ci[1] < 0)
    if uninformative:
        v = 'UNINFORMATIVE'
    elif c1 and c2 and c3:
        v = 'PASS'
    elif ae_ci[1] >= 0:
        v = 'KILL'
    else:
        v = 'NEITHER'
    desc = {}
    for k in x:
        if k == ('full', 'ref'):
            continue
        n, st = k
        r = mean[k]/mf
        d = dict(mean=mean[k], over_full=r, over_full_ci=ci(bt.means(x[k])/bt.means(full)))
        d['little_loss'] = bool(d['over_full_ci'][1] <= LITTLE_LOSS)
        if st == 'after' and (n, 'before') in x:
            b = x[(n, 'before')]
            d['recovery'] = float((b.mean()-x[k].mean())/(b.mean()-mf)) if b.mean() != mf else None
            d['recovery_ci'] = ci((bt.means(b)-bt.means(x[k]))/(bt.means(b)-bt.means(full)))
        desc[f'{n}|{st}'] = d
    owner = dict(A_beats_C_by_10pct=bool(rel >= REL_BAR), D_worse_than_C=bool(dc > 0))
    return dict(metric=metric, verdict=v, full=mf, wrecked_after=wreck, uninformative=bool(uninformative),
                rel_A_vs_C=rel, rel_A_vs_C_ci=rel_ci, c1_A_beats_C_10pct=c1, D_minus_C=dc, D_minus_C_ci=dc_ci, c2_D_worse_than_C=c2,
                A_minus_meanE=ae, A_minus_meanE_ci=ae_ci, E_seeds={n: ma(n) for n in E}, c3_A_beyond_random=c3,
                D_minus_meanE=de, D_minus_meanE_ci=de_ci, owner_literal=owner, description=desc)


def main(argc: int, *argv: str) -> int:
    R0, skipped = load(argv[1]); pl = json.load(open(argv[2])); out = argv[3] if argc > 3 else None
    full = R0.get(('full', 'ref'), {})
    ids = sorted(full) if len(full) == N_HELD else None
    R = {k: v for k, v in R0.items() if ids is not None and sorted(v) == ids}
    dropped = sorted(f'{a}|{s}' for (a, s) in set(R0)-set(R))
    if skipped or dropped:
        print(f'lines skipped (did not parse): {skipped}; arm stages dropped (incomplete): {dropped}')
    print(PROTO)
    tr = pl.get('arms', {}); done = pl.get('arms_done', [])
    res = dict(skipped_lines=skipped, dropped=dropped, verdict=None)
    if 'F' in tr:
        f = tr['F']['train']
        print(f"full-model control F (50 recipe steps from a perfect start): gate {'passes' if f['gate'] else 'FAILS (recipe harms)'}; "
              f"probe {f['probe']} (limit {pl.get('tau_full')})")
        res['F'] = dict(gate=f['gate'], probe=f['probe'])
    # the gate comes first (RULES 5): F or any arm failing its do-no-harm gate leaves the family NOT READ
    harms = [a for a in ('F',)+ARMS if a in tr and tr[a]['train']['gate'] is False]
    notdone = [a for a in ARMS if a not in done or a not in tr]
    over = [a for a in ARMS if a in tr and tr[a]['train']['gate']
            and tr[a]['train']['skipped']+tr[a]['train']['nonfinite'] > MAX_SKIP*tr[a]['train']['steps_run']]
    missing = [f'{a}|after' for a in ARMS if a in tr and tr[a]['train']['gate'] and (a, 'after') not in R]
    if harms:
        res['verdict'] = 'NOT READ: RECIPE HARMS'
        print(f'NOT READ: the do-no-harm gate failed for {harms}; no mark for the family, and failed arms\' distilled numbers are not read (RULES 5)')
    elif ids is None or ('full', 'ref') not in R or notdone or over or missing:
        res['verdict'] = 'NOT DECIDED'
        print(f'NOT DECIDED: full model incomplete, or arms not finished {notdone}, or skipped more than {MAX_SKIP:.0%} of their steps {over}, '
              f'or after-stages missing {missing}')
    if ids is not None and ('full', 'ref') in R:
        print(f"\n{'arm|stage':12s} {'AbsRel K':>9s} {'AbsRel U':>9s} {'|e| K':>7s} {'|e| U':>7s} {'bad K':>7s} {'d to full':>9s} {'cut enc':>8s} {'gate':>6s}")
        for (a, s), rows in sorted(R.items(), key=lambda kv: (kv[0][0] != 'full', ARMS.index(kv[0][0]) if kv[0][0] in ARMS else -1, kv[0][1])):
            n = lambda f: float(np.mean([rows[i][f] for i in ids]))
            ae = lambda c: float(np.mean([abs(rows[i][f'{c}_e']) for i in ids]))
            dr = float(np.mean([rows[i]['d_ref'] for i in ids])) if 'd_ref' in rows[ids[0]] else float('nan')
            cut = tr.get(a, {}).get('cut_encoder_module'); g = tr.get(a, {}).get('train', {}).get('gate')
            print(f"{a+'|'+s:12s} {n('K_absrel'):9.4f} {n('U_absrel'):9.4f} {ae('K'):7.4f} {ae('U'):7.4f} {bad_frac(rows, ids):7.4f} {dr:9.4f} "
                  f"{('-' if cut is None else f'{100*cut:.3f}%'):>8s} {str(g):>6s}")
        for k, v in REFERENCE.items():
            print(f'reference (description, AbsRel K): {k}: {v}')
        for a in ARMS+('A_iii',):
            if a in tr:
                print(f"probe {a}{' (post hoc, description only)' if a not in ARMS else ''}: {tr[a]['train']['probe']}; steps run {tr[a]['train']['steps_run']}; "
                      f"skipped {tr[a]['train']['skipped']}, non-finite {tr[a]['train']['nonfinite']}, one head {tr[a]['train']['one_head']}")
    if res['verdict'] is None:
        places = [full[i]['place'] for i in ids]
        r4 = lambda v: np.round(v, 4).tolist()
        for mtr in (PRIMARY, 'U_absrel'):
            v = decide(R, ids, places, mtr); res[mtr] = v
            print(f"\n[{mtr}] ({'PRIMARY, marks' if mtr == PRIMARY else 'secondary, description only'}; after distillation)")
            print(f"  1 - A/C {v['rel_A_vs_C']:+.3f} {r4(v['rel_A_vs_C_ci'])} cond1={v['c1_A_beats_C_10pct']}; "
                  f"D - C {v['D_minus_C']:+.4f} {r4(v['D_minus_C_ci'])} cond2={v['c2_D_worse_than_C']}; "
                  f"A - mean(E) {v['A_minus_meanE']:+.4f} {r4(v['A_minus_meanE_ci'])} seeds {r4(list(v['E_seeds'].values()))} cond3={v['c3_A_beyond_random']}")
            print(f"  D - mean(E) {v['D_minus_meanE']:+.4f} {r4(v['D_minus_meanE_ci'])}; wrecked after {v['wrecked_after']}; "
                  f"uninformative {v['uninformative']}; owner-literal {v['owner_literal']}")
            for k, d in v['description'].items():
                print(f"  {k:10s} mean {d['mean']:.4f} /full {d['over_full']:.3f} {r4(d['over_full_ci'])} little loss {d['little_loss']}"
                      + (f" recovery {d['recovery']:.3f} {r4(d['recovery_ci'])}" if 'recovery' in d and d['recovery'] is not None else ''))
            print(f"  mark on {mtr}: {v['verdict']}")
        res['verdict'] = res[PRIMARY]['verdict']
    print(f"\nMARK (primary, {PRIMARY}, after distillation): {res['verdict']}")
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
