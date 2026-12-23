import collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import lib
H = lib.half_map(); U = [lib.published(m) for m in lib.ENS]
keys = set.intersection(*map(set, U)); n = {h: dict(sorted(collections.Counter(f for f, s in {k[:2] for k in keys} if H[f, s] == h).items())) for h in ('dev', 'judge')}
C = json.load(open(HERE/'ceiling_dev.json')); S = json.load(open(HERE/'setlevel_dev.json'))
json.dump(dict(idea='error-model-4', verdict='killed', judge_looks=0, scenes=n, ceiling_dev=C['ceiling'], truthfree_setlevel_dev=S['weighted'], median_dev=S['median'], sets_worse=S['sets_worse'], local_version='not run (set-level gate failed)'), open(HERE/'result.json', 'w'), indent=1)
m = lambda r: f"{r['new']:.4f} | {r['gain_pct']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"
g = lambda r: f"{r['gain_pct']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"
rows = '\n'.join(f"| {f} | {n['dev'][f]} / {n['judge'][f]} | {r['base']:.4f} | {g(C['ceiling']['families'][f])} | {g(r)} | {g(S['median']['families'][f])} |" for f, r in S['weighted']['families'].items())
(HERE/'RESULT.md').write_text(f"""# error-model-4: truth-free local weights. KILLED at the set-level step (dev half)

**Question.** Can weights estimated from member-to-member differences (no truth) beat equal weights?

**Method.** Published per-image e of the four members, U regime, seven sets. Ensemble e = mean of member e. Step 0: exact convex weights per set fitted with truth (linear program on the scoring metric). Step 1: per set, solve v_i + v_j = Var(e_i - e_j) by non-negative least squares on dev scenes, weights 1/(v_i + t), t = median of all v ({S['t']:.5f}).

**Dev half, macro over sets** (equal weights = {S['weighted']['macro']['base']:.4f}, {S['weighted']['macro']['scenes']} scenes)

| | macro abs e | gain %, 95% scene bootstrap |
|---|---:|---:|
| Hindsight set-level ceiling (uses truth) | {m(C['ceiling']['macro'])} |
| Truth-free set-level weights | {m(S['weighted']['macro'])} |
| Member median | {m(S['median']['macro'])} |

| Set | scenes dev / judge | equal (dev) | ceiling gain % | truth-free gain % | median gain % |
|---|---:|---:|---:|---:|---:|
{rows}

**Verdict.** The ceiling passes (13.1% on dev, bar 8%), so there is something to gain at set level. Truth-free weights recover none of it: {S['weighted']['macro']['gain_pct']:+.1f}% against a 4% bar, interval includes 0, and {len(S['sets_worse'])} of 7 sets get worse (limit 2): {', '.join(S['sets_worse'])}. All three kill conditions fire, by a wide margin, so the judge half was not scored and the local nearest-neighbour version was not run.

**Caveats.**
- Judge half not looked at; no PLAN.md was needed. The result is a dev-half result.
- v was estimated and scored on the same dev scenes (no truth used). The idea asks for estimation on one half and scoring on the other; this in-sample version was run only as the dev step.
- Published runs give per-image median errors only. e_i - e_j stands in for the pixelwise difference, and the mean of member e stands in for the pixel-level ensemble.
- The ceiling is fitted in hindsight on few scenes for ETH3D (6), HAMMER (4) and DIODE (10), so it is optimistic.
- A likely reason, not tested: variances carry no information on member bias, and member errors are correlated, against the independence model. DDAD hindsight puts 0.9 on MetricAnything; the truth-free rule gives it 0.32.
- Only this weight rule was tried. All sets are exposed.
""")
print((HERE/'RESULT.md').read_text()); print(n)
