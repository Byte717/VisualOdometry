import json, math, sys
import numpy as np

D = sys.argv[1]
SCENES = ['scene2', 'scene3', 'scene4', 'scene5', 'scene8', 'scene9', 'scene10']
CARRY = ['scene5', 'scene10']
FETCHED = ['scene2', 'scene5', 'scene10']
C = dict(scene2=.030, scene3=.280, scene4=.054, scene5=.423, scene8=.132, scene9=.111, scene10=.406)
K = 1.2533 * 1.4826


def load(f):
    return [json.loads(l) for l in open(f'{D}/{f}') if l.strip()]


def scene(i):
    return i.split('/')[0].split('_')[0]


def mad(x):
    x = np.asarray(x, float)
    return float(np.median(np.abs(x - np.median(x))))


def se(fb, block=1):
    n = len(fb)
    return K * mad(fb) / math.sqrt(n / block) if n else float('nan')


def word(per, read_min=20, two_scene=False, fetched=None):
    """per: scene -> (n, med, se). Returns word per RULES 3.3."""
    read = {s: v for s, v in per.items() if v[0] >= read_min}
    if two_scene:
        unread = [s for s in fetched if s not in read]
        tn = all(s in read and read[s][1] <= -.08 and read[s][2] <= .03 for s in CARRY)
        ag = not unread and all(abs(read[s][1]) <= .03 and read[s][2] <= .015 for s in fetched)
        tf = sum(1 for s in read if read[s][1] >= .08) >= 2
        if tn:
            return 'TOO NEAR (per-scene)'
        if ag:
            return 'AGREE (fetched scenes only)'
        return 'CANNOT SAY' + (' [TOO FAR]' if tf else '') + (f' (unread {unread})' if unread else '')
    if len(read) < 4:
        return f'CANNOT SAY (floor: {len(read)} scenes read)'
    pa = [s for s in read if read[s][2] <= .015 and abs(read[s][1]) <= .03]
    ag = len(pa) >= 5 and all(s in pa for s in CARRY)
    tn_s = [s for s in read if read[s][2] <= .03 and read[s][1] <= -.08]
    tn4 = len(tn_s) >= 4
    tn_ps = all(s in tn_s for s in CARRY)
    tf = sum(1 for s in read if read[s][1] >= .08) >= 4
    if tn4:
        return f'TOO NEAR ({len(tn_s)} scenes)'
    if tn_ps:
        return 'TOO NEAR (per-scene)'
    if ag:
        return 'AGREE'
    return f'CANNOT SAY (agree-precise {sorted(pa)}; too-near-precise {sorted(tn_s)})' + (' [TOO FAR]' if tf else '')


def ang(u, v, signed=True):
    u = np.asarray(u, float); v = np.asarray(v, float)
    c = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    if not signed:
        c = abs(c)
    return math.degrees(math.acos(max(-1., min(1., c))))


out = {}
# ---------------- C4
c4 = load('step2_c4.jsonl')
nb = load('step2_c4_neighbour.jsonl')
comp = [r for r in c4 if r.get('med') is not None]
print(f'C4: {len(comp)} of 775 compared ({len(comp)/775:.4f})')
mech_dev = max(abs(r['plant95'] - math.log(.95)) for r in comp)  # plant95 read as the move (planted - unplanted); see report
mech_ok = mech_dev < 1e-6
print(f'C4 mechanics max |plant95-ln.95| = {mech_dev:.2e} ok={mech_ok}')
meds = np.array([r['med'] for r in comp])
spread = np.array([r['p95'] - r['p5'] for r in comp])
ov = float(np.median(meds)); share01 = float(np.mean(np.abs(meds) <= .01))
print(f'C4 overall median {ov:.6f}  share|med|<=.01 {share01:.4f}  median spread {np.median(spread):.6f}  max|med| {np.max(np.abs(meds)):.6f}')
print(f'   median within {np.median([r["within"] for r in comp]):.4f} min within {min(r["within"] for r in comp):.4f}  median ray_slope {np.median([r["ray_slope"] for r in comp]):.2e} max|ray_slope| {max(abs(r["ray_slope"]) for r in comp):.2e}')
for k in ['shift_up', 'shift_down', 'shift_left', 'shift_right']:
    print(f'   {k} median {np.median([r[k] for r in comp]):.2e}', end='')
print()
c4sc = {}
for s in SCENES:
    m = np.array([r['med'] for r in comp if scene(r['id']) == s])
    sp = np.array([r['p95'] - r['p5'] for r in comp if scene(r['id']) == s])
    c4sc[s] = (len(m), float(np.median(m)), float(np.mean(np.abs(m) <= .01)), float(np.median(sp)))
    print(f'  {s:8s} n={len(m):4d} med={c4sc[s][1]:+.6f} share={c4sc[s][2]:.4f} spread={c4sc[s][3]:.6f}')
units = [math.log(4), math.log(10), math.log(1000)]
if len(comp) < .9 * 775 or not mech_ok:
    c4w = 'UNCLEAR'
elif any(abs(abs(ov) - u) <= .01 for u in units):
    c4w = 'UNIT DIFFERENCE'
elif abs(ov) >= .02 or any(abs(v[1]) >= .02 for v in c4sc.values()):
    c4w = 'MISMATCH (' + ('scale' if np.median(spread) <= .02 else 'structured, not a scale') + ')'
elif abs(ov) <= .005 and share01 >= .95 and all(abs(v[1]) <= .005 and v[2] >= .95 for v in c4sc.values()):
    c4w = 'SAME METRES'
else:
    c4w = 'UNCLEAR'
print('C4 MARK:', c4w)
print(f'C4 neighbour control: n={len(nb)} median within {np.median([r["within"] for r in nb]):.4f} (main {np.median([r["within"] for r in comp]):.4f}); median |med| {np.median([abs(r["med"]) for r in nb]):.2e}; median spread {np.median([r["p95"]-r["p5"] for r in nb]):.4f}')

# ---------------- 2a control (FB check)
ctl = [r for r in load('step2_2a_control.jsonl') if r['run'] == 'main']
fbsc = {}
for s in SCENES:
    v = [r['fb']['all'] for r in ctl if scene(r['a']) == s and r['fb']['all'] is not None]
    fbsc[s] = (len(v), float(np.median(v)) if v else float('nan'))
npass = sum(1 for s in SCENES if fbsc[s][0] >= 5 and abs(fbsc[s][1]) <= .02)
fb_pass = npass >= 5
print(f'\n2a FB check: per scene (n, median fb.all):')
for s in SCENES:
    print(f'  {s:8s} n={fbsc[s][0]:3d} med={fbsc[s][1]:+.5f}')
print(f'  scenes passing {npass}/7 -> {"PASS" if fb_pass else "FAIL"}')
# printed plant and mechanics
fbp = [r['fb_planted'] - r['fb']['all'] - math.log(.9) for r in ctl]
print(f'  fb_planted - fb.all - ln.9: max |dev| {max(abs(x) for x in fbp):.2e}')
for key in ['mech_all', 'mech_table', 'table_plant_seen_globally']:
    v = [r[key] for r in ctl]
    hit = sum(1 for x in v if x is not None and abs(x - (-.105)) <= .02)
    vv = [x for x in v if x is not None]
    print(f'  {key}: within -.105+-.02: {hit}/342 ({hit/342:.3f}); median {np.median(vv):+.4f}')

# ---------------- 2a run
run = load('step2_2a.jsonl')
main = [r for r in run if r['run'] == 'main']
# consistency of fb with control
cmap = {(r['a'], r['b']): r for r in ctl}
dfb = max(abs(r['fb'][k] - cmap[(r['a'], r['b'])]['fb'][k]) for r in main for k in ('all', 'table', 'off') if r['fb'][k] is not None and cmap[(r['a'], r['b'])]['fb'][k] is not None)
print(f'\n2a run: main {len(main)} records; max |fb run - fb control| {dfb:.2e}')
bad = [r for r in main if r['t_robot'] >= .02 and r['ln_s']['all'] is None]
print(f'  main with t_robot>=.02 but ln_s.all null: {len(bad)}; t_robot<.02 with ln_s non-null: {sum(1 for r in main if r["t_robot"]<.02 and r["ln_s"]["all"] is not None)}')


def reading(recs, sub, table_filter=None):
    per = {}
    for s in SCENES:
        rr = [r for r in recs if scene(r['a']) == s and r['t_robot'] >= .02 and r['ln_s'][sub] is not None and r['fb'][sub] is not None]
        if table_filter is not None:
            rr = [r for r in rr if table_filter(r)]
        ln = [r['ln_s'][sub] for r in rr]
        fb = [r['fb'][sub] for r in rr]
        per[s] = (len(ln), float(np.median(ln)) if ln else float('nan'), se(fb) if fb else float('nan'))
    return per


def show(name, per, extra=None):
    print(f'  {name}:')
    for s in SCENES:
        n, m, e = per[s]
        x = f' share={-m / C[s]:+.3f}' if n else ''
        print(f'    {s:8s} n={n:3d} med={m:+.4f} SE={e:.4f}{x}' + (extra[s] if extra else ''))


g = reading(main, 'all')
show('GLOBAL (ln_s.all)', g)
gw = word(g)
print('  GLOBAL word:', gw)

# table filter: median normal_world over (a) all main pairs of scene, (b) only t_robot>=.02 pairs with table value
for variant in ('all_main', 'eligible'):
    for signed in (True, False):
        medn = {}; medang = {}
        for s in SCENES:
            if variant == 'all_main':
                rr = [r for r in main if scene(r['a']) == s and r.get('normal_world') is not None]
            else:
                rr = [r for r in main if scene(r['a']) == s and r.get('normal_world') is not None and r['t_robot'] >= .02 and r['ln_s']['table'] is not None]
            medn[s] = np.median(np.array([r['normal_world'] for r in rr]), axis=0)
            medang[s] = float(np.median([ang(r['normal_world'], medn[s], signed) for r in rr]))
        filt = lambda r, medn=medn, signed=signed: r.get('normal_world') is not None and ang(r['normal_world'], medn[scene(r['a'])], signed) <= 30
        t = reading(main, 'table', filt)
        extra = {s: f' medAngle={medang[s]:.2f} medN=({medn[s][0]:+.3f},{medn[s][1]:+.3f},{medn[s][2]:+.3f})' for s in SCENES}
        tag = f'TABLE [median over {variant}, {"signed" if signed else "unsigned"} angle]'
        if variant == 'all_main' and signed:
            show(tag, t, extra); tw = word(t); tprim = t
            print('  TABLE word:', tw)
        else:
            same = all(t[s] == tprim[s] for s in SCENES)
            print(f'  {tag}: identical to primary = {same}' + ('' if same else f' -> word {word(t)}; ' + str({s: (t[s][0], round(t[s][1], 4), round(t[s][2], 4)) for s in SCENES})))
# unfiltered table for reference
tu = reading(main, 'table')
print('  TABLE without 30deg filter (reference):', {s: (tu[s][0], round(tu[s][1], 4), round(tu[s][2], 4)) for s in SCENES})
o = reading(main, 'off')
show('OFF-PLANE (description)', o)
print('  OFF word (description only):', word(o))
for rn in ('focal', 'desc'):
    rr = [r for r in run if r['run'] == rn]
    p = reading(rr, 'all')
    print(f'  {rn} run global (description):', {s: (p[s][0], round(p[s][1], 4), round(p[s][2], 4)) for s in SCENES if p[s][0]})
# number of main pairs with t_robot >= .02 per scene
print('  main pairs t_robot>=.02 per scene:', {s: sum(1 for r in main if scene(r['a']) == s and r['t_robot'] >= .02) for s in SCENES})

# ---------------- 2b
b = load('step2_2b.jsonl')
codes = {}
for r in b:
    for k, v in r['codes'].items():
        codes[k] = codes.get(k, 0) + v
print(f'\n2b: {len(b)} frames; codes seen: {dict(sorted(codes.items(), key=lambda x: int(x[0])))}')
small = [r for r in b if r['n'] < 1000 or r['ln'] is None]
print(f'  frames with n<1000 or ln null: {len(small)}')
bb = [r for r in b if r['n'] >= 1000 and r['ln'] is not None]
per2b = {}
for s in FETCHED:
    v = [r['ln'] for r in bb if scene(r['id']) == s]
    sv = [r['same_view'] for r in bb if scene(r['id']) == s and r['same_view'] is not None]
    per2b[s] = (len(v), float(np.median(v)), se(v, 5))
    print(f'  {s:8s} n={len(v):3d} med={per2b[s][1]:+.4f} SE(block5)={per2b[s][2]:.4f} same_view med={np.median(sv):+.4f} share={-per2b[s][1]/C[s]:+.3f}')
masks_ok = '180' in codes or '200' in codes
w2b = word(per2b, two_scene=True, fetched=FETCHED) if masks_ok else 'CANNOT SAY (masks)'
print('  2b word (two-scene mode; description only, not shown independent):', w2b)

# ---------------- step 2 mark
shares_scale = True
words2a = {'global': gw, 'table': tw}
if not fb_pass:
    mark = 'CANNOT SAY (2a void: FB check failed)'
else:
    tn = [k for k, w in words2a.items() if w.startswith('TOO NEAR')]
    if tn:
        mark = 'TOO NEAR via 2a ' + ', '.join(f'{k}: {words2a[k]}' for k in tn) + ' (without negative control)'
    else:
        eff = {k: ('CANNOT SAY (AGREE void: may share truth scale)' if (w.startswith('AGREE') and shares_scale) else w) for k, w in words2a.items()}
        if all(w.startswith('AGREE') for w in eff.values()):
            mark = 'AGREE'
        else:
            mark = 'CANNOT SAY'
        print('  effective 2a words:', eff)
print('\nSTEP 2 MARK (shares_scale=yes):', mark)
# with shares_scale=no, for reference
if fb_pass and not any(w.startswith('TOO NEAR') for w in words2a.values()):
    print('  (with shares_scale=no it would be:', 'AGREE' if all(w.startswith('AGREE') for w in words2a.values()) else 'CANNOT SAY', ')')
