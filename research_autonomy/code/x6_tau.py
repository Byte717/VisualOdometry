"""Claim 1: the ruler error tau, measured once. Rules: experiments/X6_claim1/PROTOCOL.md, section 5 (D59). Open choices and the file format: NOTES_tau.md there.
usage: python x6_tau.py cells <root> <work dir> <mask dir|none> <cells dir>    after "cut" and "truth" of x6_truth.py; both sets share one cells dir; run again after a crash: only missing photos are made
       python x6_tau.py tau <cells dir> <out json> [known failure ...]         ONE look at both sets, refuses to overwrite. A known failure is a listed scene with broken files
       python x6_tau.py selftest                                               made-up data with known answers, then faults put in one at a time
Per cell of a photo's grid x6_truth.py gives the change of ln depth and the distance. Cells -> photo (median) -> scene (mean) -> place (mean of squares) -> set (places equal)."""
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import sys
import tempfile
import types

import numpy as np
from scipy.stats import chi2, norm

LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../experiments/X6_claim1/groups/ruler_places.csv')
COUNT = {('trucks', 'bound'): (125, 26), ('trucks', 'printed beside'): (40, 40), ('wanderland', 'bound'): (40, 26)}      # scenes and places named in section 5
PHOTOS = {'wanderland': 3, 'trucks': 2}; NAME = {'wanderland': 'Wanderland', 'trucks': 'TruckScenes'}                    # photos per scene; names in x6_score.py
BANDS = {'wanderland': (.5, 1, 2, 4, 8, 16, 30), 'trucks': (2, 5, 10, 20, 40, 80)}                                       # must equal BANDS of x6_truth.py
ROOF, LENT = 40, (20, 40)                      # part (c) is read up to here; the band that lends its value to 40-80 m
CELLS = 20                                     # fewest cells for a median (not in the plan)
FEW, STOP, CUT, NORUN = 10, 20, .03, .025      # places for a band; places for a run; tau_place that cuts a band; tau_total that stops the run
SEED, DRAWS = 0, 2000
COLS = ('a', 'b', 'c', 'c_far', 'a_old')
READ = {'wanderland': [('a', 'b')], 'trucks': [('a', 'b', 'c'), ('a', 'b', 'c_far')]}      # trucks: two readings of (c) over the whole range, the larger tau counts


def need(ok, why):
    if not ok:
        raise SystemExit('STOP, no tau: '+why)


# ---- one photo
def inside(d, bands):
    return np.isfinite(d) & np.any([(d >= lo) & (d < hi) for lo, hi in bands], 0)


def middle(x):
    x = x[~np.isnan(x)] if len(x) else x; return float(np.median(x)) if len(x) >= CELLS else np.nan


def pull(x):
    """(a) How far changed or emptied cells could pull the median if all were wrong the same way, when the other cells scatter by 10%. No limit once half of the cells changed."""
    kept = (x == 0).mean(); return .1*norm.ppf(.5/kept) if kept > .5 else np.inf


def photo(o, bands):
    """One photo's values (COLS) over some distance bands. nan = no value, inf = no limit."""
    v = dict.fromkeys(COLS, np.nan); at = lambda n, b: o[n][0][inside(o[n][1], b)]; near, far = [b for b in bands if b[1] <= ROOF], [b for b in bands if b[1] > ROOF]
    x = at('a', bands); v['a'] = pull(x) if len(x) >= CELLS else np.nan; v['a_old'] = middle(x)
    if 'b' in o:
        v['b'] = middle(at('b', bands))
    if 'c' in o:
        v['c'] = middle(at('c', near or [LENT]*bool(far))); y = at('c', near); n = inside(o['a'][1], far).sum()    # reading 1: roof cells up to 40 m, of these bands only. 40-80 m alone takes the 20-40 m value
        if n >= CELLS:                                                                                             # reading 2: each true cell beyond 40 m enters with the 20-40 m value; no such value, no (c)
            lent = middle(at('c', [LENT])); y = np.r_[y, np.full(n, lent)] if lent == lent else y[:0]
        v['c_far'] = middle(y)
    return [v[c] for c in COLS]


# ---- places, value, bounds
def avg(A):
    """Mean over the first axis without the missing ones; nan if all are missing."""
    n = (~np.isnan(A)).sum(0); return np.where(n > 0, np.where(np.isnan(A), 0, A).sum(0)/np.maximum(n, 1), np.nan)


def tau(A, place):
    """A = scenes x parts. Returns n and, for total and place, the value, the two bounds and tau. Anything that cannot be read stays nan or inf."""
    M, Q = (np.array([avg(B[place == p]) for p in np.unique(place)]).reshape(-1, A.shape[1]) for B in (A, A*A)); have = ~np.isnan(M); k = have.any(1); M, Q, have = M[k], Q[k], have[k]
    n = int(have.sum(0).min()); u = len(M)
    if n < 1:
        return dict(n=n, value=np.full(2, np.nan), bounds=np.full((2, 2), np.nan), tau=np.full(2, np.nan))
    W = np.vstack([np.ones(u), np.random.default_rng(SEED).multinomial(u, np.full(u, 1/u), DRAWS)])            # how often each place counts; row 0 is the data as it is
    with np.errstate(all='ignore'):
        m, q = (W @ np.where(have, X, 0)/(W @ have) for X in (M, Q)); V = np.stack([q.sum(1), (q-m*m).sum(1)]); V = np.sqrt(np.where(V < 1e-12, 0, V)); v = V[:, 0]
        b = np.array([v*v/np.quantile(V[:, 1:], .05, axis=1)*np.divide(n, n-1), v*np.sqrt(n/chi2.ppf(.05, [n, n-1]))])       # one place: a value, no bound
    return dict(n=n, value=v, bounds=b, tau=b.max(0))


def num(x):
    return float(x) if np.isfinite(x) else None


def look(P, w, bands, kind, bound=True):
    """All numbers of these photos over these bands. w: scene -> dict(place, area, use). Second return: place -> mean square per column."""
    S = np.array([p['scene'] for p in P]); V = np.array([photo(p['parts'], bands) for p in P]).reshape(-1, len(COLS)); u = np.unique(S); A = np.array([avg(V[S == s]) for s in u]).reshape(-1, len(COLS))
    pl = np.array([w[s]['place'] for s in u]); Q = {p: avg(A[pl == p]**2) for p in np.unique(pl).tolist()}; T = [tau(A[:, [COLS.index(c) for c in r]], pl) for r in READ[kind]]; both = lambda T, k: np.max([t[k] for t in T], 0); q = np.array(list(Q.values())).reshape(-1, len(COLS))
    o = dict(photos=len(P), scenes=len(u), n=min(t['n'] for t in T), parts={c: dict(places=int((~np.isnan(q[:, i])).sum()), value=num(np.sqrt(avg(q)[i]))) for i, c in enumerate(COLS) if c in sum(READ[kind], ('a_old',))}, **{f'value_{k}': num(x) for k, x in zip(('total', 'place'), both(T, 'value'))})
    if bound:
        o.update({f'tau_{k}': num(x) for k, x in zip(('total', 'place'), both(T, 'tau'))}, readings=[dict(parts=r, n=t['n'], value=[num(x) for x in t['value']], redraw_bound=[num(x) for x in t['bounds'][0]], chi2_bound=[num(x) for x in t['bounds'][1]]) for r, t in zip(READ[kind], T)])
        o['with_old_a'] = {f'tau_{k}': num(x) for k, x in zip(('total', 'place'), both([tau(A[:, [COLS.index('a_old' if c == 'a' else c) for c in r]], pl) for r in READ[kind]], 'tau'))}
    return o, Q


# ---- section 5 for one set
def rule(P, W, kind):
    w = {s: x for (k, s), x in W.items() if k == kind}; B = list(zip(BANDS[kind], BANDS[kind][1:])); name = lambda b: f'{b[0]:g}-{b[1]:g}'; mine = [p for p in P if p['set'] == kind]
    inb, beside = ([p for p in mine if p['ok'] and w[p['scene']]['use'] == u] for u in ('bound', 'printed beside')); whole, Q0 = look(inb, w, B, kind); bands = {name(b): look(inb, w, [b], kind)[0] for b in B}
    passed = lambda t: t['n'] >= FEW and t['tau_place'] is not None and t['tau_place'] <= CUT; keep = [b for b in B if passed(bands[name(b)])]; rest, Q = look(inb, w, keep, kind) if keep else (None, Q0)      # one round of cutting, never a second
    why = [f"only {whole['n']} places over the whole range, the minimum is {STOP}"]*(whole['n'] < STOP)
    if not keep:
        why.append('no band is left')
    else:
        why += [f"only {rest['n']} places after the cut, the minimum is {STOP}"]*(rest['n'] < STOP); t = rest['tau_total']
        if t is None or rest['tau_place'] is None:
            why.append('a bound cannot be read')
        if t is not None and t > NORUN:
            why.append(f'tau_total {t:.5f} is above {NORUN}: ask the owner before anything else')
    use = keep or B; col = {c: COLS.index(c) for c in COLS}; size = lambda q: max(np.nansum(q[[col[c] for c in r]]) for r in READ[kind]); big = sorted(Q, key=lambda p: -size(Q[p]))[:3]; go = {}
    [go.setdefault(w[p['scene']]['place'], {}).setdefault(p['scene'], p['speed']) for p in mine]; none = {}
    for p in sorted({x['place'] for x in w.values() if x['use'] == 'bound'}):
        gone = [c for c in COLS[:4] if c in sum(READ[kind], ()) and (p not in Q or np.isnan(Q[p][col[c]]))]; v = [s for s in go.get(p, {}).values() if s == s]
        if gone:
            none[p] = dict(parts=gone, speed=float(np.mean(v)) if v else None)
    half = {n: [p['photo'] for p in inb if np.isinf(photo(p['parts'], b)[0])] for n, b in (('whole range', B), ('after cut', use), *((name(b), [b]) for b in B))}
    o = dict(tau_total=rest and rest['tau_total'], tau_place=rest and rest['tau_place'], n=rest['n'] if rest else 0, bands_cut=[name(b) for b in B if b not in keep], no_run=why, after_cut=rest, whole=whole, bands=bands)
    o['beside'] = dict(motorway_after_cut=look(beside, w, use, kind)[0], motorway_whole=look(beside, w, B, kind)[0], areas={a: look([p for p in inb if w[p['scene']]['area'] == a], w, use, kind, False)[0] for a in sorted({x['area'] for x in w.values() if x['use'] == 'bound'}) if a},
                       largest_places=[(p, 'no limit' if np.isinf(size(Q[p])) else float(np.sqrt(size(Q[p])))) for p in big], places_without_a_value=none, photos_without_truth=[p['photo'] for p in mine if not p['ok']],
                       photos_half_changed={n: x for n, x in half.items() if x}, c_beyond_40_m=beyond(inb, w) if kind == 'trucks' else None)
    return o


def beyond(P, w):
    """Part (c) beyond 40 m, places equal, in no bound: its value, the share of true cells that lie there, roof cells there per true cell there."""
    X = []; F = [(ROOF, BANDS['trucks'][-1])]
    for p in P:
        a, c = p['parts']['a'], p['parts'].get('c', np.zeros((2, 0))); f = inside(a[1], F).sum(); x = c[0][inside(c[1], F)]; X.append([middle(x), f/max(np.isfinite(a[1]).sum(), 1), len(x)/f if f else np.nan])
    S = [p['scene'] for p in P]; A = {s: avg(np.array([x for x, t in zip(X, S) if t == s])) for s in dict.fromkeys(S)}; G = [np.array([A[s] for s in A if w[s]['place'] == p]) for p in sorted({w[s]['place'] for s in A})]
    if not G:
        return None
    q = avg(np.array([avg(np.c_[g[:, 0]**2, g[:, 1:]]) for g in G])); return dict(value=num(np.sqrt(q[0])), places=sum(bool((~np.isnan(g[:, 0])).any()) for g in G), share_of_true_cells=num(q[1]), roof_cells_per_true_cell=num(q[2]))


def verdict(R):
    why = [f'{NAME[k]}: {x}' for k in R for x in R[k]['no_run']]; return 'NO RUN' if why else 'RUN ALLOWED', why


def slots(R):
    """For the slots file of x6_score.py. With NO RUN every tau is left empty in both sets, so x6_score.py stops; the measured numbers stay under "sets"."""
    go = verdict(R)[0] == 'RUN ALLOWED'; T = ('tau_total', 'tau_place')
    return {NAME[k]: dict({t: r[t] if go else None for t in T}, cut_bands=r['bands_cut'], **({f'motorway_{t}': r['beside']['motorway_after_cut'][t] if go else None for t in T} if k == 'trucks' else {})) for k, r in R.items()}


# ---- reading, with every reason to stop
def places(path=LIST, count=COUNT):
    W, R = {}, list(csv.DictReader(open(path)))
    for r in R:
        W[r['set'], r['scene']] = {k: r[k] for k in ('place', 'area', 'use')}
    need(len(W) == len(R), 'a scene is in the place list twice'); of = lambda i: {(k, x['use']) + ((x['place'],) if i else (s,)) for (k, s), x in W.items()}
    need({k: tuple(sum(y[:2] == k for y in of(i)) for i in (0, 1)) for k in {y[:2] for y in of(0)}} == count, 'scenes or places in the list differ from section 5'); need(len({(k, x['place'], x['use']) for (k, _), x in W.items()}) == len({(k, x['place']) for (k, _), x in W.items()}), 'a place is both in the bound and beside')
    return W


def load(folder):
    P = []
    for f in sorted(glob.glob(f'{folder}/*.npz')):
        with np.load(f) as z:
            p = dict({k: z[k].item() for k in ('photo', 'set', 'scene', 'ok', 'speed', 'masks', 'code', 'note')}, parts={k: z[k] for k in 'abc' if k in z})
        need(f'{folder}/{p["photo"]}.npz' == f, f'{f} holds another photo'); P.append(p)
    return P


def check(P, W, known=()):
    lost = sorted({p['scene'] for p in P if (p['set'], p['scene']) not in W}); need(not lost, f'not in the place list: {lost}'); need(len({p['photo'] for p in P}) == len(P), 'a photo is there twice'); need(len({(p['code'], p['masks']) for p in P if p['ok']}) <= 1, 'photos were measured with two versions of x6_truth.py, or only some with masks')
    for p in P:
        o = p['parts']; need(not p['ok'] or 'a' in o and ('c' not in o or p['set'] == 'trucks'), f"{p['photo']}: wrong parts {sorted(o)}")
        for k, (x, d) in o.items():
            need(not np.isinf(x).any() and not (np.isfinite(x) & ~np.isfinite(d)).any(), f"{p['photo']}: a change of ({k}) without a distance, or without a limit")
    have = {k: sum((p['set'], p['scene']) == k for p in P) for k in W}; more = [s for (k, s), n in have.items() if n > PHOTOS[k]]; need(not more, f'too many photos: {more}')
    short = {s: f'{n} of {PHOTOS[k]} photos' for (k, s), n in have.items() if n < PHOTOS[k]}; odd = sorted(set(known)-set(short)); need(not odd, f'named as known failures, but complete or not in the place list: {odd}')
    open_ = sorted(set(short)-set(known)); need(not open_, f'{len(open_)} listed scenes are missing or lack photos, and were not named as known failures: {open_}'); return short


# ---- the two steps
def geometry():
    """The only place that touches x6_truth.py. Needed from it: rows_of(jsonl) -> list of dicts; parts(photo row, root, work, masks) -> ({'a': (change, distance), 'b': ..., 'c': ...}, notes), arrays of one value per cell, metres.
    (a): change 0 = the strict filter keeps the point, nan with a distance = it empties the cell. (b), (c): nan = the cell cannot be compared. A part that cannot be made is absent."""
    import x6_truth as g; need({k: tuple(v) for k, v in g.BANDS.items()} == BANDS, 'the distance bands differ from x6_truth.py'); return g


def cells(root, work, masks, out, g=None, W=None):
    g, W = g or geometry(), W or places(); R = g.rows_of(f'{work}/photos.jsonl'); ok = {q['id']: bool(q['ok']) for q in g.rows_of(f'{work}/truth.jsonl')}; code = hashlib.sha256(open(g.__file__, 'rb').read()).hexdigest(); os.makedirs(out, exist_ok=True); bad, old = [], 0
    lost = sorted({r['scene'] for r in R if (r['set'], r['scene']) not in W}); need(not lost, f'not in the place list, nothing was opened: {lost}'); need({r['id'] for r in R} <= ok.keys(), 'photos without a line in truth.jsonl: run "truth" first')
    for r in R:
        f = f"{out}/{r['id']}.npz"; o, q = {}, {}
        if os.path.exists(f):
            old += 1; continue
        if ok[r['id']]:
            try:
                o, q = g.parts(r, root, work, masks)
            except Exception as x:             # said, kept out, and "tau" stops on it until the scene is named
                bad.append(r['id']); print('FAILED', r['id'], repr(x), flush=True); continue
        a, b = (r['poses'][0], r['poses'][-1]) if 'poses' in r else ((0, 0, 0), (1, np.nan, 0))
        with open(f+'.part', 'wb') as h:
            np.savez_compressed(h, photo=r['id'], set=r['set'], scene=r['scene'], ok=ok[r['id']], speed=float(np.hypot(b[1]-a[1], b[2]-a[2])/(b[0]-a[0])*1e6), masks=masks != 'none', code=code, note=json.dumps(q, default=float), **{k: np.stack([np.ravel(x) for x in v]).astype(float) for k, v in o.items()})
        os.replace(f+'.part', f); print('done', r['id'], flush=True)
    print(f'{len(R)} photos: {len(R)-old-len(bad)} made now, {old} were there already, {len(bad)} failed {bad}'); return int(bool(bad))


def run(folder, out, *known, W=None):
    need(not os.path.exists(out), f'{out} exists, the ruler error is measured once'); W = W or places(); P = load(folder); short = check(P, W, known); R = {k: rule(P, W, k) for k in PHOTOS}; v, why = verdict(R)
    o = dict(verdict=v, why=why, slots=slots(R), known_failures=short, masks=any(p['masks'] for p in P), seed=SEED, draws=DRAWS, sets=R, notes={p['photo']: p['note'] for p in P})
    o['sha256'] = {os.path.basename(f): hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in (__file__, LIST, *sorted(glob.glob(f'{folder}/*.npz')))}; o['sha256']['x6_truth.py that made the cells'] = sorted({p['code'] for p in P})
    with open(out, 'x') as f:                  # written first, shown after
        json.dump(o, f, indent=1)
    show(o)


def show(o):
    up = lambda x: 'cannot be read' if x is None else '%.4f' % (np.ceil(round(x*1e4, 6))/1e4); f = lambda x: '-' if x is None else x if isinstance(x, str) else '%.4f' % x      # tau is rounded up
    parts = lambda t: ' '.join(f"({c}) {f(x['value'])} n {x['places']}" for c, x in t['parts'].items()); plain = lambda t: f"{t['scenes']:3d} scenes, value total {f(t['value_total'])} place {f(t['value_place'])} | {parts(t)}"
    for k, r in o['sets'].items():
        b = r['beside']; print(f"\n{NAME[k]}: tau_total {up(r['tau_total'])}, tau_place {up(r['tau_place'])}, n = {r['n']} places, bands cut: {', '.join(r['bands_cut']) or 'none'}"+(f" (for x6_truth.py: cut={','.join(r['bands_cut'])})" if r['bands_cut'] else '')); [print('  no run:', x) for x in r['no_run']]
        for n, t in (('after cut', r['after_cut']), ('whole range', r['whole']), *r['bands'].items()):
            if t:
                print(f"  {n:12s} tau total {up(t['tau_total'])} place {up(t['tau_place'])} | {plain(t)}")
        print('  Printed beside, in no bound:'); t = r['after_cut'] or r['whole']; print(f"    with (a) as first written (a_old): tau total {up(t['with_old_a']['tau_total'])} place {up(t['with_old_a']['tau_place'])}")
        for n, t in (('motorway, after cut', b['motorway_after_cut']), ('motorway, whole', b['motorway_whole']), *b['areas'].items()):
            if t['scenes']:
                print(f'    {n:20s} {plain(t)}'+(f" | upper bound, for the motorway rows only: total {up(t['tau_total'])} place {up(t['tau_place'])}" if 'tau_total' in t else ''))
        if b['c_beyond_40_m']:
            c = b['c_beyond_40_m']; print(f"    (c) beyond 40 m: {f(c['value'])}, {c['places']} places; {f(c['share_of_true_cells'])} of the true cells lie there; {f(c['roof_cells_per_true_cell'])} roof cells per true cell there. No second laser checks the truth there")
        print('    three largest places:', ', '.join(f'{p} {f(x)}' for p, x in b['largest_places']) or 'none'); print('    places without a value:', ', '.join(f"{p} ({' '.join(x['parts'])}; {'speed not known' if x['speed'] is None else '%.1f m/s' % x['speed']})" for p, x in b['places_without_a_value'].items()) or 'none')
        print('    photos without enough truth:', ', '.join(b['photos_without_truth']) or 'none'); print('    photos with half of their cells or more changed by the strict filter, so (a) has no limit:', '; '.join(f"{n}: {', '.join(x)}" for n, x in b['photos_half_changed'].items()) or 'none')
    print('\nKnown failures:', ', '.join(f'{s} ({x})' for s, x in o['known_failures'].items()) or 'none'); print('Masks used:', 'yes' if o['masks'] else 'NO'); print(f"\n{o['verdict']}"+''.join('\n  '+x for x in o['why'])+'\n  So every tau in "slots" is left empty, for both sets.'*bool(o['why']))


# ---- made-up cases with answers worked out by hand
def grid(*rows):
    """(change, metres, how many cells) ... -> 2 x cells."""
    return np.concatenate([np.tile([[float(x)], [float(d)]], n) for x, d, n in rows], 1)


def shot(place, b, a=((0, 15, 100),), c=((0, 15, 100),), kind='trucks', scene=None, i=0, **k):
    """A made-up photo. b: a number (change in all 100 cells at 15 m) or rows for grid; None = no such part."""
    o = {n: grid(*x) for n, x in dict(a=a, b=((b, 15, 100),) if isinstance(b, float) else b, c=c if kind == 'trucks' else None).items() if x is not None}
    return dict(dict(photo=f'{scene or place}_{i}', set=kind, scene=scene or place, ok=True, speed=np.nan, masks=True, code='x', note='', parts=o), **k)


def listing(P, use='bound', **place):
    return {(p['set'], p['scene']): dict(place=place.get(p['scene'], p['scene']), area='', use=use) for p in P}


def checks():
    near = lambda x, y, e=1e-6: x is not None and np.allclose(x, y, atol=e, rtol=0); S = lambda i: (-1)**i; N = [f'p{i:02d}' for i in range(26)]; x_ = np.nan; empty = lambda n: ((x_, 15, n), (0, 15, 120-n))
    # (a): 20 of 120 cells changed: .5 / (5/6) = .6, z = .25335, so .0253. The same if they are emptied. 59 of 120: .5 / (61/120) = .98361, z = 2.1347. Half: no limit. All emptied: no limit, not "missing". The old form stays 0
    v = lambda *a: photo(dict(a=grid(*a)), [(10, 20)]); assert near(v(*empty(20))[0], .025335) and near(v((.3, 15, 7), *empty(13)[:1], (0, 15, 100))[0], .025335) and near(v(*empty(59))[0], .213468) and v(*empty(60))[0] == np.inf == v((x_, 15, 120))[0]; assert v(*empty(20))[4] == 0
    assert np.isnan(v((0, 15, 19))[0]) and v((0, 15, 20))[0] == 0 and np.isnan(v((0, 15, 100), (0, 25, 9))[2]) and near(v((0, 15, 100), (x_, 25, 99))[0], 0)          # under 20 cells no value; cells of other bands do not count
    # median over cells (.01, not the mean), mean over photos, squares inside a place, places equal. p: scenes .01 (photos .00 and .02) and .03; q: .02. Total: ((.0001 + .0009)/2 + .0004)/2 = .00045. Place means are .02 and .02: .00045 - .0004 = .00005
    assert near(photo(dict(a=grid((0, 3, 50)), b=grid((.01, 3, 60), (.5, 3, 40))), [(2, 4)])[1], .01)
    P = [shot('p', .0, kind='wanderland', scene='s1'), shot('p', .02, kind='wanderland', scene='s1', i=1), shot('p', .03, kind='wanderland', scene='s2'), shot('q', .02, kind='wanderland', scene='s3')]; w = dict(s1=dict(place='p'), s2=dict(place='p'), s3=dict(place='q'))
    o, _ = look(P, w, [(8, 16)], 'wanderland'); assert o['n'] == 2 and near(o['value_total'], .00045**.5) and near(o['value_place'], .00005**.5) and o['parts']['a']['places'] == 2
    # a second part of .01 everywhere: + .0001 in the total, nothing around the average
    t = tau(np.array([[.01, .0], [.01, .02], [.01, .03], [.01, .01]]), np.array(list('abcd'))); assert near(t['value'], [(.0001+.00035)**.5, (.00035-.015**2)**.5])
    # bound 1: places .01, .01, .04: value^2 = .0006. Only the first two are drawn in 8 of 27 draws, so the 5% point is .01: .0006/.01 x 3/2 = .09. Bound 2: .024495 x root(3/.35185) = .07153
    t = tau(np.array([[.01], [.01], [.04]]), np.array(list('abc'))); assert near(t['bounds'][:, 0], [.09, .071526], 1e-5) and near(t['tau'][0], .09) and not np.isfinite(t['tau'][1])       # around the average the 5% point is 0: cannot be read
    # bound 2, 26 places, half .03 and half .01: total root(.0005), place .01; chi-square 5% points 15.379 (26) and 14.611 (25). The plan's 1.30 and 1.33. Bound 1 for the place: 5% point is 8 of 26, .01 x 1.04 / .92308
    t = tau(np.array([[.02+.01*S(i)] for i in range(26)]), np.array(N)); assert near(t['tau'], [.0223607*1.300231, .01*1.333953], 1e-6) and [round(float(x), 2) for x in t['tau']/t['value']] == [1.3, 1.33] and near(t['bounds'][0, 1], .01*1.04/.923077, 1e-5)
    # scenes inside a place are no units: 30 scenes of .03 at one place, 25 places of .01: value^2 = (.0009 + 25 x .0001)/26
    t = tau(np.array([[.03]]*30+[[.01]]*25), np.array(['z']*30+N[:25])); assert t['n'] == 26 and near(t['value'][0], (.0034/26)**.5)
    # .025 rule, 26 places, b = +-s, tau_total = 1.300231 s: .0192 gives .02496, .0193 gives .02509. No rounding helps
    R = lambda s, k='trucks', **q: (lambda P: rule(P, listing(P), k))([shot(p, s*S(i), kind=k, **q) for i, p in enumerate(N)]); ok, no = R(.0192), R(.0193); assert near(ok['tau_total'], .024964, 1e-5) and ok['no_run'] == [] and 'above 0.025' in no['no_run'][0] and near(ok['tau_place'], .0192*1.333953, 1e-6)
    foot = R(.0192, 'wanderland'); assert foot['no_run'] == [] and verdict(dict(trucks=ok, wanderland=foot))[0] == 'RUN ALLOWED' and verdict(dict(trucks=no, wanderland=foot))[0] == verdict(dict(trucks=ok, wanderland=R(.0193, 'wanderland')))[0] == 'NO RUN'
    # NO RUN in one set leaves every tau slot of both sets empty, also when both tau can be read
    full = slots(dict(trucks=ok, wanderland=foot)); assert full == dict(TruckScenes=dict(tau_total=ok['tau_total'], tau_place=ok['tau_place'], cut_bands=ok['bands_cut'], motorway_tau_total=None, motorway_tau_place=None), Wanderland=dict(tau_total=foot['tau_total'], tau_place=foot['tau_place'], cut_bands=foot['bands_cut'])) and near(full['Wanderland']['tau_total'], .024964, 1e-5)
    empty_ = {k: {t: x if t == 'cut_bands' else None for t, x in v.items()} for k, v in full.items()}; assert slots(dict(trucks=no, wanderland=foot)) == slots(dict(trucks=ok, wanderland=R(.0193, 'wanderland'))) == empty_
    # new (a) fills the slot, the old one is only printed: root(.025335^2 + .005^2) = .025824; old: .005
    o = R(.005, a=empty(20)); assert near(o['tau_total'], .025824*1.300231, 2e-6) and o['no_run'] and near(o['after_cut']['with_old_a']['tau_total'], .005*1.300231, 1e-6) and near(o['tau_place'], .005*1.333953, 1e-6) and near(R(.005, 'wanderland', a=empty(20))['tau_total'], o['tau_total'])
    # what cannot be read never passes: one photo half changed; one part nowhere; nothing changed at all
    P = [shot(p, .005*S(i), a=empty(60 if i == 3 else 0)) for i, p in enumerate(N)]; o = rule(P, listing(P), 'trucks'); assert o['tau_total'] is None and o['no_run'] and '10-20' in o['bands_cut'] and o['whole']['tau_total'] is None and o['beside']['photos_half_changed'] == {n: ['p03_0'] for n in ('whole range', 'after cut', '10-20')} and o['beside']['largest_places'][0] == ('p03', 'no limit')
    o = R(.0); assert o['tau_total'] is None and o['no_run'] and o['bands_cut'] == list(o['bands']); P = [shot(p, None) for p in N]; o = rule(P, listing(P), 'trucks'); assert o['tau_total'] is None and o['whole']['n'] == 0 and len(o['no_run']) == 2
    # every band can be read, all bands together cannot: at one place 19 emptied cells in each of four bands (too few to be read there) against 40 good ones
    D = (3, 7, 15, 30, 50); P = [shot(p, tuple((.005*S(i), d, 100) for d in D), a=tuple((x_, d, 19) if i == 3 and d != 15 else (0, d, 40) for d in D), c=tuple((0, d, 60) for d in D[:4])) for i, p in enumerate(N)]; o = rule(P, listing(P), 'trucks'); assert o['bands_cut'] == [] and o['tau_total'] is None and o['no_run'] == ['a bound cannot be read'] and list(o['beside']['photos_half_changed']) == ['whole range', 'after cut']
    # n = fewest places behind any part: (b) at 20 places is enough, at 19 not. Lost places are named with their speed
    for k in (20, 19):
        P = [shot(p, .01*S(i) if i < k else None, speed=float(i)) for i, p in enumerate(N)]; o = rule(P, listing(P), 'trucks'); assert o['whole']['n'] == o['n'] == k and bool(o['no_run']) == (k == 19); assert o['beside']['places_without_a_value']['p25'] == dict(parts=['b'], speed=25.) and len(o['beside']['places_without_a_value']) == 26-k
    o = rule(P[:25], listing(P), 'trucks'); assert o['beside']['places_without_a_value']['p25'] == dict(parts=['a', 'b', 'c', 'c_far'], speed=None)
    # bands, cut once. 2-5 m: +-.05 in 500 cells rules the whole range (tau_total .0650) and is cut; 5-10 m: 1.333953 x .0225 = .03001, cut; 10-20 m: x .0224 = .02988, stays; 20-40 m: 9 places, cut; 40-80 m: 10 places, stays. After the cut: +-.01 at 10 places (300 cells at 50 m), +-.0224 at 16
    def far(i, k10=10):
        r = [(.05, 3, 500), (.0225, 7, 20), (.0224, 15, 20)]+[(.01, 30, 20)]*(i < 9)+[(.01, 50, 300)]*(i < k10); f = lambda s: tuple((x*s, d, n) for x, d, n in r); return dict(b=f(S(i)), a=f(0), c=tuple((0, d, 60) for d in (3, 7, 15, 30)))
    P = [shot(p, **far(i)) for i, p in enumerate(N)]; o = rule(P, listing(P), 'trucks'); assert o['bands_cut'] == ['2-5', '5-10', '20-40'] and near(o['whole']['tau_total'], .05*1.300231, 1e-6) and o['bands']['20-40']['n'] == 9 and o['bands']['40-80']['n'] == 10
    assert near(o['bands']['5-10']['tau_place'], .030014, 1e-6) and near(o['bands']['10-20']['tau_place'], .029881, 1e-6) and near(o['after_cut']['value_total'], ((10*.01**2+16*.0224**2)/26)**.5) and near(o['tau_total'], o['after_cut']['value_total']*1.300231, 1e-6); P = [shot(p, **far(i, 9)) for i, p in enumerate(N)]; assert '40-80' in rule(P, listing(P), 'trucks')['bands_cut']
    # enough places before the cut (10-20 m holds all 26), under 20 after it
    P = [shot(p, ((.05*S(i), 15, 100),)+((.01*S(i), 7, 20),)*(i < 19), a=((0, 15, 100),)+((0, 7, 20),)*(i < 19), c=((0, 15, 100), (0, 7, 20))) for i, p in enumerate(N)]; o = rule(P, listing(P), 'trucks'); assert o['whole']['n'] == 26 and o['n'] == 19 and o['no_run'] == ['only 19 places after the cut, the minimum is 20']
    # (c): roof cells 50 at 10 m (0), 40 at 30 m (+-v), 45 at 50 m (.5, never used); true cells beyond 40 m: 100. Up to 40 m the median is 0. With the 100 far cells at the 20-40 m value it is v = .01. The larger tau counts: root(.005^2 + .01^2) x 1.300231
    f = lambda u, v, n=50, m=40: [shot(p, .005*S(i), a=((0, 12, 50), (0, 30, 40), (0, 50, 100)), c=((u*S(i), 12, n), (v*S(i), 30, m), (.5, 50, 45))) for i, p in enumerate(N)]; P = f(0, .01); v = photo(P[0]['parts'], [(2, 5), (5, 10), (10, 20), (20, 40), (40, 80)]); assert near(v[2:4], [0, .01])
    o = rule(P, listing(P), 'trucks'); t = o['whole']; assert near(t['tau_total'], .000125**.5*1.300231, 1e-6) and near(o['bands']['40-80']['parts']['c']['value'], .01) and near(o['bands']['40-80']['parts']['c_far']['value'], .01); b = o['beside']['c_beyond_40_m']; assert near([b['value'], b['share_of_true_cells'], b['roof_cells_per_true_cell']], [.5, 100/190, .45])
    P = f(.01, 0, 50, 25); assert near(photo(P[0]['parts'], [(10, 20), (20, 40), (40, 80)])[2:4], [.01, 0]) and near(rule(P, listing(P), 'trucks')['whole']['tau_total'], .000125**.5*1.300231, 1e-6)                # the other way round
    P = f(.01, 0, 50, 19); assert np.isnan(photo(P[0]['parts'], [(10, 20), (20, 40), (40, 80)])[3]) and '40-80' in rule(P, listing(P), 'trucks')['bands_cut']                                                            # no 20-40 m value: the far cells have none either
    # a cut band gives no cells to (c): 50 roof cells of 0 at 12 m, 60 of .02 at 30 m, 100 true cells at 50 m. 20-40 m cut: up to 40 m the median is 0 (with the cut band .02), with the 100 far cells .02. 40-80 m alone: .02
    v = lambda *b: photo(dict(a=grid((0, 12, 50), (0, 50, 100)), c=grid((0, 12, 50), (.02, 30, 60))), b)[2:4]; assert near(v((10, 20), (40, 80)), [0, .02]) and near(v((40, 80)), [.02, .02]) and near(v((10, 20), (20, 40)), [.02, .02])
    # k places have (c) only at 20-40 m; (b) = +-.05 cuts that band, 40-80 m stays. 7 places lost: 19 left, no run. 6 lost: 20 left, run. Chi-square 5% points 10.117 (19) and 10.851 (20)
    for k in (7, 6):
        P = [shot(p, ((.005*S(i), 15, 100), (.05*S(i), 30, 100), (.005*S(i), 50, 100)), a=((0, 15, 100), (0, 30, 100), (0, 50, 100)), c=((0, 15, 100),)*(i >= k)+((0, 30, 100),)) for i, p in enumerate(N)]; o = rule(P, listing(P), 'trucks')
        assert o['bands_cut'] == ['2-5', '5-10', '20-40'] and o['whole']['n'] == 26 and o['n'] == 26-k and near(o['tau_total'], .005*((26-k)/{7: 10.117, 6: 10.851}[k])**.5, 1e-6) and o['no_run'] == ['only 19 places after the cut, the minimum is 20']*(k == 7) and o['beside']['places_without_a_value'].keys() == set(N[:k])
    # motorway in no bound; areas; three largest places
    P = [shot(p, .01*S(i)) for i, p in enumerate(N)]+[shot(f'm{i}', .5) for i in range(5)]; W = {**listing(P[:26]), **listing(P[26:], 'printed beside')}; W['trucks', 'p01']['area'] = 'city'; P[2]['parts']['b'][0] = .03; o = rule(P, W, 'trucks'); assert near(o['after_cut']['value_total'], ((25*.0001+.0009)/26)**.5) and o['n'] == 26
    b = o['beside']; assert near(b['motorway_whole']['value_total'], .5) and near(b['motorway_after_cut']['tau_total'], .5*(5/1.145476)**.5, 1e-5) and 'tau_total' not in b['areas']['city'] and near(b['areas']['city']['value_total'], .01) and [x[0] for x in b['largest_places']][0] == 'p02' and near(b['largest_places'][0][1], .03)
    m = lambda f: [slots(dict(trucks=o, wanderland=f))['TruckScenes'][f'motorway_{t}'] for t in ('tau_total', 'tau_place')]; assert m(foot) == [b['motorway_after_cut'][t] for t in ('tau_total', 'tau_place')] and m(foot)[0] and m(R(.0193, 'wanderland')) == [None, None]
    # same numbers for any order of the photos, and in a second run
    assert json.dumps(rule(P[::-1], W, 'trucks')) == json.dumps(rule(P, W, 'trucks')) == json.dumps(o); files()


def files():
    """The committed list, then both steps on made-up files, then every reason to stop."""
    W = places(); assert len(W) == 205
    def stops(why, f, *a, **k):
        try:
            f(*a, **k)
        except SystemExit as x:
            assert why in str(x), (why, str(x)); return
        assert False, 'did not stop: '+why
    stops('differ from section 5', places, LIST, {**COUNT, ('trucks', 'bound'): (124, 26)})
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said:
        W = {('trucks', 't1'): dict(place='p', area='', use='bound'), ('trucks', 't2'): dict(place='q', area='', use='bound'), ('wanderland', 'w1'): dict(place='g', area='', use='bound')}; broken = {'t2_1'}; asked = []
        def parts(r, *_):
            asked.append(r['id']); assert r['id'] not in broken, 'broken file'; o = {k: tuple(x.reshape(2, 5, 20)) for k, x in shot('p', .01)['parts'].items()}; return {k: o[k] for k in ('abc' if r['set'] == 'trucks' else 'ab')}, dict(steps=np.int64(7))
        R = [dict(id=f'{s}_{i}', set=k, scene=s, **(dict(poses=[[0, 0, 0, 0], [500000, 3, 4, 0]]) if k == 'trucks' else {})) for (k, s) in W for i in range(PHOTOS[k])]; g = types.SimpleNamespace(rows_of=lambda p: R if 'photos' in p else [dict(id=r['id'], ok=r['id'] != 't1_1') for r in R], parts=parts, __file__=__file__)
        assert cells('', '', 'none', f'{d}/c', g, W) == 1 and 'FAILED t2_1' in said.getvalue() and 't1_1' not in asked; P = load(f'{d}/c'); assert len(P) == 6 and P[0]['speed'] == 10 and not P[1]['ok'] and P[0]['parts']['b'].shape == (2, 100)
        stops("lack photos, and were not named as known failures: ['t2']", run, f'{d}/c', f'{d}/x', W=W); stops("complete or not in the place list: ['t1']", run, f'{d}/c', f'{d}/x', 't1', 't2', W=W); stops("complete or not in the place list: ['zz']", run, f'{d}/c', f'{d}/x', 'zz', 't2', W=W); assert not os.path.exists(f'{d}/x')
        run(f'{d}/c', f'{d}/one', 't2', W=W); o = json.load(open(f'{d}/one')); assert o['verdict'] == 'NO RUN' and o['known_failures'] == {'t2': '1 of 2 photos'} and 'Known failures: t2 (1 of 2 photos)' in said.getvalue() and o['slots']['TruckScenes'] == dict(tau_total=None, tau_place=None, cut_bands=['2-5', '5-10', '10-20', '20-40', '40-80'], motorway_tau_total=None, motorway_tau_place=None) and o['sets']['trucks']['beside']['photos_without_truth'] == ['t1_1']
        stops('measured once', run, f'{d}/c', f'{d}/one', 't2', W=W); asked.clear(); broken.clear(); assert cells('', '', 'none', f'{d}/c', g, W) == 0 and asked == ['t2_1']; run(f'{d}/c', f'{d}/two', W=W); assert json.load(open(f'{d}/two'))['known_failures'] == {}
        asked.clear(); stops("nothing was opened: ['w1']", cells, '', '', 'none', f'{d}/e', g, {k: x for k, x in W.items() if k[1] != 'w1'}); assert not asked; P = load(f'{d}/c'); stops("not in the place list: ['w1']", check, P, {k: x for k, x in W.items() if k[1] != 'w1'}); stops('missing', check, P, {**W, ('trucks', 't3'): W['trucks', 't1']})
        assert check(P, {**W, ('trucks', 't3'): W['trucks', 't1']}, ['t3']) == {'t3': '0 of 2 photos'}; stops('twice', check, P+P[:1], W); stops('too many', check, P+[dict(P[0], photo='new')], W); stops('two versions', check, [dict(P[0], code='y')]+P[1:], W); stops('without a distance', check, [dict(P[0], parts=dict(P[0]['parts'], b=np.array([[.1], [np.nan]])))]+P[1:], W)


FAULTS = [('if n < 1:', 'if n < 2:', 'one place has no value'), ('(x == 0).mean(); return', '(x[~np.isnan(x)] == 0).mean(); return', '(a) forgets emptied cells'), ('if kept > .5 else np.inf', 'if kept > .5 else .2', '(a) with a cap instead of no limit'), ("pull(x) if len(x) >= CELLS", "pull(x) if len(x[~np.isnan(x)]) >= CELLS", '(a) missing when all is emptied'), ("[('a', 'b', 'c'), ('a', 'b', 'c_far')]}", "[('a_old', 'b', 'c'), ('a_old', 'b', 'c_far')]}", 'trucks: slot from the old (a)'), ("[('a', 'b')], ", "[('a_old', 'b')], ", 'Wanderland: slot from the old (a)'),
          ('float(np.median(x))', 'float(np.mean(x))', 'mean over cells'), ('CELLS = 20 ', 'CELLS = 19 ', 'fewest cells'), ('avg(V[S == s]) for s in u', 'V[S == s][0] for s in u', 'one photo per scene'), ("pl = np.array([w[s]['place'] for s in u])", 'pl = u', 'scenes as units'), ('avg(B[place == p]) for p in np.unique(place)', 'B[place == p].sum(0) for p in np.unique(place)', 'sum inside a place'),
          ('for B in (A, A*A)', 'for B in (A, avg(A)*A)', 'no squares'), ('(q-m*m).sum(1)', 'q.sum(1)', 'average not taken off'), ('V = np.stack([q.sum(1),', 'V = np.stack([(q-m*m).sum(1),', 'average taken off the total too'), ('*np.divide(n, n-1), v*', ', v*', 'bound 1 without n/(n-1)'), ('V[:, 1:], .05', 'V[:, 1:], .5', 'median instead of the 5% point'), ('tau=b.max(0)', 'tau=b.min(0)', 'the smaller bound'), ('tau=b.max(0)', 'tau=b[0]', 'bound 1 alone'), ('tau=b.max(0)', 'tau=b[1]', 'bound 2 alone'),
          ('[n, n-1]', '[n, n]', 'degrees of freedom'), ('have.sum(0).min()', 'have.sum(0).max()', 'n of the best part'), ("np.max([t[k] for t in T], 0)", "np.min([t[k] for t in T], 0)", 'the smaller reading of (c)'), ('for r in READ[kind]]; both', 'for r in READ[kind][:1]]; both', 'reading 1 alone'), ('for r in READ[kind]]; both', 'for r in READ[kind][-1:]]; both', 'reading 2 alone'), ('ROOF, LENT = 40, (20, 40)', 'ROOF, LENT = 80, (20, 40)', '(c) read up to 80 m'), ('ROOF, LENT = 40, (20, 40)', 'ROOF, LENT = 40, (10, 20)', 'the wrong band lends its value'),
          ("if lent == lent else y[:0]", "if lent == lent else y", 'far cells without a value forgotten'), ("t['n'] >= FEW", "t['n'] > FEW", '10 places not enough for a band'), ('FEW, STOP, CUT, NORUN = 10, 20', 'FEW, STOP, CUT, NORUN = 9, 20', '9 places enough for a band'), ('NORUN = 10, 20', 'NORUN = 10, 19', '19 places enough'), ('NORUN = 10, 20', 'NORUN = 10, 21', '20 places not enough'), ('20, .03, .025', '20, .0301, .025', 'band limit'), ('20, .03, .025', '20, .03, .0252', 'run limit'),
          ("t['tau_place'] is not None and t['tau_place'] <= CUT", "(t['tau_place'] or 0) <= CUT", 'an unreadable band counts as 0'), ("if t is None or rest['tau_place'] is None:", 'if 0:', 'an unreadable tau is not said'), ('keep = [b for b in B if passed(bands[name(b)])]', 'keep = B', 'no band is cut'), ('look(inb, w, keep, kind) if keep', 'look(inb, w, B, kind) if keep', 'tau not made again after the cut'), ("*(whole['n'] < STOP)", '*0', 'whole range not counted'), ("*(rest['n'] < STOP)", '*0', 'places after the cut not counted'),
          ("p['ok'] and w[p['scene']]['use'] == u", "p['ok']", 'motorway in the bound'), ('default_rng(SEED)', 'default_rng()', 'no fixed seed'), ("'NO RUN' if why else", "'NO RUN' if len(why) > 1 else", 'one set is enough'), ("need(not lost, f'not in the place list: {lost}')", '0', 'unlisted scenes accepted'), ("need(not lost, f'not in the place list, nothing was opened: {lost}')", '0', 'unlisted scenes opened'), ('need(not open_,', 'need(1,', 'missing scenes accepted'), ('need(not odd,', 'need(1,', 'wrong known failures accepted'), ('need(not os.path.exists(out)', 'need(1', 'a second look'), ("ok=ok[r['id']]", 'ok=True', 'photos without truth called good'),
          ('        if gone:', '        if gone and p in Q:', 'lost places not named'), ("bad.append(r['id']); print('FAILED', r['id'], repr(x), flush=True); continue", 'pass', 'a broken photo passes as measured'), ("(b[0]-a[0])*1e6", "(b[0]-a[0])*1e3", 'speed'), ("c[0][inside(c[1], F)]", "c[0]", '(c) beyond 40 m read from all cells'), ("near or [LENT]*bool(far)", "near+[LENT]*bool(far)", '(c) takes cells of a cut band'),
          ("near or [LENT]*bool(far)", "near", '40-80 m alone borrows nothing'), ("verdict(R)[0] == 'RUN ALLOWED'; T", "True; T", 'NO RUN, but the slots are filled'), ("cut_bands=r['bands_cut'], **({f'motorway_{t}': r['beside']['motorway_after_cut'][t] if go else None", "cut_bands=r['bands_cut'], **({f'motorway_{t}': r['beside']['motorway_after_cut'][t]", 'NO RUN, but the motorway slots are filled'), ("{t: r[t] if go else None for t in T}", "{t: r[t] if not r['no_run'] else None for t in T}", 'NO RUN empties only the set that fails')]


def selftest():
    checks(); print('rules, files and stops: ok'); src = open(__file__).read(); top = src.index('\n# ---- made-up cases'); caught = 0
    for old, new, name in FAULTS:
        need(old in src[:top], f'fault not found in the code: {name}'); n = {'__name__': 'fault', '__file__': __file__}; exec(compile(src.replace(old, new, 1), 'fault', 'exec'), n)
        try:
            n['checks']()
        except (Exception, SystemExit) as x:
            caught += 1; print(f'  caught: {name:45s} {type(x).__name__}')
        else:
            print(f'  NOT CAUGHT: {name}')
    print(f'{caught} of {len(FAULTS)} faults caught'); return int(caught < len(FAULTS))


def main(argc, *argv):
    m, a = (argv[1:2]+('',))[0], argv[2:]
    if m == 'selftest' and not a:
        return selftest()
    if m == 'cells' and len(a) == 4:
        return cells(*a)
    need(m == 'tau' and len(a) >= 2, 'see the usage lines at the top of this file'); run(*a); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
