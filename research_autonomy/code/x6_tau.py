"""Claim 1: the ruler error tau, measured once. Rules: experiments/X6_claim1/PROTOCOL.md, section 5 (D59, D84, D85). File formats and order of the steps: NOTES_tau.md there.
usage: python x6_tau.py cells <root> <work dir> <mask dir> <cells dir> [1/8]     ruler photos, after "cut" and "truth" of x6_truth.py; both sets share one cells dir; run again after a crash: only missing photos are made; 1/8 = the first of eight shares. Data faults go to <cells dir>/missing_<set>_1of8.csv; exit code 1 = a crash of ours
       python x6_tau.py hashes <base>                                            SHA-256 of every file <base>/<folder>/<file> into groups/ruler_files.sha256, to be committed with groups/ruler_missing.csv. First asks if every truth file and mask is the one that truth.jsonl names
       python x6_tau.py tau <cells dir> <photo table> <scored work dir> ...      ONE look at both sets, written to ruler_tau.json, refuses to overwrite. All folders lie side by side in <base>
       python x6_tau.py bands <work dir> <new dir>                               takes the cut bands out of stored truth and asks the 10% rule again
       python x6_tau.py selftest [1/4]                                           made-up data with known answers, then faults put in one at a time, side by side; 1/4 = a quarter of the faults
Per cell of a photo's grid x6_truth.py gives the change of ln depth and the distance. Cells -> photo (median) -> scene (mean) -> place (mean of squares) -> set (places equal)."""
import concurrent.futures
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
from scipy.stats import chi2, norm

HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../experiments/X6_claim1')
OUT, SUMS, LIST, GONE, FOOT, ROAD = 'ruler_tau.json', *(f'groups/{x}' for x in ('ruler_files.sha256', 'ruler_places.csv', 'ruler_missing.csv', 'wanderland_scored166.json', 'truck_scored.json'))      # fixed names below HOME
COUNT = {('trucks', 'bound'): (125, 26), ('trucks', 'printed beside'): (40, 40), ('wanderland', 'bound'): (50, 31), ('wanderland', 'printed beside'): (2, 2)}      # scenes and places named in section 5; on foot beside: the two scenes tagged pose_scale
SCORED = {'trucks': 75, 'wanderland': 104}     # listed places, section 3
PHOTOS = {'wanderland': 3, 'trucks': 2}; NAME = {'wanderland': 'Wanderland', 'trucks': 'TruckScenes'}                    # photos per scene; names in x6_score.py
KIND = {v: k for k, v in NAME.items()}
BANDS = {'wanderland': (.5, 1, 2, 4, 8, 16, 30), 'trucks': (2, 5, 10, 20, 40, 80)}                                       # must equal BANDS of x6_truth.py
SPLIT = {'wanderland': ('stored', 'lens'), 'trucks': ('area',)}         # columns of the place list whose classes are printed beside, in no bound
REASONS = ('a file cannot be read', 'the poses do not cover the laser sweep or have a hole over 50 ms', 'there is not exactly one key frame', 'the 65-degree cut leaves the photo', "the photo's shape differs from the maker's table", "the maker's tables hold no pose or lens for the photo")      # the closed list of section 5; must equal REASONS of x6_truth.py
GRID, TENTH = 48*36, .1                        # cells of a photo; share of them that must hold truth
STORED = ('760', '1520', '3040')               # stored widths of the raw Wanderland photos
ROOF, LENT = 40, (20, 40)                      # part (c) is read up to here; the band that lends its value to 40-80 m
CELLS = 20                                     # fewest cells for a median
FEW, STOP, CUT, NORUN = 10, 20, .03, .025      # places for a band; places for a run; tau_place that cuts a band; tau_total that stops the run
HALF, MISSING, LOST = .5, .05, 1               # share of the scored truth cells that the bands left must hold; share of the counted scenes that may be missing; places that may lose all their scenes
SEED, DRAWS = 0, 2000
COLS = ('a', 'b', 'c', 'c_far', 'a_old')
MADE = {'mask_sha256': '.png', 'fit_sha256': '.fit.png', 'npz_sha256': '.npz'}        # the files a photo's truth and cells hang on: the hash in truth.jsonl and the end of the file name
READ = {'wanderland': [('a', 'b')], 'trucks': [('a', 'b', 'c'), ('a', 'b', 'c_far')]}      # trucks: two readings of (c) over the whole range, the larger tau counts


def need(ok, why):
    if not ok:
        raise SystemExit('STOP, no tau: '+why)


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def rows(path):
    return [json.loads(x) for x in open(path)]


# ---- one photo
def inside(d, bands):
    return np.isfinite(d) & np.any([(d >= lo) & (d < hi) for lo, hi in bands], 0)


def tenth(d, bands):
    """Section 4: truth in 10% of all cells over these bands."""
    return bool(inside(d, bands).sum() >= TENTH*d.size)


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
        v['c'] = middle(at('c', near or [LENT]*bool(far))); y = at('c', near); n = inside(o['a'][1], far).sum(); lent = middle(at('c', [LENT]))      # reading 1: roof cells up to 40 m, of these bands only. 40-80 m alone takes the 20-40 m value
        y = np.r_[y, np.full(n, lent)] if lent == lent else y[:0] if n >= CELLS else y                             # reading 2: every true cell beyond 40 m enters with the 20-40 m value; 20 or more of them and no such value: no (c)
        v['c_far'] = middle(y)
    return [v[c] for c in COLS]


# ---- places, value, bounds
def avg(A):
    """Mean over the first axis without the missing ones; nan if all are missing."""
    n = (~np.isnan(A)).sum(0); return np.where(n > 0, np.where(np.isnan(A), 0, A).sum(0)/np.maximum(n, 1), np.nan)


def tau(A, place, size=True):
    """A = scenes x parts. size: the first part is (a); for place nothing is subtracted from it, because its cells can pull up at one place and down at another. Returns n and, for total and place, the value, the two bounds and tau. Anything that cannot be read stays nan or inf."""
    M, Q = (np.array([avg(B[place == p]) for p in np.unique(place)]).reshape(-1, A.shape[1]) for B in (A, A*A)); have = ~np.isnan(M); k = have.any(1); M, Q, have = M[k], Q[k], have[k]
    n = int(have.sum(0).min()); u = len(M)
    if n < 1:
        return dict(n=n, value=np.full(2, np.nan), bounds=np.full((2, 2), np.nan), tau=np.full(2, np.nan))
    W = np.vstack([np.ones(u), np.random.default_rng(SEED).multinomial(u, np.full(u, 1/u), DRAWS)])            # how often each place counts; row 0 is the data as it is
    with np.errstate(all='ignore'):
        m, q = (W @ np.where(have, X, 0)/(W @ have) for X in (M, Q)); s = q-m*m; s[:, 0] = q[:, 0] if size else s[:, 0]; V = np.stack([q.sum(1), s.sum(1)]); V = np.sqrt(np.where(V < 1e-12, 0, V)); v = V[:, 0]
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
        o['with_old_a'] = {f'tau_{k}': num(x) for k, x in zip(('total', 'place'), both([tau(A[:, [COLS.index('a_old' if c == 'a' else c) for c in r]], pl, False) for r in READ[kind]], 'tau'))}
    return o, Q


def enough(P, bands):
    """Photos with truth in 10% of their cells over these bands (section 4)."""
    return [p for p in P if tenth(p['parts']['a'][1], bands)]


def scored(T, kind, use, bands):
    """The scored photos over these bands, from the laser alone: the mean square of (a), scenes averaged first and places equal; the places; the share of their truth cells that lies in these bands."""
    L = {}
    for p in T:
        if p['set'] == kind and p['use'] == use and p['ok']:
            x, d = p['a']; i = inside(d, bands); L.setdefault(p['place'], {}).setdefault(p['scene'], []).append([pull(x[i]) if tenth(d, bands) else np.nan, i.sum()/np.isfinite(d).sum()])
    G = [np.array([avg(np.array(v)) for v in s.values()]) for s in L.values()]; q = avg(np.array([avg(np.c_[g[:, 0]**2, g[:, 1]]) for g in G]).reshape(-1, 2)) if G else np.full(2, np.nan)
    return dict(a=num(np.sqrt(q[0])), places=sum(bool((~np.isnan(g[:, 0])).any()) for g in G), share_of_truth_cells=num(q[1]))


def lift(t, s):
    """If (a) is larger over the scored places than over the ruler places, both tau grow by the difference of the squares."""
    d = max(0., s['a']**2-t['parts']['a']['value']**2) if s['a'] is not None and t['parts']['a']['value'] is not None else np.nan
    return {**{k: None if t[k] is None or not np.isfinite(d) else float(np.sqrt(t[k]**2+d)) for k in ('tau_total', 'tau_place')}, 'added_to_squares': num(d)}


def losses(L, bands):
    """Section 4, by area: photos, bands and places lost to the see-through rule, then photos and places lost to the 10% rule over the bands left. L: photo, place, area, ok, see (bands taken by the see-through rule), lost (why it has no truth, by x6_truth.py), d (distances of the truth cells)."""
    o = {}
    for a in sorted({p['area'] for p in L}):
        G = [dict(p, left=p['ok'] and tenth(p['d'], bands)) for p in L if p['area'] == a]; by = {}; [by.setdefault(p['place'], []).append(p) for p in G]; any_ = lambda v, k: any(bool(p[k]) for p in v); of = lambda f: sorted(x for x, v in by.items() if f(v)); B = [b for p in G for b in p['see'] if b != 'photo']
        o[a or 'all'] = dict(photos=len(G), places=len(by), see_through=dict(photos=sorted(p['photo'] for p in G if p['lost'] == 'see-through'), bands={b: B.count(b) for b in sorted(set(B), key=lambda b: float(b.split('-')[0]))}, places=of(lambda v: not any_(v, 'ok') and any(p['lost'] == 'see-through' for p in v))),
                             after_the_cut=dict(photos=sorted(p['photo'] for p in G if p['ok'] and not p['left']), places=of(lambda v: any_(v, 'ok') and not any_(v, 'left'))))
    return o


# ---- section 5 for one set
def rule(P, W, kind, T):
    """P: the ruler photos, W: the place list, T: the scored photos, which can only raise tau or stop the run."""
    w = {s: x for (k, s), x in W.items() if k == kind}; B = list(zip(BANDS[kind], BANDS[kind][1:])); name = lambda b: f'{b[0]:g}-{b[1]:g}'; mine = [p for p in P if p['set'] == kind]
    inb, beside = ([p for p in mine if p['ok'] and w[p['scene']]['use'] == u] for u in ('bound', 'printed beside')); whole, Q0 = look(inb, w, B, kind); bands = {name(b): look(inb, w, [b], kind)[0] for b in B}
    passed = lambda t: t['n'] >= FEW and t['tau_place'] is not None and t['tau_place'] <= CUT; keep = [b for b in B if passed(bands[name(b)])]; rest, Q = look(enough(inb, keep), w, keep, kind) if keep else (None, Q0)      # one round of cutting, never a second
    own = scored(T, kind, 'bound', keep) if keep else None; up = lift(rest, own) if keep else dict(tau_total=None, tau_place=None, added_to_squares=None); why = [f"only {whole['n']} places over the whole range, the minimum is {STOP}"]*(whole['n'] < STOP)
    if not keep:
        why.append('no band is left')
    else:
        why += [f"only {rest['n']} places after the cut, the minimum is {STOP}"]*(rest['n'] < STOP)+['only 40 to 80 m is left, no second laser checks the truth there']*(kind == 'trucks' and min(keep)[0] >= ROOF)+['the bands left hold less than half of the truth cells of the scored photos']*(round(own['share_of_truth_cells'] or 0, 12) < HALF); t = up['tau_total']
        if t is None or up['tau_place'] is None:
            why.append('a bound cannot be read')
        if t is not None and t > NORUN:
            why.append(f'tau_total {t:.5f} is above {NORUN}: ask the owner before anything else')
    use = keep or B; col = {c: COLS.index(c) for c in COLS}; size = lambda q: max(np.nansum(q[[col[c] for c in r]]) for r in READ[kind]); big = sorted(Q, key=lambda p: -size(Q[p]))[:3]; go = {}
    [go.setdefault(w[p['scene']]['place'], {}).setdefault(p['scene'], p['speed']) for p in mine]; none = {}
    for p in sorted({x['place'] for x in w.values() if x['use'] == 'bound'}):
        gone = [c for c in COLS[:4] if c in sum(READ[kind], ()) and (p not in Q or np.isnan(Q[p][col[c]]))]; v = [s for s in go.get(p, {}).values() if s == s]
        if gone:
            none[p] = dict(parts=gone, speed=float(np.mean(v)) if v else None)
    o = dict(**up, scored_photos=own, n=rest['n'] if rest else 0, bands_cut=[name(b) for b in B if b not in keep], no_run=why, after_cut=rest, whole=whole, bands=bands)
    far = look(enough(beside, use), w, use, kind)[0]; row = lambda p, x, d: dict(photo=p['photo'], place=x['place'], area=x['area'], ok=p['ok'], see=p['see'], lost=p['lost'], d=d)
    o['beside'] = {'motorway_after_cut' if kind == 'trucks' else 'tagged_after_cut': far, 'motorway_whole' if kind == 'trucks' else 'tagged_whole': look(beside, w, B, kind)[0]}
    if kind == 'trucks':                       # for the motorway rows of section 9: the same formulas, bands and lift; in no bound
        road = scored(T, kind, 'printed beside', use); o['beside']['motorway_slots'] = dict(value_total=far['value_total'], value_place=far['value_place'], n=far['n'], scored_photos=road, **lift(far, road))
    o['beside'].update(areas={a: look([p for p in enough(inb, use) if w[p['scene']].get(c, '') == a], w, use, kind, False)[0] for c in SPLIT[kind] for a in sorted({x.get(c, '') for x in w.values() if x['use'] == 'bound'}) if a}, size_and_centre=notes(inb, w) if kind == 'wanderland' else None,
                       largest_places=[(p, 'no limit' if np.isinf(size(Q[p])) else float(np.sqrt(size(Q[p])))) for p in big], places_without_a_value=none, photos_without_truth=[p['photo'] for p in mine if not p['ok']], c_beyond_40_m=beyond(inb, w) if kind == 'trucks' else None,
                       lost={f'{n}, {u}': losses(L, use) for u in ('bound', 'printed beside') for n, L in (('ruler', [row(p, w[p['scene']], p['parts']['a'][1] if p['ok'] else None) for p in mine if w[p['scene']]['use'] == u]), ('scored', [row(p, p, p['a'][1]) for p in T if p['set'] == kind and p['use'] == u])) if L})
    return o


def notes(P, w):
    """Wanderland, in no bound, from the notes x6_truth.py leaves with each photo: (b) on the cut reduced to quarter size beside (b) on the same photos as stored, and the change of truth if the lens centre were s*c. Groups equal, by stored size."""
    o = {}; whole = list(zip(BANDS['wanderland'], BANDS['wanderland'][1:])); num_ = lambda v: np.nan if v is None else v; x = [(p, {k: num_(v) for k, v in (json.loads(p['note'] or '{}').get('beside') or {}).items()}, photo(p['parts'], whole)[COLS.index('b')]) for p in P]

    def value(L):                              # photo values -> scene means -> squares averaged inside a group -> groups equal
        S = {}; [S.setdefault(p['scene'], []).append(v) for p, v in L if v == v]; Q = {}; [Q.setdefault(w[k]['place'], []).append(np.mean(v)**2) for k, v in S.items()]; m = [np.mean(v) for v in Q.values()]
        return dict(groups=len(m), value=float(np.sqrt(np.mean(m))) if m else None, mean=float(np.mean([np.mean(v) for v in S.values()])) if S else None)
    for c in sorted({w[p['scene']].get('stored', '') for p in P}):
        L = [(p, b.get('b_quarter', np.nan), b.get('centre', np.nan), v) for p, b, v in x if w[p['scene']].get('stored', '') == c]; both = [(p, q, v) for p, q, _, v in L if q == q and v == v]
        o[c] = dict(b_as_stored=value([(p, v) for p, _, v in both]), b_reduced_to_quarter=value([(p, q) for p, q, _ in both]), centre_s_times_c=value([(p, z) for p, _, z, _ in L]))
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
    """For the slots file of x6_score.py. With NO RUN every slot is left empty in both sets, so x6_score.py stops; the measured numbers stay under "sets". A motorway bound without a value stops nothing: the slot says so."""
    go = verdict(R)[0] == 'RUN ALLOWED'; T = ('tau_total', 'tau_place'); say = lambda x: 'cannot be read' if x is None else x
    return {NAME[k]: {t: x if go else None for t, x in dict({t: r[t] for t in T}, cut_bands=r['bands_cut'], **({f'motorway_{t}': say(r['beside']['motorway_slots'][t]) for t in T} if k == 'trucks' else {})).items()} for k, r in R.items()}


# ---- reading, with every reason to stop
def places(path=f'{HOME}/{LIST}', count=COUNT):
    W, R = {}, list(csv.DictReader(open(path)))
    for r in R:
        W[r['set'], r['scene']] = {k: r[k] for k in ('place', 'area', 'use', 'stored', 'lens', 'stored_from')}; need(r['set'] == 'trucks' or r['stored'] and r['lens'] and r['stored_from'], f"{r['scene']}: no stored size or lens set in the place list")
    need(len(W) == len(R), 'a scene is in the place list twice'); of = lambda i: {(k, x['use']) + ((x['place'],) if i else (s,)) for (k, s), x in W.items()}
    need({k: tuple(sum(y[:2] == k for y in of(i)) for i in (0, 1)) for k in {y[:2] for y in of(0)}} == count, 'scenes or places in the list differ from section 5'); need(len({(k, x['place'], x['use']) for (k, _), x in W.items()}) == len({(k, x['place']) for (k, _), x in W.items()}), 'a place is both in the bound and beside')
    return W


def listed(at=HOME):
    """The committed scored scenes: (set, scene) -> place, motorway or not. A place is the 60-minute group on foot, the scene on trucks."""
    need(os.path.exists(f'{at}/{ROAD}'), f'no {ROAD}: run "x6_table.py trucks" first'); return {**{('wanderland', r['scene_id']): (r['group60'], False) for r in json.load(open(f'{at}/{FOOT}'))}, **{('trucks', r['scene']): (r['scene'], r['area'] == 'highway') for r in json.load(open(f'{at}/{ROAD}'))}}


def missing(path, W, S):
    """groups/ruler_missing.csv: set, scene, file, reason, message. It is there even if it is empty. Returns (set, scene) -> what is said of it. W: place list, S: listed()."""
    need(os.path.exists(path), f'no {os.path.basename(path)}: the missing scenes are named and committed before tau, even if there are none'); f = csv.DictReader(open(path)); L = list(f); need({'set', 'scene', 'file', 'reason', 'message'} <= set(f.fieldnames or ()), 'the list of missing scenes needs the columns set, scene, file, reason, message')
    o = {}
    for r in L:
        k = r['set'], r['scene']; need(r['reason'] in REASONS, f"{r['scene']}: \"{r['reason']}\" is not one of the six reasons of section 5"); need(r['file'] and r['message'], f"{r['scene']}: file and message must be given"); need(k in W or k in S, f"{r['scene']}: named as missing, but in no list"); o[k] = '; '.join(x for x in (o.get(k), f"{r['file']}: {r['reason']}") if x)
    for k in PHOTOS:
        N = sum(k_ == k and x['use'] == 'bound' for (k_, _), x in W.items()); n = sum(k_ == k and W.get((k_, s), {}).get('use') == 'bound' for k_, s in o); need(n <= MISSING*N, f'{n} of the {N} counted scenes of {NAME[k]} are missing, that is more than {MISSING:.0%}')
    return o


def load(folder):
    P = []
    for f in sorted(glob.glob(f'{folder}/*.npz')):
        with np.load(f) as z:
            p = dict({k: z[k].item() for k in ('photo', 'set', 'scene', 'ok', 'speed', 'masks', 'code', 'note', 'cover', 'lost', *MADE, 'detector')}, see=json.loads(z['see_through'].item()), truth=z['truth'], parts={k: z[k] for k in 'abc' if k in z})
        need(f'{folder}/{p["photo"]}.npz' == f, f'{f} holds another photo'); P.append(p)
    return P


def cut65(q):
    """tau is asked of the 65-degree cut alone: its kind in photos.jsonl and truth.jsonl is the name of the set."""
    need(q['kind'] == q['set'], f"{q['id']}: a photo of the kind {q['kind']}, not the 65-degree cut")


def load_scored(R, works, S, named, want=SCORED):
    """The scored photos of the 65-degree cut: stored truth and the cells the strict filter changes, nothing else. R: rows of the photo table of x6_table.py list (photo, set, scene, unit, motorway, area), one per scored photo; S: listed()."""
    need(all({'photo', 'set', 'scene', 'unit', 'motorway'} <= r.keys() and r['set'] in KIND and type(r['motorway']) is bool for r in R), 'a row of the photo table lacks a field'); need(len({r['photo'] for r in R}) == len(R), 'a photo is in the photo table twice'); Q, T, n = {}, [], {}
    for d in works:
        for q in rows(f'{d}/truth.jsonl'):
            need(q['id'] not in Q, f"{q['id']} is in two scored folders"); cut65(q); Q[q['id']] = d, q
    more = sorted(Q.keys()-{r['photo'] for r in R}); need(not more, f'the scored folders hold {len(more)} photos that the photo table does not list: {more[:5]}'); mine = {((KIND[r['set']], r['scene']), (r['unit'], r['motorway'])) for r in R}
    need(mine <= S.items(), 'scenes, places or motorway marks in the photo table differ from the lists of scored scenes'); gone = sorted(k[1] for k in S.keys()-{k for k, _ in mine}-named.keys()); need(not gone, f'scored scenes that are neither in the photo table nor named as missing: {gone}')
    U = {(k, p) for (k, _), (p, way) in S.items() if not way}; got = {k: sum(k_ == k for k_, _ in U) for k in want}; need(got == want, f'listed scored places {got}, section 3 names {want}')
    for r in R:
        k = KIND[r['set']], r['scene']; d, q = Q.get(r['photo'], (None, None)); n.setdefault(k, 0)
        if q and not q.get('fault'):
            need((q['set'], q['scene']) == k, f"{r['photo']}: the table and the stored truth name different scenes"); n[k] += 1
            with np.load(f"{d}/{r['photo']}.npz") as z:
                T.append(dict(photo=r['photo'], set=k[0], scene=r['scene'], place=r['unit'], area=r.get('area') or '', use='printed beside' if r['motorway'] else 'bound', ok=bool(q['ok']), see=q['see_through'], lost=q['lost'], cover=q['cover'], code=q['code'], detector=q.get('detector'), **{k: q.get(k) for k in MADE}, a=np.stack([np.ravel(z['seen']), np.ravel(z['d'])]).astype(float)))
    complete(n, named, 'scored'); return T


def complete(n, named, what):
    """n: (set, scene) -> photos that are there. A scene is complete, or it is named as missing, never both. Returns the incomplete ones."""
    more = sorted(s for (k, s), x in n.items() if x > PHOTOS[k]); need(not more, f'too many photos of {what} scenes: {more}'); short = {k: x for k, x in n.items() if x < PHOTOS[k[0]]}
    odd = sorted(s for k, s in named if (k, s) in n and (k, s) not in short); need(not odd, f'named as missing, but complete: {odd}'); open_ = sorted(s for k, s in short if (k, s) not in named); need(not open_, f'{len(open_)} {what} scenes lack photos and are not named as missing: {open_}'); return short


def sound(p, a, kind):
    """Section 4, asked again of a stored photo, on its cells: a = (changed by the strict filter or not, distance)."""
    x, d = a; B = list(zip(BANDS[kind], BANDS[kind][1:])); true = np.isfinite(d); need(d.size == GRID and true.sum() == round(p['cover']*GRID), f"{p['photo']}: {true.sum()} truth cells with a distance, truth.jsonl says {p['cover']} of {GRID}"); need((true == inside(d, B)).all(), f"{p['photo']}: truth outside the range")
    need(not p['ok'] or tenth(d, B), f"{p['photo']}: under 10% of the cells have truth, but it counts as good"); need(not p['ok'] or all(2*(x[m] != 0).sum() < m.sum() for m in (true, *(inside(d, [b]) for b in B)) if m.any()), f"{p['photo']}: half of the cells or more changed by the strict filter, over the whole range or in a band. Section 4 takes their truth away")


def same(p):
    """(a) of a ruler photo against its stored truth: the same cells, distances and changes."""
    (x, d), (seen, t) = p['parts']['a'], p['truth']; i = np.isfinite(t); need(d.size == t.size and (np.isfinite(d) == i).all() and np.allclose(d[i], t[i], rtol=1e-5, atol=0) and ((x[i] != 0) == (seen[i] != 0)).all(), f"{p['photo']}: part (a) does not fit the stored truth")


def check(P, W, T, named):
    lost = sorted({p['scene'] for p in P if (p['set'], p['scene']) not in W}); need(not lost, f'not in the place list: {lost}'); need(len({p['photo'] for p in P}) == len(P), 'a photo is there twice'); both = sorted({t['scene'] for t in T if (t['set'], t['scene']) in W}); need(not both, f'ruler scenes among the scored ones: {both}')
    need(all(p['masks'] for p in P) and all(p['mask_sha256'] and p['detector'] for p in P+T), 'without masks nothing is measured'); need(len({p['code'] for p in P+T}) == 1, 'photos were measured with two versions of x6_truth.py'); need(len({p['detector'] for p in P+T}) == 1, 'the masks come from two detectors')
    for p in P:
        o = p['parts']; need('a' in o and ('c' not in o or p['set'] == 'trucks') if p['ok'] else not o, f"{p['photo']}: wrong parts {sorted(o)}"); sound(p, p['truth'], p['set'])
        for k, (x, d) in o.items():
            need(not np.isinf(x).any() and not (np.isfinite(x) & ~np.isfinite(d)).any(), f"{p['photo']}: a change of ({k}) without a distance, or without a limit")
        if p['ok']:
            same(p)
    [sound(t, t['a'], t['set']) for t in T]; short = complete({k: sum((p['set'], p['scene']) == k for p in P) for k in W}, {k: x for k, x in named.items() if k in W}, 'ruler')
    for k in PHOTOS:                           # a place without a measured photo whose scenes are all missing, in whole or in part, has lost all its scenes; a place that only lost its truth has not
        dead = sorted({W[q]['place'] for q in short if q[0] == k and W[q]['use'] == 'bound'}-{x['place'] for q, x in W.items() if q[0] == k and q not in short}-{W[k, p['scene']]['place'] for p in P if p['set'] == k and p['ok']}); need(len(dead) <= LOST, f'{len(dead)} places of {NAME[k]} have lost all their scenes: {dead}. More than {LOST} is too many')
    return {s: f'{PHOTOS[k]-n} of {PHOTOS[k]} photos missing; {named[k, s]}' for (k, s), n in short.items()}


# ---- the steps
def geometry():
    """The only place that touches x6_truth.py. Needed from it: rows_of(jsonl) -> list of dicts; parts(photo row, root, work, masks) -> ({'a': (change, distance), 'b': ..., 'c': ...}, notes), arrays of one value per cell, metres.
    (a): change 0 = the strict filter keeps the point, nan with a distance = it empties the cell. (b), (c): nan = the cell cannot be compared. A part that cannot be made is absent."""
    import x6_truth as g; need({k: tuple(v) for k, v in g.BANDS.items()} == BANDS, 'the distance bands differ from x6_truth.py'); need(tuple(g.REASONS.values()) == REASONS, 'the reasons for a missing scene differ from x6_truth.py'); need(dict(g.PHOTOS) == PHOTOS and g.GX*g.GY == GRID, 'photos per scene or cells per photo differ from x6_truth.py'); return g


def cells(root, work, masks, out, share='1/1', g=None, W=None):
    need(masks != 'none', 'ruler photos get the same masks as scored photos; without masks nothing is measured'); g, W = g or geometry(), W or places(); R = g.rows_of(f'{work}/photos.jsonl'); Q = {q['id']: q for q in g.rows_of(f'{work}/truth.jsonl')}; code = sha(g.__file__); [cut65(q) for q in (*R, *Q.values())]; os.makedirs(out, exist_ok=True); bad, old, gone = [], 0, []; name = f"{out}/missing_{R[0]['set']}_{share.replace('/', 'of')}.csv"
    lost = sorted({r['scene'] for r in R if (r['set'], r['scene']) not in W}); need(not lost, f'not in the place list, nothing was opened: {lost}'); need({r['id'] for r in R} <= Q.keys(), 'photos without a line in truth.jsonl: run "truth" first'); need(all(q['code'] == code for q in Q.values()), 'truth.jsonl was made with another version of x6_truth.py: run "truth" again')
    size = sorted({r['scene'] for r in R if r['set'] == 'wanderland' and (W[r['set'], r['scene']]['stored_from'], W[r['set'], r['scene']]['stored']) != ('header', str(r['raw_wh'][0]))}); need(not size, f'stored size in the place list is a prediction or not that of the photo; first: x6_lists.py stored: {size}')
    i, n = map(int, share.split('/')); S = sorted({r['scene'] for r in R})[i-1::n]; R = [r for r in R if r['scene'] in S and not Q[r['id']].get('fault')]
    for r in R:
        f = f"{out}/{r['id']}.npz"; o, note, q = {}, {}, Q[r['id']]
        if os.path.exists(f):
            with np.load(f) as z:
                need(all(z[k].item() == q[k] for k in MADE), f"{r['id']}: the cells that are there were made with another truth file or mask. Take the old cells away first")
            old += 1; continue
        if q['ok']:
            try:
                o, note = g.parts(r, root, work, masks)
            except Exception as x:             # said, kept out, and "tau" stops on it until the scene is named
                bad.append(r['id']); print('FAILED', r['id'], repr(x).replace(root, '<root>'), flush=True); gone += [x.row(r['set'], r['scene'])] if hasattr(x, 'row') else []; continue      # a data fault of section 5 knows its row; anything else is a crash of ours
        with np.load(f"{work}/{r['id']}.npz") as z:
            t = np.stack([np.ravel(z['seen']), np.ravel(z['d'])]).astype(float)
        a, b = (r['poses'][0], r['poses'][-1]) if 'poses' in r else ((0, 0, 0), (1, np.nan, 0)); o = {k: np.stack([np.ravel(x) for x in v]).astype(float) for k, v in o.items()}
        if o:
            same(dict(photo=r['id'], parts=o, truth=t))
        with open(f+'.part', 'wb') as h:
            np.savez_compressed(h, photo=r['id'], set=r['set'], scene=r['scene'], ok=q['ok'], speed=float(np.hypot(b[1]-a[1], b[2]-a[2])/(b[0]-a[0])*1e6), masks=True, code=code, note=json.dumps(note, default=float), cover=q['cover'], see_through=json.dumps(q['see_through']), lost=q['lost'], **{k: q[k] for k in MADE}, detector=q['detector'], truth=t, **o)
        os.replace(f+'.part', f); print('done', r['id'], flush=True)
    with open(name, 'w', newline='') as h:
        w = csv.DictWriter(h, ('set', 'scene', 'file', 'reason', 'message', 'photo'), lineterminator='\n'); w.writeheader(); w.writerows(gone)
    print(f'{len(R)} photos: {len(R)-old-len(bad)} made now, {old} were there already, {len(bad)} failed {bad}; {len(gone)} of them by a data fault, for "x6_lists.py missing"'); return int(len(bad) > len(gone))


def sums(base):
    """folder/file -> SHA-256, for every file below the folder that holds masks, truth and cells side by side."""
    F = sorted(os.path.relpath(f'{d}/{f}', base) for d, _, L in os.walk(base) for f in L)
    with concurrent.futures.ThreadPoolExecutor(8) as x:
        return dict(zip(F, x.map(lambda f: sha(f'{base}/{f}'), F)))


def hashes(base, at=HOME):
    f = f'{at}/{SUMS}'; need(not os.path.exists(f), f'{SUMS} exists: it is written once, after all masks, truth and cells are made'); S = sums(base); need(S and all(k.count('/') == 1 for k in S), 'every file must lie in <base>/<folder>/<file>'); odd, D = [], sorted(k[:-12] for k in S if k.endswith('/truth.jsonl')); lone = sorted({k.split('/')[0][6:] for k in S if k[:6] == 'masks_'}-set(D)); need(not lone, f'masks, but no truth.jsonl: {lone}. "truth" was not finished there')
    for d in D:                                # every kind of cut: truth cells and masks must be those its lines name. The masks of <folder> lie in masks_<folder>
        odd += [f for q in rows(f'{base}/{d}/truth.jsonl') for k, end in MADE.items() for f in [f"{'masks_'*(end != '.npz')}{d}/{q['id']}{end}"] if not (q.get(k) and S.get(f) == q[k]) and not (end == '.npz' and q.get('fault'))]
    need(not odd, f'{len(odd)} truth or mask files are not those that truth.jsonl names: {odd[:5]}')
    with open(f, 'x') as h:
        h.writelines(f'{v}  {k}\n' for k, v in S.items())
    print({d: sum(k.split('/')[0] == d for k in S) for d in sorted({k.split('/')[0] for k in S})}, 'files; commit', SUMS); return 0


def named_sums(at):
    need(os.path.exists(f'{at}/{SUMS}'), f'no {SUMS}: run "hashes" and commit it first'); return dict(reversed(x.rstrip('\n').split('  ', 1)) for x in open(f'{at}/{SUMS}'))


def run(folder, table, *works, at=HOME, W=None, want=SCORED):
    out = f'{at}/{OUT}'; need(not os.path.exists(out), f'{OUT} exists, the ruler error is measured once'); W = W or places(); base = os.path.dirname(os.path.abspath(folder)); need(works and all(os.path.dirname(os.path.abspath(d)) == base for d in works), 'the scored work dirs and the cells dir must lie side by side')
    S, now = named_sums(at), sums(base); odd = sorted(k for k in S.keys() | now.keys() if S.get(k) != now.get(k)); need(not odd, f'{len(odd)} files are new, gone or not those of {SUMS}: {odd[:5]}'); R = [r for r in rows(table) if r.get('input', 'cut') == 'cut']; L = listed(at)
    named = missing(f'{at}/{GONE}', W, L); P, T = load(folder), load_scored(R, works, L, named, want); short = check(P, W, T, named); N = {(os.path.basename(k), v) for k, v in now.items()}; odd = sorted(p['photo'] for p in P+T if not {(p['photo']+end, p[k]) for k, end in MADE.items()} <= N); need(not odd, f'mask or truth of {len(odd)} photos changed after their truth or cells were made: {odd[:5]}')
    R = {k: rule(P, W, k, T) for k in PHOTOS}; v, why = verdict(R); one = lambda k: next(iter({p[k] for p in P}))
    o = dict(verdict=v, why=why, slots=slots(R), detector=one('detector'), truth_code=one('code'), missing_scenes=short, missing_scored_scenes={s: x for (k, s), x in named.items() if (k, s) not in W}, masks=True, seed=SEED, draws=DRAWS, sets=R, notes={p['photo']: p['note'] for p in P})
    o['sha256'] = {os.path.basename(f): sha(f) for f in (__file__, f'{HOME}/{LIST}', f'{at}/{SUMS}', f'{at}/{GONE}', f'{at}/{FOOT}', f'{at}/{ROAD}', table)}; o['sha256']['x6_truth.py that made the cells'] = [o['truth_code']]
    x = json.dumps(o, indent=1)
    with open(out, 'x') as f:                  # written first, shown after
        f.write(x)
    show(o)


def bands(work, new, at=HOME):
    """Section 5, order, step 6: the stored truth without the cut bands. The answer of the 50 mm rule stays, the 10% rule is asked again. No laser file is opened."""
    new = new.rstrip('/'); need(not os.path.exists(new), f'{new} exists'); need(os.path.exists(f'{at}/{OUT}'), f'no {OUT}: tau comes first'); o = json.load(open(f'{at}/{OUT}')); need(o['verdict'] == 'RUN ALLOWED', 'the ruler file says NO RUN'); base, d = os.path.split(os.path.abspath(work)); need(sha(f'{at}/{SUMS}') == o['sha256'][os.path.basename(SUMS)], f'{SUMS} is not the one tau was computed with')
    S = named_sums(at); L = rows(f'{work}/truth.jsonl'); F = ['truth.jsonl', *(f"{q['id']}.npz" for q in L if not q.get('fault'))]; odd = [f for f in F if S.get(f'{d}/{f}') != sha(f'{work}/{f}')]; need(not odd, f'{len(odd)} files are not those of {SUMS}: {odd[:5]}'); need(all(q['code'] == o['truth_code'] and q['detector'] == o['detector'] for q in L), 'truth from another version of x6_truth.py or another detector than the ruler photos'); os.makedirs(new+'.part'); O = []
    for q in L:
        cut = o['sets'][q['set']]['bands_cut']; q = dict(q, cut=cut, cover_full=q['cover'], ok_full=q['ok'])
        if not q.get('fault'):
            with np.load(f"{work}/{q['id']}.npz") as z:
                z = {k: z[k] for k in ('d', 'u', 'v', 'seen')}
            gone = inside(z['d'], [tuple(map(float, b.split('-'))) for b in cut]) if cut else np.zeros(z['d'].shape, bool); z = {k: np.where(gone, 0 if k == 'seen' else np.nan, x).astype(x.dtype) for k, x in z.items()}; n = np.isfinite(z['d']).sum(); q.update(cover=round(n/GRID, 4), cells=int(n), ok=bool(q['ok'] and n >= TENTH*GRID)); need(gone.size == GRID, f"{q['id']}: not {GRID} cells"); np.savez_compressed(f"{new}.part/{q['id']}.npz", **z)
        O.append(q)
    with open(f'{new}.part/truth.jsonl', 'w') as f:
        f.writelines(json.dumps(q)+'\n' for q in O)
    os.replace(new+'.part', new); lost = [q['id'] for q in O if q['ok_full'] and not q['ok']]; print(f"{len(O)} photos, with truth {sum(q['ok_full'] for q in O)} before and {sum(q['ok'] for q in O)} after the cut of {sorted({b for q in O for b in q['cut']}) or 'nothing'}; lost now: {', '.join(lost) or 'none'}"); return 0


def show(o):
    up = lambda x: 'cannot be read' if x is None else '%.4f' % (np.ceil(round(x*1e4, 6))/1e4); f = lambda x: '-' if x is None else x if isinstance(x, str) else '%.4f' % x      # tau is rounded up
    parts = lambda t: ' '.join(f"({c}) {f(x['value'])} n {x['places']}" for c, x in t['parts'].items()); plain = lambda t: f"{t['scenes']:3d} scenes, value total {f(t['value_total'])} place {f(t['value_place'])} | {parts(t)}"; names = lambda L: f"{len(L)}{L and ' ('+', '.join(L)+')' or ''}"
    own = lambda t, s: f"(a) over {s['places']} scored places {f(s['a'])}, ruler {f(t['parts']['a']['value'])}: " if s else ''
    for k, r in o['sets'].items():
        b = r['beside']; print(f"\n{NAME[k]}: tau_total {up(r['tau_total'])}, tau_place {up(r['tau_place'])}, n = {r['n']} places, bands cut: {', '.join(r['bands_cut']) or 'none'}"); [print('  no run:', x) for x in r['no_run']]
        if r['after_cut']:
            s = r['scored_photos']; print(f"  {own(r['after_cut'], s)}both squares grow by {'-' if r['added_to_squares'] is None else '%.6f' % r['added_to_squares']}; the bands left hold {f(s['share_of_truth_cells'])} of the scored truth cells")
        for n, t in (('after cut', r['after_cut']), ('whole range', r['whole']), *r['bands'].items()):
            if t:
                print(f"  {n:12s} tau total {up(t['tau_total'])} place {up(t['tau_place'])} | {plain(t)}"+' (before the scored places are asked)'*(n == 'after cut'))
        print('  Printed beside, in no bound:'); t = r['after_cut'] or r['whole']; print(f"    with (a) as first written (a_old): tau total {up(t['with_old_a']['tau_total'])} place {up(t['with_old_a']['tau_place'])}")
        for n in ('motorway_after_cut', 'motorway_whole', 'tagged_after_cut', 'tagged_whole'):
            t = b.get(n)
            if t and t['scenes']:
                print(f"    {n.replace('_', ' '):20s} {plain(t)}"+((lambda m: f" | {own(t, m['scored_photos'])}upper bounds for the motorway rows, {m['n']} places: total {up(m['tau_total'])} place {up(m['tau_place'])}"+f'. ABOVE {NORUN}: say so beside the rows'*((m['tau_total'] or 0) > NORUN))(b['motorway_slots']) if n == 'motorway_after_cut' else ' | scenes tagged pose_scale: these values cannot show a scale error' if n[0] == 't' else ''))
        [print(f"    {('' if k == 'trucks' else 'stored ' if n in STORED else 'lens set ')+n:20s} {plain(t)}") for n, t in b['areas'].items() if t['scenes']]
        for c, x in (b['size_and_centre'] or {}).items():
            print(f'    stored {c or "?"}: '+'; '.join(f"{n.replace('_', ' ')} {f(v['value'])}, mean {f(v['mean'])}, {v['groups']} groups" for n, v in x.items()))
        if k == 'wanderland':
            print('    Parts (a) and (b) cannot see a wrong scale; no second laser exists on foot')
        if b['c_beyond_40_m']:
            c = b['c_beyond_40_m']; print(f"    (c) beyond 40 m: {f(c['value'])}, {c['places']} places; {f(c['share_of_true_cells'])} of the true cells lie there; {f(c['roof_cells_per_true_cell'])} roof cells per true cell there. No second laser checks the truth there")
        print('    three largest places:', ', '.join(f'{p} {f(x)}' for p, x in b['largest_places']) or 'none'); print('    places without a value:', ', '.join(f"{p} ({' '.join(x['parts'])}; {'speed not known' if x['speed'] is None else '%.1f m/s' % x['speed']})" for p, x in b['places_without_a_value'].items()) or 'none')
        for n, L in b['lost'].items():
            for a, x in L.items():
                s, c = x['see_through'], x['after_the_cut']; print(f"    lost, {n}, {a}: {x['photos']} photos, {x['places']} places; see-through rule: photos {names(s['photos'])}, bands {s['bands'] or 0}, places {names(s['places'])}; 10% rule after the cut: photos {names(c['photos'])}, places {names(c['places'])}")
        print('    ruler photos without truth:', ', '.join(b['photos_without_truth']) or 'none')
    print('\nMissing ruler scenes:', ', '.join(f'{s} ({x})' for s, x in o['missing_scenes'].items()) or 'none'); print('Missing scored scenes:', ', '.join(f'{s} ({x})' for s, x in o['missing_scored_scenes'].items()) or 'none'); print('Detector:', o['detector']); print(f"\n{o['verdict']}"+''.join('\n  '+x for x in o['why'])+'\n  So every slot is left empty, for both sets.'*bool(o['why']))


# ---- made-up cases with answers worked out by hand
def grid(*rows):
    """(change, metres, how many cells) ... -> 2 x cells."""
    return np.concatenate([np.tile([[float(x)], [float(d)]], n) for x, d, n in rows], 1)


def shot(place, b, a=((0, 15, 100),), c=((0, 15, 100),), kind='trucks', scene=None, i=0, **k):
    """A made-up photo. b: a number (change in all 100 cells at 15 m) or rows for grid; None = no such part."""
    o = {n: grid(*x) for n, x in dict(a=a, b=((b, 15, 100),) if isinstance(b, float) else b, c=c if kind == 'trucks' else None).items() if x is not None}
    return dict(dict(photo=f'{scene or place}_{i}', set=kind, scene=scene or place, ok=True, speed=np.nan, masks=True, code='x', note='', see=[], lost='', parts=o), **k)


def listing(P, use='bound', **place):
    return {(p['set'], p['scene']): dict(place=place.get(p['scene'], p['scene']), area='', use=use) for p in P}


def lasers(rows=((0, 15, 100),), n=75, kind='trucks', use='bound'):
    """Made-up scored photos, one per place: (changed or not, metres, cells) for all, or a function of the photo's number."""
    return [dict(photo=f'{use[0]}{i}', set=kind, scene=f'{use[0]}{i}', place=f'{use[0]}{i}', area='', use=use, ok=True, see=[], lost='', a=grid(*(rows(i) if callable(rows) else rows))) for i in range(n)]


def checks():
    near = lambda x, y, e=1e-6: x is not None and np.allclose(x, y, atol=e, rtol=0); S = lambda i: (-1)**i; N = [f'p{i:02d}' for i in range(26)]; x_ = np.nan; empty = lambda n, k=120: ((x_, 15, n), (0, 15, k-n)); A_ = np.array
    # (a): 20 of 120 cells changed: .5 / (5/6) = .6, z = .25335, so .0253. The same if they are emptied. 59 of 120: .5 / (61/120) = .98361, z = 2.1347. Half: no limit. All emptied: no limit, not "missing". The old form stays 0
    v = lambda *a: photo(dict(a=grid(*a)), [(10, 20)]); assert near(v(*empty(20))[0], .025335) and near(v((.3, 15, 7), *empty(13)[:1], (0, 15, 100))[0], .025335) and near(v(*empty(59))[0], .213468) and v(*empty(60))[0] == np.inf == v((x_, 15, 120))[0]; assert v(*empty(20))[4] == 0
    assert np.isnan(v((0, 15, 19))[0]) and v((0, 15, 20))[0] == 0 and np.isnan(v((0, 15, 100), (0, 25, 9))[2]) and near(v((0, 15, 100), (x_, 25, 99))[0], 0)          # under 20 cells no value; cells of other bands do not count
    # median over cells (.01, not the mean), mean over photos, squares inside a place, places equal. p: scenes .01 (photos .00 and .02) and .03; q: .02. Total: ((.0001 + .0009)/2 + .0004)/2 = .00045. Place means are .02 and .02: .00045 - .0004 = .00005
    assert near(photo(dict(a=grid((0, 3, 50)), b=grid((.01, 3, 60), (.5, 3, 40))), [(2, 4)])[1], .01)
    P = [shot('p', .0, kind='wanderland', scene='s1'), shot('p', .02, kind='wanderland', scene='s1', i=1), shot('p', .03, kind='wanderland', scene='s2'), shot('q', .02, kind='wanderland', scene='s3')]; w = dict(s1=dict(place='p'), s2=dict(place='p'), s3=dict(place='q'))
    o, _ = look(P, w, [(8, 16)], 'wanderland'); assert o['n'] == 2 and near(o['value_total'], .00045**.5) and near(o['value_place'], .00005**.5) and o['parts']['a']['places'] == 2
    # two signed parts, no (a). A second part of .01 everywhere: + .0001 in the total, nothing around the average
    t = tau(A_([[.01, .0], [.01, .02], [.01, .03], [.01, .01]]), A_(list('abcd')), False); assert near(t['value'], [(.0001+.00035)**.5, (.00035-.015**2)**.5])
    # bound 1: places .01, .01, .04: value^2 = .0006. Only the first two are drawn in 8 of 27 draws, so the 5% point is .01: .0006/.01 x 3/2 = .09. Bound 2: .024495 x root(3/.35185) = .07153
    t = tau(A_([[.01], [.01], [.04]]), A_(list('abc')), False); assert near(t['bounds'][:, 0], [.09, .071526], 1e-5) and near(t['tau'][0], .09) and not np.isfinite(t['tau'][1])       # around the average the 5% point is 0: cannot be read
    # bound 2, 26 places, half .03 and half .01: total root(.0005), place .01; chi-square 5% points 15.379 (26) and 14.611 (25). The plan's 1.30 and 1.33. Bound 1 for the place: 5% point is 8 of 26, .01 x 1.04 / .92308
    t = tau(A_([[.02+.01*S(i)] for i in range(26)]), A_(N), False); assert near(t['tau'], [.0223607*1.300231, .01*1.333953], 1e-6) and [round(float(x), 2) for x in t['tau']/t['value']] == [1.3, 1.33] and near(t['bounds'][0, 1], .01*1.04/.923077, 1e-5)
    # 31 groups: chi-square 5% points 19.2806 (31) and 18.4927 (30), factors 1.26801 and 1.29474; the plan's 1.27 and 1.30, rounded up
    G = [f'g{i:02d}' for i in range(31)]; t = tau(np.c_[np.full(31, .02), np.zeros(31)], A_(G)); assert t['n'] == 31 and near(t['tau']/t['value'], [1.26801, 1.29474], 1e-5) and near(np.ceil(100*t['tau']/t['value']), [127, 130])
    # scenes inside a place are no units: 30 scenes of .03 at one place, 25 places of .01: value^2 = (.0009 + 25 x .0001)/26
    t = tau(A_([[.03]]*30+[[.01]]*25), A_(['z']*30+N[:25])); assert t['n'] == 26 and near(t['value'][0], (.0034/26)**.5)
    # nothing is subtracted from (a): .02 at 26 places gives .02 for both; .02 at 13 and 0 at 13: root(.0002) for both; (b) = .005 +- .01 loses its average .005, (a) does not. One place without a limit: no bound
    t = tau(np.c_[np.full(26, .02), np.zeros((26, 2))], A_(N)); assert near(t['value'], [.02, .02]) and near(t['tau'], [.026005, .026679]); t = tau(np.c_[np.repeat([.02, 0], 13), np.zeros((26, 2))], A_(N)); assert near(t['value'], [.014142]*2) and near(t['tau'], [.018388, .018865])
    t = tau(np.c_[np.full(26, .02), [.01*S(i)+.005 for i in range(26)]], A_(N)); assert near(t['value'], [(.0004+.0001+.000025)**.5, (.0004+.0001)**.5]); assert not np.isfinite(tau(np.c_[np.r_[np.inf, np.zeros(25)], np.zeros(26)], A_(N))['tau']).any()
    # .025 rule, 26 places, b = +-s, tau_total = 1.300231 s: .0192 gives .02496, .0193 gives .02509. No rounding helps
    calm = {k: lasers(kind=k)+(lasers(kind=k, use='printed beside', n=9) if k == 'trucks' else []) for k in PHOTOS}; R = lambda s, k='trucks', T=None, **q: (lambda P: rule(P, listing(P), k, T or calm[k]))([shot(p, s*S(i), kind=k, **q) for i, p in enumerate(N)]); on = lambda P, *rows, **q: rule(P, listing(P), 'trucks', lasers(rows, **q)); ok, no = R(.0192), R(.0193); assert near(ok['tau_total'], .024964, 1e-5) and ok['no_run'] == [] and 'above 0.025' in no['no_run'][0] and near(ok['tau_place'], .0192*1.333953, 1e-6)
    foot = R(.0192, 'wanderland'); assert foot['no_run'] == [] and verdict(dict(trucks=ok, wanderland=foot))[0] == 'RUN ALLOWED' and verdict(dict(trucks=no, wanderland=foot))[0] == verdict(dict(trucks=ok, wanderland=R(.0193, 'wanderland')))[0] == 'NO RUN'
    # NO RUN in one set leaves every slot of both sets empty, also when both tau can be read. No motorway photo at all: the text, and the run goes on
    full = slots(dict(trucks=ok, wanderland=foot)); say = 'cannot be read'; assert full == dict(TruckScenes=dict(tau_total=ok['tau_total'], tau_place=ok['tau_place'], cut_bands=ok['bands_cut'], motorway_tau_total=say, motorway_tau_place=say), Wanderland=dict(tau_total=foot['tau_total'], tau_place=foot['tau_place'], cut_bands=foot['bands_cut'])) and near(full['Wanderland']['tau_total'], .024964, 1e-5)
    empty_ = {k: dict.fromkeys(v) for k, v in full.items()}; assert slots(dict(trucks=no, wanderland=foot)) == slots(dict(trucks=ok, wanderland=R(.0193, 'wanderland'))) == empty_
    # new (a) fills the slot, the old one is only printed: 13 of 100 cells: .1 z(.5/.87) = .018839; root(.018839^2 + .005^2) = .019491: x 1.300231 = .025342, no run; for place, with nothing subtracted, x 1.333953 = .026000, so the band stays; old: .005
    o = R(.005, a=empty(13, 100)); assert near(o['tau_total'], .025342) and near(o['tau_place'], .026000) and o['bands_cut'] == ['2-5', '5-10', '20-40', '40-80'] and len(o['no_run']) == 1 and near(o['after_cut']['with_old_a']['tau_total'], .005*1.300231, 1e-6) and near(o['after_cut']['with_old_a']['tau_place'], .005*1.333953, 1e-6) and near(R(.005, 'wanderland', a=empty(13, 100))['tau_total'], o['tau_total'])
    # what cannot be read never passes: one photo half changed (check() stops on it, see files()); one part nowhere; nothing changed at all
    P = [shot(p, .005*S(i), a=empty(60 if i == 3 else 0)) for i, p in enumerate(N)]; o = on(P, (0, 15, 100)); assert o['tau_total'] is None and o['no_run'] and '10-20' in o['bands_cut'] and o['whole']['tau_total'] is None and o['beside']['largest_places'][0] == ('p03', 'no limit')
    o = R(.0); assert o['tau_total'] is None and o['no_run'] == ['no band is left'] and o['bands_cut'] == list(o['bands']) and o['scored_photos'] is None; P = [shot(p, None) for p in N]; o = on(P, (0, 15, 100)); assert o['tau_total'] is None and o['whole']['n'] == 0 and len(o['no_run']) == 2
    # every band can be read, all bands together cannot: at one place 19 emptied cells in each of four bands (too few to be read there) against 40 good ones
    D = (3, 7, 15, 30, 50); P = [shot(p, tuple((.005*S(i), d, 100) for d in D), a=tuple((x_, d, 19) if i == 3 and d != 15 else (0, d, 40) for d in D), c=tuple((0, d, 60) for d in D[:4])) for i, p in enumerate(N)]; o = on(P, (0, 15, 100)); assert o['bands_cut'] == [] and o['tau_total'] is None and o['no_run'] == ['a bound cannot be read']
    # n = fewest places behind any part: (b) at 20 places is enough, at 19 not. Lost places are named with their speed
    for k in (20, 19):
        P = [shot(p, .01*S(i) if i < k else None, speed=float(i)) for i, p in enumerate(N)]; o = on(P, (0, 15, 100)); assert o['whole']['n'] == o['n'] == k and bool(o['no_run']) == (k == 19); assert o['beside']['places_without_a_value']['p25'] == dict(parts=['b'], speed=25.) and len(o['beside']['places_without_a_value']) == 26-k
    o = rule(P[:25], listing(P), 'trucks', calm['trucks']); assert o['beside']['places_without_a_value']['p25'] == dict(parts=['a', 'b', 'c', 'c_far'], speed=None)
    # bands, cut once. 2-5 m: +-.05 in 500 cells rules the whole range (tau_total .0650) and is cut; 5-10 m: 1.333953 x .0225 = .03001, cut; 10-20 m: x .0224 = .02988, stays; 20-40 m: 9 places, cut; 40-80 m: 10 places, stays. After the cut: +-.01 at 10 places (300 cells at 50 m), +-.0224 at 16 (60 of 580 cells, over 10%)
    def far(i, k10=10):
        r = [(.05, 3, 500), (.0225, 7, 20), (.0224, 15, 60)]+[(.01, 30, 20)]*(i < 9)+[(.01, 50, 300)]*(i < k10); f = lambda s: tuple((x*s, d, n) for x, d, n in r); return dict(b=f(S(i)), a=f(0), c=tuple((0, d, 60) for d in (3, 7, 15, 30)))
    P = [shot(p, **far(i)) for i, p in enumerate(N)]; o = on(P, (0, 15, 100)); assert o['bands_cut'] == ['2-5', '5-10', '20-40'] and near(o['whole']['tau_total'], .05*1.300231, 1e-6) and o['bands']['20-40']['n'] == 9 and o['bands']['40-80']['n'] == 10
    assert near(o['bands']['5-10']['tau_place'], .030014, 1e-6) and near(o['bands']['10-20']['tau_place'], .029881, 1e-6) and near(o['after_cut']['value_total'], ((10*.01**2+16*.0224**2)/26)**.5) and near(o['tau_total'], o['after_cut']['value_total']*1.300231, 1e-6); P = [shot(p, **far(i, 9)) for i, p in enumerate(N)]; assert '40-80' in on(P, (0, 15, 100))['bands_cut']
    # enough places before the cut (10-20 m holds all 26), under 20 after it
    P = [shot(p, ((.05*S(i), 15, 100),)+((.01*S(i), 7, 20),)*(i < 19), a=((0, 15, 100),)+((0, 7, 20),)*(i < 19), c=((0, 15, 100), (0, 7, 20))) for i, p in enumerate(N)]; o = on(P, (0, 7, 100)); assert o['whole']['n'] == 26 and o['n'] == 19 and o['no_run'] == ['only 19 places after the cut, the minimum is 20']
    # 10% again: 10-20 m (+-.05) is cut; 7 of 26 places keep 50 of 1,728 cells: they were good, now they do not count, and are named. With 173 cells they count, with 172 not
    for m, n in ((50, 19), (172, 19), (173, 26)):
        P = [shot(p, ((.05*S(i), 15, 500), (.005*S(i), 7, 300 if i >= 7 else m)), a=((0, 15, 500), (0, 7, 300 if i >= 7 else m), (0, 1, 928 if i >= 7 else 1228-m)), c=((0, 15, 500), (0, 7, 300))) for i, p in enumerate(N)]; o = on(P, (0, 7, 400)); assert o['whole']['n'] == 26 and o['n'] == n and o['no_run'] == ['only 19 places after the cut, the minimum is 20']*(n == 19) and o['beside']['lost']['ruler, bound']['all']['after_the_cut'] == dict(photos=[f'{p}_0' for p in N[:26-n]], places=N[:26-n])
    # only 40 to 80 m is left: that alone stops the run. On foot the same bands would do
    D = (3, 7, 15, 30, 60); P = [shot(p, tuple(((.05 if d < 40 else .005)*S(i), d, 100) for d in D), a=tuple((0, d, 100) for d in D), c=tuple((0, d, 100) for d in D[:4])) for i, p in enumerate(N)]; o = on(P, (0, 60, 100)); assert o['bands_cut'] == ['2-5', '5-10', '10-20', '20-40'] and o['no_run'] == ['only 40 to 80 m is left, no second laser checks the truth there']
    # floor: 5-10 m is cut. 101 of 200 scored truth cells lie there: no run; 100 of 200: run. Photos of one scene and scenes of one place are averaged first: shares (.2 and .6: .4) and .8 in one place, .5 in another: (.6 + .5)/2. Cells without truth do not enter
    P = [shot(p, ((.05*S(i), 7, 100), (.005*S(i), 15, 100)), a=((0, 7, 100), (0, 15, 100)), c=((0, 7, 100), (0, 15, 100))) for i, p in enumerate(N)]
    for a, b in ((101, 99), (100, 100)):
        o = on(P, (0, 7, a), (0, 15, b)); assert o['bands_cut'][1] == '5-10' and near(o['scored_photos']['share_of_truth_cells'], b/200, 1e-12) and o['no_run'] == ['the bands left hold less than half of the truth cells of the scored photos']*(b < 100)
    T = lasers(lambda i: ((0, 7, (80, 40, 20, 50)[i]), (0, 15, (20, 60, 80, 50)[i]), (x_, x_, 100)), 4); [T[i].update(scene='s' if i < 2 else 't', place='p') for i in range(3)]; assert near(scored(T, 'trucks', 'bound', [(10, 20)])['share_of_truth_cells'], .55)
    # (a) over the scored places: photos 0 and .045564 (26 of 100: .1 z(.5/.74)), so a scene mean of .022782; other scene 0: mean square .00025951; other place 0: value root(.00012976) = .011391. A photo with 9 of 100 cells in the bands has no value, a motorway or lost photo does not enter
    T = lasers(lambda i: (empty(0, 100), empty(26, 100), empty(0, 100), empty(0, 100), ((x_, 15, 4), (0, 15, 5), (0, 7, 91)), empty(40, 100), empty(40, 100))[i], 7); [T[i].update(scene='s' if i < 2 else 't', place='p') for i in range(3)]; T[5]['use'] = 'printed beside'; T[6]['ok'] = False; o = scored(T, 'trucks', 'bound', [(10, 20)]); z = .1*norm.ppf(.5/.74); assert near(z, .045564, 1e-6) and near(o['a'], .011391, 1e-6) and o['places'] == 2
    # the lift: (b) = +-.01, ruler (a) = 0, scored photos with 13 of 100 cells emptied: root((.01 x 1.300231)^2 + .018839^2) = .022890 and .023083. The other way round nothing is taken off. No scored photo: nothing can be read
    P = [shot(p, .01*S(i)) for i, p in enumerate(N)]; o = on(P, *empty(13, 100)); assert near([o['tau_total'], o['tau_place']], [.022890, .023083], 1e-6) and o['no_run'] == [] and near(o['after_cut']['tau_total'], .0130023) and near(o['added_to_squares'], .0188385**2, 1e-9)
    Q = [shot(p, .01*S(i), a=empty(13, 100)) for i, p in enumerate(N)]; o = on(Q, (0, 15, 100)); assert near(o['tau_total'], (.0188385**2+.0001)**.5*1.300231, 1e-6) and o['added_to_squares'] == 0; o = rule(P, listing(P), 'trucks', lasers(kind='wanderland')); assert o['tau_total'] is None and o['no_run'] == ['the bands left hold less than half of the truth cells of the scored photos', 'a bound cannot be read']
    # the lift alone can stop the run: 20 of 100: .1 z(.5/.8) = .031864
    o = on(P, *empty(20, 100)); assert near(o['tau_total'], .034415, 1e-6) and len(o['no_run']) == 1 and 'above 0.025' in o['no_run'][0] and o['bands_cut'] == R(.01)['bands_cut']
    # (c): roof cells 50 at 10 m (0), 40 at 30 m (+-v), 45 at 50 m (.5, never used); true cells beyond 40 m: 100. Up to 40 m the median is 0. With the 100 far cells at the 20-40 m value it is v = .01. The larger tau counts: root(.005^2 + .01^2) x 1.300231
    all_ = ((0, 3, 9), (0, 7, 9), (0, 12, 90), (0, 30, 90), (0, 50, 90)); f = lambda u, v, n=50, m=40: [shot(p, .005*S(i), a=((0, 12, 50), (0, 30, 40), (0, 50, 100)), c=((u*S(i), 12, n), (v*S(i), 30, m), (.5, 50, 45))) for i, p in enumerate(N)]; P = f(0, .01); v = photo(P[0]['parts'], [(2, 5), (5, 10), (10, 20), (20, 40), (40, 80)]); assert near(v[2:4], [0, .01])
    o = on(P, *all_); t = o['whole']; assert near(t['tau_total'], .000125**.5*1.300231, 1e-6) and near(o['bands']['40-80']['parts']['c']['value'], .01) and near(o['bands']['40-80']['parts']['c_far']['value'], .01); b = o['beside']['c_beyond_40_m']; assert near([b['value'], b['share_of_true_cells'], b['roof_cells_per_true_cell']], [.5, 100/190, .45])
    P = f(.01, 0, 50, 25); assert near(photo(P[0]['parts'], [(10, 20), (20, 40), (40, 80)])[2:4], [.01, 0]) and near(on(P, *all_)['whole']['tau_total'], .000125**.5*1.300231, 1e-6)                # the other way round
    P = f(.01, 0, 50, 19); assert np.isnan(photo(P[0]['parts'], [(10, 20), (20, 40), (40, 80)])[3]) and '40-80' in on(P, *all_)['bands_cut']                                                            # no 20-40 m value: the far cells have none either
    # a cut band gives no cells to (c): 50 roof cells of 0 at 12 m, 60 of .02 at 30 m, 100 true cells at 50 m. 20-40 m cut: up to 40 m the median is 0 (with the cut band .02), with the 100 far cells .02. 40-80 m alone: .02. With 30 true cells at 50 m both are 0; with the raw cells of the cut band the second would be .02
    v = lambda *b, n=100: photo(dict(a=grid((0, 12, 50), (0, 50, n)), c=grid((0, 12, 50), (.02, 30, 60))), b)[2:4]; assert near(v((10, 20), (40, 80)), [0, .02]) and near(v((40, 80)), [.02, .02]) and near(v((10, 20), (20, 40)), [.02, .02]) and near(v((10, 20), (40, 80), n=30), [0, 0])
    # 15 true cells beyond 40 m: they enter all the same (11 of 0, 9 of .01, 15 of .02). Without a 20-40 m value they are too few to take (c) away; 20 do
    v = lambda c, n, *b: photo(dict(a=grid((0, 12, 50), (0, 50, n)), c=grid(*c)), b)[2:4]; assert near(v([(0, 12, 11), (.01, 12, 9), (.02, 30, 60)], 15, (10, 20), (40, 80)), [0, .01]) and near(v([(0, 12, 50)], 15, (10, 20), (40, 80)), [0, 0]) and np.isnan(v([(0, 12, 50)], 20, (10, 20), (40, 80))[1]) and near(v([(0, 12, 50)], 0, (10, 20)), [0, 0])
    # k places have (c) only at 20-40 m; (b) = +-.05 cuts that band, 40-80 m stays. 7 places lost: 19 left, no run. 6 lost: 20 left, run. Chi-square 5% points 10.117 (19) and 10.851 (20)
    for k in (7, 6):
        P = [shot(p, ((.005*S(i), 15, 100), (.05*S(i), 30, 100), (.005*S(i), 50, 100)), a=((0, 15, 100), (0, 30, 100), (0, 50, 100)), c=((0, 15, 100),)*(i >= k)+((0, 30, 100),)) for i, p in enumerate(N)]; o = on(P, (0, 15, 100))
        assert o['bands_cut'] == ['2-5', '5-10', '20-40'] and o['whole']['n'] == 26 and o['n'] == 26-k and near(o['tau_total'], .005*((26-k)/{7: 10.117, 6: 10.851}[k])**.5, 1e-6) and o['no_run'] == ['only 19 places after the cut, the minimum is 20']*(k == 7) and o['beside']['places_without_a_value'].keys() == set(N[:k])
    # motorway in no bound; areas; three largest places
    P = [shot(p, .01*S(i)) for i, p in enumerate(N)]+[shot(f'm{i}', .5) for i in range(5)]; W = {**listing(P[:26]), **listing(P[26:], 'printed beside')}; W['trucks', 'p01']['area'] = 'city'; P[2]['parts']['b'][0] = .03; C = calm['trucks']; o = rule(P, W, 'trucks', C); assert near(o['after_cut']['value_total'], ((25*.0001+.0009)/26)**.5) and o['n'] == 26
    b = o['beside']; assert near(b['motorway_whole']['value_total'], .5) and near(b['motorway_after_cut']['tau_total'], .5*(5/1.145476)**.5, 1e-5) and 'tau_total' not in b['areas']['city'] and near(b['areas']['city']['value_total'], .01) and [x[0] for x in b['largest_places']][0] == 'p02' and near(b['largest_places'][0][1], .03)
    m = lambda f: [slots(dict(trucks=o, wanderland=f))['TruckScenes'][f'motorway_{t}'] for t in ('tau_total', 'tau_place')]; assert m(foot)[0] == b['motorway_slots']['tau_total'] and m(foot)[1] == 'cannot be read' and o['no_run'] == [] and m(R(.0193, 'wanderland')) == [None, None]         # .5 at all five: around the average nothing can be read; that stops nothing
    # motorway bounds: 10 places, (b) = +-.03 at 15 m and +-.2 at 7 m, which only the cut at the 26 places removes. Chi-square 5% points 3.9403 (10) and 3.3251 (9). Its scored photos (13 of 100 emptied) lift both. Above .025 stops nothing. An eleventh keeps 50 of 1,000 cells and falls out
    P = [shot(p, ((.05*S(i), 7, 100), (.005*S(i), 15, 100)), a=((0, 7, 100), (0, 15, 100)), c=((0, 7, 100), (0, 15, 100))) for i, p in enumerate(N)]+[shot(f'm{i}', ((.2*S(i), 7, 100), (.03*S(i), 15, 100)), a=((0, 7, 100), (0, 15, 100)), c=((0, 7, 100), (0, 15, 100))) for i in range(10)]+[shot('m10', ((0, 7, 950), (.5, 15, 50)), a=((0, 7, 950), (0, 15, 50)), c=((0, 7, 100), (0, 15, 100)))]; V = {**listing(P[:26]), **listing(P[26:], 'printed beside')}
    o = rule(P, V, 'trucks', lasers()+lasers(empty(13, 100), 9, use='printed beside')); b = o['beside']['motorway_slots']; t = [(.0009*10/k+.018839**2)**.5 for k in (3.9403, 3.3251)]; assert near([b['tau_total'], b['tau_place']], t, 1e-5) and near(b['value_total'], .03) and b['n'] == 10 and near(o['beside']['motorway_after_cut']['tau_total'], .03*(10/3.9403)**.5, 1e-5) and o['no_run'] == [] and o['added_to_squares'] == 0 and near(o['beside']['motorway_whole']['value_total'], (10/11)**.5*.115)
    assert near([slots(dict(trucks=o, wanderland=foot))['TruckScenes'][f'motorway_{t}'] for t in ('tau_total', 'tau_place')], t, 1e-5)
    # what the see-through rule and the second 10% rule took, by area: a: one photo of two lost whole, one lost a band; b: its only photo lost; c: truth only at 7 m, which is cut; d lost its truth, but not to the see-through rule; e lost one band and fell under 10% with it
    T_ = 'see-through'; L = [dict(photo=p, place=p[0], area='x' if p[0] in 'ab' else 'y', ok=not l, see=s, lost=l, d=np.full(100, float(d))) for p, l, s, d in (('a1', T_, ['photo'], 15), ('a2', '', ['5-10', '2-5'], 15), ('b1', T_, ['photo'], 15), ('c1', '', [], 7), ('d1', '10%', ['photo'], 7), ('e1', T_, ['5-10'], 15))]; o = losses(L, [(10, 20)])
    assert o == dict(x=dict(photos=3, places=2, see_through=dict(photos=['a1', 'b1'], bands={'2-5': 1, '5-10': 1}, places=['b']), after_the_cut=dict(photos=[], places=[])), y=dict(photos=3, places=3, see_through=dict(photos=['e1'], bands={'5-10': 1}, places=['e']), after_the_cut=dict(photos=['c1'], places=['c'])))
    # on foot: classes by stored size and lens set, in no bound; two tagged scenes beside; the notes. Photos of p00: .01 as stored, .03 reduced, centre .005; p01: -.01, -.01 (reduced, squares: .0009 and .0001, value .02236, mean .01), no centre
    Q = [shot(p, .01*S(i), kind='wanderland') for i, p in enumerate(N)]+[shot('t0', .5, kind='wanderland'), shot('t1', .5, kind='wanderland')]; V = {**listing(Q[:26]), **listing(Q[26:], 'printed beside')}; [V['wanderland', p].update(stored='3040' if i < 2 else '760', lens='A' if i < 5 else 'B') for i, p in enumerate(N)]
    Q[0]['note'] = json.dumps(dict(beside=dict(b_quarter=.03, centre=.005))); Q[1]['note'] = json.dumps(dict(beside=dict(b_quarter=-.01, centre=None))); o2 = rule(Q, V, 'wanderland', calm['wanderland']); b = o2['beside']; assert near(o2['after_cut']['value_total'], .01) and near(b['tagged_whole']['value_total'], .5) and list(b['areas']) == ['3040', '760', 'A', 'B'] and [b['areas'][k]['scenes'] for k in b['areas']] == [2, 24, 5, 21] and 'tau_total' not in b['areas']['A'] and o2['n'] == 26
    z = b['size_and_centre']; assert near([z['3040']['b_as_stored']['value'], z['3040']['b_reduced_to_quarter']['value'], z['3040']['b_reduced_to_quarter']['mean'], z['3040']['centre_s_times_c']['value']], [.01, .0005**.5, .01, .005]) and z['3040']['centre_s_times_c']['groups'] == 1 and z['760']['b_reduced_to_quarter']['value'] is None and z['760']['centre_s_times_c']['groups'] == 0
    with contextlib.redirect_stdout(io.StringIO()) as t_:
        show(dict(sets=dict(wanderland=o2), missing_scenes={}, missing_scored_scenes={}, detector='x', why=[], verdict='x'))
    assert 'tagged whole' in t_.getvalue() and 'cannot show a scale error' in t_.getvalue() and 'motorway' not in t_.getvalue() and 'stored 760' in t_.getvalue() and 'lens set A' in t_.getvalue()
    # same numbers for any order of the photos, and in a second run
    o = rule(P, V := {**listing(P[:26]), **listing(P[26:], 'printed beside')}, 'trucks', C); assert json.dumps(rule(P[::-1], V, 'trucks', C[::-1])) == json.dumps(rule(P, V, 'trucks', C)) == json.dumps(o); files()


def made_up(base, W, S, g):
    """Files of made-up photos on disk: work, scored and mask folders below base, as x6_truth.py and x6_masks.py leave them. Returns the photo table. (b) = +-.01, one sign per place; (a): one cell in 100 changed in ruler photos, two in 100 in scored ones; 1,000 cells at 15 m and 60 at 7 m, which the first scored scene of each set lost to the see-through rule. t01_1 has truth in 100 cells only. S: the scored scenes, as listed() gives them."""
    names = sorted({x['place'] for x in W.values()}); L, t = {f'{u}_{k}': [] for k in PHOTOS for u in ('ruler', 'scored')}, []
    for (k, s), x in W.items():
        L[f'ruler_{k}'] += [dict(id=f'{s}_{j}', set=k, scene=s, at=(-1)**names.index(x['place']), raw_wh=[int(x['stored'] or 0), 0], **(dict(poses=[[0, 0, 0, 0], [500000, 3, 4, 0]]) if k == 'trucks' else {})) for j in range(PHOTOS[k])]
    for (k, s), (u, way) in S.items():
        L[f'scored_{k}'] += [dict(id=f'{s}_{j}', set=k, scene=s) for j in range(PHOTOS[k])]; t += [dict(photo=f'{s}_{j}', set=NAME[k], scene=s, unit=u, motorway=way, **(dict(area='highway' if way else 'city') if k == 'trucks' else {})) for j in range(PHOTOS[k])]
    for name, R in L.items():
        os.makedirs(f'{base}/{name}'); os.makedirs(f'{base}/masks_{name}'); Q = []; code, own = sha(g.__file__), name[0] == 's'; R = L[name] = [dict(r, kind=r['set']) for r in R]
        for r in R:
            d = np.full(GRID, np.nan); d[:1000] = 15; seen = np.zeros(GRID, np.uint8); seen[:1000][np.arange(1000) % 100 < 1+own] = 1; first = own and r['scene'] == R[0]['scene']; d[1000:1060] = np.nan if first else 7; dark = r['id'] == 't01_1'; d[100*dark or GRID:] = np.nan; n = int(np.isfinite(d).sum())
            np.savez(f"{base}/{name}/{r['id']}.npz", **{q: x.reshape(36, 48) for q, x in dict(d=d, u=d, v=d, seen=seen).items()}); M = [f"{base}/masks_{name}/{r['id']}{x}.png" for x in ('', '.fit')]; [open(x, 'w').write(os.path.basename(x)) for x in M]; Q.append(dict(id=r['id'], set=r['set'], kind=r['set'], scene=r['scene'], ok=not dark, cover=round(n/GRID, 4), see_through=['5-10'] if first else [], lost='10%'*dark, code=code, detector='D', **dict(zip(MADE, map(sha, (*M, f"{base}/{name}/{r['id']}.npz"))))))
        for f, x in (('photos', R), ('truth', Q)):
            with open(f'{base}/{name}/{f}.jsonl', 'w') as h:
                h.writelines(json.dumps(r)+'\n' for r in x)
    return t


SHOW = show


def files():
    """The committed list, then every step on made-up files, then every reason to stop."""
    W = places(); assert len(W) == 217
    def stops(why, f, *a, **k):
        try:
            f(*a, **k)
        except SystemExit as x:
            assert why in str(x), (why, str(x)); return
        assert False, 'did not stop: '+why
    def put(f, x):
        with open(f, 'w') as h:
            h.write(x)
    stops('differ from section 5', places, f'{HOME}/{LIST}', {**COUNT, ('trucks', 'bound'): (124, 26)}); say = lambda *R: '\n'.join(('set,scene,file,reason,message', *(','.join(r) for r in R)))+'\n'; why = REASONS[0]; near = lambda x, y: np.allclose(x, y, atol=1e-6, rtol=0)
    # the limits on missing scenes, with the real list: 6 of 125 and 2 of 50 pass, 7 and 3 do not; motorway, tagged and scored scenes are not counted; two lines on one scene are one scene
    S = {('wanderland', 'f1'): ('g900', False), ('trucks', 'u1'): ('u1', False)}; by = lambda k, u: [(k_, s) for (k_, s), x in W.items() if k_ == k and x['use'] == u]
    with tempfile.TemporaryDirectory() as d:
        m = lambda L, r=why: (put(f'{d}/m', say(*((k, s, 'a.pcd', r, 'x') for k, s in L))), missing(f'{d}/m', W, S))[1]; t6, w2 = by('trucks', 'bound'), by('wanderland', 'bound'); more = by('trucks', 'printed beside')+by('wanderland', 'printed beside')+[('trucks', 'u1'), ('wanderland', 'f1')]
        assert m([]) == {} and len(m(t6[:6]+t6[:1]+w2[:2]+more)) == 6+2+40+2+2; stops('7 of the 125 counted scenes', m, t6[:7]); stops('3 of the 50 counted scenes', m, w2[:3]); stops('not one of the six', m, t6[:1], 'our code crashed'); stops('in no list', m, [('trucks', 'zz')]); stops('in no list', m, [('wanderland', 'u1')])
        put(f'{d}/m', say(('trucks', t6[0][1], '', why, 'x'))); stops('file and message', missing, f'{d}/m', W, S); put(f'{d}/m', 'scene\n'); stops('needs the columns', missing, f'{d}/m', W, S); stops('even if there are none', missing, f'{d}/none', W, S)
    asked, broken = [], set(); X = lambda *R: {('trucks', s): 'x' for s in R}
    def parts(r, root, work, masks):
        asked.append(r['id'])
        if 'fault '+r['id'] in broken:
            x = Exception('cut off'); x.row = lambda k, s: dict(set=k, scene=s, file='x.pcd', reason=REASONS[0], message=str(x), photo=r['id']); raise x
        assert r['id'] not in broken, f'broken file {root}/x'
        with np.load(f"{work}/{r['id']}.npz") as z:
            seen, t = z['seen'].astype(float), z['d']+('other '+r['id'] in broken)
        full = lambda x: (np.where(np.isfinite(t), x, np.nan), t); return dict(a=full(seen*.3), b=full(.01*r['at']), **(dict(c=full(0.)) if r['set'] == 'trucks' else {})), dict(steps=np.int64(7))
    def start(d, trucks, groups, way, places_):
        """A place list with so many truck scenes (the last one shares its place with the one before), groups on foot and motorway scenes; all folders; no missing scene."""
        row = lambda k, s, p, use='bound', **q: {(k, s): dict(dict(place=p, area='', use=use, stored='', lens='', stored_from=''), **q)}; W = {}; [W.update(row('trucks', f't{i:02d}', f'q{min(i, trucks-2):02d}', area='city')) for i in range(trucks)]; [W.update(row('trucks', f'm{i}', f'm{i}', 'printed beside', area='motorway')) for i in range(way)]; [W.update(row('wanderland', f'w{i:02d}', f'g{i:02d}', stored='760', lens='9', stored_from='header')) for i in range(groups)]
        g = types.SimpleNamespace(rows_of=rows, parts=parts, __file__=__file__); base, at = f'{d}/base', f'{d}/home'; os.makedirs(f'{at}/groups'); S = {**{('trucks', f'u{i}'): (f'u{i}', i >= places_) for i in range(places_+2)}, **{('wanderland', f'f{i}'): (f'h{i//2}', False) for i in range(5)}}; t = made_up(base, W, S, g); put(f'{d}/table', ''.join(json.dumps(r)+'\n' for r in t+[dict(t[0], input='wide')])); put(f'{at}/{FOOT}', json.dumps([dict(scene_id=s, group60=p) for (k, s), (p, _) in S.items() if k[0] == 'w'])); put(f'{at}/{ROAD}', json.dumps([dict(scene=s, area='highway' if way else 'city') for (k, s), (_, way) in S.items() if k[0] == 't'])); assert listed(at) == S; put(f'{at}/{GONE}', say()); want = dict(trucks=places_, wanderland=3)
        make = lambda k, W=W, **q: cells('/r', f'{base}/ruler_{k}', q.get('masks', 'm'), f'{base}/cells', q.get('share', '1/1'), g, W); tau_ = lambda *S, W=W, want=want: run(f'{base}/cells', f'{d}/table', *(S or [f'{base}/scored_{k}' for k in PHOTOS]), at=at, W=W, want=want); redo = lambda: (os.path.exists(f'{at}/{SUMS}') and os.remove(f'{at}/{SUMS}'), hashes(base, at)); global show; show = (lambda f: lambda o: (need(os.path.exists(f'{at}/{OUT}'), 'shown before it was written'), f(o)))(SHOW); return W, S, base, at, t, want, make, tau_, redo
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said:
        # 22 truck scenes at 21 places, 3 motorway scenes, 21 groups on foot; one photo of t20 breaks and the scene is named: its good photo still counts. (b) = +-.01; no part of the ruler has (a) but one cell in 100 (10 of 1,060), of the scored: 20 of 1,060, and 20 of 1,000 where the band is lost
        W, S, base, at, t, want, make, tau_, redo = start(d, 22, 21, 3, 4); broken.add('t20_1'); assert make('trucks') == 1 and "FAILED t20_1 AssertionError('broken file <root>/x')" in said.getvalue() and make('wanderland', share='1/2') == 0 and sum(x[0] == 'w' for x in asked) == 33 and make('wanderland', share='2/2') == 0 and sum(x[0] == 'w' for x in asked) == 63
        redo(); put(f'{at}/{GONE}', say(('trucks', 't20', 'x.pcd', why, 'cut off'))); tau_(); o = json.load(open(f'{at}/{OUT}')); s = o['sets']['trucks']; z = lambda n, k: .1*norm.ppf(.5/(1-n/k)); own = ((3*z(20, 1060)**2+z(20, 1000)**2)/4)**.5; A = z(10, 1060)
        assert o['verdict'] == 'RUN ALLOWED' and s['bands_cut'] == ['2-5', '20-40', '40-80'] and near(s['tau_total'], ((A*A+.0001)*21/11.591305+own**2-A*A)**.5) and near(s['scored_photos']['a'], own) and s['n'] == 21 and o['missing_scenes'] == {'t20': '1 of 2 photos missing; x.pcd: '+why} and o['detector'] == 'D' and o['truth_code'] == sha(__file__) and o['sha256']['x6_truth.py that made the cells'] == [o['truth_code']]
        assert o['slots']['TruckScenes']['cut_bands'] == s['bands_cut'] and o['slots']['TruckScenes']['motorway_tau_total'] == s['beside']['motorway_slots']['tau_total'] and o['sha256']['ruler_files.sha256'] == sha(f'{at}/{SUMS}') and o['sha256']['ruler_missing.csv'] == sha(f'{at}/{GONE}') and o['sha256']['table'] == sha(f'{d}/table') and s['beside']['lost']['scored, bound']['city']['see_through']['bands'] == {'5-10': 2} and list(s['beside']['lost']) == ['ruler, bound', 'scored, bound', 'ruler, printed beside', 'scored, printed beside'] and s['beside']['motorway_slots']['n'] == 3
        assert 't20 (1 of 2 photos missing' in said.getvalue() and 'RUN ALLOWED' in said.getvalue() and '(a) over 4 scored places' in said.getvalue(); stops('measured once', tau_)
        # bands: 60 of 1,060 cells lie in 5-10 m. Cut by hand in the ruler file: 1,000 left; where nothing was at 7 m nothing changes. With 10-20 m cut 60 are left: no truth
        k = f'{base}/scored_trucks'; keep = lambda: put(f'{at}/{OUT}', json.dumps(o)); cut = lambda *b: (o['sets']['trucks'].update(bands_cut=list(b)), keep())
        for i, (b, n, left) in enumerate(((('5-10',), 1000, 12), (('10-20', '2-5'), 60, 0), ((), 1060, 12))):
            cut(*b); assert bands(k+'/', f'{d}/b{i}/', at) == 0; Q = rows(f'{d}/b{i}/truth.jsonl'); q = Q[-1]
            with np.load(f"{d}/b{i}/{q['id']}.npz") as z_:
                assert np.isfinite(z_['d']).sum() == np.isfinite(z_['u']).sum() == n == q['cells'] and z_['seen'].sum() == (20 if n > 60 else 0) and z_['d'].shape == (36, 48)
            assert sum(q['ok'] for q in Q) == left and q['cut'] == list(b) and q['cover'] == round(n/GRID, 4) and q['cover_full'] == round(1060/GRID, 4) and q['ok_full'] and q['code'] == o['truth_code'] and Q[0]['cells'] == (1000 if n > 60 else 0)
        stops('exists', bands, k, f'{d}/b0', at); o['verdict'] = 'NO RUN'; keep(); stops('NO RUN', bands, k, f'{d}/b9', at); o['verdict'] = 'RUN ALLOWED'
        # the 50 mm answer (ok false) stays, but only a file with the hash tau was computed with is taken
        f = f'{k}/truth.jsonl'; b = open(f).read(); put(f, b.replace('"ok": true', '"ok": false', 1)); cut('5-10'); stops('not those of', bands, k, f'{d}/b9', at); redo(); stops('not the one tau was computed with', bands, k, f'{d}/b9', at); o['sha256']['ruler_files.sha256'] = sha(f'{at}/{SUMS}'); keep(); assert bands(k, f'{d}/b9', at) == 0 and [q['ok'] for q in rows(f'{d}/b9/truth.jsonl')] == [False]+[True]*11
        o['detector'] = 'E'; keep(); stops('another detector', bands, k, f'{d}/b8', at); assert not os.path.exists(f'{d}/b8') and not os.path.exists(f'{d}/b8.part')
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        # the stops, on fewer files: 6 truck scenes at 5 places, 2 motorway scenes, 2 groups on foot
        W, S, base, at, t, want, make, tau_, redo = start(d, 6, 2, 2, 2); works = [f'{base}/scored_{k}' for k in PHOTOS]; asked.clear(); broken.clear(); broken.add('t02_1'); spoil = lambda s, **q: {**W, s: dict(W[s], **q)}
        stops('without masks nothing', make, 'trucks', masks='none'); stops("nothing was opened: ['t00']", make, 'trucks', {k: x for k, x in W.items() if k[1] != 't00'}); stops("first: x6_lists.py stored: ['w01']", make, 'wanderland', spoil(('wanderland', 'w01'), stored='1520')); stops("stored: ['w00']", make, 'wanderland', spoil(('wanderland', 'w00'), stored_from='predicted')); assert not asked
        csv_ = f'{base}/cells/missing_trucks_1of1.csv'; assert make('trucks') == 1 and open(csv_).read() == 'set,scene,file,reason,message,photo\n'; broken.add('fault t02_1'); assert make('trucks') == 0 and open(csv_).read().split('\n')[1:] == [f'trucks,t02,x.pcd,{REASONS[0]},cut off,t02_1', ''] and missing(csv_, {**W, **{('trucks', f'more{i}'): dict(use='bound') for i in range(20)}}, S) == {('trucks', 't02'): 'x.pcd: '+REASONS[0]}; broken.discard('fault t02_1')
        assert make('trucks') == 1 and make('wanderland') == 0 and 't01_1' not in asked; P = load(f'{base}/cells'); assert len(P) == 21 and P[-1]['photo'] == 'w01_2' and P[0]['photo'] == 'm0_0' and [p['photo'] for p in P if not p['ok']] == ['t01_1'] and near(P[0]['speed'], 10) and np.isnan(P[-1]['speed']); stops('run "hashes"', tau_); redo(); stops('written once', hashes, base, at); stops("lack photos and are not named as missing: ['t02']", tau_)
        # a file that changed after its hash was written, one that came, one that went; a mask that changed before that
        f = f'{base}/scored_trucks/u1_0.npz'; b = open(f, 'rb').read(); put(f, 'x'); stops("1 files are new, gone or not those of groups/ruler_files.sha256: ['scored_trucks/u1_0.npz']", tau_); os.remove(f); stops('1 files are new, gone', tau_); open(f, 'wb').write(b); put(f'{base}/cells/new', ''); stops('1 files are new', tau_); os.remove(f'{base}/cells/new')
        # "hashes" itself: a mask, a fit mask or a truth file that is not the one its line names, or is gone. A photo with a fault has masks but no truth file
        for f in ('masks_ruler_trucks/t00_0.png', 'masks_scored_trucks/u1_0.fit.png', 'scored_wanderland/f1_2.npz'):
            b = open(f'{base}/{f}', 'rb').read(); put(f'{base}/{f}', 'y'); stops(f"1 truth or mask files are not those that truth.jsonl names: ['{f}']", redo); os.remove(f'{base}/{f}'); stops('1 truth or mask files', redo); open(f'{base}/{f}', 'wb').write(b)
        f = f'{base}/ruler_trucks/truth.jsonl'; b = open(f).read(); put(f, b+json.dumps(dict(json.loads(b.split('\n')[0]), id='t02_9', fault='x', npz_sha256=None)).replace(', "npz_sha256": null', '')+'\n'); stops("2 truth or mask files are not those that truth.jsonl names: ['masks_ruler_trucks/t02_9.png', 'masks_ruler_trucks/t02_9.fit.png']", redo); os.remove(f); stops("no truth.jsonl: ['ruler_trucks']", redo); put(f, b)
        redo(); put(f'{at}/{GONE}', say(('trucks', 't02', 'x.pcd', why, 'cut off'))); stops('1 of the 6 counted scenes', tau_); put(f'{at}/{GONE}', say()); stops('side by side', tau_, d+'/elsewhere'); stops('listed scored places', tau_, want=dict(want, trucks=5)); stops('that the photo table does not list', load_scored, [r for r in t if r['photo'] != 'u1_1'], works, S, {}, want)
        # truth made by another version, or not made; then whole files, first with the changed masks
        f = f'{base}/ruler_trucks/truth.jsonl'; b = open(f).read(); put(f, b.replace(sha(__file__), 'old', 1)); stops('another version', make, 'trucks'); put(f, '\n'.join(b.split('\n')[1:])); stops('without a line', make, 'trucks'); put(f, b)
        # another cut than the 65-degree one, in either file; parts that do not lie on the stored truth; cells left over from other truth or masks
        f_ = f'{base}/ruler_trucks/photos.jsonl'; b_ = open(f_).read(); put(f_, b_.replace('"kind": "trucks"', '"kind": "wide_trucks"', 1)); stops('not the 65-degree cut', make, 'trucks'); put(f_, b_); put(f, b.replace('"kind": "trucks"', '"kind": "wide_trucks"', 1)); stops('not the 65-degree cut', make, 'trucks'); put(f, b); f_ = f'{base}/scored_wanderland/truth.jsonl'; b_ = open(f_).read(); put(f_, b_.replace('"kind": "wanderland"', '"kind": "straight"', 1)); stops('a photo of the kind straight', load_scored, t, works, S, {}, want); put(f_, b_)
        asked.clear(); broken.clear(); broken.add('other t02_1'); stops('t02_1: part (a) does not fit the stored truth', make, 'trucks'); assert not os.path.exists(f'{base}/cells/t02_1.npz'); asked.clear(); broken.clear(); assert make('trucks') == 0 and asked == ['t02_1'] and make('trucks') == 0 and asked == ['t02_1']; q = json.loads(b.split('\n')[0]); [(put(f, b.replace(q[k], 'other')), stops(f"{q['id']}: the cells that are there were made with another truth file or mask", make, 'trucks')) for k in MADE]; put(f, b)
        # the same asked by "tau": a mask, then a cells file of older truth, with a hash list that fits the changed files
        raw = lambda: put(f'{at}/{SUMS}', ''.join(f'{v}  {k}\n' for k, v in sums(base).items())); f = f'{base}/masks_ruler_trucks/t00_0.png'; put(f, 'y'); raw(); stops("mask or truth of 1 photos changed after their truth or cells were made: ['t00_0']", tau_); put(f, 't00_0.png'); f = f'{base}/ruler_trucks/t00_0.npz'; b = open(f, 'rb').read(); np.savez(f, d=np.zeros(3)); raw(); stops('mask or truth of 1 photos', tau_); open(f, 'wb').write(b); redo(); tau_(); o = json.load(open(f'{at}/{OUT}')); assert o['missing_scenes'] == {} and o['verdict'] == 'NO RUN' and o['slots']['TruckScenes']['cut_bands'] is None and o['sets']['trucks']['whole']['n'] == 5 and o['sets']['trucks']['no_run'] == ['only 5 places over the whole range, the minimum is 20', 'no band is left'] and o['sets']['trucks']['beside']['photos_without_truth'] == ['t01_1']
        P = load(f'{base}/cells'); T = load_scored(t, works, S, {}, want); assert check(P, W, T, {}) == {} and len(T) == 8+15 and T[0]['a'].shape == (2, GRID)
        # scored scenes: one photo without truth in the store; named it passes; a scene that is not in the table passes only if it is named
        r = [dict(t[0], photo='u9_0', scene='u9', unit='u9')]; S9 = {**S, ('trucks', 'u9'): ('u9', True)}; stops("scored scenes lack photos and are not named as missing: ['u9']", load_scored, [dict(r[0], motorway=True)]+t, works, S9, {}, want); assert len(load_scored([dict(r[0], motorway=True)]+t, works, S9, X('u9'), want)) == len(load_scored(t, works, S9, X('u9'), want)) == 23; stops("nor named as missing: ['u9']", load_scored, t, works, S9, {}, want); stops('named as missing, but complete', load_scored, t, works, S, X('u1'), want); f9 = {**S, ('wanderland', 'f9'): ('h2', False)}; stops('neither in the photo table nor named', load_scored, t, works, f9, {}, want); assert len(load_scored(t, works, f9, {('wanderland', 'f9'): 'x'}, want)) == 23
        [stops('differ from the lists', load_scored, [dict(r, **q) if r['scene'] == s else r for r in t], works, S, {}, want) for s, q in (('f1', dict(unit='h9')), ('u1', dict(motorway=True)))]; stops('differ from the lists', load_scored, t+r, works, S, {}, want); stops('twice', load_scored, t+t[:1], works, S, {}, want); stops('lacks a field', load_scored, [{k: x for k, x in t[0].items() if k != 'unit'}], works, S, {}, want); stops('two scored folders', load_scored, t, works+works[:1], S, {}, want); stops('different scenes', load_scored, [dict(t[0], scene='u1', unit='u1')]+t[1:], works, S, {}, want)
        # check(): one photo spoiled at a time
        one = lambda f, i=0: [dict(p, **f(p)) if j == i % len(P) else p for j, p in enumerate(P)]; no = lambda why, P=P, W=W, T=T, named={}: stops(why, check, P, W, T, named); deep = lambda **q: lambda p: dict(parts=dict(p['parts'], **q)); a, tr = P[0]['parts']['a'], P[0]['truth']
        def edit(x, i, j, v):
            x = x.copy(); x[i, j] = v; return x
        half = lambda n, i=0: edit(edit(tr, 0, slice(None), 0), 0, slice(i, i+n), 1); more = lambda **q: {**W, ('trucks', 't99'): W['trucks', 't01']}
        no("not in the place list: ['w01']", W={k: x for k, x in W.items() if k[1] != 'w01'}); no('not named as missing', W=more()); assert check(P, more(), T, X('t99')) == {'t99': '2 of 2 photos missing; x'}; no("named as missing, but complete: ['t02']", named=X('t02')); no('twice', P+P[:1]); no('too many', P+[dict(P[0], photo='new')]); no('ruler scenes among the scored', T=T+[dict(T[0], scene='t03')])
        no('two versions', one(lambda p: dict(code='y'))); no('two versions', T=[dict(T[0], code='y')]+T[1:]); no('two detectors', one(lambda p: dict(detector='E'))); no('two detectors', T=[dict(T[0], detector='E')]+T[1:]); no('without masks', one(lambda p: dict(masks=False))); no('without masks', T=[dict(T[0], mask_sha256=None)]+T[1:])
        no('without a distance', one(deep(b=np.array([[.1], [np.nan]])))); no('without a distance', one(deep(b=np.array([[np.inf], [15.]])))); no('wrong parts', one(deep(c=a), -1)); no('wrong parts', one(lambda p: dict(ok=False))); no('wrong parts', one(lambda p: dict(parts={})))
        no('truth cells with a distance', one(lambda p: dict(cover=.6))); no('truth cells with a distance', T=[dict(T[0], cover=.6)]+T[1:]); no('outside the range', one(lambda p: dict(truth=edit(tr, 1, 0, 80.)))); no('outside the range', one(lambda p: dict(truth=edit(tr, 1, 0, 1.99)))); [no('does not fit the stored truth', one(deep(a=x))) for x in (edit(a, slice(None), 1059, np.nan), edit(a, 1, 0, 15.1), edit(a, 0, 50, .1), edit(a, 0, 0, 0), edit(a, 1, 1500, 7))]
        # half of the cells: 530 of 1,060 over the whole range, 30 of 60 in one band; one fewer passes this question (and a ruler photo then fails the next)
        no('half of the cells', one(lambda p: dict(truth=half(530)))); no('does not fit', one(lambda p: dict(truth=half(499)))); no('half of the cells', one(lambda p: dict(truth=half(30, 1000)))); no('does not fit', one(lambda p: dict(truth=half(29, 1000)))); swap = lambda x: T[:2]+[dict(T[2], a=x)]+T[3:]; no('half of the cells', T=swap(half(30, 1000))); no('half of the cells', T=swap(half(530))); check(P, W, swap(half(29, 1000)), {})
        thin = lambda ok, n=172, **q: one(lambda p: dict(truth=edit(tr, 1, slice(n, None), np.nan), cover=round(n/GRID, 4), ok=ok, **q)); no('under 10% of the cells', thin(True)); no('does not fit', thin(True, 173)); check(thin(False, parts={}), W, T, {})
        # places that lose all their scenes: one passes, two do not, motorway places are not counted. A place with a missing photo and no other with truth is lost too; a place that only lost its truth is not. t04 and t05 share a place
        less = lambda *S: [p for p in P if p['scene'] not in S]; assert len(check(less('t03'), W, T, X('t03'))) == 1; no("2 places of TruckScenes have lost all their scenes: ['q02', 'q03']", less('t03', 't02'), named=X('t03', 't02')); assert len(check(less('t03', 't04', 'm0', 'm1'), W, T, X('t03', 't04', 'm0', 'm1'))) == 4
        shared = [p for p in P if p['scene'] not in ('t03', 't04')]+[p for p in P if p['photo'] == 't04_0']; blind = lambda L, *S: [dict(p, ok=False, parts={}) if p['photo'] in S else p for p in L]; check(blind(less('t03'), 't02_0', 't02_1'), W, T, X('t03')); no('2 places of TruckScenes', blind([p for p in less('t03') if p['photo'] != 't02_0'], 't02_1'), named=X('t03', 't02')); assert len(check(blind(shared, 't04_0', 't05_0', 't05_1'), W, T, X('t03', 't04'))) == 2      # t05 is all there but dark: its place is not lost


FAULTS = [  # old text, new text, name. First those from before the rulings
    ('if n < 1:', 'if n < 2:', 'one place has no value'), ('(x == 0).mean(); return', '(x[~np.isnan(x)] == 0).mean(); return', '(a) forgets emptied cells'), ('if kept > .5 else np.inf', 'if kept > .5 else .2', '(a) with a cap instead of no limit'), ("pull(x) if len(x) >= CELLS", "pull(x) if len(x[~np.isnan(x)]) >= CELLS", '(a) missing when all is emptied'), ("[('a', 'b', 'c'), ('a', 'b', 'c_far')]}", "[('a_old', 'b', 'c'), ('a_old', 'b', 'c_far')]}", 'trucks: slot from the old (a)'), ("[('a', 'b')], ", "[('a_old', 'b')], ", 'Wanderland: slot from the old (a)'),
    ('float(np.median(x))', 'float(np.mean(x))', 'mean over cells'), ('CELLS = 20 ', 'CELLS = 19 ', 'fewest cells'), ('avg(V[S == s]) for s in u', 'V[S == s][0] for s in u', 'one photo per scene'), ("pl = np.array([w[s]['place'] for s in u])", 'pl = u', 'scenes as units'), ('avg(B[place == p]) for p in np.unique(place)', 'B[place == p].sum(0) for p in np.unique(place)', 'sum inside a place'),
    ('for B in (A, A*A)', 'for B in (A, avg(A)*A)', 'no squares'), ('s = q-m*m;', 's = q*1;', 'average not taken off'), ('V = np.stack([q.sum(1),', 'V = np.stack([(q-m*m).sum(1),', 'average taken off the total too'), ('*np.divide(n, n-1), v*', ', v*', 'bound 1 without n/(n-1)'), ('V[:, 1:], .05', 'V[:, 1:], .5', 'median instead of the 5% point'), ('tau=b.max(0)', 'tau=b.min(0)', 'the smaller bound'), ('tau=b.max(0)', 'tau=b[0]', 'bound 1 alone'), ('tau=b.max(0)', 'tau=b[1]', 'bound 2 alone'),
    ('[n, n-1]', '[n, n]', 'degrees of freedom'), ('have.sum(0).min()', 'have.sum(0).max()', 'n of the best part'), ("np.max([t[k] for t in T], 0)", "np.min([t[k] for t in T], 0)", 'the smaller reading of (c)'), ('for r in READ[kind]]; both', 'for r in READ[kind][:1]]; both', 'reading 1 alone'), ('for r in READ[kind]]; both', 'for r in READ[kind][-1:]]; both', 'reading 2 alone'), ('ROOF, LENT = 40, (20, 40)', 'ROOF, LENT = 80, (20, 40)', '(c) read up to 80 m'), ('ROOF, LENT = 40, (20, 40)', 'ROOF, LENT = 40, (10, 20)', 'the wrong band lends its value'),
    ("if lent == lent else y[:0]", "if lent == lent else y", 'far cells without a value forgotten'), ("if lent == lent else y[:0]", "if lent == lent and n >= CELLS else y[:0]", 'under 20 far cells forgotten'), ("y[:0] if n >= CELLS else y", "y[:0] if n else y", 'a few far cells without a value take (c) away'), ("t['n'] >= FEW", "t['n'] > FEW", '10 places not enough for a band'), ('FEW, STOP, CUT, NORUN = 10, 20', 'FEW, STOP, CUT, NORUN = 9, 20', '9 places enough for a band'), ('NORUN = 10, 20', 'NORUN = 10, 19', '19 places enough'), ('NORUN = 10, 20', 'NORUN = 10, 21', '20 places not enough'), ('20, .03, .025', '20, .0301, .025', 'band limit'), ('20, .03, .025', '20, .03, .0252', 'run limit'),
    ("t['tau_place'] is not None and t['tau_place'] <= CUT", "(t['tau_place'] or 0) <= CUT", 'an unreadable band counts as 0'), ("if t is None or up['tau_place'] is None:", 'if 0:', 'an unreadable tau is not said'), ('keep = [b for b in B if passed(bands[name(b)])]', 'keep = B', 'no band is cut'), ('look(enough(inb, keep), w, keep, kind)', 'look(enough(inb, keep), w, B, kind)', 'tau not made again after the cut'), ("*(whole['n'] < STOP)", '*0', 'whole range not counted'), ("*(rest['n'] < STOP)", '*0', 'places after the cut not counted'),
    ("p['ok'] and w[p['scene']]['use'] == u", "p['ok']", 'motorway in the bound'), ('default_rng(SEED)', 'default_rng()', 'no fixed seed'), ("'NO RUN' if why else", "'NO RUN' if len(why) > 1 else", 'one set is enough'), ("need(not lost, f'not in the place list: {lost}')", '0', 'unlisted scenes accepted'), ("need(not lost, f'not in the place list, nothing was opened: {lost}')", '0', 'unlisted scenes opened'), ('need(not open_,', 'need(1,', 'missing scenes accepted'), ("need(not odd, f'named as missing", "need(1, f'named as missing", 'a complete scene may be named as missing'), ('need(not os.path.exists(out)', 'need(1', 'a second look'), ("ok=q['ok'], speed", 'ok=True, speed', 'photos without truth called good'),
    ('        if gone:', '        if gone and p in Q:', 'lost places not named'), ("bad.append(r['id']); print('FAILED', r['id'], repr(x).replace(root, '<root>'), flush=True); gone += [x.row(r['set'], r['scene'])] if hasattr(x, 'row') else []; continue", 'pass', 'a broken photo passes as measured'), ('w.writerows(gone)', 'pass', 'data faults of the ruler cells not handed on'), ('int(len(bad) > len(gone))', '0', 'a crash of ours passes as a data fault'), ("(b[0]-a[0])*1e6", "(b[0]-a[0])*1e3", 'speed'), ("c[0][inside(c[1], F)]", "c[0]", '(c) beyond 40 m read from all cells'), ("near or [LENT]*bool(far)", "near+[LENT]*bool(far)", '(c) takes cells of a cut band'), ("near or [LENT]*bool(far)", "near", '40-80 m alone borrows nothing'),
    ("verdict(R)[0] == 'RUN ALLOWED'; T", "True; T", 'NO RUN, but the slots are filled'), ("{t: x if go else None", "{t: x if go or t[0] == 'm' else None", 'NO RUN, but the motorway slots are filled'), ("{t: x if go else None", "{t: x if not r['no_run'] else None", 'NO RUN empties only the set that fails'),
    # named by the ruling
    ("s[:, 0] = q[:, 0] if size else s[:, 0]; ", '', 'the average of (a) subtracted again'), ("s[:, 0] = q[:, 0] if size", "s[:, 0] = q[:, 0]-m[:, 0]**2/2 if size", 'half of the average of (a) subtracted'), ("d = max(0., s['a']**2", "d = 0*max(0., s['a']**2", '(a) of the scored places not added'), ("max(0., s['a']**2-t['parts']['a']['value']**2)", "s['a']**2-t['parts']['a']['value']**2", 'calmer scored places lower tau'), ('HALF, MISSING, LOST = .5', 'HALF, MISSING, LOST = 0.', 'no floor under the scored cells'), ('look(enough(inb, keep), w, keep, kind)', 'look(inb, w, keep, kind)', '10% not asked again after the cut'),
    ("need(sha(f'{at}/{SUMS}') == o['sha256']", "need(1 or o['sha256']", 'bands: hashes made after tau accepted'),
    # own ones: the scored photos
    ("p['use'] == use and p['ok']", "p['ok']", 'scored motorway photos lift the bound'), ("p['use'] == use and p['ok']", "p['use'] == use", 'scored photos without truth count'), ('[np.array([avg(np.array(v)) for v in s.values()]) for s in L.values()]', '[np.concatenate([np.array(v) for v in s.values()]) for s in L.values()]', 'scored photos not averaged in a scene first'), ('g[:, 0]**2, g[:, 1]]', 'g[:, 0], g[:, 1]]', 'mean of (a) instead of its mean square'), ('i.sum()/np.isfinite(d).sum()', 'i.sum()/d.size', 'share of all cells instead of the truth cells'), ('0, 12) < HALF', '0, 12) <= HALF', 'exactly half of the scored cells is not enough'),
    ('np.sqrt(t[k]**2+d)', "np.sqrt(t[k]**2+d*(k == 'tau_total'))", 'tau_place not lifted'), ('np.sqrt(t[k]**2+d)', 't[k]+np.sqrt(d)', 'lift added without squares'), ("t = up['tau_total']", "t = rest['tau_total']", '.025 asked before the lift'), ('o = dict(**up, ', "o = dict(up, **{k: rest and rest[k] for k in ('tau_total', 'tau_place')}, ", 'slots from before the lift'), ('TENTH*d.size', 'TENTH*np.isfinite(d).sum()', '10% of the truth cells instead of all cells'), ('GRID, TENTH = 48*36, .1', 'GRID, TENTH = 48*36, .0995', '172 of 1,728 cells are enough'), ('GRID, TENTH = 48*36, .1', 'GRID, TENTH = 48*36, .1005', '173 of 1,728 cells are not enough'),
    # own: motorway and far band
    ("*(kind == 'trucks' and min(keep)[0] >= ROOF)", '*0', '40 to 80 m alone may run'), ('look(enough(beside, use), w, use, kind)[0]', 'look(beside, w, B, kind)[0]', 'motorway value from before the cut'), ('look(enough(beside, use), w, use, kind)[0]', 'look(beside, w, use, kind)[0]', 'motorway: 10% not asked again'), ("road = scored(T, kind, 'printed beside', use)", "road = scored(T, kind, 'bound', use)", 'motorway lifted by the counted places'), ("'cannot be read' if x is None else x", 'x', 'an unreadable motorway bound is an empty slot'),
    # own: lists, missing scenes, files
    ("('trucks', 'bound'): (125, 26)", "('trucks', 'bound'): (124, 26)", 'wrong number of scenes'), ("== k and W.get((k_, s), {}).get('use') == 'bound' for k_, s in o", '== k for k_, s in o', 'missing motorway and scored scenes counted'), ("r['area'] == 'highway')", 'False)', 'scored motorway scenes in the counted places'), ('LOST = .5, .05, 1', 'LOST = .5, .06, 1', 'limit on missing scenes'), ('LOST = .5, .05, 1', 'LOST = .5, .05, 2', 'two whole places may be missing'), ("need(r['reason'] in REASONS", 'need(1', 'any reason accepted'), ("need(r['file'] and r['message']", 'need(1', 'no file named'), ('need(k in W or k in S', 'need(1', 'unknown scenes named as missing'),
    ("if p['set'] == k and p['ok']}", "if p['set'] == k}", 'a place with a missing and a dark photo is not lost'), ("-{x['place'] for q, x in W.items() if q[0] == k and q not in short}", '', 'a place with a dark scene that is all there counts as lost'), ("need(not odd, f'{len(odd)} files are new", "need(1, f'{len(odd)} files are new", 'changed files accepted'), ('S.keys() | now.keys()', 'S.keys()', 'a new file is not seen'), ('S.keys() | now.keys()', 'now.keys()', 'a lost file is not seen'), ("need(not odd, f'mask or truth of", "need(1, f'mask or truth of", 'masks changed after the truth'), (", 'npz_sha256': '.npz'}", '}', 'cells of another truth file'), ("need(not odd, f'{len(odd)} truth or mask", "need(1, f'{len(odd)} truth or mask", 'hashes: truth and masks not compared'), (" and not (end == '.npz' and q.get('fault'))", '', 'hashes: a photo with a fault needs a truth file'), ("need(not lone, f'masks", "need(1, f'masks", 'hashes: a folder without truth.jsonl passes'), ("need(all(z[k].item() == q[k] for k in MADE)", 'need(1', 'old cells taken'),
    ("[cut65(q) for q in (*R, *Q.values())]; ", '', 'cells of another cut'), ("cut65(q); Q[q['id']] = d, q", "Q[q['id']] = d, q", 'scored truth of another cut'), ("        if o:\n            same(dict(photo=r['id'], parts=o, truth=t))\n", '', 'cells written that do not fit the stored truth'), ("    with open(out, 'x') as f:                  # written first, shown after\n        f.write(x)\n    show(o)\n", "    show(o)\n    with open(out, 'x') as f:\n        f.write(x)\n", 'tau shown before it is written'),
    ("if r.get('input', 'cut') == 'cut'", 'if 1', 'rows of other cuts read'), ("need(got == want", 'need(1', 'listed scored places not counted'), ("need(mine <= S.items()", 'need(1', 'other groups than the scored list'), ("need(not more, f'the scored folders", "need(1, f'the scored folders", 'unlisted photos in the scored folders'), ("need(not gone, f'scored scenes that", "need(1, f'scored scenes that", 'a scored scene is silently missing'), ("need(not both, f'ruler scenes", "need(1, f'ruler scenes", 'a ruler scene among the scored'),
    # own: checks on the stored truth
    ('2*(x[m] != 0).sum() < m.sum()', '2*(x[m] != 0).sum() <= m.sum()', 'half changed accepted'), ('for m in (true, *(inside(d, [b]) for b in B))', 'for m in (true,)', 'half changed in one band accepted'), ("        if p['ok']:\n            same(p)\n", '', 'part (a) not compared with the stored truth'), ("[sound(t, t['a'], t['set']) for t in T]; ", '', 'scored truth not checked'), ("need(len({p['detector'] for p in P+T}) == 1", 'need(1', 'two detectors'), ("need(len({p['code'] for p in P+T}) == 1", "need(len({p['code'] for p in P}) == 1", 'scored truth of another version'), ("need((true == inside(d, B)).all()", 'need(1', 'truth outside the range'),
    ("need(d.size == GRID and true.sum() == round(p['cover']*GRID)", 'need(1', 'number of truth cells not checked'), ("need(masks != 'none'", 'need(1', 'cells without masks'), ("(W[r['set'], r['scene']]['stored_from'], W[r['set'], r['scene']]['stored']) != ('header', str(r['raw_wh'][0]))", "W[r['set'], r['scene']]['stored'] != str(r['raw_wh'][0])", 'a predicted size accepted'), ("need(all(q['code'] == code for q in Q.values())", 'need(1', 'cells from truth of another version'), ('[i-1::n]', '[i::n]', 'a share is left out'), (".replace(root, '<root>')", '', 'a folder name is printed'),
    # own: bands, losses, notes
    ("k: np.where(gone, 0 if k == 'seen' else np.nan, x)", "k: x if k == 'u' else np.where(gone, 0 if k == 'seen' else np.nan, x)", 'bands: u keeps the cut cells'), ("ok=bool(q['ok'] and n >= TENTH*GRID)", "ok=q['ok']", 'bands: 10% not asked again'), ("ok=bool(q['ok'] and n >= TENTH*GRID)", 'ok=bool(n >= TENTH*GRID)', 'bands: the 50 mm answer is lost'), ("need(o['verdict'] == 'RUN ALLOWED'", 'need(1', 'bands: NO RUN accepted'), ("need(not odd, f'{len(odd)} files are not those", "need(1, f'{len(odd)} files are not those", 'bands: changed files accepted'), ("q['detector'] == o['detector'] for q in L", '1 for q in L', 'bands: another detector'),
    ("not any_(v, 'ok') and any(p['lost']", "any(p['lost']", 'losses: a place with truth left counts as lost'), ("if p['lost'] == 'see-through')", "if 'photo' in p['see'])", 'losses: photos that fell under 10% with a lost band not named'), ("p['ok'] and not p['left']", "not p['left']", 'losses: photos lost before the cut counted again'), ("append(np.mean(v)**2)", 'append(np.mean(v))', 'notes: no squares'), ("SPLIT = {'wanderland': ('stored', 'lens')", "SPLIT = {'wanderland': ('stored',)", 'lens sets not printed')]


def spoiled(i):
    """One fault: put in, checks() run, caught or not."""
    src = open(__file__).read(); old, new, name = FAULTS[i]; n = {'__name__': 'fault', '__file__': __file__}; exec(compile(src.replace(old, new, 1), 'fault', 'exec'), n)
    try:
        n['checks']()
    except (Exception, SystemExit) as x:
        return type(x).__name__


def selftest(share='1/1'):
    i, n = map(int, share.split('/')); mine = range(i-1, len(FAULTS), n); checks(); print('rules, files and stops: ok', flush=True); src = open(__file__).read(); top = src[:src.index('\n# ---- made-up cases')]; caught = 0
    for old, _, name in FAULTS:
        need(old in top, f'fault not found in the code: {name}')
    with concurrent.futures.ProcessPoolExecutor(min(16, os.cpu_count() or 1)) as x:
        for k, how in zip(mine, x.map(spoiled, mine)):
            name = FAULTS[k][2]; caught += bool(how); print(f'  caught: {name:60s} {how}' if how else f'  NOT CAUGHT: {name}')
    print(f'{caught} of {len(mine)} faults caught'); return int(caught < len(mine))


def main(argc, *argv):
    m, a = (argv[1:2]+('',))[0], argv[2:]; n = {'selftest': (0, 1), 'cells': (4, 5), 'hashes': (1, 1), 'tau': (3, 99), 'bands': (2, 2)}.get(m); need(n and n[0] <= len(a) <= n[1], 'see the usage lines at the top of this file')
    return {'selftest': selftest, 'cells': cells, 'hashes': hashes, 'tau': run, 'bands': bands}[m](*a) or 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
