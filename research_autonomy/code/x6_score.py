"""Claim 1: the one scoring run. Rules: experiments/X6_claim1/PROTOCOL.md (as of D85), sections 2 to 4, the hand-over of 5, and 6 to 9a. Open choices: NOTES_score.md there.
usage: python x6_score.py selftest [part]                                                         made-up data with known answers; all parts side by side, or one of formulas, files, stops, worlds0 to worlds3
       python x6_score.py score <slots json> <photo table jsonl> <predictions jsonl> <out json>   ONE look, refuses to overwrite
Slots: registered, seed (20261223), detector, depth_pro_2_giant ("run" or "left out"), hashes (model -> hash, printed by x6_predict.py), table_sha256 (printed by x6_table.py), tau_file (path from the research_autonomy folder), tau_sha256,
       sets -> Wanderland: tau_total, tau_place, cut_bands, places, draw_units, quarter_groups, day_blocks; TruckScenes: tau_total, tau_place, cut_bands, motorway_tau_total, motorway_tau_place, places, draw_units.
Table (x6_table.py): one line per photo and input kind (cut = 65 degree cut, wide, straightened). Predictions (x6_predict.py): photo, input (INPUTS), model, e or null, hash. The hashes.json of "x6_predict.py join" lies beside them and names their SHA-256.
e = ln(predicted / true depth), median over a photo's grid cells. Photos equal in a scene, scenes equal in a place, places equal in a set. Sets are never pooled."""
import hashlib
import itertools
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

LINES = {'MoGe': ['metricanything_pointmap', 'moge2'], 'Uni': ['unidepth_v2', 'unik3d']}; MARKED = LINES['MoGe']+LINES['Uni']      # the four models in the marks
APART, GIANT = 'foundationgeo', 'depthpro2_giant'; MODELS = MARKED+[APART, GIANT]             # reported only: they never remove a cell, photo or place from the marks
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUTS = {'main': 'no camera', 'camera': 'true camera given', 'wide': 'wide originals', 'straightened': "makers' straightened photos", 'to40': 'trucks without 40 to 80 m'}
KIND = {'main': 'cut', 'camera': 'cut', 'to40': 'cut', 'wide': 'wide', 'straightened': 'straightened'}      # which photo of the table an input is read on
SEED = 20261223                                # section 6
LEAST = {'Wanderland': 60, 'TruckScenes': 30}                              # draw units: 60-minute groups, map cells
CAMERA = {'Wanderland': 'centre cuts of fisheye photos from a handheld scanner', 'TruckScenes': 'the two front cameras of a truck'}
BAR, REFUTE, LOST, DRAWS = .15, .25, .05, 2000
STORED, SMALL, TRIES = (760, 1520, 3040), 760, 1000                         # stored widths of the raw Wanderland photos; quarter size; random groups left out beside the row without quarter size
SAME, UNREAD = 3, 'cannot be read'                                          # D68: more photos than this with the same error in two columns = a copied file; a motorway bound without a value
EDGES = {'Wanderland': (.5, 1, 2, 4, 8, 16, 30), 'TruckScenes': (2, 5, 10, 20, 40, 80)}
TAUMAX, STOP = .025, .0407                                                 # lead's rule in the head of the plan (D56); the constant of section 9a, C1's stop sites
MARKS = {'M1': ['M1'], 'M2': ['M2'], 'M3': ['M3_less_ruler', 'M3_truth_nearer', 'M3_truth_farther']}      # a mark holds if every lower bound named here is >= BAR
LEVEL = {m: ['level_'+k for k in p] for m, p in MARKS.items()}               # Wanderland: the same bounds once more after levelling, all needed too (section 7)
HALF = {1: 'c_place', 2: 'c'}; HALVES = {1: 'half 1 (the errors rise and fall together from place to place)', 2: 'half 2 (averaging therefore gains less)'}
NO_GIANT = 'Depth Pro 2 giant was left out. On seven exposed sets its gain over MoGe-2 was +23.7% [17.2, 29.4] without and +8.8% [-6.0, 21.0] with the camera.'


def need(ok, why):
    if not ok:
        raise SystemExit('STOP, nothing was scored: '+why)


# ---- section 4: the error of a photo. For the step that writes the prediction lines.
def photo_e(true, pred, ok=True):
    """true: 36 x 48 cells in metres, nan without truth (d of x6_truth.py). pred: model -> the same cells, all models of one photo and input together. ok: the photo has truth by section 4 (`ok` in truth.jsonl); if not, no model has an error. Returns model -> e or None."""
    if not ok:
        return dict.fromkeys(pred)
    assert true.shape == (36, 48) and set(MARKED) <= set(pred) <= set(MODELS); good = lambda p: np.isfinite(p) & (p > 0); ok = np.all([good(p) for p in (true, *(pred[m] for m in MARKED))], 0); o = {}
    for m, p in pred.items():                                              # a cell missing in one of the four is dropped for all; the other two are read on what is left
        k = ok if m in MARKED else ok & good(p); o[m] = float(np.median(np.log(p[k]/true[k]))) if k.sum() >= .1*k.size else None
    return o


# ---- place means, draws, statistics
def has(E, use):
    return np.isfinite(E[:, [MODELS.index(m) for m in use]]).all(1)


def places(T, E, keep, use=MARKED):
    """Photos of `keep` with all models of `use` -> place means (places x models, a model not in `use` may be nan), the draw unit of each place, and (rows, place, weight) of the photos used."""
    i = np.flatnonzero(keep & has(E, use)); _, first, sc = np.unique(T['scene'][i], return_index=True, return_inverse=True); u, at, pl = np.unique(T['unit'][i], return_index=True, return_inverse=True)
    p = 1/np.bincount(sc)[sc]/np.bincount(pl[first])[pl]; X = np.zeros((len(u), E.shape[1])); np.add.at(X, pl, p[:, None]*E[i])
    return X, np.unique(T['draw'][i][at], return_inverse=True)[1], (i, pl, p)


def lines(X, moge=LINES['MoGe']):
    return [X[..., [MODELS.index(m) for m in L]].mean(-1) for L in (moge, LINES['Uni'])]


def draws(D, seed, n=DRAWS):
    """How often each place counts, one row per draw of whole draw units. Row 0 is the data as it is."""
    k = D.max()+1; return np.vstack([np.ones(len(D)), np.random.default_rng(seed).multinomial(k, np.full(k, 1/k), n)[:, D]])


def rank(a, b, W):
    """Spearman per row of W, ranks made again in every draw, ties share the middle rank."""
    n = W.sum(1, keepdims=True)

    def mid(x):
        u, k = np.unique(x, return_inverse=True); w = W @ np.eye(len(u))[k]; return (np.cumsum(w, 1)-w/2)[:, k]-n/2
    r, s = mid(a), mid(b); return (W*r*s).sum(1)/np.sqrt((W*r*r).sum(1)*(W*s*s).sum(1))


def level(a, b, W, small):
    """Section 7, photo size: in every draw each line's mean over the groups with only quarter-size photos is set to its mean over all others. Draws x places, for both lines."""
    n = W.sum(1); w = W*small; k = w.sum(1); off = lambda x: ((w @ x)/np.maximum(k, 1)-(W @ x-w @ x)/np.maximum(n-k, 1))*((k > 0) & (k < n)); return [x-small*off(x)[:, None] for x in (a, b)]


def levelled(a, b, W, small, t):
    """The same lower bounds as in stats(), after levelling."""
    n = W.sum(1); A, B = level(a, b, W, small)

    def order(X):                              # weighted middle ranks; equal values do not occur in measured errors
        o = np.argsort(X, 1); v = np.take_along_axis(W, o, 1); r = np.empty_like(v); np.put_along_axis(r, o, np.cumsum(v, 1)-v/2-n[:, None]/2, 1); return r
    m = lambda x: (W*x).sum(1)/n; p, q, aa, bb, ab = m(A), m(B), m(A*A), m(B*B), m(A*B); V = (aa+bb)/2; v = V-(p*p+q*q)/2; f = lambda u: (ab+u*(p+q)+u*u)/(V+u*(p+q)+u*u); r, s = order(A), order(B); u = t['tau_total']
    return dict(level_M1=np.maximum(np.sqrt(np.maximum((ab-p*q)/v, 0))-t['tau_place']/np.sqrt(v), 0)**2, level_M2=(W*r*s).sum(1)/np.sqrt((W*r*r).sum(1)*(W*s*s).sum(1)), level_M3_less_ruler=f(0)-u*u/V, level_M3_truth_nearer=f(u), level_M3_truth_farther=f(-u))


def span(x):
    return [float(v) for v in (x[0], *np.percentile(x[1:], [2.5, 97.5]))]


def stats(a, b, W, tau=None, small=None):
    """Section 6 for two columns of place errors: [value, lower, upper]. With tau also the three marks of section 7. Truth nearer by tau_total = every error + tau_total. small = which places have only quarter-size photos: then the marks are also read after levelling."""
    m = lambda x: W @ x/W.sum(1); A, B = m(a), m(b); V = (m(a*a)+m(b*b))/2; v = V-(A*A+B*B)/2; cp = (m(a*b)-A*B)/v; cut = lambda c: 1-np.sqrt(np.where(c < -1, np.nan, 1+c)/2)     # how far the average lies below the pooled error sqrt(V)
    moved = lambda t: 2*m((a+t)*(b+t))/(m((a+t)**2)+m((b+t)**2)); c = moved(0); s = dict(c=c, c_place=cp, rank=rank(a, b, W), cut=cut(c), cut_around=cut(cp), average_1=A, average_2=B, gap=B-A)
    if tau:
        t = tau['tau_total']; s.update(M1=np.maximum(np.sqrt(np.maximum(cp, 0))-tau['tau_place']/np.sqrt(v), 0)**2, M2=s['rank'], M3_less_ruler=c-t*t/V, M3_truth_nearer=moved(t), M3_truth_farther=moved(-t))
        s['cut_smallest_c'] = cut(np.min([s[k] for k in MARKS['M3']], 0))
        if small is not None and small.any():
            s.update(levelled(a, b, W, small, tau))
    return {k: span(x) for k, x in s.items()}


def against(a, b, x, W):
    """Section 9: 1 - rms((a + b) / 2) / rms(x), on the draws W. x is one line or one model alone. Below zero = the average of the two lines is worse than x."""
    rms = lambda y: np.sqrt(W @ (y*y)/W.sum(1)); return span(1-rms((a+b)/2)/rms(x))


def holding(s, level=True):
    return [m for m, parts in MARKS.items() if all(s[k][1] >= BAR for k in parts+LEVEL[m]*level if k in s or k in parts)]


def room(a, b, W, small):
    """Section 9: the largest tau_total with which M3 would still hold, and the largest tau_place with which M1 would, in steps of .001 from 0 up to .10. None = the mark does not even hold at 0."""
    n = W.sum(1); m = lambda x: (W*x).sum(1)/n; low = lambda x: np.percentile(x[1:], 2.5); L = []
    for A, B in [(a[None], b[None])]+([level(a, b, W, small)] if small is not None and small.any() else []):
        p, q, ab, V = m(A), m(B), m(A*B), (m(A*A)+m(B*B))/2; L.append((p, q, ab, V, V-(p*p+q*q)/2))
    M3 = lambda t: all(low(x) >= BAR for p, q, ab, V, _ in L for x in ((ab-t*t)/V, *((ab+u*(p+q)+t*t)/(V+u*(p+q)+t*t) for u in (t, -t)))); M1 = lambda t: all(low(np.maximum(np.sqrt(np.maximum((ab-p*q)/v, 0))-t/np.sqrt(v), 0)**2) >= BAR for p, q, ab, _, v in L)
    return {k: max(itertools.takewhile(f, (x/1000 for x in range(101))), default=None) for k, f in (('tau_total', M3), ('tau_place', M1))}


def small_places(T, q):
    """Which places of places() are groups whose photos with truth are all stored at quarter size (by the committed table). None for a set without stored sizes."""
    X, _, (i, pl, _) = q; o = np.zeros(len(X), bool); o[pl] = T['only_small'][i]; return o if o.any() else None


def without_small(T, E, prim, tau, seed, main):
    """Section 8: is a mark lost, or a half refuted, only when the quarter-size scenes are left out? If so, how often do as many random groups do all of the same?"""
    keep = prim & (T['stored'] != SMALL); X, D, _ = q = places(T, E['main'], keep); full, F, _ = p = places(T, E['main'], prim); was = verdict(main); now = verdict(stats(*lines(X), draws(D, seed), tau, small_places(T, q)))
    lost = [m for m in was['marks_held'] if m not in now['marks_held']]; half = [h for h in now['refuted_halves'] if h not in was['refuted_halves']]; o = dict(groups=[len(X), len(full)], marks_lost=lost, halves_refuted=half)
    if lost or half:
        g = np.random.default_rng(seed); a, b = lines(full); s = small_places(T, p); s = np.zeros(len(full), bool) if s is None else s; n = 0
        for _ in range(TRIES):
            i = np.sort(g.permutation(len(full))[:len(X)]); v = verdict(stats(a[i], b[i], draws(np.arange(len(i)), seed), tau, s[i])); n += not set(lost) & set(v['marks_held']) and set(half) <= set(v['refuted_halves'])
        o['same_by_chance'] = n/TRIES
    return o


def verdict(s):
    held = holding(s); half = [h for h, k in HALF.items() if s[k][2] < REFUTE]      # refuted counts, also when all marks hold; it is read without levelling
    return dict(marks_held=held, refuted_halves=half, verdict='refuted, hal'+('f ' if len(half) == 1 else 'ves ')+' and '.join(map(str, half)) if half else 'pass' if len(held) == 3 else 'not shown')


# ---- section 8
def overall(R):
    v = [r['verdict'] for r in R.values()]; return 'REFUTED' if any(x.startswith('refuted') for x in v) else 'PASS' if set(v) == {'pass'} else 'NOT SHOWN'


def size_words(x):
    """The added sentence of section 8, word for word."""
    if not x or not x['marks_lost']+x['halves_refuted']:
        return ''
    m = x['marks_lost']; a = [', '.join(m)+' no longer holds']*bool(m)+[f'half {h} is refuted' for h in x['halves_refuted']]
    return f" In Wanderland, without the scenes whose photos are stored at quarter size ({x['groups'][0]} of {x['groups'][1]} groups left), {' and '.join(a)}. Leaving out as many random groups instead does the same in {100*x['same_by_chance']:.0f}% of {TRIES:,} tries."


def reach(s, cut):
    """The distances left, if bands were cut: ' .5 to 4 and 8 to 30 m'. Empty if none was."""
    if not cut:
        return ''
    e = EDGES[s]; keep = [[a, b] for a, b in zip(e, e[1:]) if f'{a:g}-{b:g}' not in cut]; need(len(keep) == len(e)-1-len(cut) and keep, f'{s}: unknown bands {cut}, or none is left'); J = [keep[0]]
    for a, b in keep[1:]:
        if a == J[-1][1]:
            J[-1][1] = b
        else:
            J.append([a, b])
    return ' and '.join(f'{a:g} to {b:g}' for a, b in J).replace('0.5', '.5')+' m'


def sentence(R):
    """Every row of section 8, in the words of the plan. If bands were cut, the claim names the distances left. A cut is printed twice: from c, and from the smallest of the three values in M3. The added sentence on quarter size stands directly after the result of its set."""
    on = lambda s: f"{s} ({CAMERA[s]}{', only ' if cuts(s) else ''}{reach(s, cuts(s))})"; cuts = lambda s: R[s].get('ruler', {}).get('cut_bands', []); val = lambda s, k: R[s]['main'][k][0]; cut = lambda s: f"{100*val(s, 'cut'):.0f} to {100*val(s, 'cut_smallest_c'):.0f}%"; by = lambda v: [s for s in R if R[s]['verdict'].startswith(v)]; good, bad = by('pass'), by('refuted')
    lost = lambda s: f"not judged, because {100*(1-R[s]['places'][0]/R[s]['places'][1]):.1f}% of its places lacked a prediction"; unread = [s for s in R if 'main' not in R[s]]; more = lambda s: size_words(R[s].get('without_quarter_size'))
    part = 'share part of their size errors from place to place, in sign and size'; share = f'With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) {part}, on '; lies = 'the root mean square error of their average therefore lies only '; than = ' below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean'

    def rest(s):
        if s in unread:
            return f'On {on(s)}: {lost(s)}.'
        r = R[s]; x, held = r['main'], r['marks_held']; f = lambda k: f'{k} %.2f [%.2f, %.2f]' % tuple(x[k])
        if {'M1', 'M2'} <= set(held) and 1 not in r['refuted_halves']:
            out = f"half 1 held (M1 and M2 hold), half 2 {'is refuted' if r['refuted_halves'] else 'is not shown (M3 fails)'}: the lines agree from place to place; their set averages are {val(s, 'average_1'):+.3f} (MoGe) and {val(s, 'average_2'):+.3f} (Uni); the root mean square error of their average still lies {cut(s)} below the pooled error. This is not a pass."
        else:
            out = 'only M3 holds, possibly one common offset on this camera.' if held == ['M3'] else f"{r['verdict']}; marks that hold: {', '.join(held) or 'none'}."
        return f"On {on(s)}: {out} Numbers: {f('c')}, {f('c_place')}, lower bounds "+', '.join(f"{m} {' / '.join('%.2f' % x[k][1] for k in p)}"+(f" ({' / '.join('%.2f' % x[k][1] for k in LEVEL[m])} after levelling)" if LEVEL[m][0] in x else '') for m, p in MARKS.items())+'.'
    if len(good) == len(R):
        return share+'two laser-measured sets that the model papers we could read do not name: '+' and '.join(map(on, R))+f'. {lies.capitalize()}'+' and '.join(f'{cut(s)} ({s})' for s in R)+than+'.'+''.join(map(more, R))
    if bad:
        out = ['The general claim is refuted: '+'; '.join(f"{' and '.join(HALVES[h] for h in R[s]['refuted_halves'])} on {on(s)}" for s in bad)+'.']
        out += [f'On {on(s)} all marks hold, for that set only: with the camera unknown, the two lines {part}, and {lies}{cut(s)}{than}.'+more(s) for s in good]
    elif good:
        out = [f'{share}{on(s)}, and {lies}{cut(s)}{than}; '+', '.join(f"on {on(o)} this was {lost(o) if o in unread else R[o]['verdict']}" for o in R if o != s)+'.'+more(s) for s in good]+['The claim needed both sets, so it is not shown.']
        good = good+unread                                                  # its outcome stands in the sentence, and none of its numbers is printed
    else:
        out = ['The claim is not shown.']
    return ' '.join(out+[rest(s)+more(s) for s in R if s not in good])


# ---- section 9, reported only
def split(T, E, keep, W):
    """One line's squared error (mean of the two lines) = shared by both lines (set, place, photo) + not shared. The place part multiplies different photos of one place."""
    X, _, (i, pl, p) = places(T, E, keep); a, b = lines(E[i]); P = lambda x: np.bincount(pl, p*x); A, B = P(a), P(b); q = np.bincount(pl, p*p); two = q < 1-1e-9
    m = lambda x: W[:, two] @ x[two]/W[:, two].sum(1); V = (m(P(a*a))+m(P(b*b)))/2; s = m(A)*m(B); T_ = m(P(a*b))
    pair = m((A*B-np.bincount(pl, p*p*a*b))/np.where(two, 1-q, 1)); return dict(places=int(two.sum()), **{k: span(x/V) for k, x in dict(shared_set=s, shared_place=pair-s, shared_photo=T_-pair, not_shared=V-T_).items()})


def enough(T, E, keep, use=MARKED):
    """places(), or the reason why a reported table is not made."""
    if not (keep & has(E, use)).any():
        return 'not done: no such data'
    o = places(T, E, keep, use); k = o[1].max()+1; return o if k >= 10 else f'not done: only {k} draw units'


NONE = 'cannot be computed'


def report(T, E, prim, moto, tau, seed, main, ruler):
    five = MODELS[:5]; X, D, _ = q = places(T, E['main'], prim); a, b = lines(X); W = draws(D, seed); foot = (T['stored'][prim] > 0).any()
    o = {'average against each line alone': {n: against(a, b, x, W) for n, x in (('MoGe line', a), ('Uni line', b))}}      # places and draws of the main result

    o['largest tau with which the marks would still hold'] = room(a, b, W, small_places(T, q)); o['marks as measured, before levelling'] = holding(main, False)

    def row(name, inp, keep, moge=LINES['MoGe'], tau=None, use=MARKED, T=T, compare=False):
        q = enough(T, E[inp], keep, use)
        if isinstance(q, str):
            o[name] = q; return
        X, D, (i, _, _) = q; o[name] = s = dict(photos=len(i), places=len(X), draw_units=int(D.max()+1), **stats(*lines(X, moge), draws(D, seed), tau, small_places(T, q) if tau else None))
        if tau and (keep is prim or compare):
            s['marks_changed'] = [m for m in MARKS if (m in holding(s)) != (m in holding(main))]
        s.update({k: NONE for k, x in s.items() if isinstance(x, list) and k != 'marks_changed' and not np.isfinite(x).all()})      # the cut from the smallest value in M3, if a large motorway tau pushes that value under -1
    [row(INPUTS[k], k, prim, tau=tau) for k in ('camera', 'wide', 'to40')]; row(INPUTS['straightened'], 'straightened', prim, tau=tau); row('without MoGe-2', 'main', prim, LINES['MoGe'][:1], tau)
    row('FoundationGeo in MoGe line', 'main', prim, LINES['MoGe']+[APART], tau, five); t = {k: tau.get('motorway_'+k) for k in ('tau_total', 'tau_place')}
    if moto.any() and UNREAD in t.values():
        o['motorway'] = 'not done: the motorway ruler could not be read'
    else:
        row('motorway', 'main', moto, tau=t)
    if isinstance(o['motorway'], dict):                                    # its own ruler beside the row: bounds, measured value, places. A bound above the limit is said and stops nothing
        o['motorway']['ruler'] = dict(t, **ruler, remark=f"the motorway ruler bound tau_total is {t['tau_total']:.4f}, above {TAUMAX}" if t['tau_total'] > TAUMAX else '')
    if foot:
        row('without quarter size', 'main', prim & (T['stored'] != SMALL), tau=tau, compare=True); row('quarter size alone', 'main', prim & (T['stored'] == SMALL)); row('whole recording days drawn', 'main', prim, tau=tau, T=dict(T, draw=T['day']))
    row('indoor', 'main', prim & (T['indoor'] == 1)); row('outdoor', 'main', prim & (T['indoor'] == 0))
    d = T['distance']; k = prim & has(E['main'], MARKED) & np.isfinite(d); mid = np.median(d[k]) if k.any() else np.nan; row('near half', 'main', prim & (d <= mid)); row('far half', 'main', prim & (d > mid)); o['near/far border, m'] = float(mid)
    o['pairs'], o['gain over single model'] = {}, {}
    for use in (MARKED, five):                                             # what needs FoundationGeo is made on the photos that have it
        q = enough(T, E['main'], prim, use); new = MARKED if use is MARKED else [APART]; names = [f'{m} + {n}' for j, n in enumerate(use) for m in use[:j] if n in new]+[f'{APART} + {n} line' for n in LINES if use is five]
        if isinstance(q, str):
            o['pairs'].update(dict.fromkeys(names, q)); o['gain over single model'].update(dict.fromkeys(new, q)); continue
        X, D, _ = q; W = draws(D, seed); a, b = lines(X); col = {**{m: X[:, i] for i, m in enumerate(five)}, 'MoGe line': a, 'Uni line': b}
        o['pairs'].update({n: stats(*(col[x] for x in n.split(' + ')), W) for n in names}); o['gain over single model'].update({m: against(a, b, col[m], W) for m in new})
    X, D, _ = places(T, E['main'], prim); o['split'] = split(T, E['main'], prim, draws(D, seed)); return o


def sizes(T, E, prim, tau, seed, giant):
    """Section 9a, no mark: size error = mean |e| per photo, gains in % over MoGe-2, change in plain points, average e. Each three times: as measured, truth nearer (e + tau) and farther (e - tau) by tau_total."""
    o = {}; call = lambda v: 'above zero' if min(x[1] for x in v) > 0 else 'below zero' if max(x[2] for x in v) < 0 else 'open'
    for x in ('moge2', 'metricanything_pointmap', APART, 'unik3d', 'unidepth_v2', GIANT):
        use = MARKED+[x]; q = enough(T, E['main'], prim & has(E['camera'], use), use)      # one list of photos per model, the same with and without camera
        if isinstance(q, str) or x == GIANT and not giant:
            o[x] = q if giant or x != GIANT else NO_GIANT; continue
        _, D, (i, pl, p) = q; W = draws(D, seed); mean = lambda y: W @ np.bincount(pl, p*y)/W.sum(1); e, ref = ([E[k][i, MODELS.index(m)] for k in ('main', 'camera')] for m in (x, 'moge2')); own = STOP*(x == 'moge2'); v = {}
        for how, t in (('as measured', 0.), ('truth nearer', tau), ('truth farther', -tau)):
            gain = lambda k, c=0.: 100*(1-mean(abs(e[k]+own+t))/mean(abs(ref[k]+c+t))); r = {'without': gain(0), 'with': gain(1), 'change': gain(1)-gain(0)}
            r.update({} if own else {'without, over moge2 plus .0407': gain(0, STOP)}); r.update({'average e without': mean(e[0]+t), 'average e with': mean(e[1]+t)}); v[how] = {k: span(y) for k, y in r.items()}
        o[x] = dict(photos=len(i), places=W.shape[1], draw_units=int(D.max()+1), may_be_called={k: call([y[k] for y in v.values()]) for k in v['as measured'] if 'average' not in k}, **v)
    return o


# ---- reading, with every reason to stop
def holes(x, at='slots'):
    if isinstance(x, dict):
        return [h for k, v in x.items() for h in holes(v, f'{at}.{k}')]
    return [at] if x is None or x == '' or x != x or 'SLOT' in str(x) else []


def ruler_file(S):
    """The hand-over of section 5: the slots must be those of the output file of x6_tau.py. Returns the version of x6_truth.py that made the ruler cells, and the motorway's measured values."""
    p = os.path.join(ROOT, S['tau_file']); need(os.path.exists(p), f'no ruler file {p}'); b = open(p, 'rb').read(); need(hashlib.sha256(b).hexdigest() == S['tau_sha256'], 'the SHA-256 of the ruler file is not that of the SLOT'); t = json.loads(b)
    need(t.get('verdict') == 'RUN ALLOWED', f"the ruler file says {t.get('verdict')}: {'; '.join(t.get('why', []))}"); need(t.get('detector') == S['detector'], 'the detector of the ruler file is not that of the SLOT'); need(t['slots'].keys() == S['sets'].keys(), 'the ruler file has other sets')
    for s, x in t['slots'].items():
        k = sorted(k for k in x.keys() | {k for k in S['sets'][s] if 'tau' in k or k == 'cut_bands'} if x.get(k) != S['sets'][s].get(k) or k not in x); need(not k, f'{s}: {k} in the ruler file and in the SLOT differ'); reach(s, x['cut_bands'])
    code = t.get('truth_code'); need(type(code) is str and code, 'the ruler file does not name one version of x6_truth.py'); m = t['sets']['trucks']['beside']['motorway_slots']; return code, dict(value_total=m['value_total'], value_place=m['value_place'], places=m['n'])


def read(pred, photos, hashes):
    """The prediction lines: input -> photos x models; nan = the model gave nothing, inf = no line. hashes: model -> hash."""
    P, at = {}, {p: i for i, p in enumerate(photos)}
    for r in map(json.loads, open(pred)):
        i = r.get('input', 'main'); k = (str(r['photo']), r['model']); need(i in INPUTS and k[0] in at and k[1] in MODELS, f'unknown prediction line {i} {k}'); need(r['e'] is None or np.isfinite(r['e']), f'{i} {k}: e is not a number'); need(r.get('hash') == hashes.get(k[1]), f'{i} {k}: made with another model or code than the SLOT names')
        E = P.setdefault(i, np.full((len(at), len(MODELS)), np.inf)); j = at[k[0]], MODELS.index(k[1]); need(E[j] == np.inf, f'two lines for {i} {k}'); E[j] = np.nan if r['e'] is None else r['e']
    return P


def listed(slots, table):
    """Slots, ruler file and photo table, with every stop that needs no prediction. x6_predict.py asks this before a model runs. Returns the slots, the table's columns, and which photos have truth in each kind."""
    S = json.load(open(slots)); h = holes(S); need(not h, 'empty SLOT: '+', '.join(h)); gone = {'registered', 'seed', 'hashes', 'detector', 'depth_pro_2_giant', 'sets', 'tau_file', 'tau_sha256', 'table_sha256'}-S.keys(); need(not gone, f'no SLOT {sorted(gone)}')
    need(S['seed'] == SEED, f'the seed is not {SEED}, that of section 6'); need(S['depth_pro_2_giant'] in ('run', 'left out'), 'depth_pro_2_giant must be "run" or "left out"'); giant = S['depth_pro_2_giant'] == 'run'; need(set(MODELS[:5+giant]) <= S['hashes'].keys(), 'a model has no hash'); need(S['sets'].keys() == LEAST.keys(), f'sets must be {list(LEAST)}')
    for s, x in S['sets'].items():
        taus = [k for k in ('tau_total', 'tau_place', 'motorway_tau_total', 'motorway_tau_place') if s == 'TruckScenes' or k[0] == 't']; gone = {*taus, 'places', 'draw_units', 'cut_bands'}-x.keys(); need(not gone, f'{s} has no SLOT {sorted(gone)}'); need(all(k[0] == 'm' and x[k] == UNREAD or type(x[k]) is float and x[k] > 0 for k in taus), f'{s}: tau must be a number above 0'); need(x['tau_total'] <= TAUMAX, f'{s}: tau_total is above {TAUMAX}, so there is no run and the owner is asked first (D56)')
    code, S['motorway_ruler'] = ruler_file(S); b = open(table, 'rb').read(); need(hashlib.sha256(b).hexdigest() == S['table_sha256'], 'the SHA-256 of the photo table is not that of the SLOT')
    A = sorted((json.loads(x) for x in b.decode().splitlines()), key=lambda r: str(r.get('photo'))); need(all({'photo', 'input', 'set', 'unit', 'draw', 'motorway', 'truth', 'cut', 'code', 'detector'} <= r.keys() and type(r['motorway']) is type(r['truth']) is bool for r in A), 'a table row lacks a field')
    need({r['set'] for r in A} <= LEAST.keys(), 'unknown set in the table'); need({r['input'] for r in A} <= set(KIND.values()), 'unknown input in the table'); need(len({(r['photo'], r['input']) for r in A}) == len(A), 'a photo is in the table twice')
    for what, bad in (('cut bands than the SLOT', lambda r: r['cut'] != S['sets'][r['set']]['cut_bands']), ('version of x6_truth.py than the ruler photos', lambda r: r['code'] != code), ('detector than the ruler photos', lambda r: r['detector'] != S['detector'])):
        n = {k: sum(bad(r) for r in A if r['input'] == k) for k in dict.fromkeys(KIND.values())}; need(not any(n.values()), f'photos were made with another {what}: '+', '.join(f'{v} of input "{k}"' for k, v in n.items() if v))
    R = [r for r in A if r['input'] == 'cut']; need(all('scene' in r for r in R if r['set'] == 'Wanderland'), 'Wanderland rows need the scene, scenes are averaged first'); need(all(r.get('distance') is not None for r in R if r['truth']), 'a photo with truth has no distance'); ok = {'cut': np.array([r['truth'] for r in R])}
    for k, all_ in (('wide', lambda r: not r['motorway']), ('straightened', lambda r: r['set'] == 'Wanderland')):      # every photo of the marks has its other forms too, with truth of their own
        x = {r['photo']: r for r in A if r['input'] == k}; want = {r['photo'] for r in R if all_(r)}; need(x.keys() == want, f'input "{k}": {len(want-x.keys())} photos lack a table row, {len(x.keys()-want)} rows are too many'); need(all(x[r['photo']].get(f) == r.get(f) for r in R if r['photo'] in x for f in ('set', 'scene', 'unit')), f'input "{k}": a photo has another place than its cut'); ok[k] = np.array([r['photo'] in x and x[r['photo']]['truth'] for r in R])
    T = {k: np.array([str(r.get(k, r['unit'])) for r in R]) for k in ('photo', 'set', 'scene', 'unit', 'draw')}; T.update({k: np.array([r[k] for r in R]) for k in ('motorway', 'truth')})
    walk = [r for r in R if r['set'] == 'Wanderland']; need(all(r.get('stored') in STORED and r.get('day') for r in walk), f'Wanderland rows need the stored width {STORED} and the block of recording days'); need(all(r.get('stored') is None and r.get('day') is None for r in R if r['set'] != 'Wanderland'), 'stored width and day are for Wanderland only')
    T.update(stored=np.array([r.get('stored') or 0 for r in R]), day=np.array([str(r.get('day') or r['draw']) for r in R])); big = {r['unit'] for r in walk if r['stored'] != SMALL and r['truth']}; T['only_small'] = np.array([r['set'] == 'Wanderland' and r['unit'] not in big for r in R])      # counted after the truth rules: a larger photo without truth gives no error
    T.update({k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in R]) for k in ('indoor', 'distance')})
    for a, b in (('scene', 'unit'), ('unit', 'draw'), ('unit', 'motorway'), ('scene', 'stored'), ('unit', 'day')):
        need(len(set(zip(T['set'], T[a], T[b]))) == len(set(zip(T['set'], T[a]))), f'one {a} belongs to two values of {b}')
    foot = T['set'] == 'Wanderland'; need((T['unit'][foot] == T['draw'][foot]).all() and not T['motorway'][foot].any(), 'Wanderland: the draw unit must be the group itself, and no motorway')
    for s, least in LEAST.items():
        k = len(set(T['draw'][(T['set'] == s) & ~T['motorway']])); need(k >= least, f'{s} has {k} draw units, the minimum is {least}'); need(k == S['sets'][s]['draw_units'], f"{s} has {k} draw units, the SLOT says {S['sets'][s]['draw_units']}")
        k = len(set(T['unit'][(T['set'] == s) & ~T['motorway']])); need(k == S['sets'][s]['places'], f"{s} has {k} places in the table, the SLOT says {S['sets'][s]['places']}: list every place that kept a photo with truth")
        n = k-len(set(T['unit'][(T['set'] == s) & ~T['motorway'] & T['truth']])); need(n == 0, f'{s}: {n} places have no photo with truth. They leave the list before registration (section 3), then count again')
    x = S['sets']['Wanderland']; k = {'quarter_groups': len(set(T['unit'][T['only_small']])), 'day_blocks': len({r['day'] for r in walk})}; need(all(x.get(n) == v for n, v in k.items()), f'Wanderland: the table gives {k}, the SLOTs say {[x.get(n) for n in k]}')
    return S, T, ok


def load(slots, table, pred):
    S, T, ok = listed(slots, table); foot, giant = T['set'] == 'Wanderland', S['depth_pro_2_giant'] == 'run'; P = read(pred, T['photo'], S['hashes'])
    gone = [i for i in INPUTS if i not in P]; need(not gone, f'no predictions for {gone}: the plan reports them and there is no second run')
    for i, E in P.items():                                                 # inf = no line at all: the model run is not finished. nan = the model gave nothing
        want = np.repeat({'main': foot | ~foot, 'straightened': foot, 'to40': ~foot & ~T['motorway']}.get(i, ~T['motorway'])[:, None], len(MODELS), 1); want[:, -1] &= giant and i in ('main', 'camera') and ~T['motorway']
        need(giant or np.isinf(E[:, -1]).all(), 'the SLOT leaves Depth Pro 2 giant out, but there are lines for it'); n = np.isinf(E[want]).sum(); need(n == 0, f'{n} lines are absent for input "{i}": finish the model run first'); E[np.isinf(E)] = np.nan
        need(np.isnan(E[~ok[KIND[i]]]).all(), f'input "{i}" has an error for a photo without truth')
        for j, m in itertools.combinations(range(len(MODELS)), 2):         # D68: a copied file gave a false pass
            n = int((abs(E[:, j]-E[:, m]) < 1e-9).sum()); need(n <= SAME, f'input "{i}": {MODELS[j]} and {MODELS[m]} have the same error on {n} photos')
    n = (abs(P['camera']-P['main']) < 1e-9).sum(0); k = [f'{MODELS[j]} on {n[j]} photos' for j in np.flatnonzero(n > SAME)]; need(not k, 'the run with the true camera equals the run without: '+', '.join(k)); return S, T, P      # to40 may equal main: the band beyond 40 m can be cut


def score(S, T, E):
    R = {}
    for s in LEAST:
        prim, moto = (T['set'] == s) & ~T['motorway'], (T['set'] == s) & T['motorway']; X, D, (i, _, _) = q = places(T, E['main'], prim); n = len(set(T['unit'][prim])); tau = S['sets'][s]
        R[s] = r = dict(photos=[len(i), int(prim.sum())], places=[len(X), n], draw_units=tau['draw_units'], ruler={k: tau[k] for k in ('tau_total', 'tau_place', 'cut_bands')})
        if n-len(X) > LOST*n:
            r['verdict'] = 'not read'; continue
        r['main'] = stats(*lines(X), draws(D, S['seed']), tau, small_places(T, q)); r.update(verdict(r['main']))
        if s == 'Wanderland':
            r['without_quarter_size'] = without_small(T, E, prim, tau, S['seed'], r['main'])
        r['report_only'] = report(T, E, prim, moto, tau, S['seed'], r['main'], S['motorway_ruler']); r['size_table'] = sizes(T, E, prim, tau['tau_total'], S['seed'], S['depth_pro_2_giant'] == 'run')
    return dict(overall=overall(R), sentence=sentence(R), sets=R)


def show(o):
    f = lambda v: v if v == NONE else '%6.2f [%5.2f, %5.2f]' % tuple(v); g = lambda v: v if v == NONE else '%5.1f%% [%5.1f, %5.1f]' % tuple(100*x for x in v); h = lambda v: '%+6.1f [%+6.1f, %+6.1f]' % tuple(v); d = lambda v: '%+.3f [%+.3f, %+.3f]' % tuple(v); three = lambda x: ' '.join(f'{q} {f(x[q])}' for q in ('c', 'c_place', 'rank')); alone = {'average against each line alone': 'line', 'gain over single model': 'model'}
    print(f"OVERALL: {o['overall']}\nWe may write: {o['sentence']}")
    for s, r in o['sets'].items():
        print(f"\n{s}: {r['verdict'].upper()}. Used / listed: photos {r['photos'][0]} / {r['photos'][1]}, places {r['places'][0]} / {r['places'][1]}; {r['draw_units']} draw units. Ruler: tau_total {r['ruler']['tau_total']:.4f}, tau_place {r['ruler']['tau_place']:.4f}, bands cut: {', '.join(r['ruler']['cut_bands']) or 'none'}")
        if 'main' not in r:
            continue
        m = r['main']; [print(f"  {k} {'holds' if k in r['marks_held'] else 'fails'} (lower bound >= {BAR}): "+', '.join(f"{q.replace('_', ' ')} {f(m[q])}" for q in p)+(', after levelling: '+' / '.join(f(m[q]) for q in LEVEL[k]) if LEVEL[k][0] in m else '')) for k, p in MARKS.items()]
        print(f"  c {f(m['c'])}  c_place {f(m['c_place'])}  refuted if an upper bound is < {REFUTE}: c_place = half 1, c = half 2\n  cut from c {g(m['cut'])}, from the smallest value in M3 {g(m['cut_smallest_c'])}. Cut = how far the root mean square error of the average lies below the pooled error of the two lines, not below either line")
        print(f"  Reported only, no mark:\n    set averages: MoGe {d(m['average_1'])}, Uni {d(m['average_2'])}, Uni minus MoGe {d(m['gap'])}; cut around them {g(m['cut_around'])}")
        for k, x in r['report_only'].items():
            if k == 'pairs' or k in alone:
                print(f'    {k}'+(f': how far the root mean square error of the average of the two lines lies below that of the {alone[k]}; below zero = the average is worse' if k in alone else '')); [print(f'      {n:42s}', v if isinstance(v, str) else g(v) if k in alone else three(v)) for n, v in x.items()]
            elif k == 'split':
                print(f"    one line's squared error, {x['places']} places with two photos or more:", ', '.join(f"{q.replace('_', ' ')} {g(v)}" for q, v in x.items() if q != 'places'))
            elif k.startswith('largest tau'):
                print(f'    {k} (steps of .001, up to .10):', ', '.join(f"{q} {'the mark does not hold even at 0' if v is None else '%.3f' % v}" for q, v in x.items())+(' (no second laser checks the scale of the truth on foot)' if s == 'Wanderland' else ''))
            elif not isinstance(x, dict):
                print(f'    {k}: {x}')
            else:
                print(f"    {k:27s} {x['photos']:3d} photos {x['places']:3d} places", three(x), 'cut', g(x['cut']), *([' '.join(f'{q} {f(x[q])}' for z in (MARKS, LEVEL) for p in z.values() for q in p if q in x)] if 'M1' in x else []), *(['marks changed: '+(', '.join(x['marks_changed']) or 'none')] if 'marks_changed' in x else []))
                if 'ruler' in x:
                    q = x['ruler']; print(f"      motorway ruler, {q['places']} places: measured total {q['value_total']:.4f} place {q['value_place']:.4f}, bounds tau_total {q['tau_total']:.4f} tau_place {q['tau_place']:.4f}. {q['remark']}")
        if 'without_quarter_size' in r:
            x = r['without_quarter_size']; print(f"    without quarter size, {x['groups'][0]} of {x['groups'][1]} groups: marks lost {', '.join(x['marks_lost']) or 'none'}, halves refuted only there {x['halves_refuted'] or 'none'}"+(f", the same by chance {x['same_by_chance']:.3f}" if 'same_by_chance' in x else ''))
        print('  Section 9a, reported only, no mark. Gain over moge2 in size error (mean |e| per photo) in %, without and with the true camera; change in plain points; average e in ln units (first model: moge2 itself, without the constant)')
        for x, t in r['size_table'].items():
            print(f"    {'moge2 plus .0407' if x == 'moge2' else x}:", t if isinstance(t, str) else f"{t['photos']} photos, {t['places']} places")
            for how in ('as measured', 'truth nearer', 'truth farther') if isinstance(t, dict) else ():
                print(f'      {how:14s}', '; '.join(f"{k} {(d if 'average' in k else h)(v)}" for k, v in t[how].items()))
            if isinstance(t, dict):
                print('      may be called ', '; '.join(f'{k}: {v}' for k, v in t['may_be_called'].items()))


def joined(pred):
    """The predictions are the whole file that "x6_predict.py join" wrote last: its SHA-256 stands in hashes.json beside it, which join writes after it."""
    f = os.path.join(os.path.dirname(pred), 'hashes.json')
    try:
        h = json.load(open(f))['files']['predictions.jsonl']
    except (FileNotFoundError, ValueError, KeyError):
        h = None
    need(h, f'no finished {f}: "x6_predict.py join" comes first'); need(os.path.exists(pred) and hashlib.sha256(open(pred, 'rb').read()).hexdigest() == h, f'{pred} is not the file that join wrote')


def run(slots, table, pred, out):
    need(not os.path.exists(out), f'{out} exists, there is no second run'); joined(pred); o = score(*load(slots, table, pred))
    o['sha256'] = {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (slots, table, pred, __file__)}
    with open(out, 'x') as f:                                              # written first, shown after
        json.dump(o, f, indent=1)
    show(o)


# ---- made-up data
def world(g, n, c=0., off=(0, 0), sd=.1, fix=0., bad=0, tau=0., cells=None, near=0., push=0.):
    """Errors of two lines at n places, spread sd. c shared, off = set averages, fix = a ruler off by the same amount everywhere, bad = rulers wrong by a factor 2, near = part of a line's own error that is the same in a whole map cell."""
    D = np.arange(n) if cells is None else np.r_[np.arange(cells), g.integers(cells, size=n-cells)]; z = np.sqrt(near)*g.standard_normal((n, 2))[D]+np.sqrt(1-near)*g.standard_normal((n, 2))
    X = sd*(np.sqrt(c)*g.standard_normal((n, 1))+np.sqrt(1-c)*z)+off+fix+tau*g.standard_normal((n, 1)); X[g.choice(n, bad, replace=False)] += np.log(2); X += push*(np.arange(n) < 29)[:, None]*(n == 104); return X, D


def worlds(part, count=300, n=1000):
    """One of four parts of the table; every world has its own seed, so the parts give the same numbers as one long run."""
    kinds = [('unrelated lines', {}, .02, .02), ('one common offset, .1', dict(off=(.1, .1)), .02, .02), ('opposite offsets, .1, sharing .5', dict(c=.5, off=(.1, -.1)), .02, .02), ('five bad rulers', dict(bad=5), .02, .02),
             ('neighbours in one map cell', dict(cells=30, near=.8), .02, .02), ('  same, drawn place by place', dict(cells=30, near=.8), .02, .02), ('true sharing .5, ruler .02', dict(c=.5, tau=.02), .02, .02), ('true sharing .5, ruler .01', dict(c=.5, tau=.01), .01, .01),
             ('ruler off by .02 everywhere', dict(c=.6, sd=.08, off=(-.09, .03), fix=-.02), .02, .012), ('ruler off by .03 everywhere', dict(c=.6, sd=.08, off=(-.09, .03), fix=-.03), .03, .012), ('made-up KITTI', dict(c=.69, sd=.07, off=(-.13, .05), tau=.01), .02, .02),
             ('small photos push both by .1, sharing .35', dict(c=.35, push=.1), .02, .02), ('small photos push both by .1, sharing 0', dict(push=.1), .02, .02)]
    out = {}; part or print(f'{count} made-up runs per line, {n} draws each. 104 places on foot (29 with quarter-size photos only), 75 on trucks (neighbours: 30 map cells, trucks only). Shares of runs.\n{"":34s}|{"both sets":^20s}|{"on foot":^13s}|{"trucks":^13s}|{"trucks, refuted":^15s}|{"trucks, marks held":^20s}|{"pass, M3 without shift":^24s}| true c in the\n'
          f'{"":34s}| pass  ref.  neither| pass   ref. | pass   ref. | half 1 half 2 |   M1    M2    M3   | on foot   trucks       | trucks interval')
    for j, (name, k, total, place) in list(enumerate(kinds))[(0, 4, 7, 10)[part]:(4, 7, 10, 13)[part]]:
        A = []
        for r in range(count):
            g = np.random.default_rng([7, j-(name[0] == ' '), r]); R = {}
            for s, m in (('Wanderland', 104), ('TruckScenes', 75)):
                X, D = world(g, m, **(k if s == 'TruckScenes' else {a: b for a, b in k.items() if a not in ('cells', 'near')})); D = np.arange(m) if name[0] == ' ' else D
                t = stats(X[:, 0], X[:, 1], draws(D, r, n), dict(tau_total=total, tau_place=place), np.arange(m) < 29 if s == 'Wanderland' else None); R[s] = dict(main=t, **verdict(t))
            w, half = [], []
            for x in R.values():
                h = x['marks_held']; w += [x['verdict'] == 'pass', bool(x['refuted_halves'])]; half.append({'M1', 'M2'} <= set(h) and x['verdict'] in ('refuted, half 2', 'not shown'))
            assert sentence(R).count('half 1 held (M1 and M2 hold)') == sum(half); T, F = R['TruckScenes'], R['Wanderland']; old = [not x['refuted_halves'] and all(x['main'][q][1] >= BAR for q in ('M1', 'M2', 'M3_less_ruler')) for x in (F, T)]
            u = np.add(k.get('off', (0, 0)), k.get('fix', 0)); e = k.get('tau', 0)**2; v = k.get('sd', .1)**2; c = T['main']['c']; o = overall(R); true = (k.get('c', 0)*v+e+np.prod(u))/(v+e+np.square(u).mean())
            A.append([o == 'PASS', o == 'REFUTED', o == 'NOT SHOWN', *w, *(h in T['refuted_halves'] for h in HALF), *(m in T['marks_held'] for m in MARKS), *old, c[1] <= true <= c[2]])
        a = out[name.strip()] = np.mean(A, 0); print(f'{name:34s}|%5.2f %5.2f %5.2f  |%5.2f  %5.2f |%5.2f  %5.2f | %5.2f  %5.2f  |%5.2f %5.2f %5.2f   | %5.2f    %5.2f        |' % tuple(a[:14]), '-' if 'bad' in k else '%.2f' % a[14])
    return out


def planted(g, cp, A, B, n=75, same=False):
    """Two columns with exactly this c_place, these averages, spread .1. same = 30 map cells with the same places in each, so no draw differs from another."""
    z = g.standard_normal((20 if same else n, 2)); z = z-z.mean(0); z = z @ np.linalg.inv(np.linalg.cholesky(z.T @ z/len(z))).T; X = .1*np.c_[z[:, 0], cp*z[:, 0]+np.sqrt(1-cp**2)*z[:, 1]]+(A, B)
    return (np.tile(X, (30, 1)), np.repeat(np.arange(30), 20)) if same else (X, np.arange(n))


def rows(g):
    """A made-up world for every row of section 8, from place errors to the sentence."""
    def made(want, held, *a, tau=.02, g=g, size=1, **k):
        X, D = planted(g, *a, **k); X = X*size; s = stats(*X.T, draws(D, 1, 1000), dict(tau_total=tau, tau_place=tau)); v = verdict(s); assert (v['verdict'], ' '.join(v['marks_held'])) == (want, held), (want, held, v, s); return dict(main=s, columns=X.T, places=[75, 75], **v)
    yes = made('pass', 'M1 M2 M3', .85, 0, 0); none = made('not shown', '', .25, 0, 0); two = made('not shown', 'M2 M3', .3, 0, 0, same=True); apart = made('not shown', 'M1 M2', .8, -.07, .07); kitti = made('refuted, half 2', 'M1 M2', .8, -.13, .13); one = made('not shown', 'M3', .15, .1, .1)
    never = made('refuted, half 1', 'M3', -.2, .2, .2); both = made('refuted, halves 1 and 2', '', -.1, 0, 0); all3 = made('refuted, half 2', 'M1 M2 M3', .35, -.0354, .0354, tau=.01, same=True); clash = made('refuted, halves 1 and 2', 'M1 M2 M3', .24, 0, 0, tau=.01, same=True); off = dict(verdict='not read', places=[71, 75])
    uneven = made('pass', 'M1 M2 M3', .726, 0, 0, g=np.random.default_rng(1), size=(.735, 1.325))     # the last review's example: lines .0735 and .1325, pooled .1071, average .0963
    assert np.allclose([all3['main'][k] for k in ('c', 'M3_truth_nearer')], [[(.0035-.0354**2)/(.01+.0354**2)]*3, [(.0035-.0354**2+.0001)/(.01+.0354**2+.0001)]*3])
    a, w = ' on TruckScenes (the two front cameras of a truck)', ' on Wanderland (centre cuts of fisheye photos from a handheld scanner)'; ref, h1, h2 = 'The general claim is refuted: ', *HALVES.values(); agree = 'half 1 held (M1 and M2 hold), half 2 '; range_ = lambda r: '%.0f to %.0f%%' % tuple(100*r['main'][k][0] for k in ('cut', 'cut_smallest_c'))
    than = ' below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean'; both_needed = 'The claim needed both sets, so it is not shown.'; lost = 'not judged, because 5.3% of its places lacked a prediction.'; share = 'share part of their size errors from place to place, in sign and size,'; assert range_(uneven) == '10 to 11%' != range_(yes)
    only = lambda s: f'{s}, and the root mean square error of their average therefore lies only {range_(yes)}{than}; '
    for foot, truck, word, has, hasnt in (
            (yes, uneven, 'PASS', [f'{share} on two laser-measured sets that the model papers we could read do not name:{w[3:]} and{a[3:]}. The root mean square error of their average therefore lies only {range_(yes)} (Wanderland) and 10 to 11% (TruckScenes){than}.'], ['refuted', 'not shown', 'not a pass', 'Numbers']),
            (yes, none, 'NOT SHOWN', [f'With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) {share}{only(w)}{a[1:]} this was not shown. {both_needed} On{a[3:]}: not shown; marks that hold: none. Numbers: c 0.25 ['], ['refuted', 'two laser-measured sets']),
            (off, yes, 'NOT SHOWN', [f'{share}{only(a)}{w[1:]} this was {lost} {both_needed}'], ['refuted', 'On Wanderland', 'Numbers']),
            (none, yes, 'NOT SHOWN', [f'{share}{only(a)}{w[1:]} this was not shown. {both_needed} On{w[3:]}: not shown; marks that hold: none.'], ['refuted', 'On TruckScenes']),
            (yes, kitti, 'REFUTED', [f'{ref}{h2}{a}. On{w[3:]} all marks hold, for that set only: with the camera unknown, the two lines {share} and the root mean square error of their average therefore lies only {range_(yes)}{than}. On{a[3:]}: {agree}is refuted: the lines agree from place to place; their set averages are -0.130 (MoGe) and +0.130 (Uni); the root mean square error of their average still lies {range_(kitti)} below the pooled error. This is not a pass. Numbers: '], [h1, 'With the camera unknown']),
            (yes, all3, 'REFUTED', [ref+h2+a, agree+'is refuted'], [h1]), (never, none, 'REFUTED', [ref+h1+w+'.', 'only M3 holds, possibly one common offset on this camera'], [h2, 'half 1 held']), (both, clash, 'REFUTED', [ref+h1+' and '+h2+w+'; '+h1+' and '+h2+a+'.', 'marks that hold: M1, M2, M3'], ['half 1 held']), (off, kitti, 'REFUTED', [ref+h2+a, f'On{w[3:]}: {lost}'], [h1]),
            (apart, apart, 'NOT SHOWN', ['The claim is not shown. On'+w[3:]+': '+agree+'is not shown (M3 fails)', 'averages are -0.070 (MoGe) and +0.070 (Uni)', f'average still lies {range_(apart)} below the pooled error.'], ['refuted']), (kitti, kitti, 'REFUTED', [h2+w+'; '+h2+a+'.'], [h1]), (yes, apart, 'NOT SHOWN', [f'{a[1:]} this was not shown. {both_needed} On{a[3:]}: {agree}is not shown'], ['refuted']),
            (none, one, 'NOT SHOWN', ['On'+a[3:]+': only M3 holds, possibly one common offset on this camera.'], ['refuted', 'half 1']), (two, off, 'NOT SHOWN', ['marks that hold: M2, M3. Numbers: c 0.30 [0.30, 0.30], c_place 0.30', 'M3 0.26 / ', f'On{a[3:]}: {lost}'], ['half 1', 'common offset']), (off, off, 'NOT SHOWN', [f'The claim is not shown. On{w[3:]}: {lost} On{a[3:]}: {lost}'], ['Numbers', 'half 1'])):
        R = dict(Wanderland=foot, TruckScenes=truck); t = sentence(R); assert overall(R) == word and all(x in t for x in has) and not any(x in t for x in hasnt) and t.count('This is not a pass') == t.count('half 1 held'), (word, has, hasnt, t); assert word != 'REFUTED' or t.startswith(ref)
        n = sum(x['verdict'] == 'pass' for x in R.values()); assert (both_needed in t) == (n == 1 and word == 'NOT SHOWN') and t.count(than) == (n > 0) and t.count(' below the pooled error') == (n > 0)+t.count('half 1 held'), t
        if foot is not off:                    # the added sentence: once, directly after the result on foot, before that of the trucks; nothing else changes
            y = dict(groups=[75, 104], marks_lost=['M1'], halves_refuted=[2], same_by_chance=.034); u, y = sentence(dict(R, Wanderland=dict(foot, without_quarter_size=y))), size_words(y); a_, b_ = u.split(y); assert a_+b_ == t and 'Wanderland' in a_ and 'Wanderland' not in b_ and '. On TruckScenes' not in a_ and (both_needed in b_) == (n == 1 and word == 'NOT SHOWN' and foot['verdict'] == 'pass') and (b_ == '') == (truck['verdict'] == 'pass') and y == ' In Wanderland, without the scenes whose photos are stored at quarter size (75 of 104 groups left), M1 no longer holds and half 2 is refuted. Leaving out as many random groups instead does the same in 3% of 1,000 tries.', u
        assert not any(x in t.replace(h2, '') for x in ('gain', 'lowers', 'veraging', 'not read', 'over 5%')), t                 # wording the plan has dropped (D61, D62)
    # the same example: 10 to 11% below the pooled error, and yet 31% worse than the MoGe line alone. Every draw written out
    a, b = uneven['columns']; W = draws(np.arange(75), 1, 1000); size = lambda x, k: np.sqrt(np.mean(np.repeat(x, k)**2)); hand = lambda x: span(np.array([1-size((a+b)/2, k)/size(x, k) for k in W.astype(int)])); m, u = against(a, b, a, W), against(a, b, b, W)
    assert np.allclose([m, u], [hand(a), hand(b)]) and np.allclose([m[0], u[0]], [1-.0963/.0735, 1-.0963/.1325], atol=.001) and round(100*m[0]) == -31 and m[2] < 0 < u[1]
    bad = dict(yes, marks_held=['M1', 'M3'], refuted_halves=[], verdict='not shown'); assert 'half 1' not in sentence(dict(Wanderland=yes, TruckScenes=bad))      # M1 without M2 is not half 1
    s = {k: [.5, BAR, .9] for k in ('M1', 'M2', *MARKS['M3'])}; s.update(c=[.2, .1, REFUTE], c_place=[.2, .1, REFUTE]); assert verdict(s)['verdict'] == 'pass'       # exactly on the bars
    for k in s:
        v = verdict({**s, k: [.2, BAR-1e-9, REFUTE-1e-9]}); assert v['verdict'] == {'c': 'refuted, half 2', 'c_place': 'refuted, half 1'}.get(k, 'not shown') and v['marks_held'] == [m for m in MARKS if k not in MARKS[m]]


def table_9a():
    """Section 9a by hand: 12 places, each with scene 1 (two photos) and scene 2 (one photo). |e| is taken per photo: MoGe-2's -.1, .1 and -.1 give a size error of .1, not the .05 of the place average."""
    n = 12; T = dict(scene=np.repeat(np.arange(n), 3)*2+np.tile([0, 0, 1], n), unit=np.repeat(np.arange(n), 3), draw=np.repeat(np.arange(n), 3)); f = lambda *v: np.tile(v, n).astype(float); k0, k1, dk, over, a0, a1 = 'without', 'with', 'change', 'without, over moge2 plus .0407', 'average e without', 'average e with'
    E = {k: np.repeat(f(*v)[:, None], len(MODELS), 1) for k, v in dict(main=(-.1, .1, -.1), camera=(-.05, .05, .05)).items()}; E['main'][:, 0] = f(-.02, .02, .06); E['camera'][:, 0] = f(-.1, .1, .1); E['main'][:, 4] = f(-.2, 0, .1); E['camera'][:3, 4] = np.nan; E['main'][:, 5] = np.nan; E['main'][:, 3] = .08
    o = sizes(T, E, np.full(3*n, True), .02, 1, True); q = o['metricanything_pointmap']; assert np.allclose([q['as measured'][x][0] for x in (k0, k1, dk, over, a0, a1)], [60, -100, -160, 100*(1-.04/((.1+.0593)/2)), .03, .05]) and np.isclose(q['truth nearer'][dk][0], 100*(-.11/.06+.05/.09))
    assert q['may_be_called'] == {k0: 'above zero', k1: 'below zero', dk: 'below zero', over: 'above zero'} and o[GIANT] == 'not done: no such data'
    q = o['unik3d']; assert np.allclose([q[h][k0] for h in ('as measured', 'truth nearer', 'truth farther')], [[20]*3, [100*(1-.1/.09)]*3, [100*(1-.06/.11)]*3]) and q['may_be_called'][k0] == 'open'      # above zero as measured, but not with the truth nearer
    q = o[APART]; assert q['photos'] == 33 and q['places'] == 11 and np.allclose([[q[h][x][0] for h in ('as measured', 'truth nearer', 'truth farther')] for x in (k0, a0)], [[0, 100*(1-.11/.09), 100*(1-.10/.11)], [0, .02, -.02]]) and q['may_be_called'][k0] == 'open'
    E = {k: np.full((3*n, len(MODELS)), v) for k, v in dict(main=-.1, camera=.05).items()}; o = sizes(T, E, np.full(3*n, True), .02, 1, False); q = o['moge2']; assert o[GIANT] == NO_GIANT and over not in q['as measured']        # the constant helps a near reading and hurts a far one
    for h, t in (('as measured', 0), ('truth nearer', .02), ('truth farther', -.02)):
        a, b = (100*(1-abs(e+.0407+t)/abs(e+t)) for e in (-.1, .05)); assert np.allclose([q[h][x][0] for x in (k0, k1, dk, a0, a1)], [a, b, b-a, -.1+t, .05+t]) and a > 0 > b


def formulas():
    A = lambda *x: np.array(x, float); g = np.random.default_rng(0)
    # photo: truth in 200 cells of 1,728, one mark model fails in one of them, where another says 99: gone for all. 172 cells left: missing for all, 173: not
    t = np.full((36, 48), np.nan); t.flat[:200] = 2; p = {m: np.full((36, 48), 2.) for m in MODELS}; p['moge2'][:] = 4; p['unik3d'][0, 0] = np.nan; p['unidepth_v2'][0, 0] = 99; r = photo_e(t, p); assert np.isclose(r['moge2'], np.log(2)) and r['unik3d'] == r['unidepth_v2'] == 0
    p['unik3d'].flat[:27] = 0; assert photo_e(t, p)['unik3d'] == 0; p['unik3d'].flat[:28] = 0; assert set(photo_e(t, p).values()) == {None}
    # FoundationGeo fails in most cells: the four keep theirs (moge2 is right only where FoundationGeo has nothing), FoundationGeo itself is missing. With 173 cells it is read on the cells of the four, not on its own
    p = {m: np.full((36, 48), 2.) for m in MODELS}; p[APART].flat[:150] = np.nan; p['moge2'].flat[150:] = 6; r = photo_e(t, p); assert r['moge2'] == 0 and r[APART] is None and r[GIANT] == 0; p[APART][:] = 2; p[APART].flat[:99] = 8; p['unik3d'].flat[:27] = np.nan; p[APART].flat[173:] = 2; r = photo_e(t, p); assert r[APART] == 0 and r == photo_e(t, {k: v for k, v in p.items() if k != GIANT}) | {GIANT: 0}
    # place g1: scene s1 has photos .1 and .3, scene s2 one photo .6: (.2 + .6) / 2 = .4, not the photo mean .333. Photo 4 lacks one model: dropped for all four. Photo 1 lacks FoundationGeo: stays
    T = {k: np.array(list(v)) for k, v in dict(scene='11234', unit='aaabb', draw='xxxyy').items()}; E = np.repeat(A(.1, .3, .6, .2, 9)[:, None], len(MODELS), 1); E[4, 3] = E[0, 4] = np.nan; X, D, (_, _, w) = places(T, E, np.full(5, True)); assert np.allclose(X[:, :4], A(.4, .2)[:, None]) and D.tolist() == [0, 1] and np.allclose(w, [.25, .25, .5, 1])
    X = places(T, E, np.full(5, True), MODELS[:5])[0]; assert np.allclose(X[:, :5], A(.45, .2)[:, None])
    # lines: a line is the mean of its models, FoundationGeo and Depth Pro 2 giant (9) are in neither
    a, b = lines(A(.1, .3, .4, .8, 9, 9)); assert np.isclose(a, .2) and np.isclose(b, .6)
    # section 6 by hand: a = (.1, .3), b = (.2, .2): products .02 + .06, squares .1 and .08, so c = 2 x .08 / .18. b does not move: c_place 0. Truth nearer by .1: (.2, .4) and (.3, .3), c = 2 x .18 / .38. Farther: (0, .2) and (.1, .1), c = 2 x .02 / .06
    s = stats(A(.1, .3), A(.2, .2+1e-9), np.ones((3, 2)), dict(tau_total=.1, tau_place=.1)); assert np.allclose([s[k][0] for k in ('c', 'c_place', 'M1', *MARKS['M3'], 'average_1', 'average_2', 'gap')], [.16/.18, 0, 0, .16/.18-.01/.045, .36/.38, .04/.06, .2, .2, 0], atol=1e-6)
    assert [round(100*(1-np.sqrt((1+c)/2))) for c in (0, .15, .5)] == [29, 24, 13] and np.allclose([s['cut'][0], s['cut_smallest_c'][0], s['cut_around'][0]], 1-np.sqrt((1+A(8/9, 2/3, 0))/2))
    # every draw equals a table with the drawn places written out, with ties; ruler terms made again in the draw; tau goes onto every photo error before anything is averaged
    a, b = np.round(g.standard_normal((2, 40)), 1); b = b+a; D = np.repeat(np.arange(20), 2); W = draws(D, 3, 50); assert (W.sum(1) == 40).all() and (W[:, ::2] == W[:, 1::2]).all(); T = {k: np.repeat(np.arange(40), 2) for k in ('scene', 'unit', 'draw')}; E = np.repeat(np.c_[a, a, b, b, a, a], 2, 0); E[::2, 1] += .4; E[1::2, 1] -= .4
    mid = lambda x: np.array([(x < y).sum()+(x == y).sum()/2 for y in x])
    for w in W[1:]:
        k = w.astype(int); s = stats(a, b, np.vstack([w, w]), dict(tau_total=.2, tau_place=.1)); x, y = np.repeat(a, k), np.repeat(b, k); C = np.cov(x, y, bias=True); v = np.trace(C)/2; V = (x@x+y@y)/80; c = lambda t: (lambda x, y: 2*x@y/(x@x+y@y))(*(np.repeat(z, k) for z in lines(places(T, E+t, np.full(80, True))[0]))); m3 = [x@y/40/V-.04/V, c(.2), c(-.2)]
        assert np.allclose([s[k][0] for k in ('c', 'c_place', 'rank', 'M1', *MARKS['M3'], 'cut_smallest_c', 'cut_around')], [x@y/40/V, C[0, 1]/v, np.corrcoef(mid(x), mid(y))[0, 1], max(np.sqrt(max(C[0, 1]/v, 0))-.1/np.sqrt(v), 0)**2, *m3, 1-np.sqrt((1+min(m3))/2), 1-np.sqrt((1+C[0, 1]/v)/2)])
    small = np.arange(40) < 12; W = draws(np.arange(40), 4, 40); t = dict(tau_total=.2, tau_place=.1); a, b = g.standard_normal((2, 40)); b = b+a+small*2; a = a+small*3
    L = levelled(a, b, W, small, t)
    for j, w in enumerate(W):                  # shift both columns by hand, write the drawn places out, take the marks without levelling
        k = w.astype(int); x, y = (np.repeat(z-small*(np.repeat(z[small], k[small]).mean()-np.repeat(z[~small], k[~small]).mean()), k) for z in (a, b)); q = stats(x, y, np.ones((2, len(x))), t); assert np.allclose([L['level_'+n][j] for p in MARKS.values() for n in p], [q[n][0] for p in MARKS.values() for n in p])
    assert np.allclose([v[0] for v in levelled(a, b, W, ~small, t).values()][1], L['level_M2'][0]) and not any(k.startswith('level') for k in stats(a, b, W, t, np.zeros(40, bool)))
    assert size_words(None) == size_words(dict(groups=[75, 104], marks_lost=[], halves_refuted=[])) == '' and size_words(dict(groups=[75, 104], marks_lost=['M1'], halves_refuted=[], same_by_chance=.552)) == ' In Wanderland, without the scenes whose photos are stored at quarter size (75 of 104 groups left), M1 no longer holds. Leaving out as many random groups instead does the same in 55% of 1,000 tries.'
    # split: planted shares of one line's squared error: set .2, place .3, photo .1, not shared .4
    n = 20000; f = lambda k, *z: np.sqrt(k)*g.standard_normal(z); L = np.sqrt(.2)+np.repeat(f(.3, n, 1), 3, 0)+f(.1, 3*n, 1)+f(.4, 3*n, 2); u = np.repeat(np.arange(n), 3)
    z = split(dict(scene=u, unit=u, draw=u), L[:, [0, 0, 1, 1, 0, 0]], np.full(3*n, True), np.ones((2, n))); assert np.allclose([z[k][0] for k in ('shared_set', 'shared_place', 'shared_photo', 'not_shared')], [.2, .3, .1, .4], atol=.02)
    a, b = g.standard_normal((2, 60))*.05+.12*g.standard_normal(60); W = draws(np.arange(60), 6, 400); small = np.arange(60) < 15; a[small] += .03      # the largest ruler errors, against the marks themselves in every step
    for z, up in ((None, 0), (small, 0), (None, .02), (small, -.05)):    # +.02 and -.03: a common average, so that moving every error counts in M3
        a, b = a+up, b+up; o = room(a, b, W, z); hold = lambda m, **t: m in holding(stats(a, b, W, dict(dict(tau_total=0., tau_place=0.), **t), z)); assert 0 < o['tau_total'] < .1 and 0 < o['tau_place'] < .1
        for m, k in (('M3', 'tau_total'), ('M1', 'tau_place')):
            assert all(hold(m, **{k: x/1000}) for x in range(round(o[k]*1000)+1)) and not hold(m, **{k: o[k]+.001})
    a, b = g.standard_normal((2, 60))*.05+.1; k = room(a, b, W, None)['tau_total']; assert ['M3' in holding(stats(a, b, W, dict(tau_total=x, tau_place=0.))) for x in (k, k+.001)] == [True, False]      # one common offset: here the moved errors decide
    a, b = a-a.mean(), b-b.mean(); assert room(a, -b, W, None) == dict(tau_total=None, tau_place=None)
    assert reach('Wanderland', []) == '' and reach('Wanderland', ['16-30']) == '.5 to 16 m' and reach('Wanderland', ['0.5-1', '4-8']) == '1 to 4 and 8 to 30 m' and reach('TruckScenes', ['40-80']) == '2 to 40 m' and reach('TruckScenes', ['5-10', '20-40']) == '2 to 5 and 10 to 20 and 40 to 80 m'
    x = dict(groups=[75, 104], marks_lost=['M1', 'M3'], halves_refuted=[2], same_by_chance=.031); assert size_words(x) == ' In Wanderland, without the scenes whose photos are stored at quarter size (75 of 104 groups left), M1, M3 no longer holds and half 2 is refuted. Leaving out as many random groups instead does the same in 3% of 1,000 tries.'
    t = np.ones((36, 48)); assert photo_e(t, dict.fromkeys(MARKED, 2*t), False) == dict.fromkeys(MARKED) and photo_e(t, dict.fromkeys(MARKED, 2*t)) == dict.fromkeys(MARKED, float(np.log(2)))      # no truth, no error
    rows(g); table_9a(); print('formulas, draws, section 8, section 9a: ok')


def worlds_ok(part, count=300):
    a = worlds(part, count)
    for k in ('unrelated lines', 'one common offset, .1', 'opposite offsets, .1, sharing .5', 'five bad rulers', 'neighbours in one map cell'):
        assert k not in a or a[k][0] <= .01 and max(a[k][3], a[k][5]) <= .1, k
    for k in ('ruler off by .02 everywhere', 'ruler off by .03 everywhere'):
        assert k not in a or a[k][0] == 0 and max(a[k][3], a[k][5]) <= .03 and a[k][12]+a[k][13] > a[k][3]+a[k][5], k
    if part == 3:
        k = a['made-up KITTI']; assert k[1] == 1 and k[4] == k[6] == 1 and k[7] == 0 and k[8] == 1 and k[9] > .6 and k[10] > .9 and k[11] == 0       # refuted by half 2 alone in every run, M1 and M2 mostly hold
    if part == 2:
        k = a['true sharing .5, ruler .01']; assert k[3] > .5 and k[5] > .5 and k[1] == 0 and k[0] > .3
    if part == 1:
        assert a['neighbours in one map cell'][14] > .88 > a['  same, drawn place by place'.strip()][14]


PARTS = {'formulas': formulas, 'files': lambda: files(), 'stops': lambda: stops(), **{f'worlds{i}': lambda i=i: worlds_ok(i) for i in range(4)}}


def selftest(part=None):
    """All parts side by side, each a process of its own; or one part."""
    if part:
        need(part in PARTS, f'parts: {", ".join(PARTS)}'); PARTS[part](); return 0
    J = {k: subprocess.Popen([sys.executable, __file__, 'selftest', k], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k in PARTS}; T = {k: j.communicate()[0] for k, j in J.items()}; print(''.join(T.values()), end=''); bad = [k for k, j in J.items() if j.returncode]; print('FAILED: '+', '.join(bad) if bad else 'ok'); return int(bool(bad))


def lacking(go, S, T, P, full):
    """FoundationGeo gives nothing on 60% of the photos and on 30 whole truck places, Depth Pro 2 giant is left out: marks, verdict, places and the rows without them stay the same to the last digit. Then FoundationGeo gives nothing at all."""
    gone = {r['photo'] for n, r in enumerate(T) if n % 5 < 3} | {r['photo'] for r in T if r['set'] == 'TruckScenes' and int(r['unit'].lstrip('TrueFals')) < 30}; S = dict(S, depth_pro_2_giant='left out', hashes={k: 'x' for k in MODELS[:5]}); P = [r for r in P if r['model'] != GIANT]
    for name, less in (('most', gone), ('all', {r['photo'] for r in T})):
        o = go(S, T, [dict(r, e=None) if r['model'] == APART and r['photo'] in less else r for r in P], name); assert o['overall'] == full['overall'] and o['sentence'] == full['sentence']
        for s, r in o['sets'].items():
            f = full['sets'][s]; a, b = r['report_only'], f['report_only']; same = lambda x, y: all(x[k] == y[k] for k in x if APART not in k and 'FoundationGeo' not in k); assert all(r[k] == f[k] for k in r if k not in ('report_only', 'size_table')) and same({k: a[k] for k in a if k not in ('pairs', 'gain over single model')}, b) and same(a['pairs'], b['pairs']) and same(a['gain over single model'], b['gain over single model'])
            assert same({k: v for k, v in r['size_table'].items() if k != GIANT}, f['size_table']) and r['size_table'][GIANT] == NO_GIANT; x = [a['FoundationGeo in MoGe line'], a['pairs'][f'{APART} + Uni line'], a['gain over single model'][APART], r['size_table'][APART]]
            assert all(v == 'not done: no such data' for v in x) if name == 'all' else x[0]['photos'] == x[3]['photos'] < f['photos'][0] and x[0]['places'] == len({(t['unit']) for t in T if t['set'] == s and not t['motorway'] and t['photo'] not in less}) and np.isfinite(x[1]['c']).all()


class Made:
    """A made-up world in files. The two models of a line lie a little above and below the line's value, so that no two models are equal; over the two photos of a truck place this cancels. The camera run is half the main run, to40 .4 of it."""
    OFF = dict(zip(MODELS, (.001, -.001, .002, -.002, .003, .004))); SCALE = {'camera': .5, 'to40': .4}; N = (('Wanderland', 70, 3), ('TruckScenes', 78, 2), ('TruckScenes', 30, 2))

    def __init__(self):
        g = np.random.default_rng(0); self.X = {n: planted(g, .8, .02, .01, n)[0] for _, n, _ in self.N}; self.at, self.T = {}, []
        for s, n, m in self.N:
            way = n == 30
            for i, j in itertools.product(range(n), range(m)):
                p = f'{s}{way}{i}_{j}'; self.at[p] = n, i, j; self.T.append(dict(photo=p, set=s, scene=f'{way}{i}s{j//2}', unit=f'{way}{i}', truth=True, draw=f'{way}{i}' if s == 'Wanderland' else f'{way}{i//(3 if way else 2)}', motorway=way, distance=float(i), cut=['16-30'] if s == 'Wanderland' else [], code='v1', detector='x', **(dict(indoor=i < 35, stored=760 if i < 20 or i == 20 and j == 2 else 1520, day=f'd{i//2}') if s == 'Wanderland' else {})))
        self.T[2].update(truth=False, distance=None)                       # one photo without truth, its place stays
        self.P = self.preds({}); m = dict(value_total=.031, value_place=.022, n=38); sets = {s: dict(tau_total=t, tau_place=.008, cut_bands=c, **u) for s, t, c, u in (('Wanderland', .025, ['16-30'], {}), ('TruckScenes', .01, [], dict(motorway_tau_total=.04, motorway_tau_place=.03)))}
        self.tau = dict(verdict='RUN ALLOWED', why=[], detector='x', slots=sets, truth_code='v1', sets=dict(trucks=dict(beside=dict(motorway_slots=m))))
        self.S = dict(registered='made-up', seed=SEED, hashes=dict.fromkeys(MODELS, 'x'), detector='x', depth_pro_2_giant='run', table_sha256='auto', tau_file='auto', tau_sha256='auto', sets={s: dict(x, **(dict(places=78, draw_units=39) if 'motorway_tau_total' in x else dict(places=70, draw_units=70, quarter_groups=20, day_blocks=35))) for s, x in sets.items()})
        self.dir = tempfile.TemporaryDirectory(); self.d = self.dir.name

    def preds(self, X):
        """X: number of places -> other line values for that part. The wide run moves the Uni line."""
        P, none, X = [], {t['photo'] for t in self.T if not t['truth']}, {**self.X, **X}
        for t in self.T:
            n, i, j = self.at[t['photo']]; foot = n == 70
            for q, k in itertools.product(MODELS, INPUTS):
                if (k == 'main' or n != 30) and (q != GIANT or k in ('main', 'camera') and n != 30) and (k not in ('straightened', 'to40') or (k == 'straightened') == foot):
                    e = (X[n][i, int(q in LINES['Uni'])]+self.OFF[q]*(-1)**j)*self.SCALE.get(k, 1)+((.19 if foot else .5) if k == 'wide' and q in LINES['Uni'] else 0); P.append(dict(photo=t['photo'], model=q, input=k, e=None if t['photo'] in none else float(e), hash='x'))
        return P

    def write(self, S, T, P, tau=None):
        """The four files. A table row without `input` stands for the cut and all other forms of its photo. "auto" = the right path or hash."""
        T = [y for r in T for x in [dict(r) if 'input' in r else None] for y in ([x] if x else [dict(r, input=k) for k in ('cut', *['wide']*(not r['motorway']), *['straightened']*(r['set'] == 'Wanderland'))])]; f = {k: f'{self.d}/{k}' for k in ('slots.json', 'table.jsonl', 'pred.jsonl', 'tau.json')}; S = json.loads(json.dumps(S))
        for k, R in (('table.jsonl', T), ('pred.jsonl', P), ('tau.json', [tau or self.tau])):
            with open(f[k], 'w') as h:
                h.writelines(json.dumps(r)+'\n' for r in R)
        sha = lambda k: hashlib.sha256(open(f[k], 'rb').read()).hexdigest(); S.update({k: v for k, v in dict(table_sha256=sha('table.jsonl'), tau_file=f['tau.json'], tau_sha256=sha('tau.json')).items() if S.get(k) == 'auto'})
        with open(f['slots.json'], 'w') as h:
            json.dump(S, h)
        with open(f'{self.d}/hashes.json', 'w') as h:
            json.dump(dict(files={'predictions.jsonl': sha('pred.jsonl')}), h)
        return [f[k] for k in ('slots.json', 'table.jsonl', 'pred.jsonl')]

    def go(self, S, T, P, out, tau=None):
        a = self.write(S, T, P, tau); null, old = open(os.devnull, 'w'), sys.stdout; sys.stdout = null
        try:
            run(*a, f'{self.d}/{out}')
        finally:
            sys.stdout = old; null.close()
        return json.load(open(f'{self.d}/{out}'))


def files():
    """Whole runs on made-up files, twice with rows in another order."""
    made = Made(); go, S, T, P, true, d = made.go, made.S, made.T, made.P, made.X, made.d; edit = lambda f: (lambda x: (f(x), x)[1])(json.loads(json.dumps(S)))
    o = go(S, T, P, 'one'); q = go(S, T[::-1], P[::-1], 'two'); assert o['overall'] == 'PASS' and o['sets'] == q['sets'] and ', only .5 to 16 m)' in o['sentence'] and o['sentence'].count(', only ') == 1
    r, r_, z = (o['sets']['TruckScenes'][k] for k in ('report_only', 'main', 'size_table')); z = z['unik3d']['as measured']; assert r['wide originals']['marks_changed'] == ['M3'] and r['true camera given']['marks_changed'] == [] and r[INPUTS['straightened']] == 'not done: no such data' and r['motorway']['draw_units'] == 10 and len(r['pairs']) == 12 and len(r['gain over single model']) == 5
    u = np.argsort([str(i) for i in range(78)]); a, b = true[78][u].T; W = draws(np.unique([str(i//2) for i in u], return_inverse=True)[1], SEED).astype(int); size = lambda x, k: np.sqrt(np.mean(np.repeat(x, k)**2)); hand = [span(np.array([1-size((a+b)/2, k)/size(x, k) for k in W])) for x in (a, b)]      # places and cells in the order of their names, the seed of section 6
    assert np.allclose([r['average against each line alone'][k] for k in ('MoGe line', 'Uni line')], hand) and np.allclose([x[0] for x in hand], 1-np.sqrt(.009225/np.array([.0104, .0101])))
    k, val = r[INPUTS['to40']], lambda x, *n: [x[y][0] for y in n]; assert k['marks_changed'] == [] and np.isclose(k['average_1'][0], .4*r_['average_1'][0]) and np.isclose(k['c'][0]-k['M3_less_ruler'][0], (r_['c'][0]-r_['M3_less_ruler'][0])/.16) and o['sets']['Wanderland']['report_only'][INPUTS['to40']] == 'not done: no such data'
    m = r['motorway']; c, less, cp, m1, a, b = val(m, 'c', 'M3_less_ruler', 'c_place', 'M1', 'average_1', 'average_2'); assert m['places'] == 30 and 'marks_changed' not in m and np.isclose(np.sqrt(cp)-np.sqrt(m1), .03/np.sqrt(.04**2/(c-less)-(a*a+b*b)/2))      # motorway: its own ruler
    assert np.allclose([r['true camera given']['average_1'][0], z['average e with'][0], z['average e without'][0]], [r_['average_1'][0]/2, z['average e without'][0]/2, r_['average_2'][0]])
    w = o['sets']['Wanderland']; assert w['photos'] == [209, 210]; w, z = w['report_only'], w['size_table']; assert w['indoor']['places'] == 35 and w['near half']['places'] == 36 and w[INPUTS['straightened']]['c'] == o['sets']['Wanderland']['main']['c'] and w[INPUTS['straightened']]['marks_changed'] == [] and len(z) == 6 and z[GIANT]['places'] == 70
    w = w['wide originals']; assert w['marks_changed'] == ['M3'] and w['M3_less_ruler'][1] >= BAR > w['M3_truth_farther'][1]                    # lost only because of the moved truth
    for s, u in (('Wanderland', .025), ('TruckScenes', .01)):
        for v in o['sets'][s]['size_table'].values():
            assert all(np.allclose([v['truth nearer'][k][0], v['truth farther'][k][0]], [v['as measured'][k][0]+u, v['as measured'][k][0]-u]) for k in ('average e without', 'average e with'))
    # stored size: group 20 has a quarter-size scene and a half-size one, so it is not "only small" and stays without its small scene. Days: two groups each, the same place values
    x = o['sets']['Wanderland']['without_quarter_size']; z = w_ = o['sets']['Wanderland']['report_only']; assert x == dict(groups=[50, 70], marks_lost=[], halves_refuted=[]) and z['without quarter size']['places'] == 50 and z['quarter size alone']['places'] == 21 and 'M1' not in z['quarter size alone'] and z['whole recording days drawn']['draw_units'] == 35 and z['whole recording days drawn']['c'][0] == o['sets']['Wanderland']['main']['c'][0] and z['whole recording days drawn']['c'][1:] != o['sets']['Wanderland']['main']['c'][1:]
    assert all(k in o['sets']['Wanderland']['main'] for p in LEVEL.values() for k in p) and not any(k.startswith('level') for k in o['sets']['TruckScenes']['main']) and 'without quarter size' not in o['sets']['TruckScenes']['report_only'] and 'at quarter size' not in o['sentence'] and w_['marks as measured, before levelling'] == ['M1', 'M2', 'M3']
    assert all('level_M1' in z[k] for k in ('wide originals', INPUTS['straightened'], 'true camera given', 'whole recording days drawn')) and 'level_M1' not in z['without quarter size']; T_, E_ = load(*(f'{d}/{k}' for k in ('slots.json', 'table.jsonl', 'pred.jsonl')))[1:]; assert small_places(T_, places(T_, E_['main'], T_['set'] == 'Wanderland')).sum() == 20 and small_places(T_, places(T_, E_['main'], T_['set'] != 'Wanderland')) is None
    k = z['largest tau with which the marks would still hold']; m = o['sets']['Wanderland']['main']; assert .025 < k['tau_total'] < .1 and .008 < k['tau_place'] < .1
    # both lines pushed by .2 in the 20 groups with only small photos, true sharing 0: the marks hold as measured and fail after levelling. The sentence of section 8 then stays away, because no mark holds
    g2 = np.random.default_rng(3); Y = planted(g2, 0., .0, .0, 70)[0]; P2 = made.preds({70: Y+.2*(np.arange(70) < 20)[:, None]}); q = go(S, T, P2, 'pushed'); x = q['sets']['Wanderland']
    assert x['report_only']['marks as measured, before levelling'] == ['M1', 'M2', 'M3'] and x['marks_held'] == [] and x['verdict'] == 'not shown' and 'after levelling' in q['sentence'] and 'no longer' not in q['sentence']
    # sharing only in the small groups, by a push that differs from group to group: levelling does not see it, the added sentence does
    z = g2.standard_normal(70); P2 = made.preds({70: Y+.4*(z*(np.arange(70) < 20))[:, None]}); q = go(S, T, P2, 'random'); x = q['sets']['Wanderland']; y = x['without_quarter_size']
    assert y['marks_lost'] == x['marks_held'] == ['M1', 'M2', 'M3'][:len(x['marks_held'])] and x['marks_held'] and y['same_by_chance'] < .1 and q['sentence'].count(size_words(y)) == 1 and 'Wanderland' not in q['sentence'].split(size_words(y))[1] and '(50 of 70 groups left)' in q['sentence'] and 'of 1,000 tries.' in q['sentence'], (x['verdict'], y, q['sentence'])
    # the other way round: the small photos spoil marks that hold without them. No second chance: nothing about it in the sentence, only in the table
    z = g2.standard_normal((70, 2)); Y = planted(g2, .8, .0, .0, 70)[0]; P2 = made.preds({70: Y+.4*z*(np.arange(70) < 20)[:, None]}); q = go(S, T, P2, 'spoiled'); x = q['sets']['Wanderland']
    assert x['marks_held'] != ['M1', 'M2', 'M3'] and {*x['report_only']['without quarter size']['marks_changed'], *x['marks_held']} == set(MARKS) and x['without_quarter_size'] == dict(groups=[50, 70], marks_lost=[], halves_refuted=[]) and 'quarter size' not in q['sentence'], (x['marks_held'], x['report_only']['without quarter size']['marks_changed'])
    lacking(go, S, T, P, o)
    # the motorway's own ruler: bounds, measured value and places beside the row; above .025 it is said. Without a readable bound only that row falls away. Under .025 nothing is said
    k = o['sets']['TruckScenes']['report_only']['motorway']['ruler']; assert k == dict(tau_total=.04, tau_place=.03, value_total=.031, value_place=.022, places=38, remark='the motorway ruler bound tau_total is 0.0400, above 0.025') and o['sets']['TruckScenes']['ruler'] == dict(tau_total=.01, tau_place=.008, cut_bands=[])
    big = lambda x: x['sets']['TruckScenes'].update(motorway_tau_total=.3); tau = json.loads(json.dumps(made.tau)); tau['slots']['TruckScenes'].update(motorway_tau_total=.3); q = go(edit(big), T, P, 'wild', tau); m = q['sets']['TruckScenes']['report_only']['motorway']; assert m['cut_smallest_c'] == NONE and m['M3_less_ruler'][0] < -1 and np.isfinite(m['cut']).all() and 'NaN' not in open(f'{d}/wild').read()      # a motorway tau so large that no cut can be read from it
    for n, new, want in (('unread', dict(motorway_tau_place=UNREAD), 'not done: the motorway ruler could not be read'), ('calm', dict(motorway_tau_total=.024), '')):
        tau = json.loads(json.dumps(made.tau)); tau['slots']['TruckScenes'].update(new); q = go(edit(lambda x: x['sets']['TruckScenes'].update(new)), T, P, n, tau); a, b = (json.loads(json.dumps(x['sets'])) for x in (o, q)); y = b['TruckScenes']['report_only'].pop('motorway'); a['TruckScenes']['report_only'].pop('motorway')
        assert a == b and q['sentence'] == o['sentence'] and (y == want if n == 'unread' else y['ruler']['remark'] == want and y['M3_less_ruler'] != o['sets']['TruckScenes']['report_only']['motorway']['M3_less_ruler'])
    # a wide photo without truth: its line is empty, only the wide row loses it. Equal errors on three photos are chance, four are a copy (in stops)
    x = T[0]['photo']; T2 = [dict(r, input=k, truth=k != 'wide') for r in T[:1] for k in ('cut', 'wide', 'straightened')]+T[1:]; q = go(S, T2, [dict(r, e=None) if r['photo'] == x and r['input'] == 'wide' else r for r in P], 'thin'); a, b = (z['sets']['Wanderland']['report_only'][INPUTS['wide']]['photos'] for z in (o, q)); assert (a, b) == (209, 208) and q['sets']['Wanderland']['main'] == o['sets']['Wanderland']['main']
    # a group whose larger photo has no truth counts as quarter size only (counted after the truth rules)
    lost = [r['photo'] for r in T if r['unit'] == 'False20' and r['set'] == 'Wanderland' and r['stored'] != 760]; T2 = [dict(r, truth=False, distance=None) if r['photo'] in lost else r for r in T]; T_ = load(*made.write(edit(lambda x: x['sets']['Wanderland'].update(quarter_groups=21)), T2, [dict(r, e=None) if r['photo'] in lost else r for r in P]))[1]; assert len(lost) == 2 and len(set(T_['unit'][T_['only_small']])) == 21
    row, full, P = 'average against each line alone', o['sets']['Wanderland']['report_only'], [dict(r, e=r['e']+.3) if r['input'] == 'camera' and r['model'] in LINES['MoGe'] and r['e'] is not None else r for r in P]      # another camera run: the row of the main run must not move
    for n, word in ((3, 'pass'), (4, 'not read')):                     # 5% of 78 places is 3.9
        lost = {f'TruckScenesFalse{i}_{j}' for i in range(n) for j in range(2)}; q = go(S, T, [dict(r, e=None) if r['photo'] in lost and r['model'] == 'unik3d' else r for r in P], f'lost{n}'); o = q['sets']['TruckScenes']; w = q['sets']['Wanderland']['report_only']; assert w[row] == full[row] and w['true camera given'] != full['true camera given']
        assert ('this was not judged, because 5.1% of its places lacked a prediction. The claim needed both sets' in q['sentence']) == (n == 4) and o['verdict'] == word and o['places'] == [78-n, 78] and ('main' in o) == (n == 3)
    made.dir.cleanup(); print('whole runs on made-up files: ok')


def stops():
    """Every reason to stop, one case each. No case may leave a result file."""
    m = Made(); go, S, T, P = m.go, m.S, m.T, m.P; edit = lambda f: (lambda x: (f(x), x)[1])(json.loads(json.dumps(S)))

    def stops(why, S, T, P, out='x', tau=None):
        try:
            go(S, T, P, out, tau)
        except SystemExit as x:
            assert why in str(x), (why, str(x)); assert out == 'one' or not os.path.exists(f'{m.d}/{out}'); return
        assert False, 'did not stop: '+why
    load(*m.write(S, T, P)); open(f'{m.d}/one', 'w').write('made-up'); stops('no second run', S, T, P, 'one')
    stops('need the stored width', S, [{k: v for k, v in r.items() if k != 'stored'} for r in T], P, 'x'); stops('the SLOTs say', dict(S, sets=dict(S['sets'], Wanderland=dict(S['sets']['Wanderland'], quarter_groups=21))), T, P, 'x'); stops('for Wanderland only', S, [dict(r, stored=760) for r in T], P, 'x'); stops('one scene belongs to two values of stored', S, [dict(r, stored=1520) if r['photo'] == T[1]['photo'] else r for r in T], P, 'x'); stops('one unit belongs to two values of day', S, [dict(r, day='d1') if r['photo'] == T[0]['photo'] else r for r in T], P, 'x')
    # the predictions are not those that join wrote: changed, cut off at the end of a line, or join has not finished
    def after(why, f):
        a = m.write(S, T, P); f(a[2])
        try:
            run(*a, f'{m.d}/x')
        except SystemExit as x:
            assert why in str(x) and not os.path.exists(f'{m.d}/x'), (why, str(x)); return
        assert False, 'did not stop: '+why
    text = lambda f, p: (lambda b: open(p, 'w').write(f(b)))(open(p).read()); after('is not the file that join wrote', lambda p: text(lambda b: b.replace('"e": 0', '"e": 1', 1), p)); after('is not the file that join wrote', lambda p: text(lambda b: b[:b[:-1].rfind('\n')+1], p)); after('is not the file that join wrote', os.remove); after('comes first', lambda p: os.remove(f'{m.d}/hashes.json')); after('comes first', lambda p: text(lambda b: b[:20], f'{m.d}/hashes.json'))
    stops('no second run', S, T, P, 'one'); edit = lambda f: (lambda x: (f(x), x)[1])(json.loads(json.dumps(S)))
    stops('empty SLOT: slots.sets.TruckScenes.tau_place', edit(lambda x: x['sets']['TruckScenes'].update(tau_place=None)), T, P, 'x'); stops('empty SLOT: slots.seed', edit(lambda x: x.update(seed='SLOT')), T, P, 'x'); stops('no SLOT', edit(lambda x: x.pop('detector')), T, P, 'x'); stops('the seed is not 20261223', edit(lambda x: x.update(seed=20261224)), T, P); stops('the seed is not 20261223', edit(lambda x: x.update(seed='20261223')), T, P)
    cut = [r for r in T if r['set'] != 'Wanderland' or int(r['unit'][5:]) < 59]; stops('the minimum is 60', S, cut, P, 'x'); stops('the SLOT says 38', edit(lambda x: x['sets']['TruckScenes'].update(draw_units=38)), T, P, 'x')
    gone = {f'TruckScenesFalse{i}_{j}' for i in range(1, 40, 2) for j in range(2)}; cut = [[r for r in R if r['photo'] not in gone] for R in (T, P)]; assert len({r['draw'] for r in cut[0] if r['set'] == 'TruckScenes' and not r['motorway']}) == 39      # 20 of 78 places left out, all 39 cells kept
    stops('Wanderland: 1 places have no photo with truth', S, [dict(r, truth=False) if r['unit'] == T[0]['unit'] and r['set'] == 'Wanderland' else r for r in T], P, 'x'); stops('for a photo without truth', S, [dict(T[0], truth=False)]+T[1:], P, 'x'); stops('lacks a field', S, [{k: v for k, v in T[0].items() if k != 'truth'}]+T[1:], P, 'x')
    stops('no run and the owner', edit(lambda x: x['sets']['Wanderland'].update(tau_total=.0251)), T, P, 'x'); stops('must be "run" or', edit(lambda x: x.update(depth_pro_2_giant='yes')), T, P, 'x'); stops('leaves Depth Pro 2 giant out', edit(lambda x: x.update(depth_pro_2_giant='left out')), T, P, 'x'); stops('a model has no hash', edit(lambda x: x['hashes'].pop(GIANT)), T, P, 'x')
    stops("no predictions for ['camera']", S, T, [r for r in P if r['input'] != 'camera'], 'x'); stops('1 lines are absent for input "camera"', S, T, [r for r in P if r != next(x for x in P if x['model'] == GIANT and x['input'] == 'camera')], 'x'); stops('1 lines are absent for input "to40"', S, T, [r for r in P if r != next(x for x in P if x['input'] == 'to40')], 'x')
    stops('has 58 places in the table, the SLOT says 78', S, *cut, 'x'); stops("no SLOT ['motorway_tau_place']", edit(lambda x: x['sets']['TruckScenes'].pop('motorway_tau_place')), T, P, 'x'); stops("TruckScenes has no SLOT ['places']", edit(lambda x: x['sets']['TruckScenes'].pop('places')), T, P, 'x')
    stops('lines are absent', S, T, P[1:], 'x'); stops('two lines', S, T, P+P[:1], 'x'); stops('not a number', S, T, [dict(P[0], e=float('nan'))]+P[1:], 'x'); stops('twice', S, T+T[:1], P, 'x')
    stops('one unit belongs to two values of draw', S, T[:-61]+[dict(T[-61], draw='elsewhere')]+T[-60:], P, 'x'); stops('need the scene', S, [{k: v for k, v in T[0].items() if k != 'scene'}]+T[1:], P, 'x')
    # the hand-over of the ruler (section 5): file, hash, verdict, every value, detector, version, for every kind of photo
    ruled = lambda f: (lambda x: (f(x), x)[1])(json.loads(json.dumps(m.tau)))
    stops("no SLOT ['tau_sha256']", edit(lambda x: x.pop('tau_sha256')), T, P); stops("no SLOT ['tau_file']", edit(lambda x: x.pop('tau_file')), T, P); stops("no SLOT ['table_sha256']", edit(lambda x: x.pop('table_sha256')), T, P); stops('no ruler file', edit(lambda x: x.update(tau_file='nowhere.json')), T, P); stops('SHA-256 of the ruler file', edit(lambda x: x.update(tau_sha256='0'*64)), T, P)
    stops('the ruler file says NO RUN: made-up reason', S, T, P, tau=ruled(lambda x: x.update(verdict='NO RUN', why=['made-up reason']))); stops('the detector of the ruler file', edit(lambda x: x.update(detector='y')), T, P); stops('the detector of the ruler file', S, T, P, tau=ruled(lambda x: x.pop('detector')))
    for s, k, v in (('Wanderland', 'tau_total', .0249), ('Wanderland', 'tau_place', .0080001), ('Wanderland', 'cut_bands', []), ('TruckScenes', 'tau_total', .011), ('TruckScenes', 'tau_place', .009), ('TruckScenes', 'cut_bands', ['40-80']), ('TruckScenes', 'motorway_tau_total', .041), ('TruckScenes', 'motorway_tau_place', UNREAD)):
        stops(f"{s}: ['{k}'] in the ruler file and in the SLOT differ", edit(lambda x: x['sets'][s].update({k: v})), T, P)
    stops('empty SLOT: slots.sets.TruckScenes.motorway_tau_total', edit(lambda x: x['sets']['TruckScenes'].update(motorway_tau_total=None)), T, P); stops('must be a number above 0', edit(lambda x: x['sets']['TruckScenes'].update(tau_place=UNREAD)), T, P); stops('must be a number above 0', edit(lambda x: x['sets']['TruckScenes'].update(motorway_tau_place=0.)), T, P)
    stops('does not name one version of x6_truth.py', S, T, P, tau=ruled(lambda x: x.update(truth_code=['v1', 'v2']))); stops('another version of x6_truth.py', S, T, P, tau=ruled(lambda x: x.update(truth_code='v2')))
    full = lambda r: [dict(r, input=k) for k in ('cut', *['wide']*(not r['motorway']), *['straightened']*(r['set'] == 'Wanderland'))]; way = next(i for i, r in enumerate(T) if r['motorway'])
    for i, k in ((0, 'cut'), (0, 'wide'), (0, 'straightened'), (210, 'cut'), (210, 'wide'), (way, 'cut')):
        for f, v, why in (('cut', ['2-5'], 'cut bands than the SLOT'), ('code', 'v2', 'version of x6_truth.py than the ruler photos'), ('detector', 'y', 'detector than the ruler photos')):
            stops(f'photos were made with another {why}: 1 of input "{k}"', S, T[:i]+[dict(r, **{f: v}) if r['input'] == k else r for r in full(T[i])]+T[i+1:], P)
    # D68: the committed table, a copied model, a camera run that is the run without camera
    stops('SHA-256 of the photo table', edit(lambda x: x.update(table_sha256='0'*64)), T, P); a = m.write(S, T, P); h = json.load(open(a[0]))['table_sha256']; best = [r for r in T if not r['photo'].endswith('_1')]; b = {r['photo'] for r in best}; stops('SHA-256 of the photo table', dict(S, table_sha256=h), best, [r for r in P if r['photo'] in b])      # one photo of every place left out of both files
    E = {(r['photo'], r['model'], r['input']): r['e'] for r in P}
    for k in INPUTS:
        for x, y in (('unidepth_v2', 'moge2'), ('moge2', 'metricanything_pointmap'), ('unik3d', APART)):
            stops(f'input "{k}": ', S, T, [dict(r, e=E[r['photo'], y, k]) if (r['model'], r['input']) == (x, k) else r for r in P])
    copy = lambda n, x, k, new: (lambda ph: [dict(r, e=E[(r['photo'], *new)]) if (r['model'], r['input']) == (x, k) and r['photo'] in ph else r for r in P])({t['photo'] for t in T[210:210+n]})
    for x, k, new, why in (('unidepth_v2', 'main', ('moge2', 'main'), 'moge2 and unidepth_v2 have the same error on 4 photos'), ('unik3d', 'camera', ('unik3d', 'main'), 'the run with the true camera equals the run without: unik3d on 4 photos')):
        load(*m.write(S, T, copy(3, x, k, new))); stops(why, S, T, copy(4, x, k, new))
    stops('the run with the true camera equals the run without', S, T, [dict(r, e=E[r['photo'], r['model'], 'main']) if r['input'] == 'camera' else r for r in P]); load(*m.write(S, T, [dict(r, e=E[r['photo'], r['model'], 'main']) if r['input'] == 'to40' else r for r in P]))      # to40 equal to main is right if that band was cut
    # one row per photo and kind; no error without truth, in any kind; hashes of the models
    one = full(T[0]); stops('input "wide": 1 photos lack a table row', S, one[:1]+one[2:]+T[1:], P); stops('input "straightened": 1 photos lack a table row', S, one[:2]+T[1:], P); stops('input "wide": 0 photos lack a table row, 1 rows are too many', S, T[:way]+[dict(T[way], input=k) for k in ('cut', 'wide')]+T[way+1:], P); stops('another place than its cut', S, [one[0], dict(one[1], unit='False1'), one[2]]+T[1:], P); stops('unknown input in the table', S, [dict(one[0], input='raw')]+T[1:], P)
    for k in ('wide', 'straightened'):
        stops(f'input "{k}" has an error for a photo without truth', S, [dict(r, truth=r['input'] != k) for r in one]+T[1:], P)
    stops('input "to40" has an error for a photo without truth', S, T[:210]+[dict(T[210], truth=False, distance=None)]+T[211:], [dict(r, e=None) if r['photo'] == T[210]['photo'] and r['input'] != 'to40' else r for r in P]); stops('a photo with truth has no distance', S, [dict(T[0], distance=None)]+T[1:], P)
    stops('made with another model or code', S, T, [dict(P[0], hash='y')]+P[1:]); stops('made with another model or code', S, T, [{k: v for k, v in P[0].items() if k != 'hash'}]+P[1:]); m.dir.cleanup(); print('every reason to stop: ok')


def main(argc, *argv):
    if argc in (2, 3) and argv[1] == 'selftest':
        return selftest(*argv[2:])
    need(argc == 6 and argv[1] == 'score', 'see the usage lines at the top of this file'); run(*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
