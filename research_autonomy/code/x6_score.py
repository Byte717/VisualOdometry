"""Claim 1: the one scoring run. Rules: experiments/X6_claim1/PROTOCOL.md (as of D62), sections 2, 3, 4 (last lines), 6 to 9a. Open choices and file formats: NOTES_score.md there.
usage: python x6_score.py selftest                                                                made-up data with known answers
       python x6_score.py score <slots json> <photo table jsonl> <predictions jsonl> <out json>   ONE look, refuses to overwrite
e = ln(predicted / true depth), median over a photo's grid cells. Photos equal in a scene, scenes equal in a place, places equal in a set. Sets are never pooled."""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

LINES = {'MoGe': ['metricanything_pointmap', 'moge2'], 'Uni': ['unidepth_v2', 'unik3d']}; MARKED = LINES['MoGe']+LINES['Uni']      # the four models in the marks
APART, GIANT = 'foundationgeo', 'depthpro2_giant'; MODELS = MARKED+[APART, GIANT]             # reported only: they never remove a cell, photo or place from the marks
INPUTS = {'main': 'no camera', 'camera': 'true camera given', 'wide': 'wide originals', 'straightened': "makers' straightened photos", 'to40': 'trucks without 40 to 80 m'}
LEAST = {'Wanderland': 60, 'TruckScenes': 30}                              # draw units: 60-minute groups, map cells
CAMERA = {'Wanderland': 'centre cuts of fisheye photos from a handheld scanner', 'TruckScenes': 'the two front cameras of a truck'}
BAR, REFUTE, LOST, DRAWS = .15, .25, .05, 2000
TAUMAX, STOP = .025, .0407                                                 # lead's rule in the head of the plan (D56); the constant of section 9a, C1's stop sites
MARKS = {'M1': ['M1'], 'M2': ['M2'], 'M3': ['M3_less_ruler', 'M3_truth_nearer', 'M3_truth_farther']}      # a mark holds if every lower bound named here is >= BAR
HALF = {1: 'c_place', 2: 'c'}; HALVES = {1: 'half 1 (the errors rise and fall together from place to place)', 2: 'half 2 (averaging therefore gains less)'}
NO_GIANT = 'Depth Pro 2 giant was left out. On seven exposed sets its gain over MoGe-2 was +23.7% [17.2, 29.4] without and +8.8% [-6.0, 21.0] with the camera.'


def need(ok, why):
    if not ok:
        raise SystemExit('STOP, nothing was scored: '+why)


# ---- section 4: the error of a photo. For the step that writes the prediction lines.
def photo_e(true, pred):
    """true: 36 x 48 cells in metres, nan without truth (d of x6_truth.py). pred: model -> the same cells, all models of one photo and input together. Returns model -> e or None."""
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


def span(x):
    return [float(v) for v in (x[0], *np.percentile(x[1:], [2.5, 97.5]))]


def stats(a, b, W, tau=None):
    """Section 6 for two columns of place errors: [value, lower, upper]. With tau also the three marks of section 7. Truth nearer by tau_total = every error + tau_total."""
    m = lambda x: W @ x/W.sum(1); A, B = m(a), m(b); V = (m(a*a)+m(b*b))/2; v = V-(A*A+B*B)/2; cp = (m(a*b)-A*B)/v; cut = lambda c: 1-np.sqrt((1+c)/2)     # how far the average lies below the pooled error sqrt(V)
    moved = lambda t: 2*m((a+t)*(b+t))/(m((a+t)**2)+m((b+t)**2)); c = moved(0); s = dict(c=c, c_place=cp, rank=rank(a, b, W), cut=cut(c), cut_around=cut(cp), average_1=A, average_2=B, gap=B-A)
    if tau:
        t = tau['tau_total']; s.update(M1=np.maximum(np.sqrt(np.maximum(cp, 0))-tau['tau_place']/np.sqrt(v), 0)**2, M2=s['rank'], M3_less_ruler=c-t*t/V, M3_truth_nearer=moved(t), M3_truth_farther=moved(-t))
        s['cut_smallest_c'] = cut(np.min([s[k] for k in MARKS['M3']], 0))
    return {k: span(x) for k, x in s.items()}


def against(a, b, x, W):
    """Section 9: 1 - rms((a + b) / 2) / rms(x), on the draws W. x is one line or one model alone. Below zero = the average of the two lines is worse than x."""
    rms = lambda y: np.sqrt(W @ (y*y)/W.sum(1)); return span(1-rms((a+b)/2)/rms(x))


def holding(s):
    return [m for m, parts in MARKS.items() if all(s[k][1] >= BAR for k in parts)]


def verdict(s):
    held = holding(s); half = [h for h, k in HALF.items() if s[k][2] < REFUTE]      # refuted counts, also when all marks hold
    return dict(marks_held=held, refuted_halves=half, verdict='refuted, hal'+('f ' if len(half) == 1 else 'ves ')+' and '.join(map(str, half)) if half else 'pass' if len(held) == 3 else 'not shown')


# ---- section 8
def overall(R):
    v = [r['verdict'] for r in R.values()]; return 'REFUTED' if any(x.startswith('refuted') for x in v) else 'PASS' if set(v) == {'pass'} else 'NOT SHOWN'


def sentence(R):
    """Every row of section 8, in the words of the plan. A cut is printed twice: from c, and from the smallest of the three values in M3."""
    on = lambda s: f'{s} ({CAMERA[s]})'; val = lambda s, k: R[s]['main'][k][0]; cut = lambda s: f"{100*val(s, 'cut'):.0f} to {100*val(s, 'cut_smallest_c'):.0f}%"; by = lambda v: [s for s in R if R[s]['verdict'].startswith(v)]; good, bad = by('pass'), by('refuted')
    lost = lambda s: f"not judged, because {100*(1-R[s]['places'][0]/R[s]['places'][1]):.1f}% of its places lacked a prediction"; unread = [s for s in R if 'main' not in R[s]]
    part = 'share part of their size errors from place to place, in sign and size'; share = f'With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) {part}, on '; lies = 'the root mean square error of their average therefore lies only '; than = ' below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean'

    def rest(s):
        if s in unread:
            return f'On {on(s)}: {lost(s)}.'
        r = R[s]; x, held = r['main'], r['marks_held']; f = lambda k: f'{k} %.2f [%.2f, %.2f]' % tuple(x[k])
        if {'M1', 'M2'} <= set(held) and 1 not in r['refuted_halves']:
            out = f"half 1 held (M1 and M2 hold), half 2 {'is refuted' if r['refuted_halves'] else 'is not shown (M3 fails)'}: the lines agree from place to place; their set averages are {val(s, 'average_1'):+.3f} (MoGe) and {val(s, 'average_2'):+.3f} (Uni); the root mean square error of their average still lies {cut(s)} below the pooled error. This is not a pass."
        else:
            out = 'only M3 holds, possibly one common offset on this camera.' if held == ['M3'] else f"{r['verdict']}; marks that hold: {', '.join(held) or 'none'}."
        return f"On {on(s)}: {out} Numbers: {f('c')}, {f('c_place')}, lower bounds "+', '.join(f"{m} {' / '.join('%.2f' % x[k][1] for k in p)}" for m, p in MARKS.items())+'.'
    if len(good) == len(R):
        return share+'two laser-measured sets that the model papers we could read do not name: '+' and '.join(map(on, R))+f'. {lies.capitalize()}'+' and '.join(f'{cut(s)} ({s})' for s in R)+than+'.'
    if bad:
        out = ['The general claim is refuted: '+'; '.join(f"{' and '.join(HALVES[h] for h in R[s]['refuted_halves'])} on {on(s)}" for s in bad)+'.']
        out += [f'On {on(s)} all marks hold, for that set only: with the camera unknown, the two lines {part}, and {lies}{cut(s)}{than}.' for s in good]
    elif good:
        out = [f'{share}{on(s)}, and {lies}{cut(s)}{than}; '+', '.join(f"on {on(o)} this was {lost(o) if o in unread else R[o]['verdict']}" for o in R if o != s)+'.' for s in good]+['The claim needed both sets, so it is not shown.']
        good = good+unread                                                  # its outcome stands in the sentence, and none of its numbers is printed
    else:
        out = ['The claim is not shown.']
    return ' '.join(out+[rest(s) for s in R if s not in good])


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


def report(T, E, prim, moto, tau, seed, main):
    five = MODELS[:5]; X, D, _ = places(T, E['main'], prim); a, b = lines(X); W = draws(D, seed); o = {'average against each line alone': {n: against(a, b, x, W) for n, x in (('MoGe line', a), ('Uni line', b))}}      # places and draws of the main result

    def row(name, inp, keep, moge=LINES['MoGe'], tau=None, use=MARKED):
        q = enough(T, E[inp], keep, use)
        if isinstance(q, str):
            o[name] = q; return
        X, D, (i, _, _) = q; o[name] = s = dict(photos=len(i), places=len(X), draw_units=int(D.max()+1), **stats(*lines(X, moge), draws(D, seed), tau))
        if tau and keep is prim:
            s['marks_changed'] = [m for m in MARKS if (m in holding(s)) != (m in holding(main))]
    [row(INPUTS[k], k, prim, tau=tau) for k in ('camera', 'wide', 'to40')]; row(INPUTS['straightened'], 'straightened', prim); row('without MoGe-2', 'main', prim, LINES['MoGe'][:1], tau)
    row('FoundationGeo in MoGe line', 'main', prim, LINES['MoGe']+[APART], tau, five); row('motorway', 'main', moto, tau={k: tau.get('motorway_'+k) for k in ('tau_total', 'tau_place')})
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


def load(slots, table, pred):
    S = json.load(open(slots)); h = holes(S); need(not h, 'empty SLOT: '+', '.join(h)); gone = {'registered', 'seed', 'hashes', 'detector', 'depth_pro_2_giant', 'sets'}-S.keys(); need(not gone, f'no SLOT {sorted(gone)}')
    need(type(S['seed']) is int, 'the seed is not a whole number'); need(S['depth_pro_2_giant'] in ('run', 'left out'), 'depth_pro_2_giant must be "run" or "left out"'); giant = S['depth_pro_2_giant'] == 'run'; need(set(MODELS[:5+giant]) <= S['hashes'].keys(), 'a model has no hash'); need(S['sets'].keys() == LEAST.keys(), f'sets must be {list(LEAST)}')
    for s, x in S['sets'].items():
        taus = [k for k in ('tau_total', 'tau_place', 'motorway_tau_total', 'motorway_tau_place') if s == 'TruckScenes' or k[0] == 't']; gone = {*taus, 'places', 'draw_units', 'cut_bands'}-x.keys(); need(not gone, f'{s} has no SLOT {sorted(gone)}'); need(all(x[k] > 0 for k in taus), f'{s}: tau must be above 0'); need(x['tau_total'] <= TAUMAX, f'{s}: tau_total is above {TAUMAX}, so there is no run and the owner is asked first (D56)')
    R = sorted((json.loads(x) for x in open(table)), key=lambda r: str(r.get('photo'))); need(all({'photo', 'set', 'unit', 'draw', 'motorway', 'truth'} <= r.keys() and type(r['motorway']) is type(r['truth']) is bool for r in R), 'a table row lacks a field')
    need(all('scene' in r for r in R if r['set'] == 'Wanderland'), 'Wanderland rows need the scene, scenes are averaged first'); need({r['set'] for r in R} <= LEAST.keys(), 'unknown set in the table')
    T = {k: np.array([str(r.get(k, r['unit'])) for r in R]) for k in ('photo', 'set', 'scene', 'unit', 'draw')}; T.update({k: np.array([r[k] for r in R]) for k in ('motorway', 'truth')})
    T.update({k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in R]) for k in ('indoor', 'distance')}); need(len(set(T['photo'])) == len(R), 'a photo is in the table twice')
    for a, b in (('scene', 'unit'), ('unit', 'draw'), ('unit', 'motorway')):
        need(len(set(zip(T['set'], T[a], T[b]))) == len(set(zip(T['set'], T[a]))), f'one {a} belongs to two values of {b}')
    foot = T['set'] == 'Wanderland'; need((T['unit'][foot] == T['draw'][foot]).all() and not T['motorway'][foot].any(), 'Wanderland: the draw unit must be the group itself, and no motorway')
    for s, least in LEAST.items():
        k = len(set(T['draw'][(T['set'] == s) & ~T['motorway']])); need(k >= least, f'{s} has {k} draw units, the minimum is {least}'); need(k == S['sets'][s]['draw_units'], f"{s} has {k} draw units, the SLOT says {S['sets'][s]['draw_units']}")
        k = len(set(T['unit'][(T['set'] == s) & ~T['motorway']])); need(k == S['sets'][s]['places'], f"{s} has {k} places in the table, the SLOT says {S['sets'][s]['places']}: list every place that kept a photo with truth")
        n = k-len(set(T['unit'][(T['set'] == s) & ~T['motorway'] & T['truth']])); need(n == 0, f'{s}: {n} places have no photo with truth. They leave the list before registration (section 3), then count again')
    P, at = {}, {p: i for i, p in enumerate(T['photo'])}
    for r in map(json.loads, open(pred)):
        i = r.get('input', 'main'); k = (str(r['photo']), r['model']); need(i in INPUTS and k[0] in at and k[1] in MODELS, f'unknown prediction line {i} {k}'); need(r['e'] is None or np.isfinite(r['e']), f'{i} {k}: e is not a number')
        E = P.setdefault(i, np.full((len(R), len(MODELS)), np.inf)); j = at[k[0]], MODELS.index(k[1]); need(E[j] == np.inf, f'two lines for {i} {k}'); E[j] = np.nan if r['e'] is None else r['e']
    gone = [i for i in INPUTS if i not in P]; need(not gone, f'no predictions for {gone}: the plan reports them and there is no second run')
    for i, E in P.items():                                                 # inf = no line at all: the model run is not finished. nan = the model gave nothing
        want = np.repeat({'main': foot | ~foot, 'straightened': foot, 'to40': ~foot & ~T['motorway']}.get(i, ~T['motorway'])[:, None], len(MODELS), 1); want[:, -1] &= giant and i in ('main', 'camera') and ~T['motorway']
        need(giant or np.isinf(E[:, -1]).all(), 'the SLOT leaves Depth Pro 2 giant out, but there are lines for it'); n = np.isinf(E[want]).sum(); need(n == 0, f'{n} lines are absent for input "{i}": finish the model run first'); E[np.isinf(E)] = np.nan
        need(i not in ('main', 'camera') or np.isnan(E[~T['truth']]).all(), f'input "{i}" has an error for a photo without truth')
    return S, T, P


def score(S, T, E):
    R = {}
    for s in LEAST:
        prim, moto = (T['set'] == s) & ~T['motorway'], (T['set'] == s) & T['motorway']; X, D, (i, _, _) = places(T, E['main'], prim); n = len(set(T['unit'][prim])); tau = S['sets'][s]
        R[s] = r = dict(photos=[len(i), int(prim.sum())], places=[len(X), n], draw_units=tau['draw_units'])
        if n-len(X) > LOST*n:
            r['verdict'] = 'not read'; continue
        r['main'] = stats(*lines(X), draws(D, S['seed']), tau); r.update(verdict(r['main'])); r['report_only'] = report(T, E, prim, moto, tau, S['seed'], r['main']); r['size_table'] = sizes(T, E, prim, tau['tau_total'], S['seed'], S['depth_pro_2_giant'] == 'run')
    return dict(overall=overall(R), sentence=sentence(R), sets=R)


def show(o):
    f = lambda v: '%6.2f [%5.2f, %5.2f]' % tuple(v); g = lambda v: '%5.1f%% [%5.1f, %5.1f]' % tuple(100*x for x in v); h = lambda v: '%+6.1f [%+6.1f, %+6.1f]' % tuple(v); d = lambda v: '%+.3f [%+.3f, %+.3f]' % tuple(v); three = lambda x: ' '.join(f'{q} {f(x[q])}' for q in ('c', 'c_place', 'rank')); alone = {'average against each line alone': 'line', 'gain over single model': 'model'}
    print(f"OVERALL: {o['overall']}\nWe may write: {o['sentence']}")
    for s, r in o['sets'].items():
        print(f"\n{s}: {r['verdict'].upper()}. Used / listed: photos {r['photos'][0]} / {r['photos'][1]}, places {r['places'][0]} / {r['places'][1]}; {r['draw_units']} draw units")
        if 'main' not in r:
            continue
        m = r['main']; [print(f"  {k} {'holds' if k in r['marks_held'] else 'fails'} (lower bound >= {BAR}): "+', '.join(f"{q.replace('_', ' ')} {f(m[q])}" for q in p)) for k, p in MARKS.items()]
        print(f"  c {f(m['c'])}  c_place {f(m['c_place'])}  refuted if an upper bound is < {REFUTE}: c_place = half 1, c = half 2\n  cut from c {g(m['cut'])}, from the smallest value in M3 {g(m['cut_smallest_c'])}. Cut = how far the root mean square error of the average lies below the pooled error of the two lines, not below either line")
        print(f"  Reported only, no mark:\n    set averages: MoGe {d(m['average_1'])}, Uni {d(m['average_2'])}, Uni minus MoGe {d(m['gap'])}; cut around them {g(m['cut_around'])}")
        for k, x in r['report_only'].items():
            if k == 'pairs' or k in alone:
                print(f'    {k}'+(f': how far the root mean square error of the average of the two lines lies below that of the {alone[k]}; below zero = the average is worse' if k in alone else '')); [print(f'      {n:42s}', v if isinstance(v, str) else g(v) if k in alone else three(v)) for n, v in x.items()]
            elif k == 'split':
                print(f"    one line's squared error, {x['places']} places with two photos or more:", ', '.join(f"{q.replace('_', ' ')} {g(v)}" for q, v in x.items() if q != 'places'))
            elif not isinstance(x, dict):
                print(f'    {k}: {x}')
            else:
                print(f"    {k:27s} {x['photos']:3d} photos {x['places']:3d} places", three(x), 'cut', g(x['cut']), *([' '.join(f'{q} {f(x[q])}' for p in MARKS.values() for q in p)] if 'M1' in x else []), *(['marks changed: '+(', '.join(x['marks_changed']) or 'none')] if 'marks_changed' in x else []))
        print('  Section 9a, reported only, no mark. Gain over moge2 in size error (mean |e| per photo) in %, without and with the true camera; change in plain points; average e in ln units (first model: moge2 itself, without the constant)')
        for x, t in r['size_table'].items():
            print(f"    {'moge2 plus .0407' if x == 'moge2' else x}:", t if isinstance(t, str) else f"{t['photos']} photos, {t['places']} places")
            for how in ('as measured', 'truth nearer', 'truth farther') if isinstance(t, dict) else ():
                print(f'      {how:14s}', '; '.join(f"{k} {(d if 'average' in k else h)(v)}" for k, v in t[how].items()))
            if isinstance(t, dict):
                print('      may be called ', '; '.join(f'{k}: {v}' for k, v in t['may_be_called'].items()))


def run(slots, table, pred, out):
    need(not os.path.exists(out), f'{out} exists, there is no second run'); o = score(*load(slots, table, pred))
    o['sha256'] = {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (slots, table, pred, __file__)}
    with open(out, 'x') as f:                                              # written first, shown after
        json.dump(o, f, indent=1)
    show(o)


# ---- made-up data
def world(g, n, c=0., off=(0, 0), sd=.1, fix=0., bad=0, tau=0., cells=None, near=0.):
    """Errors of two lines at n places, spread sd. c shared, off = set averages, fix = a ruler off by the same amount everywhere, bad = rulers wrong by a factor 2, near = part of a line's own error that is the same in a whole map cell."""
    D = np.arange(n) if cells is None else np.r_[np.arange(cells), g.integers(cells, size=n-cells)]; z = np.sqrt(near)*g.standard_normal((n, 2))[D]+np.sqrt(1-near)*g.standard_normal((n, 2))
    X = sd*(np.sqrt(c)*g.standard_normal((n, 1))+np.sqrt(1-c)*z)+off+fix+tau*g.standard_normal((n, 1)); X[g.choice(n, bad, replace=False)] += np.log(2); return X, D


def worlds(count=300, n=1000):
    kinds = [('unrelated lines', {}, .02, .02), ('one common offset, .1', dict(off=(.1, .1)), .02, .02), ('opposite offsets, .1, sharing .5', dict(c=.5, off=(.1, -.1)), .02, .02), ('five bad rulers', dict(bad=5), .02, .02),
             ('neighbours in one map cell', dict(cells=30, near=.8), .02, .02), ('  same, drawn place by place', dict(cells=30, near=.8), .02, .02), ('true sharing .5, ruler .02', dict(c=.5, tau=.02), .02, .02), ('true sharing .5, ruler .01', dict(c=.5, tau=.01), .01, .01),
             ('ruler off by .02 everywhere', dict(c=.6, sd=.08, off=(-.09, .03), fix=-.02), .02, .012), ('ruler off by .03 everywhere', dict(c=.6, sd=.08, off=(-.09, .03), fix=-.03), .03, .012), ('made-up KITTI', dict(c=.69, sd=.07, off=(-.13, .05), tau=.01), .02, .02)]
    print(f'{count} made-up runs per line, {n} draws each. 105 places on foot, 75 on trucks (neighbours: 30 map cells, trucks only). Shares of runs.\n{"":34s}|{"both sets":^20s}|{"on foot":^13s}|{"trucks":^13s}|{"trucks, refuted":^15s}|{"trucks, marks held":^20s}|{"pass, M3 without shift":^24s}| true c in the\n'
          f'{"":34s}| pass  ref.  neither| pass   ref. | pass   ref. | half 1 half 2 |   M1    M2    M3   | on foot   trucks       | trucks interval'); out = {}
    for j, (name, k, total, place) in enumerate(kinds):
        A = []
        for r in range(count):
            g = np.random.default_rng([7, j-(name[0] == ' '), r]); R = {}
            for s, m in (('Wanderland', 105), ('TruckScenes', 75)):
                X, D = world(g, m, **(k if s == 'TruckScenes' else {a: b for a, b in k.items() if a not in ('cells', 'near')})); D = np.arange(m) if name[0] == ' ' else D
                t = stats(X[:, 0], X[:, 1], draws(D, r, n), dict(tau_total=total, tau_place=place)); R[s] = dict(main=t, **verdict(t))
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
            (yes, kitti, 'REFUTED', [f'{ref}{h2}{a}. On{w[3:]} all marks hold, for that set only: with the camera unknown, the two lines {share} and the root mean square error of their average therefore lies only {range_(yes)}{than}. On{a[3:]}: {agree}is refuted: the lines agree from place to place; their set averages are -0.130 (MoGe) and +0.130 (Uni); the root mean square error of their average still lies {range_(kitti)} below the pooled error. This is not a pass. Numbers: '], [h1, 'With the camera unknown']),
            (yes, all3, 'REFUTED', [ref+h2+a, agree+'is refuted'], [h1]), (never, none, 'REFUTED', [ref+h1+w+'.', 'only M3 holds, possibly one common offset on this camera'], [h2, 'half 1 held']), (both, clash, 'REFUTED', [ref+h1+' and '+h2+w+'; '+h1+' and '+h2+a+'.', 'marks that hold: M1, M2, M3'], ['half 1 held']), (off, kitti, 'REFUTED', [ref+h2+a, f'On{w[3:]}: {lost}'], [h1]),
            (apart, apart, 'NOT SHOWN', ['The claim is not shown. On'+w[3:]+': '+agree+'is not shown (M3 fails)', 'averages are -0.070 (MoGe) and +0.070 (Uni)', f'average still lies {range_(apart)} below the pooled error.'], ['refuted']), (kitti, kitti, 'REFUTED', [h2+w+'; '+h2+a+'.'], [h1]), (yes, apart, 'NOT SHOWN', [f'{a[1:]} this was not shown. {both_needed} On{a[3:]}: {agree}is not shown'], ['refuted']),
            (none, one, 'NOT SHOWN', ['On'+a[3:]+': only M3 holds, possibly one common offset on this camera.'], ['refuted', 'half 1']), (two, off, 'NOT SHOWN', ['marks that hold: M2, M3. Numbers: c 0.30 [0.30, 0.30], c_place 0.30', 'M3 0.26 / ', f'On{a[3:]}: {lost}'], ['half 1', 'common offset']), (off, off, 'NOT SHOWN', [f'The claim is not shown. On{w[3:]}: {lost} On{a[3:]}: {lost}'], ['Numbers', 'half 1'])):
        R = dict(Wanderland=foot, TruckScenes=truck); t = sentence(R); assert overall(R) == word and all(x in t for x in has) and not any(x in t for x in hasnt) and t.count('This is not a pass') == t.count('half 1 held'), (word, has, hasnt, t); assert word != 'REFUTED' or t.startswith(ref)
        n = sum(x['verdict'] == 'pass' for x in R.values()); assert (both_needed in t) == (n == 1 and word == 'NOT SHOWN') and t.count(than) == (n > 0) and t.count(' below the pooled error') == (n > 0)+t.count('half 1 held'), t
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


def selftest(count=300):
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
    # split: planted shares of one line's squared error: set .2, place .3, photo .1, not shared .4
    n = 20000; f = lambda k, *z: np.sqrt(k)*g.standard_normal(z); L = np.sqrt(.2)+np.repeat(f(.3, n, 1), 3, 0)+f(.1, 3*n, 1)+f(.4, 3*n, 2); u = np.repeat(np.arange(n), 3)
    z = split(dict(scene=u, unit=u, draw=u), L[:, [0, 0, 1, 1, 0, 0]], np.full(3*n, True), np.ones((2, n))); assert np.allclose([z[k][0] for k in ('shared_set', 'shared_place', 'shared_photo', 'not_shared')], [.2, .3, .1, .4], atol=.02)
    rows(g); table_9a(); files(g); print('formulas, draws, section 8, section 9a, files and stops: ok\n'); a = worlds(count)
    for k in ('unrelated lines', 'one common offset, .1', 'opposite offsets, .1, sharing .5', 'five bad rulers', 'neighbours in one map cell'):
        assert a[k][0] <= .01 and max(a[k][3], a[k][5]) <= .1, k
    for k in ('ruler off by .02 everywhere', 'ruler off by .03 everywhere'):
        assert a[k][0] == 0 and max(a[k][3], a[k][5]) <= .03 and a[k][12]+a[k][13] > a[k][3]+a[k][5], k
    k = a['made-up KITTI']; assert k[1] == 1 and k[4] == k[6] == 1 and k[7] == 0 and k[8] == 1 and k[9] > .6 and k[10] > .9 and k[11] == 0       # refuted by half 2 alone in every run, M1 and M2 mostly hold
    k = a['true sharing .5, ruler .01']; assert k[3] > .5 and k[5] > .5 and k[1] == 0 and k[0] > .3; assert a['neighbours in one map cell'][14] > .88 > a['same, drawn place by place'][14]; print('ok')


def lacking(go, S, T, P, full):
    """FoundationGeo gives nothing on 60% of the photos and on 30 whole truck places, Depth Pro 2 giant is left out: marks, verdict, places and the rows without them stay the same to the last digit. Then FoundationGeo gives nothing at all."""
    gone = {r['photo'] for n, r in enumerate(T) if n % 5 < 3} | {r['photo'] for r in T if r['set'] == 'TruckScenes' and int(r['unit'].lstrip('TrueFals')) < 30}; S = dict(S, depth_pro_2_giant='left out', hashes={k: 'x' for k in MODELS[:5]}); P = [r for r in P if r['model'] != GIANT]
    for name, less in (('most', gone), ('all', {r['photo'] for r in T})):
        o = go(S, T, [dict(r, e=None) if r['model'] == APART and r['photo'] in less else r for r in P], name); assert o['overall'] == full['overall'] and o['sentence'] == full['sentence']
        for s, r in o['sets'].items():
            f = full['sets'][s]; a, b = r['report_only'], f['report_only']; same = lambda x, y: all(x[k] == y[k] for k in x if APART not in k and 'FoundationGeo' not in k); assert all(r[k] == f[k] for k in r if k not in ('report_only', 'size_table')) and same({k: a[k] for k in a if k not in ('pairs', 'gain over single model')}, b) and same(a['pairs'], b['pairs']) and same(a['gain over single model'], b['gain over single model'])
            assert same({k: v for k, v in r['size_table'].items() if k != GIANT}, f['size_table']) and r['size_table'][GIANT] == NO_GIANT; x = [a['FoundationGeo in MoGe line'], a['pairs'][f'{APART} + Uni line'], a['gain over single model'][APART], r['size_table'][APART]]
            assert all(v == 'not done: no such data' for v in x) if name == 'all' else x[0]['photos'] == x[3]['photos'] < f['photos'][0] and x[0]['places'] == len({(t['unit']) for t in T if t['set'] == s and not t['motorway'] and t['photo'] not in less}) and np.isfinite(x[1]['c']).all()


def files(g):
    """Whole run on made-up files, twice with rows in another order, then every reason to stop."""
    T, P, true = [], [], {}
    for s, n, m in (('Wanderland', 70, 3), ('TruckScenes', 78, 2), ('TruckScenes', 30, 2)):
        way = n == 30; X = true[n] = planted(g, .8, .02, .01, n)[0]
        for i in range(n):
            for j in range(m):
                p = f'{s}{way}{i}_{j}'; T.append(dict(photo=p, set=s, scene=f'{way}{i}s{j//2}', unit=f'{way}{i}', truth=True, draw=f'{way}{i}' if s == 'Wanderland' else f'{way}{i//(3 if way else 2)}', motorway=way, distance=float(i), **(dict(indoor=i < 35) if s == 'Wanderland' else {})))
                P += [dict(photo=p, model=q, input=k, e=float(X[i, int(q in LINES['Uni'])])*{'camera': .5, 'to40': .4}.get(k, 1)+((.19 if s == 'Wanderland' else .5) if k == 'wide' and q in LINES['Uni'] else 0)) for q in MODELS for k in INPUTS if (k == 'main' or not way) and (q != GIANT or k in ('main', 'camera') and not way) and (k not in ('straightened', 'to40') or (k == 'straightened') == (s == 'Wanderland'))]
    p = T[2]['photo']; T[2].update(truth=False, distance=None); [r.update(e=None) for r in P if r['photo'] == p]      # one photo without truth, its place stays
    S = dict(registered='made-up', seed=5, hashes=dict.fromkeys(MODELS, 'x'), detector='x', depth_pro_2_giant='run', sets={s: dict(tau_total=t, tau_place=.008, places=n, draw_units=k, cut_bands=[], **(dict(motorway_tau_total=.04, motorway_tau_place=.03) if n == 78 else {})) for s, n, k, t in (('Wanderland', 70, 70, .025), ('TruckScenes', 78, 39, .01))})
    with tempfile.TemporaryDirectory() as d:
        def go(S, T, P, out):
            a = [f'{d}/{x}' for x in ('slots.json', 'table.jsonl', 'pred.jsonl', out)]
            for f, R in zip(a, ([S], T, P)):
                with open(f, 'w') as h:
                    h.writelines(json.dumps(r)+'\n' for r in R)
            null, old = open(os.devnull, 'w'), sys.stdout; sys.stdout = null
            try:
                run(*a)
            finally:
                sys.stdout = old; null.close()
            return json.load(open(a[3]))

        def stops(why, S, T, P, out):
            try:
                go(S, T, P, out)
            except SystemExit as x:
                assert why in str(x), (why, str(x)); assert out == 'one' or not os.path.exists(f'{d}/{out}'); return
            assert False, 'did not stop: '+why
        o = go(S, T, P, 'one'); q = go(S, T[::-1], P[::-1], 'two'); assert o['overall'] == 'PASS' and o['sets'] == q['sets']
        r, r_, z = (o['sets']['TruckScenes'][k] for k in ('report_only', 'main', 'size_table')); z = z['unik3d']['as measured']; assert r['wide originals']['marks_changed'] == ['M3'] and r['true camera given']['marks_changed'] == [] and r[INPUTS['straightened']] == 'not done: no such data' and r['motorway']['draw_units'] == 10 and len(r['pairs']) == 12 and len(r['gain over single model']) == 5
        u = np.argsort([str(i) for i in range(78)]); a, b = true[78][u].T; W = draws(np.unique([str(i//2) for i in u], return_inverse=True)[1], 5).astype(int); size = lambda x, k: np.sqrt(np.mean(np.repeat(x, k)**2)); hand = [span(np.array([1-size((a+b)/2, k)/size(x, k) for k in W])) for x in (a, b)]      # places and cells in the order of their names, seed 5
        assert np.allclose([r['average against each line alone'][k] for k in ('MoGe line', 'Uni line')], hand) and np.allclose([x[0] for x in hand], 1-np.sqrt(.009225/np.array([.0104, .0101])))
        k, val = r[INPUTS['to40']], lambda x, *n: [x[y][0] for y in n]; assert k['marks_changed'] == [] and np.isclose(k['average_1'][0], .4*r_['average_1'][0]) and np.isclose(k['c'][0]-k['M3_less_ruler'][0], (r_['c'][0]-r_['M3_less_ruler'][0])/.16) and o['sets']['Wanderland']['report_only'][INPUTS['to40']] == 'not done: no such data'
        m = r['motorway']; c, less, cp, m1, a, b = val(m, 'c', 'M3_less_ruler', 'c_place', 'M1', 'average_1', 'average_2'); assert m['places'] == 30 and 'marks_changed' not in m and np.isclose(np.sqrt(cp)-np.sqrt(m1), .03/np.sqrt(.04**2/(c-less)-(a*a+b*b)/2))      # motorway: its own ruler
        assert np.allclose([r['true camera given']['average_1'][0], z['average e with'][0], z['average e without'][0]], [r_['average_1'][0]/2, z['average e without'][0]/2, r_['average_2'][0]])
        w = o['sets']['Wanderland']; assert w['photos'] == [209, 210]; w, z = w['report_only'], w['size_table']; assert w['indoor']['places'] == 35 and w['near half']['places'] == 36 and w[INPUTS['straightened']]['c'] == o['sets']['Wanderland']['main']['c'] and 'M1' not in w[INPUTS['straightened']] and len(z) == 6 and z[GIANT]['places'] == 70
        w = w['wide originals']; assert w['marks_changed'] == ['M3'] and w['M3_less_ruler'][1] >= BAR > w['M3_truth_farther'][1]                    # lost only because of the moved truth
        for s, u in (('Wanderland', .025), ('TruckScenes', .01)):
            for v in o['sets'][s]['size_table'].values():
                assert all(np.allclose([v['truth nearer'][k][0], v['truth farther'][k][0]], [v['as measured'][k][0]+u, v['as measured'][k][0]-u]) for k in ('average e without', 'average e with'))
        lacking(go, S, T, P, o)
        stops('no second run', S, T, P, 'one'); edit = lambda f: (lambda x: (f(x), x)[1])(json.loads(json.dumps(S)))
        stops('empty SLOT: slots.sets.TruckScenes.tau_place', edit(lambda x: x['sets']['TruckScenes'].update(tau_place=None)), T, P, 'x'); stops('empty SLOT: slots.seed', edit(lambda x: x.update(seed='SLOT')), T, P, 'x'); stops('no SLOT', edit(lambda x: x.pop('detector')), T, P, 'x')
        cut = [r for r in T if r['set'] != 'Wanderland' or int(r['unit'][5:]) < 59]; stops('the minimum is 60', S, cut, P, 'x'); stops('the SLOT says 38', edit(lambda x: x['sets']['TruckScenes'].update(draw_units=38)), T, P, 'x')
        gone = {f'TruckScenesFalse{i}_{j}' for i in range(1, 40, 2) for j in range(2)}; cut = [[r for r in R if r['photo'] not in gone] for R in (T, P)]; assert len({r['draw'] for r in cut[0] if r['set'] == 'TruckScenes' and not r['motorway']}) == 39      # 20 of 78 places left out, all 39 cells kept
        stops('Wanderland: 1 places have no photo with truth', S, [dict(r, truth=False) if r['unit'] == T[0]['unit'] and r['set'] == 'Wanderland' else r for r in T], P, 'x'); stops('for a photo without truth', S, [dict(T[0], truth=False)]+T[1:], P, 'x'); stops('lacks a field', S, [{k: v for k, v in T[0].items() if k != 'truth'}]+T[1:], P, 'x')
        stops('no run and the owner', edit(lambda x: x['sets']['Wanderland'].update(tau_total=.0251)), T, P, 'x'); stops('must be "run" or', edit(lambda x: x.update(depth_pro_2_giant='yes')), T, P, 'x'); stops('leaves Depth Pro 2 giant out', edit(lambda x: x.update(depth_pro_2_giant='left out')), T, P, 'x'); stops('a model has no hash', edit(lambda x: x['hashes'].pop(GIANT)), T, P, 'x')
        stops("no predictions for ['camera']", S, T, [r for r in P if r['input'] != 'camera'], 'x'); stops('1 lines are absent for input "camera"', S, T, [r for r in P if r != next(x for x in P if x['model'] == GIANT and x['input'] == 'camera')], 'x'); stops('1 lines are absent for input "to40"', S, T, [r for r in P if r != next(x for x in P if x['input'] == 'to40')], 'x')
        stops('has 58 places in the table, the SLOT says 78', S, *cut, 'x'); stops("no SLOT ['motorway_tau_place']", edit(lambda x: x['sets']['TruckScenes'].pop('motorway_tau_place')), T, P, 'x'); stops("TruckScenes has no SLOT ['places']", edit(lambda x: x['sets']['TruckScenes'].pop('places')), T, P, 'x')
        stops('lines are absent', S, T, P[1:], 'x'); stops('two lines', S, T, P+P[:1], 'x'); stops('not a number', S, T, [dict(P[0], e=float('nan'))]+P[1:], 'x'); stops('twice', S, T+T[:1], P, 'x')
        stops('one unit belongs to two values of draw', S, T[:-61]+[dict(T[-61], draw='elsewhere')]+T[-60:], P, 'x'); stops('need the scene', S, [{k: v for k, v in T[0].items() if k != 'scene'}]+T[1:], P, 'x')
        row, full, P = 'average against each line alone', o['sets']['Wanderland']['report_only'], [dict(r, e=r['e']+.3) if r['input'] == 'camera' and r['model'] in LINES['MoGe'] and r['e'] is not None else r for r in P]      # another camera run: the row of the main run must not move
        for n, word in ((3, 'pass'), (4, 'not read')):                     # 5% of 78 places is 3.9
            lost = {f'TruckScenesFalse{i}_{j}' for i in range(n) for j in range(2)}; q = go(S, T, [dict(r, e=None) if r['photo'] in lost and r['model'] == 'unik3d' else r for r in P], f'lost{n}'); o = q['sets']['TruckScenes']; w = q['sets']['Wanderland']['report_only']; assert w[row] == full[row] and w['true camera given'] != full['true camera given']
            assert ('this was not judged, because 5.1% of its places lacked a prediction. The claim needed both sets' in q['sentence']) == (n == 4) and o['verdict'] == word and o['places'] == [78-n, 78] and ('main' in o) == (n == 3)


def main(argc, *argv):
    if argv[1:] == ('selftest',):
        selftest(); return 0
    need(argc == 6 and argv[1] == 'score', 'see the usage lines at the top of this file'); run(*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
