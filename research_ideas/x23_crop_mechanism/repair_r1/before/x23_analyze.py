"""X23 analysis, RULES.md sections 2-5: estimands, effects, shares, rho, marks, verdicts, gates G1-G6, drive bootstrap, 2011_09_26 alone,
leave one recording day out. Mac or cluster CPU, seconds, no model.
usage: python x23_analyze.py <records.jsonl> --x17 <X17 records.jsonl> [--expect 40] [--json <out.json>]
Counting (section 5): drives count equally, photos equally within a drive; 95% intervals from the drives redrawn 10,000 times, seed 20261225
(X17's judge.py scheme: multinomial counts over the drives, the same draws for every estimate of one photo set); differences paired by photo.
A ratio's interval is the 2.5 and 97.5 percentiles of the ratio of the two drive-equal means over the same draws.
Primary estimand v = ln(f_window / f_true) on L's window pixels (x23_solve.window_solve). Secondary: ln m, e_U, e_K (same rules, printed)."""
import json
import math
import sys

import numpy as np

DRAWS, SEED = 10000, 20261225
WIN_ARMS = ('T', 'L', 'SW', 'MI', 'GR', 'ID', 'P2', 'P43', 'RC')     # arms that hold L's window
FILLS = ('SW', 'MI', 'GR')
QUANT = (('v', 'primary: v = ln(f_window / f_true), the view the map implies on the window'), ('lnm', 'secondary: ln m'),
         ('eU', 'secondary: window error e, camera unknown (U)'), ('eK', 'secondary: window error e, true camera (K), K shift solved on the window'))
DAY0 = '2011_09_26'


class Boot:
    """Drive-equal means and their redraws (X17 judge.py): row 0 = the estimate, rows 1.. = the 10,000 redraws."""
    def __init__(self, drives, draws=DRAWS, seed=SEED):
        s = np.asarray(drives); self.u = np.unique(s); self.A = np.array([(s == d)/(s == d).sum() for d in self.u])
        self.W = np.vstack([np.ones(len(self.u)), np.random.default_rng(seed).multinomial(len(self.u), np.full(len(self.u), 1/len(self.u)), draws)])/len(self.u)

    def mean(self, x):
        return self.W @ (self.A @ np.asarray(x, np.float64))

    @staticmethod
    def q(g):
        g = np.asarray(g, np.float64); r = g[1:][np.isfinite(g[1:])]
        return (float(g[0]), *(np.percentile(r, [2.5, 97.5]) if len(r) else (np.nan, np.nan)))

    def ci(self, x):
        return self.q(self.mean(x))

    def ratio(self, x, y):
        with np.errstate(divide='ignore', invalid='ignore'):
            return self.q(self.mean(x)/self.mean(y))


def fmt(t, k=3):
    return '{:+.{k}f} [{:+.{k}f}, {:+.{k}f}]'.format(*t, k=k)


def mark(t):
    """Section 3: 'high' = share >= .5 with CI lower > .3; 'low' = share <= .2 with CI upper < .35; otherwise 'middle'."""
    s, lo, hi = t
    if s >= .5 and lo > .3:
        return 'high'
    if s <= .2 and hi < .35:
        return 'low'
    return 'middle'


def verdict1(cut, marks):
    if cut[1] <= 0 <= cut[2]:
        return 'no verdict: the interval of the cut effect holds 0'
    MI, GR, SW = marks['MI'], marks['GR'], marks['SW']
    if MI == 'high' and GR != 'low' and SW == 'low':
        return 'content, camera level'
    if MI == 'high' and GR != 'low' and SW == 'high':
        return 'content, scene level'
    if MI == 'low' and SW == 'low':
        return 'shape'
    return 'not decided'


def verdict2(cut, rho):
    if cut[1] <= 0 <= cut[2]:
        return 'no verdict: the interval of the cut effect holds 0'
    r, lo, hi = rho
    if abs(r) <= .3 and lo > -.5 and hi < .5:
        return 'content-like'
    if r <= -.5 and hi < -.2:
        return 'shape-like'
    return 'not decided'


def disagree(v1, v2):
    return (v1.startswith('content') and v2 == 'shape-like') or (v1 == 'shape' and v2 == 'content-like')


def effects(E, B, qn):
    """E[qn]: {'T': array, 'L': ..., 'SW', 'MI', 'GR', 'T@HC', 'HC@HC', ...}. Returns the effects, shares, marks, rho and both verdicts."""
    e = E[qn]; o = {}
    cut = e['L']-e['T']; o['cut'] = B.ci(cut)
    o['sides'] = {f: B.ci(e[f]-e['T']) for f in FILLS}
    o['share'] = {f: B.ratio(e[f]-e['T'], cut) for f in FILLS}
    o['mark'] = {f: mark(o['share'][f]) for f in FILLS}
    o['v1'] = verdict1(o['cut'], o['mark'])
    DH = e['HC@HC']-e['T@HC']; o['D_W'] = o['cut']; o['D_H'] = B.ci(DH); o['rho'] = B.ratio(DH, cut); o['v2'] = verdict2(o['cut'], o['rho'])
    return o


def describe(E, B, say, prefix='   '):
    """Description lines: P2 / P43, ID, RC, the means per arm, the implied view in degrees."""
    v = E['v']
    say(prefix+'v per arm on L\'s window (drive-equal mean): '+'; '.join(f'{a} {B.ci(v[a])[0]:+.4f}' for a in WIN_ARMS if a in v))
    if 'fov' in E:
        say(prefix+'implied view on L\'s window, degrees (drive-equal mean): '+'; '.join(f'{a} {B.ci(E["fov"][a])[0]:.2f}' for a in WIN_ARMS if a in E['fov'])+f'; true {B.ci(E["fov_true"])[0]:.2f}')
    for a in ('P2', 'P43'):
        if f'{a}@whole' in v:
            d = B.ci(v[f'{a}@whole']-v['T@whole']); t = B.ci(v['T@whole']); p = B.ci(v[f'{a}@whole'])
            say(prefix+f'{a} (description): v on the whole photo T {fmt(t, 4)}, {a} {fmt(p, 4)}, {a} - T {fmt(d, 4)}: '+('moves toward 0' if abs(p[0]) < abs(t[0]) else 'does not move toward 0')
                + f'; on L\'s window {a} - T {fmt(B.ci(v[a]-v["T"]), 4)}')
    if 'RC' in v and 'ID' in v:
        say(prefix+f'RC (T re-cropped to L\'s window) - L: {fmt(B.ci(v["RC"]-v["L"]), 4)}; ID - T: {fmt(B.ci(v["ID"]-v["T"]), 4)}')


def report(E, drives, say=print, title=''):
    """All estimates and both verdicts for one photo set. Returns {quantity: effects}."""
    B = Boot(drives); out = {}
    say(f'\n[{title}: {len(drives)} photos, {len(B.u)} drives; {DRAWS:,} redraws of the drives, seed {SEED}]')
    describe(E, B, say)
    for qn, name in QUANT:
        if qn not in E:
            continue
        o = effects(E, B, qn); out[qn] = o; k = 4 if qn == 'v' else 3
        say(f'  {name}')
        say(f'   cut = L - T: {fmt(o["cut"], k)}' + ('   (v < 0: wider view than true)' if qn == 'v' else ''))
        for f in FILLS:
            say(f'   sides {f} = {f} - T: {fmt(o["sides"][f], k)}; share {fmt(o["share"][f], 2)} -> {o["mark"][f]}')
        say(f'   verdict 1 (fills): {o["v1"]}' + ('' if qn == 'v' else '   [secondary, printed only]'))
        say(f'   height cut vs width cut: D_W = {fmt(o["D_W"], k)}, D_H = HC - T on HC\'s pixels {fmt(o["D_H"], k)}, rho {fmt(o["rho"], 2)} -> verdict 2: {o["v2"]}' + ('' if qn == 'v' else '   [secondary]'))
    return out


def answer(o, gates_ok):
    """The one answer of section 6 from the primary verdicts of the whole set (day dependence added by the caller)."""
    if not gates_ok:
        return 'no verdict: a gate fails'
    v1, v2 = o['v']['v1'], o['v']['v2']
    if v1.startswith('no verdict'):
        return v1
    if disagree(v1, v2):
        return 'not decided: the two verdicts disagree (fills: %s; height vs width: %s), neither is given as the answer' % (v1, v2)
    return v1


def run(E, ids, drives, days, gates_ok, say=print):
    """Whole set, 2011_09_26 alone, each recording day left out; returns dict(answer, v1, v2, lodo, day_dependent, ...)."""
    drives, days = np.asarray(drives), np.asarray(days)
    sub = lambda k: {qn: {a: np.asarray(x)[k] for a, x in d.items()} if isinstance(d, dict) else np.asarray(d)[k] for qn, d in E.items()}
    o = report(E, drives, say, 'all photos'); res = dict(v1=o['v']['v1'], v2=o['v']['v2'], all=o)
    k = days == DAY0
    if k.any() and not k.all():
        res['day0'] = report(sub(k), drives[k], say, f'{DAY0} alone ({int(k.sum())} photos), description')
    lodo = {}
    for d in sorted(set(days)):
        k = days != d
        if k.sum() == 0 or len(set(drives[k])) < 2:
            lodo[d] = dict(v1='no photos left', v2='no photos left'); continue
        p = report(sub(k), drives[k], say, f'recording day {d} left out ({int(k.sum())} photos)'); lodo[d] = dict(v1=p['v']['v1'], v2=p['v']['v2'])
    res['lodo'] = lodo
    res['dd1'] = any(x['v1'] != res['v1'] for x in lodo.values()); res['dd2'] = any(x['v2'] != res['v2'] for x in lodo.values())
    a = answer(o, gates_ok); res['answer_before_days'] = a
    res['answer'] = 'day-dependent' if gates_ok and res['dd1'] and not a.startswith('no verdict') and not a.startswith('not decided: the two') else a
    say('\n=== verdicts (primary estimand v; this model, these photos, this cut) ===')
    say(f'verdict 1, fills: {res["v1"]}' + ('  -> day-dependent (changes when a recording day is left out: ' + '; '.join(f'{d}: {x["v1"]}' for d, x in lodo.items()) + ')' if res['dd1'] else ''))
    say(f'verdict 2, height cut vs width cut: {res["v2"]}' + ('  -> day-dependent (' + '; '.join(f'{d}: {x["v2"]}' for d, x in lodo.items()) + ')' if res['dd2'] else ''))
    if disagree(res['v1'], res['v2']):
        say('the two verdicts disagree; neither is given as the answer')
    say(f'ANSWER: {res["answer"]}' + ('' if gates_ok else '   (gates failed: see above)'))
    return res


# ---------------------------------------------------------------- records -> estimands and gates

def load(path):
    R = [json.loads(x) for x in open(path) if x.strip()]
    return [r for r in R if 'arm' in r]


def table(R):
    """records -> (ids, drives, days, by[id][arm])."""
    by = {}
    for r in R:
        by.setdefault(r['id'], {})[r['arm']] = r
    ids = sorted(by, key=lambda i: next(iter(by[i].values()))['idx'])
    return ids, [next(iter(by[i].values()))['scene'] for i in ids], [next(iter(by[i].values()))['day'] for i in ids], by


def estimands(ids, by):
    """Per photo arrays. Raises KeyError if an arm or a window is missing (then no verdict)."""
    E = {qn: {} for qn, _ in QUANT}; E['fov'] = {}
    g = lambda i, a, w, k: by[i][a]['win'][w][k]
    for a in WIN_ARMS:
        E['v'][a] = np.array([g(i, a, 'L', 'v') for i in ids]); E['eU'][a] = np.array([g(i, a, 'L', 'e_U') for i in ids])
        E['eK'][a] = np.array([g(i, a, 'L', 'e_K') for i in ids]); E['lnm'][a] = np.array([by[i][a]['lnm'] for i in ids])
        E['fov'][a] = np.array([g(i, a, 'L', 'fov') for i in ids])
    E['fov_true'] = np.array([by[i]['T']['fov_true_ref'] for i in ids])
    for qn, k in (('v', 'v'), ('eU', 'e_U'), ('eK', 'e_K')):
        E[qn]['T@HC'] = np.array([g(i, 'T', 'HC', k) for i in ids]); E[qn]['HC@HC'] = np.array([g(i, 'HC', 'HC', k) for i in ids])
    E['lnm']['T@HC'] = E['lnm']['T']; E['lnm']['HC@HC'] = np.array([by[i]['HC']['lnm'] for i in ids])
    for a in ('T', 'P2', 'P43'):
        E['v'][f'{a}@whole'] = np.array([g(i, a, 'whole', 'v') for i in ids])
    return E


def gates(ids, by, x17=None, expect=40, say=print):
    """G1-G6 of section 4 from the stored records. x17: X17's records (list of dicts) or None (G2 not checked = fails)."""
    G = {}; n = len(ids)
    sp = [all(r.get('same_pixels') for r in by[i].values()) for i in ids]
    G['G1'] = (n == expect and all(sp), f'{sum(sp)} of {n} photos equal the cohort pixel for pixel (expected {expect})')
    if x17 is None:
        G['G2'] = (False, 'not checked: X17 records not given')
    else:
        X = {(r['id'], r['setting'], r['cam']): r for r in x17}; bad, worst = [], [0., 0.]
        for i in ids:
            for a, s in (('T', 'T36'), ('L', 'Lp')):
                r = by[i].get(a)
                for c in 'UK':
                    x = X.get((i, s, c))
                    if r is None or x is None or x['tokens'] != r['tokens'] or list(x['hw']) != list(r['hw']):
                        bad.append((i, a, c, 'missing or other size / tokens')); continue
                    df = abs(r['infer']['fov_'+c]-x['fov']); de = abs(r['frame']['e_'+c]-x['new'])
                    worst = [max(worst[0], df), max(worst[1], de)]
                    if df > .05 or de > .0005:
                        bad.append((i, a, c, round(df, 4), round(de, 5)))
        G['G2'] = (not bad, f'T vs X17 T36 and L vs X17 Lp, U and K, every photo: largest fov difference {worst[0]:.4f} degrees (allowed .05), largest error difference {worst[1]:.5f} (allowed .0005); {len(bad)} failing' + (f': {bad[:4]}' if bad else ''))
    ok = [bool(by[i].get('ID', {}).get('id_equals_T')) for i in ids]
    G['G3'] = (all(ok) and n > 0, f'ID equals T bit for bit on {sum(ok)} of {n} photos')
    bad = []; w = [0., 0., 0.]
    for i in ids:
        r = by[i]['T']; f = r['win']['full']; mo = r['moge']; m = r['m']
        a = abs(f['fov_frame']-mo['fov_U']); b = abs(f['shift_U']-mo['shift_U'])*m; c = abs(f['shift_K']-mo['shift_K'])*m; w = [max(w[0], a), max(w[1], b), max(w[2], c)]
        if a > .1 or b > .01 or c > .01:
            bad.append(i)
    G['G4'] = (not bad and n > 0, f'window solve on the whole of T against MoGe\'s own: largest focal difference {w[0]:.4f} degrees (allowed .1), shift U {w[1]:.4f} m, shift K {w[2]:.4f} m (allowed .01); {len(bad)} photos fail')
    t = [np.median([by[i][a]['win']['L']['e_X']-by[i][a]['win']['L']['e_K'] for i in ids]) for a in ('T', 'L')]
    G['G5'] = (all(.04 <= x <= .11 for x in t), f'focal x1.10 with the camera moves the window error by (middle photo) T {t[0]:+.4f}, L {t[1]:+.4f} (allowed +.04 to +.11)')
    d = np.array([by[i]['RC']['win']['L']['fov']-by[i]['L']['win']['L']['fov'] for i in ids]); B = Boot([by[i]['T']['scene'] for i in ids]); dm = B.ci(d)[0]
    G['G6'] = (bool(np.all(np.abs(d) <= .5)) and abs(dm) <= .1, f're-crop of T to L\'s window against L, implied view on the window: largest {np.max(np.abs(d)):.3f} degrees (allowed .5), drive-equal mean {dm:+.3f} (allowed .1)')
    for k, (g, t) in G.items():
        say(f'{k} {"holds" if g else "FAILS"}: {t}')
    extra = [by[i]['SW'].get('donor_flag') for i in ids]
    say(f'SW donors: {extra.count("same_day")} same day, {extra.count("other_day")} another day (flagged: ' + ', '.join(i for i in ids if by[i]['SW'].get('donor_flag') == 'other_day') + ')')
    return G


def identity_lines(ids, by, drives, say=print):
    """Step 0 repeated exactly on the full map (description)."""
    B = Boot(drives)
    for a in ('T', 'L'):
        D = np.array([by[i][a]['ident']['D_obs'] for i in ids]); P = np.array([by[i][a]['ident']['D_pred'] for i in ids])
        say(f'identity on the full map (description), {a}: D_obs {fmt(B.ci(D))} m, D_pred {fmt(B.ci(P))} m, R = {fmt(B.ratio(D, P), 3)}')


def main(argc: int, *argv: str) -> int:
    a = list(argv[1:]); opt = {}
    for k in ('--x17', '--expect', '--json'):
        if k in a:
            j = a.index(k); opt[k] = a[j+1]; del a[j:j+2]
    R = load(a[0]); ids, drives, days, by = table(R)
    x17 = [json.loads(x) for x in open(opt['--x17'])] if '--x17' in opt else None
    print(f'X23 analysis of {a[0]}: {len(R)} records, {len(ids)} photos, {len(set(drives))} drives, days {dict(zip(*np.unique(days, return_counts=True)))}')
    G = gates(ids, by, x17, int(opt.get('--expect', 40))); ok = all(g for g, _ in G.values())
    identity_lines(ids, by, drives)
    res = run(estimands(ids, by), ids, drives, days, ok)
    if '--json' in opt:
        cv = lambda x: x.tolist() if isinstance(x, np.ndarray) else x
        json.dump(dict(gates={k: [bool(g), t] for k, (g, t) in G.items()}, answer=res['answer'], v1=res['v1'], v2=res['v2'], lodo=res['lodo'], dd1=res['dd1'], dd2=res['dd2'],
                       all={q: {k: cv(v) for k, v in o.items()} for q, o in res['all'].items()}), open(opt['--json'], 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
