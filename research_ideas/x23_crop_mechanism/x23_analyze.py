"""X23 analysis, RULES.md sections 2-5: estimands, effects, shares, rho, marks, verdicts, gates G1-G6, the step-0 identity mark, drive
bootstrap, 2011_09_26 alone, leave one recording day out. Mac or cluster CPU, seconds, no model.
usage: python x23_analyze.py <records.jsonl> [--x17 <X17 records.jsonl>] [--expect 40] [--json <out.json>]
   G2 uses the in-job X17 reference lines in records.jsonl (kind 'x17ref'); --x17 (X17's stored records from rlab7) only feeds the
   cross-GPU description, which is never a gate.
Counting (section 5): drives count equally, photos equally within a drive; 95% intervals from the drives redrawn 10,000 times, seed 20261225
(X17's judge.py scheme: multinomial counts over the drives, the same draws for every estimate of one photo set); differences paired by photo.
A ratio's interval is the 2.5 and 97.5 percentiles of the ratio of the two drive-equal means over the same draws.
Primary estimand v = ln(f_window / f_true) on L's window pixels (x23_solve.window_solve). Secondary: ln m, e_U, e_K (same rules, printed).
Repaired after review round 1 (review_r1/REVIEW.md; NOTES.md, "Repair after review round 1"). The changes follow the review's proposed rule
texts R1-R8, which the lead author still has to write into RULES.md:
- verdict 2 (R1, replaced after review round 2 by RC2, see below); rho is also printed in the network's own units (rho'), with what each
  mechanism predicts on these frames;
- step 0's mark (R2) is applied here, on the exact full-map repeat (records 'ident', T and L);
- G4 (R3) compares the window solve with what MoGe's own infer() returned; G6 (R4) uses RL, T resampled onto L's exact pixel grid (RC is
  description); G2 (R5, replaced before the freeze, see below);
- day-dependent (R8) only if the whole set is decided and leaving out a day gives a different decided answer;
- description lines: the shares without the photos whose SW donor is from another day (R7), the shares with T's mask on every fill arm
  (note 2), the pixels per token of P2 and P43 (note 3).
Repaired after review round 2 (review_r2/REVIEW.md; NOTES.md, "Repair after review 2"), as the author decided:
- RC1: the mark 'low' is two-sided (|share| <= .2 with the whole CI inside (-.35, .35)); a share far below 0 is 'middle', never 'low'.
  'shape' needs MI low, SW low and GR not high; MI and SW low with GR high is 'not decided' (grey sides move the guess as far as the cut).
- RC2: verdict 2 is description only and never changes the answer (there is no veto and no switch for one). Its labels name a pattern,
  not a cause: 'no label' (D_W's interval holds 0), 'opposite direction' (rho <= -.5 with CI upper < -.2), otherwise 'not opposite'.
  Day dependence (R8) uses verdict 1's answer only.
G2 in-job reference (team lead, 2026-12-24; NOTES.md): step 1 runs on ilab3, not on X17's A6000. G2 needs no particular GPU: on every
photo X23's T arm is set against X17's own code rerun in the same job on the same network (setting T36) and the L arm against Lp: infer()'s
fov in U within .05 degree, X17's frame-wide 'new' score (its own line) within .0005 in U and in K. The same pairs are printed as the
determinism description (the same input through the same network twice). X17's stored records only give the cross-GPU description (middle
and largest |difference|, photos beyond the tolerances), never a gate. ID is input only: no pass, no estimand; G3 is judged on its input."""
import json
import math
import sys

import numpy as np

DRAWS, SEED = 10000, 20261225
WIN_ARMS = ('T', 'L', 'SW', 'MI', 'GR', 'P2', 'P43', 'RC', 'RL')     # arms fed to the model that hold L's window (ID is input only)
TGRID = ('T', 'SW', 'MI', 'GR', 'P2', 'P43', 'RC')                    # arms fed to the model whose L window holds T's own pixels
FILLS = ('SW', 'MI', 'GR')
QUANT = (('v', 'primary: v = ln(f_window / f_true), the view the map implies on the window'), ('lnm', 'secondary: ln m'),
         ('eU', 'secondary: window error e, camera unknown (U)'), ('eK', 'secondary: window error e, true camera (K), K shift solved on the window'))
DAY0 = '2011_09_26'
DECIDED = ('content, camera level', 'content, scene level', 'shape')
GREY = 'grey sides move the guess as far as the cut does (MI and SW low, GR high)'      # RC1: verdict 1's text when MI, SW low and GR high
V2_NONE, V2_OPP, V2_NOT = "no label: the width cut's interval holds 0", 'opposite direction', 'not opposite'    # RC2: verdict 2's labels
V2_NOTE = ("the label names a pattern, not a cause: 'opposite direction' fits an error that follows ln(aspect) and also content in the rows the "
           'height cut removes')
X17_GPU = 'NVIDIA RTX A6000'       # research_autonomy/results/x17/log.txt (rlab7); named in the cross-GPU description only
REF_PAIRS = (('T', 'T36'), ('L', 'Lp'))                    # G2: X23's arm against the in-job rerun of X17's setting
G2_TOL = dict(fov=.05, new=.0005)                          # degrees (infer()'s fov, U); X17's frame-wide 'new' score (U and K)
ID_DECIDED = ('identity holds', 'identity does not hold')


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

    def est(self, x):
        return float(self.mean(x)[0])


def fmt(t, k=3):
    return '{:+.{k}f} [{:+.{k}f}, {:+.{k}f}]'.format(*t, k=k)


def mark(t):
    """Section 3 as review round 2 (RC1) amends it: 'high' = share >= .5 with CI lower > .3; 'low' = |share| <= .2 with the whole CI inside
    (-.35, .35); otherwise 'middle'. A share far below 0 (the fill moves v the opposite way to the cut) is 'middle', never 'low'. NaN: 'middle'."""
    s, lo, hi = t
    if s >= .5 and lo > .3:
        return 'high'
    if abs(s) <= .2 and -.35 < lo and hi < .35:
        return 'low'
    return 'middle'


def verdict1(cut, marks):
    """No verdict if the cut's interval holds 0. content, camera level = MI high, GR not low, SW low; content, scene level = MI high, GR not
    low, SW high; shape = MI low, SW low and GR not high (RC1); MI and SW low with GR high is not decided (GREY); everything else not decided."""
    if cut[1] <= 0 <= cut[2]:
        return 'no verdict: the interval of the cut effect holds 0'
    MI, GR, SW = marks['MI'], marks['GR'], marks['SW']
    if MI == 'high' and GR != 'low' and SW == 'low':
        return 'content, camera level'
    if MI == 'high' and GR != 'low' and SW == 'high':
        return 'content, scene level'
    if MI == 'low' and SW == 'low':
        return 'shape' if GR != 'high' else 'not decided: '+GREY
    return 'not decided'


def verdict2(DW, rho):
    """Review round 2, RC2 (description only; it never changes the answer): no label if the interval of D_W holds 0; 'opposite direction' if
    rho <= -.5 with CI upper < -.2; otherwise 'not opposite'. The label names a pattern, not a cause (V2_NOTE): the height cut changes the
    frame's shape and also removes the top and bottom rows, so rho near -1 fits an error that follows ln(aspect) and also content in those rows."""
    if DW[1] <= 0 <= DW[2]:
        return V2_NONE
    r, lo, hi = rho
    if r <= -.5 and hi < -.2:
        return V2_OPP
    return V2_NOT


def predictions(z, B, cut):
    """What each mechanism predicts for rho (in v) and rho' (in g = ln(f_window / half diagonal of the frame fed)) on these frames, from the
    frames' sizes and true focals only (description, R1; labels as review round 2, RC2: on the 2011_09_26 camera with a cut of -.16, aspect law
    in MoGe's unit +1.87 | -1.00, v linear in ln(aspect) -1.00 | +.69, content in the sides only 0 | +.10, focal proportional to the frame
    width 0 | -.40, constant focal in MoGe's unit +.06 | not defined). z: per-photo ln(f_true / half diagonal) g*, ln(aspect) a*, ln(width) w*,
    ln(f_true) f* for T, L, HC; cut: per-photo v_L - v_T (the aspect laws are fitted to its drive-equal mean)."""
    m = B.est; c = m(cut); dGL, dGH = z['gL']-z['gT'], z['gHC']-z['gT']; dAL, dAH = z['aL']-z['aT'], z['aHC']-z['aT']
    k = (c+m(dGL))/m(dAL); kv = c/m(dAL); DWw = (z['wL']-z['wT'])-(z['fL']-z['fT']); DHw = (z['wHC']-z['wT'])-(z['fHC']-z['fT'])
    with np.errstate(divide='ignore', invalid='ignore'):
        return {f"aspect law in MoGe's unit (g = c + k ln aspect, k {k:+.2f} fitted to the cut)": (m(k*dAH-dGH)/c, m(k*dAH)/m(k*dAL)),
                f'v linear in ln(aspect) (k {kv:+.2f} fitted to the cut)': (m(kv*dAH)/c, m(kv*dAH+dGH)/m(cut+dGL)),
                'content in the sides only (v moves with the width cut only)': (0., m(dGH)/m(cut+dGL)),
                'focal proportional to the frame width': (m(DHw)/m(DWw), m(DHw+dGH)/m(DWw+dGL)),
                "constant focal in MoGe's unit (no cut in g)": (m(dGH)/m(dGL), float('nan'))}


def effects(E, B, qn):
    """E[qn]: {'T': array, 'L': ..., 'SW', 'MI', 'GR', 'T@HC', 'HC@HC', ...}. Returns the effects, shares, marks, rho and both verdicts;
    for v also D', rho' (the network's own units) and the mechanisms' predictions."""
    e = E[qn]; o = {}
    cut = e['L']-e['T']; o['cut'] = B.ci(cut)
    o['sides'] = {f: B.ci(e[f]-e['T']) for f in FILLS}
    o['share'] = {f: B.ratio(e[f]-e['T'], cut) for f in FILLS}
    o['mark'] = {f: mark(o['share'][f]) for f in FILLS}
    o['v1'] = verdict1(o['cut'], o['mark'])
    DH = e['HC@HC']-e['T@HC']; o['D_W'] = o['cut']; o['D_H'] = B.ci(DH); o['rho'] = B.ratio(DH, cut); o['v2'] = verdict2(o['D_W'], o['rho'])
    if qn == 'v' and 'size' in E:
        z = E['size']; DWp = cut+z['gL']-z['gT']; DHp = DH+z['gHC']-z['gT']
        o['D_Wp'] = B.ci(DWp); o['D_Hp'] = B.ci(DHp); o['rhop'] = B.ratio(DHp, DWp); o['pred'] = predictions(z, B, cut)
    if qn == 'v' and 'vTm' in E:
        t = E['vTm']; o['share_Tmask'] = {f: B.ratio(t[f]-t['T'], cut) for f in FILLS}
    return o


def describe(E, B, say, prefix='   '):
    """Description lines: P2 / P43, RC, RL, the means per arm, the implied view in degrees. (ID - T through the model is gone with ID's pass;
    the determinism description is printed with the gates: X23's T against the in-job X17 reference T36.)"""
    v = E['v']
    say(prefix+'v per arm on L\'s window (drive-equal mean): '+'; '.join(f'{a} {B.est(v[a]):+.4f}' for a in WIN_ARMS if a in v))
    if 'fov' in E:
        say(prefix+'implied view on L\'s window, degrees (drive-equal mean): '+'; '.join(f'{a} {B.est(E["fov"][a]):.2f}' for a in WIN_ARMS if a in E['fov'])+f'; true {B.est(E["fov_true"]):.2f}')
    for a in ('P2', 'P43'):
        if f'{a}@whole' in v:
            d = B.ci(v[f'{a}@whole']-v['T@whole']); t = B.ci(v['T@whole']); p = B.ci(v[f'{a}@whole'])
            say(prefix+f'{a} (description): v on the whole photo T {fmt(t, 4)}, {a} {fmt(p, 4)}, {a} - T {fmt(d, 4)}: '+('moves toward 0' if abs(p[0]) < abs(t[0]) else 'does not move toward 0')
                + f'; on L\'s window {a} - T {fmt(B.ci(v[a]-v["T"]), 4)}')
    if 'ppt' in E and all(a in E['ppt'] for a in ('T', 'P2', 'P43')):
        say(prefix+'pixels per token side (drive-equal mean): '+'; '.join(f'{a} {B.est(E["ppt"][a]):.1f}' for a in ('T', 'L', 'HC', 'RC', 'RL', 'P2', 'P43') if a in E['ppt'])
            + ': P2 and P43 get 3,600 tokens for more pixels, so their change also holds a change of resolution (X17: 1,800 instead of 3,600 tokens moved e by .028, U)')
    if 'RC' in v:
        say(prefix+f'RC (T cut to L\'s window in T\'s pixels) - L: {fmt(B.ci(v["RC"]-v["L"]), 4)}; RL (T resampled onto L\'s grid) - L: '
            + (fmt(B.ci(v['RL']-v['L']), 4) if 'RL' in v else 'not recorded'))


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
        if 'share_Tmask' in o:
            say('   sensitivity (description): the same shares with T\'s mask on L\'s window in every fill arm: '+'; '.join(f'{f} {fmt(o["share_Tmask"][f], 2)}' for f in FILLS))
        say(f'   verdict 1 (fills): {o["v1"]}' + ('' if qn == 'v' else '   [secondary, printed only]'))
        say(f'   height cut vs width cut: D_W = {fmt(o["D_W"], k)}, D_H = HC - T on HC\'s pixels {fmt(o["D_H"], k)}, rho {fmt(o["rho"], 2)} -> verdict 2 (description): {o["v2"]}' + ('' if qn == 'v' else '   [secondary]'))
        if 'rhop' in o:
            say(f'   in the network\'s own units, g = ln(f_window / half diagonal of the frame fed) (description): D\'_W {fmt(o["D_Wp"], k)}, D\'_H {fmt(o["D_Hp"], k)}, rho\' '
                + ('not defined: the interval of D\'_W holds 0 (no cut in g)' if o['D_Wp'][1] <= 0 <= o['D_Wp'][2] else fmt(o['rhop'], 2)))
            say('   predicted on these frames, rho in v | rho\' in g (description): '+'; '.join(f'{name} {a:+.2f} | ' + (f'{b:+.2f}' if np.isfinite(b) else 'not defined') for name, (a, b) in o['pred'].items()))
    return out


def answer(o, gates_ok):
    """The one answer of section 6 for one photo set: verdict 1 of the primary estimand, or no verdict if a gate fails (day dependence added
    by the caller). Verdict 2 is description only and never enters (review round 2, RC2)."""
    if not gates_ok:
        return 'no verdict: a gate fails'
    return o['v']['v1']


def run(E, ids, drives, days, gates_ok, say=print, sw_other=None):
    """Whole set, 2011_09_26 alone, without the photos whose SW donor is from another day, each recording day left out.
    Day dependence (review round 1, R8): 'day-dependent' only if the whole set gives a decided answer and leaving out one recording day gives a
    different decided answer; a day whose leaving out gives 'not decided' or 'no verdict' is named with the subset's shares, and the whole-set
    answer stands. The answers compared are verdict 1's (answer()); a change of verdict 2 when a day is left out (dd2) is description only
    (review round 2, RC2 and RC8). Returns dict(answer, v1, v2, lodo, dd1, dd2, all, ...)."""
    drives, days = np.asarray(drives), np.asarray(days)
    sub = lambda k: {qn: ({a: np.asarray(x)[k] for a, x in d.items()} if isinstance(d, dict) else np.asarray(d)[k]) for qn, d in E.items()}
    o = report(E, drives, say, 'all photos'); res = dict(v1=o['v']['v1'], v2=o['v']['v2'], all=o)
    a = answer(o, gates_ok); res['answer_before_days'] = a
    k = days == DAY0
    if k.any() and not k.all():
        res['day0'] = report(sub(k), drives[k], say, f'{DAY0} alone ({int(k.sum())} photos), description')
    if sw_other is not None and np.any(sw_other) and not np.all(sw_other):
        k = ~np.asarray(sw_other, bool); p = report(sub(k), drives[k], say, f'without the {int((~k).sum())} photos whose SW donor is from another day ({int(k.sum())} photos), description')
        res['no_other_day_donor'] = dict(v1=p['v']['v1'], share={f: p['v']['share'][f] for f in FILLS})
    lodo = {}
    for d in sorted(set(days)):
        k = days != d
        if k.sum() == 0 or len(set(drives[k])) < 2:
            lodo[d] = dict(v1='no photos left', v2='no photos left', answer='no photos left', n=int(k.sum())); continue
        p = report(sub(k), drives[k], say, f'recording day {d} left out ({int(k.sum())} photos)')
        lodo[d] = dict(v1=p['v']['v1'], v2=p['v']['v2'], answer=answer(p, gates_ok), share={f: p['v']['share'][f] for f in FILLS}, n=int(k.sum()))
    res['lodo'] = lodo
    changed = {d: x for d, x in lodo.items() if x['answer'] in DECIDED and x['answer'] != a}
    open_ = {d: x for d, x in lodo.items() if x['answer'] not in DECIDED and x['answer'] != 'no photos left'}
    res['dd1'] = bool(a in DECIDED and changed); res['dd2'] = any(x['v2'] != res['v2'] for x in lodo.values() if x['v2'] != 'no photos left')
    res['answer'] = 'day-dependent' if res['dd1'] else a
    sh = lambda x: ', '.join(f'{f} {x["share"][f][0]:+.2f} [{x["share"][f][1]:+.2f}, {x["share"][f][2]:+.2f}]' for f in FILLS)
    say('\n=== verdicts (primary estimand v; this model, these photos, this cut) ===')
    say(f'verdict 1, fills: {res["v1"]}')
    say(f'verdict 2, height cut vs width cut (description only; it never changes the answer): {res["v2"]}'
        + (' (changes when a recording day is left out, description: ' + '; '.join(f'{d}: {x["v2"]}' for d, x in lodo.items()) + ')' if res['dd2'] else ''))
    say(f'   {V2_NOTE}')
    if res['dd1']:
        say('day-dependent: the whole set gives "%s", but leaving out ' % a + '; '.join(f'{d} gives "{x["answer"]}" (shares {sh(x)})' for d, x in changed.items()))
    elif a in DECIDED and open_:
        say(f'the whole-set answer "{a}" stands; leaving out ' + '; '.join(f'{d} ({x["n"]} photos left) gives "{x["answer"]}" (shares {sh(x)})' for d, x in open_.items()))
    say(f'ANSWER: {res["answer"]}' + ('' if gates_ok else '   (gates failed: see above)'))
    return res


# ---------------------------------------------------------------- records -> estimands and gates

def _rows(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def load(path):
    """X23's arm lines (ID's input-only line included)."""
    return [r for r in _rows(path) if 'arm' in r]


def load_ref(path):
    """The in-job X17 reference lines (kind 'x17ref': X17's own code rerun on the same photo and network, settings T36 and Lp, U and K)."""
    return [r for r in _rows(path) if r.get('kind') == 'x17ref']


def load_runs(path):
    """The run start records (GPU name, torch and CUDA versions, ...)."""
    return [r for r in _rows(path) if r.get('run') == 'start']


def table(R):
    """records -> (ids, drives, days, by[id][arm])."""
    by = {}
    for r in R:
        by.setdefault(r['id'], {})[r['arm']] = r
    ids = sorted(by, key=lambda i: next(iter(by[i].values()))['idx'])
    return ids, [next(iter(by[i].values()))['scene'] for i in ids], [next(iter(by[i].values()))['day'] for i in ids], by


def half_diag(hw):
    return (hw[0]**2+hw[1]**2)**.5/2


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
    # sizes for D', rho' and the predictions (R1): ln(f_true / half diagonal), ln(aspect), ln(width), ln(f_true), each frame's own pixels
    z = {}
    for a in ('T', 'L', 'HC'):
        hw = [by[i][a]['hw'] for i in ids]; f = np.array([by[i][a]['K'][0] for i in ids])
        z['g'+a] = np.log(f/np.array([half_diag(x) for x in hw])); z['a'+a] = np.log([x[1]/x[0] for x in hw]); z['w'+a] = np.log([x[1] for x in hw]); z['f'+a] = np.log(f)
    E['size'] = z
    E['ppt'] = {a: np.array([math.sqrt(by[i][a]['hw'][0]*by[i][a]['hw'][1]/by[i][a]['tokens']) for i in ids]) for a in ('T', 'L', 'HC', 'RC', 'RL', 'P2', 'P43') if all(a in by[i] for i in ids)}
    if all('v_Tmask' in by[i][a]['win']['L'] for i in ids for a in FILLS):
        E['vTm'] = {a: np.array([g(i, a, 'L', 'v_Tmask') for i in ids]) for a in FILLS}; E['vTm']['T'] = E['v']['T']
    return E


def sw_other_day(ids, by):
    """True for the photos whose SW donor comes from another recording day (R7: shares are also printed without them)."""
    return np.array([by[i].get('SW', {}).get('donor_flag') == 'other_day' for i in ids])


def _big(x):
    return float(np.max(x)) if len(x) else float('nan')        # np.max keeps a NaN visible


def _mid(x):
    return float(np.median(x)) if len(x) else float('nan')


def g2_pairs(ids, by, ref):
    """G2's pairs: X23's arm (T, L) against the in-job X17 reference line of the same photo (T36, Lp) and camera. Returns
    (D {(id, arm, quantity, cam): |difference|} with quantity 'fov' (infer()'s fov, U only: in K the fov is infer()'s input) or 'new'
    (X17's frame-wide score by its own line, U and K); miss [(id, arm, cam)]: no line, or another size / tokens / photo as fed;
    same {arm: [the reference's input equals the arm's bit for bit]} (description))."""
    X = {(r['id'], r['setting'], r['cam']): r for r in ref}; D = {}; miss = []; same = {}
    for i in ids:
        for a, s in REF_PAIRS:
            r = by[i].get(a)
            for c in 'UK':
                x = X.get((i, s, c))
                if r is None or 'frame' not in r or x is None or x['tokens'] != r['tokens'] or list(x['hw']) != list(r['hw']) or list(x.get('fed', [])) != list(r['hw']):
                    miss.append((i, a, c)); continue
                D[i, a, 'new', c] = abs(r['frame']['e_'+c]-x['new'])
                if c == 'U':
                    D[i, a, 'fov', c] = abs(r['infer']['fov_U']-x['fov'])
                    same.setdefault(a, []).append(x.get('sha_fed') is not None and x.get('sha_fed') == r.get('sha_image'))
    return D, miss, same


def run_info(runs):
    """GPU name, torch and CUDA versions from the run start record(s) (several if the run was resumed)."""
    if not runs:
        return 'run start record not given'
    s = []
    for r in runs:
        t = f'GPU {r.get("gpu")} (device {r.get("device")}), torch {r.get("torch")}, CUDA {r.get("cuda", "not recorded")}'
        if t not in s:
            s.append(t)
    return '; '.join(s)


def cross_gpu(ids, ref, x17, runs):
    """Cross-GPU description (never a gate): the in-job X17 reference against X17's stored records (rlab7's A6000), same photo, setting and
    camera, per quantity (fov U; new U; new K): middle and largest |difference|, and how many photos exceed .05 degree / .0005 (a photo
    exceeds if its T36 or its Lp line does; NaN counts as exceeding). Returns (printed lines, data)."""
    head = (f'cross-GPU description (a description, not a gate; it changes no gate and no verdict): the in-job X17 reference (run start record: {run_info(runs)}) '
            f'against X17\'s stored records (rlab7, {X17_GPU}), same photo, setting and camera; tolerances, stated for reading only: {G2_TOL["fov"]} degree (fov U), {G2_TOL["new"]} (\'new\' U and K)')
    if x17 is None:
        return [head, '   X17\'s stored records not given (--x17): nothing compared'], None
    S = {(r['id'], r['setting'], r['cam']): r for r in x17}; keep = set(ids); Q = {('fov', 'U'): [], ('new', 'U'): [], ('new', 'K'): []}; miss = 0; nref = 0
    for r in ref:
        if r['id'] not in keep:
            continue
        nref += 1; x = S.get((r['id'], r['setting'], r['cam']))
        if x is None or x.get('tokens') != r['tokens'] or list(x.get('hw', [])) != list(r['hw']):
            miss += 1; continue
        for q in (('fov', 'new') if r['cam'] == 'U' else ('new',)):
            Q[q, r['cam']].append((r['id'], r['setting'], abs(float(r[q])-float(x[q]))))
    lines = [head]; data = dict(missing=miss, lines=nref)
    for (q, c), v in Q.items():
        tol = G2_TOL[q]; d = [t[2] for t in v]; beyond = {(i, s) for i, s, x in v if not x <= tol}; photos = {i for i, _, _ in v}
        by_s = {s: len({i for i, ss in beyond if ss == s}) for _, s in REF_PAIRS}; nph = len({i for i, _ in beyond})
        data[f'{q} {c}'] = dict(middle=_mid(d), largest=_big(d), photos_beyond=nph, photos=len(photos), beyond_by_setting=by_s)
        name = "infer() fov, U" if q == 'fov' else f"X17's 'new' score, {c}"
        unit = ' degrees' if q == 'fov' else ''; k = 4 if q == 'fov' else 5
        lines.append(f'   {name}: middle {_mid(d):.{k}f}, largest {_big(d):.{k}f}{unit}; photos beyond {tol}: {nph} of {len(photos)} (' + ', '.join(f'{s} {x}' for s, x in by_s.items()) + ')')
    lines.append(f'   {miss} of {nref} reference lines have no stored X17 line of the same size and tokens')
    return lines, data


def gates(ids, by, ref=None, x17=None, expect=40, say=print, runs=None, desc=None):
    """G1-G6 of section 4 from the stored records; G4 and G6 as review round 1 proposes them (R3, R4); G2 as the team lead changed it on
    2026-12-24 (no particular GPU). ref: the in-job X17 reference lines (kind 'x17ref'; None: G2 not checked = fails); x17: X17's stored
    records (rlab7), for the cross-GPU description only; runs: the run start records (GPU, torch, CUDA); desc: a dict, if given, gets the
    determinism and cross-GPU descriptions. After the gate lines the determinism and cross-GPU descriptions are printed (never gates)."""
    G = {}; n = len(ids); post = []; nan = float('nan')
    sp = [all(r.get('same_pixels') for r in by[i].values()) for i in ids]
    G['G1'] = (n == expect and all(sp), f'{sum(sp)} of {n} photos equal the cohort pixel for pixel (expected {expect})')
    if ref is None:
        G['G2'] = (False, 'not checked: the in-job X17 reference lines (kind x17ref) are missing')
    else:
        D, miss, same = g2_pairs(ids, by, ref)
        big = lambda a, q, c: _big([d for (i, aa, qq, cc), d in D.items() if (aa, qq, cc) == (a, q, c)])
        bad = [(i, a, q, c) for (i, a, q, c), d in D.items() if not d <= G2_TOL[q]]          # NaN fails
        nbad = len({b[0] for b in bad}); keys = {(a, q, c) for (_, a, q, c) in D}
        G['G2'] = (n > 0 and not miss and not bad and len(keys) == 6,
                   f'X23\'s T against the in-job rerun of X17\'s T36 and L against Lp (X17\'s own frames, settings, Model call and line; same job, same loaded network), every photo, any GPU: '
                   f'infer() fov, U: largest T {big("T", "fov", "U"):.4f}, L {big("L", "fov", "U"):.4f} degrees (allowed {G2_TOL["fov"]}); X17\'s frame-wide \'new\' score: largest '
                   f'T U {big("T", "new", "U"):.5f}, K {big("T", "new", "K"):.5f}, L U {big("L", "new", "U"):.5f}, K {big("L", "new", "K"):.5f} (allowed {G2_TOL["new"]}); '
                   f'{nbad} of {n} photos fail; {len(miss)} pairs missing or of another size / tokens' + (f'; failing: {[f"{i} {a} {q} {c}" for i, a, q, c in bad[:6]]}' if bad else ''))
        dt = {a: dict(fov_U=big(a, 'fov', 'U'), new_U=big(a, 'new', 'U'), new_K=big(a, 'new', 'K'), same_input=sum(same.get(a, [])), pairs=len(same.get(a, []))) for a, _ in REF_PAIRS}
        post.append('determinism (a description, not a gate; the same numbers G2 uses): X23\'s T arm and the in-job X17 reference T36 are the same input through the same network twice: '
                    f'largest |difference| infer() fov U {dt["T"]["fov_U"]:.4f} degrees, \'new\' U {dt["T"]["new_U"]:.5f}, K {dt["T"]["new_K"]:.5f}; inputs equal bit for bit on {dt["T"]["same_input"]} of {dt["T"]["pairs"]} photos. '
                    f'L against Lp likewise: fov U {dt["L"]["fov_U"]:.4f}, \'new\' U {dt["L"]["new_U"]:.5f}, K {dt["L"]["new_K"]:.5f}; inputs equal on {dt["L"]["same_input"]} of {dt["L"]["pairs"]}')
        cl, cd = cross_gpu(ids, ref, x17, runs); post += cl
        if desc is not None:
            desc.update(determinism=dt, cross_gpu=cd, runs=run_info(runs), lines=list(post))
    ok = [bool(by[i].get('ID', {}).get('id_equals_T')) for i in ids]
    G['G3'] = (all(ok) and n > 0, f'ID\'s input equals T\'s bit for bit on {sum(ok)} of {n} photos (ID is input only: not fed to the model)')
    bad = []; w = {'fov': [], 'U': [], 'K': [], 'sU': [], 'sK': []}
    for i in ids:
        r = by[i]['T']; f = r['win']['full']; m = r['m']
        a = abs(f['fov_frame']-r['infer']['fov_U']); b, c = float(r['frame']['rel_U']), float(r['frame']['rel_K'])
        for k, x in (('fov', a), ('U', b), ('K', c), ('sU', abs(f['shift_U']-r['moge']['shift_U'])*m), ('sK', abs(f['shift_K']-r['moge']['shift_K'])*m)):
            w[k].append(x)
        if not (a <= .1 and b <= 1e-3 and c <= 1e-3):     # NaN fails
            bad.append(i)
    big = {k: (float(np.max(x)) if x else nan) for k, x in w.items()}         # np.max keeps a NaN visible
    G['G4'] = (not bad and n > 0, f'window solve on the whole of T against what MoGe\'s own infer() returned in the same pass: largest fov difference {big["fov"]:.4f} degrees (allowed .1); '
               f'depth (z_net + shift) m from the window solve\'s shifts against infer()\'s depth, inside infer()\'s mask: largest relative difference U {big["U"]:.1e}, K {big["K"]:.1e} (allowed 1e-3); {len(bad)} photos fail'
               f'. Description: against MoGe\'s solve called again, shift U {big["sU"]:.4f} m, K {big["sK"]:.4f} m')
    t = [np.median([by[i][a]['win']['L']['e_X']-by[i][a]['win']['L']['e_K'] for i in ids]) for a in ('T', 'L')]
    G['G5'] = (all(.04 <= x <= .11 for x in t), f'focal x1.10 with the camera moves the window error by (middle photo) T {t[0]:+.4f}, L {t[1]:+.4f} (allowed +.04 to +.11)')
    B = Boot([by[i]['T']['scene'] for i in ids]); fv = lambda a: np.array([by[i][a]['win']['L']['fov'] for i in ids])
    d = fv('RL')-fv('L'); dm = B.est(d); rc = fv('RC')-fv('L')
    G['G6'] = (bool(np.all(np.abs(d) <= .5)) and abs(dm) <= .1, f'T resampled onto L\'s pixel grid (RL, L\'s tokens) against L, implied view on L\'s window: largest {np.max(np.abs(d)):.3f} degrees (allowed .5), '
               f'drive-equal mean {dm:+.3f} (allowed .1). Description: T cut to L\'s window in T\'s pixels (RC) against L: largest {np.max(np.abs(rc)):.3f}, drive-equal mean {B.est(rc):+.3f}')
    for k, (gg, tx) in G.items():
        say(f'{k} {"holds" if gg else "FAILS"}: {tx}')
    for x in post:                                      # descriptions, never gates
        say(x)
    extra = [by[i]['SW'].get('donor_flag') for i in ids]
    say(f'SW donors: {extra.count("same_day")} same day, {extra.count("other_day")} another day (flagged: ' + ', '.join(i for i in ids if by[i]['SW'].get('donor_flag') == 'other_day') + ')')
    return G


def identity_mark(R):
    """R: (estimate, lo, hi) of the ratio D_obs / D_pred. 'inside' [.8, 1.2], wholly 'outside' it, or 'neither'."""
    if .8 <= R[1] and R[2] <= 1.2:
        return 'inside'
    if R[2] < .8 or R[1] > 1.2:
        return 'outside'
    return 'neither'


def identity_verdict(marks):
    return 'identity holds' if all(x == 'inside' for x in marks) else 'identity does not hold' if any(x == 'outside' for x in marks) else 'not decided'


def identity_set(ids, by, drives, say, title, arms=('T', 'L')):
    B = Boot(drives); Rs = {}; say(f'  [{title}: {len(ids)} photos, {len(B.u)} drives]')
    for a in arms:
        D = np.array([by[i][a]['ident']['D_obs'] for i in ids]); P = np.array([by[i][a]['ident']['D_pred'] for i in ids]); Rs[a] = B.ratio(D, P)
        say(f'   {a}: D_obs {fmt(B.ci(D))} m, D_pred {fmt(B.ci(P))} m, R = {fmt(Rs[a], 3)} -> {identity_mark(Rs[a])} [.8, 1.2]')
    v = identity_verdict([identity_mark(Rs[a]) for a in arms]); say(f'   -> {v}')
    return v, Rs


def identity(ids, by, drives, days, say=print):
    """Step 0's mark (RULES section 1 (a)) applied in step 1 on the exact full-map repeat, records 'ident' of T and L, as review round 1
    proposes it (R2): R = drive-equal mean D_obs / drive-equal mean D_pred; 'identity holds' if R's interval lies inside [.8, 1.2] for both
    T and L, 'does not hold' if it lies wholly outside for either, otherwise 'not decided'. Also 2011_09_26 alone (description) and each
    recording day left out (day-dependent by the R8 rule)."""
    ids = list(ids); drives, days = np.asarray(drives), np.asarray(days)
    say('\nstep 0 identity, the mark (applied on the full map in step 1; records ident, T and L):')
    v, Rs = identity_set(ids, by, drives, say, 'all photos'); out = dict(whole=v, R={a: list(map(float, Rs[a])) for a in Rs}, lodo={})
    k = days == DAY0
    if k.any() and not k.all():
        identity_set([i for i, x in zip(ids, k) if x], by, drives[k], say, f'{DAY0} alone, description')
    for d in sorted(set(days)):
        k = days != d
        if len(set(drives[k])) >= 2:
            out['lodo'][d] = identity_set([i for i, x in zip(ids, k) if x], by, drives[k], say, f'recording day {d} left out')[0]
    out['day_dependent'] = v in ID_DECIDED and any(x in ID_DECIDED and x != v for x in out['lodo'].values())
    out['verdict'] = 'day-dependent' if out['day_dependent'] else v
    say(f'STEP 0 MARK (full map): {out["verdict"]}' + (' (' + '; '.join(f'{d} left out: {x}' for d, x in out['lodo'].items()) + ')' if out['day_dependent'] else ''))
    return out


def main(argc: int, *argv: str) -> int:
    a = list(argv[1:]); opt = {}
    for k in ('--x17', '--expect', '--json'):
        if k in a:
            j = a.index(k); opt[k] = a[j+1]; del a[j:j+2]
    R = load(a[0]); ids, drives, days, by = table(R); ref = load_ref(a[0]); desc = {}
    x17 = [json.loads(x) for x in open(opt['--x17'])] if '--x17' in opt else None      # X17's stored records: the cross-GPU description only
    print(f'X23 analysis of {a[0]}: {len(R)} arm records, {len(ref)} X17 reference records, {len(ids)} photos, {len(set(drives))} drives, days {dict(zip(*np.unique(days, return_counts=True)))}')
    G = gates(ids, by, ref, x17, int(opt.get('--expect', 40)), runs=load_runs(a[0]), desc=desc); ok = all(g for g, _ in G.values())
    idn = identity(ids, by, drives, days)
    res = run(estimands(ids, by), ids, drives, days, ok, sw_other=sw_other_day(ids, by))
    if '--json' in opt:
        cv = lambda x: x.tolist() if isinstance(x, np.ndarray) else x
        json.dump(dict(gates={k: [bool(g), t] for k, (g, t) in G.items()}, g2_description=desc, identity=idn, answer=res['answer'], v1=res['v1'], v2=res['v2'], lodo=res['lodo'], dd1=res['dd1'], dd2=res['dd2'],
                       v2_role='description only; it never changes the answer', v2_note=V2_NOTE, all={q: {k: cv(v) for k, v in o.items()} for q, o in res['all'].items()}), open(opt['--json'], 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
