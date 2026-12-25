"""X17: gates, counts and verdicts of experiments/X17_feeding_steps/SPEC.md from the stored records. Mac, seconds, no model.
usage: python code/x17/judge.py <records.jsonl>        python code/x17/judge.py --test    (made-up records with a known answer)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); DRAWS, SEED, CONST = 10000, 20261225, .0407
CHAIN = [('score rule', 'A0 old', 'A0 new'), ('size of the input', 'A0 new', 'W18 new'), ('tokens', 'W18 new', 'W36 new'), ('what is scored', 'W36 new', 'W36 window'), ('what is seen, and more tokens per pixel', 'W36 window', 'C36 new'), ('turn', 'C36 new', 'L36 new')]
CROP = [('W36 new', 'C36 new'), ('T36 new', 'L36 new'), ('W18 new', 'C18 new'), ('T18 new', 'L18 new')]; NINE = ('A0', 'W18', 'W36', 'T18', 'T36', 'C18', 'C36', 'L18', 'L36', 'S36', 'Lp'); NAME = dict(U='camera unknown', K='true camera')


def judge(rows, old, pub, say=print):
    """rows: records; old, pub: {(id, cam): error}. Returns the verdicts."""
    ids = sorted({r['id'] for r in rows}); sc = {r['id']: r['scene'] for r in rows}; s = np.array([sc[i] for i in ids]); u = np.unique(s); v = {}
    for r in rows:
        for k in ('new', 'old', 'window'):
            if k in r: v.setdefault((r['cam'], f"{r['setting']} {k}"), {})[r['id']] = r[k]
    v = {k: np.array([x[i] for i in ids]) for k, x in v.items()}; assert sorted((r['id'], r['setting'], r['cam']) for r in rows) == sorted([(i, k, c) for i in ids for k in NINE for c in 'UK']+[(i, k, 'X') for i in ids for k in ('W36', 'L36')]) and all(np.isfinite(x).all() for x in v.values()), 'records are not complete'
    A = np.array([(s == d)/(s == d).sum() for d in u]); W = np.vstack([np.ones(len(u)), np.random.default_rng(SEED).multinomial(len(u), np.full(len(u), 1/len(u)), DRAWS)])/len(u); mean = lambda x: W @ (A @ x)
    q = lambda g: (g[0], *np.percentile(g[1:], [2.5, 97.5])); t = lambda g, k=3: '{:+.{k}f} [{:+.{k}f}, {:+.{k}f}]'.format(*q(g), k=k); out = {}
    say(f'{len(ids)} photos, {len(u)} drives; pixels the same as in the old runs: {len({r["id"] for r in rows if r["same_pixels"]})} of {len(ids)}')
    gate = {}
    for c in 'UK':
        a = np.abs(v[c, 'A0 old']-[old[i, c] for i in ids]); b = np.abs(v[c, 'L36 new']-[pub[i, c] for i in ids]); gate['G2', c] = np.median(a) <= .01; gate['G3', c] = np.median(b) <= .002
        say(f'gates, {NAME[c]}: G2 middle size of the difference to the old runs {np.median(a):.4f} (largest {a.max():.4f}) {"holds" if gate["G2", c] else "FAILS"}; G3 to the published run {np.median(b):.4f} (largest {b.max():.4f}) {"holds" if gate["G3", c] else "FAILS"}')
    for k in ('W36', 'L36'): a = np.median(v['X', k+' new']-v['K', k+' new']); gate['G4', k] = .04 <= a <= .11; say(f'control, focal length times 1.10 on {k}: middle change {a:+.4f} {"holds" if gate["G4", k] else "FAILS"}')
    good = all(gate.values()) and len(ids) == 40; out['gates'] = good
    for c in 'UK':
        g = mean(v[c, 'L36 new']-v[c, 'A0 old']); x = np.mean([v[c, b]-v[c, a] for a, b in CROP], 0); e = mean(x); sh = e/g; lo, hi = np.percentile(sh[1:], [2.5, 97.5]); z = q(g)
        verdict = 'no gap to explain' if z[1] <= 0 <= z[2] else 'mostly the cut' if lo > .5 else 'mostly not the cut' if hi < .5 else 'not decided'; out[c] = verdict if good else 'no verdict: a gate fails'
        say(f'\n{NAME[c]}: mean signed error, old feeding {mean(v[c, "A0 old"])[0]:+.3f}, published feeding {mean(v[c, "L36 new"])[0]:+.3f}; gap {t(g)}\n   effect of cropping {t(e)}; share of the gap {sh[0]:.2f} [{lo:.2f}, {hi:.2f}] -> {out[c]}')
        a, b = (np.mean([mean(v[c, y]-v[c, x]) for x, y in z], 0) for z in ((('W18 new', 'W18 window'), ('W36 new', 'W36 window')), (('W18 window', 'C18 new'), ('W36 window', 'C36 new')))); say(f'   its two parts, W to C, mean of 1,800 and 3,600 tokens: what is scored {t(a)}, what is seen {t(b)}; larger part: {"what is scored" if abs(a[0]) > abs(b[0]) else "what is seen"}')
        say('   four single differences: '+'; '.join(f'{a.split()[0]} to {b.split()[0]} {t(mean(v[c, b]-v[c, a]))}' for a, b in CROP))
        tot = np.zeros(DRAWS+1)
        for n, a, b in CHAIN: d = mean(v[c, b]-v[c, a]); tot = tot+d; say(f'   chain, {n} ({a} to {b}): {t(d)}')
        assert np.allclose(tot, g); say(f'   turn alone (W to T): 1,800 tokens {t(mean(v[c, "T18 new"]-v[c, "W18 new"]))}, 3,600 {t(mean(v[c, "T36 new"]-v[c, "W36 new"]))}')
        say(f'   strip S36, shape of the whole photo, against C36: {t(mean(v[c, "S36 new"]-v[c, "C36 new"]))}; against W36: {t(mean(v[c, "S36 new"]-v[c, "W36 new"]))}; L with the tokens per pixel of W36, against L36: {t(mean(v[c, "Lp new"]-v[c, "L36 new"]))}, against T36 (cut at equal tokens per pixel): {t(mean(v[c, "Lp new"]-v[c, "T36 new"]))}')
        say('   mean signed error, new score: '+'; '.join(f'{k} {mean(v[c, k+" new"])[0]:+.3f}' for k in ('A0', 'W18', 'W36', 'T18', 'T36', 'C18', 'C36', 'L18', 'L36', 'S36', 'Lp')))
        G = {k: 100*(1-mean(np.abs(v[c, k+' new']+CONST))/mean(np.abs(v[c, k+' new']))) for k in ('A0', 'W18', 'W36', 'T36', 'C18', 'C36', 'L18', 'L36', 'S36', 'Lp')}; G['W36 in the window'] = 100*(1-mean(np.abs(v[c, 'W36 window']+CONST))/mean(np.abs(v[c, 'W36 window']))); say('   gain of the constant, %: '+'; '.join(f'{k} {t(g, 1)}' for k, g in G.items()))
        if c == 'K': out['sign'] = 'no verdict: a gate fails' if not good else 'not shown' if not (q(G['W36'])[1] > 0 and q(G['C36'])[2] < 0) else 'the cut turns the sign, through what the model sees' if q(G['W36 in the window'])[1] > 0 else 'the cut turns the sign, scored points included'; say(f'   -> {out["sign"]}')
    f = {(r['setting'], r['id']): r['fov'] for r in rows if r['cam'] == 'U'}; w = {(r['setting'], r['id']): r['fov_true'] for r in rows if r['cam'] == 'U'}
    say('\nfield of view without the camera, degrees, middle photo: seen by the model | true: '+'; '.join(f'{k} {np.median([f[k, i] for i in ids]):.1f} | {np.median([w[k, i] for i in ids]):.1f}' for k in ('A0', 'W18', 'W36', 'T36', 'C18', 'C36', 'L18', 'L36', 'S36')))
    return out


def made_up(r, crop, tok, bad, level, worse=0, x=0):
    """level: size error around which the photos lie; crop, tok: planted effects; bad: error of the repeated old run; worse: of the repeated published run, true camera only; x: missing effect of the wrong focal length."""
    rows, old, pub = [], {}, {}
    for i in range(40):
        for c in 'UK':
            base = r.normal(level, .02); k = r.normal(1, .3)
            for s in ('A0', 'W18', 'W36', 'T18', 'T36', 'C18', 'C36', 'L18', 'L36', 'S36', 'Lp'):
                e = base+k*(crop*(s[0] in 'CLS')+tok*(s[1:] in ('36', 'p')))+r.normal(0, .004); row = dict(id=f'{i:02d}', scene=f'd{i % 28}', same_pixels=True, setting=s, cam=c, new=e, old=e, fov=80., fov_true=81.)
                if s in ('A0', 'W18', 'W36'): row['window'] = e+.01*(level > -.08)
                rows.append(row)
                if c == 'K' and s in ('W36', 'L36'): rows.append(row | dict(cam='X', new=e+.075-x))
                if s == 'A0': old[row['id'], c] = e+r.normal(0, .001)+bad
                if s == 'L36': pub[row['id'], c] = e+r.normal(0, .0003)+worse*(c == 'K')
    return rows, old, pub


def test():
    """Made-up records with a known answer, 40 times each: the gap sits in the cropping, in the tokens, half and half, nowhere, or a gate fails; the last one plants a constant that helps the whole photo and harms the cut one."""
    r = np.random.default_rng(1); ok = True; no = 'no verdict: a gate fails'
    for name, a, want, sign, least in (('cropping', (-.08, 0, 0, -.05), 'mostly the cut', None, 76), ('tokens', (0, -.08, 0, -.05), 'mostly not the cut', None, 76), ('half and half', (-.04, -.04, 0, -.05), 'not decided', None, 60), ('nothing', (0, 0, 0, -.05), 'no gap to explain', None, 68), ('gate G2', (-.08, 0, .05, -.05), no, no, 80), ('gate G3, true camera only', (-.08, 0, 0, -.05, .01), no, no, 80), ('control', (-.08, 0, 0, -.05, 0, .06), no, no, 80), ('sign', (.12, 0, 0, -.09), 'mostly the cut', 'the cut turns the sign, through what the model sees', 76)):
        o = [judge(*made_up(r, *a), say=lambda *a: None) for _ in range(40)]; n = sum(x[c] == want for x in o for c in 'UK'); m = 40 if sign is None else sum(x['sign'] == sign for x in o); good = n >= least and m >= 38; ok &= good; print(f'{"ok " if good else "BAD"} {name}: "{want}" in {n} of 80'+('' if sign is None else f'; "{sign}" in {m} of 40'))
    return 0 if ok else 1


def main(argc: int, *argv: str) -> int:
    if argv[1] == '--test': return test()
    rows = [json.loads(x) for x in open(argv[1])]; src = {f'kitti_{e["index"]:03d}': e['source'] for e in json.load(open(f'{ROOT}/../DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))['domains']['kitti']['entries']}
    old = {}
    for r in map(json.loads, open(f'{ROOT}/../research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl')):
        if r['sample_id'] in src: old |= {(src[r['sample_id']], c): r['full_'+c]['log_scale'] for c in 'UK'}
    os.chdir(ROOT); sys.path.insert(0, 'code/x12'); import e28_without_diode as D
    E, ds, *_ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); pub = {(f, c): float(E['moge2_vitl_normal'+x][i]) for i, (a, f) in enumerate(zip(ds, z['fn'].astype(str))) if a == 'KITTI' for c, x in (('U', ''), ('K', '_withK'))}
    judge(rows, old, pub); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
