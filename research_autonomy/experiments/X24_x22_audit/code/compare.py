"""X24 step C (Mac, no model): gates G1, G3, G4, the code-identity check and the marks of RULES.md, plus descriptions.
usage: python compare.py <sample.json> <records dir> <X22 records.jsonl.gz> <errors_44runs.npz> <prep summary.json> <X22 SHA256.txt>
Prints the sha256 of every input and the git HEAD. Reads X22's records only for the sampled photos: frame W of the main sample, frame L
of the gate photos (the noise floor on identical inputs, description)."""
import glob
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MOGE_LIKE = ('moge2', 'metricanything_pointmap', 'foundationgeo')
MODELS = MOGE_LIKE + ('unik3d', 'unidepth_v2')
CAMS = ('U', 'K')
SETS = ('HAMMER', 'KITTI', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD')
GROUPS = {'HAMMER': ('HAMMER',), 'KITTI': ('KITTI',), 'OTHER': ('NYUv2', 'ETH3D', 'iBims-1', 'DDAD')}
SAME_MED, SAME_MAX, DIFF_MED, DIFF_PHOTOS = .002, .02, .01, 2     # RULES.md, Marks
G1_ALL, G1_SET = .002, .005                                       # RULES.md, G1 (X22's C1 limits)
# models.py and depth_guard.py as X22 ran them: unchanged since 7ea9672 (2026-12-23 16:22), before X22's freeze 03b762c (2026-12-24 21:04)
SHARED = {'models.py': 'f6d974eabf832134efe29d24b31a19c2e798cce27b9c91916188262cf8a79e8d',
          'depth_guard.py': '11f2a0dbbe6a3287f87aab9564cdec2e99f4ce3a3eab835577754d41795d1ee4'}


def group(s):
    return next(g for g, v in GROUPS.items() if s in v)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_mine(folder):
    out, runs = {}, []
    for p in sorted(glob.glob(os.path.join(folder, 'x24_*.jsonl'))):
        for line in open(p):
            r = json.loads(line)
            if 'run' in r:
                runs.append(r); continue
            out[(r['set'], r['id'], r['frame'], r['model'], r['cam'])] = r
    return out, runs


def load_x22(path, photos, gates):
    want = {('W', p['set'], p['id']) for p in photos} | {('L', p['set'], p['id']) for p in gates}
    out = {}
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if (r.get('frame'), r['set'], r['id']) in want and r['model'] in MODELS and r['cam'] in CAMS:
                out[(r['set'], r['id'], r['frame'], r['model'], r['cam'])] = r
    return out


def identity(runs, summary):
    """B4: one code identity across all start records; run.py and x24_io.py as committed beside this file; models.py and depth_guard.py as
    X22 ran them; the cache index prep wrote. Returns (ok, problems)."""
    want = {'run.py': sha(os.path.join(HERE, 'run.py')), 'x24_io.py': sha(os.path.join(HERE, 'x24_io.py')), **SHARED}
    starts = [r for r in runs if r.get('run') == 'start']
    bad = []
    if sorted(r['model'] for r in starts) != sorted(MODELS):
        bad.append(f'start records per model: {sorted(r["model"] for r in starts)} (one each expected)')
    for r in starts:
        for k, v in want.items():
            if r['code'].get(k) != v:
                bad.append(f'{r["model"]}: {k} {str(r["code"].get(k))[:12]} is not {v[:12]}')
        if r.get('index_sha256') != summary.get('index_sha256'):
            bad.append(f'{r["model"]}: cache index differs from prep summary')
    return not bad, bad


def g1(mine, gates, npz):
    """My errors on the cut photos against the DIMED authors' published ones (run name: model, or model_withK).
    Returns (global ok: 40-photo limit and nothing missing, sets failing their own limit, details)."""
    z = np.load(npz, allow_pickle=True)
    E, runs, ds, fn = z['E'], [str(x) for x in z['runs']], np.asarray(z['ds']).astype(str), np.asarray(z['fn']).astype(str)
    row = {(a, b): i for i, (a, b) in enumerate(zip(ds, fn))}
    res, ok, set_bad = {}, True, set()
    for mo in MODELS:
        for c in CAMS:
            col = runs.index(mo if c == 'U' else mo + '_withK')
            d, per, miss = [], {}, 0
            for p in gates:
                r = mine.get((p['set'], p['id'], 'L', mo, c))
                if r is None or r['e'] is None:
                    miss += 1; continue
                x = float(r['e']) - float(E[row[(p['set'], p['id'])], col])
                d.append(x); per.setdefault(p['set'], []).append(x)
            med = float(np.median(np.abs(d))) if d else float('nan')
            set_med = {s: float(np.median(np.abs(v))) for s, v in per.items()}
            set_bad |= {s for s, v in set_med.items() if v > G1_SET}
            good = miss == 0 and med <= G1_ALL
            ok &= good
            res[(mo, c)] = dict(n=len(d), missing=miss, median_abs=med, set_median_abs=set_med, ok=good)
    return ok, set_bad, res


def judge(mine, x22, photos):
    """Cells (set, model, camera) on frame W; marks per group (HAMMER, KITTI, the other four); G4 per group. Pure function."""
    cells, missing = {}, {g: [] for g in GROUPS}
    for s in SETS:
        for mo in MODELS:
            for c in CAMS:
                cells[(s, mo, c)] = dict(d=[], who=[], n_truth_eq=True, n_eq=True, fed_eq=True, tokens_eq=True)
    for p in photos:
        for mo in MODELS:
            for c in CAMS:
                key = (p['set'], p['id'], 'W', mo, c)
                a, b = mine.get(key), x22.get(key)
                if a is None or b is None or a.get('e') is None or b.get('e') is None:
                    missing[group(p['set'])].append((key, 'mine' if (a is None or a.get('e') is None) else 'X22')); continue
                cell = cells[(p['set'], mo, c)]
                cell['d'].append(float(a['e']) - float(b['e'])); cell['who'].append(f'{p["set"]}/{p["id"]}')
                cell['n_truth_eq'] &= int(a['n_truth']) == int(b['n_truth'])
                cell['n_eq'] &= int(a['n']) == int(b['n'])
                cell['fed_eq'] &= list(a['fed']) == list(b['fed'])
                if mo in MOGE_LIKE:
                    cell['tokens_eq'] &= a.get('tokens') == b.get('tokens')
    for k, cell in cells.items():
        d = np.abs(np.array(cell['d'])) if cell['d'] else np.array([np.nan])
        cell['median_abs'], cell['max_abs'] = float(np.median(d)), float(np.max(d))
        cell['over'] = int(np.sum(d > SAME_MAX)) if cell['d'] else 0
        cell['worst'] = cell['who'][int(np.nanargmax(d))] if cell['d'] else None
        eq = cell['n_truth_eq'] and cell['fed_eq'] and cell['tokens_eq']
        if not cell['d']:
            cell['status'] = 'empty'
        elif cell['median_abs'] > DIFF_MED or cell['over'] >= DIFF_PHOTOS or not cell['n_truth_eq'] or not cell['fed_eq']:
            cell['status'] = 'differs'
        elif cell['median_abs'] <= SAME_MED and cell['max_abs'] <= SAME_MAX and eq:
            cell['status'] = 'same'
        else:
            cell['status'] = 'close'
    marks = {}
    for g, sets in GROUPS.items():
        ks = [(s, mo, c) for s in sets for mo in MODELS for c in CAMS if any(p['set'] == s for p in photos)]
        st = [cells[k]['status'] for k in ks]
        if missing[g]:
            marks[g] = 'NO MARK (G4: missing)'
        elif all(x == 'same' for x in st):
            marks[g] = 'REPRODUCED'
        elif any(x == 'differs' for x in st):
            marks[g] = 'NOT REPRODUCED'
        else:
            marks[g] = 'CLOSE, NOT EXACT: ' + ', '.join(f'{k[0]}/{k[1]}/{k[2]}' for k in ks if cells[k]['status'] != 'same')
    return cells, marks, missing


def g3(x22, photos):
    """The comparing program on copies of X22's own records (frame W). Every plant must give its expected marks."""
    W = {k: v for k, v in x22.items() if k[2] == 'W'}

    def run(edit):
        mine = {k: dict(v) for k, v in W.items()}
        edit(mine)
        return judge(mine, W, photos)

    def add(where, val):
        def f(m):
            for k in m:
                if where(k):
                    m[k]['e'] = float(m[k]['e']) + val
        return f
    hammer_place = sorted({p['place'] for p in photos if p['set'] == 'HAMMER'})[0]
    in_place = {(p['set'], p['id']) for p in photos if p['set'] == 'HAMMER' and p['place'] == hammer_place}

    def shuffle(m):                               # a wrong join: each KITTI photo gets the next KITTI photo's errors
        ids = [p['id'] for p in photos if p['set'] == 'KITTI']
        old = {k: dict(v) for k, v in m.items()}
        for a, b in zip(ids, ids[1:] + ids[:1]):
            for mo in MODELS:
                for c in CAMS:
                    m[('KITTI', a, 'W', mo, c)]['e'] = old[('KITTI', b, 'W', mo, c)]['e']

    def swap_uk(m):                               # a wrong join: U and K exchanged for the Uni models
        old = {k: dict(v) for k, v in m.items()}
        for k in m:
            if k[3] in ('unik3d', 'unidepth_v2'):
                m[k]['e'] = old[(k[0], k[1], k[2], k[3], 'K' if k[4] == 'U' else 'U')]['e']
    cases = {
        'no plant': (lambda m: None, {'HAMMER': 'REPRODUCED', 'KITTI': 'REPRODUCED', 'OTHER': 'REPRODUCED'}),
        '+.05 HAMMER moge2 K': (add(lambda k: k[0] == 'HAMMER' and k[3] == 'moge2' and k[4] == 'K', .05),
                                {'HAMMER': 'NOT REPRODUCED', 'KITTI': 'REPRODUCED', 'OTHER': 'REPRODUCED'}),
        '+.005 KITTI unik3d U': (add(lambda k: k[0] == 'KITTI' and k[3] == 'unik3d' and k[4] == 'U', .005),
                                 {'HAMMER': 'REPRODUCED', 'KITTI': 'CLOSE', 'OTHER': 'REPRODUCED'}),
        '+.05 DDAD unidepth_v2 K': (add(lambda k: k[0] == 'DDAD' and k[3] == 'unidepth_v2' and k[4] == 'K', .05),
                                    {'HAMMER': 'REPRODUCED', 'KITTI': 'REPRODUCED', 'OTHER': 'NOT REPRODUCED'}),
        '+.005 DDAD unidepth_v2 K (cells per set, not pooled)': (add(lambda k: k[0] == 'DDAD' and k[3] == 'unidepth_v2' and k[4] == 'K', .005),
                                                                 {'HAMMER': 'REPRODUCED', 'KITTI': 'REPRODUCED', 'OTHER': 'CLOSE'}),
        f'+.05 one HAMMER place ({hammer_place}), every model': (add(lambda k: (k[0], k[1]) in in_place, .05),
                                                                 {'HAMMER': 'NOT REPRODUCED', 'KITTI': 'REPRODUCED', 'OTHER': 'REPRODUCED'}),
        'KITTI photos joined to the wrong photo': (shuffle, {'HAMMER': 'REPRODUCED', 'KITTI': 'not REPRODUCED', 'OTHER': 'REPRODUCED'}),
        'U and K swapped for the Uni models': (swap_uk, {'HAMMER': 'not REPRODUCED', 'KITTI': 'not REPRODUCED', 'OTHER': None}),
    }
    out, ok = {}, True
    for name, (edit, want) in cases.items():
        _, marks, _ = run(edit)
        good = all(w is None or (marks[g] != 'REPRODUCED' if w == 'not REPRODUCED' else marks[g].startswith(w)) for g, w in want.items())
        out[name] = good
        ok &= good
    return ok, out


def main(argc: int, *argv: str) -> int:
    if argc != 7:
        print(__doc__); return 2
    sample, recs, x22p, npz, summ = argv[1:6]
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        head = 'unknown'
    print(f'X24 compare  git HEAD {head}')
    for p in [sample, x22p, npz, summ, __file__] + sorted(glob.glob(os.path.join(recs, 'x24_*.jsonl'))):
        print(f'  sha256 {sha(p)}  {p}')
    inputs_ok = True
    if True:
        listed = dict(reversed(l.split()) for l in open(argv[6]) if l.strip())
        inputs_ok &= listed.get('records.jsonl.gz') == sha(x22p)
        print(f'  X22 records against {argv[6]}: {"match" if inputs_ok else "DO NOT MATCH"}')
    J = json.load(open(sample))
    photos, gates = J['photos'], J['gate']
    S = json.load(open(summ))
    counts_ok = S.get('photos') == 156 and S.get('gate') == 40
    inputs_ok &= counts_ok
    print(f'  prep summary: photos {S.get("photos")} gate {S.get("gate")} {"ok" if counts_ok else "WRONG"}')
    mine, runs = load_mine(recs)
    x22 = load_x22(x22p, photos, gates)
    for r in runs:
        print('  run', json.dumps({k: r[k] for k in r if k != 'code'}))
    id_ok, id_bad = identity(runs, S)
    ok1, g1_sets, r1 = g1(mine, gates, npz)
    ok3, r3 = g3(x22, photos)
    cells, marks, missing = judge(mine, x22, photos)
    g0_groups = {group(x.split('/', 1)[0]) for x in S['G0_failed']}
    print(f'\nG0 reading: {"PASS" if S["G0"] else "FAIL " + str(S["G0_failed"])}')
    print(f'G1 cut photos against DIMED: 40-photo limit {"PASS" if ok1 else "FAIL"}; sets over their own limit: {sorted(g1_sets) or "none"}')
    for (mo, c), v in r1.items():
        print(f'   {mo:24s} {c}  n {v["n"]:2d} missing {v["missing"]}  middle |d| {v["median_abs"]:.5f}  sets '
              + ' '.join(f'{s} {x:.4f}' for s, x in v['set_median_abs'].items()) + ('' if v['ok'] else '  FAIL'))
    print(f'G2 weights: {"PASS" if S["G2"] else "FAIL"}')
    print(f'G3 comparing program: {"PASS" if ok3 else "FAIL"} {r3}')
    for g in GROUPS:
        print(f'G4 {g}: {"PASS" if not missing[g] else "FAIL, " + str(len(missing[g])) + " missing, first " + str(missing[g][:3])}')
    print(f'Code identity: {"PASS" if id_ok else "FAIL " + str(id_bad)}')
    print(f'Inputs: {"PASS" if inputs_ok else "FAIL"}')
    global_ok = ok1 and S['G2'] and ok3 and id_ok and inputs_ok
    print('\nCells, frame W: d = e_mine - e_X22')
    for s in SETS:
        for mo in MODELS:
            for c in CAMS:
                x = cells[(s, mo, c)]; d = np.array(x['d'])
                if not len(d):
                    continue
                print(f'  {s:7s} {mo:24s} {c}  n {len(d):2d}  middle |d| {x["median_abs"]:.5f}  mean d {d.mean():+.5f}  largest |d| {x["max_abs"]:.5f} '
                      f'({x["worst"]})  photos |d|>.02 {x["over"]}  share |d|>.002 {np.mean(np.abs(d) > .002):.2f}  n_truth {"=" if x["n_truth_eq"] else "DIFFERS"}  '
                      f'n {"=" if x["n_eq"] else "differs"}  fed {"=" if x["fed_eq"] else "DIFFERS"}  tokens {"=" if x["tokens_eq"] else "DIFFERS"}  -> {x["status"]}')
    print('\nMarks')
    for g in GROUPS:
        why = []
        if not global_ok:
            why.append('a global gate failed (G1 40-photo limit, G2, G3, code identity or inputs)')
        if g in g0_groups:
            why.append('G0 failed on a photo of this group')
        if any(group(s) == g for s in g1_sets):
            why.append('G1 failed its per-set limit in this group')
        print(f'  {g}: {marks[g] if not why else "no mark (" + "; ".join(why) + "); the cells above are description"}')
    print('\nDescription')
    print('  Noise floor on identical inputs (both runs feed MoGe\'s cut photo L): X24-L against X22-L, per model and camera')
    for mo in MODELS:
        for c in CAMS:
            d = [float(mine[k]['e']) - float(x22[k]['e']) for k in ((p['set'], p['id'], 'L', mo, c) for p in gates)
                 if k in mine and k in x22 and mine[k].get('e') is not None and x22[k].get('e') is not None]
            if d:
                print(f'   {mo:24s} {c}  n {len(d):2d}  middle |d| {np.median(np.abs(d)):.5f}  largest |d| {np.max(np.abs(d)):.5f}  photos |d|>.02 {int(np.sum(np.abs(d) > .02))}')
    for g in ('HAMMER', 'KITTI'):
        print(f'  per place, {g}: middle |d| over every model and camera')
        places = sorted({p['place'] for p in photos if p['set'] == g})
        for pl in places:
            d = [abs(float(mine[k]['e']) - float(x22[k]['e'])) for p in photos if p['set'] == g and p['place'] == pl
                 for k in ((p['set'], p['id'], 'W', mo, c) for mo in MODELS for c in CAMS) if k in mine and k in x22
                 and mine[k].get('e') is not None and x22[k].get('e') is not None]
            if d:
                print(f'   {pl:28s} n {len(d):3d}  middle |d| {np.median(d):.5f}  largest {np.max(d):.5f}')
    for g in GROUPS:
        for mo in MODELS:
            a = [(mine[(p['set'], p['id'], 'W', mo, 'K')]['e'] - mine[(p['set'], p['id'], 'W', mo, 'U')]['e'],
                  x22[(p['set'], p['id'], 'W', mo, 'K')]['e'] - x22[(p['set'], p['id'], 'W', mo, 'U')]['e'])
                 for p in photos if group(p['set']) == g and all(
                     (mine.get((p['set'], p['id'], 'W', mo, c)) or {}).get('e') is not None and
                     (x22.get((p['set'], p['id'], 'W', mo, c)) or {}).get('e') is not None for c in CAMS)]
            if a:
                a = np.array(a)
                print(f'  camera effect e_K - e_U, {g:6s} {mo:24s} mine {a[:, 0].mean():+.4f}  X22 {a[:, 1].mean():+.4f}  n {len(a)}')
    pl_bad = [k for k in x22 if k[2] == 'W' and str(x22[k].get('place')) != next(str(p['place']) for p in photos if (p['set'], p['id']) == (k[0], k[1]))
              and k[0] in ('HAMMER', 'KITTI', 'ETH3D', 'iBims-1')]
    print(f'  X22 place against the sample (HAMMER, KITTI, ETH3D, iBims-1): {"equal" if not pl_bad else str(len(pl_bad)) + " differ, first " + str(pl_bad[:2])}')
    fd = [abs(mine[k]['fov_true'] - x22[k]['fov_true']) for k in x22 if k in mine and x22[k].get('fov_true') is not None and mine[k].get('fov_true') is not None]
    if fd:
        print(f'  fov_true: largest |mine - X22| {max(fd):.4f} degrees over {len(fd)} maps')
    sec = [r['sec'] for r in mine.values()]
    if sec:
        print(f'  time per map: middle {np.median(sec):.3f} s, total {np.sum(sec)/3600:.3f} h of maps')
    lost = [k for k, r in mine.items() if r.get('lost')]
    print(f'  lost maps (mine): {len(lost)} {lost[:5]}')
    print('  The far cut per photo is in prep.out.txt.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
