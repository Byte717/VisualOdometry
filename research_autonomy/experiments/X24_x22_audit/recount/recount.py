"""Blind recount of X24 from the raw records, written from RULES.md only.

Does not import or copy code/compare.py. Reads:
  ../records/x24_<model>.jsonl, results/x22/records.jsonl.gz,
  results/dimed_errors/errors_44runs.npz, ../sample.json, ../prep_summary.json.
Prints everything to stdout.
"""
import gzip
import hashlib
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X24 = os.path.dirname(HERE)
RA = os.path.abspath(os.path.join(X24, '..', '..'))
X22_GZ = os.path.join(RA, 'results', 'x22', 'records.jsonl.gz')
X22_SHA = os.path.join(RA, 'results', 'x22', 'SHA256.txt')
NPZ = os.path.join(RA, 'results', 'dimed_errors', 'errors_44runs.npz')

MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
MOGE_LIKE = {'moge2', 'metricanything_pointmap', 'foundationgeo'}
UNI = {'unik3d', 'unidepth_v2'}
CAMS = ['U', 'K']
SETS = ['HAMMER', 'KITTI', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD']
OTHER4 = ['NYUv2', 'ETH3D', 'iBims-1', 'DDAD']
GROUPS = {'HAMMER': ['HAMMER'], 'KITTI': ['KITTI'], 'other4': OTHER4}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def load_mine():
    maps = {}
    starts = defaultdict(list)
    ends = defaultdict(list)
    dup = 0
    total = 0
    for m in MODELS:
        p = os.path.join(X24, 'records', 'x24_%s.jsonl' % m)
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if 'frame' in r:
                    total += 1
                    k = (r['set'], r['id'], r['model'], r['frame'], r['cam'])
                    if k in maps:
                        dup += 1
                    maps[k] = r
                elif r.get('run') == 'start':
                    starts[r['model']].append(r)
                elif r.get('run') == 'end':
                    ends[r['model']].append(r)
    return maps, starts, ends, dup, total


def load_x22():
    maps = {}
    dup = 0
    with gzip.open(X22_GZ, 'rt') as f:
        for line in f:
            r = json.loads(line)
            k = (r['set'], r['id'], r['model'], r['frame'], r['cam'])
            if k in maps:
                dup += 1
            maps[k] = r
    return maps, dup


def ok(r):
    """A map counts if it exists, is not lost, has a finite e and cover >= .99 (when given)."""
    if r is None:
        return False
    if r.get('lost'):
        return False
    if not finite(r.get('e')):
        return False
    c = r.get('cover')
    if c is not None and c < 0.99:
        return False
    return True


def med(a):
    return float(np.median(np.asarray(a, dtype=np.float64))) if len(a) else float('nan')


def main(argc: int, *argv: str) -> int:
    sample = json.load(open(os.path.join(X24, 'sample.json')))
    prep = json.load(open(os.path.join(X24, 'prep_summary.json')))
    photos = sample['photos']
    gate = sample['gate']
    mine, starts, ends, dup_m, total_m = load_mine()
    x22, dup_x = load_x22()
    z = np.load(NPZ, allow_pickle=False)
    E, runs, ds, fn = z['E'], [str(r) for r in z['runs']], z['ds'], z['fn']
    run_ix = {r: i for i, r in enumerate(runs)}
    dimed_ix = {(str(d), str(f)): i for i, (d, f) in enumerate(zip(ds, fn))}

    print('== inputs')
    print('x22 sha256', sha(X22_GZ), 'sample.json lists', sample['sources']['records.jsonl.gz'])
    print('npz sha256', sha(NPZ), 'sample.json lists', sample['sources']['errors_44runs.npz'])
    sha_txt = open(X22_SHA).read()
    x22_files_ok = []
    for line in sha_txt.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            h, name = parts[0], parts[-1].lstrip('*')
            p = os.path.join(RA, 'results', 'x22', os.path.basename(name))
            if os.path.exists(p):
                x22_files_ok.append((os.path.basename(name), sha(p) == h))
            else:
                x22_files_ok.append((os.path.basename(name), 'absent'))
    print('x22 SHA256.txt check', x22_files_ok)
    for m in MODELS:
        print('records', m, sha(os.path.join(X24, 'records', 'x24_%s.jsonl' % m)))
    print('my map lines', total_m, 'duplicates', dup_m, '; x22 lines', len(x22), 'duplicates', dup_x)
    print('photos', len(photos), 'gate', len(gate), 'prep_summary photos', prep['photos'], 'gate', prep['gate'],
          'read', prep['read'], 'G0', prep['G0'], 'G2', prep['G2'])
    main_ids = {(p['set'], p['id']) for p in photos}
    gate_ids = {(p['set'], p['id']) for p in gate}
    print('distinct main', len(main_ids), 'distinct gate', len(gate_ids), 'overlap', len(main_ids & gate_ids),
          'union', len(main_ids | gate_ids))
    cnt = defaultdict(int)
    for p in photos:
        cnt[p['set']] += 1
    print('main per set', dict(cnt))
    cnt = defaultdict(int)
    for p in gate:
        cnt[p['set']] += 1
    print('gate per set', dict(cnt))
    places = defaultdict(set)
    for p in photos:
        places[p['set']].add(p['place'])
    print('places per set (main)', {s: len(v) for s, v in places.items()})

    print('\n== code identity')
    hashes = set()
    for m in MODELS:
        st = starts[m]
        print(m, 'start lines', len(st), 'end lines', len(ends[m]),
              'end', [(e.get('maps'), e.get('seconds'), e.get('cut_by_deadline')) for e in ends[m]],
              'index ok', [s.get('index_sha256') == prep['index_sha256'] for s in st],
              'gpu', [s.get('gpu') for s in st], 'tokens', [s.get('tokens') for s in st])
        for s in st:
            hashes.add(json.dumps(s.get('code'), sort_keys=True))
    print('distinct code-hash sets across models', len(hashes))
    for h in hashes:
        print('  ', h)
    # the code files as committed now
    for name in ['run.py', 'x24_io.py']:
        p = os.path.join(X24, 'code', name)
        print('  local', name, sha(p))

    # ---------------- per-map table
    lost_m = [k for k, r in mine.items() if not ok(r)]
    print('\nmy maps lost/no-e:', len(lost_m))
    per_model_count = defaultdict(int)
    for k in mine:
        per_model_count[(k[2], k[3])] += 1
    print('my maps per model/frame', dict(per_model_count))

    # ---------------- G1
    print('\n== G1: X24-L vs DIMED, 40 gate photos')
    g1_global = True
    g1_set_fail = set()
    g1_rows = []
    worst_set = (0, None)
    for m in MODELS:
        for c in CAMS:
            rn = m if c == 'U' else m + '_withK'
            j = run_ix[rn]
            ds_ = []
            by_set = defaultdict(list)
            miss = 0
            for p in gate:
                r = mine.get((p['set'], p['id'], m, 'L', c))
                i = dimed_ix.get((p['set'], p['id']))
                if not ok(r) or i is None or not math.isfinite(E[i, j]):
                    miss += 1
                    continue
                d = r['e'] - float(E[i, j])
                ds_.append(abs(d))
                by_set[p['set']].append(abs(d))
            mm = med(ds_)
            if miss or mm > 0.002:
                g1_global = False
            sets_med = {s: med(v) for s, v in by_set.items()}
            for s, v in sets_med.items():
                if v > 0.005:
                    g1_set_fail.add(s)
                if v > worst_set[0]:
                    worst_set = (v, (s, m, c))
            g1_rows.append((m, c, mm, max(ds_), miss))
            print('%-24s %s n %2d miss %d middle|d| %.5f max|d| %.5f  per set: %s' % (
                m, c, len(ds_), miss, mm, max(ds_),
                ' '.join('%s %.5f' % (s, v) for s, v in sets_med.items())))
    print('G1 global', 'PASS' if g1_global else 'FAIL', '; middle range %.5f .. %.5f' % (
        min(r[2] for r in g1_rows), max(r[2] for r in g1_rows)),
        '; sets over .005:', sorted(g1_set_fail), '; largest set middle %.5f %s' % worst_set)

    # ---------------- G4
    print('\n== G4: nothing missing (W main sample, both runs); also L gate')
    g4_group = {}
    for g, sets in GROUPS.items():
        miss_m = miss_x = 0
        for p in photos:
            if p['set'] not in sets:
                continue
            for m in MODELS:
                for c in CAMS:
                    k = (p['set'], p['id'], m, 'W', c)
                    if not ok(mine.get(k)):
                        miss_m += 1
                    if not ok(x22.get(k)):
                        miss_x += 1
        g4_group[g] = (miss_m == 0 and miss_x == 0)
        print(g, 'missing mine', miss_m, 'missing x22', miss_x, 'PASS' if g4_group[g] else 'FAIL')
    miss_l_m = sum(1 for p in gate for m in MODELS for c in CAMS if not ok(mine.get((p['set'], p['id'], m, 'L', c))))
    miss_l_x = sum(1 for p in gate for m in MODELS for c in CAMS if not ok(x22.get((p['set'], p['id'], m, 'L', c))))
    print('gate L missing mine', miss_l_m, 'x22', miss_l_x)

    # ---------------- W cells
    print('\n== W cells: d = e_mine - e_X22')
    cells = {}
    print('set      model                    cam n    mid|d|   mean d    max|d|   (photo)                                   >.02 >.002share ntr n fed tok status')
    for s in SETS:
        for m in MODELS:
            for c in CAMS:
                rows = []
                ntr_eq = n_eq = fed_eq = tok_eq = True
                for p in photos:
                    if p['set'] != s:
                        continue
                    k = (s, p['id'], m, 'W', c)
                    a, b = mine.get(k), x22.get(k)
                    if not (ok(a) and ok(b)):
                        continue
                    d = a['e'] - b['e']
                    rows.append((d, p['id']))
                    if a['n_truth'] != b['n_truth']:
                        ntr_eq = False
                    if a['n'] != b['n']:
                        n_eq = False
                    if list(a['fed']) != list(b['fed']):
                        fed_eq = False
                    if m in MOGE_LIKE and a.get('tokens') != b.get('tokens'):
                        tok_eq = False
                ad = np.array([abs(d) for d, _ in rows])
                mid = med(ad)
                mx_i = int(np.argmax(ad))
                over = int((ad > 0.02).sum())
                share = float((ad > 0.002).mean())
                same = (mid <= 0.002 and ad.max() <= 0.02 and ntr_eq and fed_eq and tok_eq)
                differs = (mid > 0.01 or over >= 2 or (not ntr_eq) or (not fed_eq))
                status = 'same' if same else ('differs' if differs else 'close')
                cells[(s, m, c)] = dict(n=len(rows), mid=mid, mean=float(np.mean([d for d, _ in rows])),
                                        max=float(ad.max()), argmax=rows[mx_i][1], over=over, share=share,
                                        ntr=ntr_eq, neq=n_eq, fed=fed_eq, tok=tok_eq, status=status,
                                        d=[d for d, _ in rows], ids=[i for _, i in rows],
                                        lo=float(np.sort(ad)[(len(ad) - 1) // 2]), hi=float(np.sort(ad)[len(ad) // 2]))
                print('%-8s %-24s %s %3d  %.5f  %+.5f  %.5f  %-42s %3d  %.3f  %s %s %s %s  %s' % (
                    s, m, c, len(rows), mid, cells[(s, m, c)]['mean'], ad.max(), rows[mx_i][1], over, share,
                    int(ntr_eq), int(n_eq), int(fed_eq), int(tok_eq), status))

    print('\n== group marks')
    for g, sets in GROUPS.items():
        cs = [(k, v) for k, v in cells.items() if k[0] in sets]
        st = [v['status'] for _, v in cs]
        if any(x == 'differs' for x in st):
            mark = 'NOT REPRODUCED'
        elif all(x == 'same' for x in st):
            mark = 'REPRODUCED'
        else:
            mark = 'CLOSE, NOT EXACT'
        gates = g1_global and g4_group[g] and not (set(sets) & g1_set_fail) and prep['G0'] and prep['G2']
        print('%-7s cells %d same %d close %d differs %d -> %s  (gates for mark: %s)  not-same: %s' % (
            g, len(cs), st.count('same'), st.count('close'), st.count('differs'), mark, gates,
            [(k[1], k[2], v['status'], round(v['mid'], 5), round(v['max'], 5)) for k, v in cs if v['status'] != 'same']))

    same_cells = [v for v in cells.values() if v['status'] == 'same']
    print('\nsame cells', len(same_cells), 'max middle|d| over same cells %.5f' % max(v['mid'] for v in same_cells))
    print('max of max|d| over same cells %.5f' % max(v['max'] for v in same_cells),
          [(k, v['argmax']) for k, v in cells.items() if v['status'] == 'same' and v['max'] == max(w['max'] for w in same_cells)])
    alld = sorted(((abs(d), k, i) for k, v in cells.items() for d, i in zip(v['d'], v['ids'])), reverse=True)
    print('largest |d| over all W maps:')
    for a, k, i in alld[:6]:
        print('   %.5f %s %s' % (a, k, i))
    print('all 60 cells ntr equal', all(v['ntr'] for v in cells.values()), 'n equal', all(v['neq'] for v in cells.values()),
          'fed equal', all(v['fed'] for v in cells.values()), 'tokens equal (MoGe-like)',
          all(v['tok'] for v in cells.values()))
    # tokens for all models, and token values
    tokvals = defaultdict(set)
    for k, r in mine.items():
        tokvals[k[2]].add(r.get('tokens'))
    print('my token values per model', {m: sorted(map(str, v)) for m, v in tokvals.items()})
    k_moge = [(k, round(v['mid'], 5)) for k, v in cells.items() if k[1] in MOGE_LIKE and k[2] == 'K']
    print('MoGe-like K cells: max middle|d| %.5f' % max(v for _, v in k_moge))
    hk = [(k, v['status']) for k, v in cells.items() if k[0] in ('HAMMER', 'KITTI')]
    print('HAMMER+KITTI cells same: %d of %d' % (sum(1 for _, s in hk if s == 'same'), len(hk)),
          '; all MoGe-like same', all(v['status'] == 'same' for k, v in cells.items() if k[0] in ('HAMMER', 'KITTI') and k[1] in MOGE_LIKE),
          '; all U same', all(v['status'] == 'same' for k, v in cells.items() if k[0] in ('HAMMER', 'KITTI') and k[2] == 'U'))
    v = cells[('KITTI', 'unik3d', 'K')]
    print('KITTI unik3d K: middle %.6f (lower middle %.6f upper middle %.6f) mean d %+.6f max %.6f over.02 %d' % (
        v['mid'], v['lo'], v['hi'], v['mean'], v['max'], v['over']))
    v = cells[('HAMMER', 'unik3d', 'K')]
    print('HAMMER unik3d K: middle %.6f mean d %+.6f max %.6f at %s over.02 %d' % (
        v['mid'], v['mean'], v['max'], v['argmax'], v['over']))

    out_place = {}
    # ---------------- per place (HAMMER, KITTI)
    print('\n== per place, all models and cameras')
    for s in ('HAMMER', 'KITTI'):
        byp = defaultdict(list)
        place_of = {p['id']: p['place'] for p in photos if p['set'] == s}
        for m in MODELS:
            for c in CAMS:
                v = cells[(s, m, c)]
                for d, i in zip(v['d'], v['ids']):
                    byp[place_of[i]].append(abs(d))
        worst = max(byp.items(), key=lambda kv: max(kv[1]))
        for pl in sorted(byp):
            print('   %-8s %-24s n %3d middle|d| %.5f largest %.5f' % (s, pl, len(byp[pl]), med(byp[pl]), max(byp[pl])))
            out_place[(s, pl)] = (len(byp[pl]), med(byp[pl]), max(byp[pl]))
        print(s, 'places', len(byp), 'max per-place middle %.5f' % max(med(a) for a in byp.values()),
              'worst place by max', worst[0], '%.5f' % max(worst[1]))

    # ---------------- place labels and fov_true
    print('\n== place labels, fov_true')
    pl_bad = 0
    fov_d = []
    for p in photos:
        for m in MODELS:
            for c in CAMS:
                k = (p['set'], p['id'], m, 'W', c)
                b = x22.get(k)
                a = mine.get(k)
                if b is not None and str(b['place']) != str(p['place']):
                    pl_bad += 1
                if a is not None and b is not None and finite(a.get('fov_true')) and finite(b.get('fov_true')):
                    fov_d.append(abs(a['fov_true'] - b['fov_true']))
    pl_sets = sorted({p['set'] for p in photos if str(x22[(p['set'], p['id'], 'moge2', 'W', 'U')]['place']) != str(p['place'])})
    print('X22 place != sample place on W maps:', pl_bad, 'in sets', pl_sets,
          '(X22 groups NYUv2 by id//8 and DDAD by scene//80; ok if those are the only sets):',
          all((p['set'] not in ('NYUv2', 'DDAD')) or
              str(x22[(p['set'], p['id'], 'moge2', 'W', 'U')]['place']) ==
              str(int(p['id']) // 8 if p['set'] == 'NYUv2' else int(p['id'].split('/')[1]) // 80)
              for p in photos), '; fov_true max |diff| %.3g over %d maps' % (max(fov_d), len(fov_d)))

    # ---------------- noise floor on L
    print('\n== noise floor: X24-L vs X22-L, 40 gate photos')
    nf = []
    for m in MODELS:
        for c in CAMS:
            ad = []
            miss = 0
            for p in gate:
                k = (p['set'], p['id'], m, 'L', c)
                a, b = mine.get(k), x22.get(k)
                if not (ok(a) and ok(b)):
                    miss += 1
                    continue
                ad.append(abs(a['e'] - b['e']))
            ad = np.array(ad)
            nf.append((m, c, med(ad), ad.max(), int((ad > 0.02).sum()), miss))
            print('%-24s %s n %d miss %d middle|d| %.5f max|d| %.5f over.02 %d' % (m, c, len(ad), miss, med(ad), ad.max(),
                                                                                    int((ad > 0.02).sum())))
    print('noise middle range %.5f .. %.5f, largest %.5f, over .02 total %d' % (
        min(r[2] for r in nf), max(r[2] for r in nf), max(r[3] for r in nf), sum(r[4] for r in nf)))

    # ---------------- camera effect
    print('\n== camera effect e_K - e_U (W), mean and median over photos, mine vs X22')
    worst = (0, None)
    for g, sets in GROUPS.items():
        for m in MODELS:
            dm, dx = [], []
            for p in photos:
                if p['set'] not in sets:
                    continue
                kk = (p['set'], p['id'], m, 'W', 'K')
                ku = (p['set'], p['id'], m, 'W', 'U')
                dm.append(mine[kk]['e'] - mine[ku]['e'])
                dx.append(x22[kk]['e'] - x22[ku]['e'])
            a, b = float(np.mean(dm)), float(np.mean(dx))
            am, bm = med(dm), med(dx)
            if abs(a - b) > worst[0]:
                worst = (abs(a - b), (g, m))
            print('%-7s %-24s mean mine %+.4f x22 %+.4f diff %+.5f | median mine %+.4f x22 %+.4f diff %+.5f' % (
                g, m, a, b, a - b, am, bm, am - bm))
    print('largest |mean diff| %.5f at %s' % worst)
    print('unrounded: G1 iBims-1 foundationgeo U set middle and other edge values follow')
    print('   worst G1 set middle %.6f' % worst_set[0])
    print('   noise largest %.6f' % max(r[3] for r in nf))
    print('   DDAD unidepth_v2 K mean d %.6f' % cells[('DDAD', 'unidepth_v2', 'K')]['mean'])
    print('   max |mean d| of Uni models with K on HAMMER, DDAD, iBims-1: %.6f' % max(
        abs(cells[(s, m, 'K')]['mean']) for s in ('HAMMER', 'DDAD', 'iBims-1') for m in UNI))
    print('   max middle over same cells %.6f' % max(v['mid'] for v in same_cells))
    print('   largest |d| other than the HAMMER photo: %.6f' % max(
        abs(d) for v in cells.values() for d, i in zip(v['d'], v['ids']) if i != 'scene5_traj1_naked_1/000240'))
    print('   other four models on scene5_traj1_naked_1/000240: max |d| %.6f' % max(
        abs(d) for k, v in cells.items() if k[1] != 'unik3d' for d, i in zip(v['d'], v['ids'])
        if i == 'scene5_traj1_naked_1/000240'))

    # ---------------- after-result numbers
    print('\n== after_result: mean d and middle |d| by set and camera')
    for m in ['unik3d', 'unidepth_v2', 'moge2']:
        for s in ['KITTI', 'HAMMER', 'DDAD', 'iBims-1']:
            for c in CAMS:
                v = cells[(s, m, c)]
                print('   %-12s %-7s %s: mean d %+.5f  middle |d| %.5f  n %d' % (m, s, c, v['mean'], v['mid'], v['n']))
    print('\n== KITTI mean |e| with K')
    for m in ['unik3d', 'unidepth_v2']:
        em, ex = [], []
        for p in photos:
            if p['set'] != 'KITTI':
                continue
            k = ('KITTI', p['id'], m, 'W', 'K')
            em.append(mine[k]['e'])
            ex.append(x22[k]['e'])
        a, b = float(np.mean(np.abs(em))), float(np.mean(np.abs(ex)))
        print('   %-12s mean|e| mine %.4f X22 %.4f diff %+.4f (%+.1f%% of X22) mean e mine %+.4f X22 %+.4f  (unrounded %.6f %.6f)' % (
            m, a, b, a - b, 100 * (a - b) / b, float(np.mean(em)), float(np.mean(ex)), a, b))
    print('\n== HAMMER photo scene5_traj1_naked_1/000240')
    for m in MODELS:
        out = []
        for c in CAMS:
            k = ('HAMMER', 'scene5_traj1_naked_1/000240', m, 'W', c)
            out.append('%s %+.5f' % (c, mine[k]['e'] - x22[k]['e']))
        print('   ', m, ' '.join(out))
    # simple numeric checks quoted in RESULT
    print('\n== misc')
    print('miss-prob 95%% bound: HAMMER 70 -> %.4f, KITTI 56 -> %.4f' % (1 - 0.05 ** (1 / 70), 1 - 0.05 ** (1 / 56)))
    print('2.9/7 = %.3f' % (2.9 / 7))
    print('frost 163 s = %.4f h ; slurm 566 s = %.4f h ; total %.4f h' % (163 / 3600, 566 / 3600, 729 / 3600))
    sec = defaultdict(list)
    for k, r in mine.items():
        if finite(r.get('sec')):
            sec[k[2]].append(r['sec'])
    print('time per map (mean s)', {m: round(float(np.mean(v)), 3) for m, v in sec.items()})
    alls = [x for v in sec.values() for x in v]
    print('time per map over all %d maps: middle %.3f s, total %.4f h' % (len(alls), med(alls), sum(alls) / 3600))
    fl = []
    for k, a in mine.items():
        b = x22.get(k)
        if b is not None and finite(a.get('fov_true')) and finite(b.get('fov_true')):
            fl.append(abs(a['fov_true'] - b['fov_true']))
    print('fov_true over all frames: %d maps, max |diff| %.3g deg' % (len(fl), max(fl)))
    dump = {
        'cells': {'|'.join(k): {kk: vv for kk, vv in v.items() if kk not in ('d', 'ids')} for k, v in cells.items()},
        'g1': {'%s|%s' % (r[0], r[1]): r[2] for r in g1_rows},
        'noise': {'%s|%s' % (r[0], r[1]): [r[2], float(r[3]), r[4]] for r in nf},
        'place': {'|'.join(k): v for k, v in out_place.items()},
    }
    json.dump(dump, open(os.path.join(HERE, 'recount_values.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
