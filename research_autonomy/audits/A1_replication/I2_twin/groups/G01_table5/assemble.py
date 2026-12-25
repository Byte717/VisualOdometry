"""Builds recomputed.json for group G01_table5 from raw_results.json (written by compute.py)."""
import json
import os

HERE = os.environ['A1_WORK']


def main(argc: int, *argv: str) -> int:
    R = json.load(open(os.path.join(HERE, 'raw_results.json')))
    C = R['comparisons']
    RF = R['refit']
    runs = R['runs']
    items = []

    BASE = 'Protocol P (top-level notes).'
    OWN = ' Own constants O (notes): leave-one-set-out weighted median, held fixed in the draws.'
    AMB_OWN = ('Own-constant fitting is not stated (criterion; refit inside draws or not). Primary: minus the weighted median '
               'of e on the other sets (minimises the paper\'s weighted mean |e+k|), held fixed. Alternatives: refit in every draw; minus weighted mean of e.')
    RUNMAP = 'Run-name mapping R (notes).'

    def iv(name, sign=1, interval=True):
        v = C[name]
        d = {'point': sign * v['point'], 'n_seeds': v['n_seeds'], 'B': v['B'], 'exact_interval': False}
        if interval:
            if sign == 1:
                d.update(lo=v['lo'], hi=v['hi'], lo_sd=v['lo_sd'], hi_sd=v['hi_sd'])
            else:
                d.update(lo=-v['hi'], hi=-v['lo'], lo_sd=v['hi_sd'], hi_sd=v['lo_sd'])
        else:
            d.update(lo=None, hi=None, lo_sd=None, hi_sd=None)
        return d

    def add(rid, d, method, ambiguity='', note='', alternatives=None):
        it = {'id': rid, 'status': 'computed', 'method': method, 'ambiguity': ambiguity, 'cannot_reason': '',
              'note': note}
        it.update(d)
        if alternatives:
            it['alternatives'] = alternatives
        items.append(it)

    def own_alts(run, tag):
        m = C['%s|c3_mean|%s' % (run, tag)]
        rf = RF['%s|%s' % (run, tag)]
        med = C['%s|c3_median|%s' % (run, tag)]
        return [{'label': 'median constants refitted in every draw; sd lo %.2f hi %.2f'
                 % (rf['lo_sd'], rf['hi_sd']), 'point': med['point'], 'lo': rf['lo'], 'hi': rf['hi']},
                {'label': 'constant = minus weighted mean of e, fixed; sd lo %.2f hi %.2f'
                 % (m['lo_sd'], m['hi_sd']), 'point': m['point'], 'lo': m['lo'], 'hi': m['hi']}]

    # ---------------- constant row
    m_c1 = 'MoGe-2 (moge2) with e+.0407 on every photo over plain moge2, unknown camera, seven sets. ' + BASE
    m_c4 = 'moge2_withK with e+.0407 over plain moge2_withK (true camera), seven sets. ' + BASE
    m_c5 = 'moge2_withK with e+.0407 over plain moge2_withK, six sets without DIODE, sets equal over six. ' + BASE
    add('L277.1', iv('const|c1|7'), m_c1)
    add('L277.2', iv('const|c4|7'), m_c4)
    add('L277.3', iv('const|c4|6'), m_c5)
    add('L16.4', iv('const|c1|7'), 'Same computation as L277.1. ' + m_c1)
    add('L16.6', iv('const|c4|7', sign=-1), 'Same computation as L277.2, returned as an increase in error (= -gain; interval [-hi, -lo]). ' + m_c4)
    add('L261.9', iv('const|c1|7', interval=False), 'Point of L277.1. ' + m_c1)
    add('L285.7', iv('const|c1|7', interval=False), 'Point of L277.1. ' + m_c1)
    add('L645.5', iv('const|c1|7', interval=False), 'Point of L277.1. ' + m_c1)
    add('L297.2', iv('const|c4|7', sign=-1, interval=False), 'Point of L277.2 as a positive harm (= -gain). ' + m_c4)
    add('L353.1', iv('const|c4|7', sign=-1, interval=False), 'Point of L277.2 as a positive harm (= -gain). ' + m_c4)

    # ---------------- model rows
    rows = [(278, 'depthpro2_h', 'largest Depth Pro 2'), (279, 'metricanything_pointmap', 'MetricAnything'),
            (280, 'unik3d', 'UniK3D-L'), (281, 'foundationgeo', 'FoundationGeo-1.1'),
            (282, 'depthpro2', 'Depth Pro 2 L'), (283, 'unidepth_v2', 'UniDepthV2-L')]
    for line, run, name in rows:
        add('L%d.1' % line, iv('%s|c1|7' % run),
            '%s (%s) over moge2, both unknown camera, seven sets. ' % (name, run) + BASE, ambiguity=RUNMAP)
        add('L%d.2' % line, iv('%s|c2|7' % run),
            '%s (%s, no constant) over moge2 with e+.0407, unknown camera, seven sets. ' % (name, run) + BASE, ambiguity=RUNMAP)
        add('L%d.3' % line, iv('%s|c3_median|7' % run),
            '%s (%s) + its own leave-one-set-out constant over moge2 + its own leave-one-set-out constant, unknown camera, seven sets (constants fitted on the other six). ' % (name, run) + BASE + OWN,
            ambiguity=AMB_OWN + ' ' + RUNMAP, alternatives=own_alts(run, '7'))
        add('L%d.4' % line, iv('%s|c4|7' % run),
            '%s_withK over moge2_withK (true camera for both), seven sets. ' % run + BASE, ambiguity=RUNMAP)
        add('L%d.5' % line, iv('%s|c4|6' % run),
            '%s_withK over moge2_withK, six sets without DIODE, sets equal over six. ' % run + BASE, ambiguity=RUNMAP)

    add('L292.6', iv('depthpro2_h|c4|7'), 'Same computation as L278.4: depthpro2_h_withK over moge2_withK, seven sets. ' + BASE, ambiguity=RUNMAP)
    add('L374.3', iv('depthpro2_h|c4|7'), 'Same computation as L278.4: depthpro2_h_withK over moge2_withK, seven sets. ' + BASE, ambiguity=RUNMAP)
    add('L291.8', iv('unik3d|c3_median|7'), 'Same computation as L280.3. ' + BASE + OWN, ambiguity=AMB_OWN, alternatives=own_alts('unik3d', '7'))

    # ---------------- without DIODE (line 287)
    six = [('L287.2', 'unik3d|c1|6', 'UniK3D-L over moge2, unknown camera'),
           ('L287.3', 'depthpro2|c1|6', 'Depth Pro 2 L over moge2, unknown camera'),
           ('L287.4', 'unidepth_v2|c1|6', 'UniDepthV2-L over moge2, unknown camera'),
           ('L287.5', 'unidepth_v2|c2|6', 'UniDepthV2-L over moge2 + .0407, unknown camera'),
           ('L287.6', 'foundationgeo|c1|6', 'FoundationGeo-1.1 over moge2, unknown camera'),
           ('L287.7', 'foundationgeo|c2|6', 'FoundationGeo-1.1 over moge2 + .0407, unknown camera')]
    for rid, key, txt in six:
        add(rid, iv(key), txt + '; six sets without DIODE, sets equal over six. ' + BASE, ambiguity=RUNMAP)
    six3 = [('L287.8', 'unik3d', 'UniK3D-L'), ('L287.9', 'unidepth_v2', 'UniDepthV2-L'),
            ('L287.10', 'depthpro2_h', 'largest Depth Pro 2'), ('L287.11', 'metricanything_pointmap', 'MetricAnything'),
            ('L287.12', 'foundationgeo', 'FoundationGeo-1.1'), ('L287.13', 'depthpro2', 'Depth Pro 2 L')]
    for rid, run, name in six3:
        add(rid, iv('%s|c3_median|6' % run),
            '%s + own constant over moge2 + own constant, unknown camera, six sets without DIODE; each constant fitted on the other five non-DIODE sets. ' % name + BASE + OWN,
            ambiguity=AMB_OWN + ' Read as the third column (own constants) from the preceding sentence. ' + RUNMAP,
            alternatives=own_alts(run, '6'))

    # ---------------- MoGe-2 size error
    Ev = R['E']['moge2_unknown_7']
    for rid in ('L285.5', 'L461.1', 'L647.7'):
        add(rid, {'point': Ev, 'lo': None, 'hi': None, 'exact_interval': False},
            'E of moge2 (unknown camera), seven sets: mean over sets of mean over places of mean over photos |e| (places as in BASE). ln units. ' + BASE,
            ambiguity='Read as the published run (Table 5 note says "this table the published one"); our own MoGe-2 run is not in the stored files read.',
            note='For reference, with photos equal within a set this gives %.4f; true camera %.4f; six sets without DIODE %.4f.'
                 % (R['E']['moge2_unknown_7_photos_equal_in_set'], R['E']['moge2_withK_7'], R['E']['moge2_unknown_6']))

    # ---------------- counts of runs
    comp = runs['compared']
    small = runs['small']
    large = runs['large_left']
    t5 = runs['table5']
    cnt_method = ('Counted from run names in errors_44runs.npz: runs other than moge2 that exist both without and with _withK (list S in notes); '
                  'unknown-only runs %s not counted.' % ', '.join(runs['unknown_only']))
    cnt_amb = 'The paper does not list the 18 runs; reading S (notes).'
    for rid in ('L285.2', 'L16.2', 'L38.2', 'L291.1', 'L292.1', 'L296.2', 'L351.6', 'L351.9', 'L374.1', 'L514.1', 'L520.6', 'L536.6', 'L651.2'):
        add(rid, {'point': len(comp), 'lo': None, 'hi': None}, cnt_method, ambiguity=cnt_amb)
    add('L285.w1', {'point': len(large), 'lo': None, 'hi': None},
        'Compared runs that are neither Table 5 rows nor smaller sizes (suffix _s, _b, _vits, _vitb): %s.' % ', '.join(large),
        ambiguity='"Another MoGe-2" read as moge2_vitl_normal; "Depth Pro" as depth_pro; MoGe-3 sizes as moge3, moge3_vitg. ' + cnt_amb)
    add('L285.w2', {'point': len([r for r in large if r.startswith('moge3')]), 'lo': None, 'hi': None},
        'MoGe-3 runs among the left-out large runs: %s.' % ', '.join(r for r in large if r.startswith('moge3')), ambiguity=cnt_amb)
    add('L285.w4', {'point': len(small), 'lo': None, 'hi': None},
        'Compared runs with a smaller-size suffix (_s, _b, _vits, _vitb): %s.' % ', '.join(small),
        ambiguity='Smaller sizes read from the size suffix in the run names. ' + cnt_amb)

    # ---------------- derived counts
    cols = {'c1': 'c1|7', 'c2': 'c2|7', 'c3': 'c3_median|7', 'c4': 'c4|7', 'c5': 'c4|6'}
    det = []
    n_above = 0
    for r in large:
        above = [c for c, k in cols.items() if C['%s|%s' % (r, k)]['lo'] > 0]
        det.append('%s: %s' % (r, ', '.join('%s %.1f [%.1f, %.1f]' % (c, C['%s|%s' % (r, k)]['point'], C['%s|%s' % (r, k)]['lo'], C['%s|%s' % (r, k)]['hi']) for c, k in cols.items())))
        n_above += bool(above)
    add('L285.w3', {'point': n_above, 'lo': None, 'hi': None},
        'Number of the 4 left-out large runs with a lower interval end > 0 in any of the five Table 5 columns (same computation as Table 5; column 3 with own median constants). ' + ' | '.join(det),
        ambiguity='Interval ends are the mean over 10 seeds; no end is near 0 from above.')
    w5 = [r for r in small if C['%s|c1|7' % r]['point'] < 0]
    w5i = [r for r in small if C['%s|c1|7' % r]['hi'] < 0]
    add('L285.w5', {'point': len(w5), 'lo': None, 'hi': None},
        'Number of the 8 smaller runs with a negative column-1 gain (point) over moge2, unknown camera, seven sets: '
        + '; '.join('%s %.1f [%.1f, %.1f]' % (r, C['%s|c1|7' % r]['point'], C['%s|c1|7' % r]['lo'], C['%s|c1|7' % r]['hi']) for r in small),
        ambiguity='"Worse" read as a point gain below 0 (primary). Alternative: interval wholly below 0.',
        alternatives=[{'label': 'interval wholly below 0 (upper end < 0)', 'point': len(w5i)}])
    # line 287 count
    t_rows = [('const', ['const|c1'])] + [(r, ['%s|c1' % r, '%s|c2' % r]) for r in t5]
    flips = []
    border = []
    for r, keys in t_rows:
        for k in keys:
            a, b = C[k + '|7'], C[k + '|6']
            ex7 = a['lo'] > 0 or a['hi'] < 0
            ex6 = b['lo'] > 0 or b['hi'] < 0
            if ex7 and not ex6:
                flips.append('%s [%.2f, %.2f] -> [%.2f, %.2f]' % (k, a['lo'], a['hi'], b['lo'], b['hi']))
            for end, sd in (('lo', 'lo_sd'), ('hi', 'hi_sd')):
                if abs(b[end]) < 2 * b[sd]:
                    border.append('%s six-set %s %.2f (sd %.2f)' % (k, end, b[end], b[sd]))
    add('L287.w1', {'point': len(flips), 'lo': None, 'hi': None},
        'Intervals of Table 5 columns 1 and 2 (constant row col 1; six model rows cols 1, 2) that exclude 0 on seven sets and include 0 on six sets without DIODE (mean-over-seed ends): ' + '; '.join(flips),
        ambiguity='Ends within 2 sd of 0 (the count can flip with the draws): ' + ('; '.join(border) if border else 'none'))
    # line 291 ranges
    five = [r for r in comp if C['%s|c1|7' % r]['lo'] > 0]
    g1 = {r: C['%s|c1|7' % r]['point'] for r in five}
    g2 = {r: C['%s|c2|7' % r]['point'] for r in five}
    mfive = 'Runs of the 18 with column-1 interval above 0 (seven sets, mean-over-seed lower end): %s. ' % ', '.join('%s %.2f' % (r, g1[r]) for r in five)
    add('L291.4', {'point': min(g1.values()), 'lo': None, 'hi': None}, mfive + 'Minimum column-1 gain (%s), unrounded.' % min(g1, key=g1.get))
    add('L291.5', {'point': max(g1.values()), 'lo': None, 'hi': None}, mfive + 'Maximum column-1 gain (%s), unrounded.' % max(g1, key=g1.get))
    add('L291.6', {'point': min(g2.values()), 'lo': None, 'hi': None}, mfive + 'Minimum column-2 gain of the same runs (%s), unrounded.' % min(g2, key=g2.get))
    add('L291.7', {'point': max(g2.values()), 'lo': None, 'hi': None}, mfive + 'Maximum column-2 gain of the same runs (%s), unrounded.' % max(g2, key=g2.get))

    # order as in TASKS.json
    tasks = json.load(open(os.path.join(os.environ['A1_RA'], 'audits/A1_replication/recompute/TASKS.json')))['G01_table5']
    byid = {it['id']: it for it in items}
    assert set(byid) == set(tasks), (set(tasks) - set(byid), set(byid) - set(tasks))
    items = [byid[i] for i in tasks]
    for it in items:
        for k in ('point', 'lo', 'hi', 'lo_sd', 'hi_sd'):
            if isinstance(it.get(k), float):
                it[k] = round(it[k], 4)
        for a in it.get('alternatives', []):
            for k in ('point', 'lo', 'hi'):
                if isinstance(a.get(k), float):
                    a[k] = round(a[k], 4)
    out = {'group': 'G01_table5', 'task': 'G01_table5', 'items': items}
    with open(os.path.join(HERE, 'items.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(len(items), 'items')
    for it in items:
        print(it['id'], it.get('point'), it.get('lo'), it.get('hi'), it.get('lo_sd'), it.get('hi_sd'))
    print('five:', five)
    print('flips:', flips)
    print('border:', border)
    print('w5 point<0:', w5, 'interval<0:', w5i)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
