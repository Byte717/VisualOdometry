"""Map stats.json (from recompute_g04.py) onto the 90 row ids of G04_table4 and write recomputed.json."""
import json
import os

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G04_table4'
TASKS = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/TASKS.json'

LINE2SET = {233: 'iBims-1', 234: 'DDAD', 235: 'HAMMER', 236: 'FIORD', 237: 'ZEDD', 238: 'NYUv2',
            239: 'DIODE', 240: 'ETH3D', 241: 'RELLIS-3D', 242: 'KITTI'}

PLACE_DEF = {
    'iBims-1': 'every photo its own place (stored label pl, 100 photos)',
    'DDAD': 'blocks of 80 frame numbers: floor(frame/80), frame number parsed from stored file name val/<frame>/<camera> (1,000 photos)',
    'HAMMER': 'scenes (stored label pl)',
    'FIORD': 'scenes (field scene of fiord.jsonl.gz, 92 views)',
    'ZEDD': 'scenes (field scene of zedd.jsonl.gz, one photo each)',
    'NYUv2': 'blocks of 8 photo numbers: floor(number/8), number = stored file name (654 photos)',
    'DIODE': 'scans (stored label pl)',
    'ETH3D': 'scenes (stored label pl; 373 photos, locked scenes not in the store)',
    'RELLIS-3D': 'blocks of time (field scene of rellis.jsonl.gz, 10 photos each, 200 photos)',
    'KITTI': 'drives (stored label pl)',
}
SOURCE = {
    'iBims-1': 'published runs of [1] (errors_44runs.npz)', 'DDAD': 'published runs of [1] (errors_44runs.npz)',
    'HAMMER': 'published runs of [1] (errors_44runs.npz)', 'NYUv2': 'published runs of [1] (errors_44runs.npz)',
    'DIODE': 'published runs of [1] (errors_44runs.npz)', 'ETH3D': 'published runs of [1] (errors_44runs.npz)',
    'KITTI': 'published runs of [1] (errors_44runs.npz)',
    'FIORD': 'own runs, R2 gate1 records fiord.jsonl.gz, arms /U',
    'ZEDD': 'own runs, R2 gate1 records zedd.jsonl.gz, arms /U',
    'RELLIS-3D': 'own runs, R2 gate1 records rellis.jsonl.gz (motion-compensated laser), arms /U',
}
LINES = ('MoGe line a = mean of MoGe-2 (moge2) and MetricAnything point-map (metricanything_pointmap) signed e; '
         'Uni line b = mean of UniDepthV2-L (unidepth_v2) and UniK3D-L (unik3d) signed e; unknown camera. '
         'Place error = mean over the photos of the place (photos equal within a place).')

AMB_EXACT = ('Exact interval: "all possible draws" read as all n^n ordered redraws of the n places, equally likely '
             '(enumerated as multisets weighted by multinomial counts); percentile at 2.5/97.5 on that list. With this '
             'weighting all five numpy percentile methods give the same ends here. Alternative reading: every distinct '
             'multiset counted once (given in alternatives).')
AMB_BOOT = ('Bootstrap: places redrawn with replacement within the set, B=1000 per seed, 20 seeds, numpy linear '
            'percentile 2.5/97.5; lo/hi = mean over seeds, lo_sd/hi_sd = SD over seeds.')
AMB_CPLACE_NAN = ('Redraws that contain only one distinct place leave c_place undefined (0/0); they are left out '
                  '(nanpercentile). Exact sets: HAMMER 7 of 7^7, ETH3D 10 of 10^10, FIORD 4 of 4^4 ordered draws.')
AMB_BETTER = ('Primary: value = 100*(1 - RMS((a+b)/2) / min(RMS(a), RMS(b))), RMS over places of the uncentred place '
              'errors; the average is the mean of the two lines\' signed place errors (the only option with stored '
              'per-photo e; the error of an averaged depth map cannot be computed from stored data); in every redraw '
              'the statistic is recomputed including the min, i.e. the better line is picked again per redraw. '
              'Alternative: better line fixed to the one better on the full set (given in alternatives where it '
              'differs).')
AMB_RELLIS = ('RELLIS-3D: primary rellis.jsonl.gz (laser points corrected for vehicle motion, as the paper says in S7); '
              'rellis_nocomp.jsonl.gz values given as alternative.')
AMB_S = ('Truth scatter s read from section 3.4 and line 249: a truth error t, unrelated to the models, added to both '
         'lines that share nothing gives c_place = s^2 / ((var a + var b)/2), so s = sqrt(mean((a-abar)(b-bbar))) '
         '= sqrt(c_place*(mean((a-abar)^2)+mean((b-bbar)^2))/2), population means over places. No interval printed.')


def r(x, d=6):
    return None if x is None else round(float(x), d)


def main(argc: int, *argv: str) -> int:
    S = json.load(open(os.path.join(OUT, 'stats.json')))
    ids = json.load(open(TASKS))['G04_table4']
    items = []

    def base(set_name):
        return f'{set_name}: {S[set_name]["n_places"]} places = {PLACE_DEF[set_name]}; {SOURCE[set_name]}. {LINES}'

    def interval_fields(set_name, stat, digits):
        p = S[set_name]
        iv = p['intervals'][stat]
        f = {}
        alts = []
        if p['interval_kind'] == 'exact':
            f.update(lo=r(iv['lo'], digits), hi=r(iv['hi'], digits), exact_interval=True,
                     lo_alts={k: r(v, digits) for k, v in iv['lo_alts'].items()},
                     hi_alts={k: r(v, digits) for k, v in iv['hi_alts'].items()},
                     B=None, n_seeds=None, lo_sd=None, hi_sd=None)
            u = iv['unweighted_multisets']
            alts.append(dict(label='exact interval, each distinct multiset of places counted once (unweighted), linear',
                             lo=r(u['lo'], digits), hi=r(u['hi'], digits), point=None))
        else:
            f.update(lo=r(iv['lo'], digits), hi=r(iv['hi'], digits), lo_sd=r(iv['lo_sd'], digits),
                     hi_sd=r(iv['hi_sd'], digits), n_seeds=iv['n_seeds'], B=iv['B'], exact_interval=False)
        if stat == 'better':
            fx = p['intervals']['better_fixed']
            if abs(fx['lo'] - iv['lo']) > 1e-9 or abs(fx['hi'] - iv['hi']) > 1e-9:
                alts.append(dict(label=f'better line fixed to the full-set better line ({p["better_line"]}) in every redraw',
                                 lo=r(fx['lo'], digits), hi=r(fx['hi'], digits), point=r(p['better'], digits)))
        return f, alts

    def nocomp_alt(stat, digits, with_iv):
        q = S['RELLIS-3D_nocomp']
        point = {'mean_a': q['mean_a'], 'mean_b': q['mean_b'], 'c': q['c'], 'c_place': q['c_place'],
                 's': q['s'], 'better': q['better']}[stat]
        a = dict(label='RELLIS-3D without motion compensation (rellis_nocomp.jsonl.gz)', point=r(point, digits))
        if with_iv:
            iv = q['intervals'][stat]
            a.update(lo=r(iv['lo'], digits), hi=r(iv['hi'], digits))
        else:
            a.update(lo=None, hi=None)
        return a

    def table_cell(rid, set_name, col, dup_note=''):
        p = S[set_name]
        it = dict(id=rid, status='computed', cannot_reason='', note=dup_note)
        amb = []
        alts = []
        if col == 1:
            it.update(point=p['n_places'],
                      method=f'Count of distinct places in the stored per-photo data. {base(set_name)}')
            amb.append('Place definition of section 3.1/S5 for Table 4 (blocks for NYUv2/DDAD, not photos).'
                       if set_name in ('NYUv2', 'DDAD') else '')
        elif col in (2, 3):
            key = 'mean_a' if col == 2 else 'mean_b'
            it.update(point=r(p[key]), method=f'Mean over places of the {"MoGe" if col == 2 else "Uni"}-line place error '
                      f'({"a" if col == 2 else "b"}), signed, ln units. {base(set_name)}')
            if set_name == 'RELLIS-3D':
                amb.append(AMB_RELLIS)
                alts.append(nocomp_alt(key, 6, False))
        elif col in (4, 5):
            stat = 'c' if col == 4 else 'c_place'
            f, a2 = interval_fields(set_name, stat, 6)
            it.update(point=r(p[stat]), **f)
            alts += a2
            it['method'] = (('c = 2 mean(ab)/(mean(a^2)+mean(b^2))' if col == 4 else
                             'c_place = c computed on a-abar, b-bbar (each line\'s set average over places subtracted; '
                             'in every redraw the averages of the drawn places)') +
                            f', means over places. {base(set_name)} 95% interval by redrawing places with replacement; '
                            f'{"exact enumeration" if p["interval_kind"] == "exact" else "bootstrap"}.')
            amb.append(AMB_EXACT if p['interval_kind'] == 'exact' else AMB_BOOT)
            if col == 5 and p['interval_kind'] == 'exact':
                amb.append(AMB_CPLACE_NAN)
            if set_name == 'RELLIS-3D':
                amb.append(AMB_RELLIS)
                alts.append(nocomp_alt(stat, 6, True))
        elif col == 6:
            it.update(point=r(p['s']), method=f'Truth scatter s = sqrt(mean((a-abar)(b-bbar))) over places, ln units; '
                      f'dagger if s > min over lines of sqrt(mean((x-xbar)^2)). Here steadier-line scatter = '
                      f'{p["steady_scatter"]:.4f}, dagger={p["dagger"]}. {base(set_name)}')
            amb.append(AMB_S)
            if set_name == 'RELLIS-3D':
                amb.append(AMB_RELLIS)
                alts.append(nocomp_alt('s', 6, False))
        elif col == 7:
            f, a2 = interval_fields(set_name, 'better', 3)
            it.update(point=r(p['better'], 3), **f)
            alts += a2
            it['method'] = (f'Against the better line, %: 100*(1 - RMS((a+b)/2)/min(RMS(a),RMS(b))), RMS over places '
                            f'(uncentred). Better line on the full set: {p["better_line"]} (RMS MoGe {p["rms_a"]:.4f}, '
                            f'Uni {p["rms_b"]:.4f}, average {p["rms_avg"]:.4f}). {base(set_name)} 95% interval by '
                            f'redrawing places; {"exact enumeration" if p["interval_kind"] == "exact" else "bootstrap"}.')
            amb.append(AMB_BETTER)
            amb.append(AMB_EXACT if p['interval_kind'] == 'exact' else AMB_BOOT)
            if set_name == 'RELLIS-3D':
                amb.append(AMB_RELLIS)
                alts.append(nocomp_alt('better', 3, True))
        it['ambiguity'] = ' '.join(x for x in amb if x)
        if alts:
            it['alternatives'] = alts
        return it

    def dup(rid, src, extra_note, keep_interval):
        src_it = by_id_cache[src]
        it = json.loads(json.dumps(src_it))
        it['id'] = rid
        it['note'] = (f'Repeats {src}; same computation. ' + extra_note).strip()
        if not keep_interval:
            for k in ['lo', 'hi', 'lo_sd', 'hi_sd', 'n_seeds', 'B', 'exact_interval', 'lo_alts', 'hi_alts']:
                it.pop(k, None)
            if 'alternatives' in it:
                it['alternatives'] = [dict(label=a['label'], point=a['point'], lo=None, hi=None)
                                      for a in it['alternatives'] if a.get('point') is not None]
                if not it['alternatives']:
                    it.pop('alternatives')
        return it

    by_id_cache = {}
    # table cells first
    for line, set_name in LINE2SET.items():
        for col in range(1, 8):
            rid = f'L{line}.{col}'
            by_id_cache[rid] = table_cell(rid, set_name, col)

    # sets whose c_place interval includes 0 (primary)
    no_clear = [s for s in LINE2SET.values()
                if S[s]['intervals']['c_place']['lo'] <= 0 <= S[s]['intervals']['c_place']['hi']]
    svals = {s: S[s]['s'] for s in no_clear}
    smin = min(svals, key=svals.get)
    smax = max(svals, key=svals.get)
    daggers = [s for s in LINE2SET.values() if S[s]['dagger']]

    special = {}
    special['L229.w1'] = dict(id='L229.w1', status='computed', point=len(daggers), cannot_reason='',
                              method=('Count of the ten Table 4 sets where truth scatter s = sqrt(mean((a-abar)(b-bbar))) '
                                      'exceeds min over the two lines of sqrt(mean((x-xbar)^2)) (RMS place scatter of the '
                                      'steadier line, line 249). Sets: ' + ', '.join(
                                          f'{s} s={S[s]["s"]:.4f} vs {S[s]["steady_scatter"]:.4f}' for s in daggers) + '.'),
                              ambiguity=AMB_S + ' Steadier line = the line with the smaller centred RMS place scatter.',
                              note='Sets with dagger: ' + ', '.join(daggers))
    hl = by_id_cache['L235.5']
    special['L245.3'] = dict(id='L245.3', status='computed', point=hl['lo'], cannot_reason='',
                             method='Lower end of the exact 95% interval of c_place on HAMMER (7 places), as L235.5.',
                             ambiguity=AMB_EXACT + ' ' + AMB_CPLACE_NAN,
                             alternatives=[dict(label=f'percentile method {m}', point=v, lo=None, hi=None)
                                           for m, v in hl['lo_alts'].items()] +
                                          [dict(label='each distinct multiset counted once (unweighted), linear',
                                                point=hl['alternatives'][0]['lo'], lo=None, hi=None)],
                             note='Repeats the lower end of L235.5.')
    special['L251.14'] = dict(id='L251.14', status='computed', point=r(svals[smin]), cannot_reason='',
                              method=('Smallest truth scatter s among the sets whose c_place 95% interval (primary) '
                                      'includes 0: ' + ', '.join(f'{s} {v:.4f}' for s, v in svals.items()) +
                                      f'; min = {smin}.'),
                              ambiguity=AMB_S + ' The four sets are taken from our own c_place intervals.',
                              note=f'Equals the {smin} truth scatter (L241.6 if RELLIS-3D).')
    special['L251.15'] = dict(id='L251.15', status='computed', point=r(svals[smax]), cannot_reason='',
                              method=('Largest truth scatter s among the same sets: ' +
                                      ', '.join(f'{s} {v:.4f}' for s, v in svals.items()) + f'; max = {smax}.'),
                              ambiguity=AMB_S + ' The four sets are taken from our own c_place intervals.',
                              note=f'Equals the {smax} truth scatter (L236.6 if FIORD).')

    dups = {
        'L77.3': ('L239.1', '', False), 'L520.1': ('L239.1', '', False),
        'L247.1': ('L237.5', '', True), 'L247.2': ('L241.5', '', True), 'L247.3': ('L236.5', '', True),
        'L251.8': ('L242.5', '', False), 'L251.11': ('L233.5', '', False), 'L251.12': ('L235.6', '', False),
        'L251.13': ('L237.6', '', False), 'L251.17': ('L236.5', '', False),
        'L255.1': ('L241.4', 'All four models.', False), 'L255.4': ('L241.5', 'All four models.', False),
        'L255.10': ('L234.5', 'All four models.', False),
        'L292.w4': ('L235.1', '', False), 'L297.w1': ('L235.1', '', False), 'L453.w3': ('L235.1', '', False),
        'L298.w1': ('L240.1', '', False), 'L568.7': ('L233.5', '', False), 'L649.6': ('L238.4', '', True),
    }
    items = []
    for rid in ids:
        if rid in special:
            it = special[rid]
        elif rid in dups:
            src, nt, keep = dups[rid]
            it = dup(rid, src, nt, keep)
        elif rid in by_id_cache:
            it = by_id_cache[rid]
        else:
            raise KeyError(rid)
        it.setdefault('ambiguity', '')
        it.setdefault('cannot_reason', '')
        items.append(it)
    assert len(items) == 90 and len({i['id'] for i in items}) == 90

    files_read = [
        'research_autonomy/audits/A1_replication/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/LIST.json (rows of G04_table4 only)',
        'research_autonomy/audits/A1_replication/LIST.md (lines 1-60: how made, kinds, Tolerances, Blindness, counts)',
        'research_autonomy/reports/PAPER_DRAFT.md (lines 60-134, 200-309, 453, 505-574, 649)',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
        'research_autonomy/experiments/R2/gate1_records/zedd.jsonl.gz',
        'research_autonomy/experiments/R2/gate1_records/rellis.jsonl.gz',
        'research_autonomy/experiments/R2/gate1_records/rellis_nocomp.jsonl.gz',
        'research_autonomy/experiments/R2/gate1_records/fiord.jsonl.gz',
        '(directory listings only: research_autonomy/results/dimed_errors/, research_autonomy/experiments/R2/, '
        'research_autonomy/experiments/R2/gate1_records/, audits/A1_replication/, audits/A1_replication/recompute/)',
    ]
    ambiguities = [
        'Exact intervals (HAMMER, ETH3D, FIORD): "all possible draws" read as all n^n ordered redraws, equally likely '
        '(multisets weighted by multinomial counts). Alternative: distinct multisets counted once; given as alternatives. '
        'With the weighted reading all five numpy percentile methods coincide.',
        'c_place in redraws made of one distinct place is undefined (0/0); such draws are left out (7 of 7^7 on HAMMER, '
        '10 of 10^10 on ETH3D, 4 of 4^4 on FIORD; none in bootstrap draws).',
        'Against the better line: better line re-picked in every redraw (primary) vs fixed to the full-set better line '
        '(alternative, differs on DDAD hi, FIORD, ZEDD hi, DIODE). Average of the lines = mean of signed place errors '
        '(a+b)/2; error of an averaged depth map is not computable from stored data. RMS over places.',
        'Truth scatter s = sqrt(mean((a-abar)(b-bbar))) (= sqrt(c_place*(var a+var b)/2)), from section 3.4 and line 249; '
        'dagger when s > min over lines of the centred RMS place scatter.',
        'RELLIS-3D: rellis.jsonl.gz (motion-compensated laser, S7 line 566) is primary; rellis_nocomp.jsonl.gz given as '
        'alternative.',
        'NYUv2/DDAD places: floor(photo number/8) and floor(frame number/80) from the stored file names (photo-as-place '
        'exception of S5 not used for Table 4). These give 157 and 50 places.',
        'Members: unknown-camera runs moge2, metricanything_pointmap, unidepth_v2, unik3d (npz) and the /U arms of the '
        'gate1 records; the npz runs unidepth_v2 and unik3d are taken to be the L sizes (the other sizes are named vitb/vits).',
        'L251.14/L251.15: the "four sets with no clear place part" are taken from our own c_place intervals (those '
        'including 0): DIODE, FIORD, ETH3D, RELLIS-3D.',
    ]
    notes = ('All 90 rows computed from raw per-photo stores. Place counts from stored labels match the Table 4 counts '
             'on all ten sets (iBims-1 100, DDAD 50, HAMMER 7, FIORD 4, ZEDD 46, NYUv2 157, DIODE 20, ETH3D 10, '
             'RELLIS-3D 20, KITTI 28). Bootstrap: 20 seeds x B=1000, numpy linear percentile, mean and SD over seeds. '
             'Exact sets enumerated over all n^n ordered draws. Scripts: recompute_g04.py (stats.json), build_output.py '
             '(recomputed.json).')
    out = dict(group='G04_table4', task='G04_table4', items=items, files_read=files_read,
               ambiguities=ambiguities, notes=notes)
    with open(os.path.join(OUT, 'recomputed.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('wrote', len(items), 'items; daggers', daggers, 'no clear', no_clear)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
