"""Assemble recomputed.json for group G05_sec53_text from compute_out.json and readers_out.json."""
import json
import math

D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G05_sec53_text/'
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
TEN = ['iBims-1', 'DDAD', 'HAMMER', 'FIORD', 'ZEDD', 'NYUv2', 'DIODE', 'ETH3D', 'RELLIS-3D', 'KITTI']
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']

SETTING_U = '[Setting S_U, see notes.]'
BOOT = '[Intervals per I_BOOT, see notes.]'
FULL_SETTING_U = ('Table 4 setting: camera unknown; loader-cut photos; per-photo e from results/dimed_errors/errors_44runs.npz '
             '(runs moge2, metricanything_pointmap, unidepth_v2, unik3d) for the seven benchmarks and e_med of arms '
             '<model>/U in experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz for ZEDD, RELLIS-3D (motion-compensated '
             'file rellis.jsonl.gz) and FIORD. Places: NYUv2 blocks of 8 photo numbers (157), DDAD blocks of 80 frame numbers (50), '
             'iBims-1 photos (100), DIODE scans (20), ETH3D/HAMMER/ZEDD/RELLIS-3D/FIORD scenes (10/7/46/20/4), KITTI drives (28). '
             'Place error of a model = mean of e over the place photos; line error = mean of its two members; a = MoGe line, '
             'b = Uni line.')
FULL_BOOT = ('95% interval: places redrawn with replacement within the set, same draw for both lines; percentile method; '
        'sets with more than ten places: 10 seeds x B=1000 random draws, lo/hi = mean over seeds, sd over seeds; '
        'sets with ten places or fewer: all n^n draws enumerated (as multisets with multinomial weights), draws with only '
        'one distinct place (c_place = 0/0) left out.')


def r3(x):
    return None if x is None else float(x)


def interval_fields(i):
    f = {'lo': r3(i['lo']), 'hi': r3(i['hi'])}
    if i['exact']:
        f.update(exact_interval=True, lo_alts={k: float(v) for k, v in i['lo_alts'].items()},
                 hi_alts={k: float(v) for k, v in i['hi_alts'].items()}, lo_sd=None, hi_sd=None, n_seeds=None, B=None)
    else:
        f.update(exact_interval=False, lo_sd=float(i['lo_sd']), hi_sd=float(i['hi_sd']), n_seeds=i['n_seeds'], B=i['B'])
    return f


def above(i):
    return i['lo'] > 0


def includes0(i):
    return i['lo'] <= 0 <= i['hi']


def item(id_, point, method, ambiguity='', note='', **kw):
    d = dict(id=id_, status='computed', point=point, method=method, ambiguity=ambiguity, cannot_reason='', note=note)
    d.update(kw)
    return d


def cannot(id_, reason, method='', ambiguity=''):
    return dict(id=id_, status='cannot', point=None, method=method, ambiguity=ambiguity, cannot_reason=reason, note='')


def main(argc, *argv):
    o = json.load(open(D + 'compute_out.json'))
    rd = json.load(open(D + 'readers_out.json'))
    T = o['table4_U']
    K = o['table4_K']
    W = o['whole_U']
    P = o['pooled_U']
    L = o['loo']
    items = []
    amb_top = []

    # ---- counts of c_place intervals, Table 4 setting
    cut_above7 = [d for d in SEVEN if above(T[d]['cp_int'])]
    cut_incl7 = [d for d in SEVEN if includes0(T[d]['cp_int'])]
    whole_cp = {d: (W[d]['cp_int'] if d in W else T[d]['cp_int']) for d in SEVEN}   # DIODE not rerun: whole = cut
    both_above7 = [d for d in SEVEN if above(T[d]['cp_int']) and above(whole_cp[d])]
    whole_incl7 = [d for d in SEVEN if includes0(whole_cp[d])]
    not_both7 = [d for d in SEVEN if d not in both_above7]
    above10 = [d for d in TEN if above(T[d]['cp_int'])]
    incl10 = [d for d in TEN if includes0(T[d]['cp_int'])]
    six = [d for d in SEVEN if d != 'DIODE']
    whole_above6 = [d for d in six if above(W[d]['cp_int'])]
    cpstr = lambda tab, ds: '; '.join('%s %.3f [%.3f, %.3f]' % (d, tab[d]['c_place'], tab[d]['cp_int']['lo'], tab[d]['cp_int']['hi']) for d in ds)

    items.append(item('L16.w4', len(both_above7),
                      'Count of the seven benchmarks whose 95% c_place interval lies wholly above 0 both on cut photos (Table 4 setting, '
                      'published runs) and on whole photos (results/x22/records.jsonl.gz, frame W, camera U, same four models and places; '
                      'DIODE not rerun, so whole = cut). c_place = 2 mean(a\'b\')/(mean(a\'^2)+mean(b\'^2)), a\', b\' = line place errors minus '
                      'the line\'s mean over places. ' + BOOT + ' Sets: ' + ', '.join(both_above7) + '. Cut: ' + cpstr(T, SEVEN)
                      + '. Whole: ' + cpstr(W, six) + '.'))
    items.append(item('L16.w5', len(cut_incl7),
                      'Count of the seven benchmarks whose Table 4 (cut photos) c_place interval includes 0: ' + ', '.join(cut_incl7) + '.',
                      ambiguity='"not clearly on two": read as the Table 4 (cut) interval including 0. Same count if read on whole photos '
                                '(%d: %s) or as not above 0 in both feedings (%d).' % (len(whole_incl7), ', '.join(whole_incl7), len(not_both7)),
                      alternatives=[dict(label='whole photos, interval includes 0', point=len(whole_incl7)),
                                    dict(label='seven minus those above 0 in both feedings', point=len(not_both7))]))
    # L16.w6 / L253.w1 from the readers
    nc = rd['n_cannot_be_judged']
    cj = [s for s, v in rd['sets'].items() if v['outcome'] == 'cannot be judged']
    fits = [s for s, v in rd['sets'].items() if v['outcome'] == 'fits']
    reader_method = '[X14 counts per R_X14, see notes.]'
    full_reader_method = ('From the raw answers experiments/X14_old_truth/answers/{a1..a5,b1..b5}.csv (reader A = a*, matched to key field r1; '
                     'reader B = b*, key r2) and result/key.json. A planted fault is found if the reader says wrong and names a side '
                     'within 45 degrees of the planted direction (direction field read in image coordinates, 90 = down; the other '
                     'convention matches 0 of 84 readings, this one 63). Outcome rule of paper S7: proof = each reader at most 2 of the '
                     '8 exact made-up pictures wrong and at least 2 of the set\'s 4 planted faults found; fits = proof, no unplanted '
                     'photo wrong by both, at least 60% right by both or right by one and cannot-say by the other, 5 of 8 readings found, '
                     '3 of 4 size-1 readings found, and the stored common up-down move (result/shift.json, "common") below half of '
                     'size 1; does not fit = proof and at least 2 unplanted photos wrong by both to the same side; else cannot be judged.')
    items.append(item('L16.w6', nc, reader_method + ' Cannot be judged: ' + ', '.join(cj) + '; fits: ' + ', '.join(fits) + '.',
                      ambiguity='Answers taken as stored (the two slips of S7 not recoded; the paper says the outcome is the same either way).'))

    # ---- L245.1 KITTI cut
    k = T['KITTI']
    items.append(item('L245.1', round(k['cut_vs_pooled_pct'], 4),
                      'KITTI, Table 4 setting: cut = 100 (1 - sqrt(mean_places(((a+b)/2)^2)) / R), R = sqrt((mean(a^2)+mean(b^2))/2), '
                      'uncentred, places equal (28). Equals 100 (1 - sqrt((1+c)/2)) with c = %.4f.' % k['c'] + ' ' + SETTING_U))
    items.append(item('L245.w1', len(incl10), 'Count of the ten Table 4 sets whose c_place interval includes 0: ' + ', '.join(incl10)
                      + '. ' + cpstr(T, TEN) + '. ' + BOOT))
    items.append(item('L245.w2', len(whole_above6), 'Whole photos (X22 frame W, camera U), six rerun benchmarks: count with c_place '
                      'interval above 0: ' + ', '.join(whole_above6) + '. ' + cpstr(W, six) + '. ' + BOOT))
    items.append(cannot('L247.w1', 'Count of the models\' training-data lists that name ZEDD, RELLIS-3D or FIORD. The lists are documents of the '
                        'model makers (no internet in this audit); the project\'s own record of them named by the paper (code/train_overlap.md) '
                        'is under code/, which the blindness rules forbid. No raw per-unit file holds it.'))
    three = ['ZEDD', 'RELLIS-3D', 'FIORD']
    items.append(item('L247.w2', sum(above(T[d]['cp_int']) for d in three), 'Of ZEDD, RELLIS-3D, FIORD (own runs, Table 4 setting), count with '
                      'c_place interval above 0: ' + cpstr(T, three) + '. ' + BOOT))
    items.append(item('L247.w3', sum(includes0(T[d]['cp_int']) for d in three), 'Of ZEDD, RELLIS-3D, FIORD, count with c_place interval '
                      'including 0 (same numbers as L247.w2).'))

    # ---- truth scatter
    ts_amb = ('Truth scatter read from 3.4 and 5.3: a truth error t unrelated to the models adds mean(t^2) to mean(a\'b\') and to both '
              'mean squares, so the scatter that alone gives c_place is s = sqrt(mean(a\'b\')) = sqrt(c_place V\'), '
              'V\' = (mean(a\'^2)+mean(b\'^2))/2. In each redraw the set averages are taken again over the redrawn places. '
              'Draws with mean(a\'b\') < 0 would be left out (none occurred); setting them to 0 instead gives the same ends.')
    for id_, d in (('L251.2', 'DDAD'), ('L251.3', 'NYUv2')):
        r = T[d]
        f = interval_fields(r['ts_int'])
        items.append(item(id_, r['truth_scatter'], 'Truth scatter on %s, ln units: s = sqrt(mean over places of a\'b\'), a\', b\' centred line '
                          'place errors. ' % d + SETTING_U + ' ' + BOOT, ambiguity=ts_amb,
                          alternatives=[dict(label='negative mean(a\'b\') set to 0 in redraws', point=r['truth_scatter'],
                                             lo=r['ts_int_zero']['lo'], hi=r['ts_int_zero']['hi'])], **f))
    items.append(item('L251.4', 100 * (math.exp(0.034) - 1), 'Arithmetic from the printed .034 ln units: 100 (exp(.034) - 1) = 3.46%.',
                      ambiguity='Read as a multiplicative depth error exp(s)-1; linear reading 100 s = 3.4.',
                      alternatives=[dict(label='linear 100*s', point=3.4)]))
    items.append(item('L251.5', 100 * (math.exp(0.053) - 1), 'Arithmetic from the printed .053 ln units: 100 (exp(.053) - 1) = 5.44%.',
                      ambiguity='Linear reading 100 s = 5.3.', alternatives=[dict(label='linear 100*s', point=5.3)]))
    smax_amb = ('Largest possible scatter read as the place-to-place (centred) RMS of the steadier line, min(sqrt(mean(a\'^2)), '
                'sqrt(mean(b\'^2))); the paper does not say centred, but the truth scatter is a place-to-place quantity.')
    for id_, d in (('L251.6', 'KITTI'), ('L251.9', 'iBims-1')):
        r = T[d]
        items.append(item(id_, r['s_max'], 'Largest possible truth scatter on %s (ln units) = min over the two lines of the centred RMS of '
                          'place errors. ' % d + SETTING_U, ambiguity=smax_amb,
                          alternatives=[dict(label='uncentred RMS of the steadier line', point=min(r['rmse_a'], r['rmse_b']))]))
    for id_, d in (('L251.7', 'KITTI'), ('L251.10', 'iBims-1'), ('L251.16', 'FIORD')):
        r = T[d]
        items.append(item(id_, r['part_smax'], 'Part of c_place that a truth error of the largest possible scatter gives alone on %s: '
                          's_max^2 / V\' = min(mean(a\'^2), mean(b\'^2)) / ((mean(a\'^2)+mean(b\'^2))/2); observed c_place %.4f, '
                          's_max %.4f. ' % (d, r['c_place'], r['s_max']) + SETTING_U, ambiguity=smax_amb))
    # shares
    sh = {d: T[d]['share_dagger_holds_not'] for d in ('iBims-1', 'KITTI', 'FIORD')}
    shares = {d: 100 * sh[d]['primary'] for d in sh}
    lo_set = min(shares, key=shares.get)
    hi_set = max(shares, key=shares.get)
    sh_method = ('Share (%%) of place redraws in which a wrong truth could give all of c_place, i.e. mean(a\'b\') <= min(mean(a\'^2), '
                 'mean(b\'^2)) with set averages taken again in each redraw, on the three sets marked dagger (iBims-1, KITTI, FIORD). '
                 'iBims-1 and KITTI: 10 seeds x B=1000 random draws, mean over seeds (sd over seeds: iBims-1 %.2f, KITTI %.2f points). '
                 'FIORD (4 places): all 256 draws enumerated, the 4 draws with one distinct place left out. Shares: iBims-1 %.2f, '
                 'KITTI %.2f, FIORD %.2f.' % (100 * sh['iBims-1']['primary_sd'], 100 * sh['KITTI']['primary_sd'],
                                               shares['iBims-1'], shares['KITTI'], shares['FIORD']))
    sh_amb = ('Not stated: whether FIORD is enumerated (taken: yes, as for its interval); how draws with one distinct place count '
              '(taken: left out; counted in, FIORD %.2f); whether draws with a place part <= 0 count (taken: yes, by the '
              'inequality; if only draws with mean(a\'b\') > 0 count, FIORD gives %.2f, iBims-1 %.2f, KITTI %.2f).'
              % (100 * sh['FIORD']['incl_degenerate'], 100 * sh['FIORD']['positive_only'], 100 * sh['iBims-1']['positive_only'],
                 100 * sh['KITTI']['positive_only']))
    pos = {d: 100 * sh[d]['positive_only'] for d in sh}
    items.append(item('L251.18', shares[lo_set], sh_method + ' Lowest: ' + lo_set + '.', ambiguity=sh_amb,
                      alternatives=[dict(label='FIORD degenerate draws counted in', point=min(shares['iBims-1'], shares['KITTI'], 100 * sh['FIORD']['incl_degenerate'])),
                                    dict(label='only draws with positive place part count', point=min(pos.values()))]))
    items.append(item('L251.19', shares[hi_set], sh_method + ' Highest: ' + hi_set + '.', ambiguity=sh_amb,
                      alternatives=[dict(label='FIORD degenerate draws counted in', point=max(shares['iBims-1'], shares['KITTI'], 100 * sh['FIORD']['incl_degenerate'])),
                                    dict(label='only draws with positive place part count', point=max(pos.values()))]))
    items.append(item('L251.w1', len(above10), 'Count of the ten Table 4 sets whose c_place interval lies above 0: ' + ', '.join(above10) + '. ' + BOOT))
    items.append(item('L251.w2', len(incl10), 'Same as L245.w1: ' + ', '.join(incl10) + '.'))
    dag = [d for d in TEN if T[d]['dagger']]
    items.append(item('L251.w3', len(dag), 'Count of the ten sets where the needed scatter exceeds the largest possible one, mean(a\'b\') > '
                      'min(mean(a\'^2), mean(b\'^2)), point values: ' + ', '.join(dag) + '.', ambiguity=smax_amb))
    items.append(cannot('L251.w4', 'Result of the authors\' literature search (number of published figures found for a place-to-place '
                        'distance error). Not a computation from stored per-unit data; no internet in this audit, and the search record '
                        '(context/online/ANSWERS.md) is not among the files this replicator may open.'))
    items.append(cannot('L251.w6', 'Authors\' reading of the cited papers [58] to [60] (whether any tests the laser distances). Needs the '
                        'papers themselves; no internet; no raw stored file holds it.'))

    # ---- S7 check
    items.append(cannot('L253.1', 'Misfit that matters (pixels up/down that alone give the truth scatter), worked out on 24 left-out photos '
                        'per set. The per-photo errors under moved depth are not stored: experiments/X14_old_truth/size.json holds only '
                        'per-set aggregate curves without the grid of moves, the per-set result is in units.json (an aggregate, not used), '
                        'and recomputing it needs the depth maps, predictions and the X14 code (code is off-limits).'))
    s3 = ['NYUv2', 'iBims-1', 'DIODE']
    rb = {s: rd['sets'][s]['categories']['right_both'] for s in s3}
    items.append(item('L253.4', min(rb.values()), reader_method + ' Unplanted photos called right by both: '
                      + ', '.join('%s %d of %d' % (s, rb[s], rd['sets'][s]['photos']) for s in s3) + '.'))
    items.append(item('L253.w1', nc, reader_method + ' Cannot be judged: ' + ', '.join(cj) + '; fits: ' + ', '.join(fits)
                      + '; does not fit: none.', ambiguity='Answers taken as stored (slips of S7 not recoded).'))
    miss = {(s, r): rd['sets'][s]['missed_size1_' + r] for s in ('KITTI', 'DDAD') for r in ('A', 'B')}
    items.append(item('L253.w2', max(miss.values()) if len(set(miss.values())) == 1 else None, reader_method
                      + ' Size-1 planted faults missed: ' + ', '.join('%s reader %s %d of 2' % (s, r, v) for (s, r), v in miss.items()) + '.'))
    rf = {r: rd['sets']['RELLIS-3D']['found_total_' + r] for r in ('A', 'B')}
    items.append(item('L253.w4', rf['A'] if rf['A'] == rf['B'] else None, reader_method + ' RELLIS-3D planted faults found: reader A %d of 4, '
                      'reader B %d of 4. Unplanted photos wrong by both: %d of 13.' % (rf['A'], rf['B'], rd['sets']['RELLIS-3D']['categories']['wrong_both'])))
    fb = {s: min(rd['sets'][s]['found_total_A'], rd['sets'][s]['found_total_B']) for s in s3}
    items.append(item('L253.w6', min(fb.values()), reader_method + ' Planted faults found by each reader (min of the two): '
                      + ', '.join('%s %d of 4 (size 1: %d of 4 readings, double: %d of 4)' % (
                          s, fb[s], rd['sets'][s]['size1_found_of_4'], rd['sets'][s]['all_found_of_8'] - rd['sets'][s]['size1_found_of_4']) for s in s3) + '.'))

    # ---- leave one model out
    rel = {'L255.2': 'moge2', 'L255.3': 'metricanything_pointmap'}
    for id_, drop in rel.items():
        r = L['RELLIS-3D_' + drop]
        items.append(item(id_, r['c'], 'c on RELLIS-3D (20 places, own runs, camera unknown, loader-cut photos) without %s: the line that '
                          'loses it is its remaining member alone. c = 2 mean(ab)/(mean(a^2)+mean(b^2)), uncentred. ' % drop + BOOT,
                          ambiguity='RELLIS-3D records: the motion-compensated file rellis.jsonl.gz (paper S7: laser points corrected for '
                                    'vehicle motion); rellis_nocomp.jsonl.gz differs.', **interval_fields(r['c_int'])))
    for id_, drop in (('L255.5', 'moge2'), ('L255.6', 'metricanything_pointmap'), ('L255.7', 'unidepth_v2'), ('L255.8', 'unik3d')):
        r = L['RELLIS-3D_' + drop]
        items.append(item(id_, r['c_place'], 'c_place on RELLIS-3D without %s (centred on each line\'s mean over the 20 places). Its '
                          'interval (not printed): [%.3f, %.3f], %s.' % (drop, r['cp_int']['lo'], r['cp_int']['hi'], BOOT)))
    r = L['DDAD_unidepth_v2']
    items.append(item('L255.11', r['c_place'], 'c_place on DDAD (50 places, published runs) without UniDepthV2-L: Uni line = UniK3D-L alone, '
                      'MoGe line = mean of MoGe-2 and MetricAnything. ' + BOOT, **interval_fields(r['cp_int'])))
    rel5 = [('all four', T['RELLIS-3D']['cp_int'])] + [('without ' + m, L['RELLIS-3D_' + m]['cp_int']) for m in
                                                         ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d')]
    items.append(item('L255.w1', sum(includes0(i) for _, i in rel5), 'Count of the five RELLIS-3D c_place intervals that include 0: '
                      + '; '.join('%s [%.3f, %.3f]' % (n, i['lo'], i['hi']) for n, i in rel5) + '. ' + BOOT))
    kabove = [d for d in TEN if above(K[d]['cp_int'])]
    kbelow = [d for d in TEN if K[d]['cp_int']['hi'] < 0]
    items.append(item('L255.w2', len(kabove), 'True camera: published withK runs (moge2_withK, metricanything_pointmap_withK, '
                      'unidepth_v2_withK, unik3d_withK) for the seven benchmarks and arms <model>/K of the R2 records for ZEDD, RELLIS-3D, '
                      'FIORD; same places. Count of the ten sets with c_place interval above 0: ' + ', '.join(kabove) + '; below 0: '
                      + ', '.join(kbelow) + '. ' + cpstr(K, TEN) + '. ' + BOOT))
    kcab = [d for d in TEN if above(K[d]['c_int'])]
    items.append(item('L255.w3', len(kcab), 'True camera (as L255.w2): count of the ten sets with c (uncentred) interval above 0: '
                      + ', '.join(kcab) + '. ' + '; '.join('%s %.3f [%.3f, %.3f]' % (d, K[d]['c'], K[d]['c_int']['lo'], K[d]['c_int']['hi']) for d in TEN) + '.'))

    # ---- RMSE over ten sets
    rm_amb = ('Aggregation over the ten sets not stated. Primary (chosen before comparing): root of the mean over sets (sets equal) of the '
              'per-set mean square over places (places equal). Alternative: mean over sets of the per-set RMSE.')
    rom, mor = P['rmse_root_of_mean'], P['rmse_mean_of_roots']
    for id_, key, name in (('L257.1', 'avg', 'average of the two lines (a+b)/2'), ('L257.2', 'a', 'MoGe line a'), ('L257.3', 'b', 'Uni line b')):
        items.append(item(id_, rom[key], 'RMSE over places of the %s, signed uncentred place errors, ten Table 4 sets, sets equal. ' % name
                          + SETTING_U, ambiguity=rm_amb, alternatives=[dict(label='mean over sets of per-set RMSE', point=mor[key])]))
    li = P['lead_root_of_mean_int']
    items.append(item('L257.4', P['lead_root_of_mean'], 'Lead of the average over the MoGe line = 100 (1 - RMSE(avg)/RMSE(a)), RMSEs aggregated '
                      'as in L257.1 (primary). Interval: places redrawn within each of the ten sets, sets fixed (stratified), same draw '
                      'for a, b and the average; 10 seeds x B=1000 random draws for all sets (no enumeration inside a pooled interval).',
                      ambiguity=rm_amb + ' Also not stated: ratio of aggregates vs mean of per-set leads.',
                      lo=li['lo'], hi=li['hi'], lo_sd=li['lo_sd'], hi_sd=li['hi_sd'], n_seeds=li['n_seeds'], B=li['B'], exact_interval=False,
                      alternatives=[dict(label='mean over sets of per-set RMSE, ratio', point=P['lead_mean_of_roots'],
                                         lo=P['lead_mean_of_roots_int']['lo'], hi=P['lead_mean_of_roots_int']['hi']),
                                    dict(label='mean over sets of per-set leads', point=P['lead_mean_of_set_leads'],
                                         lo=P['lead_mean_of_set_leads_int']['lo'], hi=P['lead_mean_of_set_leads_int']['hi'])]))
    mb = [d for d in TEN if T[d]['rmse_a'] < T[d]['rmse_avg']]
    mu = [d for d in TEN if T[d]['rmse_a'] < T[d]['rmse_b']]
    items.append(item('L257.w1', len(mb), 'Count of the ten sets where the MoGe line alone has a lower RMSE over places than the average '
                      '(a+b)/2: ' + ', '.join(mb) + '. Per set (a, b, avg): ' + '; '.join('%s %.4f %.4f %.4f' % (d, T[d]['rmse_a'], T[d]['rmse_b'], T[d]['rmse_avg']) for d in TEN) + '.',
                      ambiguity='"the MoGe line alone was better" read as better than the average; read as better than the Uni line: %d.' % len(mu),
                      alternatives=[dict(label='MoGe line better than Uni line', point=len(mu))]))
    nine = [d for d in TEN if d != 'DIODE']
    vb9 = [d for d in nine if T[d]['vs_better_pct'] > 0]
    items.append(item('L257.w2', len(vb9), 'Count of the nine sets other than DIODE where the average has a lower RMSE (point) than the better '
                      'line: ' + (', '.join(vb9) or 'none') + '. Cut against the better line, %: ' + '; '.join('%s %.2f' % (d, T[d]['vs_better_pct']) for d in TEN) + '.'))
    vbab = [d for d in TEN if above(T[d]['vs_better_int'])]
    vbab2 = [d for d in TEN if above(T[d]['vs_better_rechosen_int'])]
    items.append(item('L374.w1', len(vbab), 'Count of the ten sets where the cut in RMSE of the average against the better line '
                      '(100 (1 - RMSE(avg)/RMSE(better)), better line fixed from the full set) has a 95% interval wholly above 0: '
                      + (', '.join(vbab) or 'none') + '. Intervals: ' + '; '.join('%s %.1f [%.1f, %.1f]' % (d, T[d]['vs_better_pct'], T[d]['vs_better_int']['lo'], T[d]['vs_better_int']['hi']) for d in TEN) + '. ' + BOOT,
                      ambiguity='Better line fixed from the full set (primary) or chosen again in each redraw (gives %d).' % len(vbab2),
                      alternatives=[dict(label='better line re-chosen in each redraw', point=len(vbab2))]))

    # ---- section 6, conclusion, S7, S8 restatements
    items.append(item('L352.1', 100 * (math.exp(T['DDAD']['truth_scatter']) - 1), 'DDAD truth scatter recomputed (L251.2, %.4f ln) as a '
                      'percent depth error, 100 (exp(s) - 1).' % T['DDAD']['truth_scatter'], ambiguity='Linear reading 100 s = %.2f.' % (100 * T['DDAD']['truth_scatter']),
                      alternatives=[dict(label='linear 100*s', point=100 * T['DDAD']['truth_scatter'])]))
    items.append(item('L352.2', 100 * (math.exp(T['NYUv2']['truth_scatter']) - 1), 'NYUv2 truth scatter recomputed (L251.3, %.4f ln) as a '
                      'percent depth error, 100 (exp(s) - 1).' % T['NYUv2']['truth_scatter'], ambiguity='Linear reading 100 s = %.2f.' % (100 * T['NYUv2']['truth_scatter']),
                      alternatives=[dict(label='linear 100*s', point=100 * T['NYUv2']['truth_scatter'])]))
    items.append(item('L352.3', 100 * (math.exp(T['KITTI']['s_max']) - 1), 'KITTI largest possible truth scatter recomputed (L251.6, %.4f ln) '
                      'as a percent depth error, 100 (exp(s) - 1).' % T['KITTI']['s_max'], ambiguity=smax_amb + ' Linear reading 100 s = %.2f.' % (100 * T['KITTI']['s_max']),
                      alternatives=[dict(label='linear 100*s', point=100 * T['KITTI']['s_max'])]))
    items.append(item('L368.w1', len(cut_above7), 'Seven benchmarks, Table 4 setting (cut photos): count with c_place interval above 0: '
                      + ', '.join(cut_above7) + '.'))
    items.append(item('L368.w2', len(cut_incl7), 'Seven benchmarks, Table 4 setting: count with c_place interval including 0: ' + ', '.join(cut_incl7) + '.'))
    items.append(item('L568.6', T['iBims-1']['part_smax'], 'Same computation as L251.10 (iBims-1, s_max^2 / V\').', ambiguity=smax_amb))
    r = W['DDAD']
    items.append(item('L649.4', r['c_place'], 'c_place on DDAD, whole photos: results/x22/records.jsonl.gz, frame W, camera U, models moge2, '
                      'metricanything_pointmap, unidepth_v2, unik3d; 1,000 photos, 50 places (record field place = blocks of 80 frame numbers, '
                      'checked equal to the npz-derived blocks). ' + BOOT, **interval_fields(r['cp_int'])))
    r = W['HAMMER']
    items.append(item('L649.5', r['c_place'], 'c_place on HAMMER, whole photos (X22 frame W, camera U), 775 photos, 7 scenes; exact interval '
                      'over all 7^7 draws (7 single-place draws left out). ', **interval_fields(r['cp_int'])))

    # order as in TASKS
    ids = json.load(open(RA + 'audits/A1_replication/recompute/TASKS.json'))['G05_sec53_text']
    byid = {x['id']: x for x in items}
    assert set(ids) == set(byid), (set(ids) ^ set(byid))
    items = [byid[i] for i in ids]
    for x in items:
        for kk in ('point', 'lo', 'hi', 'lo_sd', 'hi_sd'):
            if kk in x and isinstance(x[kk], float):
                x[kk] = float('%.6g' % x[kk])
        for alt in x.get('alternatives', []):
            for kk in ('point', 'lo', 'hi'):
                if kk in alt and isinstance(alt[kk], float):
                    alt[kk] = float('%.6g' % alt[kk])
        for kk in ('lo_alts', 'hi_alts'):
            if kk in x and x[kk]:
                x[kk] = {m: float('%.6g' % v) for m, v in x[kk].items()}
    ambiguities = [
        'Aggregation of RMSE over the ten sets (L257.1-4): primary root of the equal-weight mean square; alternative mean of per-set RMSEs.',
        'Lead L257.4: ratio of the aggregated RMSEs (primary) vs mean of per-set leads.',
        'Largest possible truth scatter: centred place-to-place RMS of the steadier line (primary) vs uncentred.',
        'Share of redraws (L251.18/19): FIORD enumerated; single-place draws left out; draws with place part <= 0 counted when the inequality holds.',
        'Truth scatter interval: set averages recomputed in each redraw; negative mean(a\'b\') draws would be dropped (none occurred).',
        'Exact intervals: single-distinct-place draws (c_place = 0/0) left out.',
        'RELLIS-3D: motion-compensated records (rellis.jsonl.gz) used; rellis_nocomp.jsonl.gz gives c -.227, c_place .377 [-.058, .831].',
        'X14 key: direction field read in image coordinates (90 = down), the only convention under which readers find planted faults.',
        'L16.w5 / L368.w2: "not clearly" read as the cut (Table 4) c_place interval including 0; other readings give the same count.',
        'L257.w1: MoGe line better than the average (primary) vs better than the Uni line (7).',
        'L374.w1: better line fixed from the full set (primary) vs re-chosen per redraw (same count).',
    ]
    files_read = [
        RA + 'audits/A1_replication/recompute/TASKS.json',
        RA + 'audits/A1_replication/LIST.json (rows of G05 only, via script)',
        RA + 'audits/A1_replication/LIST.md (lines 1-36: Kinds, Tolerances, Blindness)',
        RA + 'reports/PAPER_DRAFT.md (lines 1-130, 200-269, 340-384, 516-655)',
        RA + 'results/dimed_errors/README.md',
        RA + 'results/dimed_errors/errors_44runs.npz',
        RA + 'experiments/R2/gate1_records/zedd.jsonl.gz',
        RA + 'experiments/R2/gate1_records/rellis.jsonl.gz',
        RA + 'experiments/R2/gate1_records/rellis_nocomp.jsonl.gz',
        RA + 'experiments/R2/gate1_records/fiord.jsonl.gz',
        RA + 'experiments/R2/PROTOCOL.md (grep and lines 15-50)',
        RA + 'results/x22/records.jsonl.gz',
        RA + 'experiments/X22_table5_uncut/SPEC.md',
        RA + 'experiments/X22_table5_uncut/SHARED_RULES.md',
        RA + 'experiments/X14_old_truth/SPEC.md',
        RA + 'experiments/X14_old_truth/READER.txt',
        RA + 'experiments/X14_old_truth/CHANGES.md',
        RA + 'experiments/X14_old_truth/answers/a1.csv .. a5.csv, b1.csv .. b5.csv',
        RA + 'experiments/X14_old_truth/result/key.json',
        RA + 'experiments/X14_old_truth/result/shift.json ("common" values used; head of photos list seen)',
        RA + 'experiments/X14_old_truth/size.json (structure only)',
        RA + 'experiments/X14_old_truth/shift_test.json (first 600 bytes, structure)',
        RA + 'experiments/X14_old_truth/along.json (first 600 bytes, structure)',
        RA + 'experiments/X14_old_truth/units.json (first 600 bytes, structure; it holds per-set aggregates, not used)',
    ]
    res = dict(group='G05_sec53_text', task='G05_sec53_text: section 5.3 text after Table 4 and abstract place-part statements', items=items, files_read=files_read, ambiguities=ambiguities,
               notes='Place counts from the stored labels agree with Table 4 (iBims-1 100, DDAD 50, HAMMER 7, FIORD 4, ZEDD 46, NYUv2 157, '
                     'DIODE 20, ETH3D 10, RELLIS-3D 20, KITTI 28) and the X22 whole-photo place labels equal them for the six rerun sets. '
                     'Scripts: lib.py, compute.py, readers.py, build_result.py in this folder; raw outputs compute_out.json, readers_out.json. '
                     'Exact percentile code checked against brute force over all 7^7 HAMMER draws (all five numpy methods equal). '
                     'S_U = ' + FULL_SETTING_U + ' I_BOOT = ' + FULL_BOOT + ' R_X14 = ' + full_reader_method
                     + ' Shares and percent conversions carry no interval; sd over seeds of a share is in its method text.')
    json.dump(res, open(D + 'recomputed.json', 'w'), indent=1, ensure_ascii=False)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
