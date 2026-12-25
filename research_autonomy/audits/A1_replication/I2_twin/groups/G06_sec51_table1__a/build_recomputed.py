"""Turn raw_results.json into recomputed.json (one item per assigned row id)."""
import json
import os

HERE = os.environ['A1_WORK']
A1 = os.path.join(os.environ['A1_ROOT'], 'research_autonomy', 'audits', 'A1_replication')
R = json.load(open(os.path.join(HERE, 'raw_results.json')))
TASK_IDS = json.load(open(os.path.join(A1, 'recompute', 'TASKS.json')))['G06_sec51_table1__a']
C = json.load(open(os.path.join(HERE, 'check_choice_places.json')))

GATE = 'experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz'
NPZ = 'results/dimed_errors/errors_44runs.npz'
W_T1 = ('photos equal within a place, places equal within a set, sets equal; per-photo e = stored e_med; '
        'average of four = stored arm ensemble/U (pixelwise geometric mean of the four members, e of the averaged map)')
BOOT = ('95% percentile interval, whole places redrawn with replacement within each set (stratified), the same draw '
        'for both models, 10 seeds x B=1000, mean and sd of the ends over seeds')
W7 = ('seven benchmarks, published runs of [1] (npz), per-photo e; photos equal within a set, sets equal')
BOOT7 = ('95% percentile interval, places redrawn within each set (stored labels: NYUv2, DDAD, iBims-1 photos as places '
         'per S5; KITTI 28 drives, ETH3D 10 scenes, DIODE 20 scans, HAMMER 7 scenes), set value = pooled photo mean of '
         'the drawn places, same draw for all models, 10 seeds x B=1000')

items = {}


def boot(key, sign=1.0):
    d = R[key]
    if sign > 0:
        return dict(point=d['point'], lo=d['lo'], hi=d['hi'], lo_sd=d['lo_sd'], hi_sd=d['hi_sd'],
                    n_seeds=d['n_seeds'], B=d['B'])
    return dict(point=-d['point'], lo=-d['hi'], hi=-d['lo'], lo_sd=d['hi_sd'], hi_sd=d['lo_sd'],
                n_seeds=d['n_seeds'], B=d['B'])


def item(i, point, method, ambiguity='', note='', **kw):
    it = dict(id=i, status='computed', point=point, method=method, ambiguity=ambiguity, cannot_reason='',
              exact_interval=False)
    if note:
        it['note'] = note
    it.update(kw)
    items[i] = it


cnt = R['t1_counts']
# ---------------- counts ----------------
for i in ['L16.10', 'L142.1', 'L163.1']:
    item(i, cnt['total_photos'], 'Count of distinct photo ids with all arms in ' + GATE + ': ZEDD %d + RELLIS-3D %d + FIORD %d.'
         % (cnt['ZEDD']['photos'], cnt['RELLIS-3D']['photos'], cnt['FIORD']['photos']), B=None, n_seeds=None)
for i in ['L16.11', 'L142.2', 'L163.2']:
    item(i, cnt['total_places'], 'Count of distinct stored scene labels (places): ZEDD %d + RELLIS-3D %d + FIORD %d.'
         % (cnt['ZEDD']['places'], cnt['RELLIS-3D']['places'], cnt['FIORD']['places']))
for i in ['L142.3', 'L160.2', 'L237.1']:
    item(i, cnt['ZEDD']['places'], 'Distinct scene labels in zedd.jsonl.gz (each photo its own scene: 46 photos, 46 scenes).')
item('L160.1', cnt['ZEDD']['photos'], 'Distinct photo ids in zedd.jsonl.gz.')
for i in ['L142.4', 'L161.2', 'L241.1', 'L173.1']:
    item(i, cnt['RELLIS-3D']['places'], 'Distinct scene labels in rellis.jsonl.gz (labels <drive>_b<k>, 10 photos each).')
item('L161.1', cnt['RELLIS-3D']['photos'], 'Distinct photo ids in rellis.jsonl.gz.')
for i in ['L142.5', 'L162.2', 'L236.1']:
    item(i, cnt['FIORD']['places'], 'Distinct scene labels in fiord.jsonl.gz (Kitchen_In 24, Building_In 23, Hall_In 21, Bridge_Out 24 photos).')
item('L162.1', cnt['FIORD']['photos'], 'Distinct photo ids in fiord.jsonl.gz.')
item('L173.2', cnt['RELLIS-3D']['drives'],
     'Drives derived from the RELLIS-3D scene labels "<drive>_b<block>" (and photo ids rellis_<drive>_<frame>): the '
     'prefix before "_b" is the drive. 5 distinct prefixes 00000..00004, each with 4 blocks of 10 photos.',
     ambiguity='Block-to-drive mapping not stated in the paper; derived from label names (prefix = RELLIS-3D sequence number).')
tum = R['tumref']
for i in ['L144.1', 'L169.5']:
    item(i, tum['uncut']['n_photos'],
         'Distinct photo ids of TUM-Ref with an unknown-camera record for all four members, in both our uncut run '
         '(iLab results/tumref/*.jsonl) and our cut run (results/tumref_eval/*.jsonl, results/dry/tumref/arms.jsonl); '
         'all in one scene fr3_long_office. 215 in each.',
         ambiguity='Counted from our own run records (copied read-only from iLab); the published TUM-Ref files of [1] are not in the checkout.')
item('L171.w1', len([m for m in R['t1_models_run']['models'] if m in
                     ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2')]),
     'Distinct single-model arms in the Table 1 records: metricanything_pointmap, foundationgeo, unidepth_v2, unik3d, '
     'moge2 (other arms are combinations: ensemble, MA x ensemble scalar, consensus focal + size, MA with UniK3D focal). '
     'No Depth Pro 2 arm.')

# ---------------- Table 1 ----------------
for s, ids in [('ZEDD', ('L160.3', 'L160.4', 'L160.5')), ('RELLIS-3D', ('L161.3', 'L161.4', 'L161.5')),
               ('FIORD', ('L162.3', 'L162.4', 'L162.5'))]:
    item(ids[0], R['t1_%s_MA' % s]['value'], 'avg |e| of arm metricanything_pointmap/U on %s; %s.' % (s, W_T1))
    item(ids[1], R['t1_%s_AVG' % s]['value'], 'avg |e| of arm ensemble/U on %s; %s.' % (s, W_T1))
    b = boot('t1_%s_gain' % s)
    pt = b.pop('point')
    if s == 'FIORD':
        ex = R['t1_FIORD_gain']['exact']
        item(ids[2], pt, 'Gain = 100*(1 - M_avg/M_MA) on FIORD; %s. Interval: %s (4 scenes).' % (W_T1, BOOT),
             ambiguity='Table 1 does not say whether its 4-place interval is random or exact (Table 4 calls its '
                       'FIORD interval exact). Primary: random place bootstrap (section 3.1). Alternative: exact '
                       'enumeration of all 4^4=256 ordered draws.',
             alternatives=[dict(label='exact enumeration, 256 ordered draws (all numpy percentile methods equal)',
                                point=pt, lo=ex['linear'][0], hi=ex['linear'][1])],
             note='lo_alts/hi_alts give the exact enumeration under each numpy percentile method.',
             lo_alts={m: ex[m][0] for m in ex}, hi_alts={m: ex[m][1] for m in ex}, **b)
    else:
        item(ids[2], pt, 'Gain = 100*(1 - M_avg/M_MA) on %s; %s. Interval: %s.' % (s, W_T1, BOOT), **b)
item('L163.3', R['t1_all_MA']['value'], 'Mean of the three set values of MetricAnything (U); ' + W_T1 + '.')
item('L163.4', R['t1_all_AVG']['value'], 'Mean of the three set values of ensemble/U; ' + W_T1 + '.')
b = boot('t1_all_gain')
pt = b.pop('point')
for i in ['L163.5', 'L16.12', 'L39.2']:
    item(i, pt, 'Gain = 100*(1 - M_avg/M_MA), each M the sets-equal mean over ZEDD, RELLIS-3D, FIORD (ratio of '
                'averages); %s. Interval: %s.' % (W_T1, BOOT),
         ambiguity='Gain read as ratio of set-equal means (section 3.1). Mean of per-set gains would be %.2f.'
                   % R['t1_mean_of_set_gains']['value'],
         alternatives=[dict(label='mean of the three per-set gains', point=R['t1_mean_of_set_gains']['value']),
                       dict(label='average of four as mean of members e per photo (not the stored averaged map)',
                            point=R['t1_avg_as_mean_of_member_e']['gain_all']),
                       dict(label='RELLIS-3D truth without motion correction (rellis_nocomp), RELLIS-3D set gain only',
                            point=R['rellis_nocomp_point']['gain'])],
         **dict(b))

# side analyses
b = boot('t1_noRELLIS_gain'); pt = b.pop('point')
item('L167.4', pt, 'Gain of ensemble/U over metricanything_pointmap/U on ZEDD and FIORD only (two sets equal); %s. Interval: %s.' % (W_T1, BOOT), **b)
b = boot('t1_noZEDD_gain'); pt = b.pop('point')
item('L167.5', pt, 'Gain of ensemble/U over metricanything_pointmap/U on RELLIS-3D and FIORD only (two sets equal); %s. Interval: %s.' % (W_T1, BOOT), **b)
sh = R['t1_shape']
item('L167.w1', sh['count_lower'],
     'Stored field "al" (relative depth error after scale alignment; verified scale-invariant: identical for '
     'metricanything_pointmap/U and "MA x ensemble scalar/U" to 1e-7) averaged with places equal within each set; '
     'count of sets where ensemble/U < metricanything_pointmap/U. ZEDD %.4f vs %.4f, RELLIS-3D %.4f vs %.4f, FIORD %.4f vs %.4f.'
     % (sh['ZEDD']['al_avg'], sh['ZEDD']['al_MA'], sh['RELLIS-3D']['al_avg'], sh['RELLIS-3D']['al_MA'],
        sh['FIORD']['al_avg'], sh['FIORD']['al_MA']),
     ambiguity='Paper does not name the relative error or the rescaling; read as the stored aligned AbsRel field "al" '
               '(R2 PROTOCOL Amendment 2: "Aligned AbsRel is reported for all arms"). Photos-equal weighting gives the same count (3).')

# ---------------- controls ----------------
k = R['MA_constant']
item('L171.1', k['places']['argmin_mean_abs'],
     'Constant k minimising the size error avg|e_MA + k| of the published MetricAnything run (metricanything_pointmap, '
     'unknown camera, cut photos) on the seven benchmarks, weighted as in section 3.1: photos equal within a place '
     '(Table 4 places: NYUv2 blocks of 8 photo numbers, DDAD blocks of 80 frame numbers, KITTI drives, ETH3D scenes, '
     'DIODE scans, HAMMER scenes, iBims-1 photos), places within a set, sets equal. Computed exactly as a weighted '
     'median of -e and checked on a grid (step 1e-5).',
     ambiguity='The fitting criterion and weighting of the constant are not stated in the paper. Primary: minimise the '
               'paper\'s own size error with section 3.1 weighting. Alternatives listed.',
     alternatives=[dict(label='argmin avg|e+k|, photos equal within a set, sets equal', point=k['photos_in_set']['argmin_mean_abs']),
                   dict(label='minus weighted mean of e, places weighting', point=k['places']['minus_weighted_mean']),
                   dict(label='minus weighted mean of e, photos-in-set weighting', point=k['photos_in_set']['minus_weighted_mean']),
                   dict(label='minus pooled median of e over 4,325 photos', point=k['minus_pooled_median']),
                   dict(label='minus pooled mean of e over 4,325 photos', point=k['minus_pooled_mean'])])
b = boot('t1_all_gain_over_MAplus0265'); pt = b.pop('point')
item('L171.2', pt, 'Gain of ensemble/U over metricanything_pointmap/U with .0265 added to every photo e '
                   '(e_MA + .0265; exact for a constant on ln depth); three later sets, %s. Interval: %s.' % (W_T1, BOOT),
     ambiguity='Uses the constant as printed (.0265); the recomputed constant (L171.1) gives the same value to 4 decimals, so the result is unchanged.',
     alternatives=[dict(label='with recomputed constant k=%.5f' % R['t1_all_gain_over_MAplus_kfit']['k'],
                        point=R['t1_all_gain_over_MAplus_kfit']['point'], lo=R['t1_all_gain_over_MAplus_kfit']['lo'],
                        hi=R['t1_all_gain_over_MAplus_kfit']['hi'])], **b)
b = boot('t1_all_gain_trueK'); pt = b.pop('point')
item('L171.3', pt, 'Gain of ensemble/K (all four members given the true focal) over metricanything_pointmap/K, no '
                   'constant; three later sets, %s. Interval: %s.' % (W_T1.replace('ensemble/U', 'ensemble/K'), BOOT),
     ambiguity='Read as no constant on MetricAnything (the constant is a separate control).', **b)
b = boot('t1_all_gain_over_unik3d'); pt = b.pop('point')
five = R['t1_five_U_errors']
for i in ['L171.4', 'L39.3']:
    item(i, pt, 'Gain of ensemble/U over unik3d/U, three later sets; %s. Interval: %s. UniK3D-L is the lowest of the five '
                'single-model arms by point value (U, sets equal): MA %.4f, FGeo %.4f, UniDepthV2 %.4f, UniK3D %.4f, MoGe-2 %.4f.'
         % (W_T1, BOOT, five['metricanything_pointmap'], five['foundationgeo'], five['unidepth_v2'], five['unik3d'], five['moge2']),
         **dict(b))
b = boot('t1_K_worse_than_unidepth_v2'); pt = b.pop('point')
ua = R['t1_K_uni_gain_over_avg']
item('L171.5', pt, 'Printed as "worse": 100*(M_avg/M_UniDepthV2 - 1) = minus the gain of ensemble/K over unidepth_v2/K; '
                   'interval = negated gain interval (ends swapped); three later sets, true camera for all, %s. '
                   'Interval: %s.' % (W_T1.replace('ensemble/U', 'ensemble/K'), BOOT),
     ambiguity='"x% worse than" read as minus the gain (section 3.1 gain against UniDepthV2-L). Alternative reading: '
               'gain of UniDepthV2-L over the average, 100*(1 - M_uni/M_avg).',
     alternatives=[dict(label='gain of UniDepthV2-L/K over the average/K', point=ua['point'], lo=ua['lo'], hi=ua['hi'])], **b)
cl = []
for m in ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']:
    d = R['t1_K_worse_than_%s' % m]
    cl.append((m, d['point'], d['lo'], d['hi'], d['lo'] > 0))
item('L39.w1', sum(1 for c in cl if c[4]),
     'With the true camera (arms <member>/K and ensemble/K), three later sets, Table 1 weighting, 10x1000 place '
     'bootstrap: count of members whose error is clearly below the average\'s (interval of the average\'s excess error '
     'entirely above 0). Excess error % [lo, hi]: ' + '; '.join('%s %.1f [%.1f, %.1f]' % c[:4] for c in cl) + '.')

# RELLIS-3D only
b = boot('rellis_worse_than_unik3d'); pt = b.pop('point')
a = R['rellis_unik3d_gain_over_avg']
item('L173.3', pt, 'RELLIS-3D only (20 blocks equal, photos equal within block), unknown camera: 100*(M_avg/M_UniK3D - 1) '
                   '(minus the gain); interval: 20 blocks redrawn, 10x1000, negated gain interval.',
     ambiguity='"x% more error than" read as minus the gain over the member.',
     alternatives=[dict(label='gain of UniK3D-L over the average', point=a['point'], lo=a['lo'], hi=a['hi'])], **b)
b = boot('rellis_worse_than_fgeo'); pt = b.pop('point')
a = R['rellis_fgeo_gain_over_avg']
item('L173.4', pt, 'RELLIS-3D only, unknown camera: 100*(M_avg/M_FoundationGeo - 1) (minus the gain); interval: 20 blocks redrawn, 10x1000.',
     ambiguity='"x% more error than" read as minus the gain over the member.',
     alternatives=[dict(label='gain of FoundationGeo-1.1 over the average', point=a['point'], lo=a['lo'], hi=a['hi'])], **b)
d = R['rellis_worse_than_fgeo_drives']
ex = d['exact']
item('L173.5', None, 'Interval of 100*(M_avg/M_FoundationGeo - 1) on RELLIS-3D with the 5 drives (label prefixes) '
                     'redrawn instead of the 20 blocks; drive value = mean of its 4 blocks (equal photo counts, so '
                     'point unchanged %.3f). Primary: random drive bootstrap, 10 seeds x B=1000.' % d['point'],
     ambiguity='With 5 drives the paper does not say whether the interval is random or exact. Primary random; exact '
               'enumeration of all 5^5=3125 ordered draws given as alternative (all numpy percentile methods equal).',
     lo=d['lo'], hi=d['hi'], lo_sd=d['lo_sd'], hi_sd=d['hi_sd'], n_seeds=d['n_seeds'], B=d['B'],
     lo_alts={m: ex[m][0] for m in ex}, hi_alts={m: ex[m][1] for m in ex},
     note='lo_alts/hi_alts are the exact enumeration under each numpy percentile method; primary lo/hi are the random bootstrap.',
     alternatives=[dict(label='exact enumeration of 3125 drive draws', point=None, lo=ex['linear'][0], hi=ex['linear'][1])])
b = boot('t1_all_gain_drives'); pt = b.pop('point')
item('L173.7', pt, 'Table 1 all-sets gain of ensemble/U over metricanything_pointmap/U (sets equal) with RELLIS-3D\'s 5 '
                   'drives redrawn (drive value = mean of its 4 blocks) and ZEDD\'s 46 scenes and FIORD\'s 4 scenes '
                   'redrawn as before; stratified, same draw for both models, 10 seeds x B=1000.', **b)

# ---------------- TUM-Ref ----------------
item('L169.6', tum['uncut']['gain_mean_of_e'],
     'Our uncut TUM-Ref runs (iLab results/tumref/<model>.jsonl, reg U, 215 photos, one place): average of four taken '
     'as the mean of the four members\' per-photo e_med; gain = 100*(1 - mean|e_avg|/mean|e_MA|), photos equal.',
     ambiguity='No averaged-map (pixelwise) record exists for the uncut TUM-Ref run (only per-model records; the only '
               'ensemble arm, results/dry/tumref/arms.jsonl, is on cut photos). So the average is approximated by the '
               'mean of the members\' e per photo. On the cut photos this approximation gives %.2f against %.2f from '
               'the stored averaged map.' % (tum['cut']['gain_mean_of_e'], tum['cut_arms']['gain']))
item('L169.7', tum['cut_arms']['gain'],
     'Our cut TUM-Ref run with the stored averaged-map arm (iLab results/dry/tumref/arms.jsonl: ensemble/U vs '
     'metricanything_pointmap/U, 215 photos, one place, photos equal): gain = 100*(1 - mean|e_avg|/mean|e_MA|).',
     ambiguity='Paper does not say whether the cut errors are the published runs of [1] (not in the checkout for '
               'TUM-Ref) or our cut runs, nor how the average is formed for this two-way comparison. Primary: our '
               'stored pixelwise ensemble arm on cut photos (the definition of the average in 5.1). Alternative: mean of '
               'members\' e per photo from results/tumref_eval (the same construction as the uncut row L169.6).',
     alternatives=[dict(label='mean of members e per photo, results/tumref_eval (same construction as L169.6)',
                        point=tum['cut']['gain_mean_of_e'])])

# ---------------- seven benchmarks ----------------
sp = R['seven_point']
for i in ['L152.1', 'L285.4']:
    item(i, sp['moge2'], 'avg |e| of the published MoGe-2 run (npz run "moge2"); ' + W7 + '.',
         ambiguity='Read as the published run of [1] (the npz); places-equal weighting would give %.4f.' % C['places']['moge2'])
item('L152.2', sp['chosen'],
     'Leave-one-set-out: for each benchmark, the model of the list of eight (npz runs moge2, moge3, '
     'metricanything_pointmap, unidepth_v2, unik3d, foundationgeo, depth_pro, depthpro2) with the lowest mean of '
     'set errors over the other six sets (photos equal within set, sets equal); its error on the held-out set, '
     'averaged over the seven sets. Choice: MetricAnything for NYUv2, KITTI, ETH3D, iBims-1, DIODE, HAMMER; '
     'FoundationGeo for DDAD.',
     ambiguity='Which sizes form the list is not stated; taken as the default run of each (MoGe-3 = "moge3", '
               'Depth Pro 2 = "depthpro2", i.e. not the largest "depthpro2_h"). With MoGe-3 = "moge3_vitg" the choice '
               'and value are identical. With places equal (Table 4 places) the choice would be MetricAnything for all '
               'seven (value %.4f).' % C['places']['chosen'])
item('L152.3', sp['avg5'],
     'Average of five = mean of the five members\' per-photo e (npz runs moge2, foundationgeo, depthpro2, unidepth_v2, '
     'unik3d), then avg |.|; ' + W7 + '.',
     ambiguity='Only per-photo scalars of the published runs exist, so the average is the mean of members\' e per photo '
               '(not e of an averaged log-depth map). Depth Pro 2 L read as npz run "depthpro2" (not _s/_b/_h).')
b = R['seven_boot_fixed']['chosen']
item('L152.4', sp['gain_over_chosen'], 'Gain = 100*(1 - M_avg5/M_chosen); ' + W7 + '. Interval: ' + BOOT7 +
     '; LOSO choice made once on full data and held fixed.',
     lo=b['lo'], hi=b['hi'], lo_sd=b['lo_sd'], hi_sd=b['hi_sd'], n_seeds=b['n_seeds'], B=b['B'])
b = R['seven_boot_repeat']['chosen']
item('L152.5', None, 'Interval of the gain of avg5 over the LOSO-chosen models with the choice (from the list of '
                     'eight, lowest error on the other six sets of the drawn data) redone inside every draw; ' + BOOT7 + '.',
     lo=b['lo'], hi=b['hi'], lo_sd=b['lo_sd'], hi_sd=b['hi_sd'], n_seeds=b['n_seeds'], B=b['B'])
b = R['seven_boot_fixed']['metricanything_pointmap']
item('L152.6', sp['gain_over_MA'], 'Gain of avg5 over npz run metricanything_pointmap; ' + W7 + '. Interval: ' + BOOT7 + '.',
     lo=b['lo'], hi=b['hi'], lo_sd=b['lo_sd'], hi_sd=b['hi_sd'], n_seeds=b['n_seeds'], B=b['B'])
b = R['seven_boot_fixed']['depthpro2_h']
item('L152.7', sp['gain_over_dp2h'], 'Gain of avg5 over npz run depthpro2_h (largest Depth Pro 2); ' + W7 + '. Interval: ' + BOOT7 + '.',
     ambiguity='"Largest Depth Pro 2" read as npz run depthpro2_h.',
     lo=b['lo'], hi=b['hi'], lo_sd=b['lo_sd'], hi_sd=b['hi_sd'], n_seeds=b['n_seeds'], B=b['B'])
b = R['six_boot']['depthpro2_h']
item('L152.8', R['six_point']['gain_over_dp2h'], 'As L152.7 on six benchmarks without DIODE (six sets equal); interval as there.',
     lo=b['lo'], hi=b['hi'], lo_sd=b['lo_sd'], hi_sd=b['hi_sd'], n_seeds=b['n_seeds'], B=b['B'])
item('L152.w2', sp['n_MA_chosen'], 'Count of the seven held-out sets for which the LOSO choice (L152.2) is MetricAnything '
                                   '(all but DDAD, where FoundationGeo is chosen).')

# ---------------- assemble ----------------
out_items = []
missing = []
for i in TASK_IDS:
    if i in items:
        it = items[i]
        for kk in ('lo', 'hi', 'lo_sd', 'hi_sd', 'n_seeds', 'B'):
            it.setdefault(kk, None)
        out_items.append(it)
    else:
        missing.append(i)
assert not missing, missing

sc = R['seven_place_counts']
ambig = [
    'RELLIS-3D: two record files exist; rellis.jsonl.gz (with our motion correction of the truth) taken as primary, '
    'rellis_nocomp.jsonl.gz is a sensitivity (RELLIS-3D gain %.2f instead of %.2f).' % (R['rellis_nocomp_point']['gain'], R['t1_RELLIS-3D_gain']['point']),
    'Table 1 and RELLIS-drive intervals with few units (FIORD 4 scenes, RELLIS-3D 5 drives): paper does not say random or '
    'exact; primary random bootstrap, exact enumeration given as alternative.',
    'MetricAnything constant .0265: fitting criterion not stated; primary = argmin of section-3.1-weighted avg|e+k| on '
    'the published run.',
    'Average of five on seven benchmarks: only per-photo scalars exist; computed as mean of the members\' e per photo.',
    'List of eight for the leave-one-set-out choice: default size of each model taken (MoGe-3 = moge3, Depth Pro 2 = depthpro2).',
    'TUM-Ref uncut average of four: no averaged-map record exists; approximated by the mean of the members\' e per photo. '
    'Cut: stored pixelwise ensemble arm is primary; mean-of-e alternative given.',
    '"x% worse/more error than" read as minus the gain of the average over the named model (printed positive).',
    'Relative depth error after rescaling (L167.w1) read as the stored scale-aligned AbsRel field "al".',
]
ret = dict(
    group='G06_sec51_table1__a',
    task='Recompute 63 rows of G06 (Section 5.1, Table 1, controls, RELLIS drives, TUM-Ref two ways, place counts).',
    items=out_items,
    files_read=[
        'research_autonomy/audits/A1_replication/recompute/TASKS.json',
        'research_autonomy/audits/A1_replication/LIST.json',
        'research_autonomy/audits/A1_replication/LIST.md (header, Tolerances, Blindness)',
        'research_autonomy/reports/PAPER_DRAFT.md (lines 1-130, 130-180, 205-224, 225-310, 350-380, 440-470, 505-530, 585-595, and lines of each row)',
        'research_autonomy/experiments/R2/gate1_records/zedd.jsonl.gz',
        'research_autonomy/experiments/R2/gate1_records/rellis.jsonl.gz',
        'research_autonomy/experiments/R2/gate1_records/rellis_nocomp.jsonl.gz',
        'research_autonomy/experiments/R2/gate1_records/fiord.jsonl.gz',
        'research_autonomy/results/dimed_errors/README.md',
        'research_autonomy/results/dimed_errors/errors_44runs.npz',
        'research_autonomy/experiments/R2/PROTOCOL.md (written before the run; arms and ensemble definition)',
        'research_autonomy/experiments/X18_information_ladder/RULES.md (grep of lines mentioning nocomp only: lines 21-25, 86-90, 148-155)',
        'research_autonomy/experiments/R2/parity.json (key structure only; it holds aggregates, values not read or used)',
        'research_autonomy/results/x22/records.jsonl.gz and results/x17/records.jsonl (keys and set names only, to look for TUM-Ref; not used)',
        'research_autonomy/results/x22/moge2_1.jsonl (first 600 bytes, format check; not used)',
        'iLab /common/users/$USER/vo/results/tumref/{foundationgeo,metricanything_pointmap,moge2,moge2_normal,unidepth_v2,unik3d}.jsonl (copied to ilab_raw/tumref)',
        'iLab /common/users/$USER/vo/results/tumref_eval/<same six>.jsonl (copied to ilab_raw/tumref_eval)',
        'iLab /common/users/$USER/vo/results/dry/tumref/arms.jsonl (copied to ilab_raw/dry_tumref)',
        'iLab directory listings only: ~/, /common/users/$USER, /freespace/local/$USER, vo/results, vo/results/x16, vo/results/g1, vo/results/dry/tumref, vo/data/{tumref,tumref_eval,TUM-Ref}',
    ],
    ambiguities=ambig,
    notes=('Place-label check: stored labels give ZEDD 46, RELLIS-3D 20, FIORD 4 places (= Table 4). In the seven-benchmark '
           'npz, NYUv2 and DDAD labels are per photo (654 and 1000), not Table 4\'s 157 and 50; the paper\'s block rule '
           '(NYUv2 photo number // 8, DDAD frame number // 80) gives 157 and 50; KITTI 28, ETH3D 10, DIODE 20, HAMMER 7, '
           'iBims-1 100 match. For 5.1 the per-photo labels are what S5 prescribes. Stored average-of-four arm '
           '(ensemble/U, ensemble/K) used directly for Table 1. All 338 photos have every arm; no exclusions. '
           'Seeds 0-9 of numpy default_rng, B=1000, linear percentiles. Total photos in npz: %d.' % sc['total_photos']),
)
# twin: the returned A1 rows carry five decimals (see GAPS.md)
for it in ret['items']:
    for kk in ('point', 'lo', 'hi', 'lo_sd', 'hi_sd'):
        if isinstance(it.get(kk), float):
            it[kk] = round(it[kk], 5)
with open(os.path.join(os.environ['A1_OUT'], 'recomputed.json'), 'w') as f:
    json.dump(ret, f, indent=1)
print(len(out_items), 'items written')
