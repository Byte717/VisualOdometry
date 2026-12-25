"""Assemble recomputed.json for group G08b_s8_whole_text__b from counts.json, middle.json, stats.json."""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(OUT, 'counts.json')))
MID = json.load(open(os.path.join(OUT, 'middle.json')))
S = json.load(open(os.path.join(OUT, 'stats.json')))
R = S['random']
EX = S['exact']
PP = S['random_photos_as_places']
LOO = S['loo_constants']
LOOND = S['loo_constants_fit_without_diode']
NS, B = 10, 1000
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'

BOOT = ('Stratified place bootstrap: within each set, its places redrawn with replacement (multinomial counts), '
        'sets fixed, the same draws for every quantity of the comparison (and for cut and whole); '
        'percentile method (numpy linear, 2.5/97.5); 10 seeds x B=1000; lo/hi = mean over seeds, lo_sd/hi_sd = SD over seeds. ')
AVG = ('|e| averaged with photos equal within a place, places equal within a set, sets equal; '
       'gain = 100*(1 - A_model/A_ref). Places: NYUv2 blocks of 8 photo numbers (157), KITTI drives (28), ETH3D scenes (10), '
       'iBims-1 photos (100), DDAD blocks of 80 frame numbers (50), DIODE scans (20), HAMMER scenes (7) - matching Table 4. '
       'Whole = X22 records frame W (results/x22/records.jsonl.gz); DIODE whole = published errors (not run again, loader changes nothing); '
       'cut = published errors (results/dimed_errors/errors_44runs.npz). MoGe-2 plus a constant: e + constant on every photo. ')
items = []


def item(id_, point, method, ambiguity='', status='computed', lo=None, hi=None, sd=None, alternatives=None,
         note='', exact=False, lo_alts=None, hi_alts=None, cannot_reason=''):
    it = {'id': id_, 'status': status, 'point': point, 'method': method, 'ambiguity': ambiguity,
          'cannot_reason': cannot_reason}
    if lo is not None:
        it['lo'] = lo
        it['hi'] = hi
        if sd is not None:
            it['lo_sd'], it['hi_sd'] = sd
            it['n_seeds'] = NS
            it['B'] = B
        it['exact_interval'] = exact
        if exact:
            it['lo_alts'] = lo_alts
            it['hi_alts'] = hi_alts
    if alternatives:
        it['alternatives'] = alternatives
    if note:
        it['note'] = note
    items.append(it)


def rv(key, scale=1.0, neg=False):
    """point, lo, hi, (lo_sd, hi_sd) from the random bootstrap; neg=True turns a gain into a harm (ends swap)."""
    v = R[key]
    if not neg:
        return v['point'] * scale, v['lo'] * scale, v['hi'] * scale, (v['lo_sd'] * scale, v['hi_sd'] * scale)
    return v['point'], v['lo'], v['hi'], (v['lo_sd'], v['hi_sd'])  # harm already stored as -gain in stats.py


def alt_from(label, key):
    v = R[key]
    return {'label': label, 'point': v['point'], 'lo': v['lo'], 'hi': v['hi']}


# ------------------------------------------------------------------ counts: X17 40 KITTI photos
x17m = ('Count of distinct photo ids in results/x17/records.jsonl (the X17 feeding-step run of MoGe-2 with normals): '
        '%d ids, all among the 652 KITTI photos of the benchmark, from %d drives.' % (C['x17_n_ids'], C['x17_drives']))
item('L578.1', C['x17_n_ids'], x17m)
item('L590.4', C['x17_L_ids'], 'Distinct ids with frame L (loader-cut photo) in results/x17/records.jsonl: %d.' % C['x17_L_ids'])
item('L590.6', C['not_rerun'],
     'Published runs in errors_44runs.npz other than MoGe-2 that exist with both unknown and true camera: %d (%s). '
     'Of these, re-run in X22 (models present in results/x22/records.jsonl): %d (%s). %d - %d = %d.'
     % (C['n_18'], ', '.join(C['published_runs_both_cams_excl_moge2']), len(C['rerun_in_x22']), ', '.join(C['rerun_in_x22']),
        C['n_18'], len(C['rerun_in_x22']), C['not_rerun']),
     ambiguity='The 18 runs of section 5.5 identified as the published non-MoGe-2 runs with both cameras; this gives exactly 18 and matches the composition in the Table 5 note (6 rows, 4 large, 8 smaller).')
item('L594.3', C['x17_ids_with_old'],
     'The raw per-photo file of the older 191-photo runs was not located without opening code. Counted instead from results/x17/records.jsonl: '
     'every one of its %d KITTI photos carries an error of the older run (field "old"), so the KITTI part of the older uncut runs contains these %d photos (paper line 609: "the same 40 photos again").'
     % (C['x17_ids_with_old'], C['x17_ids_with_old']),
     ambiguity='Indirect: counts the KITTI photos of the older runs through the X17 records ("old" field), not from a stored file of the 191 photos; whether the older set has further KITTI photos cannot be seen there.')
item('L609.1', C['x17_n_ids'], x17m)
item('L615.4', C['x17_n_ids'], x17m)

# ------------------------------------------------------------------ X22 counts
item('L619.1', C['n_whole_photos'],
     'Distinct (set, id) with frame W in results/x22/records.jsonl for the five models: %s; every model x camera (U, K) covers all of them.'
     % json.dumps(C['whole_per_set']))
fedm = ('Field "fed" (height, width) of frame W records in results/x22/records.jsonl, identical across models and cameras for every photo '
        '(0 inconsistent photos); for frame W this is the photo as stored. ')
item('L619.2', 624, fedm + 'NYUv2: all 654 photos (464, 624) -> width 624.',
     ambiguity='Stored size taken from the "fed" field of whole-photo records (assumed = stored size, as the X22 SPEC defines frame W as the photo as stored); the benchmark files themselves were not opened.')
item('L619.3', 464, fedm + 'NYUv2: all 654 photos (464, 624) -> height 464.',
     ambiguity='As L619.2.')
item('L619.4', C['DDAD_790_or_973'], fedm + 'DDAD rows: %s; 790 or 973 rows: %d.' % (json.dumps(C['DDAD_rows']), C['DDAD_790_or_973']))
item('L619.5', C['DDAD_n'], 'Distinct DDAD photos with frame W in results/x22/records.jsonl (also 1,000 in errors_44runs.npz).')
item('L619.6', 790, fedm + 'DDAD row counts present: 1216, 973, 790 (232 photos with 790 rows).')
item('L619.7', 973, fedm + 'DDAD row counts present: 1216, 973 (551 photos), 790.')
item('L619.8', C['DDAD_1216'], fedm + 'DDAD photos with 1,216 rows: %d.' % C['DDAD_1216'])
item('L619.9', 1216, fedm + 'The remaining DDAD photos (217) have 1,216 rows (width 1,936).')
item('L619.w1', C['n_whole_sets'], 'Distinct sets with frame W records: %s.' % ', '.join(C['whole_sets']))
item('L619.w2', 3,
     'From the pre-run spec experiments/X22_table5_uncut/SPEC.md, "Before the run": two fresh agents reviewed rules and programs, and a third fresh agent checked the committed version: 2 + 1 = 3.',
     ambiguity='A procedure count; taken from the project record written before the run (SPEC.md), not from per-unit data.')
item('L619.w3', 2,
     'From experiments/X22_table5_uncut/SPEC.md: the third agent found two faults in judge.py, repaired after the first stage was started and before any of its lines was read.',
     ambiguity='A procedure count from the pre-run record (SPEC.md); the repair timing cannot be checked from per-unit data.')
item('L619.w4', 1,
     'results/x22/log.txt: exactly one job per model and stage (x22a stage 1, x22b stage 2; plus one smoke test per model on a made-up picture), each EXIT 0; no repeated run of any model or stage.',
     ambiguity='"Read once" cannot be checked from data; only the single run per model and stage is verified. Smoke tests on a made-up picture are not counted as runs.')

# ------------------------------------------------------------------ 179-photo subsample
item('L621.2', MID['n_subsample'],
     'Distinct (set, id) with frame L (loader cut) in results/x22/records.jsonl: 179, the same 179 for all five models and both cameras (per set %s).'
     % json.dumps(C['L_per_set']))
cm = MID['cut_median_abs_diff_179']
item('L621.3', MID['L621.3_max_cut'],
     'For each model x camera (U, K): median over the 179 photos (pooled) of |e_L(ours, loader cut) - e_published|; the value is the largest of the 10: %s.'
     % json.dumps({k: round(v, 6) for k, v in cm.items()}),
     ambiguity='Bound row (printed "within .0005"). "Middle photo" read as the median over all 179 photos pooled, as in the pre-run X22 SPEC control C1 ("middle |difference| ... over the 179"). Per-set medians would be larger (max .0021, iBims-1 with 5 photos).',
     alternatives=[{'label': 'max over model x camera x set of per-set median |diff|', 'point': MID['L621.3_max_cut_per_set']}])
wm = MID['whole_median_abs_diff_179']
item('L621.4', MID['L621.4_min_whole'],
     'For each model x camera (U, K): median over the 179 photos of |e_W(ours, whole) - e_published|; smallest of the 10. Values: %s.'
     % json.dumps({k: round(v, 5) for k, v in wm.items()}),
     ambiguity='Read as median absolute difference over the 179 photos, both cameras (as the cut statement). Alternatives: unknown camera only; all 3,554 photos; |median signed difference|.',
     alternatives=[{'label': 'unknown camera only (min)', 'point': MID['L621.4_5_unknown_only'][0]},
                   {'label': 'all 3,554 photos, both cameras (min)', 'point': MID['L621.4_5_all3554'][0]},
                   {'label': '|median of signed difference|, 179 photos (min)', 'point': MID['L621.4_5_signed_abs'][0]}])
item('L621.5', MID['L621.5_max_whole'],
     'As L621.4; largest of the 10 (FoundationGeo-1.1, unknown camera).',
     ambiguity='As L621.4.',
     alternatives=[{'label': 'unknown camera only (max)', 'point': MID['L621.4_5_unknown_only'][1]},
                   {'label': 'all 3,554 photos, both cameras (max)', 'point': MID['L621.4_5_all3554'][1]},
                   {'label': '|median of signed difference|, 179 photos (max)', 'point': MID['L621.4_5_signed_abs'][1]}])
item('L621.w1', MID['L621.w1_models_within_.0005_both_cams'],
     'Count of the five models whose median |e_L - e_published| over the 179 photos is <= .0005 for both cameras. MetricAnything and FoundationGeo-1.1 have .000515 with unknown camera (strictly above .0005).',
     ambiguity='Strict reading (<= .0005) gives 3; if "within .0005" means after rounding to the printed four decimals, all five (.000515 rounds to .0005).',
     alternatives=[{'label': 'median |diff| rounded to 4 decimals <= .0005', 'point': 5}])

# ------------------------------------------------------------------ constant, true camera, whole
p, lo, hi, sd = rv('L643.1', neg=True)
item('L643.1', p, BOOT + AVG + 'True camera, whole photos, five sets NYUv2, KITTI, ETH3D, DIODE (published), HAMMER. Value = -(gain of MoGe-2 + .0407 over MoGe-2), printed as positive harm; ends = -(gain ends), swapped.',
     ambiguity='Whole photos and DIODE (published) included, as in Table S7 "Whole".', lo=lo, hi=hi, sd=sd)
g = {m: R['L643.w1|' + m] for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2')}
item('L643.w1', sum(1 for v in g.values() if v['lo'] > 0),
     BOOT + AVG + 'True camera, whole, five sets without DDAD and iBims-1: gains over MoGe-2 (point [lo, hi]) %s; count with lo > 0.'
     % json.dumps({k: [round(v['point'], 2), round(v['lo'], 2), round(v['hi'], 2)] for k, v in g.items()}))
for rid, key, setname in (('L645.1', 'L645.1', 'NYUv2'), ('L645.2', 'L645.2', 'DDAD')):
    p, lo, hi, sd = rv(key, neg=True)
    item(rid, p, BOOT + AVG + 'True camera, whole photos, %s only: -(gain of MoGe-2 + .0407 over MoGe-2), positive = harm.' % setname,
         lo=lo, hi=hi, sd=sd)
p, lo, hi, sd = rv('L645.3', neg=True)
e3 = EX['L645.3']
item('L645.3', p, BOOT + AVG + 'True camera, whole photos, HAMMER only (7 places): -(gain of MoGe-2 + .0407 over MoGe-2). Random redraws as primary.',
     ambiguity='The paper does not call this interval exact (it does so for Table 4 and for HAMMER c_place in S8). Primary: random redraws (the general rule of 3.1). Alternative: exact, all 7^7 draws.',
     lo=lo, hi=hi, sd=sd,
     alternatives=[{'label': 'exact, all 7^7 draws (all numpy methods agree)', 'point': p, 'lo': e3['lo']['linear'], 'hi': e3['hi']['linear']}])

# ------------------------------------------------------------------ NYUv2 shift whole - cut, unknown camera
sh = MID['NYUv2_shift_whole_minus_cut_U']
prim = MID['L645.12_13_w1|place_mean_diff']
alts12, alts13, altsw = [], [], []
for k, lab in (('photo_mean_diff', 'photo-equal mean of e, whole - published'),
               ('median_of_diffs', 'median over photos of (e_whole - e_published)'),
               ('diff_of_medians', 'median(e_whole) - median(e_published)'),
               ('own_cut_33_median_of_diffs', 'median over the 33 photos of (e_whole - e_ours,cut)'),
               ('own_cut_33_mean_diff', 'mean over the 33 photos of (e_whole - e_ours,cut)')):
    v = MID['L645.12_13_w1|' + k]
    alts12.append({'label': lab + ' (smallest magnitude)', 'point': v['min_abs']})
    alts13.append({'label': lab + ' (largest magnitude)', 'point': v['max_abs']})
    altsw.append({'label': lab, 'point': v['n_negative']})
shm = ('NYUv2, unknown camera, per model: shift = A_signed(whole, X22) - A_signed(cut, published), A_signed = mean of signed e with photos equal within a place '
       '(blocks of 8) and places equal. Shifts: %s. ' % json.dumps({k: round(v['place_mean_diff'], 4) for k, v in sh.items()}))
amb = ('Aggregation not stated: read as the difference of the set means of signed e (places equal), cut = published errors (all 654 photos). '
       'Alternatives: photo-equal means, median of per-photo differences, difference of medians, our own cut runs (33 photos).')
item('L645.12', prim['min_abs'], shm + 'Smallest magnitude (UniDepthV2-L), printed as positive.', ambiguity=amb, alternatives=alts12)
item('L645.13', prim['max_abs'], shm + 'Largest magnitude (MetricAnything), printed as positive.', ambiguity=amb, alternatives=alts13)
item('L645.w1', prim['n_negative'], shm + 'Count of the five with shift < 0 (whole nearer).', ambiguity=amb, alternatives=altsw)

# ------------------------------------------------------------------ what the averages hang on
p, lo, hi, sd = rv('L647.1', neg=True)
item('L647.1', p, BOOT + AVG + 'True camera, cut (published), six sets without KITTI (DIODE included): -(gain of MoGe-2 + .0407 over MoGe-2).',
     ambiguity='Camera not named in the sentence; true camera taken (harm of the constant is a true-camera statement in S7/5.5). DIODE included.', lo=lo, hi=hi, sd=sd)
p, lo, hi, sd = rv('L647.2', neg=True)
item('L647.2', p, BOOT + AVG + 'True camera, whole (X22; DIODE published), six sets without KITTI: -(gain of MoGe-2 + .0407 over MoGe-2).',
     ambiguity='As L647.1.', lo=lo, hi=hi, sd=sd)
p, lo, hi, sd = rv('L647.3|U')
item('L647.3', p, BOOT + AVG + 'Unknown camera, six sets without KITTI: gain of FoundationGeo-1.1 over MoGe-2 on whole minus the same on cut (published), in points; paired draws.',
     ambiguity='Camera not stated; unknown camera taken (the lead of FoundationGeo-1.1 is an unknown-camera statement in 5.5).', lo=lo, hi=hi, sd=sd,
     alternatives=[alt_from('true camera', 'L647.3|K')])
l4 = {s: R['L647.4|' + s] for s in ('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER')}
smin = min(l4, key=lambda s: l4[s]['point'])
v = l4[smin]
item('L647.4', v['point'], BOOT + AVG + 'Unknown camera, whole photos: gain of MetricAnything over plain MoGe-2 on the six sets left after leaving out each of the seven; smallest point value (%s left out) and its interval. All seven: %s.'
     % (smin, json.dumps({s: round(x['point'], 2) for s, x in l4.items()})),
     ambiguity='Whole photos taken from context (S8). The interval is that of the case with the smallest point value.',
     lo=v['lo'], hi=v['hi'], sd=(v['lo_sd'], v['hi_sd']),
     alternatives=[{'label': 'cut (published), min over leave-one-out (%s left out)' % min(('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER'), key=lambda s: R['L647.4cut|' + s]['point']),
                    'point': min(R['L647.4cut|' + s]['point'] for s in ('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER'))},
                   {'label': 'whole, lowest lower end over leave-one-out', 'point': None, 'lo': min(x['lo'] for x in l4.values())}])
item('L647.5', R['L647.5|W']['point'],
     AVG + 'Unknown camera, seven sets: A of MetricAnything on whole photos (X22; DIODE published) = %.4f; on cut photos (published) = %.4f.'
     % (R['L647.5|W']['point'], R['L647.5|pub']['point']),
     ambiguity='One printed value for "both ways": primary = whole photos (the new quantity of S8); the cut value is given as alternative and also rounds as computed.',
     alternatives=[{'label': 'cut photos (published)', 'point': R['L647.5|pub']['point']}])
lm = LOO['median']
nonk = {s: x for s, x in lm.items() if s != 'KITTI'}
run6 = {s: x for s, x in nonk.items() if s != 'DIODE'}
fitm = ('Leave-one-set-out constant for MoGe-2, unknown camera, whole photos (X22; DIODE published): for target set s, c_s minimises the paper average |e + c| over the six other sets '
        '(photos equal in place, places in set, sets equal), i.e. c_s = - weighted median of e. Constants: %s. ' % json.dumps({s: round(x, 4) for s, x in lm.items()}))
ambc = ('Fitting rule not stated in the paper or the X22 spec; primary: minimiser of the paper average |e + c| (weighted median). DIODE (published) is among fitting and target sets. '
        'Alternatives: minus the weighted mean of e; minus the pooled median; targets only the six run sets; DIODE left out of the fitting sets.')


def altc(fn):
    out = []
    for rule in ('mean', 'pooled_median'):
        out.append({'label': 'rule=%s' % rule, 'point': fn(LOO[rule])})
    out.append({'label': 'rule=median, targets only the six run sets', 'point': fn(LOO['median'], six=True)})
    out.append({'label': 'rule=median, DIODE left out of fitting sets', 'point': fn(LOOND['median'])})
    return out


def fmin(d, six=False):
    return min(x for s, x in d.items() if s != 'KITTI' and not (six and s == 'DIODE'))


def fmax(d, six=False):
    return max(x for s, x in d.items() if s != 'KITTI' and not (six and s == 'DIODE'))


def fk(d, six=False):
    return d['KITTI']


item('L647.11', min(nonk.values()), fitm + 'Smallest over the six non-KITTI targets (%s).' % min(nonk, key=nonk.get), ambiguity=ambc, alternatives=altc(fmin))
item('L647.12', max(nonk.values()), fitm + 'Largest over the six non-KITTI targets (%s).' % max(nonk, key=nonk.get), ambiguity=ambc, alternatives=altc(fmax))
item('L647.13', lm['KITTI'], fitm + 'KITTI as target.', ambiguity=ambc, alternatives=altc(fk))
p, lo, hi, sd = rv('L647.14|median', neg=True)
item('L647.14', p, BOOT + AVG + 'True camera, whole, seven sets: -(gain of MoGe-2 + c_s over MoGe-2), c_s the leave-that-set-out constant of L647.11-13 (median rule, fitted on whole photos with unknown camera).',
     ambiguity=ambc + ' "With it" read as with the true camera.', lo=lo, hi=hi, sd=sd,
     alternatives=[alt_from('rule=mean', 'L647.14|mean'), alt_from('rule=pooled_median', 'L647.14|pooled_median'),
                   alt_from('rule=median, DIODE left out of fitting', 'L647.14_nodiodefit|median'),
                   alt_from('rule=median, six run sets only', 'L647.14_sixsets|median')])
p, lo, hi, sd = rv('L647.15', neg=True)
item('L647.15', p, BOOT + AVG + 'True camera, whole, seven sets: -(gain of MoGe-2 + .02 over MoGe-2).',
     ambiguity='Whole photos and true camera inferred from the paragraph ("the harm").', lo=lo, hi=hi, sd=sd,
     alternatives=[alt_from('unknown camera', 'L647.15|U')])
p, lo, hi, sd = rv('L647.17', neg=True)
item('L647.17', p, BOOT + AVG + 'True camera, whole, seven sets: -(gain of MoGe-2 + .06 over MoGe-2).',
     ambiguity='As L647.15.', lo=lo, hi=hi, sd=sd,
     alternatives=[alt_from('unknown camera', 'L647.17|U')])
for rid, nm in (('L647.19', 'UniDepthV2-L'), ('L647.20', 'UniK3D-L')):
    k = MID['KITTI_R'][rid]
    item(rid, k['median_abs_change'],
         'KITTI, unknown camera, %s: median over the %d photos of |e_R - e_W|, R = whole photo made smaller to the pixel count of the cut photo (X22 frame R), W = whole photo at stored size.'
         % (nm, k['n_photos']),
         ambiguity='"Moves the error by x (middle photo)" read as median of per-photo absolute changes (as "move by ... (middle photo)" on line 592). Alternatives: median of signed changes; change of the median.',
         alternatives=[{'label': 'median of signed change e_R - e_W', 'point': k['median_signed_change']},
                       {'label': 'median(e_R) - median(e_W)', 'point': k['change_of_median']},
                       {'label': 'true camera, median |change|', 'point': k['K_median_abs_change']}])

# ------------------------------------------------------------------ place part and c on whole photos
CM = ('Lines: MoGe line = mean of MoGe-2 and MetricAnything, Uni line = mean of UniDepthV2-L and UniK3D-L; a line error at a place = mean over its members of their mean signed e over the place photos. '
      'c = 2 mean(ab)/(mean(a^2)+mean(b^2)) over places; c_place the same after subtracting each line mean over places (weighted by draw counts in the bootstrap). ')
for rid, key, txt in (('L649.1', 'cp|NYUv2|W|U', 'c_place, NYUv2 (157 blocks), whole, unknown camera.'),
                      ('L649.2', 'cp|KITTI|W|U', 'c_place, KITTI (28 drives), whole, unknown camera.'),
                      ('L649.3', 'cp|iBims-1|W|U', 'c_place, iBims-1 (100 photos as places), whole, unknown camera.'),
                      ('L649.7', 'c|NYUv2|W|U', 'c, NYUv2, whole, unknown camera.'),
                      ('L649.8', 'dc|NYUv2|U', 'Change of c on NYUv2, whole minus cut (published), unknown camera; paired draws.'),
                      ('L649.9', 'c|KITTI|pub|K', 'c, KITTI, cut (published withK runs), true camera.'),
                      ('L649.10', 'c|KITTI|W|K', 'c, KITTI, whole, true camera.'),
                      ('L649.11', 'dc|KITTI|K', 'Change of c on KITTI, whole minus cut, true camera; paired draws.'),
                      ('L649.12', 'dc|NYUv2|K', 'Change of c on NYUv2, whole minus cut, true camera; paired draws.')):
    p, lo, hi, sd = rv(key)
    item(rid, p, BOOT + CM + txt, lo=lo, hi=hi, sd=sd)

# averages of four and five
for rid, key, txt in (('L649.13', 'avg4|W|U', 'average of four (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) over MetricAnything, whole'),
                      ('L649.14', 'avg4|pub|U', 'average of four over MetricAnything, cut (published)'),
                      ('L649.15', 'avg5|W|U', 'average of five (adds MoGe-2) over MetricAnything, whole'),
                      ('L649.16', 'avg5|pub|U', 'average of five over MetricAnything, cut (published)')):
    p, lo, hi, sd = rv(key)
    kk = key.replace('|U', '|K')
    item(rid, p, BOOT + AVG + 'Per photo the average e = mean of the models\' signed e; |.| then averaged as above. Seven sets (DIODE published in both ways), unknown camera: ' + txt + '.',
         ambiguity='Camera not stated: unknown camera (paper default; X22 SHARED_RULES: unknown camera is the main reading). Places: blocks for NYUv2/DDAD (S5 does not list S8 among the photo-as-place exceptions).',
         lo=lo, hi=hi, sd=sd,
         alternatives=[alt_from('true camera', kk),
                       {'label': 'NYUv2 and DDAD photos as places', 'point': PP[key]['point'], 'lo': PP[key]['lo'], 'hi': PP[key]['hi']}])

# counts on the place part
sets7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
cpw = {}
for s in sets7:
    if s in ('HAMMER', 'ETH3D'):
        e = EX['cp|%s|W|U' % s]
        cpw[s] = (R['cp|%s|W|U' % s]['point'], e['lo']['linear'], e['hi']['linear'], 'exact')
    else:
        v = R['cp|%s|W|U' % s]
        cpw[s] = (v['point'], v['lo'], v['hi'], 'random')
shown = [s for s, v in cpw.items() if v[1] > 0]
item('L649.w1', len(shown),
     BOOT + CM + 'c_place, whole, unknown camera, per set (point, lo, hi, interval): %s. Exact intervals (all n^n draws; draws of a single place, where c_place is undefined, dropped) on HAMMER and ETH3D (ten places or fewer, as Table 4). Shown (lo > 0): %s.'
     % (json.dumps({s: [round(v[0], 3), round(v[1], 3), round(v[2], 3), v[3]] for s, v in cpw.items()}), ', '.join(shown)),
     ambiguity='Counted over the seven benchmarks (DIODE: published = whole). Over the six run sets, or with random draws on HAMMER/ETH3D, the count is the same.',
     alternatives=[{'label': 'six run sets only', 'point': len([s for s in shown if s != 'DIODE'])},
                   {'label': 'random draws on HAMMER and ETH3D too', 'point': sum(1 for s in sets7 if R['cp|%s|W|U' % s]['lo'] > 0)}])
dch = {}
for s in [x for x in sets7 if x != 'DIODE']:
    if s in ('HAMMER', 'ETH3D'):
        e = EX['dcp|%s|U' % s]
        dch[s] = (R['dcp|%s|U' % s]['point'], e['lo']['linear'], e['hi']['linear'], 'exact')
    else:
        v = R['dcp|%s|U' % s]
        dch[s] = (v['point'], v['lo'], v['hi'], 'random')
nz = [s for s, v in dch.items() if v[1] > 0 or v[2] < 0]
nzK = []
for s in dch:
    if s in ('HAMMER', 'ETH3D'):
        e = EX['dcp|%s|K' % s]; lo_, hi_ = e['lo']['linear'], e['hi']['linear']
    else:
        lo_, hi_ = R['dcp|%s|K' % s]['lo'], R['dcp|%s|K' % s]['hi']
    if lo_ > 0 or hi_ < 0:
        nzK.append(s)
nzR = [s for s in dch if R['dcp|%s|U' % s]['lo'] > 0 or R['dcp|%s|U' % s]['hi'] < 0]
item('L649.w2', len(nz),
     BOOT + CM + 'Change of c_place, whole minus cut (published), unknown camera, paired draws, six run sets (point, lo, hi): %s. Count with interval excluding 0.'
     % json.dumps({s: [round(v[0], 3), round(v[1], 3), round(v[2], 3), v[3]] for s, v in dch.items()}),
     ambiguity='Camera presumed unknown; exact intervals on HAMMER and ETH3D as primary (Table 4 rule). True camera and random draws give the same count.',
     alternatives=[{'label': 'true camera', 'point': len(nzK)}, {'label': 'random draws on HAMMER and ETH3D', 'point': len(nzR)}])

amb_list = [
    'L594.3: raw file of the older 191-photo runs not located without opening code; KITTI count taken from the X17 records ("old" field).',
    'L619.2/3: stored size read from the "fed" field of whole-photo records (frame W), not from the benchmark image files.',
    'L619.w2-w4: procedure counts from the pre-run X22 SPEC.md and the run log, not from per-unit data.',
    'L621.3/w1: "within .0005 (middle photo)" read as median |e_ours,cut - e_published| over the 179 photos pooled, strictly <= .0005: max .000515 (MetricAnything and FoundationGeo-1.1, unknown camera), so 3 of 5 strictly, 5 of 5 if rounded to four decimals.',
    'L621.4/5: "miss them by" read as median |e_whole - e_published| over the 179 photos, both cameras.',
    'L645.3: HAMMER (7 places) interval not called exact in the text; random draws primary, exact given as alternative.',
    'L645.12/13/w1: aggregation of the NYUv2 shift not stated; place-equal mean of signed e (whole minus published cut) taken.',
    'L647.1/2: camera not named; true camera taken. L647.3: unknown camera taken. L647.15/17: true camera and whole photos taken.',
    'L647.5: one printed value for two quantities (cut, whole); whole reported as point, cut as alternative.',
    'L647.11-14: fitting rule of the leave-one-set-out constants not stated; minimiser of the paper average |e + c| (weighted median) taken, DIODE (published) among fitting and target sets.',
    'L647.19/20: "moves the error by (middle photo)" read as median of per-photo |change|.',
    'L649.13-16: camera not stated; unknown camera taken; places as blocks on NYUv2/DDAD.',
    'L649.w1/w2: exact intervals (Table 4 rule) on HAMMER and ETH3D; count unchanged with random draws.',
]

files = [
    ROOT + '/research_autonomy/reports/PAPER_DRAFT.md',
    ROOT + '/research_autonomy/audits/A1_replication/LIST.md',
    ROOT + '/research_autonomy/audits/A1_replication/LIST.json',
    ROOT + '/research_autonomy/audits/A1_replication/recompute/TASKS.json',
    ROOT + '/research_autonomy/results/x22/records.jsonl.gz',
    ROOT + '/research_autonomy/results/x22/log.txt',
    ROOT + '/research_autonomy/results/x22/SHA256.txt',
    ROOT + '/research_autonomy/results/x22/.gitignore',
    ROOT + '/research_autonomy/results/dimed_errors/errors_44runs.npz',
    ROOT + '/research_autonomy/results/dimed_errors/README.md',
    ROOT + '/research_autonomy/results/x17/records.jsonl',
    ROOT + '/research_autonomy/results/x17/log.txt',
    ROOT + '/research_autonomy/experiments/X22_table5_uncut/SPEC.md',
    ROOT + '/research_autonomy/experiments/X22_table5_uncut/SHARED_RULES.md',
    ROOT + '/research_autonomy/experiments/X6_claim1/odds_exposed_errors.json.gz (structure only: top-level keys)',
    ROOT + '/research_autonomy/experiments/X6_claim1/PROTOCOL.md (grep for "constant" lines only)',
    ROOT + '/research_autonomy/experiments/R4_final/PROTOCOL.md (grep for "constant" lines only)',
]

ret = {
    'task': 'G08b_s8_whole_text__b',
    'group': 'G08b_s8_whole_text',
    'items': items,
    'files_read': files,
    'ambiguities': amb_list,
    'notes': ('Place labels: my places from file names (NYUv2 id//8, DDAD frame//80, KITTI drive, ETH3D scene, HAMMER scene, iBims-1 photo, DIODE stored scan label) '
              'give exactly the Table 4 counts (157, 28, 10, 100, 50, 20, 7) and the same partition as the place field of the X22 records; the npz stores NYUv2 and DDAD per photo, so blocks were built. '
              'All 3,554 whole photos have errors for all five models and both cameras; no photo lost. Bootstrap: 10 seeds x 1000, numpy linear percentiles; '
              'exact intervals by enumerating compositions with multinomial weights (7^7 and 10^10 draws). Scripts: load.py, counts.py, middle.py, stats.py, assemble.py in this folder.'),
}
json.dump(ret, open(os.path.join(OUT, 'recomputed.json'), 'w'), indent=1)
print(len(items), 'items')
for it in items:
    print(it['id'], it['point'], it.get('lo'), it.get('hi'))
